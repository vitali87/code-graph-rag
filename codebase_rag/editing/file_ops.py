"""Transactional file lifecycle operations: `delete_file` and `move_file` (#3868)."""

from __future__ import annotations

import posixpath
import re
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple, TypedDict

from tree_sitter import Node, Parser

from .. import constants as cs
from .. import cypher_queries as cq
from .. import graph_query
from ..graph_query import QueryFn
from ..language_spec import get_language_for_extension
from ..parser_loader import load_parsers
from ..sensitive_paths import is_git_internal, is_sensitive_path
from ..utils.path_utils import base_module_qn
from .imports import (
    _JS_SPEC,
    _PY_IMPORT,
    _imported,
    _indent_of,
    _local_name,
    _match_py_from,
    _py_entry_spans,
    _relative_specifier,
    _split_names,
)
from .patcher import Patcher, SpanEdit, apply_span_edits, line_col_to_byte
from .transaction import EditTransaction, _mode_of

_JS_RUNTIME_EXTENSIONS = (".js", ".mjs", ".cjs", ".jsx")
_TS_SOURCE_EXTENSIONS = (".ts", ".tsx")
_JS_TS_EXT_RE = re.compile(r"\.(?:ts|tsx|js|jsx|mjs|cjs)$")


class FileUsage(TypedDict):
    """One live importer or caller referencing a file scheduled for deletion."""

    kind: str
    owner: str
    path: str | None
    line: int | None
    col: int | None


class FileOpRefused(ValueError):
    """Raised before touching disk when a file lifecycle operation is unsafe."""

    def __init__(self, message: str, usages: list[FileUsage] | None = None) -> None:
        super().__init__(message)
        self.usages: tuple[FileUsage, ...] = tuple(usages or ())


class FileOpContext(NamedTuple):
    """Repository and optional graph handle shared by file lifecycle operations."""

    repo_root: Path
    fetch_all: QueryFn | None = None
    project_name: str | None = None
    allow_sensitive: bool = False


class DeleteFileReport(NamedTuple):
    path: str
    applied: bool
    transaction_id: str
    files: tuple[str, ...]
    diff: str
    usages: tuple[FileUsage, ...]
    message: str


class MoveFileReport(NamedTuple):
    source_path: str
    dest_path: str
    rewritten_imports: tuple[str, ...]
    applied: bool
    transaction_id: str
    files: tuple[str, ...]
    diff: str
    message: str


def _validate_repo_file_path(
    repo_root: Path, rel_path: str, *, allow_sensitive: bool = False
) -> tuple[str, Path]:
    resolved_root = repo_root.resolve()
    candidate = (resolved_root / rel_path).resolve()
    try:
        inside = candidate.relative_to(resolved_root)
    except (OSError, ValueError) as error:
        raise FileOpRefused(
            f"Path {rel_path!r} is outside the repository root"
        ) from error
    posix = inside.as_posix()
    if (
        not posix
        or posix == "."
        or posix in cs.CGR_STATE_FILENAMES
        or is_git_internal(candidate, resolved_root)
        or (not allow_sensitive and is_sensitive_path(candidate))
    ):
        raise FileOpRefused(
            f"Refusing to modify restricted or sensitive path {posix or rel_path!r}"
        )
    return posix, candidate


def _indexed_module_qn(fetch_all: QueryFn, project_name: str, rel_path: str) -> str:
    """Look up the recorded Module qualified name for `rel_path` in the graph.

    Files that share a stem across languages (for example `util.py` and
    `util.js`) receive an extension-qualified Module node such as
    `project.util.py` rather than `project.util`, so graph lookups must key
    on the indexed path instead of reconstructing the base stem.
    """
    rows = fetch_all(
        cq.CYPHER_MODULE_QN_BY_PATH,
        {
            cs.KEY_PATH: rel_path,
            cs.KEY_PROJECT_NAME: project_name,
            cs.KEY_PROJECT_PREFIX: f"{project_name}{cs.SEPARATOR_DOT}",
        },
    )
    if rows:
        qn = rows[0].get(cs.KEY_QUALIFIED_NAME)
        if isinstance(qn, str) and qn:
            return qn
    return base_module_qn(Path(rel_path), project_name)


def _collect_file_usages(
    fetch_all: QueryFn, project_name: str, rel_path: str
) -> list[FileUsage]:
    module_qn = _indexed_module_qn(fetch_all, project_name, rel_path)
    usages: list[FileUsage] = []
    seen: set[tuple[str, str, str | None, int | None, int | None]] = set()

    def record(usage: FileUsage) -> None:
        # Exclude self-references by file path (never by module prefix, which
        # for `pkg/__init__.py` would also drop callers in `pkg/worker.py`).
        if usage["path"] == rel_path:
            return
        if usage["path"] is None and usage["owner"] == module_qn:
            return
        key = (
            usage["kind"],
            usage["owner"],
            usage["path"],
            usage["line"],
            usage["col"],
        )
        if key not in seen:
            seen.add(key)
            usages.append(usage)

    for imp in graph_query.importers(fetch_all, project_name, module_qn):
        record(
            FileUsage(
                kind=cs.RelationshipType.IMPORTS.value,
                owner=imp["module"],
                path=imp["path"],
                line=imp["line"],
                col=imp["col"],
            )
        )

    prefix = f"{module_qn}{cs.SEPARATOR_DOT}"
    for row in fetch_all(
        cq.CYPHER_GRAPH_DEFINITIONS_UNDER, {cs.KEY_PROJECT_PREFIX: prefix}
    ):
        qn = row.get(cs.KEY_QUALIFIED_NAME)
        row_path = row.get(cs.KEY_PATH)
        # Skip definitions from sibling modules under a package `__init__.py`.
        if not isinstance(qn, str) or not qn or (row_path and row_path != rel_path):
            continue
        for caller in graph_query.callers(fetch_all, project_name, qn):
            record(
                FileUsage(
                    kind=cs.RelationshipType.CALLS.value,
                    owner=caller["qualified_name"],
                    path=caller["path"],
                    line=caller["line"],
                    col=caller["col"],
                )
            )
    return usages


def _dotted_module(rel_path: str, project_name: str) -> str:
    full = base_module_qn(Path(rel_path), project_name)
    prefix = f"{project_name}{cs.SEPARATOR_DOT}"
    return full.removeprefix(prefix) if full.startswith(prefix) else full


def _py_source_root_prefix(repo_root: Path, rel_path: str) -> tuple[str, ...] | None:
    """Return the non-package source-root prefix above `rel_path`'s top package.

    Returns `()` for flat-layout packages (`pkg/__init__.py` at repo root),
    `('src',)` for `src/pkg/__init__.py`, or `None` when no enclosing directory
    has `__init__.py`.
    """
    parts = Path(rel_path).parent.parts
    top_pkg_idx: int | None = None
    for i in range(len(parts), 0, -1):
        if (repo_root / Path(*parts[:i]) / cs.INIT_PY).is_file():
            top_pkg_idx = i - 1
        elif top_pkg_idx is not None:
            break
    return parts[:top_pkg_idx] if top_pkg_idx is not None else None


def _py_dotted_module(
    repo_root: Path, rel_path: str, project_name: str
) -> tuple[str, tuple[str, ...] | None]:
    dotted = _dotted_module(rel_path, project_name)
    src_root = _py_source_root_prefix(repo_root, rel_path)
    if src_root:
        prefix = ".".join(src_root) + "."
        if dotted.startswith(prefix):
            return dotted.removeprefix(prefix), src_root
    return dotted, src_root


def _resolve_py_relative(
    importer_path: str,
    module: str,
    *,
    src_root: tuple[str, ...] = (),
) -> str | None:
    """Resolve a Python relative module (`.old`, `..pkg.old`) to a dotted name."""
    dots = len(module) - len(module.lstrip("."))
    if dots == 0:
        return module
    rest = module[dots:]
    pkg_parts = list(Path(importer_path).parent.parts)
    if dots - 1 > len(pkg_parts):
        return None
    base = pkg_parts[: len(pkg_parts) - (dots - 1)]
    if src_root:
        if len(base) <= len(src_root) or tuple(base[: len(src_root)]) != src_root:
            return None
        base = base[len(src_root) :]
    if rest:
        base.extend(rest.split("."))
    return ".".join(base)


def _rebase_py_relative(
    repo_root: Path, src_rel: str, dst_rel: str, spelled: str
) -> str | None:
    """Rebase a relative Python import from `src_rel` to `dst_rel`.

    Uses the verified package source root when `__init__.py` identifies one
    (so `src/pkg/old.py` -> `src/pkg/sub/old.py` rewrites `.dep` to `pkg.dep`,
    never `src.pkg.dep`), or computes a relative import when both files stay
    inside the same namespace tree. Returns `None` when neither can be verified.
    """
    dots = len(spelled) - len(spelled.lstrip("."))
    src_pkg = list(Path(src_rel).parent.parts)
    if dots == 0 or dots - 1 > len(src_pkg):
        return None
    anchor = src_pkg[: len(src_pkg) - (dots - 1)]
    rest = spelled[dots:].split(".") if spelled[dots:] else []
    src_root = _py_source_root_prefix(repo_root, src_rel)
    if src_root is not None:
        if len(anchor) <= len(src_root) or tuple(anchor[: len(src_root)]) != src_root:
            return None
        target = anchor[len(src_root) :] + rest
        return ".".join(target) if target else None
    dst_pkg = list(Path(dst_rel).parent.parts)
    common = 0
    while (
        common < len(dst_pkg)
        and common < len(anchor)
        and dst_pkg[common] == anchor[common]
    ):
        common += 1
    if common == 0:
        return None
    up = len(dst_pkg) - common + 1
    return "." * up + ".".join(anchor[common:] + rest)


def _rewrite_py_from_parent(
    statement: str,
    parsed: tuple[str, str, str, str],
    old_leaf: str,
    new_mod: str,
    *,
    line_prefix: str = "",
) -> str | None:
    """Rewrite `from pkg import old [as alias]` while keeping local bindings."""
    lead, module, mid, raw_names = parsed
    names = raw_names.rstrip()
    tail = raw_names[len(names) :]
    _, open_deco, close_deco = _split_names(names)
    spans = _py_entry_spans(raw_names)
    entries = [raw_names[s:e] for s, e in spans]
    moved = [e for e in entries if _imported(e) == old_leaf]
    if not moved:
        return None
    kept = [e for e in entries if _imported(e) != old_leaf]
    new_parent, _, new_leaf = new_mod.rpartition(".")
    moved_stmts: list[str] = []
    for entry in moved:
        local = _local_name(entry)
        alias_tail = f" as {local}" if local != new_leaf else ""
        if new_parent:
            moved_stmts.append(f"{lead}{new_parent}{mid}{new_leaf}{alias_tail}")
        else:
            lead_indent = _indent_of(lead)
            moved_stmts.append(f"{lead_indent}import {new_leaf}{alias_tail}")
    shares_line = bool(line_prefix.strip())
    # Splitting a single-line compound statement (`if TYPE_CHECKING: from pkg import a, b`)
    # across newlines would drop the second statement outside the condition.
    if shares_line and (kept or len(moved_stmts) > 1):
        return None
    indent = ("" if shares_line else line_prefix) or _indent_of(
        statement.splitlines()[0]
    )
    if not kept:
        return (
            f"\n{indent}".join(
                s.lstrip() if i else s for i, s in enumerate(moved_stmts)
            )
            + tail
        )
    kept_stmt = f"{lead}{module}{mid}{open_deco}{', '.join(kept)}{close_deco}"
    rest = "".join(f"\n{indent}{s.lstrip()}" for s in moved_stmts)
    return f"{kept_stmt}{rest}{tail}"


def _has_py_as_clause(rest: str) -> bool:
    """Return True when `rest` after `import <module>` starts with `as <alias>`."""
    parts = rest.split(None, 2)
    return (
        len(parts) >= 2
        and parts[0] == "as"
        and parts[1].split("#", 1)[0].rstrip(",").isidentifier()
    )


def _rewrite_py_module_import(
    statement: str,
    importer_path: str,
    old_mod: str,
    new_mod: str,
    *,
    line_prefix: str = "",
    src_root: tuple[str, ...] = (),
) -> str | None:
    if parsed := _match_py_from(statement):
        lead, module, mid, names = parsed
        resolved = _resolve_py_relative(importer_path, module, src_root=src_root)
        if resolved == old_mod:
            return f"{lead}{new_mod}{mid}{names}"
        old_parent, _, old_leaf = old_mod.rpartition(".")
        if old_parent and resolved == old_parent:
            return _rewrite_py_from_parent(
                statement,
                parsed,
                old_leaf,
                new_mod,
                line_prefix=line_prefix,
            )
        return None
    if (m := _PY_IMPORT.match(statement)) and m.group("module") == old_mod:
        rest = m.group("rest")
        if _has_py_as_clause(rest):
            return f"{m.group('lead')}{new_mod}{rest}"
        # Bare top-level `import old` can preserve its local name via alias;
        # dotted `import pkg.old` cannot because callers write `pkg.old.x`.
        if "." not in old_mod:
            trailing = rest
            return f"{m.group('lead')}{new_mod} as {old_mod}{trailing}"
    return None


def _relative_js_path(importer_path: str, target_path: str) -> str:
    importer_dir = posixpath.dirname(importer_path) or "."
    rel = posixpath.relpath(target_path, importer_dir)
    if rel in {".", ".."} or rel.startswith("../"):
        return rel
    return f"./{rel}"


def _js_specifier_for(importer_path: str, target_path: str, old_spec: str) -> str:
    old_suffix = Path(old_spec).suffix
    dst_suffix = Path(target_path).suffix
    if old_suffix in _JS_RUNTIME_EXTENSIONS:
        raw = _relative_js_path(importer_path, target_path)
        stripped = _JS_TS_EXT_RE.sub("", raw)
        suffix = dst_suffix if dst_suffix in _JS_RUNTIME_EXTENSIONS else old_suffix
        return f"{stripped}{suffix}"
    if old_suffix in _TS_SOURCE_EXTENSIONS:
        raw = _relative_js_path(importer_path, target_path)
        stripped = _JS_TS_EXT_RE.sub("", raw)
        return f"{stripped}{dst_suffix}" if dst_suffix else stripped
    if old_spec == "./index" or old_spec.endswith("/index"):
        raw = _relative_js_path(importer_path, target_path)
        return _JS_TS_EXT_RE.sub("", raw)
    return _relative_specifier(importer_path, target_path)


def _rewrite_js_module_import(
    statement: str, importer_path: str, dest_path: str
) -> str | None:
    matches = list(_JS_SPEC.finditer(statement))
    if not matches:
        return None
    spec_match = matches[-1]
    old_spec = spec_match.group("spec")
    if not old_spec.startswith("."):
        return None
    new_spec = _js_specifier_for(importer_path, dest_path, old_spec)
    quote = spec_match.group("q")
    return (
        statement[: spec_match.start()]
        + f"{quote}{new_spec}{quote}"
        + statement[spec_match.end() :]
    )


def _rewrite_import_statement(
    language: cs.SupportedLanguage | None,
    statement: str,
    importer_path: str,
    old_dotted: str,
    new_dotted: str,
    dest_path: str,
    *,
    line_prefix: str = "",
    py_src_root: tuple[str, ...] = (),
) -> str | None:
    if language == cs.SupportedLanguage.PYTHON:
        return _rewrite_py_module_import(
            statement,
            importer_path,
            old_dotted,
            new_dotted,
            line_prefix=line_prefix,
            src_root=py_src_root,
        )
    if language in cs.JS_TS_LANGUAGES:
        return _rewrite_js_module_import(statement, importer_path, dest_path)
    return None


@dataclass(frozen=True)
class _ImportRewriteTarget:
    root: Path
    src_rel: str
    dst_rel: str
    old_dotted: str
    new_dotted: str
    py_src_root: tuple[str, ...]
    py_roots_mismatch: bool


def _rewrite_single_importer(
    patcher: Patcher,
    imp: graph_query.ImporterRow,
    target: _ImportRewriteTarget,
    seen_spans: set[tuple[str, int, int]],
) -> tuple[str | None, str | None]:
    """Queue one importer rewrite; return `(rewritten_file, unrewritable_site)`."""
    imp_path = imp["path"]
    line, col = imp["line"], imp["col"]
    end_line, end_col = imp["end_line"], imp["end_col"]
    if not imp_path or imp_path == target.src_rel:
        return None, None
    if line is None or col is None or end_line is None or end_col is None:
        return None, f"{imp_path}:{line or '?'}"
    span_key = (imp_path, line, col)
    if span_key in seen_spans:
        return None, None
    seen_spans.add(span_key)
    raw = patcher.source(imp_path)
    start = line_col_to_byte(raw, line, col)
    end = line_col_to_byte(raw, end_line, end_col)
    line_start = raw.rfind(b"\n", 0, start) + 1
    line_prefix = raw[line_start:start].decode(cs.ENCODING_UTF8, errors="replace")
    statement = raw[start:end].decode(cs.ENCODING_UTF8, errors="replace")
    language = get_language_for_extension(Path(imp_path).suffix)
    if language == cs.SupportedLanguage.PYTHON and target.py_roots_mismatch:
        return None, f"{imp_path}:{line}"
    imp_src_root = (
        (_py_source_root_prefix(target.root, imp_path) or target.py_src_root)
        if language == cs.SupportedLanguage.PYTHON
        else ()
    )
    updated = _rewrite_import_statement(
        language,
        statement,
        imp_path,
        target.old_dotted,
        target.new_dotted,
        target.dst_rel,
        line_prefix=line_prefix,
        py_src_root=imp_src_root,
    )
    if updated is None:
        return None, f"{imp_path}:{line}"
    if updated != statement:
        patcher.replace_span(imp_path, (start, end), updated)
        return imp_path, None
    return None, None


def _plan_import_rewrites(
    patcher: Patcher,
    fetch_all: QueryFn,
    project_name: str,
    src_rel: str,
    dst_rel: str,
    *,
    repo_root: Path | None = None,
) -> tuple[list[str], list[str]]:
    """Queue importer rewrites; return `(rewritten_files, unrewritable_sites)`."""
    old_qn = _indexed_module_qn(fetch_all, project_name, src_rel)
    root = (repo_root or patcher.repo_root).resolve()
    old_dotted, src_root = _py_dotted_module(root, src_rel, project_name)
    new_dotted, dst_root = _py_dotted_module(root, dst_rel, project_name)
    target = _ImportRewriteTarget(
        root=root,
        src_rel=src_rel,
        dst_rel=dst_rel,
        old_dotted=old_dotted,
        new_dotted=new_dotted,
        py_src_root=src_root or (),
        py_roots_mismatch=(
            get_language_for_extension(Path(src_rel).suffix)
            == cs.SupportedLanguage.PYTHON
            and bool(src_root)
            and dst_root != src_root
        ),
    )
    rewritten_files: set[str] = set()
    unrewritable: list[str] = []
    seen_spans: set[tuple[str, int, int]] = set()
    for imp in graph_query.importers(fetch_all, project_name, old_qn):
        rewritten, bad_site = _rewrite_single_importer(patcher, imp, target, seen_spans)
        if rewritten is not None:
            rewritten_files.add(rewritten)
        if bad_site is not None:
            unrewritable.append(bad_site)
    return sorted(rewritten_files), sorted(set(unrewritable))


def _js_require_spec_node(node: Node) -> Node | None:
    fn = node.child_by_field_name("function")
    args = node.child_by_field_name("arguments")
    if fn is None or fn.text != b"require" or args is None or not args.named_children:
        return None
    first = args.named_children[0]
    return first if first.type == "string" and first.text else None


def _rebase_js_moved_imports(
    raw: bytes, root: Node, src_rel: str, dst_rel: str
) -> bytes:
    """Rebase outgoing relative JS/TS imports inside a file moved across dirs."""
    src_dir = Path(src_rel).parent.as_posix()
    edits: list[SpanEdit] = []
    stack = [root]
    while stack:
        node = stack.pop()
        if node.type in ("import_statement", "export_statement"):
            source_node = node.child_by_field_name("source")
            if source_node is not None and source_node.text:
                _queue_js_rebase(source_node, src_dir, dst_rel, edits)
            continue
        if node.type == "call_expression":
            if (req_spec := _js_require_spec_node(node)) is not None:
                _queue_js_rebase(req_spec, src_dir, dst_rel, edits)
            continue
        stack.extend(reversed(node.children))
    return apply_span_edits(raw, edits) if edits else raw


def _queue_js_rebase(
    lit_node: Node, src_dir: str, dst_rel: str, edits: list[SpanEdit]
) -> None:
    text = (lit_node.text or b"").decode(cs.ENCODING_UTF8, errors="replace")
    m = _JS_SPEC.fullmatch(text)
    if m is None or not m.group("spec").startswith("."):
        return
    old_spec = m.group("spec")
    joined = posixpath.normpath(
        posixpath.join("" if src_dir == "." else src_dir, old_spec)
    )
    if joined.startswith(".."):
        return
    new_spec = _js_specifier_for(dst_rel, joined, old_spec)
    if new_spec != old_spec:
        quote = m.group("q")
        edits.append(
            SpanEdit(
                lit_node.start_byte,
                lit_node.end_byte,
                f"{quote}{new_spec}{quote}".encode(cs.ENCODING_UTF8),
            )
        )


def _py_relative_rebase_edit(
    repo_root: Path, node: Node, src_rel: str, dst_rel: str
) -> SpanEdit | None:
    rel_node = node.child_by_field_name("module_name")
    if rel_node is None or rel_node.type != "relative_import" or not rel_node.text:
        return None
    spelled = rel_node.text.decode(cs.ENCODING_UTF8, errors="replace")
    rebased = _rebase_py_relative(repo_root, src_rel, dst_rel, spelled)
    if not rebased:
        raise FileOpRefused(
            f"Move aborted: cannot verify Python import path for {src_rel!r} -> {dst_rel!r}; update imports manually or pass rewrite_imports=false"
        )
    if rebased == spelled:
        return None
    return SpanEdit(
        rel_node.start_byte,
        rel_node.end_byte,
        rebased.encode(cs.ENCODING_UTF8),
    )


def _rebase_py_moved_imports(
    repo_root: Path, raw: bytes, root: Node, src_rel: str, dst_rel: str
) -> bytes:
    """Rebase outgoing relative Python imports (`from .x import y`) safely."""
    edits: list[SpanEdit] = []
    stack = [root]
    while stack:
        node = stack.pop()
        if node.type == cs.TS_PY_IMPORT_FROM_STATEMENT:
            if (
                edit := _py_relative_rebase_edit(repo_root, node, src_rel, dst_rel)
            ) is not None:
                edits.append(edit)
            continue
        stack.extend(reversed(node.children))
    return apply_span_edits(raw, edits) if edits else raw


def _rebase_moved_file_bytes(
    repo_root: Path,
    raw: bytes,
    src_rel: str,
    dst_rel: str,
    parsers: dict[cs.SupportedLanguage, Parser],
) -> bytes:
    if Path(src_rel).parent == Path(dst_rel).parent:
        return raw
    language = get_language_for_extension(Path(src_rel).suffix)
    parser = parsers.get(language) if language is not None else None
    if language is None or parser is None:
        return raw
    root = parser.parse(raw).root_node
    if language in cs.JS_TS_LANGUAGES:
        return _rebase_js_moved_imports(raw, root, src_rel, dst_rel)
    if language == cs.SupportedLanguage.PYTHON:
        return _rebase_py_moved_imports(repo_root, raw, root, src_rel, dst_rel)
    return raw


def delete_file(
    ctx: FileOpContext,
    file_path: str,
    *,
    force: bool = False,
    dry_run: bool = False,
) -> DeleteFileReport:
    """Safely delete a file in one undoable transaction after live-usage checks."""
    rel, candidate = _validate_repo_file_path(
        ctx.repo_root, file_path, allow_sensitive=ctx.allow_sensitive
    )
    if candidate.is_dir():
        raise FileOpRefused(cs.FILE_OP_IS_DIR.format(path=rel))
    if not candidate.is_file():
        raise FileOpRefused(cs.FILE_OP_NOT_FOUND.format(path=rel))

    usages = (
        _collect_file_usages(ctx.fetch_all, ctx.project_name, rel)
        if ctx.fetch_all is not None and ctx.project_name is not None
        else []
    )
    if usages and not force:
        raise FileOpRefused(
            f"Refusing to delete {rel!r}: {len(usages)} live usage(s) remain; pass force=true to delete anyway",
            usages=usages,
        )

    tx = EditTransaction(ctx.repo_root, project=ctx.project_name)
    tx.stage(rel, None)
    if dry_run:
        diff = tx.diff()
        tx.rollback()
        return DeleteFileReport(
            path=rel,
            applied=False,
            transaction_id="",
            files=(rel,),
            diff=diff,
            usages=tuple(usages),
            message=f"Delete file {rel!r}",
        )
    outcome = tx.commit()
    return DeleteFileReport(
        path=rel,
        applied=outcome.applied,
        transaction_id=outcome.transaction_id,
        files=outcome.files,
        diff=outcome.diff,
        usages=tuple(usages),
        message=outcome.message,
    )


def _validate_move_paths(
    ctx: FileOpContext, source_path: str, dest_path: str, overwrite: bool
) -> tuple[str, Path, str]:
    src_rel, src_full = _validate_repo_file_path(
        ctx.repo_root, source_path, allow_sensitive=ctx.allow_sensitive
    )
    dst_rel, dst_full = _validate_repo_file_path(
        ctx.repo_root, dest_path, allow_sensitive=ctx.allow_sensitive
    )
    if src_rel == dst_rel:
        raise FileOpRefused(f"Source and destination paths are identical: {src_rel!r}")
    if dst_full.is_relative_to(src_full):
        raise FileOpRefused(
            f"Destination {dst_rel!r} cannot be inside source path {src_rel!r}"
        )
    if src_full.is_dir():
        raise FileOpRefused(cs.FILE_OP_IS_DIR.format(path=src_rel))
    if not src_full.is_file():
        raise FileOpRefused(cs.FILE_OP_NOT_FOUND.format(path=src_rel))
    if dst_full.is_dir():
        raise FileOpRefused(cs.FILE_OP_IS_DIR.format(path=dst_rel))
    if dst_full.exists() and not overwrite:
        raise FileOpRefused(
            f"Destination {dst_rel!r} already exists; pass overwrite=true to replace it"
        )
    return src_rel, src_full, dst_rel


def move_file(
    ctx: FileOpContext,
    source_path: str,
    dest_path: str,
    *,
    overwrite: bool = False,
    rewrite_imports: bool = True,
    dry_run: bool = False,
) -> MoveFileReport:
    """Atomically move or rename a file, optionally rewriting module imports."""
    src_rel, src_full, dst_rel = _validate_move_paths(
        ctx, source_path, dest_path, overwrite
    )

    raw = src_full.read_bytes()
    src_mode = _mode_of(src_full)
    parsers = dict(load_parsers()[0])
    patcher = Patcher(ctx.repo_root, parsers=parsers)
    rewritten: list[str] = []
    if rewrite_imports:
        raw = _rebase_moved_file_bytes(ctx.repo_root, raw, src_rel, dst_rel, parsers)
        if ctx.fetch_all is not None and ctx.project_name is not None:
            rewritten, unrewritable = _plan_import_rewrites(
                patcher,
                ctx.fetch_all,
                ctx.project_name,
                src_rel,
                dst_rel,
                repo_root=ctx.repo_root,
            )
            if unrewritable:
                raise FileOpRefused(
                    "Move aborted: cannot safely retarget import(s) in {sites}; update them manually or pass rewrite_imports=false".format(
                        sites=", ".join(unrewritable)
                    )
                )

    tx = EditTransaction(ctx.repo_root, project=ctx.project_name)
    results = patcher.stage_into(tx)
    broken = [k for k, r in results.items() if r.parses is False]
    if broken:
        tx.rollback()
        return MoveFileReport(
            source_path=src_rel,
            dest_path=dst_rel,
            rewritten_imports=tuple(rewritten),
            applied=False,
            transaction_id="",
            files=tuple(sorted([src_rel, dst_rel, *rewritten])),
            diff="",
            message="Move aborted: rewriting imports would leave {files} unparsable".format(
                files=", ".join(broken)
            ),
        )
    tx.stage(src_rel, None)
    tx.stage(dst_rel, raw, mode=src_mode)

    if dry_run:
        diff = tx.diff()
        tx.rollback()
        return MoveFileReport(
            source_path=src_rel,
            dest_path=dst_rel,
            rewritten_imports=tuple(rewritten),
            applied=False,
            transaction_id="",
            files=tuple(sorted([src_rel, dst_rel, *rewritten])),
            diff=diff,
            message=f"Move {src_rel!r} -> {dst_rel!r}",
        )
    outcome = tx.commit()
    return MoveFileReport(
        source_path=src_rel,
        dest_path=dst_rel,
        rewritten_imports=tuple(rewritten),
        applied=outcome.applied,
        transaction_id=outcome.transaction_id,
        files=outcome.files,
        diff=outcome.diff,
        message=outcome.message,
    )
