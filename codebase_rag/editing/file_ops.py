"""Transactional file lifecycle operations: `delete_file` and `move_file` (#3868)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import NamedTuple, TypedDict

from .. import constants as cs
from .. import cypher_queries as cq
from .. import graph_query
from ..graph_query import QueryFn
from ..language_spec import get_language_for_extension
from ..parser_loader import load_parsers
from ..sensitive_paths import is_git_internal, is_sensitive_path
from ..utils.path_utils import base_module_qn
from .imports import _JS_SPEC, _PY_IMPORT, _match_py_from, _relative_specifier
from .patcher import Patcher, line_col_to_byte
from .transaction import EditTransaction

_PY_AS_CLAUSE = re.compile(r"\s+as\s+\w+")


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
        raise FileOpRefused(cs.FILE_OP_OUTSIDE_ROOT.format(path=rel_path)) from error
    posix = inside.as_posix()
    if (
        not posix
        or posix == "."
        or posix in cs.CGR_STATE_FILENAMES
        or is_git_internal(candidate, resolved_root)
        or (not allow_sensitive and is_sensitive_path(candidate))
    ):
        raise FileOpRefused(cs.FILE_OP_RESTRICTED.format(path=posix or rel_path))
    return posix, candidate


def _collect_file_usages(
    fetch_all: QueryFn, project_name: str, rel_path: str
) -> list[FileUsage]:
    module_qn = base_module_qn(Path(rel_path), project_name)
    usages: list[FileUsage] = []
    seen: set[tuple[str, str, str | None, int | None, int | None]] = set()

    def record(usage: FileUsage) -> None:
        if usage["path"] == rel_path or usage["owner"] == module_qn:
            return
        if usage["owner"].startswith(f"{module_qn}{cs.SEPARATOR_DOT}"):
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
        if not isinstance(qn, str) or not qn:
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


def _rewrite_py_module_import(statement: str, old_mod: str, new_mod: str) -> str | None:
    if parsed := _match_py_from(statement):
        lead, module, mid, names = parsed
        if module == old_mod:
            return f"{lead}{new_mod}{mid}{names}"
        return None
    if (
        (m := _PY_IMPORT.match(statement))
        and m.group("module") == old_mod
        and _PY_AS_CLAUSE.search(m.group("rest"))
    ):
        return f"{m.group('lead')}{new_mod}{m.group('rest')}"
    return None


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
    new_spec = _relative_specifier(importer_path, dest_path)
    old_suffix = Path(old_spec).suffix
    if old_suffix in (".js", ".mjs", ".cjs", ".jsx") and not new_spec.endswith(
        old_suffix
    ):
        new_spec = f"{new_spec}{old_suffix}"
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
) -> str | None:
    if language == cs.SupportedLanguage.PYTHON:
        return _rewrite_py_module_import(statement, old_dotted, new_dotted)
    if language in cs.JS_TS_LANGUAGES:
        return _rewrite_js_module_import(statement, importer_path, dest_path)
    return None


def _plan_import_rewrites(
    patcher: Patcher,
    fetch_all: QueryFn,
    project_name: str,
    src_rel: str,
    dst_rel: str,
) -> list[str]:
    old_qn = base_module_qn(Path(src_rel), project_name)
    old_dotted = _dotted_module(src_rel, project_name)
    new_dotted = _dotted_module(dst_rel, project_name)
    rewritten_files: set[str] = set()
    seen_spans: set[tuple[str, int, int]] = set()
    for imp in graph_query.importers(fetch_all, project_name, old_qn):
        imp_path = imp["path"]
        line, col = imp["line"], imp["col"]
        end_line, end_col = imp["end_line"], imp["end_col"]
        if (
            not imp_path
            or imp_path == src_rel
            or line is None
            or col is None
            or end_line is None
            or end_col is None
        ):
            continue
        span_key = (imp_path, line, col)
        if span_key in seen_spans:
            continue
        seen_spans.add(span_key)
        raw = patcher.source(imp_path)
        start = line_col_to_byte(raw, line, col)
        end = line_col_to_byte(raw, end_line, end_col)
        statement = raw[start:end].decode(cs.ENCODING_UTF8, errors="replace")
        language = get_language_for_extension(Path(imp_path).suffix)
        updated = _rewrite_import_statement(
            language, statement, imp_path, old_dotted, new_dotted, dst_rel
        )
        if updated is not None and updated != statement:
            patcher.replace_span(imp_path, (start, end), updated)
            rewritten_files.add(imp_path)
    return sorted(rewritten_files)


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
            cs.FILE_OP_DELETE_HAS_USAGES.format(path=rel, count=len(usages)),
            usages=usages,
        )

    tx = EditTransaction(ctx.repo_root)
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
            message=cs.FILE_OP_DELETE_PLANNED.format(path=rel),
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
    src_rel, src_full = _validate_repo_file_path(
        ctx.repo_root, source_path, allow_sensitive=ctx.allow_sensitive
    )
    dst_rel, dst_full = _validate_repo_file_path(
        ctx.repo_root, dest_path, allow_sensitive=ctx.allow_sensitive
    )
    if src_rel == dst_rel:
        raise FileOpRefused(cs.FILE_OP_SAME_PATH.format(path=src_rel))
    if src_full.is_dir():
        raise FileOpRefused(cs.FILE_OP_IS_DIR.format(path=src_rel))
    if not src_full.is_file():
        raise FileOpRefused(cs.FILE_OP_NOT_FOUND.format(path=src_rel))
    if dst_full.is_dir():
        raise FileOpRefused(cs.FILE_OP_IS_DIR.format(path=dst_rel))
    if dst_full.exists() and not overwrite:
        raise FileOpRefused(cs.FILE_OP_DEST_EXISTS.format(path=dst_rel))

    raw = src_full.read_bytes()
    parsers = dict(load_parsers()[0])
    patcher = Patcher(ctx.repo_root, parsers=parsers)
    rewritten: list[str] = []
    if rewrite_imports and ctx.fetch_all is not None and ctx.project_name is not None:
        rewritten = _plan_import_rewrites(
            patcher, ctx.fetch_all, ctx.project_name, src_rel, dst_rel
        )

    tx = EditTransaction(ctx.repo_root)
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
            message=cs.FILE_OP_MOVE_PARSE_FAILED.format(files=", ".join(broken)),
        )
    tx.stage(src_rel, None)
    tx.stage(dst_rel, raw)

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
            message=cs.FILE_OP_MOVE_PLANNED.format(src=src_rel, dst=dst_rel),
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
