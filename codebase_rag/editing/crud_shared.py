"""Shared AST, indentation, import, and safety helpers for symbol CRUD (#3867)."""

from __future__ import annotations

import io
import tokenize
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

from loguru import logger
from tree_sitter import Node, Parser

from .. import constants as cs
from .. import cypher_queries as cq
from .. import graph_query
from ..graph_query import QueryFn
from ..graph_updater import ReingestAborted
from ..language_spec import (
    get_language_for_extension,
    language_family,
    own_extension_module_qn,
)
from ..parsers.notebook import is_notebook_path
from ..parsers.py.overloads import overload_spellings
from ..sensitive_paths import is_git_internal, is_sensitive_path
from ..utils.path_utils import (
    base_module_qn,
    declaration_extension,
    is_symlink_entry,
    module_stem,
)
from .contract import Expectation, Reingest, Verdict, measure, verify
from .crud_types import CrudRefused
from .move import _IMPORT_TYPES, _WRAPPERS, _definition_at, _line_end, _prologue_end
from .patcher import SpanEdit
from .rename import _name_token
from .transaction import TransactionConflict, undo_transaction

EDITABLE_LABELS = frozenset(
    {
        cs.NodeLabel.FUNCTION.value,
        cs.NodeLabel.METHOD.value,
        cs.NodeLabel.CLASS.value,
        cs.NodeLabel.INTERFACE.value,
        cs.NodeLabel.ENUM.value,
        cs.NodeLabel.TYPE.value,
        cs.NodeLabel.UNION.value,
    }
)

CLASS_CONTAINER_LABELS = frozenset(
    {
        cs.NodeLabel.CLASS.value,
        cs.NodeLabel.INTERFACE.value,
        cs.NodeLabel.ENUM.value,
    }
)

_DEFINITION_NODE_TYPES = frozenset(
    {
        "function_definition",
        "class_definition",
        "function_declaration",
        "generator_function_declaration",
        "method_definition",
        "class_declaration",
        "interface_declaration",
        "type_alias_declaration",
        "enum_declaration",
        "method_declaration",
        "constructor_declaration",
        "function_item",
        "struct_item",
        "enum_item",
        "trait_item",
        "type_item",
        "struct_declaration",
        "record_declaration",
        "struct_specifier",
        "class_specifier",
        "enum_specifier",
    }
)

_PACKAGE_PROLOGUE_TYPES = frozenset({"package_clause", "package_declaration"})
_LITERAL_NODE_SUBSTRINGS = ("string", "template_string", "raw_string")
_INDENT_FALLBACK = "    "
_BRACE_CLOSE = b"}"


def detect_newline(source: bytes) -> str:
    return "\r\n" if b"\r\n" in source else "\n"


def line_indent(source: bytes, byte_offset: int) -> str:
    line_start = source.rfind(b"\n", 0, byte_offset) + 1
    prefix = source[line_start:byte_offset]
    decoded = prefix.decode(cs.ENCODING_UTF8, errors="replace")
    return decoded[: len(decoded) - len(decoded.lstrip(" \t"))]


def _python_literal_continuation_lines(text: str) -> set[int]:
    """0-based line indices inside multiline Python string literals (after line 0)."""
    lines: set[int] = set()
    try:
        tokens = tokenize.generate_tokens(io.StringIO(text).readline)
        for tok in tokens:
            if tok.type != tokenize.STRING:
                continue
            start_line = tok.start[0] - 1
            end_line = tok.end[0] - 1
            if end_line > start_line:
                lines.update(range(start_line + 1, end_line + 1))
    except (tokenize.TokenError, IndentationError):
        pass
    return lines


def _ts_literal_continuation_lines(
    text: str,
    language: cs.SupportedLanguage | None,
    parsers: Mapping[cs.SupportedLanguage, Parser] | None,
) -> set[int]:
    if language is None or parsers is None:
        return set()
    parser = parsers.get(language)
    if parser is None:
        return set()
    root = parser.parse(text.encode(cs.ENCODING_UTF8)).root_node
    lines: set[int] = set()
    stack = [root]
    while stack:
        node = stack.pop()
        if any(sub in node.type for sub in _LITERAL_NODE_SUBSTRINGS):
            start_line = node.start_point[0]
            end_line = node.end_point[0]
            if end_line > start_line:
                lines.update(range(start_line + 1, end_line + 1))
            continue
        stack.extend(node.children)
    return lines


def _common_code_indent(lines: list[str], protected: set[int]) -> str:
    indents: list[str] = []
    for idx, line in enumerate(lines):
        if idx in protected or not line.strip():
            continue
        indents.append(line[: len(line) - len(line.lstrip(" \t"))])
    if not indents:
        return ""
    shortest = min(indents, key=len)
    for idx, ch in enumerate(shortest):
        if any(other[idx] != ch for other in indents):
            return shortest[:idx]
    return shortest


def reindent_block(
    text: str,
    indent: str,
    newline: str,
    *,
    language: cs.SupportedLanguage | None = None,
    parsers: Mapping[cs.SupportedLanguage, Parser] | None = None,
) -> str:
    """Reindent `text` to `indent` without mutating multiline literal content."""
    normalised = text.replace("\r\n", "\n").replace("\r", "\n").strip("\n")
    if language == cs.SupportedLanguage.PYTHON:
        protected = _python_literal_continuation_lines(normalised)
    elif language is not None and parsers is not None:
        protected = _ts_literal_continuation_lines(normalised, language, parsers)
    else:
        protected = _python_literal_continuation_lines(normalised)
    raw_lines = normalised.split("\n")
    common = _common_code_indent(raw_lines, protected)
    strip_len = len(common)
    out: list[str] = []
    for idx, line in enumerate(raw_lines):
        if idx in protected:
            out.append(line)
        elif line.strip():
            out.append(f"{indent}{line[strip_len:]}")
        else:
            out.append("")
    return newline.join(out)


def validate_repo_path(repo_root: Path, rel_path: str) -> str:
    resolved_root = repo_root.resolve()
    candidate = (resolved_root / rel_path).resolve()
    try:
        inside = candidate.relative_to(resolved_root)
    except (OSError, ValueError) as error:
        raise CrudRefused(cs.CRUD_TARGET_OUTSIDE_ROOT.format(path=rel_path)) from error
    posix = inside.as_posix()
    if (
        posix in cs.CGR_STATE_FILENAMES
        or is_git_internal(candidate, resolved_root)
        or is_sensitive_path(candidate)
    ):
        raise CrudRefused(cs.CRUD_TARGET_RESTRICTED.format(path=posix))
    return posix


def indexed_module_qn(fetch_all: QueryFn, project_name: str, rel_path: str) -> str:
    """Return the indexed Module qn for `rel_path`, falling back to `base_module_qn`."""
    prefix = f"{project_name}{cs.SEPARATOR_DOT}"
    owns = graph_query._owner_check(fetch_all, project_name)
    rows = fetch_all(
        cq.CYPHER_GRAPH_LOCATION_FILES,
        {cs.KEY_PROJECT_PREFIX: prefix, cs.CYPHER_PARAM_PATHS: [rel_path]},
    )
    for row in rows:
        qn = row.get(cs.KEY_QUALIFIED_NAME)
        if isinstance(qn, str) and qn and owns(qn):
            return qn
    return base_module_qn(Path(rel_path), project_name)


def _is_ts_js_implementation(filename: str) -> bool:
    return (
        Path(filename).suffix in cs.JS_TS_MODULE_EXTENSIONS
        and declaration_extension(filename) is None
    )


def _indexed_same_stem_siblings(
    fetch_all: QueryFn, project_name: str, repo_root: Path, rel_path: str
) -> dict[str, str]:
    """Return `{rel_path: module_qn}` for indexed non-symlink same-stem siblings."""
    full = repo_root / rel_path
    package_names = (*cs.PY_PACKAGE_INIT_FILES, cs.MOD_RS)
    if full.name in package_names or not full.parent.is_dir():
        return {}
    stem = module_stem(full.name)
    parent_rel = Path(rel_path).parent
    try:
        entries = list(full.parent.iterdir())
    except OSError:
        return {}
    candidates = [
        (parent_rel / entry.name).as_posix()
        for entry in entries
        if entry.name != full.name
        and entry.name not in package_names
        and module_stem(entry.name) == stem
        and not is_symlink_entry(entry)
        and entry.is_file()
    ]
    if not candidates:
        return {}
    prefix = f"{project_name}{cs.SEPARATOR_DOT}"
    owns = graph_query._owner_check(fetch_all, project_name)
    rows = fetch_all(
        cq.CYPHER_GRAPH_LOCATION_FILES,
        {cs.KEY_PROJECT_PREFIX: prefix, cs.CYPHER_PARAM_PATHS: candidates},
    )
    return {
        path: qn
        for row in rows
        if isinstance((path := row.get(cs.KEY_PATH)), str)
        and isinstance((qn := row.get(cs.KEY_QUALIFIED_NAME)), str)
        and qn
        and owns(qn)
    }


def _resolve_sibling_module_qn(
    full: Path, base_qn: str, siblings: dict[str, str]
) -> tuple[str, bool]:
    """Resolve module_qn and sibling-disambiguation flag against indexed siblings."""
    lang = get_language_for_extension(full.suffix)
    my_family = language_family(lang) if lang is not None else None
    cross_lang = [
        p
        for p in siblings
        if (sl := get_language_for_extension(Path(p).suffix)) is not None
        and language_family(sl) != my_family
    ]
    if cross_lang:
        return own_extension_module_qn(base_qn, full.name), True
    decl_siblings = [p for p in siblings if declaration_extension(Path(p).name)]
    impl_siblings = [p for p in siblings if p not in decl_siblings]
    if decl := declaration_extension(full.name):
        if any(_is_ts_js_implementation(Path(p).name) for p in impl_siblings):
            return f"{base_qn}{cs.SEPARATOR_DOT}{decl.lstrip(cs.SEPARATOR_DOT)}", False
        decl_names = sorted([full.name, *(Path(p).name for p in decl_siblings)])
        if decl_names[0] == full.name:
            return base_qn, any(siblings[p] == base_qn for p in decl_siblings)
        return (
            f"{base_qn}{cs.SEPARATOR_DOT}{full.suffix.lstrip(cs.SEPARATOR_DOT)}",
            False,
        )
    yields_decl = _is_ts_js_implementation(full.name) and any(
        siblings[p] == base_qn for p in decl_siblings
    )
    same_family_names = sorted([full.name, *(Path(p).name for p in impl_siblings)])
    if same_family_names[0] == full.name:
        rekeys_impl = any(siblings[p] == base_qn for p in impl_siblings)
        return base_qn, yields_decl or rekeys_impl
    return (
        f"{base_qn}{cs.SEPARATOR_DOT}{full.suffix.lstrip(cs.SEPARATOR_DOT)}",
        yields_decl,
    )


def predicted_new_module_qn(
    fetch_all: QueryFn, project_name: str, repo_root: Path, rel_path: str
) -> tuple[str, bool]:
    """Predict the Module qn `GraphUpdater` will assign to a new file `rel_path`.

    Mirrors `DefinitionProcessor._disambiguate_module_qn` and scoped flux-stem
    reconciliation against indexed siblings (honoring project ignore/exclude
    filters) so collision checks and postcondition verification agree with the
    indexer for cross-language stems, `.d.ts`/`.ts` pairs, same-family stems,
    and notebooks. Returns `(module_qn, sibling_disambiguation)`.
    """
    full = repo_root / rel_path
    base_qn = base_module_qn(Path(rel_path), project_name)
    if is_notebook_path(full):
        module_qn = own_extension_module_qn(base_qn, full.name)
        siblings: dict[str, str] = {}
        disambiguates = False
    else:
        siblings = _indexed_same_stem_siblings(
            fetch_all, project_name, repo_root, rel_path
        )
        module_qn, disambiguates = _resolve_sibling_module_qn(full, base_qn, siblings)
    existing = graph_query.definition(fetch_all, project_name, module_qn, None)
    if (
        existing["found"]
        and existing["path"] != rel_path
        and existing["path"] not in siblings
    ):
        module_qn = (
            f"{module_qn}{cs.SEPARATOR_DOT}{full.suffix.lstrip(cs.SEPARATOR_DOT)}"
        )
    return module_qn, disambiguates


def parse_source(
    path: str, source: bytes, parsers: Mapping[cs.SupportedLanguage, Parser]
) -> tuple[cs.SupportedLanguage, Node]:
    language = get_language_for_extension(Path(path).suffix)
    parser = parsers.get(language) if language is not None else None
    if language is None or parser is None:
        raise CrudRefused(cs.CRUD_UNSUPPORTED_EXTENSION.format(path=path))
    return language, parser.parse(source).root_node


def _node_matches_identity(node: Node, bare: str) -> bool:
    extracted = _extract_name_from_node(node)
    return extracted is not None and extracted == bare


def find_definition_node(
    root: Node,
    source: bytes,
    language: cs.SupportedLanguage | None,
    start_line: int,
    end_line: int,
    name: str,
    *,
    start_col: int | None = None,
) -> Node | None:
    bare = name.split("(", maxsplit=1)[0]
    token = _name_token(
        source, language, start_line, end_line, bare, start_col=start_col
    )
    if token is not None and (node := _definition_at(root, *token)) is not None:
        if _node_matches_identity(node, bare):
            return node
    return _node_by_line_span(root, start_line, end_line, bare, start_col)


def _node_by_line_span(
    root: Node,
    start_line: int,
    end_line: int,
    bare: str,
    start_col: int | None,
) -> Node | None:
    target_start = start_line - 1
    target_end = end_line - 1
    matches: list[Node] = []
    stack = [root]
    while stack:
        node = stack.pop()
        if (
            node.type in _DEFINITION_NODE_TYPES
            and node.start_point[0] == target_start
            and node.end_point[0] == target_end
            and _node_matches_identity(node, bare)
        ):
            matches.append(node)
        if node.start_point[0] <= target_start and node.end_point[0] >= target_end:
            stack.extend(reversed(node.children))
    if not matches:
        return None
    if start_col is not None:
        col_matches = [
            m
            for m in matches
            if m.start_point[1] == start_col
            or outer_definition_node(m).start_point[1] == start_col
        ]
        if len(col_matches) == 1:
            return col_matches[0]
        if len(col_matches) > 1:
            return None
    return matches[0] if len(matches) == 1 else None


def outer_definition_node(node: Node) -> Node:
    if node.parent is not None and node.parent.type in _WRAPPERS:
        return node.parent
    return node


def _extract_name_from_node(node: Node) -> str | None:
    named = node.child_by_field_name(cs.FIELD_NAME)
    if named is not None and named.text:
        return named.text.decode(cs.ENCODING_UTF8, errors="replace")
    declarator = node.child_by_field_name(cs.FIELD_DECLARATOR)
    while declarator is not None:
        if declarator.type == cs.TS_IDENTIFIER and declarator.text:
            return declarator.text.decode(cs.ENCODING_UTF8, errors="replace")
        declarator = declarator.child_by_field_name(cs.FIELD_DECLARATOR)
    return None


_BRACE_CLASS_LANGUAGES = frozenset(
    {
        cs.SupportedLanguage.JS,
        cs.SupportedLanguage.TS,
        cs.SupportedLanguage.TSX,
        cs.SupportedLanguage.JAVA,
        cs.SupportedLanguage.CSHARP,
        cs.SupportedLanguage.CPP,
        cs.SupportedLanguage.PHP,
        cs.SupportedLanguage.DART,
        cs.SupportedLanguage.SCALA,
    }
)


def _wrap_snippet_for_class(
    snippet: str,
    language: cs.SupportedLanguage,
    parsers: Mapping[cs.SupportedLanguage, Parser] | None = None,
) -> str:
    if language == cs.SupportedLanguage.PYTHON:
        indented = reindent_block(
            snippet, _INDENT_FALLBACK, "\n", language=language, parsers=parsers
        )
        return f"class _Probe:\n{indented}\n"
    if language in _BRACE_CLASS_LANGUAGES:
        return f"class _Probe {{\n{snippet}\n}}\n"
    return snippet


def _unwrap_definition_node(node: Node) -> Node:
    if node.type not in _WRAPPERS:
        return node
    inner = node.child_by_field_name(cs.FIELD_DECLARATION) or node.child_by_field_name(
        cs.FIELD_DEFINITION
    )
    if inner is not None:
        return inner
    for sub in node.named_children:
        if sub.type in _DEFINITION_NODE_TYPES:
            return sub
    return node


def _first_class_body(root: Node) -> Node:
    for child in root.named_children:
        if (body := child.child_by_field_name(cs.FIELD_BODY)) is not None:
            return body
    return root


_VAR_DECL_NODE_TYPES = frozenset(
    {
        cs.TS_LEXICAL_DECLARATION,
        cs.TS_VARIABLE_DECLARATION,
    }
)


def _extract_var_declarator_names(node: Node) -> list[str]:
    names: list[str] = []
    for child in node.named_children:
        if child.type == "variable_declarator" and (
            name := _extract_name_from_node(child)
        ):
            names.append(name)
    return names


def _python_overload_spellings(
    parser: Parser,
    snippet_root: Node,
    existing_root: Node | None,
    extra_imports: Sequence[str],
) -> frozenset[str]:
    spellings = set(overload_spellings(snippet_root))
    if existing_root is not None:
        spellings.update(overload_spellings(existing_root))
    cleaned = [line.strip() for line in extra_imports if line.strip()]
    if cleaned:
        imp_root = parser.parse("\n".join(cleaned).encode(cs.ENCODING_UTF8)).root_node
        spellings.update(overload_spellings(imp_root))
    return frozenset(spellings)


def _snippet_definition_role(
    child: Node,
    target: Node,
    name: str,
    language: cs.SupportedLanguage,
    overload_names: frozenset[str] = frozenset(),
) -> str:
    """Classify a top-level snippet definition as primary, overload, setter, or deleter."""
    if (
        language == cs.SupportedLanguage.PYTHON
        and child.type == cs.TS_PY_DECORATED_DEFINITION
    ):
        for piece in child.named_children:
            if piece.type != cs.TS_PY_DECORATOR or not piece.text:
                continue
            dec = (
                piece.text.decode(cs.ENCODING_UTF8, errors="replace")
                .lstrip("@")
                .strip()
            )
            if dec in overload_names or dec == "overload" or dec.endswith(".overload"):
                return "overload"
            if dec == f"{name}.setter":
                return "setter"
            if dec == f"{name}.deleter":
                return "deleter"
    if language in (
        cs.SupportedLanguage.TS,
        cs.SupportedLanguage.TSX,
    ) and target.type in ("function_signature", "method_signature"):
        return "overload"
    return "primary"


def _record_snippet_definition(
    name: str,
    role: str,
    names: list[str],
    primary_seen: set[str],
    overload_order: list[str],
    seen_accessors: set[tuple[str, str]],
) -> None:
    if role == "overload":
        if name not in overload_order:
            overload_order.append(name)
        return
    if role in ("setter", "deleter"):
        if (name, role) in seen_accessors:
            names.append(name)
            return
        seen_accessors.add((name, role))
        if name not in primary_seen:
            names.append(name)
            primary_seen.add(name)
        return
    names.append(name)
    primary_seen.add(name)


def defined_names_in_snippet(
    snippet: str,
    language: cs.SupportedLanguage,
    parsers: Mapping[cs.SupportedLanguage, Parser],
    *,
    inside_class: bool = False,
    existing_root: Node | None = None,
    extra_imports: Sequence[str] = (),
) -> list[str]:
    parser = parsers.get(language)
    if parser is None:
        return []
    sample = (
        _wrap_snippet_for_class(snippet, language, parsers) if inside_class else snippet
    )
    root = parser.parse(sample.encode(cs.ENCODING_UTF8)).root_node
    overload_names = (
        _python_overload_spellings(parser, root, existing_root, extra_imports)
        if language == cs.SupportedLanguage.PYTHON
        else frozenset()
    )
    container = _first_class_body(root) if inside_class else root
    names: list[str] = []
    primary_seen: set[str] = set()
    overload_order: list[str] = []
    seen_accessors: set[tuple[str, str]] = set()
    for child in container.named_children:
        target = _unwrap_definition_node(child)
        if target.type in _DEFINITION_NODE_TYPES and (
            name := _extract_name_from_node(target)
        ):
            role = _snippet_definition_role(
                child, target, name, language, overload_names
            )
            _record_snippet_definition(
                name, role, names, primary_seen, overload_order, seen_accessors
            )
        elif target.type in _VAR_DECL_NODE_TYPES:
            for vname in _extract_var_declarator_names(target):
                names.append(vname)
                primary_seen.add(vname)
    names.extend(name for name in overload_order if name not in primary_seen)
    return names


_TOP_LEVEL_IMPORT_TYPES = _IMPORT_TYPES | frozenset(
    {
        "import_declaration",
        "use_declaration",
        "using_directive",
    }
)


def _is_top_level_import(node: Node) -> bool:
    if node.type in _TOP_LEVEL_IMPORT_TYPES:
        return True
    if node.type in _VAR_DECL_NODE_TYPES and node.text:
        return b"require(" in node.text
    return False


def _top_level_import_texts(root: Node, *, before_byte: int | None = None) -> set[str]:
    texts: set[str] = set()
    for child in root.children:
        if before_byte is not None and child.end_byte > before_byte:
            break
        if _is_top_level_import(child) and child.text:
            texts.add(child.text.decode(cs.ENCODING_UTF8, errors="replace").strip())
    return texts


def _import_anchor(source: bytes, root: Node, before_byte: int | None = None) -> int:
    prologue = _prologue_end(source, root)
    for child in root.children:
        if child.type in _PACKAGE_PROLOGUE_TYPES and (
            before_byte is None or child.end_byte <= before_byte
        ):
            prologue = max(prologue, _line_end(source, child))
    last_import = 0
    for child in root.children:
        if before_byte is not None and child.end_byte > before_byte:
            break
        if _is_top_level_import(child):
            last_import = _line_end(source, child)
    return last_import or prologue


def import_insertion_edit(
    source: bytes,
    root: Node,
    imports: Sequence[str],
    newline: str,
    *,
    before_byte: int | None = None,
    language: cs.SupportedLanguage | None = None,
) -> SpanEdit | None:
    cleaned = [line.strip() for line in imports if line.strip()]
    if not cleaned:
        return None
    # Only Python executes top-level imports sequentially where a later import
    # is out of scope for earlier definitions while repeating it is legal. In
    # JS/TS (`const x = require(...)` / `import`), Go, Rust, etc., duplicating
    # an existing top-level binding breaks module loading or compilation.
    dedup_before = before_byte if language == cs.SupportedLanguage.PYTHON else None
    existing = _top_level_import_texts(root, before_byte=dedup_before)
    missing = [line for line in cleaned if line not in existing]
    if not missing:
        return None
    at = _import_anchor(source, root, before_byte=before_byte)
    payload = newline.join(missing) + newline
    if at > 0 and not source[:at].endswith(b"\n"):
        payload = newline + payload
    return SpanEdit(at, at, payload.encode(cs.ENCODING_UTF8))


def class_member_indent(source: bytes, class_node: Node, body: Node) -> str:
    for child in body.named_children:
        if child.type == cs.TS_COMMENT:
            continue
        # An inline body like `class Empty: pass` shares the header line, so
        # its line indent is the class indent rather than a member indent.
        if child.start_point[0] == class_node.start_point[0]:
            break
        return line_indent(source, child.start_byte)
    return line_indent(source, class_node.start_byte) + _INDENT_FALLBACK


def _python_class_insertion_edit(
    source: bytes,
    class_node: Node,
    body: Node,
    snippet: str,
    newline: str,
    parsers: Mapping[cs.SupportedLanguage, Parser] | None = None,
) -> SpanEdit:
    indent = class_member_indent(source, class_node, body)
    formatted = reindent_block(
        snippet,
        indent,
        newline,
        language=cs.SupportedLanguage.PYTHON,
        parsers=parsers,
    )
    stmts = [c for c in body.named_children if c.type != cs.TS_COMMENT]
    if len(stmts) == 1 and stmts[0].type == "pass_statement":
        line_start = source.rfind(b"\n", 0, stmts[0].start_byte) + 1
        line_end = source.find(b"\n", stmts[0].end_byte)
        end = len(source) if line_end < 0 else line_end + 1
        if source[line_start : stmts[0].start_byte].strip():
            # Inline `class Empty: pass`: preserve the class header up to `:`.
            colon = source.rfind(b":", class_node.start_byte, stmts[0].start_byte)
            replace_from = colon + 1 if colon >= 0 else stmts[0].start_byte
            payload = f"{newline}{formatted}{newline}"
            return SpanEdit(replace_from, end, payload.encode(cs.ENCODING_UTF8))
        return SpanEdit(line_start, end, (formatted + newline).encode(cs.ENCODING_UTF8))
    line_end = source.find(b"\n", body.end_byte)
    pos = len(source) if line_end < 0 else line_end + 1
    prefix = newline if pos > 0 and source[:pos].endswith(b"\n") else newline * 2
    return SpanEdit(pos, pos, (prefix + formatted + newline).encode(cs.ENCODING_UTF8))


def class_insertion_edit(
    source: bytes,
    language: cs.SupportedLanguage,
    class_node: Node,
    snippet: str,
    newline: str,
    *,
    parsers: Mapping[cs.SupportedLanguage, Parser] | None = None,
) -> SpanEdit:
    """Build the `SpanEdit` that inserts `snippet` as a member of `class_node`."""
    body = class_node.child_by_field_name(cs.FIELD_BODY)
    if body is None:
        raise CrudRefused(cs.CRUD_NO_CLASS_BODY.format(qn="", path=""))
    if language == cs.SupportedLanguage.PYTHON:
        return _python_class_insertion_edit(
            source, class_node, body, snippet, newline, parsers
        )
    indent = class_member_indent(source, class_node, body)
    formatted = reindent_block(
        snippet, indent, newline, language=language, parsers=parsers
    )
    close_brace = source.rfind(_BRACE_CLOSE, body.start_byte, body.end_byte)
    if close_brace < 0:
        raise CrudRefused(cs.CRUD_NO_CLASS_BODY.format(qn="", path=""))
    line_start = source.rfind(b"\n", 0, close_brace) + 1
    if source[line_start:close_brace].strip():
        # Single-line brace body like `class Foo {}`: split across lines before `}`.
        class_indent = line_indent(source, class_node.start_byte)
        payload = f"{newline}{formatted}{newline}{class_indent}"
        return SpanEdit(close_brace, close_brace, payload.encode(cs.ENCODING_UTF8))
    prefix = (
        newline
        if line_start > 0 and source[:line_start].endswith(b"\n")
        else newline * 2
    )
    return SpanEdit(
        line_start, line_start, (prefix + formatted + newline).encode(cs.ENCODING_UTF8)
    )


class CrudEnforced(NamedTuple):
    """Postcondition outcome for a CRUD operation."""

    applied: bool
    message: str
    verdict: Verdict | None
    graph_incomplete: bool = False
    rollback_failed: bool = False


class CrudEnforcementContext(NamedTuple):
    """Inputs for verifying and (when strict) rolling back a committed CRUD edit."""

    files: tuple[str, ...]
    transaction_id: str
    message: str
    expectation: Expectation
    fetch_all: QueryFn
    project: str
    repo_root: Path
    reingest: Reingest
    failure_template: str
    strict: bool = True


def _try_undo_crud(repo_root: Path, transaction_id: str) -> str | None:
    """Attempt to undo `transaction_id`; return error text on failure, else None."""
    try:
        outcome = undo_transaction(repo_root, transaction_id)
    except TransactionConflict as conflict:
        logger.warning(str(conflict))
        return str(conflict)
    return None if outcome.applied else outcome.message


def _handle_unmeasured_crud(
    ctx: CrudEnforcementContext, error: Exception
) -> CrudEnforced:
    pre_write = isinstance(error, ReingestAborted)
    if not ctx.strict:
        unmeasured = cs.EDIT_CONTRACT_UNMEASURED.format(error=error)
        logger.warning(unmeasured)
        # Disk changed while the graph was not updated: signal recovery.
        return CrudEnforced(True, unmeasured, None, graph_incomplete=True)
    undo_err = _try_undo_crud(ctx.repo_root, ctx.transaction_id)
    if undo_err is not None:
        msg = cs.CRUD_UNMEASURED_ROLLBACK_REFUSED.format(
            error=error, rollback_error=undo_err
        )
        logger.warning(msg)
        return CrudEnforced(
            True, msg, None, graph_incomplete=True, rollback_failed=True
        )
    if pre_write:
        # Files were restored to match the untouched graph.
        return CrudEnforced(
            False,
            cs.CRUD_UNMEASURED_ROLLED_BACK.format(error=error),
            None,
            graph_incomplete=False,
        )
    try:
        ctx.reingest(list(ctx.files))
    except Exception as reingest_err:  # noqa: BLE001
        msg = cs.EDIT_ROLLBACK_UNMEASURED.format(reasons=str(error), error=reingest_err)
        logger.warning(msg)
        return CrudEnforced(False, msg, None, graph_incomplete=True)
    return CrudEnforced(
        False,
        cs.CRUD_UNMEASURED_ROLLED_BACK.format(error=error),
        None,
        graph_incomplete=False,
    )


def enforce_crud(ctx: CrudEnforcementContext) -> CrudEnforced:
    """Measure and enforce (or advisably attach) the postcondition for a CRUD edit."""
    try:
        delta = measure(
            ctx.fetch_all, ctx.project, ctx.repo_root, ctx.files, ctx.reingest
        )
    except Exception as error:  # noqa: BLE001
        return _handle_unmeasured_crud(ctx, error)
    verdict = verify(ctx.expectation, delta)
    if verdict.ok or not ctx.strict:
        return CrudEnforced(True, ctx.message, verdict)
    reasons = "; ".join(verdict.failures)
    undo_err = _try_undo_crud(ctx.repo_root, ctx.transaction_id)
    if undo_err is not None:
        return CrudEnforced(
            True,
            cs.EDIT_ROLLBACK_REFUSED.format(reasons=reasons, error=undo_err),
            verdict,
            rollback_failed=True,
        )
    try:
        ctx.reingest(list(ctx.files))
    except Exception as error:  # noqa: BLE001
        unmeasured = cs.EDIT_ROLLBACK_UNMEASURED.format(reasons=reasons, error=error)
        logger.warning(unmeasured)
        return CrudEnforced(False, unmeasured, verdict, graph_incomplete=True)
    return CrudEnforced(False, ctx.failure_template.format(reasons=reasons), verdict)
