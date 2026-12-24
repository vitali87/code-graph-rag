"""Shared AST, indentation, import, and safety helpers for symbol CRUD (#3867)."""

from __future__ import annotations

import io
import tokenize
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

from loguru import logger
from tree_sitter import Node, Parser

from .. import checkout_state, graph_query
from .. import constants as cs
from .. import cypher_queries as cq
from ..config import load_ignore_patterns
from ..graph_query import QueryFn
from ..graph_updater import (
    ReingestAborted,
    _load_exclusion_state,
    _load_project_stamps,
)
from ..language_spec import (
    get_language_for_extension,
    language_family,
    own_extension_module_qn,
)
from ..parser_loader import load_parsers
from ..parsers.notebook import is_notebook_path
from ..parsers.py.overloads import _overload_stubs
from ..sensitive_paths import is_git_internal, is_sensitive_path
from ..types_defs import ReingestReport
from ..utils.path_utils import (
    base_module_qn,
    declaration_extension,
    is_symlink_entry,
    module_stem,
    should_skip_path,
)
from .contract import (
    Expectation,
    PostconditionContext,
    PostconditionHooks,
    PostconditionMessages,
    PostconditionOutcome,
    Reingest,
    Verdict,
    enforce_postcondition,
    measure,
    reingest_after_rollback,
    verify,
)
from .crud_types import CrudRefused
from .move import _IMPORT_TYPES, _WRAPPERS, _definition_at, _line_end, _prologue_end
from .patcher import Patcher, SpanEdit
from .rename import _name_token
from .transaction import EditTransaction, TransactionConflict, undo_transaction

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
        raise CrudRefused(
            f"Target path {rel_path!r} is outside the repository root"
        ) from error
    posix = inside.as_posix()
    if (
        posix in cs.CGR_STATE_FILENAMES
        or is_git_internal(candidate, resolved_root)
        or is_sensitive_path(candidate)
    ):
        raise CrudRefused(f"Refusing to edit restricted or sensitive path {posix!r}")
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


def _project_ignore_filters(
    repo_root: Path, project_name: str
) -> tuple[frozenset[str] | None, frozenset[str] | None]:
    ignore = load_ignore_patterns(repo_root)
    exclude = set(ignore.exclude)
    unignore = set(ignore.unignore)
    stamp_path = checkout_state.state_dir(repo_root) / cs.EXCLUSION_STATE_FILENAME
    stamp = _load_project_stamps(stamp_path).get(project_name)
    if stamp is None:
        top = _load_exclusion_state(stamp_path)
        if top is not None and top.get("project") in (None, project_name):
            stamp = top
    if stamp is not None:
        if isinstance((exc := stamp.get("exclude")), list):
            exclude.update(exc)
        if isinstance((un := stamp.get("unignore")), list):
            unignore.update(un)
    return frozenset(exclude) or None, frozenset(unignore) or None


def _is_eligible_sibling_entry(
    entry: Path,
    target_name: str,
    stem: str,
    repo_root: Path,
    filters: tuple[frozenset[str] | None, frozenset[str] | None],
) -> bool:
    package_names = (*cs.PY_PACKAGE_INIT_FILES, cs.MOD_RS)
    if (
        entry.name == target_name
        or entry.name in package_names
        or module_stem(entry.name) != stem
        or is_symlink_entry(entry)
        or not entry.is_file()
    ):
        return False
    # Notebooks always carry their extension (`proj.name.ipynb`) and never
    # compete with source modules for the bare module name (issue #2480).
    if is_notebook_path(entry) or get_language_for_extension(entry.suffix) is None:
        return False
    exclude, unignore = filters
    return not should_skip_path(entry, repo_root, exclude, unignore, is_file=True)


def _eligible_same_stem_siblings(
    fetch_all: QueryFn, project_name: str, repo_root: Path, rel_path: str
) -> dict[str, str | None]:
    """Return `{rel_path: indexed_module_qn_or_None}` for eligible on-disk siblings."""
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
    filters = _project_ignore_filters(repo_root, project_name)
    candidates = [
        (parent_rel / entry.name).as_posix()
        for entry in entries
        if _is_eligible_sibling_entry(entry, full.name, stem, repo_root, filters)
    ]
    if not candidates:
        return {}
    prefix = f"{project_name}{cs.SEPARATOR_DOT}"
    owns = graph_query._owner_check(fetch_all, project_name)
    rows = fetch_all(
        cq.CYPHER_GRAPH_LOCATION_FILES,
        {cs.KEY_PROJECT_PREFIX: prefix, cs.CYPHER_PARAM_PATHS: candidates},
    )
    indexed = {
        path: qn
        for row in rows
        if isinstance((path := row.get(cs.KEY_PATH)), str)
        and isinstance((qn := row.get(cs.KEY_QUALIFIED_NAME)), str)
        and qn
        and owns(qn)
    }
    return {path: indexed.get(path) for path in candidates}


def _resolve_declaration_sibling_qn(
    full: Path,
    base_qn: str,
    decl: str,
    siblings: dict[str, str | None],
    decl_siblings: list[str],
    impl_siblings: list[str],
) -> tuple[str, bool, frozenset[str]]:
    if any(_is_ts_js_implementation(Path(p).name) for p in impl_siblings):
        return (
            f"{base_qn}{cs.SEPARATOR_DOT}{decl.lstrip(cs.SEPARATOR_DOT)}",
            False,
            frozenset(),
        )
    decl_names = sorted([full.name, *(Path(p).name for p in decl_siblings)])
    if decl_names[0] == full.name:
        owners = frozenset(p for p in decl_siblings if siblings[p] == base_qn)
        return base_qn, bool(owners), owners
    return (
        f"{base_qn}{cs.SEPARATOR_DOT}{full.suffix.lstrip(cs.SEPARATOR_DOT)}",
        False,
        frozenset(),
    )


def _resolve_impl_sibling_qn(
    full: Path,
    base_qn: str,
    siblings: dict[str, str | None],
    decl_siblings: list[str],
    impl_siblings: list[str],
) -> tuple[str, bool, frozenset[str]]:
    decl_owners = (
        frozenset(p for p in decl_siblings if siblings[p] == base_qn)
        if _is_ts_js_implementation(full.name)
        else frozenset()
    )
    same_family_names = sorted([full.name, *(Path(p).name for p in impl_siblings)])
    if same_family_names[0] == full.name:
        impl_owners = frozenset(p for p in impl_siblings if siblings[p] == base_qn)
        owners = decl_owners | impl_owners
        return base_qn, bool(owners), owners
    return (
        f"{base_qn}{cs.SEPARATOR_DOT}{full.suffix.lstrip(cs.SEPARATOR_DOT)}",
        bool(decl_owners),
        frozenset(),
    )


def _has_cross_language_sibling(full: Path, siblings: dict[str, str | None]) -> bool:
    lang = get_language_for_extension(full.suffix)
    my_family = language_family(lang) if lang is not None else None
    return any(
        (sl := get_language_for_extension(Path(p).suffix)) is not None
        and language_family(sl) != my_family
        for p in siblings
    )


def _resolve_sibling_module_qn(
    full: Path, base_qn: str, siblings: dict[str, str | None]
) -> tuple[str, bool, frozenset[str]]:
    """Resolve `(module_qn, sibling_disambiguation, rekeyed_owners)`."""
    if _has_cross_language_sibling(full, siblings):
        return (
            own_extension_module_qn(base_qn, full.name),
            any(siblings[p] == base_qn for p in siblings),
            frozenset(),
        )
    decl_siblings = [p for p in siblings if declaration_extension(Path(p).name)]
    impl_siblings = [p for p in siblings if p not in decl_siblings]
    if decl := declaration_extension(full.name):
        return _resolve_declaration_sibling_qn(
            full, base_qn, decl, siblings, decl_siblings, impl_siblings
        )
    return _resolve_impl_sibling_qn(
        full, base_qn, siblings, decl_siblings, impl_siblings
    )


def predicted_new_module_qn(
    fetch_all: QueryFn, project_name: str, repo_root: Path, rel_path: str
) -> tuple[str, bool, frozenset[str]]:
    """Predict the Module qn `GraphUpdater` will assign to a new file `rel_path`.

    Mirrors `DefinitionProcessor._disambiguate_module_qn` and scoped flux-stem
    reconciliation against eligible on-disk and indexed siblings so collision
    checks and postcondition verification agree with the indexer. Returns
    `(module_qn, sibling_disambiguation, rekeyed_owners)` where `rekeyed_owners`
    contains only indexed sibling paths that will yield `module_qn`.
    """
    full = repo_root / rel_path
    base_qn = base_module_qn(Path(rel_path), project_name)
    if is_notebook_path(full):
        module_qn = own_extension_module_qn(base_qn, full.name)
        siblings: dict[str, str | None] = {}
        disambiguates = False
        rekeyed_owners: frozenset[str] = frozenset()
    else:
        siblings = _eligible_same_stem_siblings(
            fetch_all, project_name, repo_root, rel_path
        )
        module_qn, disambiguates, rekeyed_owners = _resolve_sibling_module_qn(
            full, base_qn, siblings
        )
    existing = graph_query.definition(fetch_all, project_name, module_qn, None)
    if (
        existing["found"]
        and existing["path"] != rel_path
        and existing["path"] not in siblings
    ):
        module_qn = (
            f"{module_qn}{cs.SEPARATOR_DOT}{full.suffix.lstrip(cs.SEPARATOR_DOT)}"
        )
        rekeyed_owners = frozenset()
    return module_qn, disambiguates, rekeyed_owners


def parse_source(
    path: str, source: bytes, parsers: Mapping[cs.SupportedLanguage, Parser]
) -> tuple[cs.SupportedLanguage, Node]:
    language = get_language_for_extension(Path(path).suffix)
    parser = parsers.get(language) if language is not None else None
    if language is None or parser is None:
        raise CrudRefused(f"No parser grammar for {path!r}; unsupported source file")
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


def _collect_span_matches(
    root: Node, target_start: int, target_end: int, bare: str
) -> list[Node]:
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
    return matches


def _node_by_line_span(
    root: Node,
    start_line: int,
    end_line: int,
    bare: str,
    start_col: int | None,
) -> Node | None:
    matches = _collect_span_matches(root, start_line - 1, end_line - 1, bare)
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


def _python_overload_stub_bytes(
    parser: Parser,
    sample: str,
    existing_root: Node | None,
    extra_imports: Sequence[str],
) -> tuple[int, frozenset[int]]:
    """Use the indexer's binding-aware `_overload_stubs` over imports + existing + snippet."""
    parts: list[str] = []
    cleaned = [line.strip() for line in extra_imports if line.strip()]
    if cleaned:
        parts.append("\n".join(cleaned))
    if existing_root is not None and not existing_root.has_error and existing_root.text:
        existing_text = existing_root.text.decode(cs.ENCODING_UTF8, errors="replace")
        if existing_text.strip():
            parts.append(existing_text.rstrip())
    prefix = ("\n\n".join(parts) + "\n\n") if parts else ""
    prefix_bytes = len(prefix.encode(cs.ENCODING_UTF8))
    combined = parser.parse((prefix + sample).encode(cs.ENCODING_UTF8)).root_node
    return prefix_bytes, _overload_stubs(combined)


def _py_decorated_snippet_role(
    child: Node, name: str, overload_stubs: frozenset[int], prefix_bytes: int
) -> str:
    if (prefix_bytes + child.start_byte) in overload_stubs:
        return "overload"
    for piece in child.named_children:
        if piece.type != cs.TS_PY_DECORATOR or not piece.text:
            continue
        dec = piece.text.decode(cs.ENCODING_UTF8, errors="replace").lstrip("@").strip()
        if dec == f"{name}.setter":
            return "setter"
        if dec == f"{name}.deleter":
            return "deleter"
    return "primary"


def _snippet_definition_role(
    child: Node,
    target: Node,
    name: str,
    language: cs.SupportedLanguage,
    overload_stubs: frozenset[int] = frozenset(),
    prefix_bytes: int = 0,
) -> str:
    """Classify a top-level snippet definition as primary, overload, setter, or deleter."""
    if (
        language == cs.SupportedLanguage.PYTHON
        and child.type == cs.TS_PY_DECORATED_DEFINITION
    ):
        return _py_decorated_snippet_role(child, name, overload_stubs, prefix_bytes)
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
    prefix_bytes, overload_stubs = (
        _python_overload_stub_bytes(parser, sample, existing_root, extra_imports)
        if language == cs.SupportedLanguage.PYTHON
        else (0, frozenset())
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
                child, target, name, language, overload_stubs, prefix_bytes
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


def _py_assignment_target_name(child: Node) -> str | None:
    if child.type != cs.TS_EXPRESSION_STATEMENT:
        return None
    for sub in child.named_children:
        if sub.type != "assignment":
            continue
        left = sub.child_by_field_name(cs.FIELD_LEFT)
        if left is not None and left.type == cs.TS_IDENTIFIER and left.text:
            return left.text.decode(cs.ENCODING_UTF8, errors="replace")
    return None


def defined_names_in_scope(root: Node, class_node: Node | None = None) -> set[str]:
    """Existing definition/binding names in the current parsed target scope."""
    container = root
    if class_node is not None:
        container = class_node.child_by_field_name(cs.FIELD_BODY) or class_node
    names: set[str] = set()
    for child in container.named_children:
        target = _unwrap_definition_node(child)
        if target.type in _DEFINITION_NODE_TYPES and (
            name := _extract_name_from_node(target)
        ):
            names.add(name)
        elif target.type in _VAR_DECL_NODE_TYPES:
            names.update(_extract_var_declarator_names(target))
        elif bound := _py_assignment_target_name(child):
            names.add(bound)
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


def _anchor_after_child(source: bytes, child: Node, before_byte: int | None) -> int:
    """Line end after `child`, or its statement end when `before_byte` shares that line."""
    end = _line_end(source, child)
    if before_byte is not None and end > before_byte:
        return child.end_byte
    return end


def _import_anchor(source: bytes, root: Node, before_byte: int | None = None) -> int:
    prologue = _prologue_end(source, root)
    for child in root.children:
        if child.type in _PACKAGE_PROLOGUE_TYPES and (
            before_byte is None or child.end_byte <= before_byte
        ):
            prologue = max(prologue, _anchor_after_child(source, child, before_byte))
    last_import = 0
    for child in root.children:
        if before_byte is not None and child.end_byte > before_byte:
            break
        if _is_top_level_import(child):
            last_import = _anchor_after_child(source, child, before_byte)
    return last_import or prologue


class ReplaceImportContext(NamedTuple):
    """Context for planning imports around a replaced symbol definition."""

    before_byte: int
    replace_end: int
    new_source: str
    language: cs.SupportedLanguage
    parsers: Mapping[cs.SupportedLanguage, Parser]


_JS_LAZY_BODY_OWNERS = frozenset(
    {
        "function_declaration",
        "generator_function_declaration",
        "function_expression",
        "generator_function",
        "arrow_function",
        "method_definition",
    }
)
_JS_PURE_DECL_TYPES = frozenset(
    {
        "comment",
        "import_statement",
        "function_declaration",
        "generator_function_declaration",
        "interface_declaration",
        "type_alias_declaration",
        "empty_statement",
    }
)


def _js_collect_binding_names(node: Node | None, names: set[str]) -> None:
    if node is None:
        return
    if node.type in (cs.TS_IDENTIFIER, "shorthand_property_identifier_pattern"):
        if node.text:
            names.add(node.text.decode(cs.ENCODING_UTF8, errors="replace"))
        return
    if node.type == "pair_pattern":
        _js_collect_binding_names(node.child_by_field_name(cs.FIELD_VALUE), names)
        return
    if node.type == "assignment_pattern":
        _js_collect_binding_names(node.child_by_field_name(cs.FIELD_LEFT), names)
        return
    for child in node.named_children:
        _js_collect_binding_names(child, names)


def _js_decl_bound_names(decl_node: Node) -> set[str]:
    names: set[str] = set()
    for child in decl_node.named_children:
        if child.type == "variable_declarator":
            _js_collect_binding_names(child.child_by_field_name(cs.FIELD_NAME), names)
    return names


def _js_field_is_static(node: Node) -> bool:
    return any(child.type == "static" for child in node.children)


def _js_eager_children(cur: Node) -> list[Node]:
    if cur.type in _JS_LAZY_BODY_OWNERS:
        body = cur.child_by_field_name(cs.FIELD_BODY)
        params = cur.child_by_field_name(cs.FIELD_PARAMETERS)
        skip = {n.id for n in (body, params) if n is not None}
        return [c for c in cur.named_children if c.id not in skip]
    if cur.type in (
        "field_definition",
        "public_field_definition",
    ) and not _js_field_is_static(cur):
        val = cur.child_by_field_name(cs.FIELD_VALUE)
        skip_id = val.id if val is not None else -1
        return [c for c in cur.named_children if c.id != skip_id]
    return list(cur.named_children)


def _js_snippet_uses_eagerly(
    new_source: str,
    names: set[str],
    language: cs.SupportedLanguage,
    parsers: Mapping[cs.SupportedLanguage, Parser],
) -> bool:
    if not names or (parser := parsers.get(language)) is None:
        return False
    root = parser.parse(new_source.encode(cs.ENCODING_UTF8)).root_node
    stack = [root]
    while stack:
        cur = stack.pop()
        if (
            cur.type == cs.TS_IDENTIFIER
            and cur.text
            and cur.text.decode(cs.ENCODING_UTF8, errors="replace") in names
        ):
            return True
        stack.extend(_js_eager_children(cur))
    return False


def _js_is_static_require_expr(node: Node | None) -> bool:
    while node is not None and node.type == "member_expression":
        node = node.child_by_field_name(cs.FIELD_OBJECT)
    if node is None or node.type != "call_expression":
        return False
    fn = node.child_by_field_name(cs.FIELD_FUNCTION)
    if fn is None or fn.type != cs.TS_IDENTIFIER or fn.text != b"require":
        return False
    args = node.child_by_field_name(cs.FIELD_ARGUMENTS)
    if args is None or len(args.named_children) != 1:
        return False
    return args.named_children[0].type == cs.TS_STRING


def _js_is_static_require_decl(node: Node) -> bool:
    decls = [c for c in node.named_children if c.type == "variable_declarator"]
    return bool(decls) and all(
        _js_is_static_require_expr(d.child_by_field_name(cs.FIELD_VALUE)) for d in decls
    )


def _js_can_move_late_require(
    root: Node,
    late_node: Node,
    anchor: int,
    replace_start: int,
    replace_end: int,
) -> bool:
    if not _js_is_static_require_decl(late_node):
        return False
    for child in root.children:
        if child.end_byte <= anchor or child.start_byte >= late_node.start_byte:
            continue
        if child.start_byte >= replace_start and child.end_byte <= replace_end:
            continue
        if child.type not in _JS_PURE_DECL_TYPES:
            return False
    return True


def _statement_line_removal_edit(source: bytes, node: Node) -> SpanEdit:
    line_start = source.rfind(b"\n", 0, node.start_byte) + 1
    line_end = source.find(b"\n", node.end_byte)
    end = len(source) if line_end < 0 else line_end + 1
    if not source[line_start : node.start_byte].strip() and not (
        source[node.end_byte : end].strip()
    ):
        return SpanEdit(line_start, end, b"")
    return SpanEdit(node.start_byte, node.end_byte, b"")


def _late_cjs_require_nodes(root: Node, before_byte: int) -> dict[str, Node]:
    nodes: dict[str, Node] = {}
    for child in root.children:
        if child.start_byte < before_byte:
            continue
        if (
            child.type in _VAR_DECL_NODE_TYPES
            and child.text
            and b"require(" in child.text
        ):
            text = child.text.decode(cs.ENCODING_UTF8, errors="replace").strip()
            nodes.setdefault(text, child)
    return nodes


def _plan_late_cjs_import(
    source: bytes,
    root: Node,
    line: str,
    late_node: Node,
    ctx: ReplaceImportContext,
    anchor: int,
) -> SpanEdit | None:
    bound = _js_decl_bound_names(late_node)
    if not _js_snippet_uses_eagerly(ctx.new_source, bound, ctx.language, ctx.parsers):
        return None
    if not _js_can_move_late_require(
        root, late_node, anchor, ctx.before_byte, ctx.replace_end
    ):
        raise CrudRefused(
            f"Cannot safely move late CommonJS binding {line!r} before an eager reference without changing module initialization order"
        )
    return _statement_line_removal_edit(source, late_node)


def _plan_js_ts_replace_imports(
    source: bytes,
    root: Node,
    cleaned: list[str],
    ctx: ReplaceImportContext,
    anchor: int,
) -> tuple[list[str], list[SpanEdit]]:
    before = _top_level_import_texts(root, before_byte=ctx.before_byte)
    late_es = {
        child.text.decode(cs.ENCODING_UTF8, errors="replace").strip()
        for child in root.children
        if child.start_byte >= ctx.before_byte
        and child.type in _TOP_LEVEL_IMPORT_TYPES
        and child.text
    }
    late_cjs = _late_cjs_require_nodes(root, ctx.before_byte)
    missing: list[str] = []
    removals: list[SpanEdit] = []
    for line in cleaned:
        if line in before or line in late_es:
            continue
        if (late_node := late_cjs.get(line)) is None:
            missing.append(line)
            continue
        if removal := _plan_late_cjs_import(source, root, line, late_node, ctx, anchor):
            removals.append(removal)
            missing.append(line)
    return missing, removals


def import_insertion_edits(
    source: bytes,
    root: Node,
    imports: Sequence[str],
    newline: str,
    *,
    before_byte: int | None = None,
    language: cs.SupportedLanguage | None = None,
    replace_ctx: ReplaceImportContext | None = None,
) -> list[SpanEdit]:
    cleaned = [line.strip() for line in imports if line.strip()]
    if not cleaned:
        return []
    anchor_before = replace_ctx.before_byte if replace_ctx is not None else before_byte
    at = _import_anchor(source, root, before_byte=anchor_before)
    removals: list[SpanEdit] = []
    if replace_ctx is not None and replace_ctx.language in cs.JS_TS_LANGUAGES:
        missing, removals = _plan_js_ts_replace_imports(
            source, root, cleaned, replace_ctx, at
        )
    else:
        dedup_before = (
            anchor_before if language == cs.SupportedLanguage.PYTHON else None
        )
        existing = _top_level_import_texts(root, before_byte=dedup_before)
        missing = [line for line in cleaned if line not in existing]
    if not missing:
        return removals
    payload = newline.join(missing) + newline
    if at > 0 and not source[:at].endswith(b"\n"):
        payload = newline + payload
    return [SpanEdit(at, at, payload.encode(cs.ENCODING_UTF8)), *removals]


def import_insertion_edit(
    source: bytes,
    root: Node,
    imports: Sequence[str],
    newline: str,
    *,
    before_byte: int | None = None,
    language: cs.SupportedLanguage | None = None,
) -> SpanEdit | None:
    edits = import_insertion_edits(
        source, root, imports, newline, before_byte=before_byte, language=language
    )
    return edits[0] if edits else None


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
    verified_added: tuple[str, ...] = ()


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
    # `(expected_qn, expected_path)` pairs for additions whose QN previously
    # belonged to a sibling owner that scoped re-ingest re-keyed.
    rekeyed_added: tuple[tuple[str, str], ...] = ()


def _try_undo_crud(repo_root: Path, transaction_id: str) -> str | None:
    """Attempt to undo `transaction_id`; return error text on failure, else None."""
    try:
        outcome = undo_transaction(repo_root, transaction_id)
    except TransactionConflict as conflict:
        logger.warning(str(conflict))
        return str(conflict)
    return None if outcome.applied else outcome.message


class ReingestSkippedError(ReingestAborted):
    """Raised when `reingest` skips one or more edited paths."""

    def __init__(self, message: str, *, pre_write: bool) -> None:
        super().__init__(message)
        self.pre_write = pre_write


def _handle_unmeasured_crud(
    ctx: CrudEnforcementContext,
    error: Exception,
    *,
    post_write: bool = False,
) -> PostconditionOutcome:
    is_skipped = isinstance(error, ReingestSkippedError)
    if post_write:
        pre_write = False
    elif isinstance(error, ReingestSkippedError):
        pre_write = error.pre_write
    else:
        pre_write = isinstance(error, ReingestAborted)
    verdict = (
        Verdict(ok=False, failures=(str(error),), affected_tests=(), delta=None)
        if is_skipped
        else None
    )
    if not ctx.strict:
        unmeasured = cs.EDIT_CONTRACT_UNMEASURED.format(error=error)
        logger.warning(unmeasured)
        # Disk changed while the graph was not updated: signal recovery.
        return PostconditionOutcome(True, unmeasured, verdict, graph_incomplete=True)
    undo_err = _try_undo_crud(ctx.repo_root, ctx.transaction_id)
    if undo_err is not None:
        msg = f"Edit remains on disk because re-ingest failed ({error}) and rollback was refused ({undo_err}); rebuild the graph and check the working tree"
        logger.warning(msg)
        return PostconditionOutcome(
            True, msg, verdict, graph_incomplete=True, rollback_failed=True
        )
    rolled_back = cs.CRUD_UNMEASURED_ROLLED_BACK.format(error=error)
    if pre_write:
        # Files were restored to match the untouched graph.
        return PostconditionOutcome(
            False, rolled_back, verdict, graph_incomplete=False, undone=True
        )
    return reingest_after_rollback(
        ctx.reingest,
        ctx.files,
        str(error),
        verdict,
        success_message=rolled_back,
        unmeasured_template=cs.EDIT_ROLLBACK_UNMEASURED,
    )


def _checked_crud_reingest(reingest: Reingest, *, pre_write_allowed: bool) -> Reingest:
    """Refuse to treat a skipped edited path in `ReingestReport` as success."""

    def _wrapped(paths: list[str]) -> ReingestReport:
        report = reingest(paths)
        if isinstance(report, ReingestReport):
            expected = {Path(p).as_posix() for p in paths}
            accounted = set(report.reparsed) | set(report.removed)
            missing = sorted(expected - accounted)
            if missing:
                msg = cs.CRUD_REINGEST_SKIPPED.format(paths=", ".join(missing))
                pre_write = (
                    pre_write_allowed
                    and not report.reparsed
                    and not report.affected
                    and not report.removed
                )
                raise ReingestSkippedError(msg, pre_write=pre_write)
        return report

    return _wrapped


def _verify_rekeyed_additions(ctx: CrudEnforcementContext) -> tuple[str, ...]:
    verified: list[str] = []
    for qn, expected_path in ctx.rekeyed_added:
        defn = graph_query.definition(ctx.fetch_all, ctx.project, qn, None)
        if defn["found"] and defn["path"] == expected_path:
            verified.append(qn)
    return tuple(verified)


def enforce_crud(ctx: CrudEnforcementContext) -> CrudEnforced:
    """Measure and enforce (or advisably attach) the postcondition for a CRUD edit."""
    initial_reingest = _checked_crud_reingest(ctx.reingest, pre_write_allowed=True)
    repair_reingest = _checked_crud_reingest(ctx.reingest, pre_write_allowed=False)
    repair_ctx = ctx._replace(reingest=repair_reingest)
    outcome = enforce_postcondition(
        PostconditionContext(
            files=ctx.files,
            transaction_id=ctx.transaction_id,
            message=ctx.message,
            fetch_all=ctx.fetch_all,
            project=ctx.project,
            repo_root=ctx.repo_root,
            reingest=initial_reingest,
            messages=PostconditionMessages(
                contract_failed=ctx.failure_template,
                contract_unmeasured=cs.EDIT_CONTRACT_UNMEASURED,
                rollback_unmeasured=cs.EDIT_ROLLBACK_UNMEASURED,
            ),
            expectation=ctx.expectation,
            strict=ctx.strict,
            use_transaction_baseline=False,
            rollback_refused_applied=True,
            rollback_refused_marks_failed=True,
            rollback_reingest=repair_reingest,
        ),
        PostconditionHooks(
            after_measure=lambda: _verify_rekeyed_additions(ctx),
            on_unmeasured=lambda error, post_write: _handle_unmeasured_crud(
                repair_ctx, error, post_write=post_write
            ),
            measure_fn=measure,
            verify_fn=verify,
            undo_fn=undo_transaction,
        ),
    )
    return CrudEnforced(
        applied=outcome.applied,
        message=outcome.message,
        verdict=outcome.verdict,
        graph_incomplete=outcome.graph_incomplete,
        rollback_failed=outcome.rollback_failed,
        verified_added=outcome.verified_added,
    )


class _CrudOpBase:
    """Shared setup and preview staging for transactional CRUD operations."""

    def __init__(
        self,
        repo_root: Path,
        fetch_all: QueryFn,
        project_name: str,
        reingest: Reingest | None = None,
    ) -> None:
        self.repo_root = repo_root.resolve()
        self.fetch_all = fetch_all
        self.project = project_name
        self.reingest = reingest
        self._parsers = dict(load_parsers()[0])

    def _preview_patcher(
        self, patcher: Patcher
    ) -> tuple[str, tuple[str, ...], list[str]]:
        tx = EditTransaction(self.repo_root, project=self.project)
        results = patcher.stage_into(tx)
        broken = [k for k, r in results.items() if r.parses is False]
        try:
            diff = tx.diff()
        finally:
            tx.rollback()
        return diff, tuple(sorted(results)), broken
