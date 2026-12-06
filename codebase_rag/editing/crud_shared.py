"""Shared AST, indentation, import, and safety helpers for symbol CRUD (#3867)."""

from __future__ import annotations

import textwrap
from collections.abc import Mapping, Sequence
from pathlib import Path

from tree_sitter import Node, Parser

from .. import constants as cs
from ..language_spec import get_language_for_extension
from ..sensitive_paths import is_git_internal, is_sensitive_path
from .crud_types import CrudRefused
from .move import _IMPORT_TYPES, _WRAPPERS, _definition_at, _import_block_end
from .patcher import SpanEdit
from .rename import _name_token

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

_INDENT_FALLBACK = "    "
_BRACE_CLOSE = b"}"


def detect_newline(source: bytes) -> str:
    return "\r\n" if b"\r\n" in source else "\n"


def line_indent(source: bytes, byte_offset: int) -> str:
    line_start = source.rfind(b"\n", 0, byte_offset) + 1
    prefix = source[line_start:byte_offset]
    decoded = prefix.decode(cs.ENCODING_UTF8, errors="replace")
    return decoded[: len(decoded) - len(decoded.lstrip(" \t"))]


def reindent_block(text: str, indent: str, newline: str) -> str:
    normalised = text.replace("\r\n", "\n").replace("\r", "\n").strip("\n")
    dedented = textwrap.dedent(normalised)
    lines = [f"{indent}{line}" if line.strip() else "" for line in dedented.split("\n")]
    return newline.join(lines)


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


def parse_source(
    path: str, source: bytes, parsers: Mapping[cs.SupportedLanguage, Parser]
) -> tuple[cs.SupportedLanguage, Node]:
    language = get_language_for_extension(Path(path).suffix)
    parser = parsers.get(language) if language is not None else None
    if language is None or parser is None:
        raise CrudRefused(cs.CRUD_UNSUPPORTED_EXTENSION.format(path=path))
    return language, parser.parse(source).root_node


def find_definition_node(
    root: Node,
    source: bytes,
    language: cs.SupportedLanguage | None,
    start_line: int,
    end_line: int,
    name: str,
) -> Node | None:
    bare = name.split("(", maxsplit=1)[0]
    token = _name_token(source, language, start_line, end_line, bare)
    if token is not None and (node := _definition_at(root, *token)) is not None:
        return node
    return _node_by_line_span(root, start_line, end_line)


def _node_by_line_span(root: Node, start_line: int, end_line: int) -> Node | None:
    target_start = start_line - 1
    target_end = end_line - 1
    stack = [root]
    while stack:
        node = stack.pop()
        if (
            node.type in _DEFINITION_NODE_TYPES
            and node.start_point[0] == target_start
            and node.end_point[0] == target_end
        ):
            return node
        if node.start_point[0] <= target_start and node.end_point[0] >= target_end:
            stack.extend(reversed(node.children))
    return None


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


def _wrap_snippet_for_class(snippet: str, language: cs.SupportedLanguage) -> str:
    if language == cs.SupportedLanguage.PYTHON:
        return f"class _Probe:\n{reindent_block(snippet, _INDENT_FALLBACK, '\n')}\n"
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


def defined_names_in_snippet(
    snippet: str,
    language: cs.SupportedLanguage,
    parsers: Mapping[cs.SupportedLanguage, Parser],
    *,
    inside_class: bool = False,
) -> list[str]:
    parser = parsers.get(language)
    if parser is None:
        return []
    sample = _wrap_snippet_for_class(snippet, language) if inside_class else snippet
    root = parser.parse(sample.encode(cs.ENCODING_UTF8)).root_node
    container = _first_class_body(root) if inside_class else root
    names: list[str] = []
    for child in container.named_children:
        target = _unwrap_definition_node(child)
        if target.type in _DEFINITION_NODE_TYPES and (
            name := _extract_name_from_node(target)
        ):
            names.append(name)
        elif target.type in _VAR_DECL_NODE_TYPES:
            names.extend(_extract_var_declarator_names(target))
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


def _top_level_import_texts(root: Node) -> set[str]:
    texts: set[str] = set()
    for child in root.children:
        if _is_top_level_import(child) and child.text:
            texts.add(child.text.decode(cs.ENCODING_UTF8, errors="replace").strip())
    return texts


def import_insertion_edit(
    source: bytes, root: Node, imports: Sequence[str], newline: str
) -> SpanEdit | None:
    cleaned = [line.strip() for line in imports if line.strip()]
    if not cleaned:
        return None
    existing = _top_level_import_texts(root)
    missing = [line for line in cleaned if line not in existing]
    if not missing:
        return None
    at = _import_block_end(source, root)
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
    source: bytes, class_node: Node, body: Node, snippet: str, newline: str
) -> SpanEdit:
    indent = class_member_indent(source, class_node, body)
    formatted = reindent_block(snippet, indent, newline)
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
) -> SpanEdit:
    """Build the `SpanEdit` that inserts `snippet` as a member of `class_node`."""
    body = class_node.child_by_field_name(cs.FIELD_BODY)
    if body is None:
        raise CrudRefused(cs.CRUD_NO_CLASS_BODY.format(qn="", path=""))
    if language == cs.SupportedLanguage.PYTHON:
        return _python_class_insertion_edit(source, class_node, body, snippet, newline)
    indent = class_member_indent(source, class_node, body)
    formatted = reindent_block(snippet, indent, newline)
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
