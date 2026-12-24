"""Read Fortran scopes, USE associations and explicit CALL statements."""

from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING

from ... import constants as cs
from ..ast_grep_scope import Declaration, DeclKind
from .model import Kind, Reference, Token, Unit

if TYPE_CHECKING:
    from tree_sitter import Language, Node

_GRAMMAR = "tree_sitter_fortran"
_MODULE = "module"
_TYPE = "derived_type_definition"
_USE = "use_statement"
_ALIAS = "use_alias"
_ONLY = "included_items"
_IDENTIFIER = "identifier"
_INTERFACE = "interface"
_CALL = "subroutine_call"
_INCLUDE = "include_statement"
_FIXED = frozenset({".f", ".for", ".ftn", ".f77"})
_DECLS = {
    _MODULE: ("module_statement", "name"),
    "program": ("program_statement", "name"),
    "function": ("function_statement", "name"),
    "subroutine": ("subroutine_statement", "name"),
    _TYPE: ("derived_type_statement", "type_name"),
}


@cache
def language() -> Language | None:
    try:
        from tree_sitter import Language

        from ...parser_loader import _import_pip_grammar

        loader = _import_pip_grammar(_GRAMMAR, cs.QUERY_LANGUAGE)
        return Language(loader()) if loader else None
    except (ImportError, AttributeError, OSError, TypeError, ValueError):
        return None


def _fixed_form(source: bytes) -> bytes:
    # The grammar accepts free form. Preserve physical lines and columns
    # while presenting fixed-form comments and continuations to it.
    lines = source.split(b"\n")
    previous = None
    for i, line in enumerate(lines):
        line = line[:72]
        if line.startswith((b"c", b"C", b"*")):
            lines[i] = b"!"
            continue
        if not line.strip() or line.lstrip().startswith(b"!"):
            continue
        if len(line) > 5 and line[5:6] not in (b" ", b"0") and previous is not None:
            lines[previous] += b" &"
            line = line[:5] + b"&" + line[6:]
        lines[i] = line
        previous = i
    return b"\n".join(lines)


def _token(node: Node) -> Token:
    row, col = node.start_point
    return Token(
        (node.text or b"").decode(errors="replace"), node.start_byte, row + 1, col
    )


def _use(node: Node) -> Reference | None:
    module = next((c for c in node.named_children if c.type == "module_name"), None)
    if module is None:
        return None
    included = next((c for c in node.named_children if c.type == _ONLY), None)
    members: list[tuple[str, str]] = []
    for child in (included or node).named_children:
        if child.type == _IDENTIFIER:
            name = _token(child).key
            members.append((name, name))
        elif child.type == _ALIAS and len(parts := child.named_children) == 2:
            members.append((_token(parts[0]).key, _token(parts[1]).key))
    return Reference(Kind.USE, _token(module), tuple(members), included is not None)


def _declaration(unit: Unit, node: Node) -> None:
    statement, kind = _DECLS[node.type]
    head = next((c for c in node.named_children if c.type == statement), None)
    if not head:
        return
    name = next((c for c in head.named_children if c.type == kind), None)
    if name is None or name.is_missing:
        return
    if node.type == _MODULE:
        unit.modules.add(node.start_byte)
    end, end_col = node.end_point
    unit.declarations.append(
        Declaration(
            DeclKind.TYPE if node.type in (_MODULE, _TYPE) else DeclKind.FUNCTION,
            _token(name).text,
            node.start_byte,
            node.end_byte,
            node.start_point.row + 1,
            end + bool(end_col),
            node.start_point.column,
        )
    )


def read(data: bytes, suffix: str) -> Unit:
    from tree_sitter import Parser

    unit = Unit()
    grammar = language()
    if grammar is None:
        return unit
    if suffix.lower() in _FIXED:
        data = _fixed_form(data)
    pending = [Parser(grammar).parse(data).root_node]
    while pending:
        node = pending.pop()
        if node.type == _INTERFACE or node.is_error:
            continue
        if node.type in _DECLS:
            _declaration(unit, node)
            if node.type in ("subroutine", "function"):
                header = next(
                    (
                        child
                        for child in node.named_children
                        if child.type == _DECLS[node.type][0]
                    ),
                    None,
                )
                if header and (
                    params := header.child_by_field_name(cs.FIELD_PARAMETERS)
                ):
                    unit.parameters[node.start_byte] = {
                        _token(param).key
                        for param in params.named_children
                        if param.type == _IDENTIFIER
                    }
        elif node.type == _USE:
            if use := _use(node):
                unit.refs.append(use)
        elif node.type == _INCLUDE:
            if path := node.child_by_field_name("path"):
                unit.refer(Kind.INCLUDE, _token(path))
        elif node.type == _CALL:
            target = node.child_by_field_name("subroutine")
            if target and target.type == _IDENTIFIER:
                unit.refer(Kind.CALL, _token(target))
        pending.extend(reversed(node.named_children))
    return unit
