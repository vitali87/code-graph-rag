"""Read the element before ordinary Java receiver typing erases generics."""

from __future__ import annotations

from ... import constants as cs
from ...types_defs import ASTNode
from ..utils import safe_decode_text


def _declaration_type(loop: ASTNode, name: str, method: bool) -> ASTNode | None:
    scope = loop.parent
    while scope is not None:
        if scope.type in (cs.TS_JAVA_BLOCK, cs.TS_JAVA_CLASS_BODY):
            for child in reversed(scope.named_children):
                if method and child.type == cs.TS_METHOD_DECLARATION:
                    ident = child.child_by_field_name(cs.FIELD_NAME)
                    if ident and safe_decode_text(ident) == name:
                        return child.child_by_field_name(cs.FIELD_TYPE)
                if method or child.type not in (
                    cs.TS_FIELD_DECLARATION,
                    cs.TS_LOCAL_VARIABLE_DECLARATION,
                ):
                    continue
                if (
                    child.type == cs.TS_LOCAL_VARIABLE_DECLARATION
                    and child.start_byte >= loop.start_byte
                ):
                    continue
                for var in child.children_by_field_name(cs.FIELD_DECLARATOR):
                    ident = var.child_by_field_name(cs.FIELD_NAME)
                    if ident and safe_decode_text(ident) == name:
                        return child.child_by_field_name(cs.FIELD_TYPE)
        elif not method and (params := scope.child_by_field_name(cs.FIELD_PARAMETERS)):
            for param in params.named_children:
                ident = param.child_by_field_name(cs.FIELD_NAME)
                if ident and safe_decode_text(ident) == name:
                    return param.child_by_field_name(cs.FIELD_TYPE)
        scope = scope.parent
    return None


def _arguments(declared: ASTNode, containers: frozenset[str]) -> list[ASTNode]:
    if declared.type != cs.TS_GENERIC_TYPE or not declared.named_children:
        return []
    outer = safe_decode_text(declared.named_children[0])
    if not outer or outer.rpartition(cs.SEPARATOR_DOT)[2] not in containers:
        return []
    for child in declared.named_children:
        if child.type == cs.TS_TYPE_ARGUMENTS:
            return child.named_children
    return []


def _entry_types(loop: ASTNode, value: ASTNode) -> list[ASTNode]:
    obj = value.child_by_field_name(cs.FIELD_OBJECT)
    if (
        obj is None
        or obj.type != cs.TS_IDENTIFIER
        or not (name := safe_decode_text(obj))
    ):
        return []
    source = _declaration_type(loop, name, False)
    if source is None:
        return []
    return _arguments(source, frozenset({cs.JAVA_MAP_TYPE}))


def entry_component(receiver: ASTNode, types: dict[str, str]) -> str | None:
    """The receiver of e.getValue().run() in a map entry loop."""
    fn = receiver.child_by_field_name(cs.FIELD_NAME)
    if fn is None or (accessor := safe_decode_text(fn)) not in cs.JAVA_ENTRY_ACCESSORS:
        return None
    obj = receiver.child_by_field_name(cs.FIELD_OBJECT)
    if (
        not obj
        or not (name := safe_decode_text(obj))
        or types.get(name) != cs.JAVA_MAP_ENTRY_TYPE
    ):
        return None
    loop = receiver.parent
    while loop is not None:
        if loop.type == cs.TS_ENHANCED_FOR_STATEMENT:
            var = loop.child_by_field_name(cs.FIELD_NAME)
            value = loop.child_by_field_name(cs.FIELD_VALUE)
            if value and var and safe_decode_text(var) == name:
                parts = _entry_types(loop, value)
                if len(parts) == 2:
                    return safe_decode_text(
                        parts[cs.JAVA_ENTRY_ACCESSORS.index(accessor)]
                    )
                return None
        loop = loop.parent
    return None


def enhanced_for_type(loop: ASTNode) -> str | None:
    value = loop.child_by_field_name(cs.FIELD_VALUE)
    if value is None:
        return None
    method = value.type == cs.TS_METHOD_INVOCATION
    if method:
        fn = value.child_by_field_name(cs.FIELD_NAME)
        if not fn or not (name := safe_decode_text(fn)):
            return None
        if name == cs.JAVA_ENTRY_SET_METHOD:
            return (
                cs.JAVA_MAP_ENTRY_TYPE if len(_entry_types(loop, value)) == 2 else None
            )
        if value.child_by_field_name(cs.FIELD_OBJECT):
            return None
    elif value.type == cs.TS_IDENTIFIER and (ident := safe_decode_text(value)):
        name = ident
    else:
        return None
    declared = _declaration_type(loop, name, method)
    if declared is None:
        return None
    if declared.type == cs.TS_JAVA_ARRAY_TYPE:
        element = declared.child_by_field_name(cs.TS_JAVA_FIELD_ELEMENT)
        return safe_decode_text(element) if element else None
    args = _arguments(declared, cs.JAVA_ITERABLES)
    return safe_decode_text(args[0]) if len(args) == 1 else None
