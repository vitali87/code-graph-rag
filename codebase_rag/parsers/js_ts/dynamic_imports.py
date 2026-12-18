"""Lexical uses of a dynamic module namespace (#3161)."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import NamedTuple

from tree_sitter import Node

from ... import constants as cs
from ..utils import safe_decode_text


class Access(NamedTuple):
    module: str | None
    export: str
    method: str | None


def _first(node: Node) -> Node | None:
    return next((n for n in node.named_children if n.type != cs.TS_COMMENT), None)


def _field(node: Node, field: str) -> str | None:
    value = node.child_by_field_name(field)
    return safe_decode_text(value) if value is not None else None


def _then(scope: Node) -> tuple[Node, Node] | None:
    args = scope.parent
    if args is None or args.type != cs.TS_ARGUMENTS or _first(args) != scope:
        return None
    call = args.parent
    if not call or not (member := call.child_by_field_name(cs.FIELD_FUNCTION)):
        return None
    if (
        member.type != cs.TS_MEMBER_EXPRESSION
        or _field(member, cs.FIELD_PROPERTY) != cs.JS_PROMISE_THEN
    ):
        return None
    receiver = member.child_by_field_name(cs.FIELD_OBJECT)
    param = scope.child_by_field_name(cs.FIELD_PARAMETER)
    if param is None and (params := scope.child_by_field_name(cs.FIELD_PARAMETERS)):
        param = _first(params)
    if param is not None and param.type in cs.JS_TS_TYPED_PARAMETER_TYPES:
        param = param.child_by_field_name(cs.FIELD_PATTERN)
    return (receiver, param) if receiver and param else None


def _export(pattern: Node, name: str, member: str | None) -> str | None:
    if pattern.type == cs.TS_IDENTIFIER and safe_decode_text(pattern) == name:
        return member
    if pattern.type != cs.TS_OBJECT_PATTERN or member is not None:
        return None
    for child in pattern.named_children:
        if (
            child.type == cs.TS_SHORTHAND_PROPERTY_IDENTIFIER_PATTERN
            and safe_decode_text(child) == name
        ):
            return name
        if child.type == cs.TS_PAIR_PATTERN and _field(child, cs.FIELD_VALUE) == name:
            return _field(child, cs.FIELD_KEY)
    return None


def access(
    call: Node,
    targets: Mapping[int, str | None],
    introduction: Callable[[Node, str], tuple[str, Node | None] | None],
) -> Access | None:
    """Use the nearest declaration at this site. In particular two callbacks
    or two lazy branches can read different modules through the same name.
    """
    method = None
    callee = call.child_by_field_name(cs.FIELD_FUNCTION)
    if callee is not None and callee.type == cs.TS_MEMBER_EXPRESSION:
        receiver = callee.child_by_field_name(cs.FIELD_OBJECT)
        if receiver is not None and receiver.type == cs.TS_NEW_EXPRESSION:
            method = _field(callee, cs.FIELD_PROPERTY)
            callee = receiver.child_by_field_name(cs.FIELD_CONSTRUCTOR)
    elif call.type == cs.TS_NEW_EXPRESSION:
        callee = call.child_by_field_name(cs.FIELD_CONSTRUCTOR)
    if callee is None:
        return None
    member = None
    if callee.type == cs.TS_MEMBER_EXPRESSION:
        member = _field(callee, cs.FIELD_PROPERTY)
        callee = callee.child_by_field_name(cs.FIELD_OBJECT)
    if (
        callee is None
        or callee.type != cs.TS_IDENTIFIER
        or not (name := safe_decode_text(callee))
    ):
        return None
    intro = introduction(callee, name)
    if intro is None or (value := intro[1]) is None:
        return None
    if value.type in cs.JS_TS_FUNCTION_NODES:
        if not (then := _then(value)):
            return None
        source, pattern = then
    elif value.type == cs.TS_AWAIT_EXPRESSION and value.parent is not None:
        source = _first(value)
        pattern = value.parent.child_by_field_name(cs.FIELD_NAME)
        if not source or not pattern or source.end_byte > callee.start_byte:
            return None
    else:
        return None
    if source.type != cs.TS_CALL_EXPRESSION or source.start_byte not in targets:
        return None
    if not (export := _export(pattern, name, member)):
        return None
    return Access(targets[source.start_byte], export, method)
