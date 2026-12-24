"""Recognise prototype installations and the constructor owning a literal (#3095)."""

from tree_sitter import Node

from ... import constants as cs
from ..utils import safe_decode_text


def _receiver(node: Node | None, prop: str) -> Node | None:
    if (
        node is not None
        and node.type == cs.TS_MEMBER_EXPRESSION
        and (key := node.child_by_field_name(cs.FIELD_PROPERTY))
        and safe_decode_text(key) == prop
    ):
        return node.child_by_field_name(cs.FIELD_OBJECT)
    return None


def _arguments(node: Node) -> list[Node]:
    args = node.child_by_field_name(cs.FIELD_ARGUMENTS)
    return [n for n in args.named_children if not n.is_extra] if args else []


def _object_call(node: Node, method: str) -> bool:
    owner = _receiver(node.child_by_field_name(cs.FIELD_FUNCTION), method)
    return owner is not None and safe_decode_text(owner) == cs.JS_OBJECT_NAME


def _util_loader(owner: Node, imports: dict[str, str]) -> bool:
    if owner.type == cs.TS_IDENTIFIER:
        return imports.get(safe_decode_text(owner) or "") in cs.JS_UTIL_MODULES
    if (
        owner.type == cs.TS_CALL_EXPRESSION
        and (callee := owner.child_by_field_name(cs.FIELD_FUNCTION))
        and safe_decode_text(callee) == cs.IMPORT_REQUIRE
        and (args := _arguments(owner))
        and args[0].type == cs.TS_STRING
    ):
        return (safe_decode_text(args[0]) or "").strip("'\"") in cs.JS_UTIL_MODULES
    return False


def prototype_link(node: Node, imports: dict[str, str]) -> tuple[Node, Node] | None:
    """The constructor and the base as written, without either prototype suffix."""
    child: Node | None = None
    base: Node | None = None
    if node.type == cs.TS_JS_ASSIGNMENT_EXPRESSION:
        left = node.child_by_field_name(cs.FIELD_LEFT)
        right = node.child_by_field_name(cs.FIELD_RIGHT)
        if right is None:
            return None
        if target := _receiver(left, "__proto__"):
            child = _receiver(target, cs.JS_PROTOTYPE_KEYWORD)
            base = _receiver(right, cs.JS_PROTOTYPE_KEYWORD)
        else:
            child = _receiver(left, cs.JS_PROTOTYPE_KEYWORD)
            if right.type == cs.TS_NEW_EXPRESSION:
                base = right.child_by_field_name(cs.FIELD_CONSTRUCTOR)
            elif _object_call(right, "create") and (args := _arguments(right)):
                base = _receiver(args[0], cs.JS_PROTOTYPE_KEYWORD)
    elif node.type == cs.TS_CALL_EXPRESSION:
        args = _arguments(node)
        if len(args) != 2:
            return None
        if _object_call(node, "setPrototypeOf"):
            child = _receiver(args[0], cs.JS_PROTOTYPE_KEYWORD)
            base = _receiver(args[1], cs.JS_PROTOTYPE_KEYWORD)
        elif (
            owner := _receiver(node.child_by_field_name(cs.FIELD_FUNCTION), "inherits")
        ) and _util_loader(owner, imports):
            child, base = args
    if (
        child is None
        or child.type != cs.TS_IDENTIFIER
        or base is None
        or base.type not in (cs.TS_IDENTIFIER, cs.TS_MEMBER_EXPRESSION)
    ):
        return None
    return child, base


def literal_member(func: Node) -> tuple[str, str] | None:
    """Only direct members of a literal written to C.prototype belong to C."""
    if (
        func.type != cs.TS_METHOD_DEFINITION
        and func.type not in cs.JS_PAIR_FUNCTION_VALUE_TYPES
    ):
        return None
    host = func.parent
    if host is None:
        return None
    if host.type == cs.TS_PAIR and host.child_by_field_name(cs.FIELD_VALUE) == func:
        name = host.child_by_field_name(cs.FIELD_KEY)
        host = host.parent
    elif func.type == cs.TS_METHOD_DEFINITION:
        name = func.child_by_field_name(cs.FIELD_NAME)
    else:
        return None
    if (
        host is None
        or host.type != cs.TS_OBJECT
        or name is None
        or name.type != cs.TS_PROPERTY_IDENTIFIER
        or (parent := host.parent) is None
    ):
        return None
    if parent.type == cs.TS_JS_ASSIGNMENT_EXPRESSION:
        target = parent.child_by_field_name(cs.FIELD_LEFT)
    elif (
        parent.type == cs.TS_ARGUMENTS
        and (call := parent.parent)
        and _object_call(call, cs.JS_OBJECT_ASSIGN_METHOD)
        and (args := _arguments(call))
        and host in args[1:]
    ):
        target = args[0]
    else:
        return None
    if (
        (constructor := _receiver(target, cs.JS_PROTOTYPE_KEYWORD))
        and constructor.type == cs.TS_IDENTIFIER
        and (owner := safe_decode_text(constructor))
        and (key := safe_decode_text(name))
    ):
        return owner, key
    return None
