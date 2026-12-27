"""Follow C++ standard wrappers only through operations exposing an element."""

from collections.abc import Callable

from tree_sitter import Node

from ... import constants as cs
from ..utils import safe_decode_text
from . import utils


def element_type(type_name: str | None, containers: frozenset[str]) -> str | None:
    if type_name:
        outer, _, rest = type_name.partition(cs.CHAR_ANGLE_OPEN)
        if outer in containers and rest.endswith(cs.CHAR_ANGLE_CLOSE):
            return rest[:-1]
    return None


def expression_type(
    expr: Node | None,
    types: dict[str, str],
    factory: Callable[[Node], str | None],
    depth: int = 0,
) -> str | None:
    """The type produced by a constructor, factory or standard accessor."""
    if expr is None or depth >= cs.MAX_RECEIVER_CHAIN_HOPS:
        return None
    if expr.type == cs.TS_IDENTIFIER:
        return types.get(safe_decode_text(expr) or "")
    if expr.type in (cs.TS_CPP_NEW_EXPRESSION, cs.TS_CPP_COMPOUND_LITERAL_EXPRESSION):
        node = expr.child_by_field_name(cs.FIELD_TYPE)
        return utils.new_expression_class_path(node) if node is not None else None
    if expr.type == cs.TS_PARENTHESIZED_EXPRESSION and expr.named_child_count == 1:
        return expression_type(expr.named_children[0], types, factory, depth + 1)
    if (
        expr.type == cs.TS_CPP_POINTER_EXPRESSION
        and safe_decode_text(expr.child_by_field_name(cs.FIELD_OPERATOR)) == "*"
    ):
        operand = expression_type(
            expr.child_by_field_name(cs.TS_FIELD_ARGUMENT), types, factory, depth + 1
        )
        return element_type(operand, cs.CPP_STD_INDIRECT) or operand
    if expr.type != cs.TS_CPP_CALL_EXPRESSION:
        return None
    func = expr.child_by_field_name(cs.FIELD_FUNCTION)
    if func is None:
        return None
    if func.type == cs.TS_IDENTIFIER and safe_decode_text(func) in types:
        # A call through a local can hide a same-named factory.
        return None
    if func.type != cs.TS_CPP_FIELD_EXPRESSION:
        return utils.std_receiver_type(func) or factory(expr)
    method = safe_decode_text(func.child_by_field_name(cs.FIELD_FIELD))
    if method not in (cs.CPP_SMART_GET, cs.CPP_WEAK_LOCK, cs.FIELD_VALUE):
        return None
    obj = expression_type(
        func.child_by_field_name(cs.TS_FIELD_ARGUMENT), types, factory, depth + 1
    )
    if method == cs.CPP_SMART_GET:
        return element_type(obj, cs.CPP_STD_SMART_POINTERS)
    if method == cs.FIELD_VALUE:
        return element_type(obj, frozenset({cs.CPP_STD_OPTIONAL}))
    if payload := element_type(obj, frozenset({cs.CPP_STD_WEAK_POINTER})):
        return f"{cs.CPP_STD_SHARED_POINTER}<{payload}>"
    return None


def projected_receiver(
    member: Node,
    types: dict[str, str],
    factory: Callable[[Node], str | None],
    field_type: Callable[[str, str], str | None],
) -> str | None:
    expr = member.child_by_field_name(cs.TS_FIELD_ARGUMENT)
    if expr is None:
        return None
    if expr.type == cs.TS_CPP_FIELD_EXPRESSION:
        base = expr.child_by_field_name(cs.TS_FIELD_ARGUMENT)
        field = safe_decode_text(expr.child_by_field_name(cs.FIELD_FIELD))
        if not field or base is None:
            return None
        if base.type == cs.CppNodeType.THIS:
            result = types.get(field)
        elif owner := expression_type(base, types, factory):
            result = field_type(
                element_type(owner, cs.CPP_STD_INDIRECT) or owner, field
            )
        else:
            return None
    elif expr.type == cs.TS_CPP_SUBSCRIPT_EXPRESSION:
        base = expr.child_by_field_name(cs.TS_FIELD_ARGUMENT)
        collection = expression_type(base, types, factory)
        result = element_type(collection, cs.CPP_STD_RANGES) or collection
    else:
        result = expression_type(expr, types, factory)
        if expr.type == cs.TS_CPP_CALL_EXPRESSION and not element_type(
            result, cs.CPP_STD_INDIRECT
        ):
            func = expr.child_by_field_name(cs.FIELD_FUNCTION)
            if func is None or func.type != cs.TS_CPP_FIELD_EXPRESSION:
                # A bare factory may be inherited or shadowed. Keep the
                # normal chain lookup for non-wrapper return types.
                return None
    if (
        safe_decode_text(member.child_by_field_name(cs.FIELD_OPERATOR))
        == cs.CPP_MEMBER_ARROW
    ):
        if payload := element_type(result, cs.CPP_STD_INDIRECT):
            return payload
    # Plain locals still take the usual typed receiver path. Do not
    # dispatch wrapper methods like p.reset() on the payload.
    return result if expr.type != cs.TS_IDENTIFIER else None
