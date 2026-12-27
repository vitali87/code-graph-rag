"""Follow C++ standard wrappers only through operations exposing an element."""

from typing import Protocol

from tree_sitter import Node

from ... import constants as cs
from ..utils import safe_decode_text
from . import utils

_ACCESSORS = frozenset({cs.CPP_SMART_GET, cs.CPP_WEAK_LOCK, cs.FIELD_VALUE})


class NameTypes(Protocol):
    """The type each visible name is declared with; empty when unknown."""

    def __contains__(self, name: object, /) -> bool: ...

    def get(self, name: str, /) -> str | None: ...


class ReceiverLookup(Protocol):
    """What the project declares about the calls and members of a receiver."""

    def factory(self, call: Node) -> str | None:
        """What a call of a free function, static method or class produces."""

    def field(self, owner: str | None, name: str) -> str | None:
        """The type of a data member; of the class around it without `owner`."""

    def method(self, owner: str, name: str, call: Node) -> str | None:
        """What a member function of `owner` returns for this call."""

    def indexed(self, collection: str, base: Node) -> str | None:
        """What `base[i]` is, a `collection` that is no standard container."""


def element_type(type_name: str | None, containers: frozenset[str]) -> str | None:
    if type_name:
        outer, _, rest = type_name.partition(cs.CHAR_ANGLE_OPEN)
        if outer in containers and rest.endswith(cs.CHAR_ANGLE_CLOSE):
            return rest[:-1]
    return None


def expression_type(
    expr: Node | None, types: NameTypes, lookup: ReceiverLookup, depth: int = 0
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
        return expression_type(expr.named_children[0], types, lookup, depth + 1)
    if (
        expr.type == cs.TS_CPP_POINTER_EXPRESSION
        and safe_decode_text(expr.child_by_field_name(cs.FIELD_OPERATOR)) == "*"
    ):
        operand = expression_type(
            expr.child_by_field_name(cs.TS_FIELD_ARGUMENT), types, lookup, depth + 1
        )
        return element_type(operand, cs.CPP_STD_INDIRECT) or operand
    if expr.type != cs.TS_CPP_CALL_EXPRESSION:
        return None
    func = expr.child_by_field_name(cs.FIELD_FUNCTION)
    if func is None:
        return None
    if func.type == cs.TS_CPP_FIELD_EXPRESSION:
        return _accessor_result(expr, func, types, lookup, depth)
    if func.type == cs.TS_IDENTIFIER and safe_decode_text(func) in types:
        # A call through a local can hide a same-named factory.
        return None
    return utils.std_receiver_type(func) or lookup.factory(expr)


def _accessor_result(
    call: Node, func: Node, types: NameTypes, lookup: ReceiverLookup, depth: int
) -> str | None:
    method = safe_decode_text(func.child_by_field_name(cs.FIELD_FIELD))
    if method not in _ACCESSORS:
        return None
    obj = expression_type(
        func.child_by_field_name(cs.TS_FIELD_ARGUMENT), types, lookup, depth + 1
    )
    if safe_decode_text(func.child_by_field_name(cs.FIELD_OPERATOR)) == (
        cs.CPP_MEMBER_ARROW
    ) and (payload := element_type(obj, cs.CPP_STD_INDIRECT)):
        # `p->get()` calls the payload's own `get`, `p.get()` the wrapper's.
        return lookup.method(payload, method, call)
    if method == cs.CPP_SMART_GET:
        return element_type(obj, cs.CPP_STD_SMART_POINTERS)
    if method == cs.FIELD_VALUE:
        return element_type(obj, frozenset({cs.CPP_STD_OPTIONAL}))
    if payload := element_type(obj, frozenset({cs.CPP_STD_WEAK_POINTER})):
        return f"{cs.CPP_STD_SHARED_POINTER}<{payload}>"
    return None


def _member_type(expr: Node, types: NameTypes, lookup: ReceiverLookup) -> str | None:
    base = expr.child_by_field_name(cs.TS_FIELD_ARGUMENT)
    field = safe_decode_text(expr.child_by_field_name(cs.FIELD_FIELD))
    if not field or base is None:
        return None
    if base.type == cs.CppNodeType.THIS:
        # A parameter or a local hides `item`, never `this->item`.
        return lookup.field(None, field)
    if owner := expression_type(base, types, lookup):
        return lookup.field(element_type(owner, cs.CPP_STD_INDIRECT) or owner, field)
    return None


def projected_receiver(
    member: Node, types: NameTypes, lookup: ReceiverLookup
) -> str | None:
    expr = member.child_by_field_name(cs.TS_FIELD_ARGUMENT)
    if expr is None:
        return None
    if expr.type == cs.TS_CPP_FIELD_EXPRESSION:
        result = _member_type(expr, types, lookup)
    elif expr.type == cs.TS_CPP_SUBSCRIPT_EXPRESSION:
        base = expr.child_by_field_name(cs.TS_FIELD_ARGUMENT)
        collection = expression_type(base, types, lookup)
        result = element_type(collection, cs.CPP_STD_RANGES)
        if result is None and collection and base is not None:
            result = lookup.indexed(collection, base)
    else:
        result = expression_type(expr, types, lookup)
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
