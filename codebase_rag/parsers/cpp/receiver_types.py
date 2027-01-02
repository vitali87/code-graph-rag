"""Follow C++ standard wrappers only through operations exposing an element."""

from typing import Protocol

from tree_sitter import Node

from ... import constants as cs
from ..utils import safe_decode_text
from . import utils
from .utils import element_type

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

    def method(self, owner: str | None, name: str, call: Node) -> str | None:
        """What a member function returns for this call.

        One of `owner`, or of the class around the call without it.
        """

    def indexed(self, collection: str, base: Node) -> str | None:
        """What `base[i]` is, a `collection` that is no standard container."""

    def unaliased(self, type_name: str | None) -> str | None:
        """The standard wrapper a type is the project's own name for, or the
        type itself. None when the name does not say what the wrapper holds."""


def held_element(
    type_name: str | None, wrappers: frozenset[str], lookup: ReceiverLookup
) -> str | None:
    """What a type holds when it is one of the standard `wrappers`."""
    return lookup.unaliased(element_type(type_name, wrappers))


def expression_type(
    expr: Node | None, types: NameTypes, lookup: ReceiverLookup, depth: int = 0
) -> str | None:
    """The type of a name, a member, or what a call returns."""
    if expr is None or depth >= cs.MAX_RECEIVER_CHAIN_HOPS:
        return None
    return lookup.unaliased(_written_type(expr, types, lookup, depth))


def _written_type(
    expr: Node, types: NameTypes, lookup: ReceiverLookup, depth: int
) -> str | None:
    match expr.type:
        case cs.TS_IDENTIFIER:
            return types.get(safe_decode_text(expr) or "")
        case cs.TS_CPP_NEW_EXPRESSION | cs.TS_CPP_COMPOUND_LITERAL_EXPRESSION:
            node = expr.child_by_field_name(cs.FIELD_TYPE)
            return utils.new_expression_class_path(node) if node is not None else None
        case cs.TS_PARENTHESIZED_EXPRESSION if expr.named_child_count == 1:
            return expression_type(expr.named_children[0], types, lookup, depth + 1)
        case cs.TS_CPP_POINTER_EXPRESSION if (
            safe_decode_text(expr.child_by_field_name(cs.FIELD_OPERATOR)) == "*"
        ):
            operand = expression_type(
                expr.child_by_field_name(cs.TS_FIELD_ARGUMENT), types, lookup, depth + 1
            )
            if operand in cs.CPP_STD_ITERATOR_NAMES:
                # Of an unknown container: `*it` is an element, no iterator.
                return None
            return held_element(operand, cs.CPP_STD_INDIRECT, lookup) or operand
        case cs.TS_CPP_CALL_EXPRESSION:
            return _call_type(expr, types, lookup, depth)
        case cs.TS_CPP_FIELD_EXPRESSION:
            return _member_type(expr, types, lookup, depth)
        case cs.TS_CPP_SUBSCRIPT_EXPRESSION:
            return _indexed_type(expr, types, lookup, depth)
        case cs.TS_CPP_CAST_EXPRESSION:
            written = expr.child_by_field_name(cs.FIELD_TYPE)
            named = written and written.child_by_field_name(cs.FIELD_TYPE)
            return utils.held_type(named) if named else None
        case cs.TS_CPP_ASSIGNMENT_EXPRESSION:
            return expression_type(
                expr.child_by_field_name(cs.FIELD_LEFT), types, lookup, depth + 1
            )
    return None


def _indexed_type(
    expr: Node, types: NameTypes, lookup: ReceiverLookup, depth: int
) -> str | None:
    base = expr.child_by_field_name(cs.TS_FIELD_ARGUMENT)
    collection = expression_type(base, types, lookup, depth + 1)
    result = element_type(collection, cs.CPP_STD_INDEXED)
    if result is None and collection and base is not None:
        return lookup.indexed(collection, base)
    return result


def _call_type(
    call: Node, types: NameTypes, lookup: ReceiverLookup, depth: int
) -> str | None:
    func = call.child_by_field_name(cs.FIELD_FUNCTION)
    if func is None:
        return None
    if func.type == cs.TS_CPP_FIELD_EXPRESSION:
        return _method_result(call, func, types, lookup, depth)
    if func.type == cs.TS_IDENTIFIER and safe_decode_text(func) in types:
        # A call through a local can hide a same-named factory.
        return None
    return (
        utils.cast_type(func) or utils.std_receiver_type(func) or lookup.factory(call)
    )


def _method_result(
    call: Node, func: Node, types: NameTypes, lookup: ReceiverLookup, depth: int
) -> str | None:
    callee = func.child_by_field_name(cs.FIELD_FIELD)
    method = utils.callee_name(callee)
    base = func.child_by_field_name(cs.TS_FIELD_ARGUMENT)
    if not method or base is None:
        return None
    if base.type == cs.CppNodeType.THIS:
        return lookup.method(None, method, call)
    obj = expression_type(base, types, lookup, depth + 1)
    if obj is None:
        return None
    payload = held_element(obj, cs.CPP_STD_INDIRECT, lookup)
    if payload and safe_decode_text(func.child_by_field_name(cs.FIELD_OPERATOR)) == (
        cs.CPP_MEMBER_ARROW
    ):
        # `p->get()` calls the payload's own `get`, `p.get()` the wrapper's.
        obj = payload
    if utils.called_template(callee):
        # No accessor of a standard wrapper is a template.
        return lookup.method(obj, method, call)
    if method in cs.CPP_STD_ITERATOR_SOURCES and (iterator := utils.iterator_type(obj)):
        return iterator
    if method in cs.CPP_STD_ELEMENT_ACCESSORS and (
        element := element_type(obj, cs.CPP_STD_INDEXED)
    ):
        return element
    if method in _ACCESSORS and cs.CHAR_ANGLE_OPEN in obj:
        return _accessor_result(obj, method)
    return lookup.method(obj, method, call)


def _accessor_result(wrapper: str, method: str) -> str | None:
    if method == cs.CPP_SMART_GET:
        return element_type(wrapper, cs.CPP_STD_SMART_POINTERS)
    if method == cs.FIELD_VALUE:
        return element_type(wrapper, frozenset({cs.CPP_STD_OPTIONAL}))
    if payload := element_type(wrapper, frozenset({cs.CPP_STD_WEAK_POINTER})):
        return f"{cs.CPP_STD_SHARED_POINTER}<{payload}>"
    return None


def _member_type(
    expr: Node, types: NameTypes, lookup: ReceiverLookup, depth: int = 0
) -> str | None:
    base = expr.child_by_field_name(cs.TS_FIELD_ARGUMENT)
    field = safe_decode_text(expr.child_by_field_name(cs.FIELD_FIELD))
    if not field or base is None:
        return None
    if base.type == cs.CppNodeType.THIS:
        # A parameter or a local hides `item`, never `this->item`.
        return lookup.field(None, field)
    if owner := expression_type(base, types, lookup, depth + 1):
        held = held_element(owner, cs.CPP_STD_INDIRECT, lookup) or owner
        if held.startswith(cs.CPP_STD_PAIR + cs.CHAR_ANGLE_OPEN):
            if field != cs.CPP_PAIR_SECOND:
                return None
            return held_element(held, frozenset({cs.CPP_STD_PAIR}), lookup)
        return lookup.field(held, field)
    return None


def projected_receiver(
    member: Node, types: NameTypes, lookup: ReceiverLookup
) -> str | None:
    expr = member.child_by_field_name(cs.TS_FIELD_ARGUMENT)
    if expr is None:
        return None
    result = _receiver_result(expr, types, lookup)
    if (
        safe_decode_text(member.child_by_field_name(cs.FIELD_OPERATOR))
        == cs.CPP_MEMBER_ARROW
    ):
        if payload := held_element(result, cs.CPP_STD_INDIRECT, lookup):
            return payload
    # Plain locals still take the usual typed receiver path. Do not
    # dispatch wrapper methods like p.reset() on the payload.
    return result if expr.type != cs.TS_IDENTIFIER else None


def _receiver_result(
    expr: Node, types: NameTypes, lookup: ReceiverLookup
) -> str | None:
    if expr.type == cs.TS_CPP_FIELD_EXPRESSION:
        return lookup.unaliased(_member_type(expr, types, lookup))
    result = expression_type(expr, types, lookup)
    if expr.type != cs.TS_CPP_CALL_EXPRESSION or element_type(
        result, cs.CPP_STD_INDIRECT
    ):
        return result
    # A bare factory may be inherited or shadowed. Keep the normal chain
    # lookup for its non-wrapper return type. `Widget().draw()` builds its
    # class, and a cast names it.
    func = expr.child_by_field_name(cs.FIELD_FUNCTION)
    if func is None or result is None:
        return None
    built = result.rpartition(cs.SEPARATOR_DOT)[2] == safe_decode_text(func)
    named = func.type == cs.TS_CPP_FIELD_EXPRESSION or utils.cast_type(func)
    return result if built or named else None
