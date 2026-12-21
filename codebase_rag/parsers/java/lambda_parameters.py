"""Read Java callback parameter types before the receiver loses its arguments."""

from ... import constants as cs
from ...types_defs import ASTNode
from ..utils import safe_decode_text
from .utils import collection_arguments, collection_declaration


def _callback_elements(call: ASTNode) -> list[ASTNode]:
    method = safe_decode_text(call.child_by_field_name(cs.FIELD_NAME))
    obj = call.child_by_field_name(cs.FIELD_OBJECT)
    if not method or not obj:
        return []
    # A stream keeps its element through filter/peek, but a map can
    # change it. Stop at a projection instead of guessing its result.
    for _ in range(cs.MAX_RECEIVER_CHAIN_HOPS):
        if obj.type != cs.TS_METHOD_INVOCATION:
            break
        step = safe_decode_text(obj.child_by_field_name(cs.FIELD_NAME))
        inner = obj.child_by_field_name(cs.FIELD_OBJECT)
        if not inner:
            break
        if step in cs.JAVA_STREAM_SOURCES and method in cs.JAVA_STREAM_CALLBACKS:
            source = collection_declaration(inner)
            return (
                collection_arguments(source, cs.JAVA_COLLECTION_TYPES) if source else []
            )
        if step not in cs.JAVA_STREAM_PRESERVING:
            return []
        obj = inner

    declared = collection_declaration(obj)
    if not declared:
        return []
    if method == "forEach":
        if entries := collection_arguments(declared, cs.JAVA_MAP_TYPES):
            return entries
        if elements := collection_arguments(declared, cs.JAVA_COLLECTION_TYPES):
            return elements
    if method in cs.JAVA_STREAM_CALLBACKS:
        if elements := collection_arguments(declared, cs.JAVA_STREAM_TYPES):
            return elements
    if method in cs.JAVA_OPTIONAL_CALLBACKS:
        return collection_arguments(declared, cs.JAVA_OPTIONAL_TYPES)
    if method in cs.JAVA_FUTURE_CALLBACKS:
        return collection_arguments(declared, cs.JAVA_FUTURE_TYPES)
    return []


def inferred_lambda_parameters(lam: ASTNode) -> dict[str, str | None]:
    """Bind implicit parameters, including an unknown type hiding a field."""
    params = lam.child_by_field_name(cs.FIELD_PARAMETERS)
    if not params:
        return {}
    names = (
        [params]
        if params.type == cs.TS_IDENTIFIER
        else [
            child
            for child in params.named_children
            if child.type in (cs.TS_IDENTIFIER, cs.TS_FORMAL_PARAMETER)
        ]
    )
    args = lam.parent
    elements: list[ASTNode] = []
    if (
        args
        and args.type == cs.TS_ARGUMENT_LIST
        and args.named_children[0] == lam
        and args.parent
        and args.parent.type == cs.TS_METHOD_INVOCATION
    ):
        elements = _callback_elements(args.parent)
    result: dict[str, str | None] = {}
    for i, param in enumerate(names):
        if param.type == cs.TS_FORMAL_PARAMETER:
            if (
                safe_decode_text(param.child_by_field_name(cs.FIELD_TYPE))
                != cs.JAVA_INFERRED_LOCAL_TYPE
            ):
                continue
            name = safe_decode_text(param.child_by_field_name(cs.FIELD_NAME))
        else:
            name = safe_decode_text(param)
        if name:
            result[name] = (
                safe_decode_text(elements[i]) if len(elements) == len(names) else None
            )
    return result
