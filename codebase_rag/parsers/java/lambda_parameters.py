"""Read Java callback parameter types before the receiver loses its arguments."""

from ... import constants as cs
from ...types_defs import ASTNode
from ..utils import safe_decode_text
from .element_types import LibraryType, collection_arguments, collection_declaration


def _callback_elements(call: ASTNode, is_library: LibraryType) -> list[ASTNode]:
    method = safe_decode_text(call.child_by_field_name(cs.FIELD_NAME))
    obj = call.child_by_field_name(cs.FIELD_OBJECT)
    if not method or not obj:
        return []
    source = _element_source(method, obj)
    if source is None:
        return []
    receiver, containers = source
    if (declared := collection_declaration(receiver)) is None:
        return []
    for owners in containers:
        if elements := collection_arguments(declared, owners, is_library):
            return elements
    return []


def _element_source(
    method: str, obj: ASTNode
) -> tuple[ASTNode, list[frozenset[str]]] | None:
    """The receiver whose declaration names a callback's element, and the
    types that may hold it there."""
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
            return inner, [cs.JAVA_COLLECTION_TYPES]
        if step not in cs.JAVA_STREAM_PRESERVING:
            return None
        obj = inner
    return obj, _callback_owners(method)


def _callback_owners(method: str) -> list[frozenset[str]]:
    owners: list[frozenset[str]] = []
    if method == "forEach":
        owners += [cs.JAVA_MAP_TYPES, cs.JAVA_COLLECTION_TYPES]
    if method in cs.JAVA_STREAM_CALLBACKS:
        owners.append(cs.JAVA_STREAM_TYPES)
    if method in cs.JAVA_OPTIONAL_CALLBACKS:
        owners.append(cs.JAVA_OPTIONAL_TYPES)
    elif method in cs.JAVA_FUTURE_CALLBACKS:
        owners.append(cs.JAVA_FUTURE_TYPES)
    return owners


def inferred_lambda_parameters(
    lam: ASTNode, is_library: LibraryType
) -> dict[str, ASTNode | None]:
    """The written type of each implicit parameter; None for an unknown one,
    which still hides a field."""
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
    call = _receiving_call(lam)
    elements = _callback_elements(call, is_library) if call else []
    typed = len(elements) == len(names)
    return {
        name: elements[i] if typed else None
        for i, param in enumerate(names)
        if (name := _implicit_name(param))
    }


def _receiving_call(lam: ASTNode) -> ASTNode | None:
    """The method call a lambda is the first argument of."""
    args = lam.parent
    if (
        args
        and args.type == cs.TS_ARGUMENT_LIST
        and args.named_children[0] == lam
        and args.parent
        and args.parent.type == cs.TS_METHOD_INVOCATION
    ):
        return args.parent
    return None


def _implicit_name(param: ASTNode) -> str | None:
    if param.type != cs.TS_FORMAL_PARAMETER:
        return safe_decode_text(param)
    written = safe_decode_text(param.child_by_field_name(cs.FIELD_TYPE))
    if written != cs.JAVA_INFERRED_LOCAL_TYPE:
        return None
    return safe_decode_text(param.child_by_field_name(cs.FIELD_NAME))
