"""Only a sent net/http request names an outbound dependency."""

from tree_sitter import Node

from ... import constants as cs
from ..go.utils import declaration_at, local_bindings
from ..utils import safe_decode_text
from .constants import (
    GO_HTTP_CLIENT,
    GO_HTTP_DEFAULT_CLIENT,
    GO_HTTP_METHOD_PREFIX,
    GO_HTTP_REQUESTS,
    GO_HTTP_SEND,
    HTTP_READ_VERBS,
    HTTP_WRITE_VERBS,
    IODirection,
)
from .extract import call_name, normalise, target_arg_node


def _constructor(declaration: Node | None, name: str) -> Node | None:
    if not declaration or declaration.type != cs.TS_GO_SHORT_VAR_DECLARATION:
        return None
    left = declaration.child_by_field_name(cs.FIELD_LEFT)
    right = declaration.child_by_field_name(cs.FIELD_RIGHT)
    if (
        not left
        or safe_decode_text(left.named_child(0)) != name
        or not right
        or right.named_child_count != 1
    ):
        return None
    return right.named_child(0)


def _http_client(name: str, receiver: Node | None, imports: dict[str, str]) -> bool:
    if not receiver:
        return normalise(name, imports) == GO_HTTP_DEFAULT_CLIENT
    typ = receiver.child_by_field_name(cs.FIELD_TYPE)
    if receiver.type == cs.TS_GO_SHORT_VAR_DECLARATION:
        value = _constructor(receiver, name)
        if value and value.type == cs.TS_GO_UNARY_EXPRESSION:
            value = value.named_child(0)
        if value and value.type == cs.TS_GO_COMPOSITE_LITERAL:
            typ = value.child_by_field_name(cs.FIELD_TYPE)
    if typ and typ.type == cs.TS_GO_POINTER_TYPE:
        typ = typ.named_child(0)
    return normalise(safe_decode_text(typ), imports) == GO_HTTP_CLIENT


def _rewritten(scope: Node, declaration: Node, call: Node, name: str) -> bool:
    stack = [scope]
    while stack:
        node = stack.pop()
        if node.end_byte <= declaration.end_byte or node.start_byte >= call.start_byte:
            continue
        if node.type in (cs.TS_GO_ASSIGNMENT_STATEMENT, cs.TS_GO_SHORT_VAR_DECLARATION):
            left = node.child_by_field_name(cs.FIELD_LEFT)
            if left and any(
                (safe_decode_text(c) or "").partition(cs.SEPARATOR_DOT)[0] == name
                for c in left.named_children
            ):
                return True
        stack.extend(node.named_children)
    return False


def sent_request(
    node: Node, raw: str, imports: dict[str, str]
) -> tuple[IODirection, Node] | None:
    client, _, method = raw.rpartition(cs.SEPARATOR_DOT)
    if method != GO_HTTP_SEND or not client:
        return None
    scope = node.parent
    while scope and scope.type not in cs.TS_GO_FUNCTION_SCOPES:
        scope = scope.parent
    name = safe_decode_text(target_arg_node(node, 0))
    if not name or not scope:
        return None
    bindings = local_bindings(scope)
    receiver = declaration_at(
        bindings, client.partition(cs.SEPARATOR_DOT)[0], node.start_byte
    )
    if not _http_client(client, receiver, imports):
        return None
    declaration = declaration_at(bindings, name, node.start_byte)
    if (
        declaration is None
        or not (call := _constructor(declaration, name))
        or call.type != cs.TS_GO_CALL_EXPRESSION
    ):
        return None
    constructor = call_name(call)
    if not constructor or declaration_at(
        bindings, constructor.partition(cs.SEPARATOR_DOT)[0], call.start_byte
    ):
        return None
    index = GO_HTTP_REQUESTS.get(normalise(constructor, imports) or "")
    if index is None or _rewritten(scope, declaration, node, name):
        return None
    url = target_arg_node(call, index)
    if not url:
        return None
    verb = safe_decode_text(target_arg_node(call, index - 1)) or ""
    verb = (
        (normalise(verb, imports) or "")
        .removeprefix(GO_HTTP_METHOD_PREFIX)
        .strip('"')
        .upper()
    )
    direction = IODirection.READ_WRITE
    if verb in HTTP_READ_VERBS:
        direction = IODirection.READ
    elif verb in HTTP_WRITE_VERBS:
        direction = IODirection.WRITE
    return direction, url
