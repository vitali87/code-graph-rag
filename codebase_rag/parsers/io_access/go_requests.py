"""Only a sent net/http request names an outbound dependency."""

from tree_sitter import Node

from ... import constants as cs
from ..go_bindings import GoLocalBindings, declaration_at, local_bindings
from ..utils import safe_decode_text
from .constants import (
    GO_HTTP_CLIENT,
    GO_HTTP_DEFAULT_CLIENT,
    GO_HTTP_METHOD_PREFIX,
    GO_HTTP_REQUESTS,
    GO_HTTP_SEND,
    HTTP_VERB_DIRECTIONS,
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
) -> tuple[str | None, Node] | None:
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
    call = _constructor(declaration, name)
    if declaration is None or call is None:
        return None
    index = _constructor_url_index(call, bindings, imports)
    if index is None or _rewritten(scope, declaration, node, name):
        return None
    url = target_arg_node(call, index)
    if not url:
        return None
    verb = _written_verb(target_arg_node(call, index - 1), imports)
    return (verb if verb in HTTP_VERB_DIRECTIONS else None), url


def _constructor_url_index(
    call: Node, bindings: GoLocalBindings, imports: dict[str, str]
) -> int | None:
    """Where net/http's own request constructor takes its URL."""
    if call.type != cs.TS_GO_CALL_EXPRESSION or not (constructor := call_name(call)):
        return None
    root = constructor.partition(cs.SEPARATOR_DOT)[0]
    if declaration_at(bindings, root, call.start_byte):
        return None
    return GO_HTTP_REQUESTS.get(normalise(constructor, imports) or "")


def _written_verb(node: Node | None, imports: dict[str, str]) -> str:
    raw = safe_decode_text(node) or ""
    resolved = normalise(raw, imports) or ""
    if resolved.startswith(GO_HTTP_METHOD_PREFIX):
        return resolved.removeprefix(GO_HTTP_METHOD_PREFIX).upper()
    return raw[1:-1].upper() if raw.startswith(('"', "`")) else ""
