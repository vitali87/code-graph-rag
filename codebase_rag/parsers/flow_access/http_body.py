"""HTTP payload evidence for the Python flow walk."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ... import constants as cs
from ..endpoints import parse_route_decorator
from ..io_access.extract import call_name, normalise
from ..py.utils import annotated_arguments
from ..utils import safe_decode_text
from .constants import FASTAPI_BODY_FACTORIES, PY_HTTP_BODY_CHANNELS

if TYPE_CHECKING:
    from tree_sitter import Node

    from ...types_defs import PropertyDict


def body_channel(verb: str | None, via: str) -> str:
    if verb in cs.HTTP_WRITE_VERBS and via in PY_HTTP_BODY_CHANNELS:
        return f"{cs.HTTP_BODY_VIA_PREFIX}{verb}"
    return ""


def sent_body(channel: str) -> PropertyDict:
    """What a request flow records of the body it is sent on in, if any.

    Its `via` already names the handler's parameter.
    """
    method = channel.removeprefix(cs.HTTP_BODY_VIA_PREFIX)
    if not method or method == channel:
        return {}
    return {cs.KEY_HTTP_METHOD: method, cs.KEY_SENDS_BODY: True}


def _body_call(value: Node | None, imports: dict[str, str]) -> Node | None:
    if value is None:
        return None
    if value.type == cs.TS_PY_TYPE and value.named_child_count == 1:
        value = value.named_children[0]
    if value.type != cs.TS_PY_CALL:
        return None
    return (
        value
        if normalise(call_name(value), imports) in FASTAPI_BODY_FACTORIES
        else None
    )


def _may_embed(call: Node) -> bool:
    # A keyed field cannot be treated as the whole payload. A dynamic
    # embed flag or keyword expansion can select that layout at runtime.
    arguments = call.child_by_field_name(cs.TS_FIELD_ARGUMENTS)
    if arguments is None:
        return False
    for arg in arguments.named_children:
        if arg.type == cs.TS_PY_DICTIONARY_SPLAT:
            return True
        if (
            arg.type == cs.TS_PY_KEYWORD_ARGUMENT
            and safe_decode_text(arg.child_by_field_name(cs.FIELD_NAME)) == "embed"
        ):
            value = arg.child_by_field_name(cs.FIELD_VALUE)
            if value is None or value.type not in (cs.TS_PY_FALSE, cs.TS_PY_NONE):
                return True
    return False


def _body_calls(param: Node, imports: dict[str, str]) -> list[Node]:
    annotation = param.child_by_field_name(cs.FIELD_TYPE)
    metadata = annotated_arguments(annotation)[1:] if annotation is not None else ()
    return [
        call
        for value in (param.child_by_field_name(cs.FIELD_VALUE), *metadata)
        if (call := _body_call(value, imports)) is not None
    ]


def request_body_parameter(caller: Node, imports: dict[str, str]) -> str | None:
    """Only an explicit, single body binding identifies the request value.

    A route can take query, path, header and dependency arguments as well.
    Two Body parameters split the payload by key, which this walk cannot see.
    """
    parent = caller.parent
    if parent is None or parent.type != cs.TS_PY_DECORATED_DEFINITION:
        return None
    if not any(
        child.type == cs.TS_DECORATOR
        and parse_route_decorator(safe_decode_text(child) or "")
        for child in parent.named_children
    ):
        return None
    parameters = caller.child_by_field_name(cs.FIELD_PARAMETERS)
    if parameters is None:
        return None
    bodies = [
        (param, calls)
        for param in parameters.named_children
        if (calls := _body_calls(param, imports))
    ]
    if len(bodies) != 1:
        return None
    param, calls = bodies[0]
    if len(calls) != 1 or _may_embed(calls[0]):
        return None
    name = param.child_by_field_name(cs.FIELD_NAME) or param.named_children[0]
    return safe_decode_text(name) if name.type == cs.TS_PY_IDENTIFIER else None
