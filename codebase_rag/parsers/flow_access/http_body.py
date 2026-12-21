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


def body_channel(verb: str | None, via: str) -> str:
    if verb in cs.HTTP_WRITE_VERBS and via in PY_HTTP_BODY_CHANNELS:
        return f"{cs.HTTP_BODY_VIA_PREFIX}{verb}"
    return ""


def _is_body(value: Node | None, imports: dict[str, str]) -> bool:
    if value is None:
        return False
    if value.type == cs.TS_PY_TYPE and value.named_child_count == 1:
        value = value.named_children[0]
    return (
        value.type == cs.TS_PY_CALL
        and normalise(call_name(value), imports) in FASTAPI_BODY_FACTORIES
    )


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
    body = None
    for param in parameters.named_children:
        annotation = param.child_by_field_name(cs.FIELD_TYPE)
        metadata = annotated_arguments(annotation)[1:] if annotation is not None else ()
        if not _is_body(param.child_by_field_name(cs.FIELD_VALUE), imports) and not any(
            _is_body(value, imports) for value in metadata
        ):
            continue
        if body is not None:
            return None
        name = param.child_by_field_name(cs.FIELD_NAME) or param.named_children[0]
        if name.type != cs.TS_PY_IDENTIFIER:
            return None
        body = safe_decode_text(name)
    return body
