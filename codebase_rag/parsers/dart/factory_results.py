"""Dart locals initialized by top-level calls through the library's imports."""

from __future__ import annotations

from typing import TYPE_CHECKING

from tree_sitter import Node

from ... import constants as cs
from ...types_defs import SpanBinding
from ..utils import safe_decode_text
from .loop_elements import hiding_spans
from .type_inference import _declared_type_name
from .utils import _selector_member_name, dart_binding_spans, dart_body_node

if TYPE_CHECKING:
    from ..call_resolver import CallResolver


def _initializer(node: Node) -> tuple[str, str, str | None] | None:
    if _declared_type_name(node) is not None:
        return None
    values = node.children_by_field_name(cs.FIELD_VALUE)
    if (
        len(values) not in (2, 3)
        or values[0].type != cs.TS_DART_IDENTIFIER
        or not any(
            c.type == cs.TS_DART_ARGUMENT_PART for c in values[-1].named_children
        )
    ):
        return None
    name = safe_decode_text(node.child_by_field_name(cs.FIELD_NAME))
    base = safe_decode_text(values[0])
    member = _selector_member_name(values[1]) if len(values) == 3 else None
    if not name or not base or (len(values) == 3 and not member):
        return None
    return name, base, member


def _initialized(body: Node) -> list[tuple[Node, str, str, str | None]]:
    """The locals of a body, but not of a function in it, that a call by name
    initializes."""
    found: list[tuple[Node, str, str, str | None]] = []
    stack = [body]
    while stack:
        node = stack.pop()
        if node.type in cs.DART_NESTED_SCOPE_NODE_TYPES:
            continue
        if node.type == cs.TS_DART_INITIALIZED_VARIABLE_DEFINITION and (
            binding := _initializer(node)
        ):
            found.append((node, *binding))
        stack.extend(node.named_children)
    return found


def _enclosing_block(node: Node) -> Node | None:
    block = node.parent
    while block is not None and block.type != cs.TS_DART_BLOCK:
        block = block.parent
    return block


def factory_bindings(
    caller: Node, module: str, class_qn: str | None, resolver: CallResolver
) -> list[SpanBinding]:
    body = dart_body_node(caller)
    candidates = _initialized(body) if body is not None else []
    if body is None or not candidates:
        return []
    shadows = dart_binding_spans(
        caller, frozenset(base for _, _, base, _ in candidates)
    )
    spans: list[SpanBinding] = []
    for node, name, base, member in candidates:
        if any(lo <= node.start_byte < hi for lo, hi in shadows.get(base, ())):
            continue
        if class_qn and resolver.class_holds_member(class_qn, base):
            # A member hides a library's function or prefix of its name.
            continue
        result = resolver.dart_factory_result(
            module, base if member else None, member or base
        )
        block = _enclosing_block(node)
        if result and block:
            spans.append((node.end_byte, block.end_byte, name, result))
    # An inner variable of the name holds what its own declaration says.
    return [*hiding_spans(body, spans), *spans]
