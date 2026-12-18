"""Dart for-in variables, scoped to the body of each loop."""

from __future__ import annotations

from typing import TYPE_CHECKING

from tree_sitter import Node

from ... import constants as cs
from ...types_defs import SpanBinding
from ..utils import safe_decode_text
from .type_inference import _declared_type_name, _record_binding
from .utils import _selector_member_name, dart_body_node

if TYPE_CHECKING:
    from ..call_resolver import CallResolver


def _name(node: Node) -> str | None:
    ident = node.child_by_field_name(cs.FIELD_NAME)
    return safe_decode_text(ident) if ident else None


def _element(decl: Node) -> str | None:
    if _declared_type_name(decl) not in cs.DART_ITERABLE_TYPES:
        return None
    for part in decl.named_children:
        if part.type == cs.TS_DART_TYPE_ARGUMENTS:
            return _declared_type_name(part)
    return None


def _declarations(
    scope: Node,
    elements: dict[str, str],
    owners: dict[str, str],
    before: int | None = None,
) -> None:
    for member in scope.named_children:
        if before is not None and member.start_byte >= before:
            break
        if member.type in (
            cs.TS_DART_METHOD_SIGNATURE,
            cs.TS_DART_LOCAL_VARIABLE_DECLARATION,
        ):
            if not member.named_children:
                continue
            member = member.named_children[0]
        if member.type == cs.TS_DART_DECLARATION:
            for part in member.named_children:
                if part.type != cs.TS_DART_INITIALIZED_IDENTIFIER_LIST:
                    continue
                for field in part.named_children:
                    if field.type != cs.TS_DART_INITIALIZED_IDENTIFIER:
                        continue
                    _record_binding(
                        field.named_children, _declared_type_name(member), owners, set()
                    )
                    if (
                        field.named_children
                        and (name := safe_decode_text(field.named_children[0]))
                        and (element := _element(member))
                    ):
                        elements[name] = element
        elif member.type in (
            cs.TS_DART_GETTER_SIGNATURE,
            cs.TS_DART_FUNCTION_SIGNATURE,
            cs.TS_DART_FORMAL_PARAMETER,
            cs.TS_DART_INITIALIZED_VARIABLE_DEFINITION,
        ):
            if name := _name(member):
                if element := _element(member):
                    elements[name] = element
                elif member.type in (
                    cs.TS_DART_FORMAL_PARAMETER,
                    cs.TS_DART_INITIALIZED_VARIABLE_DEFINITION,
                ):
                    # A local or parameter hides even a typed iterable field.
                    elements.pop(name, None)
                    owners.pop(name, None)


def _member_element(resolver: CallResolver, class_qn: str, member: str) -> str | None:
    module, _, name = class_qn.rpartition(cs.SEPARATOR_DOT)
    engine = resolver.type_inference
    path = engine.module_qn_to_file_path.get(module)
    if path is None or not (entry := engine.ast_cache.load(path)):
        return None
    for cls in entry[0].named_children:
        if cls.type != cs.TS_DART_CLASS_DEFINITION or _name(cls) != name:
            continue
        body = cls.child_by_field_name(cs.FIELD_BODY)
        if not body:
            return None
        elements: dict[str, str] = {}
        _declarations(body, elements, {})
        if element := elements.get(member):
            return resolver.resolve_dart_written_type(element, module)
    return None


def _inferred(
    parts: Node,
    caller: Node,
    module: str,
    locals_: dict[str, str],
    resolver: CallResolver,
) -> str | None:
    values = parts.children_by_field_name(cs.FIELD_VALUE)
    if (
        not values
        or values[0].type != cs.TS_DART_IDENTIFIER
        or not (base := safe_decode_text(values[0]))
    ):
        return None
    elements: dict[str, str] = {}
    owners: dict[str, str] = {}
    scopes = []
    scope = parts.parent
    while scope is not None:
        if scope.type in (cs.TS_DART_PROGRAM, cs.TS_DART_CLASS_BODY, cs.TS_DART_BLOCK):
            scopes.append(scope)
        scope = scope.parent
    for scope in reversed(scopes):
        if scope.type != cs.TS_DART_BLOCK:
            _declarations(scope, elements, owners)
    for params in caller.named_children:
        if params.type == cs.TS_DART_FORMAL_PARAMETER_LIST:
            _declarations(params, elements, owners)
    for scope in reversed(scopes):
        if scope.type == cs.TS_DART_BLOCK:
            _declarations(scope, elements, owners, parts.start_byte)
    if len(values) > 1 and (member := _selector_member_name(values[1])):
        if owner := locals_.get(base) or owners.get(base):
            qn = resolver.resolve_dart_written_type(owner, module)
            return _member_element(resolver, qn, member)
        return None
    return elements.get(base)


def loop_bindings(
    caller: Node, module: str, locals_: dict[str, str], resolver: CallResolver
) -> list[SpanBinding]:
    body = dart_body_node(caller)
    stack = [body] if body is not None else []
    spans: list[SpanBinding] = []
    while stack:
        node = stack.pop()
        stack.extend(node.named_children)
        if node.type != cs.TS_DART_FOR_LOOP_PARTS or not node.parent:
            continue
        block = node.parent.child_by_field_name(cs.FIELD_BODY)
        if not block or not (name := _name(node)):
            continue
        element = _declared_type_name(node) or _inferred(
            node, caller, module, locals_, resolver
        )
        spans.append(
            (block.start_byte, block.end_byte, name, element or cs.UNTYPED_SPAN_BINDING)
        )
    return spans
