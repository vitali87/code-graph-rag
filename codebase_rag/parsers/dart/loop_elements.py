"""Dart for-in variables, scoped to the body of each loop."""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING, NamedTuple

from tree_sitter import Node

from ... import constants as cs
from ...types_defs import SpanBinding
from ..type_bounds import extends_bound
from ..utils import safe_decode_text
from .type_inference import _declared_type_name, _record_binding
from .utils import (
    _bound_names,
    _selector_member_name,
    _walk_named,
    dart_body_node,
)

if TYPE_CHECKING:
    from ..call_resolver import CallResolver

_CLOSURES = (cs.TS_DART_FUNCTION_EXPRESSION, cs.TS_DART_LAMBDA_EXPRESSION)


class _Declared(NamedTuple):
    """A name with the node its type is written on; None where the name hides
    an outer one and nothing says what it holds."""

    name: str | None
    written: Node | None
    # The name and initializer of a variable, which can also tell its class.
    parts: list[Node]


def _name(node: Node) -> str | None:
    return safe_decode_text(node.child_by_field_name(cs.FIELD_NAME))


def _element(declared: Node) -> str | None:
    """The element type a declaration writes for a list, a set or an iterable."""
    if _declared_type_name(declared) not in cs.DART_ITERABLE_TYPES:
        return None
    for part in declared.named_children:
        if part.type == cs.TS_DART_TYPE_ARGUMENTS:
            written = _declared_type_name(part)
            # A type parameter stands for its bound, not for a class so named.
            return extends_bound(declared, written) if written else None
    return None


def _variables(definition: Node) -> Iterator[_Declared]:
    """`List<A> a = f(), b;`: every variable of a local declaration."""
    parts = definition.named_children
    yield _Declared(_name(definition), definition, parts)
    for part in parts:
        if part.type == cs.TS_DART_INITIALIZED_IDENTIFIER:
            names = part.named_children
            yield _Declared(safe_decode_text(names[0]), definition, names)


def _parameters(signature: Node) -> Iterator[_Declared]:
    for node in _walk_named(signature):
        if node.type == cs.TS_DART_FORMAL_PARAMETER:
            for name in _bound_names(node):
                yield _Declared(name, node, [])


def _statement_names(statement: Node) -> Iterator[_Declared]:
    """What a statement declares for the ones after it."""
    if statement.type == cs.TS_DART_LOCAL_FUNCTION_DECLARATION:
        for node in statement.named_children:
            if signature := node.child_by_field_name(cs.FIELD_PARAMETERS):
                yield _Declared(_name(signature), signature, [])
    elif statement.type == cs.TS_LOCAL_VARIABLE_DECLARATION:
        for node in statement.named_children:
            if node.type == cs.TS_DART_INITIALIZED_VARIABLE_DEFINITION:
                yield from _variables(node)
            else:
                yield from (_Declared(name, None, []) for name in _bound_names(node))


def _fields(declaration: Node) -> Iterator[_Declared]:
    for names in declaration.named_children:
        if names.type in cs.DART_FIELD_LIST_TYPES:
            for entry in names.named_children:
                parts = entry.named_children
                name = safe_decode_text(parts[0]) if parts else None
                yield _Declared(name, declaration, parts)


def _members(body: Node) -> Iterator[_Declared]:
    """The fields, getters and methods of a class body, or the functions and
    getters of a file."""
    for member in body.named_children:
        if member.type == cs.TS_DART_DECLARATION:
            yield from _fields(member)
            continue
        if member.type == cs.TS_DART_METHOD_SIGNATURE and member.named_children:
            member = member.named_children[0]
        if member.type in (
            cs.TS_DART_GETTER_SIGNATURE,
            cs.TS_DART_FUNCTION_SIGNATURE,
        ):
            yield _Declared(_name(member), member, [])


def _loop_names(parts: Node) -> Iterator[_Declared]:
    """The variable of `for (x in xs)`, or those of `for (var i = 0; ...)`."""
    for name in _bound_names(parts):
        yield _Declared(name, parts, [])
    for child in parts.named_children:
        yield from _statement_names(child)


def _names_before(block: Node, child: Node) -> Iterator[_Declared]:
    for statement in reversed(block.named_children):
        if statement.start_byte < child.start_byte:
            yield from _statement_names(statement)


def _loop_names_at(loop: Node, child: Node) -> Iterator[_Declared]:
    for parts in loop.named_children:
        if parts.type == cs.TS_DART_FOR_LOOP_PARTS and parts != child:
            yield from _loop_names(parts)


def _names_at(scope: Node, child: Node) -> Iterator[_Declared]:
    """What `scope` binds where its part `child` stands, the last one first."""
    if scope.type == cs.TS_DART_BLOCK:
        yield from _names_before(scope, child)
    elif scope.type in (cs.TS_DART_FOR_STATEMENT, cs.TS_DART_FOR_ELEMENT):
        yield from _loop_names_at(scope, child)
    elif scope.type in _CLOSURES:
        if signature := scope.child_by_field_name(cs.FIELD_PARAMETERS):
            yield from _parameters(signature)
    elif scope.type in (cs.TS_DART_CLASS_BODY, cs.TS_DART_PROGRAM):
        # A method's body follows its signature, which binds its parameters.
        signature = child.prev_named_sibling
        if child.type == cs.TS_DART_FUNCTION_BODY and signature is not None:
            yield from _parameters(signature)
        yield from _members(scope)


def _nearest(site: Node, name: str | None, members_only: bool) -> _Declared | None:
    child, scope = site, site.parent if name else None
    while scope is not None:
        if not members_only or scope.type == cs.TS_DART_CLASS_BODY:
            names = _members(scope) if members_only else _names_at(scope, child)
            found = next((d for d in names if d.name == name), None)
            if found is not None or members_only:
                return found
        child, scope = scope, scope.parent
    return None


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
        members = _members(body) if body is not None else iter(())
        found = next((d for d in members if d.name == member), None)
        element = _element(found.written) if found and found.written else None
        return resolver.resolve_dart_written_type(element, module) if element else None
    return None


def _owner(declared: _Declared) -> str | None:
    """The class a declared name holds."""
    if declared.written is None:
        return None
    types: dict[str, str] = {}
    written = _declared_type_name(declared.written)
    if declared.parts:
        _record_binding(declared.parts, written, types, set())
        written = types.get(declared.name or "")
    return extends_bound(declared.written, written) if written else None


def _is_call(selector: Node) -> bool:
    return any(c.type == cs.TS_DART_ARGUMENT_PART for c in selector.named_children)


def _inferred(
    parts: Node, module: str, locals_: dict[str, str], resolver: CallResolver
) -> str | None:
    """The element of `xs`, `f()`, `this.xs`, `a.xs` and `a.f()`. Any longer
    chain can hold something else, so it stays unknown."""
    values = parts.children_by_field_name(cs.FIELD_VALUE)
    if len(values) > 1 and _is_call(values[-1]):
        values.pop()
    match values:
        case [base] if base.type == cs.TS_DART_IDENTIFIER:
            return _declared_element(_nearest(parts, safe_decode_text(base), False))
        case [base, selector] if member := _selector_member_name(selector):
            if base.type == cs.TS_THIS:
                return _declared_element(_nearest(parts, member, True))
            if base.type == cs.TS_DART_IDENTIFIER:
                name = safe_decode_text(base) or ""
                declared = _nearest(parts, name, False)
                owner = (declared and _owner(declared)) or locals_.get(name)
                return _held_element(resolver, module, owner, member)
    return None


def _declared_element(found: _Declared | None) -> str | None:
    return _element(found.written) if found and found.written else None


def _held_element(
    resolver: CallResolver, module: str, owner: str | None, member: str
) -> str | None:
    """The element of a member of the class `owner` names in `module`."""
    if not owner:
        return None
    class_qn = resolver.resolve_dart_written_type(owner, module)
    return _member_element(resolver, class_qn, member)


def _scoped_names(node: Node) -> tuple[Node | None, list[_Declared]]:
    """The names a declaration or a closure binds, with their scope."""
    if node.type == cs.TS_LOCAL_VARIABLE_DECLARATION:
        return node.parent, list(_statement_names(node))
    if node.type in _CLOSURES and (
        signature := node.child_by_field_name(cs.FIELD_PARAMETERS)
    ):
        return node, list(_parameters(signature))
    return None, []


def hiding_spans(body: Node, spans: list[SpanBinding]) -> Iterator[SpanBinding]:
    """The parts of the spans where another variable hides the bound one."""
    if not spans:
        return
    stack = [body]
    while stack:
        node = stack.pop()
        stack.extend(node.named_children)
        scope, names = _scoped_names(node)
        for declared in names:
            if scope is not None and any(
                name == declared.name and start <= node.start_byte < end
                for start, end, name, _ in spans
            ):
                held = _owner(declared) or cs.UNTYPED_SPAN_BINDING
                yield scope.start_byte, scope.end_byte, declared.name or "", held


def loop_bindings(
    caller: Node, module: str, locals_: dict[str, str], resolver: CallResolver
) -> list[SpanBinding]:
    body = dart_body_node(caller)
    if body is None:
        return []
    loops: list[SpanBinding] = []
    stack = [body]
    while stack:
        node = stack.pop()
        stack.extend(node.named_children)
        if node.type != cs.TS_DART_FOR_LOOP_PARTS or not node.parent:
            continue
        block = node.parent.child_by_field_name(cs.FIELD_BODY)
        if not block or not (name := _name(node)):
            continue
        element = _declared_type_name(node) or _inferred(
            node, module, locals_, resolver
        )
        # The body of a `for` inside a list is a row of nodes, not one.
        end = node.parent.end_byte
        loops.append((block.start_byte, end, name, element or cs.UNTYPED_SPAN_BINDING))
    # A block that is a loop's whole body can declare the name again: of two
    # spans of one length the first counts.
    return [*hiding_spans(body, loops), *loops] if loops else []
