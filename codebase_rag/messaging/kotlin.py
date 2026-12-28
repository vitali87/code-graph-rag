"""Kotlin uses the optional structural parser for both declarations and messages."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .arguments import Call, Value, normalized
from .facts import MAX_NAME, File, Name, Span
from .recognition import METHODS, record
from .scopes import Meaning, Scopes

if TYPE_CHECKING:
    from ast_grep_py import SgNode

_CALLS = frozenset({"constructor_invocation", "call_expression"})
_LISTS = frozenset({"listOf", "arrayOf", "setOf"})
_SCOPES = frozenset({"class_body", "function_declaration", "lambda_literal"})
_MAX_DEPTH = 10


def _child(node: SgNode, kind: str) -> SgNode | None:
    return next((c for c in node.children() if c.kind() == kind), None)


def _called(node: SgNode, depth: int) -> Value:
    callee = node.children()[0].text()
    args = _args(node, depth + 1)
    if callee == "System.getenv" and args:
        return Value(Name(env=args[0].name.literal))
    if callee in _LISTS:
        return Value(items=args)
    return args[0] if callee.startswith("ProducerRecord") and args else Value()


def _value(node: SgNode, depth: int = 0) -> Value:
    if depth > _MAX_DEPTH:
        return Value()
    kind = node.kind()
    if kind == "string_literal" and "$" not in (raw := node.text()):
        return Value(Name(raw[1:-1]).bounded())
    if kind == "simple_identifier":
        return Value(Name(reference=node.text()).bounded())
    if kind == "collection_literal":
        items = [_value(n, depth + 1) for n in node.children() if n.is_named()]
        return Value(items=items)
    return _called(node, depth) if kind == "call_expression" else Value()


def _args(node: SgNode, depth: int = 0) -> list[Value]:
    args = _child(_child(node, "call_suffix") or node, "value_arguments")
    if not args:
        return []
    return [
        _value(arg.children()[-1], depth + 1)
        for arg in args.children()
        if arg.kind() == "value_argument" and arg.children()
    ]


def _size(node: SgNode) -> int:
    place = node.range()
    return place.end.index - place.start.index


def _span(node: SgNode) -> Span:
    place = node.range()
    return Span(
        place.start.line + 1,
        place.start.column,
        place.end.line + 1,
        place.end.column,
    )


def _annotated(node: SgNode) -> str:
    """The function an annotation stands on."""
    current = node.parent()
    while current and current.kind() != "function_declaration":
        current = current.parent()
    fn = _child(current, "simple_identifier") if current else None
    return fn.text() if fn else ""


def _declare(scopes: Scopes, node: SgNode) -> None:
    variable = _child(node, "variable_declaration")
    name = _child(variable, "simple_identifier") if variable else None
    if name:
        value = _value([c for c in node.children() if c.is_named()][-1])
        items = tuple(item.name for item in value.items)
        scopes.declare(name.text(), Meaning(value.name, items=items))


def _enter(scopes: Scopes, node: SgNode) -> None:
    scopes.enter(member=node.kind() == "class_body")
    if scopes.member:
        _ahead(scopes, node)
    params = _child(node, "function_value_parameters")
    for param in params.children() if params else ():
        name = _child(param, "simple_identifier")
        if param.kind() == "parameter" and name:
            scopes.declare(name.text())


def _ahead(scopes: Scopes, body: SgNode) -> None:
    for node in body.children():
        if node.kind() == "property_declaration":
            _declare(scopes, node)


def _call(scopes: Scopes, node: SgNode) -> None:
    callee = next((c for c in node.children() if c.is_named()), None)
    if callee is None or _size(callee) > MAX_NAME:
        return
    receiver, _, name = callee.text().rpartition(".")
    if normalized(name) in METHODS:
        creates = node.kind() == "constructor_invocation"
        handler = _annotated(node) if creates else ""
        call = Call(receiver, name, _span(node), _args(node), handler=handler)
        record(scopes, call)


def read_kotlin(data: bytes, file: File) -> None:
    try:
        from ast_grep_py import SgRoot
    except ImportError:
        return
    root = SgRoot(data.decode("utf-8", errors="replace"), "kotlin").root()
    scopes = Scopes(file)
    _ahead(scopes, root)
    pending: list[SgNode | None] = [root]
    while pending:
        node = pending.pop()
        if node is None:
            scopes.leave()
            continue
        kind = node.kind()
        if kind in _SCOPES:
            _enter(scopes, node)
            pending.append(None)
        elif kind == "property_declaration" and not scopes.member:
            _declare(scopes, node)
        elif kind in _CALLS:
            _call(scopes, node)
        pending.extend(reversed([c for c in node.children() if c.is_named()]))
