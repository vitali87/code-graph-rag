"""Kotlin uses the optional structural parser for both declarations and messages."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .arguments import Call, Value, normalized
from .facts import File, Name, Span
from .recognition import METHODS, record

if TYPE_CHECKING:
    from ast_grep_py import SgNode


def _child(node: SgNode, kind: str) -> SgNode | None:
    return next((c for c in node.children() if c.kind() == kind), None)


def _value(node: SgNode, depth: int = 0) -> Value:
    if depth > 10:
        return Value()
    if node.kind() == "string_literal":
        raw = node.text()
        if "$" not in raw:
            return Value(Name(raw[1:-1]))
    if node.kind() == "simple_identifier":
        return Value(Name(reference=node.text()))
    if node.kind() == "collection_literal":
        return Value(
            items=[_value(n, depth + 1) for n in node.children() if n.is_named()]
        )
    if node.kind() == "call_expression":
        callee = node.children()[0].text()
        args = _args(node, depth + 1)
        if callee == "System.getenv" and args:
            return Value(Name(env=args[0].name.literal))
        if callee in ("listOf", "arrayOf", "setOf"):
            return Value(items=args)
        if callee.startswith("ProducerRecord") and args:
            return args[0]
    return Value()


def _args(node: SgNode, depth: int = 0) -> list[Value]:
    args = _child(_child(node, "call_suffix") or node, "value_arguments")
    if not args:
        return []
    return [
        _value(arg.children()[-1], depth + 1)
        for arg in args.children()
        if arg.kind() == "value_argument" and arg.children()
    ]


def read_kotlin(data: bytes, file: File) -> None:
    try:
        from ast_grep_py import SgRoot
    except ImportError:
        return
    root = SgRoot(data.decode("utf-8", errors="replace"), "kotlin").root()
    pending = [root]
    while pending:
        node = pending.pop()
        children = [c for c in node.children() if c.is_named()]
        pending.extend(reversed(children))
        if node.kind() == "property_declaration" and len(children) >= 2:
            variable = _child(node, "variable_declaration")
            if variable and (identifier := _child(variable, "simple_identifier")):
                file.constants[identifier.text()] = _value(children[-1]).name
        if (
            node.kind() not in ("constructor_invocation", "call_expression")
            or not children
        ):
            continue
        receiver, _, name = children[0].text().rpartition(".")
        if normalized(name) not in METHODS:
            continue
        location = node.range()
        span = Span(
            location.start.line + 1,
            location.start.column,
            location.end.line + 1,
            location.end.column,
        )
        handler = ""
        if node.kind() == "constructor_invocation":
            current = node.parent()
            while current and current.kind() != "function_declaration":
                current = current.parent()
            if current and (fn := _child(current, "simple_identifier")):
                handler = fn.text()
        record(file, Call(receiver, name, span, _args(node), handler=handler))
