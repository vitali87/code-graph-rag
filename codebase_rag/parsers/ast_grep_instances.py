"""Haskell signature spans and local Haskell/Elixir implementations."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from .. import constants as cs
from .ast_grep_scope import Declaration, DeclKind

if TYPE_CHECKING:
    from ast_grep_py import SgNode

    from ..services import IngestorProtocol
    from .ast_grep_scope import PlacedDefinition


HASKELL = "haskell"
_INSTANCE = "instance"
_PATTERNS = "patterns"
_SIGNATURE = "signature"
_CLASS_BODY = "class_declarations"
_BINDING_LIST = "binding_list"
_CONSTRUCTOR = re.compile(r"^\(?([A-Z][\w']*)(?=[ )]|$)")
_DEFIMPL = "defimpl"
_FOR = "for:"
_TARGET = "target"
_ALIAS = "alias"


def instance_head(node: SgNode, name: str) -> tuple[str, tuple[str, str] | None]:
    if node.kind() == _INSTANCE:
        if patterns := node.field(_PATTERNS):
            types = " ".join(patterns.text().split())
            scope = (
                f"{name}[{types.replace(cs.SEPARATOR_DOT, cs.CPP_TEMPLATE_ARG_DOT)}]"
            )
            # Only an unqualified constructor can name a local type.
            constructor = _CONSTRUCTOR.match(types)
            return scope, (constructor[1], name) if constructor else None
    elif (target := node.field(_TARGET)) and target.text() == _DEFIMPL:
        for args in node.children():
            if args.kind() == cs.TS_ARGUMENTS and (found := _implemented(args)):
                protocol, implementer = found
                scope = cs.SEPARATOR_DOT.join((protocol, implementer))
                return scope, (scope, protocol)
    return name, None


def _implemented(args: SgNode) -> tuple[str, str] | None:
    """The protocol and the type of `defimpl Protocol, for: Type`."""
    protocol = next((n.text() for n in args.children() if n.kind() == _ALIAS), None)
    if not protocol:
        return None
    for pair in args.find_all(kind=cs.TS_PAIR):
        key = pair.field(cs.FIELD_KEY)
        value = pair.field(cs.FIELD_VALUE)
        names_type = value and value.kind() == _ALIAS
        if key and value and names_type and key.text().strip() == _FOR:
            return protocol, value.text()
    return None


def _signature_names(node: SgNode) -> list[str]:
    for child in node.children():
        if child.kind() == _BINDING_LIST:
            return [
                n.text().strip("()")
                for n in child.children()
                if n.is_named() and n.kind() != cs.TS_COMMENT
            ]
    if name := node.field(cs.TS_FIELD_NAME):
        return [
            name.text().strip("()").replace(cs.SEPARATOR_DOT, cs.CPP_TEMPLATE_ARG_DOT)
        ]
    return []


def _signed_function(
    sig: SgNode, names: list[str], functions: dict[tuple[int, str], int]
) -> int | None:
    """The function whose equations follow its signature directly."""
    following = sig.next()
    if len(names) != 1 or not following:
        return None
    start = following.range().start
    if start.line > sig.range().end.line + 1:
        return None
    return functions.get((start.index, names[0]))


def include_signatures(root: SgNode, declarations: list[Declaration]) -> None:
    functions = {
        (d.start, d.name): i
        for i, d in enumerate(declarations)
        if d.kind == DeclKind.FUNCTION
    }
    names_by_start = {
        d.start: d.name for d in declarations if d.kind == DeclKind.FUNCTION
    }
    defaults = {
        body.range().start.index: {
            name
            for child in body.children()
            if (name := names_by_start.get(child.range().start.index))
        }
        for body in root.find_all(kind=_CLASS_BODY)
    }
    for sig in root.find_all(kind=_SIGNATURE):
        span = sig.range()
        names = _signature_names(sig)
        index = _signed_function(sig, names, functions)
        if index is not None:
            declarations[index] = declarations[index]._replace(
                start=span.start.index,
                start_line=span.start.line + 1,
                start_col=span.start.column,
            )
            continue
        # A class may declare its methods without providing defaults.
        # A detached default already supplies a node. Widening it across
        # unrelated methods would make them look nested inside that default.
        parent = sig.parent()
        if not parent or parent.kind() != _CLASS_BODY:
            continue
        implemented = defaults.get(parent.range().start.index, set())
        declarations.extend(
            Declaration(
                DeclKind.FUNCTION,
                name,
                span.start.index,
                span.end.index,
                span.start.line + 1,
                span.end.line + 1,
                span.start.column,
            )
            for name in names
            if name not in implemented
        )


def _visible_class(name: str, scope: str, classes: set[str]) -> str | None:
    """The class `name` means inside `scope`: the nearest one around it."""
    while scope:
        qualified_name = cs.SEPARATOR_DOT.join((scope, name))
        if qualified_name in classes:
            return qualified_name
        scope = scope.rpartition(cs.SEPARATOR_DOT)[0]
    return None


def emit_implementations(
    ingestor: IngestorProtocol,
    placed: list[PlacedDefinition],
    declarations: list[Declaration],
    module_qn: str,
) -> None:
    implementations = {
        d.start: (d.name, d.implementation) for d in declarations if d.implementation
    }
    if not implementations:
        return
    classes = {d.qualified_name for d in placed if d.label == cs.NodeLabel.CLASS}
    links: set[tuple[str, str]] = set()
    for definition in placed:
        if definition.label != cs.NodeLabel.CLASS or not (
            found := implementations.get(definition.start_index)
        ):
            continue
        name, (source, target) = found
        # Written in `Outer`, both ends can be `Outer`'s own.
        scope = definition.qualified_name.removeprefix(module_qn)
        scope = module_qn + scope[: scope.rfind(cs.SEPARATOR_DOT + name)]
        source_qn = (
            definition.qualified_name
            if source == name
            else _visible_class(source, scope, classes)
        )
        target_qn = _visible_class(target, scope, classes)
        if source_qn and target_qn:
            links.add((source_qn, target_qn))
    for source_qn, target_qn in sorted(links):
        ingestor.ensure_relationship_batch(
            (cs.NodeLabel.CLASS, cs.KEY_QUALIFIED_NAME, source_qn),
            cs.RelationshipType.IMPLEMENTS,
            (cs.NodeLabel.CLASS, cs.KEY_QUALIFIED_NAME, target_qn),
        )
