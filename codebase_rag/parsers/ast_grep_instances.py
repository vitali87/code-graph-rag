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
        for arg in node.children():
            if arg.kind() != cs.TS_ARGUMENTS:
                continue
            protocol = next(
                (n.text() for n in arg.children() if n.kind() == _ALIAS), None
            )
            if not protocol:
                break
            for pair in arg.find_all(kind=cs.TS_PAIR):
                key = pair.field(cs.FIELD_KEY)
                value = pair.field(cs.FIELD_VALUE)
                if (
                    key
                    and key.text().strip() == _FOR
                    and value
                    and value.kind() == _ALIAS
                ):
                    scope = cs.SEPARATOR_DOT.join((protocol, value.text()))
                    return scope, (scope, protocol)
    return name, None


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


def include_signatures(root: SgNode, declarations: list[Declaration]) -> None:
    functions = {
        (d.start, d.name): i
        for i, d in enumerate(declarations)
        if d.kind == DeclKind.FUNCTION
    }
    names_by_start = {offset: name for offset, name in functions}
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
        following = sig.next()
        if len(names) == 1 and following:
            start = following.range().start
            index = functions.get((start.index, names[0]))
            if index is not None and start.line <= span.end.line + 1:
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
        for name in names:
            if name in defaults.get(parent.range().start.index, set()):
                continue
            declarations.append(
                Declaration(
                    DeclKind.FUNCTION,
                    name,
                    span.start.index,
                    span.end.index,
                    span.start.line + 1,
                    span.end.line + 1,
                    span.start.column,
                )
            )


def emit_implementations(
    ingestor: IngestorProtocol,
    placed: list[PlacedDefinition],
    declarations: list[Declaration],
    module_qn: str,
) -> None:
    links = {d.implementation for d in declarations if d.implementation}
    if not links:
        return
    classes = {d.qualified_name for d in placed if d.label == cs.NodeLabel.CLASS}
    for source, target in sorted(links):
        source_qn = cs.SEPARATOR_DOT.join((module_qn, source))
        target_qn = cs.SEPARATOR_DOT.join((module_qn, target))
        if source_qn in classes and target_qn in classes:
            ingestor.ensure_relationship_batch(
                (cs.NodeLabel.CLASS, cs.KEY_QUALIFIED_NAME, source_qn),
                cs.RelationshipType.IMPLEMENTS,
                (cs.NodeLabel.CLASS, cs.KEY_QUALIFIED_NAME, target_qn),
            )
