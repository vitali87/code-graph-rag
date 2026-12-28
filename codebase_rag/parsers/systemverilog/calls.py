"""Resolve statically named instances, task enables and function calls."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, NamedTuple

from ... import constants as cs
from ...language_spec import systemverilog_name
from ...types_defs import FunctionRegistryTrieProtocol, PropertyDict
from ..utils import node_site_properties, safe_decode_text
from .imports import Project
from .scopes import CALLABLES, CLASSES, Scopes, blocks
from .syntax import (
    Span,
    ancestors,
    children,
    identifiers,
    owners,
    qualifier,
    scope_span,
)

if TYPE_CHECKING:
    from tree_sitter import Node

    from ...services import IngestorProtocol


class _Target(NamedTuple):
    label: str
    qn: str


def _instance(node: Node) -> tuple[str, str] | None:
    parent = node.parent
    if parent is None or parent.type not in cs.SV_INSTANTIATIONS:
        return None
    reference = parent.child_by_field_name(cs.SV_INSTANCE_TYPE)
    binding = next(children(node, cs.SV_NAME_OF_INSTANCE), None)
    if binding and (unit := safe_decode_text(reference)):
        if name := safe_decode_text(binding.child_by_field_name(cs.SV_INSTANCE_NAME)):
            return name, unit
    return None


def _site(node: Node) -> PropertyDict:
    props = node_site_properties(node)
    props[cs.KEY_RESOLUTION] = cs.EdgeResolution.EXACT
    if node.type == cs.SV_INSTANCE:
        args = next(children(node, cs.SV_PORTS), None)
        if args is None:
            return props
        names = [
            name
            for port in children(args, cs.SV_NAMED_PORT)
            if (name := safe_decode_text(port.child_by_field_name(cs.SV_PORT_NAME)))
        ]
    else:
        body = next(children(node, cs.SV_METHOD_BODY), node)
        args = next(children(body, cs.SV_ARGUMENTS), None)
        if args is None:
            return props
        names = list(identifiers(args))
    props[cs.KEY_ARG_COUNT] = (
        1 + sum(c.type == "," for c in args.children) if args.child_count else 0
    )
    props[cs.KEY_KWARG_NAMES] = names
    return props


@dataclass(slots=True)
class _Resolver:
    project: Project
    scopes: Scopes
    module: str
    # The design unit of each instance, by the scope that declares it: two
    # generate blocks can each have a `u` of their own.
    instances: dict[tuple[Span | None, str], str | None] = field(default_factory=dict)

    def remember(self, node: Node) -> None:
        if found := _instance(node):
            binding, unit = found
            key = scope_span(node), binding
            self.instances[key] = (
                self.project.design(unit) if key not in self.instances else None
            )

    def _callable(self, qn: str) -> _Target | None:
        kind = self.scopes.registry.get(qn)
        return _Target(kind.value, qn) if kind in CALLABLES else None

    def caller(self, node: Node, scope: str) -> _Target | None:
        for parent in ancestors(node):
            if parent.type in cs.SV_ROUTINES or parent.type in cs.SV_DESIGN_UNITS:
                if name := systemverilog_name(parent):
                    return self._callable(f"{scope}.{name}")
                return None
            if parent.type in cs.SV_CONTAINERS:
                return _Target(cs.NodeLabel.CLASS, scope)
        return _Target(cs.NodeLabel.MODULE, self.module)

    def _unit(self, node: Node, binding: str) -> str | None:
        """The design unit of the nearest instance called `binding`."""
        for block in blocks(node, self.module):
            if (key := (block.span, binding)) in self.instances:
                return self.instances[key]
        return None

    def _static(self, node: Node, parts: tuple[str, ...], name: str) -> str | None:
        """`Counter::name` in a class the scopes know, or else in a package."""
        first, *rest = parts
        if not (
            owner := self.scopes.find(
                first, blocks(node, self.module), node.start_byte, CLASSES
            )
        ):
            if (module := self.project.package(first)) is None:
                return None
            owner = cs.SEPARATOR_DOT.join((module, first))
        return cs.SEPARATOR_DOT.join((owner, *rest, name))

    def resolve(self, node: Node) -> _Target | None:
        qn = self._named(node)
        return self._callable(qn) if qn else None

    def _named(self, node: Node) -> str | None:
        if node.type == cs.SV_INSTANCE:
            found = _instance(node)
            unit = self.project.design(found[1]) if found else None
            return f"{unit}.{found[1]}" if found and unit else None
        if node.type == cs.SV_METHOD_CALL:
            parts = qualifier(node)
            body = next(children(node, cs.SV_METHOD_BODY), None)
            if not parts or body is None:
                return None
            name = safe_decode_text(body.child_by_field_name(cs.FIELD_NAME))
            return self._static(node, parts, name) if name else None
        path = next(children(node, cs.SV_HIERARCHY), None)
        match identifiers(path) if path else ():
            case (name,):
                around = blocks(node, self.module)
                return self.scopes.find(name, around, node.start_byte, CALLABLES)
            case (binding, name):
                unit = self._unit(node, binding)
                return f"{unit}.{name}" if unit else None
        return None


def emit_calls(
    nodes: Sequence[Node],
    module: str,
    project: Project,
    registry: FunctionRegistryTrieProtocol,
    ingestor: IngestorProtocol,
) -> None:
    resolver = _Resolver(project, Scopes(project, registry, module), module)
    for node in nodes:
        if node.type == cs.SV_INSTANCE:
            resolver.remember(node)
    for node in nodes:
        target = resolver.resolve(node)
        if target is None:
            continue
        caller = resolver.caller(node, cs.SEPARATOR_DOT.join(owners(node, module)))
        if caller is None:
            continue
        source = caller.label, cs.KEY_QUALIFIED_NAME, caller.qn
        properties = _site(node)
        ingestor.ensure_relationship_batch(
            source,
            cs.RelationshipType.CALLS,
            (target.label, cs.KEY_QUALIFIED_NAME, target.qn),
            properties=properties,
        )
        if node.type == cs.SV_INSTANCE:
            unit = target.qn.rpartition(cs.SEPARATOR_DOT)[0]
            ingestor.ensure_relationship_batch(
                source,
                cs.RelationshipType.INSTANTIATES,
                (cs.NodeLabel.CLASS, cs.KEY_QUALIFIED_NAME, unit),
                properties=properties,
            )
