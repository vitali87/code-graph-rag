"""Resolve statically named instances, task enables and function calls."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, NamedTuple

from ... import constants as cs
from ...language_spec import systemverilog_name
from ...types_defs import FunctionRegistryTrieProtocol, NodeType, PropertyDict
from ..utils import node_site_properties, safe_decode_text
from .imports import Project
from .syntax import ancestors, children, identifiers, owners, qualifier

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
    registry: FunctionRegistryTrieProtocol
    module: str
    instances: dict[tuple[str, str], str | None] = field(default_factory=dict)

    def remember(self, node: Node) -> None:
        if found := _instance(node):
            binding, unit = found
            key = cs.SEPARATOR_DOT.join(owners(node, self.module)), binding
            self.instances[key] = (
                self.project.design(unit) if key not in self.instances else None
            )

    def _callable(self, qn: str) -> _Target | None:
        kind = self.registry.get(qn)
        if kind in (NodeType.METHOD, NodeType.FUNCTION):
            return _Target(kind.value, qn)
        return None

    def caller(self, node: Node, scope: str) -> _Target | None:
        for parent in ancestors(node):
            if parent.type in cs.SV_ROUTINES or parent.type in cs.SV_DESIGN_UNITS:
                if name := systemverilog_name(parent):
                    return self._callable(f"{scope}.{name}")
                return None
            if parent.type in cs.SV_CONTAINERS:
                return _Target(cs.NodeLabel.CLASS, scope)
        return _Target(cs.NodeLabel.MODULE, self.module)

    def _unqualified(
        self, node: Node, scopes: tuple[str, ...], name: str
    ) -> _Target | None:
        for i in range(len(scopes), 0, -1):
            prefix = cs.SEPARATOR_DOT.join(scopes[:i])
            if local := self._callable(f"{prefix}.{name}"):
                return local

        explicit: set[_Target] = set()
        wildcards: set[_Target] = set()
        for use in self.project.visible(self.module, node.start_byte):
            if use.member not in (name, cs.IMPORTED_NAME_WILDCARD):
                continue
            module = self.project.package(use.target)
            imported = (
                self._callable(f"{module}.{use.target}.{name}") if module else None
            )
            if imported:
                (explicit if use.member == name else wildcards).add(imported)
            elif use.member == name:
                return None
        for header in self.project.includes(self.module, node.start_byte):
            if included := self._callable(f"{header}.{name}"):
                explicit.add(included)
        matches = explicit or wildcards
        return next(iter(matches)) if len(matches) == 1 else None

    def resolve(self, node: Node, scopes: tuple[str, ...]) -> _Target | None:
        scope = cs.SEPARATOR_DOT.join(scopes)
        if node.type == cs.SV_INSTANCE:
            if found := _instance(node):
                if target := self.project.design(found[1]):
                    return self._callable(f"{target}.{found[1]}")
            return None
        if node.type == cs.SV_METHOD_CALL:
            parts = qualifier(node)
            body = next(children(node, cs.SV_METHOD_BODY), None)
            if not parts or body is None:
                return None
            if name := safe_decode_text(body.child_by_field_name(cs.FIELD_NAME)):
                base = self.project.package(parts[0]) or self.module
                return self._callable(cs.SEPARATOR_DOT.join((base, *parts, name)))
            return None
        path = next(children(node, cs.SV_HIERARCHY), None)
        if path is None:
            return None
        match identifiers(path):
            case (name,):
                return self._unqualified(node, scopes, name)
            case (binding, name):
                if unit := self.instances.get((scope, binding)):
                    return self._callable(f"{unit}.{name}")
        return None


def emit_calls(
    nodes: Sequence[Node],
    module: str,
    project: Project,
    registry: FunctionRegistryTrieProtocol,
    ingestor: IngestorProtocol,
) -> None:
    resolver = _Resolver(project, registry, module)
    for node in nodes:
        if node.type == cs.SV_INSTANCE:
            resolver.remember(node)
    for node in nodes:
        scopes = owners(node, module)
        target = resolver.resolve(node, scopes)
        if target is None:
            continue
        caller = resolver.caller(node, cs.SEPARATOR_DOT.join(scopes))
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
