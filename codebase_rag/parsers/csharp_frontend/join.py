"""Resolve compiler members after the C# declarations have been indexed."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING

from ... import constants as cs
from ...types_defs import NodeType
from ...utils.path_utils import cached_relative_path, cached_resolve_posix
from ..emissions import EdgeFact, FrontendEmitResult, NodeFact
from ..frontends.protocol import ResolvedCallSite
from .schemas import GeneratedMethod, Member, MemberFacts, MemberPair

if TYPE_CHECKING:
    from ..definition_processor import DefinitionProcessor


def join_members(facts: MemberFacts, dp: DefinitionProcessor) -> FrontendEmitResult:
    output = FrontendEmitResult()
    generated: dict[Member, str] = {}
    for method in facts.generated:
        output.facts.extend(_generated_method(method, dp, generated))
    for pair in facts.implements:
        if edge := _implements_edge(pair, dp):
            output.facts.append(edge)
    _record_overrides(facts.overrides, dp, generated)
    return output


def _generated_method(
    method: GeneratedMethod, dp: DefinitionProcessor, generated: dict[Member, str]
) -> Iterator[NodeFact | EdgeFact]:
    """A method only the compiler sees: its node, its owner and its callers."""
    decl = method.member.decl
    owner = dp.csharp_type_positions.get(decl.key)
    if not owner or not method.member.signature:
        return
    label = dp.function_registry.get(owner)
    if label not in (NodeType.CLASS, NodeType.INTERFACE):
        return
    qn = f"{owner}{cs.SEPARATOR_DOT}{method.member.signature}"
    generated[method.member] = qn
    yield NodeFact(
        cs.NodeLabel.METHOD,
        {
            cs.KEY_QUALIFIED_NAME: qn,
            cs.KEY_NAME: method.name,
            cs.KEY_PATH: decl.file,
            cs.KEY_ABSOLUTE_PATH: cached_resolve_posix(dp.repo_path / decl.file),
            cs.KEY_MODIFIERS: list(method.modifiers),
            cs.KEY_DECORATORS: list(method.decorators),
            cs.KEY_IS_EXPORTED: cs.TS_CSHARP_MODIFIER_PUBLIC in method.modifiers,
            cs.KEY_GENERATED: True,
            cs.KEY_GENERATOR: cs.CSharpFrontend.ROSLYN,
        },
        cs.SupportedLanguage.CSHARP,
    )
    yield EdgeFact(
        (label, cs.KEY_QUALIFIED_NAME, owner),
        cs.RelationshipType.DEFINES_METHOD,
        (cs.NodeLabel.METHOD, cs.KEY_QUALIFIED_NAME, qn),
    )
    for site in method.sites:
        dp.csharp_call_sites.setdefault(
            (*site.key, site.name),
            ResolvedCallSite(
                site.name, *decl.key, generated_target=(cs.NodeLabel.METHOD, qn)
            ),
        )


def _implements_edge(pair: MemberPair, dp: DefinitionProcessor) -> EdgeFact | None:
    """The interface a type implements, unless the syntax named it already."""
    impl = dp.csharp_type_positions.get(pair.source.decl.key)
    interface = dp.csharp_type_positions.get(pair.target.decl.key)
    if not impl or not interface or impl == interface:
        return None
    label = dp.function_registry.get(impl)
    if label is None or dp.function_registry.get(interface) != NodeType.INTERFACE:
        return None
    implementers = dp.interface_implementers.setdefault(interface, set())
    stored = dp.rehydrated_interface_implementers.get(interface, ())
    if impl in implementers or impl in stored:
        return None
    implementers.add(impl)
    return EdgeFact(
        (label, cs.KEY_QUALIFIED_NAME, impl),
        cs.RelationshipType.IMPLEMENTS,
        (cs.NodeLabel.INTERFACE, cs.KEY_QUALIFIED_NAME, interface),
    )


def _record_overrides(
    pairs: Sequence[MemberPair], dp: DefinitionProcessor, generated: dict[Member, str]
) -> None:
    modules = {
        cached_relative_path(path, dp.repo_path).as_posix(): qn
        for qn, path in dp.module_qn_to_file_path.items()
    }

    def resolve(member: Member) -> str | None:
        if member.signature:
            return generated.get(member)
        decl = member.decl
        if module := modules.get(decl.file):
            location = dp.function_locations.get((module, decl.line, decl.col))
            if location and location.label == cs.NodeLabel.METHOD:
                return location.qualified_name
        return None

    for pair in pairs:
        source, target = resolve(pair.source), resolve(pair.target)
        if source and target and source != target:
            dp.csharp_override_targets.setdefault(source, set()).add(target)
