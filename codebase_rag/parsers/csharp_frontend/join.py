"""Resolve compiler members after the C# declarations have been indexed."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ... import constants as cs
from ...types_defs import NodeType
from ...utils.path_utils import cached_relative_path, cached_resolve_posix
from ..emissions import EdgeFact, FrontendEmitResult, NodeFact
from ..frontends.protocol import ResolvedCallSite
from .schemas import Member, MemberFacts

if TYPE_CHECKING:
    from ..definition_processor import DefinitionProcessor


def join_members(facts: MemberFacts, dp: DefinitionProcessor) -> FrontendEmitResult:
    output = FrontendEmitResult()
    types = dp.csharp_type_positions
    generated: dict[Member, str] = {}
    for method in facts.generated:
        owner = types.get(method.member.decl.key)
        if not owner or not method.member.signature:
            continue
        label = dp.function_registry.get(owner)
        if label not in (NodeType.CLASS, NodeType.INTERFACE):
            continue
        qn = f"{owner}{cs.SEPARATOR_DOT}{method.member.signature}"
        generated[method.member] = qn
        decl = method.member.decl
        output.facts.append(
            NodeFact(
                cs.NodeLabel.METHOD,
                {
                    cs.KEY_QUALIFIED_NAME: qn,
                    cs.KEY_NAME: method.name,
                    cs.KEY_PATH: decl.file,
                    cs.KEY_ABSOLUTE_PATH: cached_resolve_posix(
                        dp.repo_path / decl.file
                    ),
                    cs.KEY_MODIFIERS: list(method.modifiers),
                    cs.KEY_DECORATORS: list(method.decorators),
                    cs.KEY_IS_EXPORTED: cs.TS_CSHARP_MODIFIER_PUBLIC
                    in method.modifiers,
                    cs.KEY_GENERATED: True,
                    cs.KEY_GENERATOR: cs.CSharpFrontend.ROSLYN,
                },
                cs.SupportedLanguage.CSHARP,
            )
        )
        output.facts.append(
            EdgeFact(
                (label, cs.KEY_QUALIFIED_NAME, owner),
                cs.RelationshipType.DEFINES_METHOD,
                (cs.NodeLabel.METHOD, cs.KEY_QUALIFIED_NAME, qn),
            )
        )
        for site in method.sites:
            dp.csharp_call_sites.setdefault(
                (*site.key, site.name),
                ResolvedCallSite(
                    site.name, *decl.key, generated_target=(cs.NodeLabel.METHOD, qn)
                ),
            )

    for pair in facts.implements:
        impl = types.get(pair.source.decl.key)
        interface = types.get(pair.target.decl.key)
        if not impl or not interface or impl == interface:
            continue
        label = dp.function_registry.get(impl)
        if label is None or dp.function_registry.get(interface) != NodeType.INTERFACE:
            continue
        implementers = dp.interface_implementers.setdefault(interface, set())
        if impl in implementers or impl in dp.rehydrated_interface_implementers.get(
            interface, ()
        ):
            continue
        implementers.add(impl)
        output.facts.append(
            EdgeFact(
                (label, cs.KEY_QUALIFIED_NAME, impl),
                cs.RelationshipType.IMPLEMENTS,
                (cs.NodeLabel.INTERFACE, cs.KEY_QUALIFIED_NAME, interface),
            )
        )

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

    for pair in facts.overrides:
        source, target = resolve(pair.source), resolve(pair.target)
        if source and target and source != target:
            dp.csharp_override_targets.setdefault(source, set()).add(target)
    return output
