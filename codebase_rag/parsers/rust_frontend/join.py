"""Join SCIP positions after the graph has assigned names and duplicate markers."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

from tree_sitter import Node

from ... import constants as cs
from ...types_defs import DeferredInherit, NodeType
from ...utils.path_utils import cached_relative_path, cached_resolve_posix
from ..emissions import EdgeFact, FrontendEmitResult, NodeFact
from ..scip.schema import GeneratedItem, Point
from ..utils import safe_decode_text

if TYPE_CHECKING:
    from ..definition_processor import DefinitionProcessor
    from ..frontends.protocol import SemanticFacts

type _Target = tuple[str, str]


class RustBinding(NamedTuple):
    target: _Target | None


class RustBindings:
    def __init__(self) -> None:
        self.facts: SemanticFacts | None = None
        self.types: dict[Point, _Target] = {}
        self._calls: dict[tuple[str, int, int, str], RustBinding] = {}
        # Where each function and method is declared, by its name in the graph.
        self._places: dict[str, tuple[str, int, int]] = {}

    def prepare(self, facts: SemanticFacts | None) -> None:
        self.facts = facts
        self._calls.clear()

    def register_type(
        self, file: str, line: int, col: int, label: str, qn: str
    ) -> None:
        self.types[Point(file, line, col)] = (label, qn)

    def trait(self, entry: DeferredInherit) -> str | None:
        if not self.facts or not entry.site_path or not entry.site:
            return None
        line, col, _, _ = entry.site
        targets = self.facts.base_targets.get((entry.site_path, line, col))
        if not targets:
            return None
        target = targets[0]
        bound = self.types.get(
            Point(target.target_file, target.target_line, target.target_col)
        )
        return bound[1] if bound and bound[0] == cs.NodeLabel.INTERFACE else None

    def call(self, module: str, node: Node) -> RustBinding | None:
        if not self._calls:
            return None
        from .syntax import call_name

        if (token := call_name(node)) is None:
            return None
        line, col = token.start_point
        return self._calls.get((module, line + 1, col, safe_decode_text(token) or ""))

    def _generated(
        self,
        item: GeneratedItem,
        module: str,
        dp: DefinitionProcessor,
        result: FrontendEmitResult,
    ) -> _Target | None:
        decl = item.declaration
        if item.owner:
            parent = self.types.get(item.owner)
            if not parent:
                return None
            owner_label, owner = parent
            relation = cs.RelationshipType.DEFINES_METHOD
        else:
            owner_label, owner = cs.NodeLabel.MODULE, module
            relation = cs.RelationshipType.DEFINES
        scope = owner if item.owner else cs.SEPARATOR_DOT.join((module, *item.modules))
        qn = f"{scope}{cs.SEPARATOR_DOT}{decl.name}"
        # A type can derive `Clone` and have a `clone` of its own: they are two
        # methods, as two written ones would be (PR #4237 review).
        place = (module, decl.start.line, decl.start.col)
        if self._places.setdefault(qn, place) != place:
            qn = dp.function_registry.register_unique_qn(
                qn, decl.start.line, decl.start.col
            )
        if decl.label not in (cs.NodeLabel.FUNCTION, cs.NodeLabel.METHOD):
            self.types[decl.start] = (decl.label, qn)
        if qn not in dp.function_registry:
            result.facts.append(
                NodeFact(
                    decl.label,
                    {
                        cs.KEY_NAME: decl.name,
                        cs.KEY_QUALIFIED_NAME: qn,
                        cs.KEY_PATH: decl.start.file,
                        cs.KEY_ABSOLUTE_PATH: cached_resolve_posix(
                            dp.repo_path / decl.start.file
                        ),
                        cs.KEY_START_LINE: decl.start.line,
                        cs.KEY_START_COL: decl.start.col,
                        cs.KEY_END_LINE: decl.start.line,
                        cs.KEY_GENERATED: True,
                        cs.KEY_GENERATOR: item.generator,
                        cs.KEY_IS_EXPORTED: item.exported,
                        cs.KEY_MODIFIERS: [],
                        cs.KEY_DECORATORS: [],
                    },
                    cs.SupportedLanguage.RUST,
                )
            )
            result.facts.append(
                EdgeFact(
                    (owner_label, cs.KEY_QUALIFIED_NAME, owner),
                    relation,
                    (decl.label, cs.KEY_QUALIFIED_NAME, qn),
                )
            )
        return decl.label, qn

    def join(self, dp: DefinitionProcessor) -> FrontendEmitResult:
        result = FrontendEmitResult()
        facts = self.facts
        if not facts:
            return result
        modules = {
            cached_relative_path(path, dp.repo_path).as_posix(): module
            for module, path in dp.module_qn_to_file_path.items()
            if path.suffix == cs.EXT_RS
        }

        def resolve(point: Point) -> _Target | None:
            if module := modules.get(point.file):
                loc = dp.function_locations.get((module, point.line, point.col))
                if loc:
                    return loc.label, loc.qualified_name
            return None

        self._places = {
            loc.qualified_name: place for place, loc in dp.function_locations.items()
        }
        generated: dict[tuple[Point, str], _Target] = {}
        for item in facts.invisible_constructs:
            decl = item.declaration
            if (module := modules.get(decl.start.file)) and (
                bound := self._generated(item, module, dp, result)
            ):
                generated[decl.start, decl.name] = bound

        for (file, line, col, name), fact in facts.resolved_call_sites.items():
            point = Point(fact.target_file, fact.target_line, fact.target_col)
            target = generated.get((point, fact.name)) or resolve(point)
            if target and (caller := modules.get(file)):
                self._calls[caller, line, col, name] = RustBinding(target)
        for file, line, col, name in facts.external_sites:
            if caller := modules.get(file):
                self._calls[caller, line, col, name] = RustBinding(None)

        for pair in facts.implements_pairs:
            impl = self.types.get(Point(pair.impl_file, pair.impl_line, pair.impl_col))
            trait = self.types.get(
                Point(pair.iface_file, pair.iface_line, pair.iface_col)
            )
            if not impl or not trait or trait[0] != cs.NodeLabel.INTERFACE:
                continue
            implementers = dp.interface_implementers.setdefault(trait[1], set())
            if impl[1] in implementers or impl[
                1
            ] in dp.rehydrated_interface_implementers.get(trait[1], ()):
                continue
            implementers.add(impl[1])
            result.facts.append(
                EdgeFact(
                    (impl[0], cs.KEY_QUALIFIED_NAME, impl[1]),
                    cs.RelationshipType.IMPLEMENTS,
                    (trait[0], cs.KEY_QUALIFIED_NAME, trait[1]),
                )
            )
        for method, base in facts.override_pairs:
            source, dest = resolve(method), resolve(base)
            if source and dest and source[0] == dest[0] == cs.NodeLabel.METHOD:
                interface = dest[1].rpartition(cs.SEPARATOR_DOT)[0]
                if dp.function_registry.get(interface) == NodeType.INTERFACE:
                    dp.rust_impl_method_traits[source[1]] = interface
        return result
