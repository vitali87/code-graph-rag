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
    from ..frontends.protocol import CallSiteKey, ImplementsPair, SemanticFacts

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
            place = (modules.get(point.file, ""), point.line, point.col)
            loc = dp.function_locations.get(place)
            return (loc.label, loc.qualified_name) if loc else None

        self._places = {
            loc.qualified_name: place for place, loc in dp.function_locations.items()
        }
        generated: dict[tuple[Point, str], _Target | None] = {}
        for item in facts.invisible_constructs:
            decl = item.declaration
            if module := modules.get(decl.start.file):
                generated[decl.start, decl.name] = self._generated(
                    item, module, dp, result
                )

        targets: dict[CallSiteKey, _Target | None] = dict.fromkeys(facts.external_sites)
        for site, fact in facts.resolved_call_sites.items():
            point = Point(fact.target_file, fact.target_line, fact.target_col)
            if target := generated.get((point, fact.name)) or resolve(point):
                targets[site] = target
        self._calls.update(
            ((modules[file], line, col, name), RustBinding(target))
            for (file, line, col, name), target in targets.items()
            if file in modules
        )

        for pair in facts.implements_pairs:
            if edge := self._implements_edge(pair, dp):
                result.facts.append(edge)
        for method, base in facts.override_pairs:
            _record_impl_method(resolve(method), resolve(base), dp)
        return result

    def _implements_edge(
        self, pair: ImplementsPair, dp: DefinitionProcessor
    ) -> EdgeFact | None:
        impl = self.types.get(Point(pair.impl_file, pair.impl_line, pair.impl_col))
        trait = self.types.get(Point(pair.iface_file, pair.iface_line, pair.iface_col))
        if not impl or not trait or trait[0] != cs.NodeLabel.INTERFACE:
            return None
        implementers = dp.interface_implementers.setdefault(trait[1], set())
        stored = dp.rehydrated_interface_implementers.get(trait[1], ())
        if impl[1] in implementers or impl[1] in stored:
            return None
        implementers.add(impl[1])
        return EdgeFact(
            (impl[0], cs.KEY_QUALIFIED_NAME, impl[1]),
            cs.RelationshipType.IMPLEMENTS,
            (trait[0], cs.KEY_QUALIFIED_NAME, trait[1]),
        )


def _record_impl_method(
    method: _Target | None, base: _Target | None, dp: DefinitionProcessor
) -> None:
    if method and base and method[0] == base[0] == cs.NodeLabel.METHOD:
        interface = base[1].rpartition(cs.SEPARATOR_DOT)[0]
        if dp.function_registry.get(interface) == NodeType.INTERFACE:
            dp.rust_impl_method_traits[method[1]] = interface
