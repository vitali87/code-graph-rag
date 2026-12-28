"""Turn a SCIP index plus language-specific source spans into semantic facts."""

from dataclasses import dataclass, field

from ... import constants as cs
from ..frontends.protocol import (
    CallSiteKey,
    ImplementsPair,
    ResolvedCallSite,
    SemanticFacts,
)
from .index import Symbols, is_local
from .schema import Declaration, GeneratedItem, Point

_CALLABLE = {cs.NodeLabel.METHOD, cs.NodeLabel.FUNCTION}
_TYPES = {cs.NodeLabel.CLASS, cs.NodeLabel.ENUM, cs.NodeLabel.TYPE}
_INTERFACE = "interface"


@dataclass
class SourceMap:
    # SCIP uses the identifier. The graph's location index uses the
    # declaration start, which can include modifiers or attributes.
    declarations: dict[Point, Declaration] = field(default_factory=dict)
    calls: dict[Point, str] = field(default_factory=dict)
    generated: dict[str, GeneratedItem] = field(default_factory=dict)

    def by_symbol(self, index: Symbols) -> dict[str, Declaration]:
        targets = {}
        for symbol, points in index.definitions.items():
            if len(points) == 1 and (decl := self.declarations.get(next(iter(points)))):
                targets[symbol] = decl
        for symbol, item in self.generated.items():
            targets.setdefault(symbol, item.declaration)
        return targets


def add_implementation(
    facts: SemanticFacts,
    impl: Declaration,
    trait: Declaration,
    seen: set[ImplementsPair],
) -> None:
    if impl.label not in _TYPES or trait.label != cs.NodeLabel.INTERFACE:
        return
    pair = ImplementsPair(*impl.start, *trait.start)
    if pair in seen:
        return
    seen.add(pair)
    facts.implements_pairs.append(pair)
    facts.base_kinds.setdefault((impl.start.file, impl.start.line), {})[trait.name] = (
        _INTERFACE
    )


def _add_call(
    facts: SemanticFacts,
    index: Symbols,
    key: CallSiteKey,
    symbol: str,
    target: Declaration | None,
) -> None:
    if target is None:
        # A closure or a function-typed parameter the file declares: the call
        # names no function, so a same-named one must not take it.
        held_locally = is_local(symbol) and symbol in index.definitions
        if held_locally or index.outside(symbol):
            facts.external_sites.add(key)
    elif target.label in _CALLABLE:
        facts.resolved_call_sites[key] = ResolvedCallSite(target.name, *target.start)


def to_facts(index: Symbols, source: SourceMap) -> SemanticFacts:
    facts = SemanticFacts(checked_files=frozenset(index.files))
    targets = source.by_symbol(index)
    for point, name in source.calls.items():
        if symbol := index.unique(point):
            _add_call(facts, index, (*point, name), symbol, targets.get(symbol))
    seen: set[ImplementsPair] = set()
    for left, right in sorted(index.implementations | index.references):
        impl, base = targets.get(left), targets.get(right)
        if not impl or not base or impl == base:
            continue
        if impl.label == base.label == cs.NodeLabel.METHOD and impl.name == base.name:
            facts.override_pairs.add((impl.start, base.start))
        elif (left, right) in index.implementations:
            add_implementation(facts, impl, base, seen)
    facts.invisible_constructs.extend(source.generated.values())
    return facts
