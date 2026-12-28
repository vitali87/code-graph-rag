"""Graph facts returned by a compiler and published in order by the builder."""

from dataclasses import dataclass, field
from typing import NamedTuple

from .. import constants as cs
from ..services import IngestorProtocol
from ..types_defs import (
    FunctionRegistryTrieProtocol,
    NodeType,
    PendingExpansionCall,
    PendingMacroCall,
    PropertyDict,
    PropertyValue,
    SimpleNameLookup,
)
from .cpp_calls import Invocation

type _Endpoint = tuple[str, str, PropertyValue]


class NodeFact(NamedTuple):
    label: str
    properties: PropertyDict
    definition_language: cs.SupportedLanguage | None = None


class EdgeFact(NamedTuple):
    source: _Endpoint
    kind: str
    target: _Endpoint
    properties: PropertyDict | None = None


@dataclass
class FrontendEmitResult:
    """Ordered additions and the facts that must wait for all definition spans."""

    covered_files: frozenset[str] = frozenset()
    pending_macro_calls: list[PendingMacroCall] = field(default_factory=list)
    pending_expansion_calls: list[PendingExpansionCall] = field(default_factory=list)
    facts: list[NodeFact | EdgeFact] = field(default_factory=list)
    cpp_calls: list[Invocation] = field(default_factory=list)

    def publish(
        self,
        sink: IngestorProtocol,
        registry: FunctionRegistryTrieProtocol | None = None,
        names: SimpleNameLookup | None = None,
    ) -> None:
        for fact in self.facts:
            if isinstance(fact, EdgeFact):
                if fact.properties is None:
                    sink.ensure_relationship_batch(fact.source, fact.kind, fact.target)
                else:
                    sink.ensure_relationship_batch(*fact)
                continue
            props = fact.properties
            sink.ensure_node_batch(fact.label, props)
            if registry is None or fact.definition_language is None:
                continue
            qn = props[cs.KEY_QUALIFIED_NAME]
            if not isinstance(qn, str):
                continue
            registry[qn] = NodeType(fact.label)
            registry.mark_language(qn, fact.definition_language)
            if isinstance(path := props.get(cs.KEY_PATH), str):
                registry.register_source(qn, path)
            if names is not None and isinstance(name := props.get(cs.KEY_NAME), str):
                names[name].add(qn)
