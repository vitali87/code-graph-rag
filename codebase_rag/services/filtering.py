from __future__ import annotations

from collections.abc import Callable

from ..capture import CaptureSelection
from ..constants import NodeLabel, RelationshipType
from ..types_defs import PropertyDict, PropertyParams, PropertyValue, ResultRow
from . import IngestorProtocol, QueryProtocol


class FilteringIngestor:
    """Wraps an ingestor and drops nodes/relationships that the capture
    selection excludes, so the ~20 parser emission sites stay untouched."""

    def __init__(self, inner: IngestorProtocol, selection: CaptureSelection) -> None:
        self._inner = inner
        self._selection = selection
        self.observe_node: Callable[[str, PropertyDict], None] | None = None
        self.nodes_emitted: int = 0
        self.relationships_emitted: int = 0

    def reset_counts(self) -> None:
        self.nodes_emitted = 0
        self.relationships_emitted = 0

    def ensure_node_batch(self, label: str, properties: PropertyDict) -> None:
        if self._selection.node_enabled(NodeLabel(label)):
            if self.observe_node is not None:
                self.observe_node(label, properties)
            self._inner.ensure_node_batch(label, properties)
            self.nodes_emitted += 1

    def ensure_relationship_batch(
        self,
        from_spec: tuple[str, str, PropertyValue],
        rel_type: str,
        to_spec: tuple[str, str, PropertyValue],
        *args: PropertyDict | None,
        **kwargs: PropertyDict | None,
    ) -> None:
        # Transparent passthrough of the optional `properties` arg: emission
        # sites pass it positionally (INHERITS) or by keyword
        # (DEPENDS_ON_EXTERNAL), and downstream tests assert the exact call
        # shape, so the wrapper must not normalise one form into the other.
        if self._selection.rel_enabled(RelationshipType(rel_type)):
            self._inner.ensure_relationship_batch(
                from_spec, rel_type, to_spec, *args, **kwargs
            )
            self.relationships_emitted += 1

    def flush_all(self) -> None:
        self._inner.flush_all()

    def rel_enabled(self, rel_type: RelationshipType) -> bool:
        return self._selection.rel_enabled(rel_type)

    def fetch_all(
        self, query: str, params: PropertyParams | None = None
    ) -> list[ResultRow]:
        if isinstance(self._inner, QueryProtocol):
            return self._inner.fetch_all(query, params)
        return []

    def execute_write(self, query: str, params: PropertyParams | None = None) -> None:
        if isinstance(self._inner, QueryProtocol):
            self._inner.execute_write(query, params)
