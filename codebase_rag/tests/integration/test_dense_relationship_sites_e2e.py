"""Replaying a generated caller should update exactly one edge per site."""

import pytest

from codebase_rag.services.graph_service import MemgraphIngestor
from codebase_rag.types_defs import PropertyDict

pytestmark = pytest.mark.integration


def test_replayed_sites_keep_properties_and_parallel_edges(
    memgraph_ingestor: MemgraphIngestor,
) -> None:
    graph = memgraph_ingestor
    graph.ensure_constraints()
    graph.batch_size = 100
    for name in ("caller", "helper", "other"):
        graph.ensure_node_batch("Function", {"qualified_name": name})
    source = ("Function", "qualified_name", "caller")
    target = ("Function", "qualified_name", "helper")
    graph.ensure_relationship_batch(source, "CALLS", target, {"trace": True})
    for revision in (1, 2):
        for i in range(523):
            props: PropertyDict = {"line": i // 2, "col": i % 2, "revision": revision}
            graph.ensure_relationship_batch(source, "CALLS", target, props)
            if i % 100 == 0:
                graph.ensure_relationship_batch(
                    source, "CALLS", ("Function", "qualified_name", "other"), props
                )
        graph.ensure_relationship_batch(
            source, "CALLS", target, {"line": 2, "col": 1, "extra": True}
        )
        graph.flush_all()
        rows = graph.fetch_all(
            "MATCH (:Function)-[r:CALLS]->(:Function {qualified_name: 'helper'}) "
            "RETURN r.line AS line, r.col AS col, r.revision AS revision, "
            "r.extra AS extra, r.trace AS trace"
        )
        assert len(rows) == 524
        sites = {(r["line"], r["col"]): r for r in rows}
        assert len(sites) == 524
        assert sites[None, None]["trace"] is True
        assert sites[None, None]["revision"] is None
        assert sites[2, 1]["extra"] is True
        assert all(sites[i // 2, i % 2]["revision"] == revision for i in range(523))
        assert graph.fetch_all(
            "MATCH (:Function)-[r:CALLS]->(:Function {qualified_name: 'other'}) "
            "RETURN count(r) AS n"
        ) == [{"n": 6}]
