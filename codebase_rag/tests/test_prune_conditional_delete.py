"""The conditional purge contract (`cgr prune`, issue #2479).

`delete_project(expected_root=...)` must route to the conditional query with
the root bound under its own key: a param-name typo or a branch removed back
to the unconditional delete would pass the CLI mocks (whose return value is
theirs) and only a live graph would notice. The routing is pinned on a stub,
and the queries themselves run on the embedded engine, the default backend.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from unittest.mock import patch

import pytest

from codebase_rag import constants as cs
from codebase_rag import cypher_queries as cq
from codebase_rag.graph_dialects import DIALECT_SQLITE, get_dialect
from codebase_rag.services.graph_service import MemgraphIngestor
from codebase_rag.types_defs import PropertyParams, ResultRow, ResultValue

_ROOT_CHECK = (
    "\nWHERE p.root_path = $expected_root\n"
    "OPTIONAL MATCH (writer:IncompleteRun {project: $project_name})\n"
    "WHERE coalesce(writer.writing, true) "
    "AND (writer.run_id IS NULL OR writer.run_id <> $run_id)\n"
    "WITH p, count(writer) AS writers\nWHERE writers = 0"
)


@dataclass
class _Calls:
    # What each read answers, in order; a read past the end finds nothing.
    reads: list[list[ResultRow]] = field(default_factory=list)
    fetched: list[str] = field(default_factory=list)
    executed: list[tuple[str, PropertyParams | None]] = field(default_factory=list)
    pruned_resources: bool = False

    @property
    def queries(self) -> list[str]:
        return [query for query, _ in self.executed]


@pytest.fixture
def calls() -> _Calls:
    return _Calls()


@pytest.fixture
def stub(calls: _Calls) -> Iterator[MemgraphIngestor]:
    def _fetch(
        _self: MemgraphIngestor, query: str, params: PropertyParams | None = None
    ) -> list[ResultRow]:
        calls.fetched.append(query)
        if query in (cq.CYPHER_DEPLOYMENT_PRESENT, cq.CYPHER_TOPIC_BINDINGS):
            return []
        return calls.reads.pop(0) if calls.reads else []

    def _execute(
        _self: MemgraphIngestor, query: str, params: PropertyParams | None = None
    ) -> list[ResultRow]:
        calls.executed.append((query, params))
        return []

    def _prune_resources(_ingestor: MemgraphIngestor) -> None:
        calls.pruned_resources = True

    with (
        patch.object(MemgraphIngestor, "fetch_all", autospec=True, side_effect=_fetch),
        patch.object(
            MemgraphIngestor, "_execute_query", autospec=True, side_effect=_execute
        ),
        patch(
            "codebase_rag.services.graph_service.prune_unanchored_resources",
            side_effect=_prune_resources,
        ),
    ):
        # Construction sets up the ingestor's caches. No connection is
        # opened until the context manager is entered.
        yield MemgraphIngestor(host="unused", port=0)


def test_cypher_templates_and_sweep_label_partition() -> None:
    assert cq.CYPHER_DELETE_PROJECT_IF_ROOT.count(_ROOT_CHECK) == 1
    assert (
        cq.CYPHER_DELETE_PROJECT_IF_ROOT.replace(_ROOT_CHECK, "", 1)
        == cq.CYPHER_DELETE_PROJECT
    )

    guarded = cq.CYPHER_DELETE_PROJECT_CUT_OFF_UNITS_IF_GONE
    head, sweep = guarded.split("\nOPTIONAL MATCH (longer:Project)", 1)
    assert "(other:Project {name: $project_name})" in head
    assert "IncompleteRun" in head
    assert "\nOPTIONAL MATCH (longer:Project)" + sweep.replace(
        "WITH recreated, writers, collect", "WITH collect", 1
    ) == (cq.CYPHER_DELETE_PROJECT_CUT_OFF_UNITS)

    keyed = {
        label
        for label in cs.NodeLabel
        if cs.NODE_UNIQUE_CONSTRAINTS.get(label.value)
        == cs.UniqueKeyType.QUALIFIED_NAME.value
    }
    swept = set(cq._DETACHABLE_LABELS)
    assert swept.isdisjoint(cq._NEVER_SWEPT_LABELS)
    assert keyed == swept | cq._NEVER_SWEPT_LABELS
    for label in (cs.NodeLabel.GLOSS, cs.NodeLabel.EXTERNAL_MODULE):
        assert f"(d:{label.value})" not in cq.CYPHER_DELETE_PROJECT_CUT_OFF_UNITS


def test_stub_delete_project_routing_conditional_and_unconditional(
    stub: MemgraphIngestor, calls: _Calls
) -> None:
    def _reset() -> None:
        calls.reads.clear()
        calls.fetched.clear()
        calls.executed.clear()
        calls.pruned_resources = False

    # Matching root runs conditional delete + guarded sweep + resource prune.
    calls.reads = [[{cs.KEY_ROOT_PATH: "/repo"}], []]
    assert stub.delete_project("proj__1", expected_root="/repo") is True
    assert calls.executed[0] == (
        cq.CYPHER_DELETE_PROJECT_IF_ROOT,
        {
            cs.KEY_PROJECT_NAME: "proj__1",
            cs.KEY_EXPECTED_ROOT: "/repo",
            cs.KEY_RUN_ID: "",
        },
    )
    assert cq.CYPHER_DELETE_PROJECT_CUT_OFF_UNITS_IF_GONE in calls.queries
    assert cq.CYPHER_DELETE_PROJECT_CUT_OFF_UNITS not in calls.queries
    assert cq.CYPHER_DELETE_PROJECT not in calls.queries
    assert calls.pruned_resources is True

    # Mismatched root or ghost skips all writes.
    for reads in ([[{cs.KEY_ROOT_PATH: "/elsewhere"}]], [[]]):
        _reset()
        calls.reads = reads
        assert stub.delete_project("proj__1", expected_root="/repo") is False
        assert calls.executed == []
        assert calls.pruned_resources is False

    # Repointed between read and delete skips cut-off sweep.
    _reset()
    calls.reads = [[{cs.KEY_ROOT_PATH: "/repo"}], [{cs.KEY_ROOT_PATH: "/moved"}]]
    assert stub.delete_project("proj__1", expected_root="/repo") is False
    assert calls.queries == [cq.CYPHER_DELETE_PROJECT_IF_ROOT]
    assert calls.pruned_resources is False

    # Unconditional delete ignores root and runs plain delete + sweep.
    _reset()
    assert stub.delete_project("proj__1") is True
    assert calls.fetched == [cq.CYPHER_TOPIC_BINDINGS, cq.CYPHER_DEPLOYMENT_PRESENT]
    assert calls.executed[0] == (
        cq.CYPHER_DELETE_PROJECT,
        {cs.KEY_PROJECT_NAME: "proj__1"},
    )
    assert cq.CYPHER_DELETE_PROJECT_CUT_OFF_UNITS in calls.queries
    assert cq.CYPHER_DELETE_PROJECT_CUT_OFF_UNITS_IF_GONE not in calls.queries
    assert calls.pruned_resources is True


_GRAPH = """
CREATE (shop:Project {name: 'shop', root_path: '/w'}),
       (old:Project {name: 'old', root_path: '/w'}),
       (v2:Project {name: 'old.v2', root_path: '/v2'}),
       (src:Folder {absolute_path: '/w/src'}),
       (cart:File {absolute_path: '/w/src/cart.py'}),
       (sp:Package {qualified_name: 'shop.src'}),
       (op:Package {qualified_name: 'old.src'}),
       (sm:Module {qualified_name: 'shop.src.cart'}),
       (om:Module {qualified_name: 'old.src.cart'}),
       (vm:Module {qualified_name: 'old.v2.app'}),
       (cut:Module {qualified_name: 'old.cut_off'}),
       (price:Function {qualified_name: 'old.src.cart.price'}),
       (:Function {qualified_name: 'old.src.cart.stray'}),
       (:Parameter {qualified_name: 'old.src.cart.stray.0'}),
       (:Function {qualified_name: 'old.v2.app.loose'}),
       (:Gloss {qualified_name: 'old.src.cart.price#note'}),
       (shop)-[:CONTAINS_FOLDER]->(src), (old)-[:CONTAINS_FOLDER]->(src),
       (src)-[:CONTAINS_PACKAGE]->(sp), (src)-[:CONTAINS_PACKAGE]->(op),
       (sp)-[:CONTAINS_FILE]->(cart), (op)-[:CONTAINS_FILE]->(cart),
       (sp)-[:CONTAINS_MODULE]->(sm), (op)-[:CONTAINS_MODULE]->(om),
       (om)-[:DEFINES]->(price), (v2)-[:CONTAINS_MODULE]->(vm)
"""
_KEYS = (
    "MATCH (n) WHERE NOT n:IncompleteRun "
    "RETURN coalesce(n.qualified_name, n.absolute_path, n.name) AS k ORDER BY k"
)
_EVERYTHING = [
    "/w/src",
    "/w/src/cart.py",
    "old",
    "old.cut_off",
    "old.src",
    "old.src.cart",
    "old.src.cart.price",
    "old.src.cart.price#note",
    "old.src.cart.stray",
    "old.src.cart.stray.0",
    "old.v2",
    "old.v2.app",
    "old.v2.app.loose",
    "shop",
    "shop.src",
    "shop.src.cart",
]
_WITHOUT_OLD = [
    "/w/src",
    "/w/src/cart.py",
    "old.src.cart.price#note",
    "old.v2",
    "old.v2.app",
    "old.v2.app.loose",
    "shop",
    "shop.src",
    "shop.src.cart",
]


def _make_graph(tmp_path: Path, name: str) -> MemgraphIngestor:
    ingestor = MemgraphIngestor(
        host="unused",
        port=0,
        dialect=get_dialect(DIALECT_SQLITE),
        sqlite_path=str(tmp_path / f"{name}.sqlite"),
    )
    ingestor.__enter__()
    ingestor.execute_write(_GRAPH)
    return ingestor


def _keys(graph: MemgraphIngestor) -> list[str]:
    return [str(row["k"]) for row in graph.fetch_all(_KEYS)]


def _residual(graph: MemgraphIngestor, name: str) -> ResultValue:
    rows = graph.fetch_all(
        cq.CYPHER_COUNT_PROJECT_NODES,
        {cs.KEY_PROJECT_NAME: name, cs.KEY_PROJECT_PREFIX: f"{name}."},
    )
    counts = [row[cs.KEY_RESIDUAL_NODES] for row in rows]
    assert counts, rows
    assert all(isinstance(c, int) for c in counts), rows
    return sum(c for c in counts if isinstance(c, int))


def test_sqlite_conditional_and_unconditional_purge_and_residual(
    tmp_path: Path,
) -> None:
    with _make_graph(tmp_path, "cond") as g:
        assert _residual(g, "old") == 7
        assert _residual(g, "ghost") == 0
        # Mismatch, ghost, and direct conditional query with wrong root delete nothing.
        assert g.delete_project("old", expected_root="/gone") is False
        assert g.delete_project("ghost", expected_root="/w") is False
        g.execute_write(
            cq.CYPHER_DELETE_PROJECT_IF_ROOT,
            {
                cs.KEY_PROJECT_NAME: "old",
                cs.KEY_EXPECTED_ROOT: "/gone",
                cs.KEY_RUN_ID: "",
            },
        )
        assert _keys(g) == _EVERYTHING
        # Matching root purges old + detached definitions while keeping shared Folder/File and old.v2.
        assert g.delete_project("old", expected_root="/w") is True
        assert _keys(g) == _WITHOUT_OLD
        assert _residual(g, "old") == 0

    with _make_graph(tmp_path, "uncond") as g2:
        assert g2.delete_project("old") is True
        assert _keys(g2) == _WITHOUT_OLD
        assert _residual(g2, "old") == 0


_SWEEP_PARAMS = {
    cs.KEY_PROJECT_NAME: "old",
    cs.KEY_PROJECT_PREFIX: "old.",
    cs.KEY_RUN_ID: "",
}
_RECREATE = """
CREATE (:Project {name: 'old', root_path: '/moved'})
       -[:CONTAINS_MODULE]->(:Module {qualified_name: 'old.fresh'})
"""


def _purge_without_sweep(graph: MemgraphIngestor) -> None:
    graph.execute_write(
        cq.CYPHER_DELETE_PROJECT_IF_ROOT,
        {cs.KEY_PROJECT_NAME: "old", cs.KEY_EXPECTED_ROOT: "/w", cs.KEY_RUN_ID: ""},
    )


def test_sqlite_guarded_sweep_recreation_and_plain_sweep_contrast(
    tmp_path: Path,
) -> None:
    # Guarded sweep spares a recreated project; plain sweep would remove it.
    with _make_graph(tmp_path, "guarded") as g:
        _purge_without_sweep(g)
        g.execute_write(_RECREATE)
        g.execute_write(cq.CYPHER_DELETE_PROJECT_CUT_OFF_UNITS_IF_GONE, _SWEEP_PARAMS)
        keys = _keys(g)
        assert "old.fresh" in keys
        assert "old.cut_off" in keys

    with _make_graph(tmp_path, "plain") as g:
        _purge_without_sweep(g)
        g.execute_write(_RECREATE)
        g.execute_write(cq.CYPHER_DELETE_PROJECT_CUT_OFF_UNITS, _SWEEP_PARAMS)
        assert "old.fresh" not in _keys(g)

    with _make_graph(tmp_path, "gone") as g:
        _purge_without_sweep(g)
        g.execute_write(cq.CYPHER_DELETE_PROJECT_CUT_OFF_UNITS_IF_GONE, _SWEEP_PARAMS)
        assert _keys(g) == _WITHOUT_OLD


def _mark(graph: MemgraphIngestor, writing: bool | None, run_id: str = "r1") -> None:
    phase = "" if writing is None else f", writing: {str(writing).lower()}"
    graph.execute_write(
        f"CREATE (:IncompleteRun {{project: 'old', run_id: '{run_id}'{phase}}})"
    )


def test_sqlite_incomplete_run_writer_guards(tmp_path: Path) -> None:
    # Active (writing=True) and legacy (no writing prop) runs stop purge.
    for idx, writing in enumerate((True, None)):
        with _make_graph(tmp_path, f"stop_{idx}") as g:
            _mark(g, writing)
            assert g.delete_project("old", expected_root="/w") is False
            assert _keys(g) == _EVERYTHING

    # Guarded sweep also spares a run that began writing.
    with _make_graph(tmp_path, "sweep_writing") as g:
        _purge_without_sweep(g)
        _mark(g, True)
        g.execute_write(cq.CYPHER_DELETE_PROJECT_CUT_OFF_UNITS_IF_GONE, _SWEEP_PARAMS)
        keys = _keys(g)
        assert "old.cut_off" in keys
        assert "old.src.cart.stray" in keys

    # Prologue run (writing=False) and caller's own_run_id do not block purge.
    with _make_graph(tmp_path, "prologue") as g:
        _mark(g, False)
        assert g.delete_project("old", expected_root="/w") is True
        assert _keys(g) == _WITHOUT_OLD

    with _make_graph(tmp_path, "own_run") as g:
        _mark(g, True, run_id="prune-own")
        assert g.delete_project("old", expected_root="/w", own_run_id="prune-own")
        assert _keys(g) == _WITHOUT_OLD
