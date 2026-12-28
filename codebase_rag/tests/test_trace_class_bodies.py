"""Class-body frames run in the enclosing scope for Python call edges (#3575)."""

from __future__ import annotations

import runpy
from pathlib import Path

from codebase_rag import constants as cs
from codebase_rag.graph_dialects import DIALECT_SQLITE, get_dialect
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.services.graph_service import MemgraphIngestor
from codebase_rag.tests.test_dynamic_trace_ingest import (
    _PROJECT,
    _callable_row,
    _FakeGraph,
    _record,
    _write_trace,
)
from codebase_rag.tests.test_dynamic_trace_tracer import _start_or_skip
from codebase_rag.trace.ingest import ingest_trace
from codebase_rag.trace.tracer import CallGraphTracer

_MODULE = f"{_PROJECT}.m"
_SOURCE = """def helper():
    return 1

def factory():
    class C:
        x = helper()
    return C

class Top:
    y = helper()

    def method(self):
        class Outer:
            class Inner:
                z = helper()
        return Outer
"""


def test_class_bodies_confirm_the_existing_static_edges(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    source = root / "m.py"
    source.write_text(_SOURCE, encoding="utf-8")
    trace = tmp_path / "trace.jsonl"
    tracer = CallGraphTracer(root)
    _start_or_skip(tracer)
    try:
        namespace = runpy.run_path(str(source))
        namespace["factory"]()
        namespace["Top"]().method()
    finally:
        tracer.stop()
    tracer.write(trace)

    parsers, queries = load_parsers()
    with MemgraphIngestor(
        host="unused",
        port=0,
        dialect=get_dialect(DIALECT_SQLITE),
        sqlite_path=str(tmp_path / "graph.sqlite"),
    ) as graph:
        graph.ensure_constraints()
        GraphUpdater(
            ingestor=graph,
            repo_path=root,
            parsers=parsers,
            queries=queries,
            project_name=_PROJECT,
        ).run(force=True)
        summary = ingest_trace(trace, graph, root, _PROJECT)
        assert summary.confirmed_static == summary.edges == 3
        assert summary.static_missed == 0
        rows = graph.fetch_all(
            "MATCH (a)-[r:CALLS]->(b) RETURN a.qualified_name AS caller, "
            "b.qualified_name AS callee, r.resolution AS resolution"
        )
        assert {(row["caller"], row["callee"], row["resolution"]) for row in rows} == {
            (caller, f"{_MODULE}.helper", cs.EdgeResolution.TRACE_CONFIRMED)
            for caller in (_MODULE, f"{_MODULE}.factory", f"{_MODULE}.Top.method")
        }


def test_class_owners_require_the_complete_indexed_name_and_never_become_callees(
    tmp_path: Path,
) -> None:
    trace = tmp_path / "trace.jsonl"
    rows = [
        _callable_row(cs.NodeLabel.MODULE, _MODULE, "m.py", None, None),
        _callable_row(cs.NodeLabel.FUNCTION, f"{_MODULE}.factory", "m.py", 2, 12),
        _callable_row(cs.NodeLabel.CLASS, f"{_MODULE}.factory.C", "m.py", 3, 5),
        _callable_row(cs.NodeLabel.CLASS, f"{_MODULE}.factory.C@7", "m.py", 7, 9),
        _callable_row(cs.NodeLabel.FUNCTION, f"{_MODULE}.helper", "m.py", 14, 15),
    ]
    graph = _FakeGraph(rows, [])
    helper = ("m.py", "helper", 14)
    body = ("m.py", "factory.<locals>.C", 7)
    _write_trace(
        tmp_path,
        trace,
        [
            _record(tmp_path, body, helper, 2),
            _record(tmp_path, ("m.py", "factory", 2), helper, 1),
            _record(tmp_path, helper, body, 1),
            _record(tmp_path, ("m.py", "factory.<locals>.gone", 7), helper, 1),
            _record(tmp_path, ("m.py", "C", 7), helper, 1),
        ],
    )
    summary = ingest_trace(trace, graph, tmp_path, _PROJECT)
    assert summary.edges == summary.static_missed == 1
    assert summary.resolution.unresolved == {"intra_node": 1, "no_match": 2}
    pair = (f"{_MODULE}.factory", f"{_MODULE}.helper")
    assert set(graph.observed()) == {pair}
    assert graph.observed()[pair][cs.TRACE_PROP_CALL_COUNT] == 3


def test_class_body_inside_redefined_function_attributes_by_span(
    tmp_path: Path,
) -> None:
    # Greptile P1, PR #4067: when `factory` is defined twice, a class body
    # inside the second `factory@7` is indexed as `factory.C` (or `factory.C@8`)
    # and must attribute its calls to `factory@7`, not the first `factory`.
    root = tmp_path / "repo"
    root.mkdir()
    source = root / "m.py"
    source.write_text(
        """def helper():
    return 1

def factory():
    return None

def factory():
    class C:
        x = helper()
    return C
""",
        encoding="utf-8",
    )
    trace = tmp_path / "trace.jsonl"
    tracer = CallGraphTracer(root)
    _start_or_skip(tracer)
    try:
        namespace = runpy.run_path(str(source))
        namespace["factory"]()
    finally:
        tracer.stop()
    tracer.write(trace)

    parsers, queries = load_parsers()
    with MemgraphIngestor(
        host="unused",
        port=0,
        dialect=get_dialect(DIALECT_SQLITE),
        sqlite_path=str(tmp_path / "graph.sqlite"),
    ) as graph:
        graph.ensure_constraints()
        GraphUpdater(
            ingestor=graph,
            repo_path=root,
            parsers=parsers,
            queries=queries,
            project_name=_PROJECT,
        ).run(force=True)
        summary = ingest_trace(trace, graph, root, _PROJECT)
        assert summary.confirmed_static == summary.edges == 1
        assert summary.static_missed == 0
        rows = graph.fetch_all(
            "MATCH (a)-[r:CALLS]->(b) RETURN a.qualified_name AS caller, "
            "b.qualified_name AS callee, r.resolution AS resolution"
        )
        assert {(row["caller"], row["callee"], row["resolution"]) for row in rows} == {
            (
                f"{_MODULE}.factory@7",
                f"{_MODULE}.helper",
                cs.EdgeResolution.TRACE_CONFIRMED,
            )
        }


def test_root_init_class_body_confirms_static_edge(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    source = root / "__init__.py"
    source.write_text(
        """def helper():
    return 1

class Top:
    y = helper()
""",
        encoding="utf-8",
    )
    trace = tmp_path / "trace.jsonl"
    tracer = CallGraphTracer(root)
    _start_or_skip(tracer)
    try:
        runpy.run_path(str(source))
    finally:
        tracer.stop()
    tracer.write(trace)

    parsers, queries = load_parsers()
    with MemgraphIngestor(
        host="unused",
        port=0,
        dialect=get_dialect(DIALECT_SQLITE),
        sqlite_path=str(tmp_path / "graph.sqlite"),
    ) as graph:
        graph.ensure_constraints()
        GraphUpdater(
            ingestor=graph,
            repo_path=root,
            parsers=parsers,
            queries=queries,
            project_name=_PROJECT,
        ).run(force=True)
        summary = ingest_trace(trace, graph, root, _PROJECT)
        assert summary.confirmed_static == summary.edges == 1
        assert summary.static_missed == 0
        rows = graph.fetch_all(
            "MATCH (a)-[r:CALLS]->(b) RETURN a.qualified_name AS caller, "
            "b.qualified_name AS callee, r.resolution AS resolution"
        )
        assert {(row["caller"], row["callee"], row["resolution"]) for row in rows} == {
            (_PROJECT, f"{_PROJECT}.helper", cs.EdgeResolution.TRACE_CONFIRMED)
        }
