"""ArcadeDB uses the Neo4j driver but has its own settings and EXPLAIN format."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from codebase_rag import prompts
from codebase_rag.cli import _syncs_graph
from codebase_rag.config import AppConfig, load_settings, settings
from codebase_rag.exceptions import ReadOnlyQueryError
from codebase_rag.graph_dialects import get_dialect
from codebase_rag.services.graph_service import MemgraphIngestor
from codebase_rag.services.neo4j_driver import Neo4jConnection
from codebase_rag.tools.health_checker import _backend_endpoint, _backend_engine_name

_URI = "bolt+s://graph.example:7767"
_QUERY = "MATCH (f:Function) RETURN f.name LIMIT 5"
_PLAN = """OpenCypher Native Execution Plan
=================================

Using Cost-Based Query Optimizer

Physical Plan:
+ NodeByLabelScan(f:Function) [cost=1.00, rows=1]

Total Estimated Cost: 1.00
Total Estimated Rows: 1

Steps After the Optimized Match:
+ PROJECT RETURN f.name
+ LIMIT 5
+ FINAL PROJECTION [f.name]
"""


def test_arcadedb_is_explicit_and_uses_its_own_pool_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = AppConfig(GRAPH_BACKEND=" ArcadeDB ")
    assert config.GRAPH_BACKEND == "arcadedb"
    monkeypatch.setattr(settings, "GRAPH_BACKEND", config.GRAPH_BACKEND)
    monkeypatch.setattr(settings, "ARCADEDB_URI", _URI)
    monkeypatch.setattr(settings, "ARCADEDB_USERNAME", "reader")
    monkeypatch.setattr(settings, "ARCADEDB_PASSWORD", "test-password")
    monkeypatch.setattr(settings, "ARCADEDB_DATABASE", "packages")
    assert _syncs_graph("unused") == ("ArcadeDB", _URI)
    assert _backend_engine_name() == "ArcadeDB"
    assert _backend_endpoint() == _URI
    rules = prompts.build_graph_schema_and_rules()
    assert "ArcadeDB" in rules
    assert "Neo4j" not in rules
    assert "nxalg." not in rules
    with patch("codebase_rag.services.neo4j_driver.Neo4jDriver") as driver:
        with MemgraphIngestor(host="unused", port=0, username="old") as ingestor:
            assert ingestor._executor is None
            ingestor._create_connection().close()
            driver.assert_called_once_with(
                uri=_URI,
                username="reader",
                password="test-password",
                database="packages",
            )
        driver.return_value.close.assert_called_once()


def test_arcadedb_schema_and_query_bounds() -> None:
    dialect = get_dialect("arcadedb")
    assert dialect.name == "arcadedb"
    assert dialect.show_constraints() == "SHOW CONSTRAINTS"
    assert dialect.create_constraint("File", "id") == (
        "CREATE CONSTRAINT cgr_file_id IF NOT EXISTS FOR (n:File) REQUIRE n.id IS UNIQUE"
    )
    assert dialect.apply_memory_limit(_QUERY, 100) == _QUERY


def test_arcadedb_does_not_fall_back_to_anonymous_access(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "ARCADEDB_USERNAME", "owner")
    monkeypatch.setattr(settings, "ARCADEDB_PASSWORD", None)
    ingestor = MemgraphIngestor(host="unused", port=0, dialect=get_dialect("arcadedb"))
    with pytest.raises(ValueError, match="ARCADEDB_PASSWORD"):
        ingestor._create_connection()


def _plan_session(text: str) -> MagicMock:
    session = MagicMock()
    session.run.return_value.consume.return_value.plan = {
        "operatorType": "ArcadeDB.OpenCypher.Plan",
        "args": {"string-representation": text},
        "children": [],
    }
    return session


def test_arcadedb_plans_and_runs_in_the_same_read_session() -> None:
    session = _plan_session(_PLAN)
    session.run.return_value.keys.return_value = ["f.name"]
    record = MagicMock()
    record.values.return_value = ["parse"]
    session.run.return_value.__iter__.return_value = [record]
    ingestor = MemgraphIngestor(host="unused", port=0, dialect=get_dialect("arcadedb"))
    with patch.object(MemgraphIngestor, "_neo4j_driver") as driver:
        driver.return_value.connect.return_value = Neo4jConnection(session)
        with patch("codebase_rag.services.neo4j_driver._build_timed_query") as timed:
            assert ingestor.fetch_read_only(_QUERY) == [{"f.name": "parse"}]
            timed.assert_called_once_with(_QUERY, settings.QUERY_TIMEOUT_S)
        driver.return_value.connect.assert_called_once_with(read_only=True)
    assert session.run.call_count == 2
    assert session.run.call_args_list[0].args == ("EXPLAIN " + _QUERY,)
    session.close.assert_called_once()


@pytest.mark.parametrize(
    "text",
    [
        "",
        "OpenCypher Native Execution Plan",
        _PLAN + "+ SET (1 items)",
        _PLAN + "    + DELETE (1 items)",
        _PLAN + "+ CALL db.labels() YIELD 1 fields",
        _PLAN + "+ FutureOperation",
        _PLAN + "+ NodeByLabelScanWrite(x)",
        _PLAN + "unrecognized plan fragment",
    ],
)
def test_arcadedb_unknown_or_write_plans_never_run(text: str) -> None:
    session = _plan_session(text)
    ingestor = MemgraphIngestor(host="unused", port=0, dialect=get_dialect("arcadedb"))
    with patch.object(MemgraphIngestor, "_neo4j_driver") as driver:
        driver.return_value.connect.return_value = Neo4jConnection(session)
        with pytest.raises(ReadOnlyQueryError):
            ingestor.fetch_read_only(_QUERY)
    session.run.assert_called_once_with("EXPLAIN " + _QUERY)
    session.close.assert_called_once()


@pytest.mark.parametrize(
    "uri",
    [
        "bolt://user:password@localhost",
        "bolt://localhost?password=invalid",
        "https://localhost:2480",
        "bolt://",
        "bolt://localhost:wrong",
        "bolt://localhost:",
        "bolt://localhost:0",
        "bolt://localhost:65536",
        "bolt://bad host:7687",
        "bolt://host:7687\n",
    ],
)
def test_arcadedb_status_uri_has_only_a_bolt_endpoint(uri: str) -> None:
    with pytest.raises(ValueError, match="ARCADEDB_URI"):
        AppConfig(ARCADEDB_URI=uri)


@pytest.mark.parametrize(
    "endpoint",
    ["bolt://user:private-value@localhost", "bolt://localhost:private-value"],
)
def test_arcadedb_endpoint_refusal_omits_the_input(
    monkeypatch: pytest.MonkeyPatch, endpoint: str
) -> None:
    monkeypatch.setenv("ARCADEDB_URI", endpoint)
    _, messages = load_settings({"ARCADEDB_URI"})
    assert any("ARCADEDB_URI" in message for message in messages)
    assert all("private-value" not in message for message in messages)


def test_arcadedb_traditional_plan_and_opaque_operators() -> None:
    from codebase_rag.services.cypher_guard import check_arcadedb_plan

    read = """OpenCypher Native Execution Plan
=================================
Using Traditional Execution (Non-Optimized)
Reason: Query pattern not yet supported by optimizer
Execution Plan:
+ MATCH RELATIONSHIP (  src0)-[r]->(  tgt1)
+ GROUP BY AGGREGATION [type(r)] count(*)
+ FINAL PROJECTION [type(r), count(*)]
"""
    name = "ArcadeDB.OpenCypher.Plan"
    query = "MATCH ()-[r]->() RETURN type(r), count(*)"
    check_arcadedb_plan([(name, read)], query)
    for plan in ([], [("ProduceResults", read)], [(name, read), ("Create", "")]):
        with pytest.raises(ReadOnlyQueryError):
            check_arcadedb_plan(plan, query)
