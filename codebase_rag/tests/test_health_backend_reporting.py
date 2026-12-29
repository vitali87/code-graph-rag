"""`cgr health` must describe the engine it actually connected to and release its driver."""

from __future__ import annotations

import mgclient
import pytest

from codebase_rag import constants as cs
from codebase_rag.graph_dialects import DIALECT_MEMGRAPH, DIALECT_NEO4J, get_dialect
from codebase_rag.services.graph_service import GraphUnavailableError, MemgraphIngestor
from codebase_rag.tools import health_checker
from codebase_rag.tools.health_checker import (
    HealthChecker,
    _backend_connection,
    _backend_endpoint,
    _connection_error_types,
)


class FakeCursor:
    def execute(self, query: str, params: object = None) -> None:
        pass

    @property
    def description(self) -> None:
        return None

    def fetchall(self) -> list[tuple]:
        return []

    def close(self) -> None:
        pass


class FakeConn:
    def __init__(self) -> None:
        self.closed = False

    def cursor(self) -> FakeCursor:
        return FakeCursor()

    def close(self) -> None:
        self.closed = True


def test_reported_endpoint_engine_name_and_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        health_checker.MemgraphIngestor, "_create_connection", lambda self: FakeConn()
    )
    monkeypatch.setattr(
        health_checker.MemgraphIngestor, "close_driver", lambda self: None
    )

    monkeypatch.setattr(health_checker.settings, "GRAPH_BACKEND", DIALECT_MEMGRAPH)
    monkeypatch.setattr(health_checker.settings, "MEMGRAPH_HOST", "mg-host")
    monkeypatch.setattr(health_checker.settings, "MEMGRAPH_PORT", 7687)
    assert _backend_endpoint() == "mg-host:7687"
    mg_res = HealthChecker().check_memgraph_connection()
    assert mg_res.passed
    assert mg_res.name == "Memgraph connection successful"

    monkeypatch.setattr(health_checker.settings, "GRAPH_BACKEND", DIALECT_NEO4J)
    monkeypatch.setattr(
        health_checker.settings, "NEO4J_URI", "bolt://neo-server.example:7999"
    )
    assert _backend_endpoint() == "bolt://neo-server.example:7999"
    neo_res = HealthChecker().check_memgraph_connection()
    assert neo_res.passed
    assert neo_res.name == "Neo4j connection successful"
    assert "neo-server.example:7999" in neo_res.message
    assert "mg-host" not in neo_res.message

    # Half-set Memgraph credential allowed on Neo4j, rejected on Memgraph.
    MemgraphIngestor(
        host="h",
        port=7687,
        username="legacy",
        password=None,
        dialect=get_dialect(DIALECT_NEO4J),
    )
    with pytest.raises(ValueError, match="(?i)both"):
        MemgraphIngestor(
            host="h",
            port=7687,
            username="u",
            password=None,
            dialect=get_dialect(DIALECT_MEMGRAPH),
        )


def test_driver_release_and_cleanup_error_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    closed: list[str] = []
    conn = FakeConn()
    monkeypatch.setattr(
        health_checker.MemgraphIngestor, "_create_connection", lambda self: conn
    )
    monkeypatch.setattr(
        health_checker.MemgraphIngestor,
        "close_driver",
        lambda self: closed.append("driver"),
    )

    with _backend_connection() as handed:
        assert handed is conn
    assert conn.closed
    assert closed == ["driver"]

    closed.clear()
    err = RuntimeError("boom")
    with pytest.raises(RuntimeError), _backend_connection():
        raise err
    assert closed == ["driver"]

    # Integrity audit explicitly exits connection before returning (not relying on GC).
    exited: list[bool] = []
    real_backend_conn = health_checker._backend_connection

    class _TrackedCM:
        def __init__(self) -> None:
            self._inner = real_backend_conn()

        def __enter__(self) -> FakeConn:
            return self._inner.__enter__()

        def __exit__(self, *args: object) -> None:
            exited.append(True)
            self._inner.__exit__(*args)

    closed.clear()
    with monkeypatch.context() as mp:
        mp.setattr(health_checker, "_backend_connection", _TrackedCM)
        results = HealthChecker().check_graph_integrity()
    assert results
    assert exited == [True]
    assert closed == ["driver"]

    # Cleanup failure does not mask a successful audit; unreachable server yields [].
    class BadCloseConn(FakeConn):
        def close(self) -> None:
            raise RuntimeError("close blew up")

    monkeypatch.setattr(
        health_checker.MemgraphIngestor,
        "_create_connection",
        lambda self: BadCloseConn(),
    )
    results = HealthChecker().check_graph_integrity()
    assert len(results) == 1
    assert results[0].passed

    monkeypatch.setattr(
        health_checker.MemgraphIngestor,
        "_create_connection",
        lambda self: (_ for _ in ()).throw(ConnectionError("down")),
    )
    assert HealthChecker().check_graph_integrity() == []


def test_connection_failure_classification_per_engine(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(health_checker.settings, "GRAPH_BACKEND", DIALECT_MEMGRAPH)
    assert _connection_error_types() == (mgclient.Error, GraphUnavailableError)

    exceptions = pytest.importorskip("neo4j.exceptions")
    monkeypatch.setattr(health_checker.settings, "GRAPH_BACKEND", DIALECT_NEO4J)
    types = _connection_error_types()
    assert issubclass(exceptions.ServiceUnavailable, types)
    assert issubclass(exceptions.SessionExpired, types)
    assert issubclass(exceptions.AuthError, types)
    assert not issubclass(exceptions.CypherSyntaxError, types)

    class ExplodingConn(FakeConn):
        def cursor(self):  # type: ignore[override]
            raise exceptions.ServiceUnavailable("cannot reach server")

    monkeypatch.setattr(
        health_checker.MemgraphIngestor,
        "_create_connection",
        lambda self: ExplodingConn(),
    )
    monkeypatch.setattr(
        health_checker.MemgraphIngestor, "close_driver", lambda self: None
    )
    res = HealthChecker().check_memgraph_connection()
    assert not res.passed
    assert res.message == "Connection or query failed"


def test_probe_query_roundtrip_and_neo4j_laziness(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert cs.HEALTH_CHECK_MEMGRAPH_QUERY.upper().startswith("RETURN 1")
    sent: list[str] = []

    class RecordingCursor(FakeCursor):
        def execute(self, query: str, params: object = None) -> None:
            sent.append(query)

    class RecordingConn(FakeConn):
        def cursor(self) -> RecordingCursor:
            return RecordingCursor()

    monkeypatch.setattr(health_checker.settings, "GRAPH_BACKEND", DIALECT_MEMGRAPH)
    monkeypatch.setattr(
        health_checker.MemgraphIngestor,
        "_create_connection",
        lambda self: RecordingConn(),
    )
    monkeypatch.setattr(
        health_checker.MemgraphIngestor, "close_driver", lambda self: None
    )
    assert HealthChecker().check_memgraph_connection().passed
    assert sent == [cs.HEALTH_CHECK_MEMGRAPH_QUERY, cs.CYPHER_SHOW_VERSION]

    pytest.importorskip("neo4j")
    from codebase_rag.services.neo4j_driver import Neo4jDriver

    driver = Neo4jDriver(
        uri="bolt://127.0.0.1:9", username=None, password=None, database="neo4j"
    )
    try:
        conn = driver.connect()
        cursor = conn.cursor()
        with pytest.raises(Exception, match="(?i)unavailable|connect"):
            cursor.execute("RETURN 1")
    finally:
        driver.close()


def test_check_memgraph_connection_closes_cursor_before_single_conn_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []

    class TrackingCursor(FakeCursor):
        def close(self) -> None:
            events.append("cursor.close")

    class TrackingConn(FakeConn):
        def cursor(self) -> TrackingCursor:
            return TrackingCursor()

        def close(self) -> None:
            self.closed = True
            events.append("conn.close")

    monkeypatch.setattr(health_checker.settings, "GRAPH_BACKEND", DIALECT_MEMGRAPH)
    monkeypatch.setattr(
        health_checker.MemgraphIngestor,
        "_create_connection",
        lambda self: TrackingConn(),
    )
    monkeypatch.setattr(
        health_checker.MemgraphIngestor,
        "close_driver",
        lambda self: events.append("driver.close"),
    )

    result = HealthChecker().check_memgraph_connection()

    assert result.passed is True
    # Probe cursor and version-check cursor must both close before conn.close,
    # and conn.close must run exactly once (via _backend_connection.__exit__).
    assert events == ["cursor.close", "cursor.close", "conn.close", "driver.close"]
