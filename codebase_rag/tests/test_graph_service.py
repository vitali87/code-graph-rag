from __future__ import annotations

import asyncio
from unittest.mock import MagicMock, patch

import pytest
from loguru import logger

from codebase_rag import logs as ls
from codebase_rag.config import settings
from codebase_rag.constants import (
    NODE_NAME_INDEXES,
    NODE_PATH_INDEXES,
    NODE_UNIQUE_CONSTRAINTS,
)
from codebase_rag.cypher_queries import (
    build_create_node_query,
    build_create_relationship_query,
    build_merge_node_query,
    build_merge_relationship_query,
    wrap_with_unwind,
)
from codebase_rag.mgclient_compat import mgclient
from codebase_rag.services.graph_service import MemgraphIngestor


def test_init_validation_and_credential_normalization() -> None:
    for bad_batch in (0, -1):
        with pytest.raises(ValueError, match="batch_size must be a positive integer"):
            MemgraphIngestor(host="localhost", port=7687, batch_size=bad_batch)

    for kwargs in (
        {"username": "u"},
        {"password": "p"},
        {"username": "u", "password": ""},
    ):
        with pytest.raises(ValueError, match="Both username and password"):
            MemgraphIngestor(host="localhost", port=7687, **kwargs)  # type: ignore[arg-type]

    blank = MemgraphIngestor(host="localhost", port=7687, username="  ", password="  ")
    assert blank._username is None
    assert blank._password is None

    trimmed = MemgraphIngestor(
        host="localhost", port=7687, username=" user ", password=" pass "
    )
    assert trimmed._username == "user"
    assert trimmed._password == "pass"


def test_context_manager_connect_auth_and_exit_logging() -> None:
    with patch("codebase_rag.services.graph_service.mgclient") as mock_mg:
        mock_conn = MagicMock()
        mock_mg.connect.return_value = mock_conn
        with MemgraphIngestor(host="testhost", port=1234) as ing:
            mock_mg.connect.assert_called_once_with(host="testhost", port=1234)
            assert ing.conn is mock_conn
            assert mock_conn.autocommit is True
        mock_conn.close.assert_called_once()

        mock_mg.connect.reset_mock()
        with MemgraphIngestor(host="testhost", port=1234, username="u", password="p"):
            mock_mg.connect.assert_called_once_with(
                host="testhost", port=1234, username="u", password="p"
            )

    # Interrupts log WARNING (never ERROR); real errors log ERROR; both flush and close.
    for exc, expected_lvl, expected_msg in (
        (KeyboardInterrupt(), "WARNING", ls.MG_INTERRUPTED),
        (asyncio.CancelledError(), "WARNING", ls.MG_INTERRUPTED),
        (ValueError("boom"), "ERROR", ls.MG_EXCEPTION.format(error="boom")),
    ):
        ing = MemgraphIngestor(host="localhost", port=7687)
        ing.conn = MagicMock()
        records: list[tuple[str, str]] = []
        sink = logger.add(
            lambda m: records.append((m.record["level"].name, m.record["message"]))
        )
        try:
            with patch.object(MemgraphIngestor, "flush_all") as flush:
                ing.__exit__(type(exc), exc, None)
        finally:
            logger.remove(sink)
        assert (expected_lvl, expected_msg) in records
        flush.assert_called_once()
        ing.conn.close.assert_called_once()


def test_execute_query_cursor_conversion_and_batch_execution() -> None:
    ing = MemgraphIngestor(host="localhost", port=7687)
    with pytest.raises(ConnectionError, match="Not connected to Memgraph"):
        ing._execute_query("MATCH (n) RETURN n")

    mock_conn = MagicMock()
    mock_cursor = MagicMock()
    mock_conn.cursor.return_value = mock_cursor
    ing.conn = mock_conn

    # No description -> empty; with description -> dicts; cursor always closed.
    mock_cursor.description = None
    assert ing._cursor_to_results(mock_cursor) == []

    col1, col2 = MagicMock(), MagicMock()
    col1.name, col2.name = "id", "name"
    mock_cursor.description = [col1, col2]
    mock_cursor.fetchall.return_value = [(1, "test"), (2, "other")]
    assert ing._execute_query("MATCH (n) RETURN n", {"x": 1}) == [
        {"id": 1, "name": "test"},
        {"id": 2, "name": "other"},
    ]
    mock_cursor.execute.assert_called_once_with("MATCH (n) RETURN n", {"x": 1})
    mock_cursor.close.assert_called_once()

    # Exception closes cursor.
    mock_cursor.reset_mock()
    mock_cursor.execute.side_effect = RuntimeError("Database error")
    with pytest.raises(RuntimeError):
        ing._execute_query("BAD")
    mock_cursor.close.assert_called_once()

    # Batch execution: empty params no-op, non-empty wraps with UNWIND.
    mock_conn.reset_mock()
    mock_cursor.reset_mock()
    mock_cursor.execute.side_effect = None
    ing._execute_batch_on(mock_conn, "MERGE (n:Test)", [])
    mock_conn.cursor.assert_not_called()
    ing._execute_batch_on(mock_conn, "MERGE (n:Test {id: row.id})", [{"id": 1}])
    assert mock_cursor.execute.call_args[0] == (
        wrap_with_unwind("MERGE (n:Test {id: row.id})"),
        {"batch": [{"id": 1}]},
    )
    mock_cursor.close.assert_called_once()


def test_ensure_constraints_resilience_and_path_indexes() -> None:
    ing = MemgraphIngestor(host="localhost", port=7687)
    executed: list[str] = []

    def fail_some(query: str, *, schema: bool = False) -> list[dict]:
        executed.append(query)
        if query in {
            f"CREATE INDEX ON :{NODE_NAME_INDEXES[0]}(name);",
            f"CREATE INDEX ON :{NODE_PATH_INDEXES[0]}(path);",
        } or (query.startswith("CREATE CONSTRAINT") and len(executed) == 5):
            assert schema
            raise mgclient.DatabaseError("already exists")
        return []

    with patch.object(MemgraphIngestor, "_execute_query", side_effect=fail_some):
        ing.ensure_constraints()

    expected_count = (
        4
        + len(NODE_UNIQUE_CONSTRAINTS) * 2
        + len(NODE_NAME_INDEXES)
        + len(NODE_PATH_INDEXES)
    )
    assert len(executed) == expected_count
    assert "CREATE INDEX ON :Module(path);" in executed
    for label, prop in NODE_UNIQUE_CONSTRAINTS.items():
        assert (
            f"CREATE CONSTRAINT ON (n:{label}) ASSERT n.{prop} IS UNIQUE;" in executed
        )
        assert f"CREATE INDEX ON :{label}({prop});" in executed


def test_legacy_path_key_migration_and_purge_counts() -> None:
    legacy_rows = [
        {"constraint type": "unique", "label": "Folder", "properties": ["path"]},
        {"constraint type": "unique", "label": "File", "properties": ["path"]},
    ]
    clean_rows = [
        {
            "constraint type": "unique",
            "label": "Folder",
            "properties": ["absolute_path"],
        },
        {"constraint type": "unique", "label": "File", "properties": ["absolute_path"]},
    ]

    def _run(show_rows: list[dict], damaged: bool) -> tuple[list[str], int]:
        ing = MemgraphIngestor(host="localhost", port=7687)
        executed: list[str] = []

        def capture(
            query: str, params: dict | None = None, *, schema: bool = False
        ) -> list[dict]:
            assert schema == query.startswith("CREATE")
            executed.append(query)
            if query.startswith("SHOW CONSTRAINT"):
                return show_rows
            if "damaged" in query:
                return [{"damaged": 1}] if damaged else []
            if "purged" in query:
                return [{"purged": 2}]
            return []

        with patch.object(MemgraphIngestor, "_execute_query", side_effect=capture):
            purged = ing.ensure_constraints()
        return executed, purged

    # Legacy constraints present: drop both & purge merged + keyless nodes.
    exec_leg, purged_leg = _run(legacy_rows, damaged=True)
    assert "DROP CONSTRAINT ON (n:Folder) ASSERT n.path IS UNIQUE;" in exec_leg
    assert "DROP CONSTRAINT ON (n:File) ASSERT n.path IS UNIQUE;" in exec_leg
    assert purged_leg == 4
    leg_purges = [q for q in exec_leg if "DETACH DELETE" in q]
    assert any("count(DISTINCT p)" in q for q in leg_purges)
    assert any("absolute_path IS NULL" in q for q in leg_purges)

    # Damage outliving legacy constraints: purge only out-of-tree, never shared count(DISTINCT p).
    exec_dmg, purged_dmg = _run(clean_rows, damaged=True)
    assert purged_dmg == 4
    dmg_purges = [q for q in exec_dmg if "DETACH DELETE" in q]
    assert any("owner.root_path" in q for q in dmg_purges)
    assert not any("count(DISTINCT p)" in q for q in dmg_purges)

    # Clean DB: no drops or purges; SHOW failure propagates.
    exec_clean, purged_clean = _run(clean_rows, damaged=False)
    assert purged_clean == 0
    assert not any(
        q.startswith("DROP CONSTRAINT") or "DETACH DELETE" in q for q in exec_clean
    )

    with patch.object(
        MemgraphIngestor, "_execute_query", side_effect=ConnectionError("refused")
    ):
        _target = MemgraphIngestor(host="localhost", port=7687)
        with pytest.raises(ConnectionError):
            _target.ensure_constraints()


def test_flush_nodes_edge_cases_and_merge_vs_create_mode() -> None:
    ing = MemgraphIngestor(host="localhost", port=7687, batch_size=10)
    mock_conn, mock_cursor = MagicMock(), MagicMock()
    mock_conn.cursor.return_value = mock_cursor
    ing.conn = mock_conn

    # Empty buffer no-op; skips unknown labels and missing id keys.
    ing.flush_nodes()
    mock_conn.cursor.assert_not_called()

    ing.node_buffer.extend(
        [
            ("File", {"absolute_path": "/valid.txt", "name": "valid"}),
            ("File", {"name": "missing_path"}),
            ("UnknownLabel", {"id": "unknown"}),
        ]
    )
    ing.flush_nodes()
    mock_cursor.execute.assert_called_once()
    query, params = mock_cursor.execute.call_args[0]
    assert "MERGE" in query
    assert len(params["batch"]) == 1
    assert params["batch"][0]["id"] == "/valid.txt"

    # use_merge=False emits CREATE for nodes and relationships.
    ing_create = MemgraphIngestor(
        host="localhost", port=7687, batch_size=10, use_merge=False
    )
    mock_cursor.reset_mock()
    col = MagicMock()
    col.name = "created"
    mock_cursor.description = [col]
    mock_cursor.fetchall.return_value = [(1,)]
    ing_create.conn = mock_conn
    ing_create.node_buffer.append(("File", {"absolute_path": "/a.py", "name": "a"}))
    ing_create.flush_nodes()
    assert "CREATE" in mock_cursor.execute.call_args[0][0]
    assert "MERGE" not in mock_cursor.execute.call_args[0][0]

    mock_cursor.reset_mock()
    ing_create.ensure_relationship_batch(
        ("File", "path", "/a.py"), "IMPORTS", ("File", "path", "/b.py")
    )
    ing_create.flush_relationships()
    assert "CREATE" in mock_cursor.execute.call_args[0][0]
    assert "MERGE" not in mock_cursor.execute.call_args[0][0]
    assert len(ing_create._rel_groups) == 0


def test_fetch_all_write_clean_export_and_cypher_builders() -> None:
    ing = MemgraphIngestor(host="localhost", port=7687)
    with patch.object(
        MemgraphIngestor, "_execute_query", return_value=[{"n": 1}]
    ) as mock_exec:
        assert ing.fetch_all("MATCH (n) RETURN n", {"k": 1}) == [{"n": 1}]
        mock_exec.assert_called_with(
            f"MATCH (n) RETURN n QUERY MEMORY LIMIT {settings.QUERY_MEMORY_LIMIT_MB} MB;",
            {"k": 1},
        )
        hinted = "MATCH (n) RETURN n QUERY MEMORY LIMIT 512 MB;"
        ing.fetch_all(hinted)
        mock_exec.assert_called_with(hinted, None)
        ing.execute_write("CREATE (n:Test)", {"name": "t"})
        mock_exec.assert_called_with("CREATE (n:Test)", {"name": "t"})
        ing.clean_database()
        mock_exec.assert_called_with("MATCH (n) DETACH DELETE n;")

    with patch.object(
        MemgraphIngestor,
        "fetch_all",
        side_effect=[[{"node_id": 1}, {"node_id": 2}], [{"from_id": 1, "to_id": 2}]],
    ):
        exported = ing.export_graph_to_dict()
        assert exported["metadata"]["total_nodes"] == 2
        assert exported["metadata"]["total_relationships"] == 1
        assert "T" in exported["metadata"]["exported_at"]

    assert "CREATE" in build_create_node_query("File", "path")
    assert "SET r += row.props" in build_create_relationship_query(
        "File", "path", "IMPORTS", "File", "path", has_props=True
    )
    assert "MERGE" in build_merge_node_query("File", "path")
    assert "MERGE" in build_merge_relationship_query(
        "File", "path", "IMPORTS", "File", "path"
    )
