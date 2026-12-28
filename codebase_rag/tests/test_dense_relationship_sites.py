"""Dense parallel edges should cost one lookup per pair, not per site."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from codebase_rag.graph_dialects import MemgraphDialect, Neo4jDialect
from codebase_rag.services.graph_service import MemgraphIngestor
from codebase_rag.types_defs import RelBatchRow, ResultRow

_PATTERN = ("Function", "qualified_name", "CALLS", "Function", "qualified_name")


def _rows(start: int, stop: int, target: str = "helper") -> list[RelBatchRow]:
    return [
        RelBatchRow(
            from_val="caller",
            to_val=target,
            props={"line": i // 2, "col": i % 2, "resolution": "exact"},
        )
        for i in range(start, stop)
    ]


def test_dense_batches_read_each_pair_once_and_update_replayed_sites() -> None:
    graph = MemgraphIngestor("localhost", 7687, dialect=MemgraphDialect())
    graph.conn = MagicMock()
    queries: list[str] = []
    created: list[RelBatchRow] = []
    updated: list[RelBatchRow] = []

    def execute(
        conn: MagicMock, query: str, rows: list[RelBatchRow]
    ) -> list[ResultRow]:
        queries.append(query)
        if "MERGE" in query:
            return [{"created": len(rows)}]
        if "CREATE" in query:
            created.extend(rows)
            return [
                {"row_index": index, "id": len(created) + index}
                for index in range(len(rows))
            ]
        if "SET" in query:
            updated.extend(rows)
            return [{"created": len(rows)}]
        assert len(rows) == 1
        return [{"line": 0, "col": 1, "id": 99}]

    with patch.object(
        MemgraphIngestor, "_execute_batch_with_return_on", side_effect=execute
    ):
        first = _rows(0, 1000)
        first.append(
            RelBatchRow(
                from_val="caller",
                to_val="helper",
                props={"line": 0, "col": 0, "tag": "last"},
            )
        )
        assert graph._flush_rel_pattern_group(_PATTERN, first) == (1001, 1001)
        assert graph._flush_rel_pattern_group(_PATTERN, _rows(1000, 2000)) == (
            1000,
            1000,
        )
        assert graph._flush_rel_pattern_group(_PATTERN, _rows(0, 2000)) == (2000, 2000)
        assert not any("MERGE" in q for q in queries)
        assert len(created) == 1999
        assert len(updated) == 2001
        assert created[0]["props"] == {
            "line": 0,
            "col": 0,
            "resolution": "exact",
            "tag": "last",
        }
        assert updated[0]["edge_id"] == 99
        assert len(queries) == 5
        graph.flush_all()
        graph._flush_rel_pattern_group(_PATTERN, _rows(0, 100))
        assert len(queries) == 8


def test_sparse_incomplete_and_other_backend_batches_keep_merge() -> None:
    for dialect, rows in [
        (MemgraphDialect(), _rows(0, 2)),
        (Neo4jDialect(), _rows(0, 100)),
        (
            MemgraphDialect(),
            [
                RelBatchRow(from_val="caller", to_val="helper", props={"line": i})
                for i in range(100)
            ],
        ),
    ]:
        graph = MemgraphIngestor("localhost", 7687, dialect=dialect)
        graph.conn = MagicMock()
        with patch.object(
            MemgraphIngestor,
            "_execute_batch_with_return_on",
            return_value=[{"created": len(rows)}],
        ) as execute:
            assert graph._flush_rel_pattern_group(_PATTERN, rows) == (
                len(rows),
                len(rows),
            )
        assert "MERGE" in execute.call_args.args[1]


def test_stale_edge_id_falls_back_before_creating_new_sites() -> None:
    graph = MemgraphIngestor("localhost", 7687, dialect=MemgraphDialect())
    graph.conn = MagicMock()
    with patch.object(
        MemgraphIngestor,
        "_execute_batch_with_return_on",
        side_effect=[
            [{"id": 1, "line": 1, "col": 0}],
            [{"created": 0}],
            [{"created": 100}],
        ],
    ) as execute:
        assert graph._flush_rel_pattern_group(_PATTERN, _rows(0, 100)) == (100, 100)
    queries = [call.args[1] for call in execute.call_args_list]
    assert "id(r)" in queries[1]
    assert "MERGE" in queries[2]
    assert not any("CREATE" in q for q in queries)
