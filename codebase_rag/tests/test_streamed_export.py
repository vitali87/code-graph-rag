"""`cgr export` streams its rows instead of holding the whole graph in memory.

The export collected every node and every relationship row in memory before
writing a byte (`fetch_all` into lists, then one `json.dump` with `indent=2`),
so a whole-shared-database export peaked at several times the file size
(issue #3149). The writer now streams the same JSON shape — {"nodes": [...],
"relationships": [...], "metadata": {...}} — one id-range page at a time, with
the metadata (whose totals are only known once every row is counted) last.

These tests run the real paging and writer code against a fake graph served
by a `fetch_all` that recognises the paged queries; a live Memgraph is not
needed for the memory-bounding behaviour.
"""

from __future__ import annotations

import json
import os
import stat
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

import codebase_rag.services.graph_service as gs
from codebase_rag.cypher_queries import (
    CYPHER_EXPORT_NODES,
    CYPHER_EXPORT_NODES_BY_IDS,
    CYPHER_EXPORT_NODES_PAGE,
    CYPHER_EXPORT_PROJECT_NODE_IDS,
    CYPHER_EXPORT_PROJECT_RELATIONSHIP_IDS,
    CYPHER_EXPORT_RELATIONSHIPS,
    CYPHER_EXPORT_RELATIONSHIPS_BY_IDS,
    CYPHER_EXPORT_RELATIONSHIPS_PAGE,
    CYPHER_MAX_NODE_ID,
    CYPHER_MAX_RELATIONSHIP_ID,
)
from codebase_rag.graph_export import write_graph_json
from codebase_rag.types_defs import GraphData

NODES = [
    {"node_id": 0, "labels": ["Project"], "properties": {"name": "alpha"}},
    {"node_id": 2, "labels": ["File"], "properties": {"path": "a.py"}},
    {"node_id": 5, "labels": ["Function"], "properties": {"name": "f"}},
    {"node_id": 9, "labels": ["Module"], "properties": {"name": "m"}},
]
RELS = [
    {"from_id": 0, "to_id": 2, "type": "CONTAINS_FILE", "properties": {}, "rel_id": 0},
    {"from_id": 2, "to_id": 5, "type": "DEFINES", "properties": {}, "rel_id": 3},
    {"from_id": 5, "to_id": 9, "type": "CALLS", "properties": {}, "rel_id": 7},
]


class FakeIngestor(gs.MemgraphIngestor):
    """Serves the paged export queries from a tiny in-memory graph."""

    def __init__(self, page_size=200_000):
        self.page_size = page_size
        self.page_sizes_seen: list[int] = []
        self.project_scope_calls = {"nodes": 0, "rels": 0}

    def fetch_all(self, query, params=None):  # noqa: D102 - fake query server
        params = params or {}
        if query == CYPHER_MAX_NODE_ID:
            ids = [n["node_id"] for n in NODES]
            return [{"max_id": max(ids) if ids else None}]
        if query == CYPHER_MAX_RELATIONSHIP_ID:
            ids = [r["rel_id"] for r in RELS]
            return [{"max_id": max(ids) if ids else None}]
        if query == CYPHER_EXPORT_NODES:
            return [{k: v for k, v in n.items() if k != "rel_id"} for n in NODES]
        if query == CYPHER_EXPORT_RELATIONSHIPS:
            return [{k: v for k, v in r.items() if k != "rel_id"} for r in RELS]
        if query == CYPHER_EXPORT_NODES_PAGE:
            span = params["hi"] - params["lo"]
            self.page_sizes_seen.append(span)
            assert span <= self.page_size
            return [
                {k: v for k, v in n.items() if k != "rel_id"}
                for n in NODES
                if params["lo"] <= n["node_id"] < params["hi"]
            ]
        if query == CYPHER_EXPORT_RELATIONSHIPS_PAGE:
            span = params["hi"] - params["lo"]
            self.page_sizes_seen.append(span)
            assert span <= self.page_size
            return [
                {k: v for k, v in r.items() if k != "rel_id"}
                for r in RELS
                if params["lo"] <= r["rel_id"] < params["hi"]
            ]
        if query == CYPHER_EXPORT_PROJECT_NODE_IDS:
            self.project_scope_calls["nodes"] += 1
            assert params["project_names"] == ["alpha"]
            return [
                {"node_id": row["node_id"]}
                for row in NODES
                if params["after_id"] is None or row["node_id"] > params["after_id"]
            ][: params["id_limit"]]
        if query == CYPHER_EXPORT_PROJECT_RELATIONSHIP_IDS:
            self.project_scope_calls["rels"] += 1
            assert params["project_names"] == ["alpha"]
            return [
                {"rel_id": row["rel_id"]}
                for row in RELS
                if params["after_id"] is None or row["rel_id"] > params["after_id"]
            ][: params["id_limit"]]
        if query == CYPHER_EXPORT_NODES_BY_IDS:
            ids = params["ids"]
            self.page_sizes_seen.append(len(ids))
            assert len(ids) <= self.page_size
            return [
                {k: v for k, v in n.items() if k != "rel_id"}
                for n in NODES
                if n["node_id"] in ids
            ]
        if query == CYPHER_EXPORT_RELATIONSHIPS_BY_IDS:
            ids = params["ids"]
            self.page_sizes_seen.append(len(ids))
            assert len(ids) <= self.page_size
            return [
                {k: v for k, v in r.items() if k != "rel_id"}
                for r in RELS
                if r["rel_id"] in ids
            ]
        raise AssertionError(f"unexpected query: {query}")

    def export_graph_to_dict(self, project_names=()) -> GraphData:
        """The un-paged path, kept for the equivalence test."""
        nodes, rels = (
            self.fetch_all(CYPHER_EXPORT_NODES),
            self.fetch_all(CYPHER_EXPORT_RELATIONSHIPS),
        )
        return {
            "nodes": nodes,
            "relationships": rels,
            "metadata": self.export_graph_metadata(
                project_names, len(nodes), len(rels)
            ),
        }


def _write(ingestor: FakeIngestor, path: Path, project_names=()) -> dict:
    write_graph_json(ingestor, path, project_names)
    return json.loads(path.read_text(encoding="utf-8"))


class TestStreamedExport:
    def test_written_file_has_the_same_shape_and_rows(self, tmp_path):
        out = tmp_path / "graph.json"
        written = _write(FakeIngestor(), out)
        expected = FakeIngestor().export_graph_to_dict()

        assert written["nodes"] == expected["nodes"]
        assert written["relationships"] == expected["relationships"]
        assert (
            written["metadata"]["total_nodes"]
            == expected["metadata"]["total_nodes"]
            == 4
        )
        assert (
            written["metadata"]["total_relationships"]
            == expected["metadata"]["total_relationships"]
            == 3
        )
        assert "projects" not in written["metadata"]
        # The metadata closes the object, so its totals cover every row.
        text = out.read_text(encoding="utf-8")
        assert text.startswith('{"nodes": [')
        assert text.index('"metadata"') > text.index('"relationships"')

    def test_metadata_key_order_is_nodes_relationships_metadata(self, tmp_path):
        out = tmp_path / "graph.json"
        _write(FakeIngestor(), out)
        text = out.read_text(encoding="utf-8")
        assert [
            text.index(k) for k in ('"nodes"', '"relationships"', '"metadata"')
        ] == [
            text.index('"nodes"'),
            text.index('"relationships"'),
            text.index('"metadata"'),
        ]

    def test_every_page_is_bounded(self, tmp_path, monkeypatch):
        monkeypatch.setattr(gs, "EXPORT_PAGE_SIZE", 2)
        ingestor = FakeIngestor(page_size=2)
        written = _write(ingestor, tmp_path / "graph.json")
        assert written["metadata"]["total_nodes"] == 4
        assert written["metadata"]["total_relationships"] == 3
        # Ids are not dense (0, 2, 5, 9): every window is covered, each
        # fetch carries at most page_size rows.
        assert ingestor.page_sizes_seen
        assert all(span <= 2 for span in ingestor.page_sizes_seen)
        assert len(written["nodes"]) == 4
        assert len(written["relationships"]) == 3

    def test_empty_graph_writes_empty_sections(self, tmp_path):
        empty = FakeIngestor()
        empty.fetch_all = lambda query, params=None: (
            [{"max_id": None}]
            if query in (CYPHER_MAX_NODE_ID, CYPHER_MAX_RELATIONSHIP_ID)
            else []
        )  # noqa: E501
        out = tmp_path / "graph.json"
        written = _write(empty, out)
        assert written["nodes"] == []
        assert written["relationships"] == []
        assert written["metadata"]["total_nodes"] == 0
        assert written["metadata"]["total_relationships"] == 0

    def test_project_scoped_export_records_its_projects(self, tmp_path):
        out = tmp_path / "graph.json"
        ingestor = FakeIngestor()
        written = _write(ingestor, out, ("alpha",))
        assert written["metadata"]["projects"] == ["alpha"]
        assert written["nodes"] == [
            {k: v for k, v in n.items() if k != "rel_id"} for n in NODES
        ]
        assert written["relationships"] == [
            {k: v for k, v in r.items() if k != "rel_id"} for r in RELS
        ]

    def test_project_scope_is_walked_once_across_pages(self, tmp_path, monkeypatch):
        monkeypatch.setattr(gs, "EXPORT_PAGE_SIZE", 2)
        ingestor = FakeIngestor(page_size=2)
        out = tmp_path / "graph.json"
        written = _write(ingestor, out, ("alpha",))

        assert ingestor.project_scope_calls == {"nodes": 1, "rels": 1}
        assert ingestor.page_sizes_seen
        assert all(size <= 2 for size in ingestor.page_sizes_seen)
        assert written["metadata"]["total_nodes"] == 4
        assert written["metadata"]["total_relationships"] == 3

    def test_scoped_id_batches_resume_after_gaps(self, tmp_path, monkeypatch):
        monkeypatch.setattr(gs, "EXPORT_ID_BATCH_SIZE", 3)
        monkeypatch.setattr(gs, "EXPORT_PAGE_SIZE", 2)
        ingestor = FakeIngestor(page_size=2)
        written = _write(ingestor, tmp_path / "paged.json", ("alpha",))
        assert [n["node_id"] for n in written["nodes"]] == [0, 2, 5, 9]
        assert len(written["relationships"]) == 3
        # The three relationships fill one batch exactly. Its final probe
        # must stop without requesting an empty payload page.
        assert ingestor.project_scope_calls == {"nodes": 2, "rels": 2}
        assert ingestor.page_sizes_seen == [2, 1, 1, 2, 1]

    def test_failed_export_preserves_previous_file_and_cleans_up_tmp(self, tmp_path):
        out = tmp_path / "graph.json"
        out.write_text('{"original": true}', encoding="utf-8")
        decoy = out.with_name(f".{out.name}.tmp")
        decoy.write_text("not ours", encoding="utf-8")
        failing = FakeIngestor()

        def boom(*args, **kwargs):
            raise RuntimeError("disk full")

        failing.iter_export_nodes = boom
        with pytest.raises(RuntimeError, match="disk full"):
            _write(failing, out)

        assert out.read_text(encoding="utf-8") == '{"original": true}'
        assert decoy.read_text(encoding="utf-8") == "not ours"
        assert sorted(p.name for p in tmp_path.iterdir()) == sorted(
            [out.name, decoy.name]
        )

    def test_failed_stream_midway_leaves_previous_file_intact(self, tmp_path):
        out = tmp_path / "graph.json"
        out.write_text('{"original": true}', encoding="utf-8")
        failing = FakeIngestor()

        def partial_nodes(*args, **kwargs):
            yield {"node_id": 0, "labels": ["Project"], "properties": {}}
            raise RuntimeError("disk full")

        failing.iter_export_nodes = partial_nodes
        with pytest.raises(RuntimeError, match="disk full"):
            _write(failing, out)

        assert out.read_text(encoding="utf-8") == '{"original": true}'
        assert [p.name for p in tmp_path.iterdir()] == [out.name]

    def test_overwrite_preserves_existing_permissions(self, tmp_path):
        out = tmp_path / "graph.json"
        out.write_text('{"original": true}', encoding="utf-8")
        out.chmod(0o600)
        # Windows keeps only the read-only bit of a mode.
        mode = out.stat().st_mode & 0o777

        _write(FakeIngestor(), out)

        assert out.stat().st_mode & 0o777 == mode
        assert (
            json.loads(out.read_text(encoding="utf-8"))["metadata"]["total_nodes"] == 4
        )

    def test_export_through_a_symlink_keeps_the_link(self, tmp_path):
        target = tmp_path / "kept" / "graph.json"
        link = tmp_path / "latest.json"
        try:
            link.symlink_to(target)
        except OSError:
            pytest.skip("symbolic links need a privilege here")

        _write(FakeIngestor(), link)

        assert link.is_symlink()
        assert (
            json.loads(target.read_text(encoding="utf-8"))["metadata"]["total_nodes"]
            == 4
        )

    @pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs named pipes")
    def test_export_writes_straight_into_a_pipe(self, tmp_path):
        # `-o /dev/stdout` names something that cannot be replaced.
        pipe = tmp_path / "graph.pipe"
        os.mkfifo(pipe)
        with ThreadPoolExecutor(1) as reader:
            text = reader.submit(pipe.read_text, encoding="utf-8")
            write_graph_json(FakeIngestor(), pipe, ())
            written = json.loads(text.result(timeout=30))

        assert written["metadata"]["total_nodes"] == 4
        assert [p.name for p in tmp_path.iterdir()] == [pipe.name]
        assert stat.S_ISFIFO(pipe.stat().st_mode)

    @pytest.mark.skipif(not os.path.isdir("/dev/fd"), reason="needs /dev/fd")
    def test_export_reaches_a_pipe_that_is_only_an_open_descriptor(self):
        # `cgr export -o /dev/stdout | jq`: the link leads to `pipe:[123]`,
        # which no path opens.
        read_end, write_end = os.pipe()
        with (
            ThreadPoolExecutor(1) as reader,
            open(read_end, encoding="utf-8") as piped,
        ):
            text = reader.submit(piped.read)
            try:
                write_graph_json(FakeIngestor(), Path(f"/dev/fd/{write_end}"), ())
            finally:
                os.close(write_end)
            written = json.loads(text.result(timeout=30))

        assert written["metadata"]["total_nodes"] == 4


class TestIterIdPaged:
    def test_windows_cover_every_id_exactly_once_with_gaps(self):
        seen: list[int] = []
        calls: list[tuple[int, int]] = []

        def fetch(query, params):
            calls.append((params["lo"], params["hi"]))
            return [
                {"id": i}
                for i in range(params["lo"], min(params["hi"], 11))
                if i in {0, 2, 5, 9, 10}
            ]

        rows = list(gs._iter_id_paged(fetch, "q", {}, max_id=10, page_size=3))
        seen = [r["id"] for r in rows]
        assert seen == [0, 2, 5, 9, 10]
        assert calls == [(0, 3), (3, 6), (6, 9), (9, 12)]

    def test_max_id_zero_still_fetches_one_window(self):
        def fetch(query, params):
            return [{"id": 0}] if params["lo"] == 0 else []

        rows = list(gs._iter_id_paged(fetch, "q", {}, max_id=0, page_size=2))
        assert rows == [{"id": 0}]


def test_scoped_pages_match_the_embedded_graph_export(tmp_path, monkeypatch):
    from codebase_rag.embedded_graph.connection import EmbeddedConnection
    from codebase_rag.graph_dialects import DIALECT_SQLITE, get_dialect

    path = str(tmp_path / "export.sqlite")
    with EmbeddedConnection(path) as writer:
        writer.run(
            "CREATE (a:Project {name:'alpha'})-[:CONTAINS_MODULE]->"
            "(m:Module {name:'A'})-[:DEFINES]->(f:Function {name:'FN'}), "
            "(b:Project {name:'beta'})-[:CONTAINS_MODULE]->(n:Module {name:'B'}), "
            "(f)-[:CALLS]->(n)"
        )
    monkeypatch.setattr(gs, "EXPORT_ID_BATCH_SIZE", 2)
    monkeypatch.setattr(gs, "SCOPED_ROW_PAGE_SIZE", 1)
    with gs.MemgraphIngestor(
        "", 0, dialect=get_dialect(DIALECT_SQLITE), sqlite_path=path
    ) as graph:
        expected = graph.export_graph_to_dict(["alpha"])
        nodes = list(graph.iter_export_nodes(["alpha"]))
        rels = list(graph.iter_export_relationships(["alpha"]))
        assert len(nodes) == 4
        assert len(rels) == 3
        assert sorted(nodes, key=lambda row: row["node_id"]) == sorted(
            expected["nodes"], key=lambda row: row["node_id"]
        )
        assert sorted(rels, key=lambda row: row["from_id"]) == sorted(
            expected["relationships"], key=lambda row: row["from_id"]
        )
        assert list(graph.iter_export_nodes(["absent"])) == []
