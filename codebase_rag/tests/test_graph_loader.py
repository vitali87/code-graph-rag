from __future__ import annotations

import json
from pathlib import Path

import pytest

from codebase_rag.graph_loader import GraphLoader, load_graph
from codebase_rag.types_defs import GraphData


def _create_test_graph() -> GraphData:
    return {
        "nodes": [
            {
                "node_id": 1,
                "labels": ["Function"],
                "properties": {"name": "foo", "qualified_name": "mod.foo"},
            },
            {
                "node_id": 2,
                "labels": ["Function"],
                "properties": {"name": "bar", "qualified_name": "mod.bar"},
            },
            {
                "node_id": 3,
                "labels": ["Class"],
                "properties": {"name": "MyClass", "qualified_name": "mod.MyClass"},
            },
            {
                "node_id": 4,
                "labels": ["Module"],
                "properties": {"name": "mod", "path": "mod.py"},
            },
        ],
        "relationships": [
            {"from_id": 4, "to_id": 1, "type": "DEFINES", "properties": {}},
            {"from_id": 4, "to_id": 2, "type": "DEFINES", "properties": {}},
            {"from_id": 4, "to_id": 3, "type": "DEFINES", "properties": {}},
            {"from_id": 1, "to_id": 2, "type": "CALLS", "properties": {"line": 10}},
        ],
        "metadata": {
            "total_nodes": 4,
            "total_relationships": 4,
            "exported_at": "2025-01-01T00:00:00Z",
        },
    }


def _write_graph(
    tmp_path: Path, data: GraphData | None = None, name: str = "g.json"
) -> Path:
    path = tmp_path / name
    path.write_text(json.dumps(data or _create_test_graph()), encoding="utf-8")
    return path


def test_load_graph_lazy_loading_and_missing_file(tmp_path: Path) -> None:
    path = _write_graph(tmp_path)
    lazy = GraphLoader(str(path))
    assert lazy._data is None
    assert len(lazy.nodes) == 4
    assert lazy._data is not None
    assert len(lazy.relationships) == 4
    assert lazy.metadata["exported_at"] == "2025-01-01T00:00:00Z"

    eager = load_graph(str(path))
    assert eager._data is not None
    assert len(eager.nodes) == 4

    _target = GraphLoader("/nonexistent/path.json")
    with pytest.raises(FileNotFoundError):
        _target.load()


def test_node_lookups_by_label_id_and_property(tmp_path: Path) -> None:
    loader = load_graph(str(_write_graph(tmp_path)))
    funcs = loader.find_nodes_by_label("Function")
    assert {n.properties["name"] for n in funcs} == {"foo", "bar"}
    assert loader.find_nodes_by_label("NonexistentLabel") == []

    node1 = loader.get_node_by_id(1)
    assert node1 is not None
    assert node1.properties["name"] == "foo"
    assert loader.get_node_by_id(999) is None

    by_prop = loader.find_node_by_property("name", "foo")
    assert len(by_prop) == 1
    assert by_prop[0].node_id == 1
    assert loader.find_node_by_property("name", "nonexistent") == []

    data = _create_test_graph()
    data["nodes"].append(
        {
            "node_id": 5,
            "labels": ["Function"],
            "properties": {"name": "foo", "qualified_name": "other.foo"},
        }
    )
    multi = load_graph(str(_write_graph(tmp_path, data, "multi.json")))
    assert len(multi.find_node_by_property("name", "foo")) == 2


def test_relationship_lookups_and_properties(tmp_path: Path) -> None:
    loader = load_graph(str(_write_graph(tmp_path)))
    out4 = loader.get_outgoing_relationships(4)
    assert len(out4) == 3
    assert all(r.type == "DEFINES" for r in out4)
    assert loader.get_outgoing_relationships(999) == []

    inc1 = loader.get_incoming_relationships(1)
    assert len(inc1) == 1
    assert inc1[0].type == "DEFINES"
    assert loader.get_incoming_relationships(999) == []

    assert len(loader.get_relationships_for_node(1)) == 2
    out1 = loader.get_outgoing_relationships(1)
    assert len(out1) == 1
    assert out1[0].properties.get("line") == 10


def test_summary_counts_and_metadata(tmp_path: Path) -> None:
    summary = load_graph(str(_write_graph(tmp_path))).summary()
    assert summary["total_nodes"] == 4
    assert summary["total_relationships"] == 4
    assert summary["node_labels"] == {"Function": 2, "Class": 1, "Module": 1}
    assert summary["relationship_types"] == {"DEFINES": 3, "CALLS": 1}
    assert summary["metadata"]["exported_at"] == "2025-01-01T00:00:00Z"
