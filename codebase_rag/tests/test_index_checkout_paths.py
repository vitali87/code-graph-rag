"""Canonical exports must not carry paths to the writer's checkout (#2671)."""

import json
from pathlib import Path

import pytest
from google.protobuf.descriptor_pb2 import DescriptorProto
from typer.testing import CliRunner

import codec.schema_pb2 as pb
from codebase_rag import constants as cs
from codebase_rag.cli import app
from codebase_rag.services.provenance import MANIFEST_FILE, verify_index

_SOURCES = {
    "README.md": "# Demo\n\n## Usage\n\nRun it.\n",
    "store.ts": "export interface Store { get(key: string): string; }\n",
    "Color.java": "public enum Color { RED, GREEN }\n",
    "calc.py": "def add(a: int, b: int) -> int:\n    return a + b\n",
}


def _snapshot(root: Path, split: bool) -> Path:
    repo, out = root / "demo", root / "out"
    repo.mkdir(parents=True)
    for name, source in _SOURCES.items():
        (repo / name).write_text(source, encoding="utf-8")
    args = ["index", "--repo-path", str(repo), "--capture", "all", "-o", str(out)]
    if split:
        args.append("--split-index")
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    assert verify_index(out) == []
    return out


@pytest.mark.parametrize("split", [False, True])
def test_same_sources_produce_identical_artifacts(tmp_path: Path, split: bool) -> None:
    left = _snapshot(tmp_path / "one", split)
    right = _snapshot(tmp_path / "two", split)
    nodes = cs.PROTOBUF_NODES_FILE if split else cs.PROTOBUF_INDEX_FILE
    index = pb.GraphCodeIndex.FromString((left / nodes).read_bytes())
    expected = {
        ("section", "README.md"),
        ("interface_node", "store.ts"),
        ("enum_node", "Color.java"),
        ("parameter", "calc.py"),
    }
    kinds = {kind for kind, _ in expected}
    paths = {
        (kind, getattr(node, kind).path)
        for node in index.nodes
        if (kind := node.WhichOneof(cs.PROTOBUF_PAYLOAD_ONEOF)) in kinds
    }
    assert expected <= paths
    assert all(path in _SOURCES for _, path in paths)
    artifacts = json.loads((left / MANIFEST_FILE).read_text(encoding="utf-8"))[
        "artifacts"
    ]
    for name in artifacts:
        data = (left / name).read_bytes()
        assert str(tmp_path.resolve()).encode() not in data
        assert data == (right / name).read_bytes()
    assert (
        artifacts
        == json.loads((right / MANIFEST_FILE).read_text(encoding="utf-8"))["artifacts"]
    )


def test_checkout_path_field_numbers_cannot_be_reused() -> None:
    reserved = {"Parameter": 5, "Section": 7, "Interface": 4, "Enum": 4}
    for field in pb.Node.DESCRIPTOR.oneofs_by_name[cs.PROTOBUF_PAYLOAD_ONEOF].fields:
        payload = field.message_type
        assert cs.KEY_ABSOLUTE_PATH not in payload.fields_by_name
        assert cs.KEY_ROOT_PATH not in payload.fields_by_name
        if payload.name in reserved:
            number = reserved.pop(payload.name)
            desc = DescriptorProto()
            payload.CopyToProto(desc)
            assert cs.KEY_ABSOLUTE_PATH in desc.reserved_name
            assert any(span.start <= number < span.end for span in desc.reserved_range)
    assert not reserved
