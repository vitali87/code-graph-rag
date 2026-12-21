"""A canonical index carries the same local resource links as a live graph (#3203)."""

from pathlib import Path

import pytest
from typer.testing import CliRunner

import codec.schema_pb2 as pb
from codebase_rag import constants as cs
from codebase_rag.capture import resolve_capture
from codebase_rag.cli import app
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.protobuf_links import link_index_resources
from codebase_rag.services.protobuf_service import ProtobufFileIngestor

_FILES = {
    "svc.py": """
from fastapi import FastAPI
app = FastAPI()

@app.get("/invoices/{iid}")
def get_invoice(iid: int): return iid

@app.post("/invoices/{iid}")
def put_invoice(iid: int): return iid
""",
    "client.py": """
import requests
def fetch_invoice(): return requests.get("/invoices/3")
""",
    "openapi.json": """{"openapi":"3.0.0","paths":{
        "/invoices/{iid}":{"get":{"operationId":"getInvoice"}},
        "/pending":{"get":{"operationId":"pending"}}}}""",
}
_ROUTE = "resource::ENDPOINT::billing::GET /invoices/{iid}"
_OP = "resource::CONTRACT::billing::openapi.getInvoice"
_UNUSED = "resource::CONTRACT::billing::openapi.pending"
_URL = "resource::NETWORK::billing::/invoices/3"


def _write(root: Path) -> None:
    root.mkdir()
    for path, text in _FILES.items():
        (root / path).write_text(text, encoding="utf-8")


def _edges(index: pb.GraphCodeIndex, name: str) -> set[tuple[str, str]]:
    return {
        (r.source_id, r.target_id)
        for r in index.relationships
        if pb.Relationship.RelationshipType.Name(r.type) == name
    }


@pytest.mark.parametrize("split", [False, True])
def test_index_links_the_client_to_its_route_and_contract(
    tmp_path: Path, split: bool
) -> None:
    root, out = tmp_path / "billing", tmp_path / "out"
    _write(root)
    args = ["-q", "index", "--repo-path", str(root), "-o", str(out), "--capture", "io"]
    if split:
        args.append("--split-index")
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    index = pb.GraphCodeIndex()
    for artifact in out.glob("*.bin"):
        index.MergeFromString(artifact.read_bytes())
    assert _edges(index, "RESOLVES_TO") == {(_URL, _ROUTE), (_ROUTE, _OP)}
    assert {("openapi.json", _OP), ("openapi.json", _UNUSED)} <= _edges(
        index, "EXPOSES"
    )
    assert {
        n.resource.qualified_name for n in index.nodes if n.resource.kind == "CONTRACT"
    } == {_OP, _UNUSED}


@pytest.mark.parametrize("disabled", ["EXPOSES", "RESOLVES_TO"])
def test_partial_capture_never_leaves_orphan_contracts(
    tmp_path: Path, disabled: str
) -> None:
    root, out = tmp_path / "billing", tmp_path / "out"
    _write(root)
    parsers, queries = load_parsers()
    GraphUpdater(
        ProtobufFileIngestor(str(out), repo_path=str(root)),
        root,
        parsers,
        queries,
        capture=resolve_capture(["io", f"-{disabled}"]),
    ).run(force=True)
    index = pb.GraphCodeIndex.FromString((out / cs.PROTOBUF_INDEX_FILE).read_bytes())
    assert not _edges(index, "RESOLVES_TO")
    assert not any(n.resource.kind == "CONTRACT" for n in index.nodes)


@pytest.mark.parametrize(
    ("packages", "owner", "linked"),
    [
        (["billing"], "billing", True),
        (["billing", "other"], "billing", False),
        (["billing"], "billing_extra", False),
        ([], "billing", False),
    ],
)
def test_rpc_requires_a_local_caller_and_one_indexed_contract(
    tmp_path: Path, packages: list[str], owner: str, linked: bool
) -> None:
    root, out = tmp_path / "billing", tmp_path / "out"
    root.mkdir()
    ingestor = ProtobufFileIngestor(str(out), repo_path=str(root))
    for package in ("billing", "other"):
        source = root / f"{package}.proto"
        source.write_text(
            f'syntax = "proto3";\npackage {package}.v1;\n'
            "service InvoiceService {\n  rpc Get(Req) returns (Res) {}\n}\n",
            encoding="utf-8",
        )
        if package in packages:
            ingestor.ensure_node_batch(cs.NodeLabel.FILE, {cs.KEY_PATH: source.name})
    qn = "resource::RPC::InvoiceService.Get"
    ingestor.ensure_node_batch(
        cs.NodeLabel.RESOURCE,
        {"qualified_name": qn, "kind": "RPC", "name": "InvoiceService.Get"},
    )
    ingestor.ensure_relationship_batch(
        (cs.NodeLabel.FUNCTION, cs.KEY_QUALIFIED_NAME, f"{owner}.api.run"),
        cs.RelationshipType.READS_FROM,
        (cs.NodeLabel.RESOURCE, cs.KEY_QUALIFIED_NAME, qn),
    )
    link_index_resources(ingestor, root, "billing", None, None)
    ingestor.flush_all()
    index = pb.GraphCodeIndex.FromString((out / cs.PROTOBUF_INDEX_FILE).read_bytes())
    target = "resource::CONTRACT::billing::billing.v1.InvoiceService.Get"
    assert _edges(index, "RESOLVES_TO") == ({(qn, target)} if linked else set())
    assert sum(n.resource.kind == "CONTRACT" for n in index.nodes) == len(packages)


def test_protobuf_ingestor_without_repo_path_links_contracts(tmp_path: Path) -> None:
    # Codex P2, PR #4106: GraphUpdater + ProtobufFileIngestor(output_path)
    # without optional `repo_path` must still match buffered File nodes and
    # emit CONTRACT nodes, EXPOSES edges using the File node id, and RESOLVES_TO.
    root, out = tmp_path / "billing", tmp_path / "out"
    _write(root)
    parsers, queries = load_parsers()
    GraphUpdater(
        ProtobufFileIngestor(str(out)),
        root,
        parsers,
        queries,
        capture=resolve_capture(["io"]),
    ).run(force=True)
    index = pb.GraphCodeIndex.FromString((out / cs.PROTOBUF_INDEX_FILE).read_bytes())
    assert _edges(index, "RESOLVES_TO") == {(_URL, _ROUTE), (_ROUTE, _OP)}
    assert {("openapi.json", _OP), ("openapi.json", _UNUSED)} <= _edges(
        index, "EXPOSES"
    )
    assert {
        n.resource.qualified_name for n in index.nodes if n.resource.kind == "CONTRACT"
    } == {_OP, _UNUSED}


def test_malformed_network_url_is_skipped_while_valid_urls_link(
    tmp_path: Path,
) -> None:
    root, out = tmp_path / "billing", tmp_path / "out"
    _write(root)
    (root / "bad_client.py").write_text(
        'import requests\ndef broken(): return requests.get("http://[bad")\n',
        encoding="utf-8",
    )
    parsers, queries = load_parsers()
    GraphUpdater(
        ProtobufFileIngestor(str(out), repo_path=str(root)),
        root,
        parsers,
        queries,
        capture=resolve_capture(["io"]),
    ).run(force=True)
    index = pb.GraphCodeIndex.FromString((out / cs.PROTOBUF_INDEX_FILE).read_bytes())
    assert _edges(index, "RESOLVES_TO") == {(_URL, _ROUTE), (_ROUTE, _OP)}


def test_deeply_nested_yaml_contract_is_skipped_without_aborting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, out = tmp_path / "billing", tmp_path / "out"
    _write(root)
    (root / "nested.yaml").write_text(
        "openapi: 3.0.0\npaths: " + "[" * 2000 + "]" * 2000,
        encoding="utf-8",
    )
    try:
        import yaml
    except ImportError:
        yaml = None
    if yaml is not None:
        real_safe_load = yaml.safe_load

        def _raising_safe_load(stream: str) -> object:
            if "[[[[" in stream:
                raise RecursionError("maximum recursion depth exceeded")
            return real_safe_load(stream)

        monkeypatch.setattr(yaml, "safe_load", _raising_safe_load)
    parsers, queries = load_parsers()
    GraphUpdater(
        ProtobufFileIngestor(str(out), repo_path=str(root)),
        root,
        parsers,
        queries,
        capture=resolve_capture(["io"]),
    ).run(force=True)
    index = pb.GraphCodeIndex.FromString((out / cs.PROTOBUF_INDEX_FILE).read_bytes())
    assert _edges(index, "RESOLVES_TO") == {(_URL, _ROUTE), (_ROUTE, _OP)}
    assert {
        n.resource.qualified_name for n in index.nodes if n.resource.kind == "CONTRACT"
    } == {_OP, _UNUSED}
