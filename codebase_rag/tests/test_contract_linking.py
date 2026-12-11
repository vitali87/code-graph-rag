"""Contract resource nodes, RPC/endpoint anchoring, project isolation, and sweep ownership (#912)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from codebase_rag import constants as cs
from codebase_rag.parsers.contract_linking import link_contracts
from codebase_rag.types_defs import PropertyDict, PropertyValue, ResultRow

_SPEC = json.dumps(
    {
        "openapi": "3.0.0",
        "paths": {
            "/v2/things": {"post": {"operationId": "createThing"}},
            "/v2/things/{thingId}": {"get": {"operationId": "getThing"}},
            "/v2/unserved": {"get": {"operationId": "unservedThing"}},
        },
    }
)
_SPEC_WITH_SIBLINGS = json.dumps(
    {
        "openapi": "3.0.0",
        "paths": {
            "/v2/things/{thingId}": {"get": {"operationId": "getThing"}},
            "/v2/things/count": {"get": {"operationId": "countThings"}},
        },
    }
)
_PROTO = (
    'syntax = "proto3";\n\npackage things.v1;\n\n'
    "service ThingService {\n    rpc CreateThing(Req) returns (Res) {}\n}\n"
)
_PROTO_TWIN = (
    'syntax = "proto3";\n\npackage other.v1;\n\n'
    "service ThingService {\n    rpc CreateThing(Req) returns (Res) {}\n}\n"
)


class _FakeIngestor:
    def __init__(self, rows: dict[str, list[ResultRow]]) -> None:
        self._rows = rows
        self.nodes: list[tuple[str, PropertyDict]] = []
        self.rels: list[tuple[PropertyValue, str, PropertyValue]] = []
        self.writes: list[str] = []
        self.writes_with_params: list[tuple[str, PropertyDict | None]] = []

    def fetch_all(
        self, query: str, params: PropertyDict | None = None
    ) -> list[ResultRow]:
        for marker, rows in self._rows.items():
            if marker not in query:
                continue
            if params is None:
                return rows
            if "head(split(" in query:
                name = str(params["project_name"])
                return [
                    r for r in rows if str(r.get("project", "")).split(".")[0] == name
                ]
            if "r.project = $project" in query:
                return [r for r in rows if r.get("project") == params["project"]]
            return rows
        if "(f:File)" in query and params is not None:
            return [{"absolute_path": path} for path in params["paths"]]
        return []

    def execute_write(self, query: str, params: PropertyDict | None = None) -> None:
        self.writes.append(query)
        self.writes_with_params.append((query, params))

    def ensure_node_batch(self, label: str, properties: PropertyDict) -> None:
        self.nodes.append((str(label), properties))

    def ensure_relationship_batch(
        self,
        from_spec: tuple[str, str, PropertyValue],
        rel_type: str,
        to_spec: tuple[str, str, PropertyValue],
        properties: PropertyDict | None = None,
    ) -> None:
        self.rels.append((from_spec[2], str(rel_type), to_spec[2]))

    def flush_all(self) -> None:
        return None


def _repo(root: Path, extra_paths: bool = False) -> Path:
    (root / "schemas").mkdir(parents=True, exist_ok=True)
    (root / "schemas/things.json").write_text(
        _SPEC_WITH_SIBLINGS if extra_paths else _SPEC, encoding="utf-8"
    )
    (root / "schemas/things.proto").write_text(_PROTO, encoding="utf-8")
    return root


def _ingestor(**rows: list[dict[str, Any]]) -> _FakeIngestor:
    return _FakeIngestor(
        {"'ENDPOINT'": rows.get("endpoints", []), "'RPC'": rows.get("rpcs", [])}
    )


def _endpoint_row(name: str, project: str = "proj") -> dict[str, Any]:
    return {
        "qualified_name": f"resource::ENDPOINT::{project}::{name}",
        "name": name,
        "project": project,
    }


def _rpc_row(name: str, project: str = "proj") -> dict[str, Any]:
    return {
        "qualified_name": f"resource::RPC::{name}",
        "name": name,
        "project": project,
    }


def _links(ingestor: _FakeIngestor) -> set[tuple[PropertyValue, PropertyValue]]:
    return {(src, dst) for src, rel, dst in ingestor.rels if rel == "RESOLVES_TO"}


def test_contract_nodes_project_isolation_and_prefix_cleanup(tmp_path: Path) -> None:
    ing = _ingestor()
    link_contracts(ing, _repo(tmp_path / "r"), project_name="proj")
    assert {str(p["name"]) for _, p in ing.nodes} == {
        "schemas/things.createThing",
        "schemas/things.getThing",
        "schemas/things.unservedThing",
        "things.v1.ThingService.CreateThing",
    }
    assert {str(p["kind"]) for _, p in ing.nodes} == {"CONTRACT"}
    assert all("::proj::" in str(p[cs.KEY_QUALIFIED_NAME]) for _, p in ing.nodes)
    prefixes = [
        p["repo_prefix"]
        for _, p in ing.writes_with_params
        if "repo_prefix" in (p or {})
    ]
    assert prefixes and all(str(p).endswith("/") for p in prefixes)


def test_rpc_anchoring_project_scoping_and_ambiguity(tmp_path: Path) -> None:
    repo = _repo(tmp_path / "r1")
    ing = _ingestor(rpcs=[_rpc_row("ThingService.CreateThing")])
    link_contracts(ing, repo, project_name="proj")
    assert (
        "resource::RPC::ThingService.CreateThing",
        "resource::CONTRACT::proj::things.v1.ThingService.CreateThing",
    ) in _links(ing)

    for bad_rpc in (
        _rpc_row("ThingService.CreateThing", project="elsewhere"),
        _rpc_row("ThingService.CreateThing", project="projector"),
        _rpc_row("OtherService.Ping"),
    ):
        ing_bad = _ingestor(rpcs=[bad_rpc])
        link_contracts(ing_bad, repo, project_name="proj")
        assert not _links(ing_bad), bad_rpc

    # Twin protobuf packages create distinct nodes and leave bare RPC unanchored.
    twin_repo = _repo(tmp_path / "twin")
    (twin_repo / "schemas/twin.proto").write_text(_PROTO_TWIN, encoding="utf-8")
    ing_twin = _ingestor(rpcs=[_rpc_row("ThingService.CreateThing")])
    link_contracts(ing_twin, twin_repo, project_name="proj")
    names = {str(p[cs.KEY_NAME]) for _, p in ing_twin.nodes}
    assert {
        "things.v1.ThingService.CreateThing",
        "other.v1.ThingService.CreateThing",
    } <= names
    assert not _links(ing_twin)


def test_endpoint_anchoring_params_mounts_methods_and_bounds(tmp_path: Path) -> None:
    repo = _repo(tmp_path / "ep")
    for ep, target in (
        ("POST /v2/things", "schemas/things.createThing"),
        ("GET /v2/things/:thingId", "schemas/things.getThing"),
        ("POST /**/v2/things", "schemas/things.createThing"),
        ("ANY /v2/things", "schemas/things.createThing"),
    ):
        ing = _ingestor(endpoints=[_endpoint_row(ep)])
        link_contracts(ing, repo, project_name="proj")
        assert (
            f"resource::ENDPOINT::proj::{ep}",
            f"resource::CONTRACT::proj::{target}",
        ) in _links(ing), ep

    for row in (
        _endpoint_row("DELETE /v2/things"),
        _endpoint_row("POST /v2/other"),
        _endpoint_row("POST /v2/things", project="other"),
        _endpoint_row("GET /**"),
    ):
        ing = _ingestor(endpoints=[row])
        link_contracts(ing, repo, project_name="proj")
        assert not _links(ing), row

    # Ambiguous param route matching literal sibling anchors nothing.
    ing_amb = _ingestor(endpoints=[_endpoint_row("GET /v2/things/:id")])
    link_contracts(
        ing_amb, _repo(tmp_path / "sib", extra_paths=True), project_name="proj"
    )
    assert not _links(ing_amb)


def test_capture_gate_and_sweep_ownership(tmp_path: Path) -> None:
    repo = _repo(tmp_path / "sw")
    # Capture gate dropping EXPOSES emits no contract nodes.
    ing_gate = _ingestor()
    ing_gate.rel_enabled = lambda rel: str(rel) != "EXPOSES"  # type: ignore[attr-defined]
    assert (
        link_contracts(ing_gate, repo, project_name="proj") == 0 and not ing_gate.nodes
    )

    # Unindexed contract file declares nothing; empty repo writes nothing.
    ing_unidx = _FakeIngestor({"'ENDPOINT'": [], "'RPC'": [], "(f:File)": []})
    assert (
        link_contracts(ing_unidx, repo, project_name="proj") == 0
        and not ing_unidx.nodes
    )

    empty = tmp_path / "empty"
    empty.mkdir()
    ing_empty = _ingestor(endpoints=[_endpoint_row("POST /v2/things")])
    assert (
        link_contracts(ing_empty, empty, project_name="proj") == 0
        and not ing_empty.nodes
    )

    # Sweep is scoped to CONTRACT targets and clears files that stopped declaring operations.
    ing = _ingestor()
    link_contracts(ing, repo, project_name="proj")
    assert ing.writes and all("'CONTRACT'" in q for q in ing.writes)

    (repo / "schemas/things.json").write_text("{}", encoding="utf-8")
    (repo / "schemas/things.proto").write_text("", encoding="utf-8")
    ing.nodes.clear()
    ing.writes.clear()
    assert link_contracts(ing, repo, project_name="proj") == 0 and not ing.nodes
    assert any("EXPOSES" in q for q in ing.writes)
