"""Whose code reads a variable, which service a name reaches, and how much
work a manifest can ask for."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag.deployment import facts, linking
from codebase_rag.deployment.inventory import Inventory
from codebase_rag.deployment.sources import discover
from codebase_rag.services.graph_service import MemgraphIngestor
from codebase_rag.tests.test_database_schema import _build, _db
from codebase_rag.tests.test_deployment_linking import _API, _CAPTURE, _CLIENT, _STACK
from codebase_rag.tests.test_deployment_reports import _run
from codebase_rag.tests.time_bounds import cpu_time

_READS_TOKEN = {"run.py": 'import os\ndef run(): return os.environ["TOKEN"]\n'}


def _missing(root: Path, project: str) -> list[tuple[str, str]]:
    rows = json.loads(_run(root, "config", "unresolved", project=project))
    return [(row["service"], row["key"]) for row in rows]


def _plan(root: Path, files: dict[str, str]) -> facts.Plan:
    for name, source in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(source)
    return discover(root, [(root / name, name) for name in files])


_POD = """apiVersion: v1
kind: Pod
metadata: {{name: api}}
spec:
  containers:
    - {{name: main, image: "acme/api:1"{main}}}
    - {{name: side, image: "{image}", env: [{{name: TOKEN, value: x}}]}}
"""


def test_a_sidecars_variables_are_its_own_images(tmp_path: Path) -> None:
    with _db(tmp_path) as db:
        _build(tmp_path / "api", db, "api", "+io", _READS_TOKEN)
        _build(tmp_path / "worker", db, "worker", "+io", _READS_TOKEN)
        for image, main, missing in (
            ("envoy:1", "", ["TOKEN"]),
            ("acme/worker:2", "", ["TOKEN"]),
            ("acme/api:1", "", []),
            ("envoy:1", ", env: [{name: TOKEN, value: y}]", []),
        ):
            pod = _POD.format(image=image, main=main)
            _build(tmp_path / "infra", db, "infra", _CAPTURE, {"pod.yaml": pod})
            found = [key for _, key in _missing(tmp_path, "api")]
            assert found == missing, (image, main)
            defined = {
                row["project"]
                for row in db.fetch_all(
                    "MATCH (:ConfigKey)-[e:DEFINES_ENV]->(:Resource) "
                    "RETURN e.project AS project"
                )
            }
            assert ("worker" in defined) is ("worker" in image)


def test_a_build_target_picks_the_stage_that_sets_defaults(tmp_path: Path) -> None:
    dockerfile = """FROM python AS base
ENV A=1
FROM base AS dev
ENV B=1
FROM scratch
ENV TOKEN=1
"""
    compose = """services:
  last: {build: .}
  named: {build: {context: ., target: Dev}}
  numbered: {build: {context: ., target: "0"}}
  unknown: {build: {context: ., target: other}}
"""
    plan = _plan(tmp_path, {"Dockerfile": dockerfile, "compose.yaml": compose})
    assert {s.name: sorted(s.injections) for s in plan.services.values()} == {
        "last": ["TOKEN"],
        "named": ["A", "B"],
        "numbered": ["A"],
        "unknown": [],
    }


def test_workloads_of_one_name_stay_apart(tmp_path: Path) -> None:
    manifest = """apiVersion: apps/v1
kind: Deployment
metadata: {name: api}
spec: {template: {spec: {containers: [{name: a, image: acme/api}]}}}
---
apiVersion: batch/v1
kind: Job
metadata: {name: api}
spec: {template: {spec: {containers: [{name: a, image: acme/jobs}]}}}
---
apiVersion: v1
kind: Pod
metadata: {name: ui}
spec: {containers: [{name: ui, image: ui}]}
"""
    with _db(tmp_path) as db:
        _build(tmp_path / "infra", db, "infra", _CAPTURE, {"all.yaml": manifest})
        rows = db.fetch_all(
            "MATCH (s:Service) RETURN s.qualified_name AS qn,s.image AS image ORDER BY qn"
        )
        assert [(row["qn"], row["image"]) for row in rows] == [
            ("service::infra::k8s:default::Deployment/api", "acme/api"),
            ("service::infra::k8s:default::Job/api", "acme/jobs"),
            ("service::infra::ui", "ui"),
        ]
        reached = db.fetch_all(
            "MATCH (:Service {name:'ui'})-[:MAY_REACH]->(s:Service) RETURN s.image AS image"
        )
        assert {row["image"] for row in reached} == {"acme/api", "acme/jobs"}


_NAMESPACED = """apiVersion: apps/v1
kind: Deployment
metadata: {{name: api, namespace: {ns}}}
spec:
  template:
    metadata: {{labels: {{app: api}}}}
    spec: {{containers: [{{name: a, image: backend}}]}}
---
apiVersion: v1
kind: Service
metadata: {{name: api, namespace: {ns}}}
spec: {{selector: {{app: api}}, ports: [{{port: 8000}}]}}
---
apiVersion: v1
kind: Pod
metadata: {{name: ui, namespace: {ns}}}
spec: {{containers: [{{name: ui, image: site}}]}}
---
"""


@pytest.mark.parametrize(
    ("host", "reached"),
    [
        ("api", {("prod", "prod"), ("staging", "staging")}),
        ("api.prod", {("prod", "prod"), ("staging", "prod")}),
    ],
)
def test_a_short_host_is_looked_up_in_the_callers_namespace(
    tmp_path: Path, host: str, reached: set[tuple[str, str]]
) -> None:
    pytest.importorskip("tree_sitter_javascript")
    client = {"client.js": _CLIENT["client.js"].replace("//api:", f"//{host}:")}
    manifests = "".join(_NAMESPACED.format(ns=ns) for ns in ("prod", "staging"))
    with _db(tmp_path) as db:
        _build(tmp_path / "backend", db, "backend", _CAPTURE, _API)
        _build(tmp_path / "site", db, "site", _CAPTURE, client)
        _build(tmp_path / "infra", db, "infra", _CAPTURE, {"all.yaml": manifests})
    edges = json.loads(_run(tmp_path, "topology"))["edges"]
    assert {
        (edge["caller"].split(":")[-3], edge["target"].split(":")[-3])
        for edge in edges
        if edge["callers"]
    } == reached


def _kinds(db: MemgraphIngestor) -> set[str]:
    rows = db.fetch_all("MATCH ()-[r]->() RETURN DISTINCT type(r) AS kind")
    return {str(row["kind"]) for row in rows}


def test_relationships_left_out_of_the_capture_are_not_linked(tmp_path: Path) -> None:
    pytest.importorskip("tree_sitter_javascript")
    links = {"BUILDS", "DEFINES_ENV", "RESOLVES_TO"}
    without = _CAPTURE + "".join(f",-{rel}" for rel in sorted(links))
    with _db(tmp_path) as db:
        for name, files in (("backend", _API), ("site", _CLIENT), ("infra", _STACK)):
            _build(tmp_path / name, db, name, without, files)
        assert not _kinds(db) & links
        # A later sync of another project keeps to what infra recorded.
        _build(tmp_path / "site", db, "site", _CAPTURE, _CLIENT, force=True)
        assert _kinds(db) & links == {"RESOLVES_TO"}
        _build(tmp_path / "infra", db, "infra", _CAPTURE, _STACK, force=True)
        assert _kinds(db) & links == links


def test_a_refresh_keeps_links_another_sync_added_meanwhile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def built() -> list[object]:
        rows = db.fetch_all(
            "MATCH (s:Service)-[:BUILDS]->(:Project) RETURN s.name AS name ORDER BY name"
        )
        return [row["name"] for row in rows]

    with _db(tmp_path) as db:
        _build(tmp_path / "backend", db, "backend", _CAPTURE, _API)
        _build(tmp_path / "infra", db, "infra", _CAPTURE, _STACK)
        stack = {"compose.yaml": "services:\n  other: {image: backend}\n"}

        class Interrupted(Inventory):
            """Another checkout publishes and links its service after this
            refresh has read the store."""

            def __init__(self, fetch: object) -> None:
                super().__init__(fetch)
                monkeypatch.setattr(linking, "Inventory", Inventory)
                _build(tmp_path / "second", db, "second", _CAPTURE, stack)

        monkeypatch.setattr(linking, "Inventory", Interrupted)
        linking.refresh(db)
        assert built() == ["api", "other"]
        # A link whose service now builds something else still goes.
        moved = {"compose.yaml": "services:\n  other: {image: nothing}\n"}
        _build(tmp_path / "second", db, "second", _CAPTURE, moved)
        assert built() == ["api"]


def _seconds(root: Path, files: dict[str, str]) -> float:
    with cpu_time() as spent:
        plan = _plan(root, files)
        taken = spent()
    assert len(plan.services) > 1000
    assert plan.budget.left == 0
    return taken


def test_the_pairs_of_a_large_manifest_are_bounded(tmp_path: Path) -> None:
    pods = "".join(
        f"apiVersion: v1\nkind: Pod\nmetadata: {{name: p{i}}}\n---\n"
        for i in range(2_000)
    )
    services = "services:\n" + "".join(f"  s{i}: {{image: x}}\n" for i in range(5_000))
    assert _seconds(tmp_path / "k8s", {"pods.yaml": pods}) < 20
    assert _seconds(tmp_path / "compose", {"compose.yaml": services}) < 20


def test_policies_within_the_limit_are_compared(tmp_path: Path) -> None:
    pods = "".join(
        f"apiVersion: v1\nkind: Pod\nmetadata: {{name: p{i}, labels: {{n: p{i}}}}}\n---\n"
        for i in range(40)
    )
    rule = """apiVersion: networking.k8s.io/v1
kind: NetworkPolicy
metadata: {name: only}
spec:
  podSelector: {}
  ingress:
    - from: [{podSelector: {matchLabels: {n: p1}}}]
      ports: [{port: 80}, {port: 90, endPort: 100}, {port: 95, endPort: 120}]
"""
    plan = _plan(tmp_path, {"all.yaml": pods + rule})
    assert {route.caller.name for route in plan.routes} == {"p1"}
    assert len(plan.routes) == 39


class _Rows:
    """A store of many services and readers that match no project."""

    def __init__(self, count: int) -> None:
        self.count = count

    def __call__(self, query: str, params: object = None) -> list[dict[str, object]]:
        numbers = range(self.count)
        if "INJECTS" in query:
            return [
                {"service": f"service::infra::s{i}", "variable": f"V{i}", "qn": f"k{i}"}
                for i in numbers
            ]
        if "READS_FROM" in query:
            return [
                {
                    "qn": f"resource::ENV::V{i}",
                    "variable": f"V{i}",
                    "caller": "app.main.run",
                    "path": "main.py",
                }
                for i in numbers
            ]
        if "root_path" in query:
            return [{cs.KEY_NAME: "app", cs.KEY_ROOT_PATH: "/app"}]
        return []


def test_services_of_no_project_do_not_scan_every_reader() -> None:
    inventory = Inventory(_Rows(20_000))
    with cpu_time() as spent:
        bound = list(inventory.bindings())
        assert spent() < 5
    assert len(bound) == 20_000
    assert {binding.project for binding in bound} == {"app"}
