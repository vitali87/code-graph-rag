"""Key-only deployment capture, from the repository walk to both export formats."""

from __future__ import annotations

import json
from pathlib import Path

from codebase_rag.graph_loader import GraphLoader
from codebase_rag.services.protobuf_service import ProtobufFileIngestor
from codebase_rag.tests.test_database_schema import _build, _db
from codec import schema_pb2 as pb

_MANIFESTS = {
    ".env": "DB_PASSWORD=dotenv-private-value\nexport EMPTY=\n",
    "compose.yml": """services:
  api:
    build: .
    env_file: .env
    environment:
      TOKEN: compose-private-value
""",
    "deploy.yaml": """apiVersion: v1
kind: Secret
metadata:
  name: db
data:
  ACCESS_KEY: cHJpdmF0ZQ==
stringData:
  PASSWORD: k8s-private-value
""",
}
_VALUES = (
    "dotenv-private-value",
    "compose-private-value",
    "cHJpdmF0ZQ==",
    "k8s-private-value",
)
_CAPTURE = "+deployment,+io"


def test_only_names_survive_export(tmp_path: Path) -> None:
    root = tmp_path / "api"
    with _db(tmp_path) as db:
        _build(root, db, capture=_CAPTURE, files=_MANIFESTS)
        assert db.fetch_all(
            "MATCH (k:ConfigKey) RETURN k.key AS key, k.has_value AS present ORDER BY key"
        ) == [
            {"key": name, "present": name != "EMPTY"}
            for name in ("ACCESS_KEY", "DB_PASSWORD", "EMPTY", "PASSWORD", "TOKEN")
        ]
        exported = json.dumps(db.export_graph_to_dict(["api"]))
        assert all(value not in exported for value in _VALUES)
        assert all(value not in str(db.export_graph_to_dict()) for value in _VALUES)
    saved = tmp_path / "graph.json"
    saved.write_text(exported)
    graph = GraphLoader(str(saved))
    assert len(graph.find_nodes_by_label("ConfigKey")) == 5
    assert len(graph.find_nodes_by_label("Environment")) == 3
    assert len(graph.find_nodes_by_label("Service")) == 1

    target = tmp_path / "snapshot"
    target.mkdir()
    _build(
        root,
        ProtobufFileIngestor(str(target), repo_path=str(root)),
        capture=_CAPTURE,
        files=_MANIFESTS,
        force=True,
    )
    blob = (target / "index.bin").read_bytes()
    assert all(value.encode() not in blob for value in _VALUES)
    index = pb.GraphCodeIndex.FromString(blob)
    assert {n.config_key.key for n in index.nodes if n.HasField("config_key")} == {
        "ACCESS_KEY",
        "DB_PASSWORD",
        "EMPTY",
        "PASSWORD",
        "TOKEN",
    }
    assert [n.service.name for n in index.nodes if n.HasField("service")] == ["api"]
    assert sum(r.type == pb.Relationship.INJECTS for r in index.relationships) == 3


_COMPOSE = {
    "compose.yaml": """services:
  web:
    build:
      context: ./web
    container_name: frontend
    ports: ["8080:80", {target: 443, published: 8443}]
    environment: ["OVERRIDE=one", "VISIBLE", "PASSED", "SHARED=${FROM_DOTENV}"]
    env_file:
      - path: ./settings/service.vars
    networks:
      public: {aliases: [www]}
  api:
    image: acme/api:3
    networks: [public,private]
  db:
    image: postgres
    networks: [private]
networks:
  public:
  private:
""",
    ".env": "FROM_DOTENV=private\nPASSED=on\n",
    "settings/service.vars": "export COUNT=2\nOVERRIDE=two\n",
}


def test_network_membership_env_file_and_overrides(tmp_path: Path) -> None:
    with _db(tmp_path) as db:
        _build(tmp_path / "infra", db, "infra", _CAPTURE, _COMPOSE)
        assert db.fetch_all(
            "MATCH (s:Service {name:'web'}) RETURN s.hostnames AS hosts, "
            "s.ports AS ports, s.build_context AS context, s.start_line AS line"
        ) == [
            {
                "hosts": ["frontend", "web", "www"],
                "ports": ["443", "80"],
                "context": "web",
                "line": 2,
            }
        ]
        routes = db.fetch_all(
            "MATCH (a:Service)-[:MAY_REACH]->(b:Service) RETURN a.name AS a,b.name AS b"
        )
        assert {(r["a"], r["b"]) for r in routes} == {
            ("web", "api"),
            ("api", "web"),
            ("api", "db"),
            ("db", "api"),
        }
        assert db.fetch_all(
            "MATCH (:Service {name:'web'})-[i:INJECTS]->(k:ConfigKey) "
            "RETURN i.as_name AS variable,k.key AS key,k.path AS path ORDER BY variable"
        ) == [
            {"variable": "COUNT", "key": "COUNT", "path": "settings/service.vars"},
            {"variable": "OVERRIDE", "key": "OVERRIDE", "path": "compose.yaml"},
            # Passed through from Compose's own environment, which has no VISIBLE.
            {"variable": "PASSED", "key": "PASSED", "path": ".env"},
            {"variable": "SHARED", "key": "FROM_DOTENV", "path": ".env"},
        ]


def test_opt_in_refresh_rename_and_removal(tmp_path: Path) -> None:
    root = tmp_path / "infra"
    with _db(tmp_path) as db:
        _build(root, db, "infra", "", _COMPOSE)
        assert not db.fetch_all("MATCH (s:Service) RETURN s.name AS name")
        updater = _build(root, db, "infra", _CAPTURE, _COMPOSE)
        assert db.fetch_all("MATCH (s:Service) RETURN count(s) AS n") == [{"n": 3}]
        (root / "compose.yaml").write_text(
            "services:\n  client:\n    image: acme/client\n"
        )
        updater.reingest([root / "compose.yaml"])
        assert db.fetch_all("MATCH (s:Service) RETURN s.name AS name") == [
            {"name": "client"}
        ]
        assert not db.fetch_all(
            "MATCH (c:ConfigKey {key:'VISIBLE'}) RETURN c.key AS key"
        )
        (root / "compose.yaml").unlink()
        updater.reingest([], deleted=[root / "compose.yaml"])
        assert not db.fetch_all("MATCH (s:Service) RETURN s.name AS name")
        _build(root, db, "infra", "", {".env": "SAFE=1"})
        assert not db.fetch_all("MATCH (k:ConfigKey) RETURN k.key AS key")


def test_unselected_files_and_multiline_values_are_not_definition_sources(
    tmp_path: Path,
) -> None:
    from codebase_rag.deployment.sources import discover

    root = tmp_path / "repo"
    root.mkdir()
    (root / "ignored.env").write_text("SECRET=unlisted\n")
    (tmp_path / "outside.env").write_text("ESCAPED=outside\n")
    files = {
        "compose.yml": "services:\n  api:\n    env_file: [ignored.env,../outside.env]\n",
        ".env": 'A="first\nDECOY=second\nlast"\nB=4\n',
        "junk.yaml": "a: &a [*a]\n",
        "invalid.yaml": "kind: Secret\ndata: [SECRET=\n",
    }
    for path, source in files.items():
        (root / path).write_text(source)
    plan = discover(root, [(root / p, p) for p in files])
    assert {c.key for c in plan.keys} == {"A", "B"}
    assert not next(iter(plan.services.values())).injections


def test_build_and_ci_keys_stay_separate_from_runtime_defaults(tmp_path: Path) -> None:
    files = {
        "Dockerfile": """ARG BUILDER=build-value
FROM base AS build
ENV UNUSED_STAGE=1
FROM scratch AS runtime
ENV A=one B="runtime-value" \\
    C=3
ENV D legacy-value
""",
        "compose.yml": "services:\n  ui:\n    build: .\n    environment: [B=override-value]\n",
        ".github/workflows/check.yml": """on: push
env: {SHARED: ci-private}
jobs:
  lint:
    env: {CHECK: one}
    steps:
      - run: echo ok
        env: {TOKEN: "${{ secrets.CI_KEY }}"}
  test: {runs-on: linux}
""",
        "code.py": "import os\ndef build(): return os.getenv('BUILDER'), os.getenv('B')\n",
    }
    with _db(tmp_path) as db:
        _build(tmp_path / "api", db, capture=_CAPTURE, files=files)
        assert db.fetch_all(
            "MATCH (:Service)-[i:INJECTS]->(k:ConfigKey) RETURN i.as_name AS name,k.kind AS kind ORDER BY name"
        ) == [
            {"name": key, "kind": "env" if key == "B" else "dockerfile"}
            for key in "ABCD"
        ]
        assert db.fetch_all(
            "MATCH (k:ConfigKey)-[:DEFINES_ENV]->(r:Resource) RETURN k.key AS key,k.kind AS kind ORDER BY kind DESC"
        ) == [{"key": "B", "kind": "env"}, {"key": "B", "kind": "dockerfile"}]
        rows = db.fetch_all(
            "MATCH (k:ConfigKey {kind:'ci'}) RETURN k.environment AS env,k.key AS key"
        )
        assert {(r["env"], r["key"]) for r in rows} == {
            ("ci:check.yml/lint", "SHARED"),
            ("ci:check.yml/lint", "CHECK"),
            ("ci:check.yml/lint", "TOKEN"),
            ("ci:check.yml/test", "SHARED"),
        }
        exported = str(db.export_graph_to_dict())
        assert all(
            v not in exported
            for v in (
                "runtime-value",
                "CI_KEY",
                "ci-private",
                "override-value",
                "build-value",
                "UNUSED_STAGE",
            )
        )


def test_helm_links_only_direct_value_references(tmp_path: Path) -> None:
    files = {
        "web/Chart.yaml": "name: test\n",
        "web/values.yaml": "config:\n  origin: private-value\n",
        "web/templates/deployment.yaml": """apiVersion: apps/v1
kind: Deployment
metadata: {name: site}
spec:
  template:
    spec:
      containers:
        - name: ui
          image: app/ui
          env:
            - name: ORIGIN
              value: {{ .Values.config.origin | quote }}
            - name: {{ .Release.Name }}
              value: {{ .Values.other }}
""",
        "ui.py": "import os\ndef read(): return os.getenv('ORIGIN')\n",
    }
    with _db(tmp_path) as db:
        _build(tmp_path / "ui", db, "ui", _CAPTURE, files)
        assert db.fetch_all(
            "MATCH (s:Service)-[i:INJECTS]->(k:ConfigKey) RETURN s.source AS source, i.as_name AS variable,"
            " k.key AS key,k.path AS path ORDER BY variable"
        ) == [
            {
                "source": "helm",
                "variable": "<dynamic>",
                "key": "<dynamic>",
                "path": "web/templates/deployment.yaml",
            },
            {
                "source": "helm",
                "variable": "ORIGIN",
                "key": "config.origin",
                "path": "web/values.yaml",
            },
        ]
        assert db.fetch_all(
            "MATCH (k:ConfigKey)-[:DEFINES_ENV]->(r:Resource) RETURN k.key AS key,r.name AS variable"
        ) == [{"key": "config.origin", "variable": "ORIGIN"}]
        assert "private-value" not in str(db.export_graph_to_dict())


def test_a_walked_env_file_swapped_for_a_symlink_cannot_escape(tmp_path: Path) -> None:
    from codebase_rag.deployment.sources import discover

    root = tmp_path / "app"
    root.mkdir()
    private = tmp_path / "outside"
    private.write_text("EXTERNAL=private\n")
    (root / ".env").symlink_to(private)
    (root / "compose.yml").write_text("services:\n  web: {env_file: .env}\n")
    plan = discover(root, [(root / name, name) for name in ("compose.yml", ".env")])
    assert not plan.keys
    assert not next(iter(plan.services.values())).injections
