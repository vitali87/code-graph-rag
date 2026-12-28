"""Human and machine reports share scope, evidence and refusal behavior."""

import json
from pathlib import Path
from unittest.mock import patch

from typer.testing import CliRunner

from codebase_rag import cypher_queries as cq
from codebase_rag.cli import app
from codebase_rag.tests.test_database_schema import _build, _db
from codebase_rag.tests.test_deployment_linking import _CAPTURE, _STACK, _stack

_API = "service::infra::api"
_UI = "service::infra::ui"


def _run(
    root: Path,
    *args: str,
    code: int = 0,
    project: str = "infra",
    json_output: bool = True,
) -> str:
    with patch("codebase_rag.cli_runtime.connect_memgraph", return_value=_db(root)):
        result = CliRunner().invoke(
            app, [*args, "-p", project, *(["--json"] if json_output else [])]
        )
    assert result.exit_code == code, (result.output, result.exception)
    return result.stdout if code in (0, 1) else result.stderr


def test_configuration_cli_reports_the_missing_service_only(tmp_path: Path) -> None:
    with _db(tmp_path) as db:
        _stack(tmp_path, db)
    assert json.loads(_run(tmp_path, "config", "unresolved", "--strict", code=1)) == [
        {
            "environment": "compose:default",
            "service": _UI,
            "project": "site",
            "key": "RATE_LIMIT",
            "readers": ["site.client.users"],
        }
    ]
    assert (
        json.loads(
            _run(tmp_path, "config", "unresolved", "--strict", project="backend")
        )
        == []
    )
    assert "Unknown environment" in _run(
        tmp_path, "config", "unresolved", "-e", "prod", code=2
    )
    assert [r["key"] for r in json.loads(_run(tmp_path, "config", "unused"))] == [
        "UNUSED",
        "token",
    ]
    assert json.loads(_run(tmp_path, "config", "impact", "RATE_LIMIT")) == {
        "definitions": [
            {
                "key": "RATE_LIMIT",
                "kind": "env",
                "environment": "compose:default",
                "origin": "api",
                "project": "infra",
                "path": "compose.yaml",
                "line": 5,
                "has_value": True,
                "services": [_API],
                "as_names": ["RATE_LIMIT"],
            }
        ],
        "readers": [
            {
                "key": "RATE_LIMIT",
                "project": "backend",
                "caller": "backend.server.limit",
                "path": "server.py",
                "language": "python",
                "handlers": ["backend.server.users (GET /users)"],
            },
            {
                "key": "RATE_LIMIT",
                "project": "site",
                "caller": "site.client.users",
                "path": "client.js",
                "language": "javascript",
                "handlers": [],
            },
        ],
    }
    assert "GET /users" in _run(
        tmp_path, "config", "impact", "RATE_LIMIT", json_output=False
    )


def test_topology_compares_both_directions_and_outputs_valid_dot(
    tmp_path: Path,
) -> None:
    with _db(tmp_path) as db:
        _stack(tmp_path, db)
    data = json.loads(_run(tmp_path, "topology"))
    assert [s["builds"] for s in data["services"]] == ["backend", "site"]
    assert data["edges"] == [
        {
            "caller": _API,
            "target": _UI,
            "status": "declared_only",
            "via": "compose",
            "callers": [],
        },
        {
            "caller": _UI,
            "target": _API,
            "status": "both",
            "via": "compose",
            "callers": ["site.client.users"],
        },
    ]
    assert (
        _run(tmp_path, "topology", "--dot", json_output=False)
        == """digraph services {
  "service::infra::api" [label="api (compose:default)"];
  "service::infra::ui" [label="ui (compose:default)"];
  "service::infra::api" -> "service::infra::ui" [label="declared_only"];
  "service::infra::ui" -> "service::infra::api" [label="both"];
}
"""
    )
    lines = _run(tmp_path, "topology", json_output=False).splitlines()
    assert [line.split() for line in lines] == [
        ["SERVICE", "ENVIRONMENT", "PROJECT"],
        [_API, "compose:default", "backend"],
        [_UI, "compose:default", "site"],
        [],
        ["CALLER", "TARGET", "STATUS", "VIA"],
        [_API, _UI, "declared_only", "compose"],
        [_UI, _API, "both", "compose"],
    ]
    assert "only one" in _run(tmp_path, "topology", "--dot", code=2)
    with _db(tmp_path) as db:
        separate = _STACK["compose.yaml"].replace(
            "  ui:", "  ui:\n    networks: [isolated]"
        )
        _build(tmp_path / "infra", db, "infra", _CAPTURE, {"compose.yaml": separate})
    assert json.loads(_run(tmp_path, "topology"))["edges"] == [
        {
            "caller": _UI,
            "target": _API,
            "status": "observed_only",
            "via": "",
            "callers": ["site.client.users"],
        },
    ]


def test_require_capture_and_refuse_an_interrupted_project(tmp_path: Path) -> None:
    with _db(tmp_path) as db:
        _build(tmp_path / "infra", db, "infra", "", _STACK)
    assert "deployment" in _run(tmp_path, "config", "unresolved", "--strict", code=2)
    with _db(tmp_path) as db:
        _build(tmp_path / "infra", db, "infra", "+deployment", _STACK)
    assert "io" in _run(tmp_path, "config", "unresolved", "--strict", code=2)
    with _db(tmp_path) as db:
        _stack(tmp_path, db)
        db.execute_write(
            cq.CYPHER_MARK_PROJECT_INCOMPLETE,
            {"project_name": "site", "run_id": "partial", "writing": True},
        )
    assert "site" in _run(tmp_path, "config", "unresolved", "--strict", code=2)
    assert "site" in _run(tmp_path, "topology", code=2)
    assert "site" in _run(tmp_path, "topology", project="backend", code=2)
    assert not json.loads(_run(tmp_path, "config", "unresolved", project="backend"))


def test_secret_and_dockerfile_unused_filters(tmp_path: Path) -> None:
    files = {
        "Dockerfile": "FROM python\nENV LOG=debug\n",
        "k8s.yml": "apiVersion: v1\nkind: Secret\nmetadata: {name: unused}\nstringData: {PASS: private}\n",
    }
    with _db(tmp_path) as db:
        _build(tmp_path / "infra", db, "infra", _CAPTURE, files)
    assert [
        r["key"] for r in json.loads(_run(tmp_path, "config", "unused", "--secret"))
    ] == ["PASS"]
    assert [
        r["key"] for r in json.loads(_run(tmp_path, "config", "unused", "--dockerfile"))
    ] == ["LOG"]
    assert "only one" in _run(
        tmp_path, "config", "unused", "--secret", "--dockerfile", code=2
    )
