"""Two projects share a database. CLI follows the link, scoped tools stay local."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from codebase_rag import constants as cs
from codebase_rag import cypher_queries as cq
from codebase_rag.cli import app
from codebase_rag.mcp.tools import MCPToolsRegistry
from codebase_rag.services.graph_service import MemgraphIngestor
from codebase_rag.tests.test_database_schema import _FILES, _build, _db

pytest.importorskip("tree_sitter_sql")

_API = {
    **_FILES,
    "server.py": """from fastapi import FastAPI
from users import save
import psycopg
app=FastAPI()
conn=psycopg.connect("postgres://db/shop")

@app.post("/users")
def create(user, email):
    save(user, email, conn.cursor())
""",
}
_JOBS = {
    "schema.sql": _FILES["V1__create.sql"],
    "main.go": """package main
import "database/sql"
func names() {
    db, _ := sql.Open("postgres", "postgres://db/shop")
    db.Query("SELECT email, nickname FROM users")
}
""",
}
_WRITER = {
    "caller": "api.users.save",
    "project": "api",
    "language": "python",
    "path": "users.py",
    "line": 12,
    "col": 4,
    "via": "orm",
    "write": True,
    "handlers": ["api.server.create (POST /users)"],
}
_READER = {
    "caller": "jobs.main.names",
    "project": "jobs",
    "language": "go",
    "path": "main.go",
    "line": 5,
    "col": 4,
    "via": "sql",
    "write": False,
    "handlers": [],
}
_DROP = {**_WRITER, "line": 13, "via": "sql", "write": False}


def _both(root: Path, db: MemgraphIngestor) -> None:
    pytest.importorskip("tree_sitter_go")
    _build(root / "api", db, "api", "+schema,+io", _API)
    _build(root / "jobs", db, "jobs", "+schema", _JOBS)


def _run(
    root: Path, *args: str, code: int = 0, project: str = "api", as_json: bool = True
) -> str:
    with patch("codebase_rag.cli_runtime.connect_memgraph", return_value=_db(root)):
        result = CliRunner().invoke(
            app,
            ["schema", *args, "--project", project, *(["--json"] if as_json else [])],
        )
    assert result.exit_code == code, (result.output, result.exception)
    if code in (0, 1):
        return result.stdout
    return result.stderr


def test_impact_joins_services_and_finds_the_handler(tmp_path: Path) -> None:
    with _db(tmp_path) as db:
        _both(tmp_path, db)
    assert json.loads(_run(tmp_path, "impact", "users.email")) == [
        {"project": "api", "language": "python", "readers": [], "writers": [_WRITER]},
        {"project": "jobs", "language": "go", "readers": [_READER], "writers": []},
    ]
    assert "POST /users" in _run(
        tmp_path, "impact", "public.users.email", as_json=False
    )
    assert [c["name"] for c in json.loads(_run(tmp_path, "columns", "--unused"))] == [
        "code"
    ]
    assert json.loads(_run(tmp_path, "columns", "--written-only")) == []
    assert "Unknown column" in _run(tmp_path, "impact", "users.missing", code=2)
    assert "unknown" in _run(
        tmp_path, "columns", project="unknown", code=cs.GRAPH_EXIT_UNKNOWN_PROJECT
    )


def test_interrupted_peer_cannot_clear_a_migration_check(tmp_path: Path) -> None:
    with _db(tmp_path) as db:
        _both(tmp_path, db)
        db.execute_write(
            cq.CYPHER_MARK_PROJECT_INCOMPLETE,
            {"project_name": "jobs", "run_id": "interrupted", "writing": True},
        )

    assert "jobs" in _run(
        tmp_path, "migration-check", "V4__drop.sql", "--strict", code=2
    )


def test_strict_migration_range(tmp_path: Path) -> None:
    with _db(tmp_path) as db:
        _both(tmp_path, db)
    changes = json.loads(
        _run(
            tmp_path,
            "migration-check",
            "V3__rename.sql..V10__type.sql",
            "--strict",
            code=1,
        )
    )
    assert [row["op"] for row in changes] == [
        "rename_column",
        "drop_column",
        "alter_type",
    ]
    assert changes[1] == {
        "table": "table::api::public.users",
        "column": "nickname",
        "op": "drop_column",
        "to_name": "",
        "path": "V4__drop.sql",
        "line": 1,
        "uses": [_DROP, _READER],
    }
    assert "jobs.main.names" in _run(
        tmp_path, "migration-check", "V4__drop.sql", as_json=False
    )
    assert (
        json.loads(_run(tmp_path, "migration-check", "V1__create.sql", "--strict"))
        == []
    )
    assert "missing" in _run(
        tmp_path, "migration-check", "missing.sql", "--strict", code=2
    )
    assert "reversed" in _run(
        tmp_path, "migration-check", "V4__drop.sql..V1__create.sql", code=2
    )


def test_drift_and_written_only(tmp_path: Path) -> None:
    with _db(tmp_path) as db:
        _build(
            tmp_path / "api",
            db,
            files={
                **_FILES,
                "users.py": _FILES["users.py"].replace(
                    "email = mapped_column(String)", "email = mapped_column(Integer)"
                ),
            },
        )
    assert [
        c["name"] for c in json.loads(_run(tmp_path, "columns", "--written-only"))
    ] == ["email"]
    assert [(r["column"], r["kind"]) for r in json.loads(_run(tmp_path, "drift"))] == [
        ("code", "missing_field"),
        ("email", "type_mismatch"),
        ("nickname", "missing_column"),
    ]


@pytest.mark.anyio
async def test_mcp_tools_read_only_in_the_requested_project(tmp_path: Path) -> None:
    with _db(tmp_path) as db:
        _both(tmp_path, db)
        tools = MCPToolsRegistry(
            project_root=str(tmp_path / "api"), ingestor=db, cypher_gen=MagicMock()
        )
        schemas = {s.name: s for s in tools.get_tool_schemas()}
        for name in (
            "tables",
            "columns",
            "table_for_model",
            "column_readers",
            "column_writers",
            "migration_impact",
        ):
            assert "project" in schemas[name].inputSchema["properties"]
            assert name in cs.MCP_READ_ONLY_TOOLS
        tables = await tools.tables(project="api")
        assert isinstance(tables, list) and [t["qualified_name"] for t in tables] == [
            "table::api::public.users"
        ]
        columns = await tools.columns("users", project="api")
        assert isinstance(columns, list)
        assert [(c["name"], c["reads"]) for c in columns if c["name"] == "email"] == [
            ("email", 0)
        ]
        assert await tools.column_readers("users.email", project="api") == []
        assert await tools.column_readers("users.email", project="jobs") == [_READER]
        assert await tools.column_writers("users.email", project="api") == [_WRITER]
        models = await tools.table_for_model("api.users.User", project="api")
        assert (
            isinstance(models, list)
            and models[0]["table_qn"] == "table::api::public.users"
        )
        impacts = await tools.migration_impact("V4__drop.sql", project="api")
        assert isinstance(impacts, list) and impacts[0]["uses"] == [_DROP]
        assert "error" in await tools.column_readers(
            "table::jobs::public.users.email", project="api"
        )
        assert "error" in await tools.tables(project="absent")


@pytest.mark.anyio
async def test_missing_capture_is_not_a_clean_report(tmp_path: Path) -> None:
    with _db(tmp_path) as db:
        _build(tmp_path / "api", db, capture="")
        tools = MCPToolsRegistry(
            project_root=str(tmp_path / "api"), ingestor=db, cypher_gen=MagicMock()
        )
        refusal = await tools.columns("users", project="api")
        assert isinstance(refusal, dict) and "schema" in str(refusal["error"])
    assert "+schema" in _run(
        tmp_path, "migration-check", "V4__drop.sql", "--strict", code=2
    )


def test_only_unused_models_can_be_dead_even_across_services(tmp_path: Path) -> None:
    from codebase_rag.dead_code import collect_dead_code, default_dead_code_config

    pytest.importorskip("tree_sitter_go")
    config = default_dead_code_config(False, True)._replace(public_roots=False)
    api_files = {
        "models.py": """import psycopg
from django.db import models
conn = psycopg.connect("postgres://db/shop")
class User(models.Model):
    email = models.TextField()
    class Meta:
        db_table = "users"
class Unused(models.Model):
    name = models.TextField()
    class Meta:
        db_table = "unused"
"""
    }
    with _db(tmp_path) as db:
        _build(tmp_path / "api", db, files=api_files)

        def dead() -> set[str]:
            return {
                str(r["qualified_name"]) for r in collect_dead_code(db, "api", config)
            }

        assert {"api.models.User", "api.models.Unused"} <= dead()
        _build(tmp_path / "jobs", db, "jobs", files=_JOBS)
        assert "api.models.User" not in dead()
        assert "api.models.Unused" in dead()
        db.delete_project("jobs")
        assert "api.models.User" in dead()


@pytest.mark.anyio
async def test_column_verdict_requires_the_actual_bound_value(tmp_path: Path) -> None:
    from codebase_rag.flow_verdict import flow_reachability_verdict

    files = {
        "schema.sql": _FILES["V1__create.sql"],
        "server.py": """import sqlite3
import os
def persist():
    conn=sqlite3.connect("my.db")
    data=os.getenv("EMAIL")
    conn.execute("INSERT INTO users (email) VALUES (?)", (data,))
    conn.execute("INSERT INTO users (nickname) VALUES (?)", ("ok",))
    conn.execute("UPDATE users SET nickname = ? WHERE id = ?", ("unchanged", data))
""",
    }
    with _db(tmp_path) as db:
        _build(tmp_path / "api", db, "api", "+schema,+io", files)
        email = "table::api::public.users.email"
        nickname = "table::api::public.users.nickname"
        source = "resource::ENV::EMAIL"

        def verdict(origin: str, column: str):
            return flow_reachability_verdict(db.fetch_all, "api", origin, column)

        assert verdict(source, email).path == (source, email)
        assert verdict(source, nickname).verdict == "UNKNOWN"
        assert verdict("api.server.persist", nickname).verdict == "FOUND"
        tools = MCPToolsRegistry(
            project_root=str(tmp_path / "api"), ingestor=db, cypher_gen=MagicMock()
        )
        result = await tools.flow_verdict(source, email, project="api")
        assert result["terminating_column"] == email


def test_migration_range_uses_replay_order_not_revision_spelling(
    tmp_path: Path,
) -> None:
    files = {
        "versions/z.py": """revision = 'base'
def upgrade():
    op.create_table('users',sa.Column('id',sa.Integer()),sa.Column('memo',sa.Text()))
""",
        "versions/a.py": """revision = 'head'
down_revision = 'base'
def upgrade():
    op.drop_column("users","memo")
""",
    }
    with _db(tmp_path) as db:
        _build(tmp_path / "api", db, files=files)
    rows = json.loads(_run(tmp_path, "migration-check", "z.py..a.py"))
    assert [(row["op"], row["column"]) for row in rows] == [("drop_column", "memo")]
    assert "reversed" in _run(tmp_path, "migration-check", "a.py..z.py", code=2)
