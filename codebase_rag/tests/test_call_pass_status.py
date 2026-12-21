"""Persistence, retry and strict exits for partial call analysis (#3173)."""

from pathlib import Path
from unittest.mock import patch

import pytest
from rich.console import Console
from typer.testing import CliRunner

from codebase_rag import cli
from codebase_rag.cli import app
from codebase_rag.parsers.call_processor import CallProcessor


@pytest.mark.parametrize("strict", [False, True])
def test_status_and_exit_code_for_failed_call_analysis(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    _fail_on_swallowed_pass_errors: list[str],
    strict: bool,
) -> None:
    from codebase_rag.config import settings
    from codebase_rag.graph_dialects import DIALECT_SQLITE

    monkeypatch.setattr(settings, "CGR_HOME", tmp_path / "db")
    monkeypatch.setattr(settings, "SQLITE_GRAPH_PATH", None)
    monkeypatch.setattr(settings, "GRAPH_BACKEND", DIALECT_SQLITE)
    monkeypatch.setattr(cli.app_context, "console", Console(width=1000))
    repo = tmp_path / "engine"
    repo.mkdir()
    (repo / "work.cpp").write_text("void work() {}\nvoid start() { work(); }\n")
    args = [
        "start",
        "--repo-path",
        str(repo),
        "--project-name",
        "engine",
        "--no-embeddings",
        "--no-start-stack",
        "--update-graph",
    ]
    if strict:
        args.append("--fail-on-call-errors")
    runner = CliRunner()
    with patch.object(
        CallProcessor, "_ingest_function_calls", side_effect=RuntimeError("failed")
    ):
        for _ in range(2):
            failed = runner.invoke(app, args)
            assert failed.exit_code == int(strict), failed.output
            assert "Call analysis failed in 1 file" in failed.output
            assert _fail_on_swallowed_pass_errors
            _fail_on_swallowed_pass_errors.clear()
            status = runner.invoke(app, ["status"])
            assert status.exit_code == 0
            assert "call analysis failed in 1 file" in status.output
            assert "work.cpp" in status.output
    # No edit between runs. The very next sync must retry the missing calls.
    clean = runner.invoke(app, args)
    assert clean.exit_code == 0, clean.output
    assert "Call analysis failed" not in clean.output
    assert "work.cpp" not in runner.invoke(app, ["status"]).output
    from codebase_rag.tests.test_handoff import _embedded_graph

    with _embedded_graph(settings.graph_db_file) as graph:
        assert graph.fetch_all(
            "MATCH (f:Function)-[:CALLS]->(g:Function) "
            "WHERE f.name = 'start' AND g.name = 'work' RETURN f.name AS name"
        )


def test_strict_analysis_requires_a_sync() -> None:
    result = CliRunner().invoke(
        app, ["start", "--fail-on-call-errors", "--no-sync", "--no-start-stack"]
    )
    assert result.exit_code != 0
    assert "--no-sync" in result.output and "--fail-on-call-errors" in result.output
