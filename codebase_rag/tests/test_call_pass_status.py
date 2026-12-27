"""Persistence, retry and strict exits for partial call analysis (#3173)."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import pytest
from rich.console import Console
from typer.testing import CliRunner

from codebase_rag import cli, engine_frame
from codebase_rag import constants as cs
from codebase_rag import cypher_queries as cq
from codebase_rag.cli import app
from codebase_rag.config import settings
from codebase_rag.graph_dialects import DIALECT_SQLITE
from codebase_rag.parsers.call_processor import CallProcessor


def _engine_sync(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    monkeypatch.setattr(settings, "CGR_HOME", tmp_path / "db")
    monkeypatch.setattr(settings, "SQLITE_GRAPH_PATH", None)
    monkeypatch.setattr(settings, "GRAPH_BACKEND", DIALECT_SQLITE)
    monkeypatch.setattr(cli.app_context, "console", Console(width=1000))
    repo = tmp_path / "engine"
    repo.mkdir()
    (repo / "work.cpp").write_text("void work() {}\nvoid start() { work(); }\n")
    return [
        "start",
        "--repo-path",
        str(repo),
        "--project-name",
        "engine",
        "--no-embeddings",
        "--no-start-stack",
        "--update-graph",
    ]


@contextmanager
def _unreadable_work() -> Iterator[None]:
    real_changes = engine_frame.frame_changes

    def unreadable(
        baseline: engine_frame.ChangeBaseline,
        inputs: engine_frame.StateInputs,
        single: tuple[Path, str | None] | None,
        graph_paths: frozenset[str] | None,
    ) -> engine_frame.FileChanges:
        changes = real_changes(baseline, inputs, single, graph_paths)
        assert changes is not None
        return changes._replace(
            hashes=(("work.cpp", cs.HASH_CACHE_UNREADABLE),),
            unreadable=("work.cpp",),
            current=changes.current - {"work.cpp"},
            changed=(),
        )

    with patch.object(engine_frame, "frame_changes", unreadable):
        yield


@pytest.mark.parametrize("strict", [False, True])
def test_status_and_exit_code_for_failed_call_analysis(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    _fail_on_swallowed_pass_errors: list[str],
    strict: bool,
) -> None:
    args = _engine_sync(tmp_path, monkeypatch)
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
    # If the next read fails, the earlier missing calls are still owed.
    with _unreadable_work():
        skipped = runner.invoke(app, args)
        assert skipped.exit_code == int(strict), skipped.output
        assert "Call analysis failed in 1 file" in skipped.output
        assert "work.cpp" in runner.invoke(app, ["status"]).output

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


def test_a_failure_the_graph_did_not_take_is_still_owed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    _fail_on_swallowed_pass_errors: list[str],
) -> None:
    args = [*_engine_sync(tmp_path, monkeypatch), "--fail-on-call-errors"]
    runner = CliRunner()
    with (
        patch.object(
            CallProcessor, "_ingest_function_calls", side_effect=RuntimeError("failed")
        ),
        patch.object(cq, "CYPHER_RECORD_PROJECT_SYNC", "not a statement"),
    ):
        failed = runner.invoke(app, args)
    _fail_on_swallowed_pass_errors.clear()
    assert failed.exit_code == 1, failed.output
    assert "work.cpp" not in runner.invoke(app, ["status"]).output

    with _unreadable_work():
        for _ in range(2):
            skipped = runner.invoke(app, args)
            assert skipped.exit_code == 1, skipped.output
            assert "work.cpp" in runner.invoke(app, ["status"]).output

    clean = runner.invoke(app, args)
    assert clean.exit_code == 0, clean.output
    assert "work.cpp" not in runner.invoke(app, ["status"]).output
    assert not list((tmp_path / "db").rglob(cs.CALL_FAILURES_STATE))


def test_strict_analysis_requires_a_sync() -> None:
    result = CliRunner().invoke(
        app, ["start", "--clean", "--fail-on-call-errors", "--no-start-stack"]
    )
    assert result.exit_code != 0
    assert "--update-graph" in result.output
    assert "--fail-on-call-errors" in result.output
