"""`cgr extract` and `cgr inline` through the CLI (Copilot, PR #2063).

The operations have their own tests; these pin the command wiring: the
graph context reaches the operation, the report is printed as JSON with its
verdict, a dry run writes nothing, and a refused or rolled-back edit exits
non-zero.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

from typer.testing import CliRunner

from codebase_rag import constants as cs
from codebase_rag import cypher_queries as cq
from codebase_rag.cli import app
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.tests.extract_inline_helpers import (
    PROJECT,
    REPORT_PY,
    _extract_inline_repo,  # noqa: F401 - pytest fixture
    _project_qn,
)
from codebase_rag.tests.test_cli_edit_partial_graph import PARTIAL, MarkerConnection
from evals.cgr_graph import _StatefulIngestor

Repo = tuple[Path, _StatefulIngestor, GraphUpdater]


def _invoke(repo: Repo, args: list[str], connection: object | None = None):
    root, store, updater = repo
    ingestor = (
        connection
        if connection is not None
        else MagicMock(**{"fetch_all.return_value": []})
    )
    project_and_fetch = MagicMock(return_value=(PROJECT, store.fetch_all, ingestor))
    with (
        patch("codebase_rag.graph_cli._project_and_fetch", project_and_fetch),
        patch("codebase_rag.graph_updater.GraphUpdater", return_value=updater),
    ):
        return CliRunner().invoke(app, [*args, "--repo-path", str(root)])


def test_extract_prints_the_applied_report_with_its_verdict(
    extract_inline_repo: Repo,
) -> None:
    root = extract_inline_repo[0]
    result = _invoke(
        extract_inline_repo,
        ["extract", _project_qn("pkg.report.build"), "3", "11", "accumulate"],
    )

    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["applied"] is True
    assert payload["verdict"]["ok"] is True
    assert payload["outputs"] == ["total", "average"]
    assert "def accumulate(items, factor):" in (root / "pkg/report.py").read_text()


def test_extract_dry_run_writes_nothing_and_exits_zero(
    extract_inline_repo: Repo,
) -> None:
    root = extract_inline_repo[0]
    result = _invoke(
        extract_inline_repo,
        [
            "extract",
            _project_qn("pkg.report.build"),
            "3",
            "11",
            "accumulate",
            "--dry-run",
        ],
    )

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["applied"] is False
    assert (root / "pkg/report.py").read_text() == REPORT_PY


def test_a_refused_extract_exits_nonzero_with_the_reason(
    extract_inline_repo: Repo,
) -> None:
    root = extract_inline_repo[0]
    result = _invoke(
        extract_inline_repo,
        ["extract", _project_qn("pkg.report.build"), "3", "6", "part"],
    )

    assert result.exit_code == 1
    assert "cuts through the statement" in result.stderr
    assert (root / "pkg/report.py").read_text() == REPORT_PY


def test_a_rolled_back_edit_exits_nonzero_and_still_prints_the_report(
    extract_inline_repo: Repo,
) -> None:
    """A report with `applied` False on a real run is a failed edit: the JSON
    still reaches stdout for the caller, and the exit code says it failed."""
    from codebase_rag.editing.extract import extract

    root, store, _updater = extract_inline_repo
    planned = extract(
        root,
        store.fetch_all,
        PROJECT,
        _project_qn("pkg.report.build"),
        (3, 11),
        "accumulate",
        dry_run=True,
    )
    rolled_back = planned._replace(message="rolled back")
    with patch("codebase_rag.editing.extract.extract", return_value=rolled_back):
        result = _invoke(
            extract_inline_repo,
            ["extract", _project_qn("pkg.report.build"), "3", "11", "accumulate"],
        )

    assert result.exit_code == 1
    payload = json.loads(result.stdout)
    assert payload["applied"] is False
    assert payload["message"] == "rolled back"


def test_inline_prints_the_applied_report(extract_inline_repo: Repo) -> None:
    root = extract_inline_repo[0]
    result = _invoke(extract_inline_repo, ["inline", _project_qn("pkg.util.wrapper")])

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["applied"] is True
    assert "wrapper(" not in (root / "pkg/app.py").read_text()


def test_inline_dry_run_writes_nothing(extract_inline_repo: Repo) -> None:
    root = extract_inline_repo[0]
    before = (root / "pkg/app.py").read_text()
    result = _invoke(
        extract_inline_repo, ["inline", _project_qn("pkg.util.wrapper"), "--dry-run"]
    )

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["applied"] is False
    assert (root / "pkg/app.py").read_text() == before


def test_extract_and_inline_refuse_partial_graph(extract_inline_repo: Repo) -> None:
    # Both commands use `_guarded_edit_reingest`, so an already-partial graph is
    # refused before planning and neither file changes on disk (Greptile, PR #2932).
    root = extract_inline_repo[0]
    before_report = (root / "pkg/report.py").read_text()
    before_app = (root / "pkg/app.py").read_text()

    extract_res = _invoke(
        extract_inline_repo,
        ["extract", _project_qn("pkg.report.build"), "3", "11", "accumulate"],
        connection=MarkerConnection([PARTIAL]),
    )
    assert extract_res.exit_code == 1
    assert (root / "pkg/report.py").read_text() == before_report

    inline_res = _invoke(
        extract_inline_repo,
        ["inline", _project_qn("pkg.util.wrapper")],
        connection=MarkerConnection([PARTIAL]),
    )
    assert inline_res.exit_code == 1
    assert (root / "pkg/app.py").read_text() == before_app


def test_extract_marks_graph_partial_when_reingest_fails_mid_write(
    extract_inline_repo: Repo,
) -> None:
    root, _store, updater = extract_inline_repo
    connection = MarkerConnection()

    def failing_reingest(paths: list[str], before_write=None):
        if before_write is not None:
            before_write()
        updater.reingest_mutated = True
        raise RuntimeError("store went away mid-write")

    with patch.object(updater, "reingest", side_effect=failing_reingest):
        result = _invoke(
            extract_inline_repo,
            ["extract", _project_qn("pkg.report.build"), "3", "11", "accumulate"],
            connection=connection,
        )

    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["applied"] is True
    assert payload["graph_incomplete"] is True
    assert cq.CYPHER_MARK_CLI_SYNC_INCOMPLETE in connection.writes
    assert cs.KEY_VERDICT in payload
