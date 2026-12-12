"""Regression tests for the --clean confirmation guard (issue #1098)."""

from __future__ import annotations

from collections.abc import Generator
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from codebase_rag import constants as cs
from codebase_rag.cli import app
from codebase_rag.config import CgrignorePatterns

runner = CliRunner()
OTHER_PROJECTS = ["alpha", "beta"]
PROJECT_NAME = "this-repo"


@pytest.fixture
def mock_memgraph_connect() -> Generator[MagicMock, None, None]:
    with patch("codebase_rag.cli.connect_memgraph") as mock_connect:
        ing = MagicMock()
        ing.list_projects.return_value = []
        mock_connect.return_value.__enter__ = MagicMock(return_value=ing)
        mock_connect.return_value.__exit__ = MagicMock(return_value=False)
        yield mock_connect


def _ingestor(mock_connect: MagicMock) -> MagicMock:
    return mock_connect.return_value.__enter__.return_value


def _start_args(repo: Path, *extra: str) -> list[str]:
    return [
        "start",
        "--clean",
        "--repo-path",
        str(repo),
        "--project-name",
        PROJECT_NAME,
        *extra,
    ]


def test_clean_confirmation_prompts_counts_yes_and_fail_closed(
    mock_memgraph_connect: MagicMock, tmp_path: Path
) -> None:
    assert "DESTRUCTIVE" in runner.invoke(app, ["start", "--help"]).output

    ing = _ingestor(mock_memgraph_connect)

    # Empty graph & single-project graph clean without prompting.
    for projects in ([], [PROJECT_NAME]):
        ing.clean_database.reset_mock()
        ing.list_projects.return_value = projects
        res = runner.invoke(app, _start_args(tmp_path))
        assert res.exit_code == 0
        assert cs.CLI_MSG_CLEAN_DONE in res.output
        ing.clean_database.assert_called_once()

    # Non-interactive with other projects refuses without --yes; --yes allows it.
    ing.clean_database.reset_mock()
    ing.list_projects.return_value = [*OTHER_PROJECTS, PROJECT_NAME]
    refused = runner.invoke(app, _start_args(tmp_path))
    assert refused.exit_code == 1
    assert "--yes" in refused.output
    ing.clean_database.assert_not_called()

    allowed = runner.invoke(app, _start_args(tmp_path, "--yes"))
    assert allowed.exit_code == 0
    ing.clean_database.assert_called_once()

    # Interactive prompt names other projects, counts accurately with/without current project, respects y/n.
    ing.clean_database.reset_mock()
    with patch("codebase_rag.cli._stdin_is_interactive", return_value=True):
        ing.list_projects.return_value = list(OTHER_PROJECTS)
        dec_without = runner.invoke(app, _start_args(tmp_path), input="n\n")
        assert dec_without.exit_code == 1
        assert f"Delete all {len(OTHER_PROJECTS)} project(s)" in dec_without.output
        for proj in OTHER_PROJECTS:
            assert proj in dec_without.output

        ing.list_projects.return_value = [*OTHER_PROJECTS, PROJECT_NAME]
        dec_with = runner.invoke(app, _start_args(tmp_path), input="n\n")
        assert dec_with.exit_code == 1
        assert f"Delete all {len(OTHER_PROJECTS) + 1} project(s)" in dec_with.output
        ing.clean_database.assert_not_called()

        acc = runner.invoke(app, _start_args(tmp_path), input="y\n")
        assert acc.exit_code == 0
        ing.clean_database.assert_called_once()

    # Unreadable project list fails closed unless --yes is explicit.
    ing.clean_database.reset_mock()
    ing.list_projects.side_effect = RuntimeError("memgraph down")
    assert runner.invoke(app, _start_args(tmp_path)).exit_code == 1
    ing.clean_database.assert_not_called()
    assert runner.invoke(app, _start_args(tmp_path, "--yes")).exit_code == 0
    ing.clean_database.assert_called_once()


def test_clean_confirmation_with_update_graph(
    mock_memgraph_connect: MagicMock, tmp_path: Path
) -> None:
    ing = _ingestor(mock_memgraph_connect)
    ing.list_projects.return_value = [*OTHER_PROJECTS, PROJECT_NAME]

    with (
        patch("codebase_rag.graph_updater.GraphUpdater") as mock_updater,
        patch("codebase_rag.cli.load_parsers", return_value=({}, {})),
        patch(
            "codebase_rag.cli.load_ignore_patterns",
            return_value=CgrignorePatterns(exclude=frozenset(), unignore=frozenset()),
        ),
    ):
        # Non-interactive refusal and interactive decline skip both wipe AND rebuild.
        assert (
            runner.invoke(app, _start_args(tmp_path, "--update-graph")).exit_code == 1
        )
        with patch("codebase_rag.cli._stdin_is_interactive", return_value=True):
            assert (
                runner.invoke(
                    app, _start_args(tmp_path, "--update-graph"), input="n\n"
                ).exit_code
                == 1
            )
        ing.clean_database.assert_not_called()
        mock_updater.return_value.run.assert_not_called()

        # --yes allows wipe and rebuild.
        assert (
            runner.invoke(
                app, _start_args(tmp_path, "--update-graph", "--yes")
            ).exit_code
            == 0
        )
        ing.clean_database.assert_called_once()
