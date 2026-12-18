from __future__ import annotations

import json
from collections.abc import Generator
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from loguru import logger
from rich.text import Text
from typer.testing import CliRunner

from codebase_rag import constants as cs
from codebase_rag import cypher_queries as cq
from codebase_rag.cli import _duplicates_location_cell, app
from codebase_rag.config import settings
from codebase_rag.types_defs import (
    DuplicateMember,
    PropertyValue,
    ResultRow,
)


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


@pytest.fixture
def clone_rows() -> list[ResultRow]:
    return [
        {
            "label": "Function",
            "name": "total_price",
            "qualified_name": "myproj.b.total_price",
            "path": "b.py",
            "start_line": 5,
            "end_line": 12,
            "ast_fingerprint": "f3a9c2d1e4b58607",
            "ast_fingerprint_nodes": 24,
            "ast_branch_fingerprints": ["b1", "b2", "b3"],
        },
        {
            "label": "Function",
            "name": "sum_weights",
            "qualified_name": "myproj.s.sum_weights",
            "path": "s.py",
            "start_line": 8,
            "end_line": 15,
            "ast_fingerprint": "f3a9c2d1e4b58607",
            "ast_fingerprint_nodes": 24,
            "ast_branch_fingerprints": ["b1", "b2", "b3"],
        },
    ]


def _make_mock_ingestor(
    *,
    projects: list[str],
    rows: list[ResultRow],
    skipped: int = 0,
    root: str | None = None,
) -> MagicMock:
    mock = MagicMock()
    mock.list_projects.return_value = projects

    def _fetch(
        query: str, params: dict[str, PropertyValue] | None = None
    ) -> list[ResultRow]:
        if query == cq.CYPHER_DUPLICATE_FINGERPRINTS:
            return rows
        if query == cq.CYPHER_LIST_PROJECTS:
            return [{cs.KEY_NAME: name, cs.KEY_ROOT_PATH: root} for name in projects]
        return [{cs.KEY_SKIPPED: skipped}]

    mock.fetch_all.side_effect = _fetch
    mock.__enter__ = MagicMock(return_value=mock)
    mock.__exit__ = MagicMock(return_value=False)
    return mock


class TestDuplicatesCommand:
    def test_lists_clone_group_in_table(
        self, runner: CliRunner, clone_rows: list[ResultRow]
    ) -> None:
        mock_ingestor = _make_mock_ingestor(projects=["myproj"], rows=clone_rows)
        # Fixture identifiers are short enough to render un-elided in the
        # five-column table at the CliRunner's default 80 columns (COLUMNS
        # overrides do not reach consoles created at import time on every
        # platform).
        with patch("codebase_rag.cli.connect_memgraph", return_value=mock_ingestor):
            result = runner.invoke(app, ["duplicates"])

        assert result.exit_code == 0
        assert "total_price" in result.output
        assert "sum_weights" in result.output

    def test_json_format_emits_envelope_with_coverage(
        self, runner: CliRunner, clone_rows: list[ResultRow]
    ) -> None:
        mock_ingestor = _make_mock_ingestor(
            projects=["myproj"], rows=clone_rows, skipped=3
        )
        with patch("codebase_rag.cli.connect_memgraph", return_value=mock_ingestor):
            result = runner.invoke(app, ["duplicates", "--format", "json"])

        assert result.exit_code == 0
        payload = json.loads(result.output)
        # Envelope, not a bare list: JSON consumers must see the coverage
        # count or an incomplete scan reads as a complete one.
        assert payload[cs.KEY_SKIPPED_SYMBOLS] == 3
        assert payload[cs.KEY_TRUNCATED] is False
        groups = payload[cs.KEY_DUPLICATE_GROUPS]
        assert len(groups) == 1
        assert groups[0]["kind"] == cs.KIND_EXACT
        assert {m["qualified_name"] for m in groups[0]["members"]} == {
            "myproj.b.total_price",
            "myproj.s.sum_weights",
        }

    def test_fail_on_found_exits_nonzero(
        self, runner: CliRunner, clone_rows: list[ResultRow]
    ) -> None:
        mock_ingestor = _make_mock_ingestor(projects=["myproj"], rows=clone_rows)
        with patch("codebase_rag.cli.connect_memgraph", return_value=mock_ingestor):
            result = runner.invoke(app, ["duplicates", "--fail-on-found"])

        assert result.exit_code == 1

    def test_clean_project_reports_none(self, runner: CliRunner) -> None:
        mock_ingestor = _make_mock_ingestor(projects=["myproj"], rows=[])
        with patch("codebase_rag.cli.connect_memgraph", return_value=mock_ingestor):
            result = runner.invoke(app, ["duplicates"])

        assert result.exit_code == 0
        assert cs.CLI_DUPLICATES_NONE in result.output

    def test_stale_graph_with_zero_fingerprints_recommends_reindex(
        self, runner: CliRunner
    ) -> None:
        # A graph indexed before fingerprint stamping has symbols but zero
        # fingerprints: "No duplicated functions found" plus the pattern-tier
        # notice misdiagnoses it. The command must say the graph predates
        # structural fingerprints and recommend a re-index.
        mock_ingestor = _make_mock_ingestor(projects=["myproj"], rows=[], skipped=30190)
        with patch("codebase_rag.cli.connect_memgraph", return_value=mock_ingestor):
            result = runner.invoke(app, ["duplicates"])

        assert result.exit_code == 0
        assert "re-index" in result.output.lower()
        assert cs.CLI_DUPLICATES_NONE not in result.output

    def test_min_size_filters_small_functions(
        self, runner: CliRunner, clone_rows: list[ResultRow]
    ) -> None:
        mock_ingestor = _make_mock_ingestor(projects=["myproj"], rows=clone_rows)
        with patch("codebase_rag.cli.connect_memgraph", return_value=mock_ingestor):
            result = runner.invoke(app, ["duplicates", "--min-size", "25"])

        assert result.exit_code == 0
        assert cs.CLI_DUPLICATES_NONE in result.output


class TestClickableLocations:
    """Location cells become OSC 8 hyperlinks into the editor (issue: the
    report was dead text; a member click must open the file at its line)."""

    @pytest.fixture(autouse=True)
    def _neutral_editor(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv(cs.ENV_CF_BUNDLE_ID, raising=False)
        monkeypatch.delenv(cs.ENV_TERM_PROGRAM, raising=False)
        monkeypatch.setattr(settings, "CGR_EDITOR", cs.EDITOR_AUTO)
        monkeypatch.setattr(settings, "CGR_EDITOR_URL_TEMPLATE", None)
        monkeypatch.setattr(settings, "CGR_DIFF_COMMAND", None)

    def test_location_cell_links_to_editor_when_root_known(self) -> None:
        member = _member(path="b.py", start_line=5, end_line=12)
        cell = _duplicates_location_cell(member, Path("/repo"))
        assert isinstance(cell, Text)
        assert cell.plain == "b.py:5-12"
        assert [span.style for span in cell.spans] == [
            "link vscode://file//repo/b.py:5"
        ]


class TestOpenGroup:
    """--open N opens a group's first two members side by side."""

    @pytest.fixture(autouse=True)
    def _diff_tool(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(settings, "CGR_DIFF_COMMAND", "difftool {left} {right}")

    def test_open_spawns_side_by_side_diff(
        self, runner: CliRunner, clone_rows: list[ResultRow]
    ) -> None:
        mock_ingestor = _make_mock_ingestor(
            projects=["myproj"], rows=clone_rows, root="/repo"
        )
        with (
            patch("codebase_rag.cli.connect_memgraph", return_value=mock_ingestor),
            patch("codebase_rag.cli.subprocess.Popen") as popen,
        ):
            result = runner.invoke(app, ["duplicates", "--open", "1"])

        assert result.exit_code == 0
        argv = popen.call_args.args[0]
        # Members are path-sorted, so b.py is left and s.py right; argv
        # paths are OS-native (backslashes on Windows), unlike link URLs.
        assert argv == ["difftool", str(Path("/repo/b.py")), str(Path("/repo/s.py"))]

    def test_open_with_malformed_diff_command_errors_cleanly(
        self,
        runner: CliRunner,
        clone_rows: list[ResultRow],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(settings, "CGR_DIFF_COMMAND", "tool '{left} {right}")
        mock_ingestor = _make_mock_ingestor(
            projects=["myproj"], rows=clone_rows, root="/repo"
        )
        with (
            patch("codebase_rag.cli.connect_memgraph", return_value=mock_ingestor),
            patch("codebase_rag.cli.subprocess.Popen") as popen,
        ):
            result = runner.invoke(app, ["duplicates", "--open", "1"])

        assert result.exit_code == 1
        assert "CGR_DIFF_COMMAND" in result.output
        popen.assert_not_called()


def _member(*, path: str, start_line: int, end_line: int) -> DuplicateMember:
    return DuplicateMember(
        label="Function",
        name="f",
        qualified_name=f"myproj.{path}.f",
        path=path,
        start_line=start_line,
        end_line=end_line,
    )


@pytest.fixture
def quiet_restored(monkeypatch: pytest.MonkeyPatch) -> Generator[None, None, None]:
    # `--quiet` sets a process-wide flag and swaps loguru's sinks.
    monkeypatch.setattr(settings, "QUIET", settings.QUIET)
    yield
    logger.remove()
