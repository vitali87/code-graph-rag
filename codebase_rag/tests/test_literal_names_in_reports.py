"""Issue #2662: graph names reach the terminal literally, never as Rich markup.

File-system routers put bracketed segments in paths (`app/[id]/page.tsx`,
`pages/[slug].tsx`), so qualified names such as `repo.app.[id].page.Page`
are ordinary. Rich read `[id]` as a style tag and dropped it from the
dead-code and duplicates tables and from `diff-index` stdout, and a `[/]`
in a name raised MarkupError.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from unittest.mock import patch

import pytest
from rich.console import Console
from typer.testing import CliRunner

from codebase_rag import cli
from codebase_rag import constants as cs
from codebase_rag.cli import app
from codebase_rag.types_defs import DeadCodeRow, DuplicateGroup, DuplicateMember

BRACKETED = ["[id]", "[slug]", "[lang]", "[locale]", "[...slug]", "[/]", "[bold red]"]


def _qn(segment: str) -> str:
    return f"repo.app.{segment}.page.unusedHelper"


def _path(segment: str) -> str:
    return f"app/{segment}/page.tsx"


def _dead_row(qn: str, path: str = "mod.py") -> DeadCodeRow:
    return DeadCodeRow(
        label="Function",
        name=qn.rsplit(".", 1)[-1],
        qualified_name=qn,
        path=path,
        start_line=7,
        end_line=9,
    )


def _member(qn: str, path: str, line: int) -> DuplicateMember:
    return DuplicateMember(
        label="Function",
        qualified_name=qn,
        name=qn.rsplit(".", 1)[-1],
        path=path,
        start_line=line,
        end_line=line + 2,
    )


def _group(segment: str) -> DuplicateGroup:
    return DuplicateGroup(
        kind=cs.KIND_EXACT,
        similarity=1.0,
        node_count=12,
        members=[
            _member(_qn(segment), _path(segment), 7),
            _member("repo.app.other.page.unusedHelper", "app/other/page.tsx", 3),
        ],
    )


def _plain_console() -> Console:
    return Console(file=io.StringIO(), width=200, color_system=None)


def _output(console: Console) -> str:
    file = console.file
    assert isinstance(file, io.StringIO)
    return file.getvalue()


@pytest.fixture
def app_console(monkeypatch: pytest.MonkeyPatch) -> Console:
    console = _plain_console()
    monkeypatch.setattr(cli.app_context, "console", console)
    return console


def test_dead_code_table_keeps_bracketed_segments_on_screen_and_in_file(
    app_console: Console, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(cs.ENV_COLUMNS, raising=False)
    for i, segment in enumerate(BRACKETED):
        cli._emit_dead_code(
            [_dead_row(_qn(segment), _path(segment))],
            cs.DeadCodeFormat.TABLE,
            None,
            "repo",
        )
        assert _qn(segment) in _output(app_console), segment

        report = tmp_path / f"dead_{i}.txt"
        cli._emit_dead_code(
            [_dead_row(_qn(segment), _path(segment))],
            cs.DeadCodeFormat.TABLE,
            report,
            "repo",
        )
        assert _qn(segment) in report.read_text(encoding=cs.ENCODING_UTF8), segment


def test_duplicates_table_keeps_bracketed_segments_with_and_without_root(
    tmp_path: Path,
) -> None:
    for segment in BRACKETED:
        console = _plain_console()
        console.print(cli._build_duplicates_table([_group(segment)], "repo"))
        out = _output(console)
        assert _qn(segment).removeprefix("repo.") in out, segment
        assert f"{_path(segment)}:7-9" in out, segment

    linked = _plain_console()
    linked.print(
        cli._build_duplicates_table([_group("[id]")], "repo", root_path=tmp_path)
    )
    assert "app/[id]/page.tsx:7-9" in _output(linked)


def test_diff_index_stdout_json_matches_file_and_handles_empty(
    tmp_path: Path,
) -> None:
    diff = {
        "nodes": {
            "added": [
                "file::app/[id]/page.tsx::app/[id]/page.tsx",
                "function::repo.app.[id].page.Page::",
            ],
            "removed": [],
            "changed": {},
        },
        "relationships": {
            "CONTAINS_FILE": {
                "added": ["app/[slug] -> app/[slug]/page.tsx [/]"],
                "removed": [],
                "changed": {},
            }
        },
        "coverage": {"flow_covered_flips": {}, "per_language": {}},
    }
    written = tmp_path / "diff.json"
    with patch("codebase_rag.cli.diff_indexes", return_value=diff):
        to_file = CliRunner().invoke(
            app,
            ["diff-index", "--old", "a", "--new", "b", "--json-out", str(written)],
        )
        to_stdout = CliRunner().invoke(app, ["diff-index", "--old", "a", "--new", "b"])
    assert to_file.exit_code == 0
    assert to_stdout.exit_code == 0
    assert json.loads(to_stdout.stdout) == diff
    assert to_stdout.stdout == written.read_text(encoding="utf-8")
    assert "\x1b[" not in to_stdout.stdout

    empty = {
        "nodes": {"added": [], "removed": [], "changed": {}},
        "relationships": {},
        "coverage": {"flow_covered_flips": {}, "per_language": {}},
    }
    with patch("codebase_rag.cli.diff_indexes", return_value=empty):
        empty_res = CliRunner().invoke(app, ["diff-index", "--old", "a", "--new", "b"])
    assert empty_res.exit_code == 0
    assert json.loads(empty_res.stdout) == empty
    assert cs.CLI_MSG_DIFF_EMPTY in empty_res.stderr


def test_plain_names_title_markup_and_colour_survive() -> None:
    console = _plain_console()
    console.print(
        cli._build_dead_code_table(
            [_dead_row("proj.mod.orphan"), _dead_row(_qn("[id]"), _path("[id]"))],
            "proj",
        )
    )
    out = _output(console)
    assert "proj.mod.orphan" in out
    assert "7-9" in out
    assert "Dead Code Candidates (proj)" in out
    assert "[bold" not in out
    assert "[/bold" not in out

    coloured = Console(
        file=io.StringIO(), width=200, color_system="standard", force_terminal=True
    )
    coloured.print(cli._build_dead_code_table([_dead_row("proj.mod.orphan")], "proj"))
    assert "\x1b[36mproj.mod.orphan" in _output(coloured)
