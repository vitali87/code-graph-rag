"""Issue #2561: `dead-code` / `duplicates` table reports keep every name whole.

With no terminal to fit (an ``--output`` file, a pipe, a CI job) Rich laid
the table out at ``$COLUMNS`` or 80 columns and cut each long qualified name
with an ellipsis, so every javapoet row read the same and the saved report
depended on who ran it. The dead-code table also names each candidate's
file now, under the same width rules.
"""

from __future__ import annotations

import io
import json
import os
from pathlib import Path

import pytest
from rich.cells import cell_len
from rich.console import Console
from rich.text import Text

from codebase_rag import cli
from codebase_rag import constants as cs
from codebase_rag.models import AppContext
from codebase_rag.types_defs import DeadCodeRow, DuplicateGroup, DuplicateMember

PROJECT = "javapoet__43e4498c"
PKG = f"{PROJECT}.src.main.java.com.squareup.javapoet"
MAIN_DIR = "src/main/java/com/squareup/javapoet"
ELLIPSIS = "…"

# Rows that share a long prefix: cut at 80 columns they all read alike.
DEAD_NAMES = [
    f"{PKG}.CodeWriter.emitAndIndent(java.lang.String)",
    f"{PKG}.CodeWriter.emitWildcards(com.squareup.javapoet.WildcardTypeName)",
    f"{PKG}.TypeName.withoutAnnotations()",
]
# A name with a space in it used to wrap as well as being cut.
SPACED_NAME = (
    f"{PKG}.TypeVariableName.get(TypeVariable, Map<Element, TypeVariableName>)"
)


def _dead(qn: str, line: int, path: str | None = None) -> DeadCodeRow:
    top_level_class = qn.removeprefix(f"{PKG}.").split(".", 1)[0]
    return DeadCodeRow(
        label="Method",
        name=qn.rsplit(".", 1)[-1],
        qualified_name=qn,
        path=path or f"{MAIN_DIR}/{top_level_class}.java",
        start_line=line,
        end_line=line + 2,
    )


DEAD_ROWS = [
    _dead(qn, line) for line, qn in enumerate([*DEAD_NAMES, SPACED_NAME], start=100)
]
DEAD_PATHS = sorted({row["path"] for row in DEAD_ROWS})


def _member(qn: str, path: str, line: int) -> DuplicateMember:
    return DuplicateMember(
        label="Method",
        qualified_name=qn,
        name=qn.rsplit(".", 1)[-1],
        path=path,
        start_line=line,
        end_line=line + 3,
    )


TEST_PKG = f"{PROJECT}.src.test.java.com.squareup.javapoet"
TEST_DIR = "src/test/java/com/squareup/javapoet"
MEMBERS = [
    _member(
        f"{TEST_PKG}.AnnotationSpecTest.defaultAnnotation",
        f"{TEST_DIR}/AnnotationSpecTest.java",
        41,
    ),
    _member(
        f"{TEST_PKG}.AnnotationSpecTest.defaultAnnotationWithImport",
        f"{TEST_DIR}/AnnotationSpecTest.java",
        88,
    ),
    _member(
        f"{TEST_PKG}.TypeSpecTest.annotationWithFieldsInterface",
        f"{TEST_DIR}/TypeSpecTest.java",
        1203,
    ),
]
GROUPS = [
    DuplicateGroup(kind=cs.KIND_EXACT, similarity=1.0, node_count=40, members=MEMBERS)
]
LOCATIONS = [
    cs.CLI_DUPLICATES_LOCATION.format(
        path=m["path"], start=m["start_line"], end=m["end_line"]
    )
    for m in MEMBERS
]
# Each member's name within the project: all of what #2397's table shows once
# it drops the project prefix, and the part a cut name used to lose.
MEMBER_NAMES = [m["qualified_name"].removeprefix(f"{PROJECT}.") for m in MEMBERS]


def _no_terminal_anywhere(fd: int = 0) -> os.terminal_size:
    raise OSError(fd)


@pytest.fixture(autouse=True)
def _ci_job(monkeypatch: pytest.MonkeyPatch) -> None:
    # As in a CI job: no $COLUMNS and no terminal on any standard stream, so
    # Rich's own fallback (80 columns) is what a report used to get.
    monkeypatch.delenv(cs.ENV_COLUMNS, raising=False)
    monkeypatch.setattr(os, "get_terminal_size", _no_terminal_anywhere)


@pytest.fixture
def app_console(monkeypatch: pytest.MonkeyPatch) -> None:
    # The console the app builds, created after the environment above is set
    # so it cannot keep a width read at import time.
    monkeypatch.setattr(cli.app_context, "console", AppContext().console)


def _on_one_line(value: str, out: str) -> bool:
    return any(value in line for line in out.splitlines())


def _emit_dead_code(output: Path | None, rows: list[DeadCodeRow] = DEAD_ROWS) -> None:
    cli._emit_dead_code(rows, cs.DeadCodeFormat.TABLE, output, PROJECT)


def _emit_duplicates(output: Path | None) -> None:
    cli._emit_duplicates(
        GROUPS, cs.DuplicatesFormat.TABLE, output, PROJECT, analyzed_symbols=3
    )


class _FakeTTY(io.StringIO):
    def isatty(self) -> bool:
        return True


def _terminal(width: int) -> Console:
    # A VT-capable terminal, as #2397's duplicates tests pin it: on a Windows
    # CI runner Rich would otherwise detect a legacy console and change how
    # the table is drawn. No colour, so a line's length is its display width.
    return Console(
        file=_FakeTTY(), width=width, color_system=None, legacy_windows=False
    )


def _terminal_output(console: Console) -> str:
    file = console.file
    assert isinstance(file, _FakeTTY)
    return file.getvalue()


def _column(out: str, index: int) -> str:
    """One table column's body cells, joined in row order."""
    return "".join(
        line.split("│")[index].strip()
        for line in out.splitlines()
        if line.startswith("│")
    )


def _widest(out: str) -> int:
    return max(cell_len(line) for line in out.splitlines())


def _assert_names_and_paths_fold_whole(out: str, rows: list[DeadCodeRow]) -> None:
    names, paths = _column(out, 2), _column(out, 3)
    for row in rows:
        assert row["qualified_name"] in names, row["qualified_name"]
        assert row["path"] in paths, row["path"]


# A route directory such as Next.js's `app/[slug]/` is a path and a module qn
# in square brackets, which Rich would read as a markup tag: `[slug]` vanished
# from the row and `[/slug]` raised before the report was written.
BRACKETED_ROWS = [
    _dead("proj.app.[slug].page.loader", 3, "app/[slug]/page.tsx"),
    _dead("proj.src.[/slug].helpers.tidy", 9, "src/[/slug]/helpers.py"),
]


@pytest.mark.usefixtures("app_console")
def test_file_and_piped_reports_keep_names_whole_and_formats_stable(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Dead-code file and pipe keep long names whole on one line.
    dead_file = tmp_path / "dead.txt"
    _emit_dead_code(dead_file)
    _emit_dead_code(None)
    dead_pipe = capsys.readouterr().out
    for text in (dead_file.read_text(encoding=cs.ENCODING_UTF8), dead_pipe):
        assert ELLIPSIS not in text
        for value in [*DEAD_NAMES, SPACED_NAME, *DEAD_PATHS]:
            assert _on_one_line(value, text), value

    # Duplicates file and pipe keep members and locations whole.
    dups_file = tmp_path / "dups.txt"
    _emit_duplicates(dups_file)
    _emit_duplicates(None)
    dups_pipe = capsys.readouterr().out
    for text in (dups_file.read_text(encoding=cs.ENCODING_UTF8), dups_pipe):
        assert ELLIPSIS not in text
        for value in [*MEMBER_NAMES, *LOCATIONS]:
            assert _on_one_line(value, text), value

    # Bracketed paths/names survive Rich markup in saved reports.
    bracket_file = tmp_path / "bracket.txt"
    _emit_dead_code(bracket_file, BRACKETED_ROWS)
    _assert_names_and_paths_fold_whole(
        bracket_file.read_text(encoding=cs.ENCODING_UTF8), BRACKETED_ROWS
    )

    # A narrow table that already fits at 80 columns is rendered identically.
    narrow_rows = [
        _dead("proj.mod.orphan", 5, "mod.py"),
        _dead("proj.mod.Thing.stale", 20, "mod.py"),
    ]
    narrow_file = tmp_path / "narrow.txt"
    expected = io.StringIO()
    Console(file=expected, width=80).print(
        cli._build_dead_code_table(narrow_rows, "proj")
    )
    cli._emit_dead_code(narrow_rows, cs.DeadCodeFormat.TABLE, narrow_file, "proj")
    assert narrow_file.read_text(encoding=cs.ENCODING_UTF8) == expected.getvalue()

    # Duplicates JSON envelope is unchanged.
    json_file = tmp_path / "dups.json"
    cli._emit_duplicates(GROUPS, cs.DuplicatesFormat.JSON, json_file, PROJECT)
    assert json_file.read_text(encoding=cs.ENCODING_UTF8) == json.dumps(
        {
            cs.KEY_DUPLICATE_GROUPS: GROUPS,
            cs.KEY_SKIPPED_SYMBOLS: 0,
            cs.KEY_TRUNCATED: False,
        },
        indent=2,
    )


def test_terminal_tables_fold_names_bracketed_paths_and_fit_width(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Narrow terminal folds long names without ellipsis.
    narrow = _terminal(60)
    monkeypatch.setattr(cli.app_context, "console", narrow)
    rows = [_dead(qn, 7) for qn in DEAD_NAMES]
    _emit_dead_code(None, rows)
    out = _terminal_output(narrow)
    assert ELLIPSIS not in out
    _assert_names_and_paths_fold_whole(out, rows)

    # Terminal renders bracketed names/paths literally.
    wide = _terminal(120)
    monkeypatch.setattr(cli.app_context, "console", wide)
    _emit_dead_code(None, BRACKETED_ROWS)
    _assert_names_and_paths_fold_whole(_terminal_output(wide), BRACKETED_ROWS)

    # Interactive terminal always keeps its own width.
    for width in (60, 100):
        console = _terminal(width)
        monkeypatch.setattr(cli.app_context, "console", console)
        _emit_dead_code(None)
        _emit_duplicates(None)
        assert _widest(_terminal_output(console)) <= width


def test_explicit_columns_controls_file_and_piped_report_width(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv(cs.ENV_COLUMNS, "70")
    rows = [_dead(qn, 7) for qn in DEAD_NAMES]

    report = tmp_path / "dead.txt"
    _emit_dead_code(report, rows)
    text = report.read_text(encoding=cs.ENCODING_UTF8)
    assert _widest(text) <= 70
    _assert_names_and_paths_fold_whole(text, rows)

    capsys.readouterr()
    monkeypatch.setattr(cli.app_context, "console", AppContext().console)
    _emit_dead_code(None, rows)
    out = capsys.readouterr().out
    assert _widest(Text.from_ansi(out).plain) <= 70
