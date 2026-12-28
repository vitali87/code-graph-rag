"""A boolean cell must survive the terminal it is printed to.

Issue #1914, the same class as #1910 on a different path. Rich substitutes
ASCII box characters when a stream's encoding cannot represent them, but it
does not touch CELL TEXT: a glyph written into a cell reaches the terminal's
codec unchanged, so the first query returning a boolean column raised
``UnicodeEncodeError`` on a CP950 Windows terminal instead of printing.

The negative control is the point of the rendering test: it renders the same
table with the raw glyph and requires it to RAISE, so a green result means
the fallback carried it rather than the harness never meeting the codec.
"""

from __future__ import annotations

import io

import pytest
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from codebase_rag import constants as cs
from codebase_rag.console_marks import status_mark

_UNSUPPORTING = "cp950"


def _console(encoding: str) -> Console:
    return Console(file=io.TextIOWrapper(io.BytesIO(), encoding=encoding), width=40)


class _NoEncoding(io.StringIO):
    encoding = None  # type: ignore[assignment]


_SPLITS_THE_PAIR = "shift_jis_2004"


def test_status_mark_encoding_fallback_and_split_codecs() -> None:
    # Literal values pinned against accidental constant shadowing.
    assert (cs.HEALTH_MARK_PASS, cs.HEALTH_MARK_FAIL) == ("\u2713", "\u2717")
    assert (cs.HEALTH_MARK_PASS_ASCII, cs.HEALTH_MARK_FAIL_ASCII) == ("PASS", "FAIL")

    # Supporting codecs keep glyphs.
    for encoding in ("utf-8", "cp65001"):
        assert status_mark(True, encoding) == cs.HEALTH_MARK_PASS
        assert status_mark(False, encoding) == cs.HEALTH_MARK_FAIL

    # Unsupporting or unknown codecs fall back to ASCII.
    for encoding in (_UNSUPPORTING, "ascii", "latin-1"):
        assert status_mark(True, encoding) == cs.HEALTH_MARK_PASS_ASCII
        assert status_mark(False, encoding) == cs.HEALTH_MARK_FAIL_ASCII
    assert status_mark(True, "not-a-real-codec") == cs.HEALTH_MARK_PASS_ASCII

    # Capture streams normalize to utf-8; explicit None keeps glyphs.
    for stream in (io.StringIO(), _NoEncoding()):
        console = Console(file=stream)
        assert console.encoding == "utf-8"
        assert status_mark(True, console.encoding) == cs.HEALTH_MARK_PASS
    assert status_mark(True, None) == cs.HEALTH_MARK_PASS

    # Split codec carries U+2713 but not U+2717 -> both marks fall back to ASCII.
    cs.HEALTH_MARK_PASS.encode(_SPLITS_THE_PAIR)
    with pytest.raises(UnicodeEncodeError):
        cs.HEALTH_MARK_FAIL.encode(_SPLITS_THE_PAIR)
    assert status_mark(True, _SPLITS_THE_PAIR) == cs.HEALTH_MARK_PASS_ASCII
    assert status_mark(False, _SPLITS_THE_PAIR) == cs.HEALTH_MARK_FAIL_ASCII


_PANEL_TITLE = "Query Results"


def _render(cell_for: object) -> str:
    """The query result table's shape, rendered to a CP950 stream."""
    console = _console(_UNSUPPORTING)
    table = Table(show_header=True, header_style="bold magenta")
    table.add_column("qualified_name")
    table.add_column("is_public")
    for name, flag in (("proj.a", True), ("proj.b", False)):
        table.add_row(name, cell_for(flag, console.encoding))  # type: ignore[operator]
    console.print(Panel(table, title=_PANEL_TITLE, expand=False))
    console.file.flush()
    return console.file.buffer.getvalue().decode(_UNSUPPORTING)  # type: ignore[attr-defined]


def test_result_table_cp950_negative_control_and_fallback_render() -> None:
    with pytest.raises(UnicodeEncodeError):
        _render(lambda flag, _enc: cs.HEALTH_MARK_PASS if flag else cs.HEALTH_MARK_FAIL)

    rendered = _render(status_mark)
    assert cs.HEALTH_MARK_PASS_ASCII in rendered
    assert cs.HEALTH_MARK_FAIL_ASCII in rendered
