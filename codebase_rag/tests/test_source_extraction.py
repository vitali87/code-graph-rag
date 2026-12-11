from __future__ import annotations

from pathlib import Path

from codebase_rag.utils.source_extraction import (
    extract_source_lines,
    extract_source_with_fallback,
    validate_source_location,
)


def test_extract_source_lines_ranges_blank_lines_and_bounds(tmp_path: Path) -> None:
    p = tmp_path / "test.py"
    p.write_bytes(b"line1\nline2\nline3\nline4\n")
    assert extract_source_lines(p, 2, 2) == "line2"
    assert extract_source_lines(p, 2, 3) == "line2\nline3"
    assert extract_source_lines(p, 1, 4) == "line1\nline2\nline3\nline4"
    assert extract_source_lines(p, 1, 10) == "line1\nline2\nline3\nline4"

    # Invalid bounds & missing/empty files return None.
    assert extract_source_lines(tmp_path / "missing.py", 1, 1) is None
    for start, end in ((0, 1), (-1, 1), (1, 0), (3, 2), (10, 11)):
        assert extract_source_lines(p, start, end) is None, (start, end)
    empty = tmp_path / "empty.py"
    empty.write_bytes(b"")
    assert extract_source_lines(empty, 1, 1) is None

    # Whitespace stripping, indentation, and blank line preservation.
    ws = tmp_path / "ws.py"
    ws.write_bytes(b"  code  \n  more  \n")
    assert extract_source_lines(ws, 1, 2) == "code  \n  more"

    ind = tmp_path / "ind.py"
    ind.write_bytes(
        b"def func1():\n    x = 1\n\n    y = 2\n\ndef func2():\n    return 42\n"
    )
    assert extract_source_lines(ind, 1, 4) == "def func1():\n    x = 1\n\n    y = 2"
    assert extract_source_lines(ind, 6, 100) == "def func2():\n    return 42"

    blanks = tmp_path / "blanks.py"
    blanks.write_bytes(b"a\n\n\n\nb\n\n\n\nc\n")
    assert extract_source_lines(blanks, 5, 5) == "b"


def test_extract_source_with_fallback_ast_and_errors(tmp_path: Path) -> None:
    p = tmp_path / "test.py"
    p.write_bytes(b"line1\nline2\n")

    assert extract_source_with_fallback(p, 1, 2) == "line1\nline2"
    assert (
        extract_source_with_fallback(
            p,
            1,
            2,
            qualified_name="my.func",
            ast_extractor=lambda name, _: f"AST:{name}",
        )
        == "AST:my.func"
    )
    assert (
        extract_source_with_fallback(
            p, 1, 2, qualified_name="my.func", ast_extractor=lambda _n, _p: None
        )
        == "line1\nline2"
    )

    def _boom(_n: str, _p: Path) -> str:
        raise RuntimeError("AST failed")

    assert (
        extract_source_with_fallback(
            p, 1, 2, qualified_name="my.func", ast_extractor=_boom
        )
        == "line1\nline2"
    )

    called = False

    def _track(_n: str, _p: Path) -> str:
        nonlocal called
        called = True
        return "AST"

    assert (
        extract_source_with_fallback(p, 1, 2, qualified_name=None, ast_extractor=_track)
        == "line1\nline2"
    )
    assert not called
    assert (
        extract_source_with_fallback(
            p, 1, 2, qualified_name="my.func", ast_extractor=None
        )
        == "line1\nline2"
    )


def test_validate_source_location_valid_and_invalid() -> None:
    assert validate_source_location("/path/to/file.py", 1, 10) == (
        True,
        Path("/path/to/file.py"),
    )
    assert validate_source_location("relative/path.py", 1, 10) == (
        True,
        Path("relative/path.py"),
    )
    valid_win, win_path = validate_source_location("C:\\Users\\test\\file.py", 1, 10)
    assert valid_win is True
    assert win_path is not None

    invalid_cases = [
        ("/path/to/file.py", 0, 10),
        ("/path/to/file.py", 1, 0),
        ("/path/to/file.py", -1, 10),
        ("/path/to/file.py", 1, -10),
        ("/path/to/file.py", 10, 1),
        (None, 1, 10),
        ("/path/to/file.py", None, 10),
        ("/path/to/file.py", 1, None),
        (None, None, None),
        ("", 1, 10),
    ]
    for fp, start, end in invalid_cases:
        assert validate_source_location(fp, start, end) == (False, None), (
            fp,
            start,
            end,
        )
