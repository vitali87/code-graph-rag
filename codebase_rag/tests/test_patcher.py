# Concrete-syntax-preserving patchers (issue #1529): a rename touches only
# the identifier occurrences, a batch of edits to one file applies correctly
# in any order, and the result is re-parsed (and format-checked where a
# canonical formatter exists).
from __future__ import annotations

import difflib
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag.editing import (
    Patcher,
    PatcherError,
    SpanEdit,
    apply_span_edits,
    byte_to_line_col,
    formatter_check,
    line_col_to_byte,
)
from codebase_rag.parser_loader import load_parsers

PY_SRC = (
    "# leading comment  \n"
    "def helper(a,   b,):   # odd spacing, trailing comma\n"
    "\tresult = helper(a, b)  # recursive, tab-indented\n"
    "\treturn result\n"
    "\n"
    "\n"
    "x = {'helper': helper,\n"
    "     'other': 1,   }\n"
)


def _write(root: Path, rel: str, text: str) -> Path:
    # Bytes, not text: the patcher's promise is byte-exactness, and a text
    # write would turn every "\n" into "\r\n" on Windows.
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))
    return path


def _changed_lines(before: str, after: str) -> list[str]:
    return [
        line
        for line in difflib.unified_diff(
            before.splitlines(keepends=True), after.splitlines(keepends=True), n=0
        )
        if line.startswith(("+", "-")) and not line.startswith(("+++", "---"))
    ]


def _grammar(name: str) -> None:
    parsers, _ = load_parsers()
    if name not in {str(lang) for lang in parsers}:
        pytest.skip(f"{name} parser not available")


# --- offsets ------------------------------------------------------------------


def test_offsets_and_span_edits() -> None:
    src = b"ab\ncd\xc3\xa9f\n\nlast"
    for offset in range(len(src) + 1):
        line, col = byte_to_line_col(src, offset)
        assert line_col_to_byte(src, line, col) == offset
    assert line_col_to_byte(src, 1, 0) == 0
    assert line_col_to_byte(src, 4, 4) == len(src)
    for args in ((0, 0), (2, 99), (9, 0)):
        with pytest.raises(PatcherError):
            line_col_to_byte(src, *args)
    with pytest.raises(PatcherError):
        byte_to_line_col(src, len(src) + 1)

    ordered_src = b"aaa bbb ccc ddd"
    edits = [
        SpanEdit(8, 11, b"C"),
        SpanEdit(0, 3, b"AAAA"),
        SpanEdit(12, 15, b"D"),
        SpanEdit(4, 7, b"B"),
    ]
    for seq in (edits, list(reversed(edits)), sorted(edits, key=lambda e: e.text)):
        assert apply_span_edits(ordered_src, seq) == b"AAAA B C D"

    digits = b"0123456789"
    _arg_1 = [SpanEdit(0, 5, b"x"), SpanEdit(4, 6, b"y")]
    with pytest.raises(PatcherError, match="overlaps"):
        apply_span_edits(digits, _arg_1)
    _arg_1 = [SpanEdit(0, 11, b"x")]
    with pytest.raises(PatcherError, match="outside"):
        apply_span_edits(digits, _arg_1)
    _arg_1 = [SpanEdit(5, 2, b"x")]
    with pytest.raises(PatcherError, match="outside"):
        apply_span_edits(digits, _arg_1)
    assert (
        apply_span_edits(digits, [SpanEdit(0, 5, b"a"), SpanEdit(5, 10, b"b")]) == b"ab"
    )
    assert (
        apply_span_edits(digits, [SpanEdit(5, 5, b"-"), SpanEdit(0, 5, b"a")])
        == b"a-56789"
    )


def test_python_rename_validation_mixed_edits_and_overlay(tmp_path: Path) -> None:
    _grammar("python")
    _write(tmp_path, "mod.py", PY_SRC)
    patcher = Patcher(tmp_path)
    patcher.replace_identifier_at("mod.py", 2, 4, "helper", "assist")
    patcher.replace_identifier_at("mod.py", 3, 10, "helper", "assist")
    patcher.replace_identifier_at("mod.py", 7, 15, "helper", "assist")
    (result,) = patcher.apply().values()
    after = result.content.decode()
    assert result.parses is True
    assert result.edits == 3
    changed = _changed_lines(PY_SRC, after)
    assert len(changed) == 6
    assert all("helper" in line for line in changed if line.startswith("-"))
    assert all("assist" in line for line in changed if line.startswith("+"))
    assert after.replace("assist", "helper") == PY_SRC
    assert "'helper': assist" in after

    bad = Patcher(tmp_path)
    with pytest.raises(PatcherError, match="not the identifier"):
        bad.replace_identifier_at("mod.py", 2, 0, "helper", "x")
    with pytest.raises(PatcherError, match="not a whole identifier"):
        bad.replace_identifier_at("mod.py", 2, 4, "help", "x")
    with pytest.raises(PatcherError, match="not a whole identifier"):
        bad.replace_identifier_at("mod.py", 7, 6, "helper", "x")
    with pytest.raises(PatcherError, match="outside"):
        bad.replace_span("../x.py", (0, 0), "")
    with pytest.raises(PatcherError, match="No such file"):
        bad.replace_span("missing.py", (0, 0), "")
    assert bad.pending == {}

    src = "def f(a, b):\n    return a + b\n"
    _write(tmp_path, "m.py", src)
    mix = Patcher(tmp_path)
    mix.replace_span("m.py", (src.index("a + b"), src.index("a + b") + 5), "a - b")
    mix.replace_identifier_at("m.py", 1, 4, "f", "g")
    (mixed,) = mix.apply().values()
    assert mixed.content == b"def g(a, b):\n    return a - b\n"
    assert mixed.parses is True
    assert mixed.message == cs.PATCH_OK.format(path="m.py", count=2)

    _write(tmp_path, "ov.py", "old = 1\n")
    chained = Patcher(tmp_path, overlay={"ov.py": b"new = 1\n"})
    chained.replace_identifier_at("ov.py", 1, 0, "new", "newer")
    assert next(iter(chained.apply().values())).content == b"newer = 1\n"


def test_staging_parse_failure_and_unverified_reporting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _grammar("python")

    class Stub:
        def __init__(self) -> None:
            self.staged: dict[str, bytes] = {}

        def stage(self, rel_path: str | Path, content: str | bytes | None) -> None:
            assert isinstance(content, bytes)
            self.staged[str(rel_path)] = content

    # Parse failure is not staged.
    _write(tmp_path, "bad.py", "def f():\n    return 1\n")
    p_bad = Patcher(tmp_path)
    p_bad.replace_span("bad.py", (0, 3), "de")
    stub_bad = Stub()
    res_bad = p_bad.stage_into(stub_bad)
    assert res_bad["bad.py"].parses is False
    assert res_bad["bad.py"].message == cs.PATCH_PARSE_FAILED.format(path="bad.py")
    assert stub_bad.staged == {}

    # Valid multi-file edits stage and verified patch reports PATCH_OK.
    _write(tmp_path, "a.py", "x = 1\n")
    _write(tmp_path, "b.py", "y = 2\n")
    p_ok = Patcher(tmp_path)
    p_ok.replace_identifier_at("a.py", 1, 0, "x", "xx")
    p_ok.replace_identifier_at("b.py", 1, 0, "y", "yy")
    stub_ok = Stub()
    res_ok = p_ok.stage_into(stub_ok)
    assert set(res_ok) == {"a.py", "b.py"}
    assert res_ok["a.py"].parses is True
    assert res_ok["a.py"].message == cs.PATCH_OK.format(path="a.py", count=1)
    assert stub_ok.staged == {"a.py": b"xx = 1\n", "b.py": b"yy = 2\n"}

    # Generic fallback (.txt) is staged but reported unverified.
    _write(tmp_path, "notes.txt", "alpha beta\n")
    p_txt = Patcher(tmp_path)
    p_txt.replace_identifier_at("notes.txt", 1, 6, "beta", "gamma")
    stub_txt = Stub()
    r_txt = p_txt.stage_into(stub_txt)["notes.txt"]
    assert r_txt.parses is None
    assert r_txt.formatter is None
    assert stub_txt.staged == {"notes.txt": b"alpha gamma\n"}
    assert r_txt.message == cs.PATCH_UNVERIFIED.format(path="notes.txt", count=1)

    # Supported language with missing grammar is staged and reported unverified.
    _write(tmp_path, "m.rs", "fn helper() -> i32 { 1 }\n")
    p_rs = Patcher(tmp_path, parsers={})
    p_rs.replace_identifier_at("m.rs", 1, 3, "helper", "assist")
    stub_rs = Stub()
    r_rs = p_rs.stage_into(stub_rs)["m.rs"]
    assert r_rs.parses is None
    assert stub_rs.staged == {"m.rs": b"fn assist() -> i32 { 1 }\n"}
    assert cs.PATCH_UNVERIFIED_FRAGMENT in r_rs.message
    assert r_rs.message != cs.PATCH_OK.format(path="m.rs", count=1)

    # Unverified + format drift reports both conditions.
    monkeypatch.setattr(
        "codebase_rag.editing.patcher.formatter_check",
        lambda _language, _content, _suffix: (cs.PATCH_RUSTFMT, False),
    )
    p_drift = Patcher(tmp_path, parsers={})
    p_drift.replace_identifier_at("m.rs", 1, 3, "helper", "assist")
    (r_drift,) = p_drift.apply().values()
    assert r_drift.parses is None
    assert r_drift.formatted is False
    assert r_drift.message == cs.PATCH_UNVERIFIED_DRIFT.format(
        path="m.rs", count=1, tool=cs.PATCH_RUSTFMT
    )


TS_SRC = (
    "export function helper(a: number, /* c */ b: number,): number {\n"
    "  return helper(a, b) + 1; // recursion\n"
    "}\n"
    "const obj = { helper, other: 2, };\n"
)
JAVA_SRC = "class A {\n    int helper(int a,  int b) { return helper(a, b); } // r\n}\n"
GO_SRC = "package main\n\nfunc helper(a, b int) int { return helper(a, b) }\n"
RUST_SRC = "fn helper(a: u32) -> u32 {\n    helper(a) // r\n}\n"

_PROBE_FLAGS = {
    cs.PATCH_GOFMT: cs.PATCH_GOFMT_PROBE_FLAG,
    cs.PATCH_RUSTFMT: cs.PATCH_VERSION_FLAG,
}


@lru_cache(maxsize=8)
def _runnable_formatter(binary: str) -> bool:
    found = shutil.which(binary)
    if found is None:
        return False
    try:
        probe = subprocess.run(
            [found, _PROBE_FLAGS.get(binary, cs.PATCH_VERSION_FLAG)],
            capture_output=True,
            text=True,
            encoding=cs.ENCODING_UTF8,
            check=False,
            timeout=30,
        )
    except (subprocess.TimeoutExpired, OSError):
        return False
    return probe.returncode == 0


def test_other_languages_rename_preserves_syntax_and_checks_formatters(
    tmp_path: Path,
) -> None:
    parsers, _ = load_parsers()
    avail = {str(lang) for lang in parsers}

    if "typescript" in avail:
        _write(tmp_path, "m.ts", TS_SRC)
        p = Patcher(tmp_path)
        for line, col in ((1, 16), (2, 9), (4, 14)):
            p.replace_identifier_at("m.ts", line, col, "helper", "assist")
        (res,) = p.apply().values()
        assert res.parses is True
        assert res.content.count(b"assist") == 3
        assert res.content.decode() == TS_SRC.replace("helper", "assist").replace(
            "{ assist,", "{ helper: assist,"
        )

    if "java" in avail:
        _write(tmp_path, "A.java", JAVA_SRC)
        p = Patcher(tmp_path)
        for line, col in ((2, 8), (2, 39)):
            p.replace_identifier_at("A.java", line, col, "helper", "assist")
        (res,) = p.apply().values()
        assert res.parses is True
        assert res.content.decode().replace("assist", "helper") == JAVA_SRC

    for lang, fname, src, coords, tool in (
        ("go", "m.go", GO_SRC, ((3, 5), (3, 35)), cs.PATCH_GOFMT),
        ("rust", "m.rs", RUST_SRC, ((1, 3), (2, 4)), cs.PATCH_RUSTFMT),
    ):
        if lang not in avail:
            continue
        _write(tmp_path, fname, src)
        p = Patcher(tmp_path)
        for line, col in coords:
            p.replace_identifier_at(fname, line, col, "helper", "assist")
        (res,) = p.apply().values()
        assert res.parses is True
        assert res.formatter == tool
        assert res.content.decode().replace("assist", "helper") == src
        assert res.formatted is (True if _runnable_formatter(tool) else None)


def test_formatter_drift_and_missing_tool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if _runnable_formatter(cs.PATCH_GOFMT):
        parsers, _ = load_parsers()
        if "go" in {str(lang) for lang in parsers}:
            _write(tmp_path, "m.go", GO_SRC)
            patcher = Patcher(tmp_path)
            patcher.replace_span(
                "m.go", (GO_SRC.index("func "), GO_SRC.index("func ") + 5), "func  "
            )
            (result,) = patcher.apply().values()
            assert result.parses is True
            assert result.formatted is False
            assert result.message == cs.PATCH_FORMAT_DRIFT.format(
                path="m.go", tool=cs.PATCH_GOFMT
            )
            assert b"func  helper" in result.content

    monkeypatch.setattr(shutil, "which", lambda _name: None)
    assert formatter_check(cs.SupportedLanguage.GO, b"package main\n", ".go") == (
        cs.PATCH_GOFMT,
        None,
    )
    assert formatter_check(cs.SupportedLanguage.PYTHON, b"x = 1\n", ".py") == (
        None,
        None,
    )
