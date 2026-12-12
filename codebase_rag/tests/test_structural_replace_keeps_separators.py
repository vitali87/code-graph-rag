"""Issue #2669: a `$$$NAME` capture is rewritten as its source text.

`_interpolate` joined the captured nodes' texts with "", dropping whatever
the source had between them. Statements lost their newline, so a JavaScript
body without semicolons became `...i.price)return ...` (a SyntaxError) even
when the rewrite equalled the pattern, and every argument list lost the
space after each comma. A capture is now the source from its first node to
its last, as the ast-grep CLI takes it; the template's own text around it is
still the template's.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("ast_grep_py")

from ast_grep_py import SgRoot  # noqa: E402

from codebase_rag.tools.ast_grep_service import AstGrepService  # noqa: E402

UTIL_JS = """function total(items) {
  const prices = items.map((i) => i.price)
  return prices.reduce((a, b) => a + b, 0)
}
"""
UTIL_JS_REWRITTEN = """function total(items) { const prices = items.map((i) => i.price)
  return prices.reduce((a, b) => a + b, 0) }
"""

FETCH_PY = """resp = fetch(
    "https://example.com",
    timeout=5,
)
"""


def _replace(root: Path, pattern: str, rewrite: str, language: str) -> int:
    changes = AstGrepService(str(root)).replace(
        pattern, rewrite, language, dry_run=False
    )
    return len(changes)


def _parses(text: str, language: str) -> bool:
    return SgRoot(text, language).root().find(kind="ERROR") is None


def _case_dir(tmp_path: Path, slug: str, filename: str, text: str) -> tuple[Path, Path]:
    root = tmp_path / slug
    root.mkdir()
    target = root / filename
    target.write_text(text, encoding="utf-8")
    return root, target


def test_variadic_captures_preserve_separators_and_parse(tmp_path: Path) -> None:
    # JS body without semicolons keeps newline on identity and export rewrites.
    r1, f1 = _case_dir(tmp_path, "js_id", "util.js", UTIL_JS)
    _replace(
        r1, "function $F($$$P) { $$$B }", "function $F($$$P) { $$$B }", "javascript"
    )
    res1 = f1.read_text(encoding="utf-8")
    assert res1 == UTIL_JS_REWRITTEN
    assert _parses(res1, "javascript")

    r2, f2 = _case_dir(tmp_path, "js_exp", "util.js", UTIL_JS)
    _replace(
        r2,
        "function $F($$$P) { $$$B }",
        "export function $F($$$P) { $$$B }",
        "javascript",
    )
    res2 = f2.read_text(encoding="utf-8")
    assert res2 == f"export {UTIL_JS_REWRITTEN}"
    assert _parses(res2, "javascript")

    # Identity rewrites equal to source around captures change nothing.
    for slug, name, text, pattern, lang in (
        (
            "noop_py",
            "enc.py",
            'want_bytes(string, encoding="ascii", errors="ignore")\n',
            "want_bytes($$$A)",
            "python",
        ),
        (
            "noop_js",
            "add.js",
            "function add(a, b) { return a + b; }\n",
            "function $F($$$P) { $$$B }",
            "javascript",
        ),
    ):
        root, target = _case_dir(tmp_path, slug, name, text)
        assert _replace(root, pattern, pattern, lang) == 0
        assert target.read_text(encoding="utf-8") == text

    # Arguments, multi-line calls, and post-non-ASCII captures keep separators.
    r3, f3 = _case_dir(
        tmp_path,
        "py_args",
        "enc.py",
        'want_bytes(string, encoding="ascii", errors="ignore")\n',
    )
    _replace(r3, "want_bytes($$$A)", "to_bytes($$$A)", "python")
    assert (
        f3.read_text(encoding="utf-8")
        == 'to_bytes(string, encoding="ascii", errors="ignore")\n'
    )

    r4, f4 = _case_dir(tmp_path, "py_ml", "fetch.py", FETCH_PY)
    _replace(r4, "fetch($$$A)", "http_get($$$A)", "python")
    res4 = f4.read_text(encoding="utf-8")
    assert res4 == 'resp = http_get("https://example.com",\n    timeout=5,)\n'
    assert _parses(res4, "python")

    r5, f5 = _case_dir(
        tmp_path,
        "py_utf8",
        "enc.py",
        'label = "日本語"\nwant_bytes(label, errors="ignore")\n',
    )
    _replace(r5, "want_bytes($$$A)", "to_bytes($$$A)", "python")
    assert (
        f5.read_text(encoding="utf-8")
        == 'label = "日本語"\nto_bytes(label, errors="ignore")\n'
    )


def test_empty_single_unknown_and_one_arg_captures(tmp_path: Path) -> None:
    cases = [
        ("empty", "ping()\n", "ping($$$A)", "pong($$$A)", "pong()\n"),
        ("single", "print(x + 1)\n", "print($A)", "log($A)", "log(x + 1)\n"),
        ("unknown", "print(x)\n", "print($$$A)", "log($$$A, $NOPE)", "log(x, $NOPE)\n"),
        (
            "one_arg",
            "want_bytes(value)\n",
            "want_bytes($$$A)",
            "to_bytes($$$A)",
            "to_bytes(value)\n",
        ),
    ]
    for slug, src, pattern, rewrite, expected in cases:
        root, target = _case_dir(tmp_path, slug, "a.py", src)
        _replace(root, pattern, rewrite, "python")
        assert target.read_text(encoding="utf-8") == expected
