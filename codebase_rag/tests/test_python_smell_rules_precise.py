"""Issue #2693: the Python `broad_except` and mutable-default smells match the
code they name.

`broad_except` ran an unanchored `except\\s+Exception` regex over the whole
`except_clause`, body included, so a specific handler whose body held a
nested `except Exception` was flagged too, and so was `except
ExceptionGroup`. The mutable-default rules matched only `default_parameter`,
and an annotated default (`items: list = []`) is a `typed_default_parameter`.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("ast_grep_py")

from codebase_rag import constants as cs  # noqa: E402
from codebase_rag.tests.test_ast_grep_analyzer import _fire  # noqa: E402

NESTED = """def load(path):
    try:
        return open(path).read()
    except FileNotFoundError:
        try:
            return fallback()
        except Exception:
            return ""
"""


def _hits(tmp_path: Path, rule: str, src: str) -> list[int]:
    return sorted(
        int(p[cs.KEY_START_LINE])
        for p in _fire(tmp_path, "probe.py", src)
        if p[cs.KEY_NAME] == rule
    )


def _handler(clause: str) -> str:
    return f"try:\n    run()\n{clause}\n    pass\n"


def test_broad_except_nested_and_non_broad_handlers(tmp_path: Path) -> None:
    d0 = tmp_path / "nested"
    d0.mkdir()
    assert _hits(d0, "broad_except", NESTED) == [7]

    non_broad = (
        "except ExceptionGroup:",
        "except ExceptionalCaseError as err:",
        "except ValueError:  # never use except Exception here",
    )
    for idx, clause in enumerate(non_broad):
        d = tmp_path / f"non_broad_{idx}"
        d.mkdir()
        assert _hits(d, "broad_except", _handler(clause)) == [], clause


def test_broad_and_bare_except_positive_cases(tmp_path: Path) -> None:
    broad_clauses = (
        "except (ValueError, Exception):",
        "except (ValueError, Exception) as e:",
        "except Exception:",
        "except Exception as e:",
    )
    for idx, clause in enumerate(broad_clauses):
        d = tmp_path / f"broad_{idx}"
        d.mkdir()
        assert _hits(d, "broad_except", _handler(clause)) == [3], clause

    d_bare = tmp_path / "bare"
    d_bare.mkdir()
    bare_src = _handler("except:")
    assert _hits(d_bare, "bare_except", bare_src) == [3]
    assert _hits(d_bare, "broad_except", bare_src) == []


def test_mutable_default_smells_typed_and_untyped(tmp_path: Path) -> None:
    cases = (
        ("mutable_default_list", "items: list = []"),
        ("mutable_default_list", "items: list[int] = [1]"),
        ("mutable_default_dict", "opts: dict = {}"),
        ("mutable_default_dict", "opts: dict[str, int] = {'a': 1}"),
        ("mutable_default_list", "items=[]"),
        ("mutable_default_dict", "opts={}"),
    )
    for idx, (rule, param) in enumerate(cases):
        d = tmp_path / f"mut_{idx}"
        d.mkdir()
        assert _hits(d, rule, f"def f({param}):\n    return 1\n") == [1], param


def test_an_immutable_typed_default_is_no_smell(tmp_path: Path) -> None:
    for idx, param in enumerate(
        ("items: list | None = None", "names: tuple = ()", "label: str = '[]'")
    ):
        d = tmp_path / f"imm_{idx}"
        d.mkdir()
        src = f"def f({param}):\n    return 1\n"
        assert _hits(d, "mutable_default_list", src) == [], param
        assert _hits(d, "mutable_default_dict", src) == [], param
