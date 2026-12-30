"""The scanner's image and threat model name files that exist.

pytest runs nothing when one file on its command line is missing, and the image
build carries on past that, so a test removed with the code it covered left the
image checking nothing (#4295 did that).
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
_SCANNER = _REPO / ".oss-scanner"
_TESTS = _REPO / "codebase_rag" / "tests"
# Paths in the threat model are given from the first of these that holds them.
_ROOTS = (_REPO, _REPO / "codebase_rag", _REPO / "rust" / "cgr_graph_rs")


def _named(file: str, pattern: str) -> list[str]:
    names = re.findall(pattern, (_SCANNER / file).read_text(encoding="utf-8"))
    assert names, f"{file} names nothing that matches {pattern}"
    return sorted(set(names))


@pytest.mark.parametrize("file", ["Dockerfile", "threat_model.md"])
def test_every_test_file_named_exists(file: str) -> None:
    named = _named(file, r"\btest_[\w*]+\.py\b")
    assert [name for name in named if not any(_TESTS.glob(name))] == []


def test_every_path_in_the_threat_model_exists() -> None:
    top = "|".join(
        ("codebase_rag", "parsers", "scripts", "rust", "src", "fuzz", "docs", "evals")
    )
    named = _named("threat_model.md", rf"`((?:{top})/[^`\s]*)`")
    missing = [
        name for name in named if not any((root / name).exists() for root in _ROOTS)
    ]
    assert missing == []
