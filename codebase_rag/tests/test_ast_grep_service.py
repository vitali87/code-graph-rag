# Unit tests for the ast-grep structural search/replace service (#415).
# No database or LLM: they drive AstGrepService directly over tmp files and
# assert match locations, language filtering, unsupported-language skipping,
# dry-run safety, and metavariable interpolation on rewrite.


from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

from codebase_rag.tools import ast_grep_service
from codebase_rag.tools.ast_grep_service import AstGrepService


def _link_folder(link: Path, target: Path) -> None:
    if sys.platform == "win32":
        import _winapi

        _winapi.CreateJunction(str(target), str(link))
    else:
        link.symlink_to(target, target_is_directory=True)


def test_search_finds_pattern_with_1_based_line(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("def f():\n    print(x)\n    print(y)\n")
    svc = AstGrepService(str(tmp_path))
    matches = svc.search("print($A)")
    assert len(matches) == 2
    assert matches[0]["file"] == "a.py"
    # line is reported 1-based (editor convention), so the first print is 2.
    assert matches[0]["line"] == 2
    assert matches[0]["text"] == "print(x)"


def test_search_language_filter_restricts_to_one_language(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("print(1)\n")
    (tmp_path / "b.js").write_text("print(1)\n")
    svc = AstGrepService(str(tmp_path))
    py_only = svc.search("print($A)", language="python")
    assert {m["file"] for m in py_only} == {"a.py"}


def test_replace_dry_run_produces_diff_without_writing(tmp_path: Path) -> None:
    target = tmp_path / "a.py"
    target.write_text("print(x)\n")
    svc = AstGrepService(str(tmp_path))
    changes = svc.replace("print($A)", "log($A)", dry_run=True)
    assert changes
    assert changes[0]["applied"] is False
    assert "log(x)" in changes[0]["diff"]
    # file left untouched in dry-run.
    assert target.read_text() == "print(x)\n"


def test_replace_applies_and_interpolates_single_metavar(tmp_path: Path) -> None:
    target = tmp_path / "a.py"
    target.write_text("print(x)\nprint(y)\n")
    svc = AstGrepService(str(tmp_path))
    changes = svc.replace("print($A)", "log($A)", dry_run=False)
    assert changes[0]["applied"] is True
    txt = target.read_text()
    assert "log(x)" in txt
    assert "log(y)" in txt
    assert "print(" not in txt


def test_search_honors_cgrignore_excludes(tmp_path: Path) -> None:
    # the tool advertises the same ignore scope as graph ingestion, so a
    # .cgrignore exclude (not a built-in ignore dir) must be respected.
    (tmp_path / "a.py").write_text("print(1)\n")
    excluded = tmp_path / "custom_excluded"
    excluded.mkdir()
    (excluded / "b.py").write_text("print(2)\n")
    (tmp_path / ".cgrignore").write_text("custom_excluded/\n")
    svc = AstGrepService(str(tmp_path))
    files = {m["file"] for m in svc.search("print($A)")}
    assert "a.py" in files
    assert "custom_excluded/b.py" not in files


def test_invalid_pattern_raises_value_error(tmp_path: Path) -> None:
    # an empty / matcher-less pattern makes ast-grep raise RuntimeError; the
    # service must convert that to a ValueError the tool layer reports, not
    # let it crash the turn.
    (tmp_path / "a.py").write_text("print(x)\n")
    svc = AstGrepService(str(tmp_path))
    with pytest.raises(ValueError):
        svc.search("")
    with pytest.raises(ValueError):
        svc.replace("", "log($A)", dry_run=True)


def test_replace_follows_no_link_put_on_a_folder_after_the_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "repo"
    (root / "pkg").mkdir(parents=True)
    (root / "pkg" / "a.py").write_bytes(b"print(1)\n")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "a.py").write_bytes(b"print(1)\n")
    verify = ast_grep_service._verify_planned_unchanged
    checks: list[int] = []

    def verified_then_swapped(*args: Any) -> None:
        verify(*args)
        checks.append(1)
        if len(checks) == 2:
            (root / "pkg").rename(root / "moved")
            _link_folder(root / "pkg", outside)

    monkeypatch.setattr(
        ast_grep_service, "_verify_planned_unchanged", verified_then_swapped
    )
    service = AstGrepService(str(root))

    with pytest.raises(OSError):
        service.replace("print($A)", "log($A)", dry_run=False)

    assert len(checks) == 2
    assert [path.name for path in outside.iterdir()] == ["a.py"]
    assert (outside / "a.py").read_bytes() == b"print(1)\n"
    assert (root / "moved" / "a.py").read_bytes() == b"print(1)\n"


def test_replace_keeps_a_file_beside_the_replaced_one(tmp_path: Path) -> None:
    # Not part of the plan, so no name cgr picks for its own use may take it.
    (tmp_path / "a.py").write_bytes(b"print(1)\n")
    (tmp_path / "a.py.tmp").write_bytes(b"mine\n")

    AstGrepService(str(tmp_path)).replace("print($A)", "log($A)", dry_run=False)

    assert {path.name: path.read_bytes() for path in tmp_path.glob("a.py*")} == {
        "a.py": b"log(1)\n",
        "a.py.tmp": b"mine\n",
    }
