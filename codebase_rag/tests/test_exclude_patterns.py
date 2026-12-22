from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

from codebase_rag import constants as cs
from codebase_rag.ignore_setup import (
    _get_grouping_key,
    _group_paths_by_pattern,
    detect_excludable_directories,
    prompt_for_unignored_directories,
)
from codebase_rag.utils.path_utils import should_skip_path


def test_detect_excludable_directories(tmp_path: Path) -> None:
    assert {"site-packages", "venv", ".venv"} <= cs.IGNORE_PATTERNS
    assert detect_excludable_directories(tmp_path) == set()

    (tmp_path / "src").mkdir()
    assert detect_excludable_directories(tmp_path) == set()

    # Stops at first matching pattern, ignores files, detects nested & multiple matches.
    (tmp_path / ".git").touch()  # file, not dir
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "site-packages").mkdir()
    (tmp_path / ".venv" / "lib" / "site-packages" / "vendor").mkdir(parents=True)
    (tmp_path / "notebook-venv" / "lib" / "python3.12" / "site-packages").mkdir(
        parents=True
    )
    (tmp_path / "sub1" / ".git").mkdir(parents=True)
    (tmp_path / "sub2" / ".git").mkdir(parents=True)

    detected = detect_excludable_directories(tmp_path)
    assert {
        "node_modules",
        "site-packages",
        ".venv",
        "notebook-venv/lib/python3.12/site-packages",
        "sub1/.git",
        "sub2/.git",
    } <= detected
    assert ".git" not in detected
    assert "src" not in detected
    assert ".venv/lib/site-packages" not in detected


def test_grouping_key_and_group_paths_by_pattern() -> None:
    for path, expected in (
        (".git", ".git"),
        (".venv/lib/site-packages/__pycache__", ".venv"),
        ("node_modules/pkg/__pycache__", "node_modules"),
        ("a/b/c/__pycache__", "__pycache__"),
        ("my/custom/path", "my"),
        ("my-venv/file", "my-venv"),
        ("node_modules_old/pkg", "node_modules_old"),
    ):
        assert _get_grouping_key(path) == expected, path

    assert _group_paths_by_pattern(set()) == {}
    groups = _group_paths_by_pattern(
        {
            ".venv",
            ".venv/bin",
            ".venv/lib/python3.12/site-packages/__pycache__",
            ".git",
            "src/z/__pycache__",
            "src/a/__pycache__",
            "docs/build",
            "custom_vendor",
        }
    )
    assert set(groups) == {".git", ".venv", "__pycache__", "build", "custom_vendor"}
    assert groups["__pycache__"] == ["src/a/__pycache__", "src/z/__pycache__"]
    assert ".venv/lib/python3.12/site-packages/__pycache__" in groups[".venv"]
    assert groups["build"] == ["docs/build"]
    assert groups["custom_vendor"] == ["custom_vendor"]


@patch("codebase_rag.ignore_setup.Confirm.ask", return_value=False)
@patch("codebase_rag.ignore_setup.Prompt.ask")
@patch("codebase_rag.ignore_setup.app_context")
def test_prompt_for_unignored_directories(
    mock_ctx: MagicMock, mock_ask: MagicMock, _confirm: MagicMock, tmp_path: Path
) -> None:
    assert prompt_for_unignored_directories(tmp_path) == frozenset()
    mock_ask.assert_not_called()

    (tmp_path / ".git").mkdir()
    (tmp_path / ".venv").mkdir()
    mock_ask.return_value = "all"
    assert {".git", ".venv", "custom"} <= prompt_for_unignored_directories(
        tmp_path, cli_excludes=["custom"]
    )
    mock_ask.return_value = "none"
    assert prompt_for_unignored_directories(tmp_path) == frozenset()
    mock_ask.return_value = "2"
    selected = prompt_for_unignored_directories(tmp_path)
    assert ".venv" in selected
    assert ".git" not in selected

    # Expand group and pick one nested entry.
    repo2 = tmp_path / "r2"
    for name in ("lib", "src", "tests"):
        (repo2 / name / "__pycache__").mkdir(parents=True)
    mock_ask.side_effect = ["1e", "2"]
    assert prompt_for_unignored_directories(repo2) == frozenset({"src/__pycache__"})


def test_should_skip_path_precedence_unignore_and_exclude_edges(tmp_path: Path) -> None:
    def touch(rel: str) -> Path:
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.touch()
        return p

    assert should_skip_path(touch(".git/config"), tmp_path)
    assert should_skip_path(touch("pkg/__pycache__/mod.pyc"), tmp_path)
    assert not should_skip_path(touch("src/lib/helpers.py"), tmp_path)
    assert not should_skip_path(touch("my-venv-backup/file.py"), tmp_path)
    assert not should_skip_path(touch("README.md"), tmp_path)

    # Unignore overrides default ignore patterns; exclude overrides unignore.
    sub_git = touch("sub/.git/config")
    assert not should_skip_path(
        sub_git, tmp_path, unignore_paths=frozenset({"sub/.git"})
    )
    assert should_skip_path(
        sub_git,
        tmp_path,
        exclude_paths=frozenset({".git"}),
        unignore_paths=frozenset({"sub"}),
    )
    assert should_skip_path(
        touch("src/__pycache__/mod.py"),
        tmp_path,
        exclude_paths=frozenset({"__pycache__"}),
        unignore_paths=frozenset({"src"}),
    )

    # Exact file and path-based exclusions don't affect siblings or partial matches.
    secret = touch("src/secret.key")
    sibling = touch("src/main.py")
    assert should_skip_path(
        secret, tmp_path, exclude_paths=frozenset({"src/secret.key"})
    )
    assert not should_skip_path(
        sibling, tmp_path, exclude_paths=frozenset({"src/secret.key"})
    )
    assert not should_skip_path(
        touch("testing/file.py"), tmp_path, exclude_paths=frozenset({"test"})
    )
    assert should_skip_path(
        touch("src/vendor/lib.py"), tmp_path, exclude_paths=frozenset({"src/vendor"})
    )
    assert not should_skip_path(
        touch("lib/code/other.py"), tmp_path, exclude_paths=frozenset({"src/vendor"})
    )
    assert should_skip_path(
        tmp_path / "pkg" / "__pycache__",
        tmp_path,
        exclude_paths=frozenset({"__pycache__"}),
    )
    assert not should_skip_path(
        tmp_path / "src", tmp_path, unignore_paths=frozenset({"src"})
    )


def test_ignore_suffixes_two_tier_partition_and_rescue(tmp_path: Path) -> None:
    assert (
        cs.UNCONDITIONAL_IGNORE_SUFFIXES | cs.RESCUABLE_IGNORE_SUFFIXES
        == cs.IGNORE_SUFFIXES
    )
    assert not (cs.UNCONDITIONAL_IGNORE_SUFFIXES & cs.RESCUABLE_IGNORE_SUFFIXES)

    pyc = tmp_path / "build" / "out.pyc"
    pyc.parent.mkdir(parents=True)
    pyc.touch()
    assert should_skip_path(pyc, tmp_path, unignore_paths=frozenset({"build"}))
    assert should_skip_path(pyc, tmp_path, unignore_paths=frozenset({"build/out.pyc"}))

    minified = tmp_path / "docs" / "js" / "jquery.min.js"
    minified.parent.mkdir(parents=True)
    minified.touch()
    assert should_skip_path(minified, tmp_path)
    assert not should_skip_path(
        minified, tmp_path, unignore_paths=frozenset({"docs/js/jquery.min.js"})
    )
