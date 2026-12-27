"""cgr asks git about a repository without running what its config names."""

from __future__ import annotations

import os
import subprocess
from collections.abc import Callable
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import structural_check
from codebase_rag.config import git_index_path, load_ignore_patterns
from codebase_rag.graph_query import _clean_git_env, _git_clean_worktree
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.services.provenance import source_state
from codebase_rag.structural_check import (
    CheckError,
    base_content,
    changed_since,
    run_check,
)

# A `=` is allowed in a filter's name, and ends the name in `git -c`.
_FILTER = "filter.odd=name"
_CALLS: dict[str, tuple[Callable[[Path], object], object]] = {
    "tracked sources": (
        lambda repo: load_ignore_patterns(repo).unignore,
        frozenset({"/bin/tool.py"}),
    ),
    "index path": (
        lambda repo: git_index_path(repo) == repo / ".git" / "index",
        True,
    ),
    "manifest": (lambda repo: source_state(repo)["dirty"], False),
    "worktree match": (
        lambda repo: _git_clean_worktree(repo, _clean_git_env()),
        True,
    ),
    "changed files": (lambda repo: changed_since(repo, "HEAD"), ([], [])),
    "file at the base": (
        lambda repo: base_content(repo, "HEAD", "app.py"),
        b"x = 1\n",
    ),
}


@pytest.fixture(autouse=True)
def _own_git_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = tmp_path / "user.gitconfig"
    settings.write_text(
        "[user]\n\tname = t\n\temail = t@example.invalid\n[core]\n\tautocrlf = false\n",
        encoding="utf-8",
    )
    for name in [name for name in os.environ if name.startswith("GIT_")]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(settings))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")


@pytest.fixture
def ran(tmp_path: Path) -> Path:
    """The folder each planted command leaves a file in."""
    folder = tmp_path / "ran"
    folder.mkdir()
    return folder


def _git(folder: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", *args], cwd=folder, capture_output=True, text=True, check=True
    )
    return done.stdout


def _repo(folder: Path) -> Path:
    (folder / "bin").mkdir(parents=True)
    (folder / "app.py").write_bytes(b"x = 1\n")
    (folder / "bin" / "tool.py").write_bytes(b"y = 1\n")
    (folder / ".gitattributes").write_bytes(b"*.py filter=odd=name\n")
    _git(folder, "init", "-q")
    _git(folder, "add", "-A")
    _git(folder, "commit", "-qm", "one")
    return folder


def _plant(repo: Path, ran: Path) -> None:
    """Have the repository's own config name commands that git would run."""

    def leaving(name: str, then: str) -> str:
        return f"touch '{(ran / name).as_posix()}'; {then}"

    _git(repo, "config", f"{_FILTER}.clean", leaving("clean", "cat"))
    _git(repo, "config", f"{_FILTER}.smudge", leaving("smudge", "cat"))
    _git(repo, "config", "core.fsmonitor", leaving("fsmonitor", "false"))
    hook = Path(_git(repo, "rev-parse", "--absolute-git-dir").strip()) / "hooks"
    hook.mkdir(exist_ok=True)
    hook /= "post-index-change"
    hook.write_text(f"#!/bin/sh\n{leaving('hook', 'true')}\n", encoding="utf-8")
    hook.chmod(0o755)
    _touch(repo)


def _touch(repo: Path) -> None:
    # A file with a new time is read again, through its filter.
    later = (repo / "app.py").stat().st_mtime + 10
    os.utime(repo / "app.py", (later, later))


def _names(ran: Path) -> list[str]:
    return sorted(path.name for path in ran.iterdir())


@pytest.mark.parametrize("call", _CALLS)
def test_a_question_runs_nothing_the_repository_names(
    tmp_path: Path, ran: Path, call: str
) -> None:
    repo = _repo(tmp_path / "repo")
    _plant(repo, ran)
    ask, answer = _CALLS[call]

    assert ask(repo) == answer

    assert _names(ran) == []


def test_the_planted_commands_do_run_in_a_plain_git_status(
    tmp_path: Path, ran: Path
) -> None:
    repo = _repo(tmp_path / "repo")
    _plant(repo, ran)

    _git(repo, "status", "--porcelain")

    assert {"clean", "fsmonitor"} <= set(_names(ran))


def test_a_filter_that_is_required_or_long_running_is_left_out_too(
    tmp_path: Path, ran: Path
) -> None:
    repo = _repo(tmp_path / "repo")
    command = f"touch '{(ran / 'process').as_posix()}'; false"
    _git(repo, "config", f"{_FILTER}.process", command)
    _git(repo, "config", f"{_FILTER}.required", "true")
    _touch(repo)

    assert source_state(repo)["dirty"] is False
    assert changed_since(repo, "HEAD") == ([], [])

    assert _names(ran) == []


def test_changes_are_still_found(tmp_path: Path, ran: Path) -> None:
    repo = _repo(tmp_path / "repo")
    _plant(repo, ran)
    (repo / "app.py").write_bytes(b"x = 22\n")
    (repo / "bin" / "tool.py").unlink()
    (repo / "new.py").write_bytes(b"z = 1\n")

    assert source_state(repo)["dirty"] is True
    assert _git_clean_worktree(repo, _clean_git_env()) is False
    assert changed_since(repo, "HEAD") == (["app.py", "new.py"], ["bin/tool.py"])

    assert _names(ran) == []


def test_a_submodules_own_config_runs_nothing(tmp_path: Path, ran: Path) -> None:
    library = _repo(tmp_path / "library")
    repo = _repo(tmp_path / "repo")
    allow = ("-c", "protocol.file.allow=always")
    _git(repo, *allow, "submodule", "add", "-q", library.as_uri(), "library")
    _git(repo, "commit", "-qm", "two")
    _plant(repo / "library", ran)

    assert source_state(repo)["dirty"] is False
    assert changed_since(repo, "HEAD") == ([], [])

    assert _names(ran) == []


@pytest.mark.parametrize("call", _CALLS)
def test_a_git_directory_kept_as_a_folder_runs_nothing(
    tmp_path: Path, ran: Path, call: str
) -> None:
    # Git finds one by its layout, and reads the config a clone delivered.
    folder = tmp_path / "repo" / "samples"
    _repo(folder)
    _plant(folder, ran)
    _git(folder, "config", "core.worktree", folder.as_posix())
    for part in (folder / ".git").iterdir():
        part.rename(folder / part.name)
    (folder / ".git").rmdir()

    try:
        _CALLS[call][0](folder)
    except CheckError:
        pass

    assert _names(ran) == []


def _filter_the_user_chose(tmp_path: Path) -> Path:
    """A repository stored through a filter of the user's own settings."""
    _git(tmp_path, "config", "--global", f"{_FILTER}.clean", "tr a-z A-Z")
    _git(tmp_path, "config", "--global", f"{_FILTER}.required", "true")
    repo = _repo(tmp_path / "repo")
    assert _git(repo, "show", "HEAD:app.py") == "X = 1\n"
    _touch(repo)
    return repo


def test_a_filter_of_the_users_own_settings_still_runs(tmp_path: Path) -> None:
    repo = _filter_the_user_chose(tmp_path)

    assert source_state(repo)["dirty"] is False


def test_a_repository_cannot_replace_a_filter_the_user_chose(
    tmp_path: Path, ran: Path
) -> None:
    repo = _filter_the_user_chose(tmp_path)
    _plant(repo, ran)

    assert source_state(repo)["dirty"] is False

    assert _names(ran) == []


def test_a_repository_cannot_add_to_a_filter_the_user_chose(
    tmp_path: Path, ran: Path
) -> None:
    repo = _filter_the_user_chose(tmp_path)
    command = f"touch '{(ran / 'process').as_posix()}'; false"
    _git(repo, "config", f"{_FILTER}.process", command)

    # Git runs no `clean` beside a `process`, whatever its value, so the
    # comparison fails rather than answer without the user's filter.
    assert source_state(repo)["dirty"] is None

    assert _names(ran) == []


def test_settings_the_user_exported_stay_beside_the_ones_cgr_adds(
    tmp_path: Path, ran: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _repo(tmp_path / "repo")
    _plant(repo, ran)
    (repo / "extra.py").write_bytes(b"z = 1\n")
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", "status.showUntrackedFiles")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", "no")

    assert source_state(repo)["dirty"] is False

    assert _names(ran) == []


def test_a_git_that_cannot_say_where_a_filter_is_from_runs_none(
    tmp_path: Path, ran: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Git before 2.26 has no `--show-scope`.
    repo = _repo(tmp_path / "repo")
    _plant(repo, ran)
    run = subprocess.run

    def older(command: list[str], **options: object) -> object:
        known = [word if word != "--show-scope" else "--unknown" for word in command]
        return run(known, **options)

    monkeypatch.setattr(subprocess, "run", older)

    assert source_state(repo)["dirty"] is False

    assert _names(ran) == []


def test_an_unreadable_config_answers_nothing(tmp_path: Path) -> None:
    repo = _repo(tmp_path / "repo")
    (repo / ".git" / "config").write_text("[broken", encoding="utf-8")

    assert source_state(repo) == {"commit": None, "dirty": None}
    assert _git_clean_worktree(repo, _clean_git_env()) is False
    with pytest.raises(CheckError):
        changed_since(repo, "HEAD")


def _partial_clone(tmp_path: Path) -> Path:
    """A clone that holds HEAD's files and not the earlier `app.py`."""
    origin = _repo(tmp_path / "origin")
    _git(origin, "config", "uploadpack.allowFilter", "true")
    (origin / "app.py").write_bytes(b"x = 2\n")
    _git(origin, "commit", "-qam", "two")
    clone = ("clone", "-q", "--filter=blob:none", origin.as_uri(), "repo")
    _git(tmp_path, *clone)
    return tmp_path / "repo"


def test_an_object_a_partial_clone_lacks_is_refused_not_fetched(
    tmp_path: Path, ran: Path
) -> None:
    repo = _partial_clone(tmp_path)
    fetch = f"touch '{(ran / 'fetch').as_posix()}'; git-upload-pack"
    _git(repo, "config", "remote.origin.uploadpack", fetch)

    assert changed_since(repo, "HEAD~1") == (["app.py"], [])
    with pytest.raises(CheckError, match="does not hold its content"):
        base_content(repo, "HEAD~1", "app.py")

    # What the base never had is absent, and what the clone holds is read.
    assert base_content(repo, "HEAD~1", "never.py") is None
    assert base_content(repo, "HEAD", "app.py") == b"x = 2\n"
    assert _names(ran) == []


@pytest.mark.parametrize(("base", "refused"), [("HEAD~1", True), ("HEAD", False)])
def test_a_check_refuses_a_base_it_cannot_read_before_it_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, base: str, refused: bool
) -> None:
    # `app.py` is as committed: git lists it without reading the base's.
    repo = _partial_clone(tmp_path)
    (repo / "new.py").write_bytes(b"z = 1\n")
    written: list[list[str]] = []

    class _Written(Exception):
        pass

    def reingest(_updater: object, changed: list[str], **_options: object) -> None:
        written.append(changed)
        raise _Written

    monkeypatch.setattr(GraphUpdater, "reingest", reingest)
    store = MagicMock()
    store.fetch_all.return_value = []

    with pytest.raises(CheckError if refused else _Written):
        run_check(repo, base, "project", store, {}, {})

    assert written == ([] if refused else [["new.py"]])


def test_a_check_of_a_partial_clone_keeps_to_the_base_it_read_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _partial_clone(tmp_path)
    (repo / "app.py").write_bytes(b"x = 3\n")

    def observe(*_args: object, **options: Callable[[str], object]) -> object:
        # The name moves on while the check runs.
        _git(repo, "commit", "-qam", "three")
        return options["base_source"]("app.py")

    monkeypatch.setattr(structural_check, "observe", observe)

    assert run_check(repo, "HEAD", "project", MagicMock(), {}, {}) == b"x = 2\n"
