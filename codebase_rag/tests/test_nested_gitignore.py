"""Ignore rules are relative to their file and shared by the indexers (#2454)."""

from pathlib import Path

import pytest
from watchdog.events import FileCreatedEvent, FileDeletedEvent, FileModifiedEvent

from codebase_rag import engine_frame
from codebase_rag.config import excludes_once_kept, load_ignore_patterns
from codebase_rag.tests.test_engine_discovery import _rel_paths, _same_plan
from codebase_rag.tests.test_gitignore_negation import _git_ignored, _repo
from codebase_rag.tests.test_gitignore_patterns import _indexed_files
from codebase_rag.tests.test_tracked_source_dirs import _file_paths, _start_watcher
from codebase_rag.utils.path_utils import matches_ignore_patterns


def _write(root: Path, name: str, contents: str) -> Path:
    file = root / name
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(contents, encoding="utf-8")
    return file


def test_scope_and_precedence_follow_git(tmp_path: Path) -> None:
    paths = [
        "scratch.ts",
        "keep.ts",
        "packages/web/src/app.ts",
        "packages/web/generated/client.ts",
        "packages/web/tools/generated/client.ts",
        "packages/native/generated/client.ts",
        "packages/web/only_here.ts",
        "packages/web/tools/only_here.ts",
        "packages/web/tmp_files/part.ts",
        "packages/web/tools/tmp_files/part.ts",
        "packages/web/data.gen.ts",
        "packages/web/reviewed.gen.ts",
        "packages/web/tools/reviewed.gen.ts",
        "packages/web/locked/keep.ts",
        "packages/web/src/override.ts",
        "packages/web/src/keep.ts",
    ]
    repo = _repo(tmp_path, "*.gen.ts\n!keep.ts\nlocked/\n", paths)
    _write(repo, ".git/info/exclude", "scratch.ts\nkeep.ts\noverride.ts\n")
    _write(
        repo,
        "packages/web/.gitignore",
        "generated/\n/only_here.ts\ntmp_files/*.ts\n!reviewed.gen.ts\n!src/override.ts\n",
    )
    _write(repo, "packages/web/tools/.gitignore", "reviewed.gen.ts\n")
    _write(repo, "packages/web/locked/.gitignore", "!keep.ts\n")

    patterns = load_ignore_patterns(repo)
    expected = {path for path in paths if not _git_ignored(repo, path)}
    actual = {
        path for path in paths if not matches_ignore_patterns(path, patterns.exclude)
    }
    assert actual == expected
    assert set(paths) & _indexed_files(repo) == expected
    native = engine_frame.frame_ignore_patterns(repo)
    assert native is not None
    assert (native.exclude, native.unignore) == (patterns.exclude, patterns.unignore)
    plan = _same_plan(repo, patterns.exclude, patterns.unignore)
    assert set(paths) & set(_rel_paths(plan)) == expected


def test_scopes_are_literal_and_cgrignore_keeps_its_precedence(tmp_path: Path) -> None:
    repo = tmp_path / "source"
    _write(repo, "app[1]/.gitignore", "\ufeffgenerated/\n!/keep.py\n/plain.py\n")
    _write(repo, "app[1]/.cgrignore", "other.py\n")
    _write(repo, ".cgrignore", "forced.py\nkeep.py\n")
    _write(repo, "!start/.gitignore", "hidden.py\n")
    _write(repo, "#comment/.gitignore", "hidden.py\n")
    _write(repo, "app1/.gitignore", "!forced.py\n")
    _write(repo, "app1/nested/.gitignore", "!forced.py\n")
    patterns = load_ignore_patterns(repo)
    for path in ("app[1]/generated/file.py", "app[1]/keep.py", "app1/nested/forced.py"):
        assert matches_ignore_patterns(path, patterns.exclude), path
    for path in ("app1/generated/file.py", "app[1]/other.py", "generated/file.py"):
        assert not matches_ignore_patterns(path, patterns.exclude), path
    assert matches_ignore_patterns("!start/hidden.py", patterns.exclude)
    assert matches_ignore_patterns("#comment/hidden.py", patterns.exclude)
    assert matches_ignore_patterns("app[1]/plain.py", patterns.exclude)
    assert excludes_once_kept(repo, frozenset()) == patterns.exclude
    native = engine_frame.frame_ignore_patterns(repo)
    assert native is not None and native.exclude == patterns.exclude


def test_nested_rules_never_follow_symlinks(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    target = _write(tmp_path, "elsewhere/.gitignore", "app.py\n")
    (repo / "pkg").mkdir(parents=True)
    try:
        (repo / "pkg/.gitignore").symlink_to(target)
        (repo / "other").symlink_to(target.parent, target_is_directory=True)
    except OSError as exc:
        pytest.skip(str(exc))
    assert not load_ignore_patterns(repo).exclude
    native = engine_frame.frame_ignore_patterns(repo)
    assert native is not None and not native.exclude


def test_watcher_observes_new_removed_and_local_rules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _repo(tmp_path, "", ["pkg/main.py", "scratch.py"])
    store, handler = _start_watcher(repo, monkeypatch)
    assert {"pkg/main.py", "scratch.py"} <= _file_paths(store)
    nested = _write(repo, "pkg/.gitignore", "/main.py\n")
    handler.dispatch(FileCreatedEvent(str(nested)))
    assert "pkg/main.py" not in _file_paths(store)
    info = _write(repo, ".git/info/exclude", "scratch.py\n")
    handler.dispatch(FileModifiedEvent(str(info)))
    assert "scratch.py" not in _file_paths(store)
    nested.unlink()
    handler.dispatch(FileDeletedEvent(str(nested)))
    assert "pkg/main.py" in _file_paths(store)
    assert "scratch.py" not in _file_paths(store)


def test_root_cgr_keep_cancels_normalized_nested_excludes(tmp_path: Path) -> None:
    repo = tmp_path / "source"
    _write(repo, "packages/web/.gitignore", "generated/\n/artifacts/\n")
    _write(repo, "packages/web/generated/client.ts", "export function build() {}\n")
    _write(repo, "packages/web/artifacts/file.py", "flag = True\n")
    keeps = frozenset({"packages/web/**/generated/", "packages/web/artifacts/"})
    assert not excludes_once_kept(repo, keeps)
    _write(repo, ".cgrignore", "".join(f"!{pattern}\n" for pattern in sorted(keeps)))
    assert not load_ignore_patterns(repo).exclude
    assert {
        "packages/web/generated/client.ts",
        "packages/web/artifacts/file.py",
    } <= _indexed_files(repo)
    native = engine_frame.frame_ignore_patterns(repo)
    assert native is not None and not native.exclude
