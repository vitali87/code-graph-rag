"""Ignore rules are relative to their file and shared by the indexers (#2454)."""

import random
import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path

import pytest
from watchdog.events import (
    DirDeletedEvent,
    DirMovedEvent,
    FileCreatedEvent,
    FileDeletedEvent,
    FileModifiedEvent,
)

from codebase_rag import engine_frame
from codebase_rag.config import excludes_once_kept, load_ignore_patterns
from codebase_rag.tests.test_engine_discovery import _rel_paths, _same_plan
from codebase_rag.tests.test_gitignore_negation import _git_ignored, _repo
from codebase_rag.tests.test_gitignore_patterns import _indexed_files
from codebase_rag.tests.test_tracked_source_dirs import _file_paths, _start_watcher
from codebase_rag.utils import path_utils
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
    assert native is not None
    assert native.exclude == patterns.exclude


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
    assert native is not None
    assert not native.exclude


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
    assert native is not None
    assert not native.exclude


def test_watcher_drops_the_rules_of_a_removed_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A backend may report the folder alone, and Windows reports it as a file.
    repo = _repo(tmp_path, "", ["pkg/sub/main.py", "lib/sub/main.py", "top.py"])
    _write(repo, "pkg/sub/.gitignore", "/main.py\n")
    _write(repo, "lib/sub/.gitignore", "/main.py\n")
    store, handler = _start_watcher(repo, monkeypatch)
    hidden = {"pkg/sub/main.py", "lib/sub/main.py"}
    assert not hidden & _file_paths(store)

    shutil.rmtree(repo / "pkg")
    handler.dispatch(DirDeletedEvent(str(repo / "pkg")))
    back = _write(repo, "pkg/sub/main.py", "flag = True\n")
    handler.dispatch(FileCreatedEvent(str(back)))
    assert hidden & _file_paths(store) == {"pkg/sub/main.py"}

    shutil.move(repo / "lib", tmp_path / "elsewhere")
    handler.dispatch(FileDeletedEvent(str(repo / "lib")))
    back = _write(repo, "lib/sub/main.py", "flag = True\n")
    handler.dispatch(FileCreatedEvent(str(back)))
    assert hidden <= _file_paths(store)


def test_watcher_moves_the_rules_of_a_moved_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _repo(tmp_path, "", ["pkg/main.py", "pkg/kept.py"])
    _write(repo, "pkg/.gitignore", "/main.py\n")
    store, handler = _start_watcher(repo, monkeypatch)
    shutil.move(repo / "pkg", repo / "lib")
    handler.dispatch(DirMovedEvent(str(repo / "pkg"), str(repo / "lib")))
    back = _write(repo, "pkg/main.py", "flag = True\n")
    handler.dispatch(FileCreatedEvent(str(back)))
    paths = _file_paths(store)
    assert {"lib/kept.py", "pkg/main.py"} <= paths
    assert "lib/main.py" not in paths


def test_each_nested_ignore_file_is_compiled_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Each level held every rule above it, so a chain of folders cost the
    # square of its depth.
    depth = 30
    folders = ["d/" * level for level in range(depth + 1)]
    for level, folder in enumerate(folders):
        _write(tmp_path, f"{folder}.gitignore", f"gen{level}\nout{level}/x\n")
        _write(tmp_path, f"{folder}other/main.py", "flag = True\n")
    compiled: list[str] = []
    compile_lines = path_utils._compiled_lines

    def counted(lines: Sequence[str]) -> object:
        compiled.extend(lines)
        return compile_lines(lines)

    monkeypatch.setattr(path_utils, "_compiled_lines", counted)
    patterns = load_ignore_patterns(tmp_path)
    assert len(compiled) == 2 * len(folders)
    assert len(patterns.exclude) == 2 * len(folders)
    native = engine_frame.frame_ignore_patterns(tmp_path)
    assert native is not None
    assert native.exclude == patterns.exclude


def test_a_path_is_checked_against_its_own_folders_rules() -> None:
    lines = ["*.log", "a/b/x.py", "!a/b/**/keep", "a/**/gen/", "z/x.py", r"p\[1\]/q/r"]
    block = path_utils._ordered_block(lines)
    assert [entry.line for entry in block.lines_for("a/b/x.py")] == [
        "*.log",
        "a/b/x.py",
        "!a/b/**/keep",
        "a/**/gen/",
        r"p\[1\]/q/r",
    ]
    assert [entry.line for entry in block.lines_for("z/x.py")] == [
        "*.log",
        "z/x.py",
        r"p\[1\]/q/r",
    ]


_RANDOM_RULES = (
    "a b/ gen/ !gen/ !keep * !*/ /a /a/b a/b/ c/* !c/keep **/gen a/** !a/keep/ "
    "keep/** !a/ /c/ !b *.py !f.py f.py c/**/keep /* !/a"
).split()


@pytest.mark.parametrize("seed", range(12))
def test_random_nested_rules_agree_with_git(tmp_path: Path, seed: int) -> None:
    chosen = random.Random(seed)
    folders = [Path()]
    for _ in range(12):
        folder = chosen.choice(folders) / chosen.choice(["a", "b", "c", "gen", "keep"])
        if len(folder.parts) < 5 and folder not in folders:
            folders.append(folder)
    files = [(folder / name).as_posix() for folder in folders for name in ("f.py", "g")]
    for name in files:
        _write(tmp_path, name, "")
    for folder in folders:
        rules = chosen.choices(_RANDOM_RULES, k=chosen.randint(0, 4))
        _write(tmp_path, f"{folder}/.gitignore", "".join(f"{rule}\n" for rule in rules))
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)

    patterns = load_ignore_patterns(tmp_path)
    ignored = {
        name
        for name in files
        # A walk asks about each folder on the way down, then about the file.
        if any(
            matches_ignore_patterns(f"{folder.as_posix()}/", patterns.exclude)
            for folder in Path(name).parents
            if folder.parts
        )
        or matches_ignore_patterns(name, patterns.exclude)
    }
    assert ignored == {name for name in files if _git_ignored(tmp_path, name)}
    native = engine_frame.frame_ignore_patterns(tmp_path)
    assert native is not None
    assert (native.exclude, native.unignore) == (patterns.exclude, patterns.unignore)
