"""Issue #2448: a directory kept with `--interactive-setup` stays kept."""

from __future__ import annotations

import codecs
import errno
import os
import stat
import sys
import threading
from collections.abc import Generator
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from codebase_rag import constants as cs
from codebase_rag import ignore_setup as main_module
from codebase_rag.cli import app
from codebase_rag.config import CGRIGNORE_FILENAME, load_ignore_patterns
from codebase_rag.ignore_setup import prompt_for_unignored_directories
from codebase_rag.utils.path_utils import should_skip_path, walk_eligible_files


def _make_repo(root: Path) -> Path:
    (root / "bin").mkdir(parents=True)
    (root / "bin" / "cli.py").write_text("def main():\n    pass\n")
    (root / "src").mkdir()
    (root / "src" / "lib.py").write_text("def lib():\n    pass\n")
    return root


def _make_vendored(root: Path) -> Path:
    _make_repo(root)
    (root / "vendor").mkdir()
    (root / "vendor" / "lib.py").write_text("def vendored():\n    pass\n")
    (root / "build").mkdir()
    (root / "build" / "out.py").write_text("X = 1\n")
    (root / CGRIGNORE_FILENAME).write_text("# third-party\nvendor\nbuild\n")
    return root


@pytest.fixture
def console() -> Generator[MagicMock, None, None]:
    with patch("codebase_rag.ignore_setup.app_context") as context:
        yield context.console


def _printed(console: MagicMock) -> str:
    return " ".join(str(call.args[0]) for call in console.print.call_args_list)


def _keep(repo: Path, answer: str, confirm: bool) -> tuple[frozenset[str], MagicMock]:
    with (
        patch("codebase_rag.ignore_setup.Prompt.ask", return_value=answer),
        patch("rich.prompt.Confirm.ask", return_value=confirm) as confirm_ask,
    ):
        kept = prompt_for_unignored_directories(repo)
    return kept, confirm_ask


def _keep_nested(
    repo: Path, answers: list[str], confirm: bool
) -> tuple[frozenset[str], MagicMock]:
    with (
        patch("codebase_rag.ignore_setup.Prompt.ask", side_effect=answers),
        patch("rich.prompt.Confirm.ask", return_value=confirm) as confirm_ask,
    ):
        kept = prompt_for_unignored_directories(repo)
    return kept, confirm_ask


def _skipped(repo: Path, rel_path: str) -> bool:
    patterns = load_ignore_patterns(repo)
    return should_skip_path(
        repo / rel_path,
        repo,
        patterns.exclude or None,
        patterns.unignore or None,
        is_file=True,
    )


def _walked(repo: Path) -> set[str]:
    patterns = load_ignore_patterns(repo)
    return {
        rel
        for _, _, rel in walk_eligible_files(
            repo, patterns.exclude or None, patterns.unignore or None
        )
    }


def test_keep_persistence_prompt_and_existing_rules(
    tmp_path: Path, console: MagicMock
) -> None:
    # Declining keeps for this run only and tells user how to persist.
    r1 = _make_repo(tmp_path / "r1")
    kept, _ = _keep(r1, "1", confirm=False)
    assert "bin" in kept
    assert not (r1 / CGRIGNORE_FILENAME).exists()
    printed = _printed(console)
    assert "this run" in printed
    assert "!bin" in printed

    # Keeping nothing asks no confirmation.
    kept_none, confirm_none = _keep(r1, "none", confirm=True)
    assert "bin" not in kept_none
    confirm_none.assert_not_called()

    # Confirming saves `!bin` and preserves existing rules; repeat does not re-ask.
    r2 = _make_repo(tmp_path / "r2")
    (r2 / CGRIGNORE_FILENAME).write_text("vendor")
    kept2, confirm2 = _keep(r2, "1", confirm=True)
    assert "bin" in kept2
    confirm2.assert_called_once()
    lines = (r2 / CGRIGNORE_FILENAME).read_text().splitlines()
    assert lines[0] == "vendor"
    assert "!bin" in lines
    assert "bin" in load_ignore_patterns(r2).unignore
    assert load_ignore_patterns(r2).exclude >= {"vendor"}

    _, confirm_again = _keep(r2, "1", confirm=True)
    confirm_again.assert_not_called()


def test_lifting_cgrignore_exclusions_bom_and_escaped_space(
    tmp_path: Path, console: MagicMock
) -> None:
    # Lifting all removes vendor/build while preserving comments.
    v1 = _make_vendored(tmp_path / "v1")
    assert _skipped(v1, "vendor/lib.py")
    _keep(v1, "all", confirm=True)
    assert not _skipped(v1, "vendor/lib.py")
    assert not _skipped(v1, "build/out.py")
    lines = (v1 / CGRIGNORE_FILENAME).read_text().splitlines()
    assert lines[0] == "# third-party"
    assert "vendor" not in lines
    assert "build" not in lines

    # UTF-8 BOM: lifting vendor only keeps build excluded.
    v2 = _make_vendored(tmp_path / "v2")
    (v2 / CGRIGNORE_FILENAME).write_bytes(codecs.BOM_UTF8 + b"vendor\nbuild\n")
    _keep(v2, "3", confirm=True)
    assert not _skipped(v2, "vendor/lib.py")
    assert _skipped(v2, "build/out.py")

    # Escaped trailing space in .cgrignore is lifted.
    r_esc = _make_repo(tmp_path / "r_esc")
    (r_esc / CGRIGNORE_FILENAME).write_text("t.py\\ \n")
    assert "t.py\\ " in load_ignore_patterns(r_esc).exclude
    _keep(r_esc, "all", confirm=True)
    assert "t.py\\ " not in load_ignore_patterns(r_esc).exclude

    # Declining to lift leaves .cgrignore unchanged and informs user; confirming applies to current CLI run.
    v3 = _make_vendored(tmp_path / "v3")
    before = (v3 / CGRIGNORE_FILENAME).read_text()
    console.print.reset_mock()
    _keep(v3, "3", confirm=False)
    assert (v3 / CGRIGNORE_FILENAME).read_text() == before
    assert _skipped(v3, "vendor/lib.py")
    assert "vendor" in _printed(console)
    assert "still excluded" in _printed(console)

    with (
        patch("codebase_rag.cli.connect_memgraph") as connect,
        patch("codebase_rag.graph_updater.GraphUpdater") as updater,
        patch("codebase_rag.cli.load_parsers", return_value=({}, {})),
        patch("codebase_rag.ignore_setup.Prompt.ask", return_value="3"),
        patch("rich.prompt.Confirm.ask", return_value=True),
    ):
        connect.return_value.__enter__ = MagicMock(return_value=MagicMock())
        connect.return_value.__exit__ = MagicMock(return_value=False)
        res = CliRunner().invoke(
            app,
            ["start", "--update-graph", "--interactive-setup", "--repo-path", str(v3)],
        )
    assert res.exit_code == 0, res.output
    excluded = updater.call_args.kwargs["exclude_paths"] or frozenset()
    assert "vendor" not in excluded
    assert "build" in excluded


def test_atomic_write_symlink_safety_permissions_and_concurrency(
    tmp_path: Path, console: MagicMock
) -> None:
    # Failed write (ENOSPC) preserves existing .cgrignore and leaves no temp file.
    v1 = _make_vendored(tmp_path / "v1")
    before = (v1 / CGRIGNORE_FILENAME).read_text()
    real_write_text, real_fdopen = Path.write_text, os.fdopen

    def disk_fills(self: Path, data: str, *a: object, **kw: object) -> int:
        real_write_text(self, "", encoding="utf-8")
        raise OSError(errno.ENOSPC, "No space left on device")

    class _FullDisk:
        def __init__(self, fd: int, *a: object, **kw: object) -> None:
            self._handle = real_fdopen(fd, "w", encoding="utf-8")

        def __enter__(self) -> _FullDisk:
            return self

        def __exit__(self, *exc: object) -> None:
            self._handle.close()

        def write(self, data: str) -> int:
            raise OSError(errno.ENOSPC, "No space left on device")

    with (
        patch.object(Path, "write_text", disk_fills),
        patch("codebase_rag.ignore_setup.os.fdopen", _FullDisk),
    ):
        _keep(v1, "3", confirm=True)
    assert (v1 / CGRIGNORE_FILENAME).read_text() == before
    assert sorted(
        p.name
        for p in v1.iterdir()
        if p.is_file() and p.name not in cs.CGR_STATE_FILENAMES
    ) == [CGRIGNORE_FILENAME]
    assert "Could not write" in _printed(console)

    # Planted .cgrignore.tmp symlink is not written through; POSIX permissions preserved/created.
    if sys.platform != "win32":
        v2 = _make_vendored(tmp_path / "v2")
        outside = tmp_path / "precious.txt"
        outside.write_text("precious\n")
        (v2 / f"{CGRIGNORE_FILENAME}.tmp").symlink_to(outside)
        (v2 / CGRIGNORE_FILENAME).chmod(0o640)
        _keep(v2, "3", confirm=True)
        assert outside.read_text() == "precious\n"
        assert not (v2 / CGRIGNORE_FILENAME).is_symlink()
        assert "!vendor" in (v2 / CGRIGNORE_FILENAME).read_text().splitlines()
        assert stat.S_IMODE((v2 / CGRIGNORE_FILENAME).stat().st_mode) == 0o640

        r_new = _make_repo(tmp_path / "r_new")
        _keep(r_new, "1", confirm=True)
        assert stat.S_IMODE((r_new / CGRIGNORE_FILENAME).stat().st_mode) == 0o644

    # Concurrent saves retain both choices.
    v3 = _make_vendored(tmp_path / "v3")
    real_replace = main_module._replace_ignore_file
    first_writing, second_done = threading.Event(), threading.Event()

    def stalled_replace(ignore_file: Path, content: str) -> None:
        if not first_writing.is_set():
            first_writing.set()
            second_done.wait(timeout=1.0)
        real_replace(ignore_file, content)

    def second() -> None:
        first_writing.wait(timeout=5.0)
        main_module._offer_to_save_keeps(v3, frozenset({"docs"}), frozenset())
        second_done.set()

    with (
        patch.object(main_module, "_replace_ignore_file", stalled_replace),
        patch("rich.prompt.Confirm.ask", return_value=True),
    ):
        other = threading.Thread(target=second)
        other.start()
        main_module._offer_to_save_keeps(v3, frozenset({"tools"}), frozenset())
        other.join(timeout=10.0)
    assert not other.is_alive()
    assert {"tools", "docs"} <= load_ignore_patterns(v3).unignore


def test_excluded_ancestor_broad_pattern_and_gitignore_negation(
    tmp_path: Path, console: MagicMock
) -> None:
    # Keep inside excluded directory is reported Not kept; top-level keep still works; file pattern stays excluded.
    gen = _make_repo(tmp_path / "gen")
    (gen / ".gitignore").write_text("generated/\n*.js\n")
    for rel in (
        "generated/node_modules/pkg/index.js",
        "generated/out.py",
        "bin/tool.js",
    ):
        (gen / rel).parent.mkdir(parents=True, exist_ok=True)
        (gen / rel).write_text("X = 1\n")

    # Rows: *.js, bin, generated, node_modules.
    kept, confirm_ask = _keep(gen, "4", confirm=True)
    assert kept >= {"generated/node_modules"}
    confirm_ask.assert_not_called()
    assert not (gen / CGRIGNORE_FILENAME).exists()
    assert "Not kept: generated/node_modules (excluded by generated/)" in _printed(
        console
    )
    assert not any(r.startswith("generated/") for r in _walked(gen))

    _keep(gen, "2", confirm=True)
    walked_gen = _walked(gen)
    assert "bin/cli.py" in walked_gen
    assert "bin/tool.js" not in walked_gen

    # Broad .cgrignore `bin/` blocks `app/bin` alone while saving sibling `app/node_modules`; keeping whole `bin` lifts it.
    broad = _make_repo(tmp_path / "broad")
    for rel in ("app/bin/cli.py", "app/node_modules/m.py"):
        (broad / rel).parent.mkdir(parents=True, exist_ok=True)
        (broad / rel).write_text("X = 1\n")
    (broad / CGRIGNORE_FILENAME).write_text("bin/\n")
    console.print.reset_mock()
    _keep_nested(broad, ["1e,2", "1"], confirm=True)
    lines = (broad / CGRIGNORE_FILENAME).read_text().splitlines()
    assert "!app/node_modules" in lines
    assert "!app/bin" not in lines
    assert "bin/" in lines
    assert "app/node_modules/m.py" in _walked(broad)
    assert "app/bin/cli.py" not in _walked(broad)
    assert "Not kept: app/bin" in _printed(console)

    console.print.reset_mock()
    _keep_nested(broad, ["1"], confirm=True)
    assert "bin/" not in (broad / CGRIGNORE_FILENAME).read_text().splitlines()
    assert "app/bin/cli.py" in _walked(broad)
    assert "Not kept" not in _printed(console)

    # Saved keep inside excluded dir keeps nothing.
    sec = _make_repo(tmp_path / "sec")
    (sec / CGRIGNORE_FILENAME).write_text("secrets/\n!secrets/public\n")
    (sec / "secrets" / "public").mkdir(parents=True)
    (sec / "secrets" / "public" / "a.py").write_text("X = 1\n")
    assert not any(r.startswith("secrets/") for r in _walked(sec))

    # .gitignore with negations allows keeping `results/` while blocking `generated/node_modules`.
    neg = _make_repo(tmp_path / "neg")
    (neg / ".gitignore").write_text(
        "results/\ngenerated/\nsrc/gen/*.py\n!src/gen/handwritten.py\n"
    )
    for rel in (
        "results/run.py",
        "generated/node_modules/m.py",
        "src/gen/auto.py",
        "src/gen/handwritten.py",
    ):
        (neg / rel).parent.mkdir(parents=True, exist_ok=True)
        (neg / rel).write_text("X = 1\n")
    console.print.reset_mock()
    _, c_blk = _keep(neg, "3", confirm=True)
    c_blk.assert_not_called()
    assert "Not kept: generated/node_modules (excluded by generated/)" in _printed(
        console
    )

    console.print.reset_mock()
    _, c_ok = _keep(neg, "4", confirm=True)
    c_ok.assert_called_once()
    walked_neg = _walked(neg)
    assert {"results/run.py", "src/gen/handwritten.py"} <= walked_neg
    assert "src/gen/auto.py" not in walked_neg


def test_cli_run_level_and_ignore_file_precedence(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path / "cli_repo")
    (repo / CGRIGNORE_FILENAME).write_text("!generated/node_modules\n")
    for rel in (
        "generated/node_modules/kept.py",
        "generated/node_modules/skip.js",
        "generated/out.py",
    ):
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text("X = 1\n")

    def _walked_by_cli(command: list[str]) -> set[str]:
        with (
            patch("codebase_rag.cli.connect_memgraph") as connect,
            patch("codebase_rag.graph_updater.GraphUpdater") as updater,
            patch("codebase_rag.cli.load_parsers", return_value=({}, {})),
        ):
            connect.return_value.__enter__ = MagicMock(return_value=MagicMock())
            connect.return_value.__exit__ = MagicMock(return_value=False)
            result = CliRunner().invoke(app, [*command, "--repo-path", str(repo)])
        assert result.exit_code == 0, result.output
        kw = updater.call_args.kwargs
        return {
            rel
            for _, _, rel in walk_eligible_files(
                repo, kw["exclude_paths"], kw["unignore_paths"]
            )
        }

    # Run-level --exclude generated beats saved nested keep in both `start` and `index`.
    for cmd in (["start", "--update-graph"], ["index", "-o", str(tmp_path / "out")]):
        w = _walked_by_cli([*cmd, "--exclude", "generated"])
        assert not any(r.startswith("generated/") for r in w)
        assert "src/lib.py" in w

    # Run-level file pattern applies inside kept directory.
    w_js = _walked_by_cli(["start", "--update-graph", "--exclude", "*.js"])
    assert "generated/node_modules/kept.py" in w_js
    assert "generated/node_modules/skip.js" not in w_js

    # .gitignore directory exclusion also beats saved nested keep.
    (repo / ".gitignore").write_text("generated/\n")
    w_git = _walked_by_cli(["start", "--update-graph"])
    assert not any(r.startswith("generated/") for r in w_git)
    assert "src/lib.py" in w_git
