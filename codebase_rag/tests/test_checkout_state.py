"""Issue #2427: cgr keeps its state out of the user's working tree."""

from __future__ import annotations

import base64
import errno
import json
import os
import shutil
import subprocess
import sys
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import IO
from unittest.mock import MagicMock

import pytest
from loguru import logger

from codebase_rag import checkout_state
from codebase_rag import constants as cs
from codebase_rag import logs as ls
from codebase_rag.checkout_state import (
    _lock_file,
    _unlock_file,
    prepare_state_dir,
    state_dir,
    state_file,
)
from codebase_rag.cli import _delete_hash_cache
from codebase_rag.config import settings
from codebase_rag.editing.transaction import (
    EditTransaction,
    TransactionConflict,
    TransactionOutcome,
    load_history,
    undo_last,
)
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.structural_check import changed_since
from evals.cgr_graph import _StatefulIngestor

SOURCES = {
    "pkg/__init__.py": "",
    "pkg/core.py": "from pkg.util import helper\n\n\ndef run():\n    return helper()\n",
    "pkg/util.py": "def helper():\n    return 1\n",
}
_CURRENT = b'{"pkg/util.py": "current"}'
_PUBLISHED = b'{"pkg/util.py": "published by a sync"}'
_UTIL_BY_AN_OLDER_CGR = "def helper():\n    return 7\n"
_MOVED = sorted(
    cs.CGR_STATE_FILENAMES
    - cs.CGR_STATE_LOCK_FILENAMES
    - cs.CGR_STATE_NEVER_ADOPTED_FILENAMES
)
_MOVED_AS_IS = sorted(set(_MOVED) - {cs.EDIT_HISTORY_FILENAME})


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
        encoding=cs.ENCODING_UTF8,
    ).stdout


def _write_sources(root: Path) -> None:
    for rel, text in SOURCES.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)


def _mk_repo(tmp_path: Path, name: str = "statefiles") -> Path:
    root = tmp_path / name
    root.mkdir(parents=True, exist_ok=True)
    _write_sources(root)
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "base")
    return root


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    return _mk_repo(tmp_path)


def _sync(repo: Path, ingestor: MagicMock | _StatefulIngestor) -> GraphUpdater:
    parsers, queries = load_parsers()
    updater = GraphUpdater(
        ingestor=ingestor, repo_path=repo, parsers=parsers, queries=queries
    )
    updater.run()
    return updater


def _state_in_tree(root: Path) -> list[str]:
    return sorted(p.name for p in root.iterdir() if p.name.startswith(".cgr-"))


def _as_an_older_cgr_left_it(repo: Path) -> dict[str, bytes]:
    directory = state_dir(repo)
    for name in cs.CGR_STATE_FILENAMES:
        if not (directory / name).is_file():
            continue
        if (
            name == cs.SYNC_LOCK_FILENAME
            or name in cs.CGR_STATE_NEVER_ADOPTED_FILENAMES
        ):
            (directory / name).unlink()
        else:
            os.replace(directory / name, repo / name)
    for template in (
        cs.EMBEDDINGS_STORE_PROJECT_TEMPLATE,
        cs.FLOW_STATE_PROJECT_TEMPLATE,
        cs.PYTHON_LAYOUT_PROJECT_TEMPLATE,
    ):
        for stamp in directory.glob(template.format(digest="*")):
            stamp.unlink()
    if directory.is_dir():
        directory.rmdir()
    return {
        name: (repo / name).read_bytes()
        for name in cs.CGR_STATE_FILENAMES
        if (repo / name).is_file()
    }


def _warnings_during(action: Callable[[], object]) -> list[str]:
    messages: list[str] = []
    sink = logger.add(messages.append, level="WARNING", format="{message}")
    try:
        action()
    finally:
        logger.remove(sink)
    return messages


def _left_in_tree(repo: Path) -> Path:
    left = repo / cs.HASH_CACHE_FILENAME
    left.write_bytes(b'{"kept": true}')
    os.utime(left, (1_700_000_000, 1_700_000_000))
    return left


def _replace_fails_for(legacy: Path, error: OSError, mp: pytest.MonkeyPatch) -> None:
    real_replace = os.replace

    def replace(src: str | Path, dst: str | Path) -> None:
        if Path(src) == legacy:
            raise error
        real_replace(src, dst)

    mp.setattr("codebase_rag.checkout_state.os.replace", replace)


def _published_after_the_check(target: Path, mp: pytest.MonkeyPatch) -> list[Path]:
    real_exists = Path.exists
    fired: list[Path] = []

    def exists(self: Path, *args: object, **kwargs: object) -> bool:
        if self == target and not fired:
            fired.append(self)
            target.write_bytes(_CURRENT)
            return False
        return real_exists(self, *args, **kwargs)  # type: ignore[arg-type]

    mp.setattr(Path, "exists", exists)
    return fired


def _no_hard_links(mp: pytest.MonkeyPatch) -> None:
    def link(src: object, dst: object, **kwargs: object) -> None:
        raise PermissionError(errno.EPERM, "Operation not permitted")

    mp.setattr("codebase_rag.checkout_state.os.link", link)


@contextmanager
def _an_older_cgr_holds_the_tree_lock(repo: Path) -> Iterator[Path]:
    path = repo / cs.EDIT_LOCK_FILENAME
    with path.open("ab") as handle:
        _lock_file(handle)
        try:
            yield path
        finally:
            _unlock_file(handle)


def _commit_in_background(
    repo: Path, text: str
) -> tuple[threading.Thread, list[TransactionOutcome]]:
    outcome: list[TransactionOutcome] = []

    def commit() -> None:
        tx = EditTransaction(repo)
        tx.stage("pkg/util.py", text)
        outcome.append(tx.commit())

    worker = threading.Thread(target=commit, daemon=True)
    worker.start()
    return worker, outcome


def _waits(worker: threading.Thread) -> bool:
    worker.join(timeout=0.5)
    return worker.is_alive()


def _finishes(worker: threading.Thread) -> bool:
    worker.join(timeout=60)
    return not worker.is_alive()


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _replace_in_tree(path: Path, data: bytes) -> None:
    temp = path.with_name(f"{path.name}{cs.TMP_EXTENSION}")
    temp.write_bytes(data)
    os.replace(temp, path)


class _OlderCgrEdit:
    def __init__(self, repo: Path, rel: str, text: str, tx_id: str) -> None:
        self.repo, self.rel, self.text, self.tx_id = repo, rel, text, tx_id
        self.entries: list[dict] = []

    def load(self) -> None:
        history = self.repo / cs.EDIT_HISTORY_FILENAME
        self.entries = json.loads(history.read_text()) if history.is_file() else []

    def apply(self) -> None:
        target = self.repo / self.rel
        before = target.read_bytes()
        after = self.text.encode()
        _replace_in_tree(target, after)
        entry = {
            cs.EDIT_KEY_ID: self.tx_id,
            cs.EDIT_KEY_AT: datetime.now(UTC).isoformat(timespec="seconds"),
            cs.EDIT_KEY_FILES: [
                {
                    cs.KEY_PATH: self.rel,
                    cs.EDIT_KEY_BEFORE: _b64(before),
                    cs.EDIT_KEY_AFTER: _b64(after),
                    cs.EDIT_KEY_MODE: None,
                }
            ],
            cs.EDIT_KEY_VERIFICATION: {cs.EDIT_KEY_OK: True, cs.EDIT_KEY_MESSAGE: ""},
        }
        _replace_in_tree(
            self.repo / cs.EDIT_HISTORY_FILENAME,
            json.dumps([*self.entries, entry]).encode(),
        )


def _an_older_cgr_edits(repo: Path, rel: str, text: str, tx_id: str) -> None:
    edit = _OlderCgrEdit(repo, rel, text, tx_id)
    with _an_older_cgr_holds_the_tree_lock(repo):
        edit.load()
        edit.apply()


def _ids(repo: Path) -> list[str]:
    return [str(entry.get(cs.EDIT_KEY_ID)) for entry in load_history(repo)]


def _an_upgraded_edit(repo: Path) -> str:
    tx = EditTransaction(repo)
    tx.stage("pkg/core.py", "def run():\n    return 0\n")
    assert tx.commit().applied
    return tx.transaction_id


def _commit_util(repo: Path, text: str) -> str:
    tx = EditTransaction(repo)
    tx.stage("pkg/util.py", f"def helper():\n    {text}\n")
    assert tx.commit().applied
    return tx.transaction_id


def _a_recorded_entry(tx_id: str) -> dict:
    return {
        cs.EDIT_KEY_ID: tx_id,
        cs.EDIT_KEY_FILES: [
            {
                cs.KEY_PATH: "pkg/__init__.py",
                cs.EDIT_KEY_BEFORE: _b64(b""),
                cs.EDIT_KEY_AFTER: _b64(f"# {tx_id}\n".encode()),
                cs.EDIT_KEY_MODE: None,
            }
        ],
    }


def test_sync_edit_clean_registration_and_tree_isolation(
    repo: Path, tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    # All .cgr-* constants are registered.
    names = {
        v
        for k, v in vars(cs).items()
        if k.endswith("_FILENAME") and isinstance(v, str) and v.startswith(".cgr-")
    }
    assert names - cs.CGR_STATE_FILENAMES == set()

    # Fresh install reports nothing adopted.
    notes: list[str] = []
    sink = logger.add(notes.append, level="DEBUG", format="{message}")
    try:
        d = prepare_state_dir(repo)
    finally:
        logger.remove(sink)
    assert d.is_dir()
    assert list(d.iterdir()) == []
    assert not any(
        n.startswith(ls.CHECKOUT_STATE_ADOPTED.split("{", 1)[0]) for n in notes
    )

    # Sync leaves working tree & git status clean, uses CGR_HOME, stays in sync.
    _sync(repo, mock_ingestor)
    assert _git(repo, "status", "--porcelain", "--untracked-files=all") == ""
    assert _state_in_tree(repo) == []
    assert state_dir(repo).is_relative_to(settings.CGR_HOME)
    assert (state_dir(repo) / cs.HASH_CACHE_FILENAME).is_file()
    mock_ingestor.reset_mock()
    assert _sync(repo, mock_ingestor).skipped_because_in_sync is True

    # Edit transaction keeps tree clean & preserves history across _delete_hash_cache.
    tx = EditTransaction(repo)
    tx.stage("pkg/util.py", "def helper():\n    return 2\n")
    assert tx.commit().applied
    assert (
        _git(repo, "status", "--porcelain", "--untracked-files=all")
        == " M pkg/util.py\n"
    )
    assert len(load_history(repo)) == 1
    _delete_hash_cache(repo)
    assert not (state_dir(repo) / cs.HASH_CACHE_FILENAME).exists()
    assert not (state_dir(repo) / cs.DIR_MTIMES_FILENAME).exists()
    assert len(load_history(repo)) == 1

    # Unrelated files stay untouched; two checkouts with same basename stay separate; symlinked checkout shares state.
    (repo / ".cgrignore").write_text("build/\n")
    (repo / ".cgr-notes.md").write_text("mine\n")
    _sync(repo, mock_ingestor)
    assert (repo / ".cgrignore").read_text() == "build/\n"
    assert (repo / ".cgr-notes.md").read_text() == "mine\n"

    first, second = tmp_path / "a" / "app", tmp_path / "b" / "app"
    for r in (first, second):
        r.mkdir(parents=True)
        _write_sources(r)
    _sync(first, mock_ingestor)
    assert state_dir(first) != state_dir(second)
    assert _sync(second, mock_ingestor).skipped_because_in_sync is False

    if sys.platform != cs.PLATFORM_WINDOWS:
        link = tmp_path / "link"
        link.symlink_to(repo, target_is_directory=True)
        assert state_dir(link) == state_dir(repo)
        assert _sync(link, mock_ingestor).skipped_because_in_sync is True

        # Symlink under a state filename is neither followed nor moved.
        r_sym = _mk_repo(tmp_path, "symstate")
        outside = tmp_path / "outside.txt"
        outside.write_text("not cgr's")
        (r_sym / cs.HASH_CACHE_FILENAME).symlink_to(outside)
        _sync(r_sym, mock_ingestor)
        assert outside.read_text() == "not cgr's"
        assert (r_sym / cs.HASH_CACHE_FILENAME).is_symlink()
        assert (state_dir(r_sym) / cs.HASH_CACHE_FILENAME).is_file()
        assert not (state_dir(r_sym) / cs.HASH_CACHE_FILENAME).is_symlink()


def test_read_only_checkout_and_unwritable_cgr_home(
    repo: Path,
    tmp_path: Path,
    mock_ingestor: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if sys.platform != cs.PLATFORM_WINDOWS and os.geteuid() != 0:
        dirs = [repo, *(p for p in repo.rglob("*") if p.is_dir())]
        for d in dirs:
            d.chmod(0o555)
        try:
            _sync(repo, mock_ingestor)
            mock_ingestor.reset_mock()
            second = _sync(repo, mock_ingestor)
        finally:
            for d in dirs:
                d.chmod(0o755)
        assert second.skipped_because_in_sync is True

    # Unwritable CGR_HOME warns, completes sync without writing in tree, and leaves older history in tree.
    r2 = _mk_repo(tmp_path, "unwritable")
    _an_older_cgr_edits(r2, "pkg/util.py", _UTIL_BY_AN_OLDER_CGR, "older-cgr")
    left = (r2 / cs.EDIT_HISTORY_FILENAME).read_bytes()
    blocked = tmp_path / "home-is-a-file"
    blocked.write_text("")
    monkeypatch.setattr(settings, "CGR_HOME", blocked)
    warnings = _warnings_during(lambda: _sync(r2, mock_ingestor))
    assert any(
        w.startswith(ls.CHECKOUT_STATE_DIR_UNAVAILABLE.split("{", 1)[0])
        for w in warnings
    )
    assert (r2 / cs.EDIT_HISTORY_FILENAME).read_bytes() == left
    assert _state_in_tree(r2) == sorted(
        [cs.EDIT_HISTORY_FILENAME, cs.EDIT_LOCK_FILENAME]
    )


def test_cgr_check_filters_all_state_and_temp_files_but_keeps_sources(
    repo: Path, tmp_path: Path
) -> None:
    # Every registered state filename (committed+edited, committed+deleted, untracked) & temp siblings are excluded.
    (repo / "pkg" / "sub").mkdir()
    for name in sorted(cs.CGR_STATE_FILENAMES):
        (repo / name).write_text("{}")
        (repo / "pkg" / name).write_text("{}")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "committed state")
    for name in sorted(cs.CGR_STATE_FILENAMES):
        (repo / name).write_text('{"rewritten": true}')
        (repo / "pkg" / name).unlink()
        (repo / "pkg" / "sub" / name).write_text("{}")
    for leftover in (
        f"{cs.HASH_CACHE_FILENAME}.0123456789abcdef{cs.TMP_EXTENSION}",
        f"{cs.EDIT_HISTORY_FILENAME}{cs.TMP_EXTENSION}",
    ):
        (repo / leftover).write_text("{")
    assert changed_since(repo, "HEAD") == ([], [])

    # `.cgrignore` and `.cgr-*.py` source files ARE reported.
    r2 = _mk_repo(tmp_path, "check_sources")
    (r2 / ".cgrignore").write_text("build/\n")
    (r2 / ".cgr-custom.py").write_text("def kept(): return 1\n")
    (r2 / "pkg" / ".cgr-helpers.py").write_text("def gone(): return 2\n")
    _git(r2, "add", "-A")
    _git(r2, "commit", "-qm", "sources")
    (r2 / ".cgrignore").write_text("build/\ndist/\n")
    (r2 / ".cgr-custom.py").write_text("def renamed(): return 1\n")
    (r2 / "pkg" / ".cgr-helpers.py").unlink()
    (r2 / ".cgr-added.py").write_text("def added(): return 1\n")
    assert changed_since(r2, "HEAD") == (
        [".cgr-added.py", ".cgr-custom.py", ".cgrignore"],
        ["pkg/.cgr-helpers.py"],
    )


def test_upgrade_migration_keeps_cache_incremental_history_and_mtimes(
    tmp_path: Path, mock_ingestor: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Upgrade stays in sync with legacy hash cache.
    r1 = _mk_repo(tmp_path, "upg1")
    _sync(r1, mock_ingestor)
    legacy = _as_an_older_cgr_left_it(r1)
    mock_ingestor.reset_mock()
    assert _sync(r1, mock_ingestor).skipped_because_in_sync is True
    assert _state_in_tree(r1) == []
    assert (state_dir(r1) / cs.HASH_CACHE_FILENAME).read_bytes() == legacy[
        cs.HASH_CACHE_FILENAME
    ]

    # 2. Upgrade reparses only edited file.
    r2 = _mk_repo(tmp_path, "upg2")
    store = _StatefulIngestor()
    _sync(r2, store)
    _as_an_older_cgr_left_it(r2)
    edited = r2 / "pkg" / "core.py"
    edited.write_text(SOURCES["pkg/core.py"] + "# edited\n")
    later = (r2 / cs.HASH_CACHE_FILENAME).stat().st_mtime + 5
    os.utime(edited, (later, later))
    assert _sync(r2, store)._reparsed_file_keys == {"pkg/core.py"}
    assert _state_in_tree(r2) == []

    # 3. Upgrade keeps edit history while leaving legacy lock in tree.
    r3 = _mk_repo(tmp_path, "upg3")
    _commit_util(r3, "return 2")
    hist = load_history(r3)
    _as_an_older_cgr_left_it(r3)
    assert load_history(r3) == hist
    assert _state_in_tree(r3) == [cs.EDIT_LOCK_FILENAME]

    # 4. Every _MOVED_AS_IS preserves bytes+mtime, registered-later moves, CGR_HOME beats stale tree copy.
    r4 = _mk_repo(tmp_path, "upg4")
    for name in _MOVED_AS_IS:
        left = r4 / name
        left.write_bytes(b'{"kept": true}')
        os.utime(left, (1_700_000_000, 1_700_000_000))
        moved = state_file(r4, name)
        assert moved.read_bytes() == b'{"kept": true}'
        assert moved.stat().st_mtime == 1_700_000_000
        assert not left.exists()
    later_name = ".cgr-registered-later"
    monkeypatch.setattr(
        cs, "CGR_STATE_FILENAMES", cs.CGR_STATE_FILENAMES | {later_name}
    )
    (r4 / later_name).write_text("x")
    assert (prepare_state_dir(r4) / later_name).read_text() == "x"
    assert _state_in_tree(r4) == []
    # Stale tree copy is discarded when CGR_HOME already has state.
    kept = state_file(r4, cs.HASH_CACHE_FILENAME)
    kept.write_text('{"pkg/util.py": "current"}')
    (r4 / cs.HASH_CACHE_FILENAME).write_text('{"pkg/util.py": "stale"}')
    prepare_state_dir(r4)
    assert kept.read_text() == '{"pkg/util.py": "current"}'
    assert _state_in_tree(r4) == []


def test_adoption_cross_device_ro_tree_races_and_disk_full(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Cross-device EXDEV copy preserves mtime.
    r1 = _mk_repo(tmp_path, "exdev")
    left = _left_in_tree(r1)
    with monkeypatch.context() as mp:
        _replace_fails_for(left, OSError(errno.EXDEV, "xdev"), mp)
        moved = state_file(r1, cs.HASH_CACHE_FILENAME)
    assert moved.read_bytes() == b'{"kept": true}'
    assert moved.stat().st_mtime == 1_700_000_000
    assert not left.exists()
    assert sorted(p.name for p in moved.parent.iterdir()) == [cs.HASH_CACHE_FILENAME]

    # 2. Read-only tree keeps tree copy and subsequent runs keep current CGR_HOME copy.
    r2 = _mk_repo(tmp_path, "rotree")
    left2 = _left_in_tree(r2)
    real_unlink = Path.unlink
    with monkeypatch.context() as mp:
        _replace_fails_for(left2, PermissionError(errno.EACCES, "ro"), mp)
        mp.setattr(
            Path,
            "unlink",
            lambda p, missing_ok=False: (
                (_ for _ in ()).throw(PermissionError(errno.EACCES, "ro"))
                if p == left2
                else real_unlink(p, missing_ok=missing_ok)
            ),
        )
        moved2 = state_file(r2, cs.HASH_CACHE_FILENAME)
        moved2.write_text('{"kept": "since"}')
        prepare_state_dir(r2)
    assert left2.read_bytes() == b'{"kept": true}'
    assert moved2.read_text() == '{"kept": "since"}'

    # 3. Concurrent process moving first produces no error or warning.
    r3 = _mk_repo(tmp_path, "raced")
    left3 = _left_in_tree(r3)
    target3 = state_dir(r3) / cs.HASH_CACHE_FILENAME
    real_copy2 = shutil.copy2
    notes: list[str] = []
    sink = logger.add(notes.append, level="INFO", format="{message}")
    try:
        with monkeypatch.context() as mp:

            def _raced(src, dst):
                if Path(src) == left3:
                    os.replace(left3, target3)
                return real_copy2(src, dst)

            mp.setattr("codebase_rag.checkout_state.shutil.copy2", _raced)
            prepare_state_dir(r3)
    finally:
        logger.remove(sink)
    assert target3.read_bytes() == b'{"kept": true}'
    assert not left3.exists()
    assert not any(
        n.startswith(
            (
                ls.CHECKOUT_STATE_ADOPTED.split("{", 1)[0],
                ls.CHECKOUT_STATE_ADOPT_FAILED.split("{", 1)[0],
            )
        )
        for n in notes
    )

    # 4. Disk full and lost destination keep tree copy, leave no temps, warn.
    for tag, patch_target, exc in (
        (
            "enospc",
            "codebase_rag.checkout_state.shutil.copy2",
            OSError(errno.ENOSPC, "full"),
        ),
        (
            "enoent",
            "codebase_rag.checkout_state.os.link",
            FileNotFoundError(errno.ENOENT, "gone"),
        ),
    ):
        rx = _mk_repo(tmp_path, tag)
        lx = _left_in_tree(rx)
        with monkeypatch.context() as mp:

            def _fail(*a, _e=exc, **kw):
                if len(a) >= 2 and isinstance(a[1], (str, Path)) and tag == "enospc":
                    Path(a[1]).write_bytes(b"{")
                raise _e

            mp.setattr(patch_target, _fail)
            w = _warnings_during(lambda: prepare_state_dir(rx))
        assert lx.read_bytes() == b'{"kept": true}'
        assert list(state_dir(rx).iterdir()) == []
        assert any(
            m.startswith(ls.CHECKOUT_STATE_ADOPT_FAILED.split("{", 1)[0]) for m in w
        )


def test_published_state_never_overwritten_with_or_without_hard_links(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Normal, EXDEV, and no-hard-links races against concurrent publication.
    for mode in ("normal", "exdev", "nolink"):
        r = _mk_repo(tmp_path, f"pub_{mode}")
        left = _left_in_tree(r)
        target = state_dir(r) / cs.HASH_CACHE_FILENAME
        with monkeypatch.context() as mp:
            if mode == "exdev":
                _replace_fails_for(left, OSError(errno.EXDEV, "xdev"), mp)
            elif mode == "nolink":
                _no_hard_links(mp)
            fired = _published_after_the_check(target, mp)
            prepare_state_dir(r)
        assert fired
        assert target.read_bytes() == _CURRENT
        assert not left.exists()
        assert sorted(p.name for p in target.parent.iterdir()) == [target.name]

    # No-hard-links uncontested move succeeds with mtime; disk-full keeps tree copy.
    r_ok = _mk_repo(tmp_path, "nl_ok")
    left_ok = _left_in_tree(r_ok)
    with monkeypatch.context() as mp:
        _no_hard_links(mp)
        moved = state_file(r_ok, cs.HASH_CACHE_FILENAME)
    assert moved.read_bytes() == b'{"kept": true}'
    assert moved.stat().st_mtime == 1_700_000_000
    assert not left_ok.exists()

    r_full = _mk_repo(tmp_path, "nl_full")
    left_full = _left_in_tree(r_full)
    with monkeypatch.context() as mp:
        _no_hard_links(mp)
        mp.setattr(
            "codebase_rag.checkout_state.shutil.copyfileobj",
            lambda *_: (_ for _ in ()).throw(OSError(errno.ENOSPC, "full")),
        )
        w = _warnings_during(lambda: prepare_state_dir(r_full))
    assert left_full.read_bytes() == b'{"kept": true}'
    assert list(state_dir(r_full).iterdir()) == []
    assert any(m.startswith(ls.CHECKOUT_STATE_ADOPT_FAILED.split("{", 1)[0]) for m in w)

    # Failed copystat after concurrent os.replace never deletes published state.
    r_cs = _mk_repo(tmp_path, "nl_cs")
    left_cs = _left_in_tree(r_cs)
    target_cs = state_dir(r_cs) / cs.HASH_CACHE_FILENAME
    real_copystat = shutil.copystat
    with monkeypatch.context() as mp:
        _no_hard_links(mp)

        def _pub_then_fail(src: Path, dst: Path, **kw: bool) -> None:
            if Path(dst) != target_cs:
                real_copystat(src, dst, **kw)
                return
            fresh = target_cs.with_name(f"{target_cs.name}.sync")
            fresh.write_bytes(_PUBLISHED)
            os.replace(fresh, target_cs)
            raise OSError(errno.EIO, "io")

        mp.setattr("codebase_rag.checkout_state.shutil.copystat", _pub_then_fail)
        prepare_state_dir(r_cs)
    assert target_cs.read_bytes() == _PUBLISHED
    assert left_cs.read_bytes() == b'{"kept": true}'


def test_legacy_tree_edit_lock_exclusion_and_failure_modes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Older cgr holding tree lock blocks commits across EXDEV, after earlier upgrade, and preserves its history entry.
    r1 = _mk_repo(tmp_path, "lock1")
    lock1 = r1 / cs.EDIT_LOCK_FILENAME
    lock1.touch()
    ino_before = lock1.stat().st_ino
    prepare_state_dir(r1)
    assert _commit_util(r1, "return 2")
    assert lock1.stat().st_ino == ino_before
    assert _state_in_tree(r1) == [cs.EDIT_LOCK_FILENAME]

    hist1 = r1 / cs.EDIT_HISTORY_FILENAME
    hist1.write_text(json.dumps([_a_recorded_entry("before-upgrade")]))
    with monkeypatch.context() as mp:
        _replace_fails_for(lock1, OSError(errno.EXDEV, "xdev"), mp)
        with _an_older_cgr_holds_the_tree_lock(r1):
            w, out = _commit_in_background(r1, "def helper():\n    return 3\n")
            assert _waits(w)
            entries = json.loads(hist1.read_text()) if hist1.is_file() else []
            hist1.write_text(json.dumps([*entries, _a_recorded_entry("older-cgr")]))
    assert _finishes(w)
    assert out[0].applied
    assert "older-cgr" in _ids(r1)
    assert out[0].transaction_id == _ids(r1)[-1]

    # 2. Directory at tree lock path is ignored; CGR_HOME lock excludes without creating tree lock.
    r2 = _mk_repo(tmp_path, "lock2")
    (r2 / cs.EDIT_LOCK_FILENAME).mkdir()
    assert _commit_util(r2, "return 2")
    assert (r2 / cs.EDIT_LOCK_FILENAME).is_dir()

    r3 = _mk_repo(tmp_path, "lock3")
    home_lock = prepare_state_dir(r3) / cs.EDIT_LOCK_FILENAME
    with home_lock.open("ab") as handle:
        _lock_file(handle)
        try:
            w3, out3 = _commit_in_background(r3, "def helper():\n    return 2\n")
            assert _waits(w3)
        finally:
            _unlock_file(handle)
    assert _finishes(w3)
    assert out3[0].applied
    assert _state_in_tree(r3) == []

    # 3. Unreadable tree lock stops commit & undo; vanishing tree lock counts as none.
    r4 = _mk_repo(tmp_path, "lock4")
    edited = _commit_util(r4, "return 2")
    lock4 = r4 / cs.EDIT_LOCK_FILENAME
    lock4.touch()
    real_open = Path.open
    with monkeypatch.context() as mp:
        mp.setattr(
            Path,
            "open",
            lambda p, *a, **kw: (
                (_ for _ in ()).throw(PermissionError(errno.EACCES, "denied"))
                if p == lock4
                else real_open(p, *a, **kw)
            ),
        )
        tx = EditTransaction(r4)
        tx.stage("pkg/util.py", "def helper():\n    return 9\n")
        with pytest.raises(OSError, match=cs.EDIT_LOCK_FILENAME):
            tx.commit()
        with pytest.raises(OSError, match=cs.EDIT_LOCK_FILENAME):
            undo_last(r4)
    assert _ids(r4) == [edited]

    with monkeypatch.context() as mp:

        def _vanish(p: Path, *a: str, **kw: str) -> IO:
            if p == lock4:
                lock4.unlink()
            return real_open(p, *a, **kw)

        mp.setattr(Path, "open", _vanish)
        assert _commit_util(r4, "return 3")


def test_older_cgr_concurrent_edits_verify_merge_undo_and_aging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Older edit after move is merged and undone first; sync during older edit keeps entry.
    r1 = _mk_repo(tmp_path, "m1")
    kept = _an_upgraded_edit(r1)
    _an_older_cgr_edits(r1, "pkg/util.py", _UTIL_BY_AN_OLDER_CGR, "older-cgr")
    copy = (r1 / cs.EDIT_HISTORY_FILENAME).read_bytes()
    prepare_state_dir(r1)
    assert _ids(r1) == [kept, "older-cgr"]
    # Re-migrating identical copy adds nothing; undo reverses older-cgr first and leaves only tree lock.
    (r1 / cs.EDIT_HISTORY_FILENAME).write_bytes(copy)
    prepare_state_dir(r1)
    assert _ids(r1) == [kept, "older-cgr"]
    undone = undo_last(r1)
    assert [o.transaction_id for o in undone] == ["older-cgr"]
    assert (r1 / "pkg" / "util.py").read_text() == SOURCES["pkg/util.py"]
    assert _state_in_tree(r1) == [cs.EDIT_LOCK_FILENAME]
    # Putting back git-restored copy does not resurrect undone edit.
    (r1 / cs.EDIT_HISTORY_FILENAME).write_bytes(copy)
    prepare_state_dir(r1)
    assert _ids(r1) == [kept]

    # 2. Interleaved sync while older cgr holds lock & edits.
    r2 = _mk_repo(tmp_path, "m2")
    _an_older_cgr_edits(r2, "pkg/core.py", "def run():\n    return 0\n", "earlier")
    edit2 = _OlderCgrEdit(r2, "pkg/util.py", _UTIL_BY_AN_OLDER_CGR, "older-cgr")
    with _an_older_cgr_holds_the_tree_lock(r2):
        edit2.load()
        prepare_state_dir(r2)
        edit2.apply()
    prepare_state_dir(r2)
    assert _ids(r2) == ["earlier", "older-cgr"]

    # 3. Verify callback conflict + wait when older cgr creates tree lock + clean verify leaves no tree lock.
    r3 = _mk_repo(tmp_path, "m3")
    tx_ok = EditTransaction(r3)
    tx_ok.stage("pkg/util.py", "def helper():\n    return 2\n")
    assert tx_ok.commit(lambda _t: True).applied
    assert _state_in_tree(r3) == []

    tx_conf = EditTransaction(r3)
    tx_conf.stage("pkg/util.py", "def helper():\n    return 3\n")
    with pytest.raises(TransactionConflict):
        tx_conf.commit(
            lambda _t: (
                _an_older_cgr_edits(
                    r3, "pkg/util.py", _UTIL_BY_AN_OLDER_CGR, "older-v"
                ),
                True,
            )[1]
        )
    assert (r3 / "pkg" / "util.py").read_text() == _UTIL_BY_AN_OLDER_CGR

    r4 = _mk_repo(tmp_path, "m4")
    verifying, locked = threading.Event(), threading.Event()
    out4: list[TransactionOutcome] = []

    def _vcommit() -> None:
        tx = EditTransaction(r4)
        tx.stage("pkg/util.py", "def helper():\n    return 2\n")
        out4.append(tx.commit(lambda _t: (verifying.set(), locked.wait(60))[1]))

    w4 = threading.Thread(target=_vcommit, daemon=True)
    w4.start()
    assert verifying.wait(60)
    with _an_older_cgr_holds_the_tree_lock(r4):
        locked.set()
        assert _waits(w4)
    assert _finishes(w4)
    assert out4[0].applied

    # 4. Appending to git-restored / unremovable history + aging past EDIT_HISTORY_LIMIT.
    r5 = _mk_repo(tmp_path, "m5")
    id_a = _an_upgraded_edit(r5)
    restored_a = (state_dir(r5) / cs.EDIT_HISTORY_FILENAME).read_bytes()
    id_x = _commit_util(r5, "return 2")
    assert not (state_dir(r5) / cs.EDIT_HISTORY_LEDGER_FILENAME).exists()
    (r5 / cs.EDIT_HISTORY_FILENAME).write_bytes(restored_a)
    _an_older_cgr_edits(r5, "pkg/__init__.py", "V = 1\n", "older-b")
    prepare_state_dir(r5)
    assert _ids(r5) == [id_a, id_x, "older-b"]
    assert [o.transaction_id for o in undo_last(r5, 2)] == ["older-b", id_x]

    # Unremovable tree history: later append merges, undone entry stays gone.
    r6 = _mk_repo(tmp_path, "m6")
    k6 = _an_upgraded_edit(r6)
    _an_older_cgr_edits(r6, "pkg/util.py", _UTIL_BY_AN_OLDER_CGR, "undone")
    real_unlink = Path.unlink
    with monkeypatch.context() as mp:
        mp.setattr(
            Path,
            "unlink",
            lambda p, missing_ok=False: (
                (_ for _ in ()).throw(PermissionError(errno.EACCES, "busy"))
                if p == r6 / cs.EDIT_HISTORY_FILENAME
                else real_unlink(p, missing_ok=missing_ok)
            ),
        )
        prepare_state_dir(r6)
        undo_last(r6)
    _an_older_cgr_edits(r6, "pkg/__init__.py", "V = 2\n", "later")
    prepare_state_dir(r6)
    assert _ids(r6) == [k6, "later"]

    # Aged-out entries past EDIT_HISTORY_LIMIT do not come back from tree copy.
    r7 = _mk_repo(tmp_path, "m7")
    with monkeypatch.context() as mp:
        mp.setattr(cs, "EDIT_HISTORY_LIMIT", 2)
        aged = _commit_util(r7, "return 2")
        snap = (state_dir(r7) / cs.EDIT_HISTORY_FILENAME).read_bytes()
        _an_upgraded_edit(r7)
        _an_older_cgr_edits(r7, "pkg/__init__.py", "V = 2\n", "older-7")
        prepare_state_dir(r7)
        (r7 / cs.EDIT_HISTORY_FILENAME).write_bytes(snap)
        prepare_state_dir(r7)
    assert aged not in _ids(r7)


def test_malformed_deep_locked_and_unwritable_history_resilience(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _deep(n: int = 1200) -> list:
        v: list = []
        for _ in range(n):
            v = [v]
        return v

    # Malformed tree histories (list id, 100k brackets, too-deep verification, bad record, path escape) never fail sync.
    r1 = _mk_repo(tmp_path, "bad_tree")
    kept = _an_upgraded_edit(r1)
    bad_payloads = [
        json.dumps([{cs.EDIT_KEY_ID: ["not", "an", "id"]}]),
        "[" * 100_000 + "]" * 100_000,
        json.dumps([{cs.EDIT_KEY_ID: "bad", cs.EDIT_KEY_FILES: ["not-an-object"]}]),
        json.dumps(
            [
                {
                    cs.EDIT_KEY_ID: "esc",
                    cs.EDIT_KEY_FILES: [
                        {
                            cs.KEY_PATH: "../outside.py",
                            cs.EDIT_KEY_BEFORE: None,
                            cs.EDIT_KEY_AFTER: _b64(b"x=1\n"),
                        }
                    ],
                }
            ]
        ),
    ]
    for payload in bad_payloads:
        (r1 / cs.EDIT_HISTORY_FILENAME).write_text(payload)
        prepare_state_dir(r1)
        assert _ids(r1) == [kept]
    # Entry nested too deep to re-encode.
    _an_older_cgr_edits(r1, "pkg/util.py", _UTIL_BY_AN_OLDER_CGR, "deep")
    entries = json.loads((r1 / cs.EDIT_HISTORY_FILENAME).read_text())
    entries[0][cs.EDIT_KEY_VERIFICATION] = _deep()
    (r1 / cs.EDIT_HISTORY_FILENAME).write_text(json.dumps(entries))
    prepare_state_dir(r1)
    assert _ids(r1) == [kept]

    # Malformed or too-deep CGR_HOME history is never rewritten and keeps tree history intact.
    for tag, make_bad in (
        ("dict_id", lambda _p: json.dumps([{cs.EDIT_KEY_ID: {"not": "id"}}]).encode()),
        (
            "deep_home",
            lambda p: json.dumps(
                [{**json.loads(p.read_text())[0], cs.EDIT_KEY_VERIFICATION: _deep()}]
            ).encode(),
        ),
    ):
        rx = _mk_repo(tmp_path, tag)
        _an_upgraded_edit(rx)
        h = state_dir(rx) / cs.EDIT_HISTORY_FILENAME
        bad_bytes = make_bad(h)
        h.write_bytes(bad_bytes)
        _an_older_cgr_edits(rx, "pkg/util.py", _UTIL_BY_AN_OLDER_CGR, "older")
        prepare_state_dir(rx)
        assert h.read_bytes() == bad_bytes
        assert (rx / cs.EDIT_HISTORY_FILENAME).is_file()

    # Sync never waits for held edit lock; unwritable CGR_HOME history warns & keeps tree copy; commit fails & retries in order.
    r3 = _mk_repo(tmp_path, "sync_nowait")
    k3 = _an_upgraded_edit(r3)
    _an_older_cgr_edits(r3, "pkg/util.py", _UTIL_BY_AN_OLDER_CGR, "older-3")
    with (state_dir(r3) / cs.EDIT_LOCK_FILENAME).open("ab") as handle:
        _lock_file(handle)
        try:
            t = threading.Thread(target=prepare_state_dir, args=(r3,))
            t.start()
            assert _finishes(t)
            assert (r3 / cs.EDIT_HISTORY_FILENAME).is_file()
        finally:
            _unlock_file(handle)

    target_h = state_dir(r3) / cs.EDIT_HISTORY_FILENAME
    real_replace = os.replace
    with monkeypatch.context() as mp:
        mp.setattr(
            "codebase_rag.checkout_state.os.replace",
            lambda s, d: (
                (_ for _ in ()).throw(OSError(errno.ENOSPC, "full"))
                if Path(d) == target_h
                else real_replace(s, d)
            ),
        )
        w = _warnings_during(lambda: prepare_state_dir(r3))
    assert any(
        m.startswith(ls.CHECKOUT_STATE_HISTORY_PENDING.split("{", 1)[0]) for m in w
    )
    assert (r3 / cs.EDIT_HISTORY_FILENAME).is_file()

    real_write = checkout_state.write_history
    fails = [OSError(errno.ENOSPC, "full")]
    with monkeypatch.context() as mp:
        mp.setattr(
            checkout_state,
            "write_history",
            lambda rp, es: (
                (_ for _ in ()).throw(fails.pop()) if fails else real_write(rp, es)
            ),
        )
        tx = EditTransaction(r3)
        tx.stage("pkg/__init__.py", "V = 2\n")
        with pytest.raises(OSError):
            tx.commit()
        assert (r3 / "pkg" / "__init__.py").read_text() == ""
        retry = EditTransaction(r3)
        retry.stage("pkg/__init__.py", "V = 2\n")
        assert retry.commit().applied
    assert _ids(r3) == [k3, "older-3", retry.transaction_id]


def test_single_file_root_discovery_cgr_home_legacy_and_reused_path(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    parsers, queries = load_parsers()

    # 1. CGR_HOME cache marks ancestor root without .git.
    plain = tmp_path / "plain"
    plain.mkdir()
    _write_sources(plain)
    _sync(plain, mock_ingestor)
    assert (
        GraphUpdater(
            ingestor=mock_ingestor,
            repo_path=plain / "pkg" / "util.py",
            parsers=parsers,
            queries=queries,
        ).repo_path
        == plain.resolve()
    )

    # 2. Legacy in-tree hash cache still marks root before upgrade.
    leg = tmp_path / "legacy"
    leg.mkdir()
    _write_sources(leg)
    (leg / cs.HASH_CACHE_FILENAME).write_text("{}")
    assert (
        GraphUpdater(
            ingestor=MagicMock(),
            repo_path=leg / "pkg" / "util.py",
            parsers=parsers,
            queries=queries,
        ).repo_path
        == leg.resolve()
    )

    # 3. Reused path with nested .git roots at nested checkout, not stale outer CGR_HOME cache.
    reused = tmp_path / "reused"
    reused.mkdir()
    _write_sources(reused)
    _sync(reused, mock_ingestor)
    shutil.rmtree(reused)
    nested = reused / "lib"
    (nested / "pkg").mkdir(parents=True)
    (nested / cs.GIT_DIR_NAME).mkdir()
    (nested / "pkg" / "mod.py").write_text("def run(): return 1\n")
    assert (state_dir(reused) / cs.HASH_CACHE_FILENAME).is_file()
    assert (
        GraphUpdater(
            ingestor=MagicMock(),
            repo_path=nested / "pkg" / "mod.py",
            parsers=parsers,
            queries=queries,
        ).repo_path
        == nested.resolve()
    )
