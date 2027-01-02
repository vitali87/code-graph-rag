"""Issue #2441: one sync of a checkout at a time."""

from __future__ import annotations

import errno
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import MagicMock, patch

import click
import pytest
from loguru import logger
from typer.testing import CliRunner
from watchdog.events import FileModifiedEvent, FileSystemEvent

from codebase_rag import constants as cs
from codebase_rag import exceptions as ex
from codebase_rag import logs as ls
from codebase_rag import sync_lock
from codebase_rag.checkout_state import state_dir
from codebase_rag.cli import app
from codebase_rag.config import settings
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.mcp.tools import MCPToolsRegistry
from codebase_rag.parser_loader import load_parsers
from codebase_rag.sync_lock import (
    SyncInProgressError,
    SyncLockError,
    SyncLockUnavailableError,
    UnsafeSyncLockError,
    repo_sync_lock,
)
from codebase_rag.tests.engine_modes import not_compared
from codebase_rag.watch import CodeChangeEventHandler, _initial_scan

runner = CliRunner()

_HOLDER = """
import os, sys
from pathlib import Path
from codebase_rag.sync_lock import repo_sync_lock
with repo_sync_lock(Path(sys.argv[1]), sys.argv[2]):
    print("held", os.getpid(), flush=True)
    sys.stdin.readline()
"""

_HOLDER_AFTER_STATE_MOVE = """
import os, sys
from pathlib import Path
from codebase_rag.checkout_state import prepare_state_dir
from codebase_rag.sync_lock import repo_sync_lock
repo = Path(sys.argv[1])
with repo_sync_lock(repo, sys.argv[2]):
    prepare_state_dir(repo)
    print("held", os.getpid(), flush=True)
    sys.stdin.readline()
"""

_CONTENDER = """
import sys
from pathlib import Path
from codebase_rag.sync_lock import SyncInProgressError, repo_sync_lock
try:
    with repo_sync_lock(Path(sys.argv[1]), "contender"):
        print("acquired", flush=True)
except SyncInProgressError:
    print("refused", flush=True)
"""


@dataclass
class _Holder:
    process: subprocess.Popen[str]
    pid: int


@contextmanager
def _held_elsewhere(
    repo: Path, project: str, script: str = _HOLDER
) -> Iterator[_Holder]:
    env = {**os.environ, "CGR_HOME": str(settings.CGR_HOME)}
    holder = subprocess.Popen(
        [sys.executable, "-c", script, str(repo), project],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding=cs.ENCODING_UTF8,
        env=env,
    )
    assert holder.stdout is not None
    assert holder.stdin is not None
    try:
        started, _, pid = holder.stdout.readline().strip().partition(" ")
        if started != "held":
            holder.kill()
            _, err = holder.communicate(timeout=10)
            pytest.fail(f"lock holder did not start: {err}")
        yield _Holder(holder, int(pid))
    finally:
        if holder.poll() is None:
            holder.stdin.close()
            holder.wait(timeout=10)


@contextmanager
def _held_by_another_thread(repo: Path, project: str) -> Iterator[None]:
    taken, release = threading.Event(), threading.Event()

    def hold() -> None:
        with repo_sync_lock(repo, project):
            taken.set()
            release.wait(10)

    thread = threading.Thread(target=hold, daemon=True)
    thread.start()
    assert taken.wait(10)
    try:
        yield
    finally:
        release.set()
        thread.join(10)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "click"
    root.mkdir()
    (root / "core.py").write_text("def main():\n    return helper()\n")
    (root / "util.py").write_text("def helper():\n    return 1\n")
    return root


@pytest.fixture
def cli_sync() -> Iterator[MagicMock]:
    with (
        patch("codebase_rag.cli.connect_memgraph") as connect,
    ):
        yield connect


def _lock_path(repo: Path) -> Path:
    return state_dir(repo) / cs.SYNC_LOCK_FILENAME


def _updater(repo: Path, ingestor: MagicMock, project: str = "click") -> GraphUpdater:
    parsers, queries = load_parsers()
    return GraphUpdater(
        ingestor=ingestor,
        repo_path=repo,
        parsers=parsers,
        queries=queries,
        project_name=project,
    )


def _record(pid: int, project: str = "click") -> bytes:
    return f"{pid}\n{project}\n".encode(cs.ENCODING_UTF8)


@contextmanager
def _lock_still_held(
    repo: Path, record: bytes, refusals: int | None = None
) -> Iterator[MagicMock]:
    lock_path = _lock_path(repo)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path.write_bytes(record)
    real_try_lock = sync_lock._try_lock
    refused: list[int] = []

    def try_lock(fd: int) -> bool:
        if refusals is None or len(refused) < refusals:
            refused.append(fd)
            return False
        return real_try_lock(fd)

    with patch("codebase_rag.sync_lock._try_lock", side_effect=try_lock) as attempts:
        yield attempts


def _contend_elsewhere(repo: Path) -> str:
    done = subprocess.run(
        [sys.executable, "-c", _CONTENDER, str(repo)],
        capture_output=True,
        text=True,
        encoding=cs.ENCODING_UTF8,
        env={**os.environ, "CGR_HOME": str(settings.CGR_HOME)},
        timeout=60,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    return done.stdout.split()[-1]


def _competing_sync(repo: Path) -> str:
    outcome: list[str] = []

    def attempt() -> None:
        try:
            with repo_sync_lock(repo, "competitor"):
                outcome.append("acquired")
        except SyncInProgressError:
            outcome.append("refused")

    t = threading.Thread(target=attempt, daemon=True)
    t.start()
    t.join(10)
    return outcome[0]


def _rules_handler(
    repo: Path, updater: GraphUpdater, *, owed: bool
) -> CodeChangeEventHandler:
    class _RulesChanged:
        def __init__(self) -> None:
            self.repo_path = repo
            self.inputs = frozenset({repo / ".git" / "index"})

        def changed_by(self, event: FileSystemEvent, paths: list[Path]) -> bool:
            return True

        def reload(self) -> bool:
            return True

        def build_updater(self) -> GraphUpdater:
            return updater

    handler = CodeChangeEventHandler(
        updater, debounce_seconds=0, ignore_rules=_RulesChanged()
    )
    handler._needs_full_rebuild = owed
    return handler


def test_exclusion_reentry_release_other_checkout_and_single_file(
    repo: Path, tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    # 1. Second process refused naming pid/project/repo before writing; another checkout is not blocked.
    other = tmp_path / "other"
    other.mkdir()
    (other / "a.py").write_text("def a(): pass\n")
    with _held_elsewhere(repo, "click__a4231746") as holder:
        _target = _updater(repo, mock_ingestor)
        with pytest.raises(SyncInProgressError) as refused:
            _target.run()
        msg = str(refused.value)
        assert str(holder.pid) in msg
        assert "click__a4231746" in msg
        assert str(repo) in msg
        mock_ingestor.ensure_node_batch.assert_not_called()
        assert not (state_dir(repo) / cs.HASH_CACHE_FILENAME).exists()
        _updater(other, MagicMock(), project="other").run()

    # 2. Refused after holder moves legacy tree state; legacy tree lock stays put.
    r_leg = tmp_path / "legacy_lock"
    r_leg.mkdir()
    (r_leg / "core.py").write_text("def f(): return 1\n")
    (r_leg / cs.HASH_CACHE_FILENAME).write_text("{}")
    (r_leg / cs.SYNC_LOCK_FILENAME).write_text("")
    with _held_elsewhere(
        r_leg, "click__a4231746", script=_HOLDER_AFTER_STATE_MOVE
    ) as holder:
        assert (state_dir(r_leg) / cs.HASH_CACHE_FILENAME).is_file()
        _target = _updater(r_leg, MagicMock())
        with pytest.raises(SyncInProgressError) as refused:
            _target.run()
        assert str(holder.pid) in str(refused.value)
    assert (r_leg / cs.SYNC_LOCK_FILENAME).is_file()

    # 3. Same-process thread refused; re-entry on same thread succeeds; failed run & killed holder release lock.
    with _held_by_another_thread(repo, "click"):
        _target = _updater(repo, mock_ingestor)
        with pytest.raises(SyncInProgressError):
            _target.run()
    with repo_sync_lock(repo, "click"):
        _updater(repo, mock_ingestor).run()
    mock_ingestor.ensure_node_batch.assert_called()

    # Single-file run takes project root's lock.
    pkg = repo / "pkg"
    pkg.mkdir()
    target = pkg / "mod.py"
    target.write_text("def f(): return 1\n")
    single = _updater(target, MagicMock())
    assert single._single_file is not None
    with _held_elsewhere(repo, "click"):
        with pytest.raises(SyncInProgressError):
            single.run()
    assert not _lock_path(pkg).exists()
    assert not _lock_path(target).exists()

    # Failure releases lock; SIGKILL releases lock.
    boom_ing = MagicMock()
    boom_ing.ensure_node_batch.side_effect = RuntimeError("boom")
    _target = _updater(repo, boom_ing)
    with pytest.raises(RuntimeError, match="boom"):
        _target.run()
    with repo_sync_lock(repo, "click"):
        pass

    kill_ing = MagicMock()
    with _held_elsewhere(repo, "click") as holder:
        os.kill(holder.pid, getattr(signal, "SIGKILL", signal.SIGTERM))
        holder.process.wait(timeout=10)
        _updater(repo, kill_ing).run()
    kill_ing.ensure_node_batch.assert_called()


def test_cli_start_index_and_clean_locking(
    repo: Path, tmp_path: Path, cli_sync: MagicMock
) -> None:
    out_dir = tmp_path / "out"
    with _held_elsewhere(repo, "click__a4231746") as holder:
        for extra in (
            ["--update-graph"],
            ["--update-graph", "--clean", "--yes"],
            ["--clean", "--yes"],
        ):
            res = runner.invoke(
                app,
                [
                    "start",
                    "--repo-path",
                    str(repo),
                    "--no-start-stack",
                    "--no-embeddings",
                    *extra,
                ],
            )
            txt = " ".join(click.unstyle(res.output).split())
            assert res.exit_code == 1
            assert str(holder.pid) in txt
            assert "click__a4231746" in txt
            assert "Traceback" not in txt
        idx_res = runner.invoke(
            app, ["index", "--repo-path", str(repo), "-o", str(out_dir)]
        )
        idx_txt = " ".join(click.unstyle(idx_res.output).split())
        assert idx_res.exit_code == 1
        assert str(holder.pid) in idx_txt
        assert "Traceback" not in idx_txt
    cli_sync.assert_not_called()
    assert not list(out_dir.rglob("*.bin"))

    # `start --clean` holds lock across embeddings and cache cleanup, then releases.
    during: dict[str, str] = {}
    with (
        patch(
            "codebase_rag.cli.clear_all_embeddings",
            side_effect=lambda: during.setdefault("emb", _competing_sync(repo)),
        ),
        patch(
            "codebase_rag.cli._delete_hash_cache",
            side_effect=lambda _: during.setdefault("cache", _competing_sync(repo)),
        ),
    ):
        clean_res = runner.invoke(
            app,
            [
                "start",
                "--repo-path",
                str(repo),
                "--no-start-stack",
                "--no-embeddings",
                "--clean",
                "--yes",
            ],
        )
    assert clean_res.exit_code == 0, clean_res.output
    assert during == {"emb": "refused", "cache": "refused"}
    assert _competing_sync(repo) == "acquired"


@pytest.mark.anyio
@pytest.mark.parametrize("anyio_backend", ["asyncio"])
async def test_mcp_update_and_index_refused_while_sync_runs(repo: Path) -> None:
    registry = MCPToolsRegistry(project_root=str(repo), ingestor=MagicMock())
    with (
        _held_elsewhere(repo, "click__a4231746") as holder,
        patch("codebase_rag.mcp.tools.GraphUpdater") as updater_cls,
    ):
        upd = await registry.update_repository()
        idx = await registry.index_repository()

    assert str(holder.pid) in upd
    assert str(holder.pid) in idx
    updater_cls.assert_not_called()
    registry.ingestor.execute_write.assert_not_called()
    registry.ingestor.delete_project.assert_not_called()


def test_waiting_lock_reingest_watcher_scan_and_rules_change(
    repo: Path, mock_ingestor: MagicMock
) -> None:
    # 1. Scoped reingest waits until holder releases.
    started_at: list[float] = []
    with patch.object(
        GraphUpdater,
        "_reingest_split",
        side_effect=lambda p, d: (
            started_at.append(time.monotonic()),
            (set(), set(), set()),
        )[1],
    ):
        with _held_elsewhere(repo, "click") as holder:
            w = threading.Thread(
                target=_updater(repo, mock_ingestor).reingest,
                args=([repo / "core.py"],),
                daemon=True,
            )
            w.start()
            time.sleep(0.35)
            assert started_at == []
            assert w.is_alive()
            release_at = time.monotonic()
            assert holder.process.stdin is not None
            holder.process.stdin.close()
            holder.process.wait(timeout=10)
        w.join(10)
    assert not w.is_alive()
    assert started_at
    assert started_at[0] >= release_at

    # 2. Watcher _initial_scan and rules-change (owed=False/True) wait for running sync; free lock runs immediately.
    for action in (
        lambda ing: _initial_scan(lambda: _updater(repo, ing), repo, "click"),
        lambda ing: _rules_handler(repo, _updater(repo, ing), owed=False).dispatch(
            FileModifiedEvent(str(repo / ".git" / "index"))
        ),
        lambda ing: _rules_handler(repo, _updater(repo, ing), owed=True).dispatch(
            FileModifiedEvent(str(repo / ".git" / "index"))
        ),
    ):
        ing = MagicMock()
        with _held_elsewhere(repo, "click") as holder:
            w = threading.Thread(target=action, args=(ing,), daemon=True)
            w.start()
            time.sleep(0.35)
            assert w.is_alive()
            ing.ensure_node_batch.assert_not_called()
            assert holder.process.stdin is not None
            holder.process.stdin.close()
            holder.process.wait(timeout=10)
        w.join(30)
        assert not w.is_alive()
        ing.ensure_node_batch.assert_called()

    # Free lock rules-change runs synchronously without waiting; wait=True succeeds once holder finishes.
    free_ing = MagicMock()
    h_free = _rules_handler(repo, _updater(repo, free_ing), owed=False)
    h_free.dispatch(FileModifiedEvent(str(repo / ".git" / "index")))
    free_ing.ensure_node_batch.assert_called() and not h_free._needs_full_rebuild

    with _held_elsewhere(repo, "click") as holder:
        stdin = holder.process.stdin
        timer = threading.Timer(0.25, lambda: stdin and stdin.close())
        timer.start()
        with repo_sync_lock(repo, "watcher", wait=True):
            assert holder.process.wait(timeout=10) == 0
        timer.join()


def test_the_watchers_first_scan_reads_the_settings_under_the_lock(
    repo: Path, mock_ingestor: MagicMock
) -> None:
    # Built before the wait, the updater would write back settings that the
    # sync it waited for has just replaced.
    built: list[tuple[str, GraphUpdater]] = []

    def build() -> GraphUpdater:
        others = _contend_elsewhere(repo)
        built.append((others, _updater(repo, mock_ingestor)))
        return built[-1][1]

    scanned = _initial_scan(build, repo, "click")

    assert built == [("refused", scanned)]
    mock_ingestor.ensure_node_batch.assert_called()


@contextmanager
def _simulated_exited_holder(
    repo: Path, pid: int, refusals: int
) -> Iterator[tuple[MagicMock, MagicMock, MagicMock]]:
    # Both contention and liveness are simulated here. A real departed
    # child's PID can be reused before the last subcase runs. Drive the
    # retry clock through the requested sleeps, not host scheduling.
    with (
        _lock_still_held(repo, _record(pid), refusals=refusals) as attempts,
        patch.object(sync_lock, "pid_has_exited", return_value=True) as exited,
        patch.object(sync_lock, "time") as clock,
    ):
        clock.monotonic.return_value = 0.0

        def advance(seconds: float) -> None:
            clock.monotonic.return_value += seconds

        clock.sleep.side_effect = advance
        yield attempts, exited, clock


@not_compared()
def test_dead_holder_release_grace_and_refusal_bounds(
    repo: Path, mock_ingestor: MagicMock
) -> None:
    gone = 12345
    # A proven departed holder retries, succeeds and really holds the lock.
    with _simulated_exited_holder(repo, gone, 3) as (attempts, exited, clock):
        _updater(repo, mock_ingestor).run()
    assert attempts.call_count == 4
    assert exited.call_count == 3
    exited.assert_called_with(gone)
    assert clock.sleep.call_count == 3
    assert mock_ingestor.ensure_node_batch.called

    with _simulated_exited_holder(repo, gone, 3):
        with repo_sync_lock(repo, "click"):
            assert _contend_elsewhere(repo) == "refused"
    assert _contend_elsewhere(repo) == "acquired"

    # A lock outlasting grace is refused before it would become available;
    # wait=True is not constrained by that grace. Bound the mock refusals so
    # a broken deadline fails instead of hanging the test.
    with (
        patch.object(cs, "SYNC_LOCK_RELEASE_GRACE_SECONDS", 0.25),
        _simulated_exited_holder(repo, gone, 6) as (att, exited, clock),
    ):
        _target = _updater(repo, MagicMock())
        with pytest.raises(SyncInProgressError) as refused:
            _target.run()
        assert att.call_count == 6
        assert exited.call_count == 6
        exited.assert_called_with(gone)
        assert clock.sleep.call_count == 5
        assert clock.monotonic.return_value == pytest.approx(0.25)
        assert f"pid {gone}," in str(refused.value)

    with (
        patch.object(cs, "SYNC_LOCK_RELEASE_GRACE_SECONDS", 0.1),
        _simulated_exited_holder(repo, gone, 3) as (att, exited, clock),
    ):
        with repo_sync_lock(repo, "watcher", wait=True):
            pass
    assert att.call_count == 4
    exited.assert_not_called()
    assert clock.sleep.call_count == 3
    assert clock.monotonic.return_value == pytest.approx(3 * cs.SYNC_LOCK_POLL_SECONDS)


def test_live_or_unreadable_holder_refused_immediately(repo: Path) -> None:
    # Real running process, and an unreadable record: neither receives
    # the exited-holder grace. The real killed-holder test above still
    # exercises release/reacquisition through the operating system.
    with (
        _held_elsewhere(repo, "click__a4231746") as holder,
        patch(
            "codebase_rag.sync_lock._try_lock", side_effect=sync_lock._try_lock
        ) as att,
    ):
        _target = _updater(repo, MagicMock())
        with pytest.raises(SyncInProgressError) as refused:
            _target.run()
        assert att.call_count == 1
        assert str(holder.pid) in str(refused.value)

    for bad_rec in (b"", b"not-a-pid\nclick\n", b"4231746\n"):
        with _lock_still_held(repo, bad_rec) as att:
            _target = _updater(repo, MagicMock())
            with pytest.raises(SyncInProgressError) as refused:
                _target.run()
            assert att.call_count == 1
            assert ex.SYNC_HOLDER_UNKNOWN in str(refused.value)


@not_compared()
def test_open_errors_ro_fallback_enlock_and_directory_lock(
    repo: Path, tmp_path: Path, mock_ingestor: MagicMock, cli_sync: MagicMock
) -> None:
    real_open = os.open

    # 1. Total open refusal (EACCES/EROFS) raises SyncLockError and CLI reports cleanly.
    lock_path = _lock_path(repo)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path.write_bytes(b"")
    for code in (errno.EACCES, errno.EROFS):

        def _deny(path, flags, *a, _c=code):
            if Path(path) == lock_path:
                raise OSError(_c, os.strerror(_c), str(path))
            return real_open(path, flags, *a)

        with patch("codebase_rag.sync_lock.os.open", side_effect=_deny):
            _target = _updater(repo, MagicMock())
            with pytest.raises(SyncLockError) as ref:
                _target.run()
            assert str(lock_path) in str(ref.value)
            assert os.strerror(code) in str(ref.value)
            if code == errno.EACCES:
                res = runner.invoke(
                    app,
                    [
                        "start",
                        "--repo-path",
                        str(repo),
                        "--no-start-stack",
                        "--no-embeddings",
                        "--update-graph",
                    ],
                )
                out = "".join(click.unstyle(res.output).split())
                assert res.exit_code == 1
                assert "".join(str(lock_path).split()) in out
                assert "Traceback" not in out
    cli_sync.assert_not_called()

    # 2. RW open fails (EROFS/EACCES), RO succeeds: excludes live holder AND acquires RO lock cleanly.
    for code in (errno.EROFS, errno.EACCES):

        def _rw_fail(path, flags, *a, _c=code):
            if Path(path) == lock_path and flags & (os.O_RDWR | os.O_WRONLY):
                raise OSError(_c, os.strerror(_c), str(path))
            return real_open(path, flags, *a)

        with (
            _held_elsewhere(repo, "click__a4231746") as holder,
            patch("codebase_rag.sync_lock.os.open", side_effect=_rw_fail),
        ):
            _target = _updater(repo, MagicMock())
            with pytest.raises(SyncInProgressError) as ref:
                _target.run()
            assert str(holder.pid) in str(ref.value)

        logged: list[str] = []
        sink = logger.add(logged.append, level="WARNING", format="{message}")
        try:
            with (
                patch("codebase_rag.sync_lock.os.open", side_effect=_rw_fail),
                repo_sync_lock(repo, "click"),
            ):
                assert _contend_elsewhere(repo) == "refused"
                _updater(repo, mock_ingestor).run()
        finally:
            logger.remove(sink)
        assert not any(
            m.startswith(ls.SYNC_LOCK_UNGUARDED.split("{", 1)[0]) for m in logged
        )
        assert _contend_elsewhere(repo) == "acquired"

    # 3. EROFS with no existing lock file runs unguarded and warns once.
    r_ro = tmp_path / "ro_empty"
    r_ro.mkdir()
    (r_ro / "a.py").write_text("def a(): pass\n")
    ro_lock = _lock_path(r_ro)
    logged2: list[str] = []
    sink2 = logger.add(logged2.append, level="WARNING", format="{message}")
    try:
        with patch(
            "codebase_rag.sync_lock.os.open",
            side_effect=lambda p, f, *a: (
                (_ for _ in ()).throw(OSError(errno.EROFS, "ro"))
                if Path(p) == ro_lock and f & (os.O_RDWR | os.O_WRONLY)
                else real_open(p, f, *a)
            ),
        ):
            _updater(r_ro, MagicMock()).run()
    finally:
        logger.remove(sink2)
    unguarded = [
        m for m in logged2 if m.startswith(ls.SYNC_LOCK_UNGUARDED.split("{", 1)[0])
    ]
    assert len(unguarded) == 1
    assert str(ro_lock) in unguarded[0]
    assert not ro_lock.exists()

    # 4. Lock path as directory refuses sync; ENOLCK raises SyncLockUnavailableError without waiting and closes fd.
    r_dir = tmp_path / "dir_lock"
    r_dir.mkdir()
    (r_dir / "a.py").write_text("def a(): pass\n")
    _lock_path(r_dir).mkdir(parents=True)
    _target = _updater(r_dir, MagicMock())
    with pytest.raises(SyncLockError):
        _target.run()

    tried, closed = [], []
    real_close = os.close
    lock_fn = (
        "codebase_rag.sync_lock.msvcrt.locking"
        if sys.platform == cs.PLATFORM_WINDOWS
        else "codebase_rag.sync_lock.fcntl.flock"
    )
    with (
        patch(
            lock_fn,
            side_effect=lambda fd, *_: (
                tried.append(fd),
                (_ for _ in ()).throw(OSError(errno.ENOLCK, "nolck")),
            ),
        ),
        patch(
            "codebase_rag.sync_lock.os.close",
            side_effect=lambda fd: (closed.append(fd), real_close(fd)),
        ),
        patch("codebase_rag.sync_lock.time") as clock,
    ):
        clock.sleep.side_effect = AssertionError("must not poll")
        _target = _updater(repo, MagicMock())
        with pytest.raises(SyncLockUnavailableError):
            _target.run()
        _target = _updater(repo, MagicMock())
        with pytest.raises(SyncLockUnavailableError):
            _target.reingest([repo / "core.py"])
    assert tried
    assert set(tried) <= set(closed)
    clock.sleep.assert_not_called()


def test_lock_not_indexed_and_unwritable_cgr_home(
    repo: Path,
    tmp_path: Path,
    mock_ingestor: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Neither state-dir lock nor legacy in-tree lock is indexed or breaks fast path.
    legacy = repo / cs.SYNC_LOCK_FILENAME
    legacy.write_text("4242\nclick\n")
    _updater(repo, mock_ingestor).run()
    assert _lock_path(repo).is_file()
    assert legacy.read_text() == "4242\nclick\n"
    files = [
        str(c.args[1])
        for c in mock_ingestor.ensure_node_batch.call_args_list
        if c.args[0] == cs.NodeLabel.FILE
    ]
    assert any("core.py" in p for p in files)
    assert not any(cs.SYNC_LOCK_FILENAME in p for p in files)
    second = _updater(repo, MagicMock())
    second.run()
    assert second.skipped_because_in_sync is True

    # Unwritable CGR_HOME warns once (even re-entrant), still excludes other threads, and releases cleanly.
    r_unw = tmp_path / "unw"
    r_unw.mkdir()
    (r_unw / "a.py").write_text("def a(): pass\n")
    blocked = tmp_path / "home-is-a-file"
    blocked.write_text("")
    monkeypatch.setattr(settings, "CGR_HOME", blocked)
    logged: list[str] = []
    sink = logger.add(logged.append, level="WARNING", format="{message}")
    try:
        with repo_sync_lock(r_unw, "click"):
            assert _competing_sync(r_unw) == "refused"
            _updater(r_unw, MagicMock()).run()
    finally:
        logger.remove(sink)
    assert (
        len(
            [m for m in logged if m.startswith(ls.SYNC_LOCK_UNGUARDED.split("{", 1)[0])]
        )
        == 1
    )
    assert _competing_sync(r_unw) == "acquired"


def test_planted_lock_symlink_never_followed(
    repo: Path, tmp_path: Path, cli_sync: MagicMock
) -> None:
    outside = tmp_path / "outside" / "precious.txt"
    outside.parent.mkdir()
    outside.write_bytes(b"do not touch\n")

    # Symlink shipped in checkout tree is ignored.
    (repo / cs.SYNC_LOCK_FILENAME).symlink_to(outside)
    ing_ok = MagicMock()
    _updater(repo, ing_ok).run()
    assert outside.read_bytes() == b"do not touch\n"
    assert ing_ok.ensure_node_batch.called

    # Symlink at state lock path refuses run, reingest, rules change, CLI, late race, and dangling target.
    r2 = tmp_path / "sym"
    r2.mkdir()
    (r2 / "core.py").write_text("def f(): return 1\n")
    lp = _lock_path(r2)
    lp.parent.mkdir(parents=True, exist_ok=True)
    lp.symlink_to(outside)

    _target = _updater(r2, MagicMock())
    with pytest.raises(UnsafeSyncLockError):
        _target.run()
    _target = _updater(r2, MagicMock())
    with pytest.raises(UnsafeSyncLockError):
        _target.reingest([r2 / "core.py"])
    h = _rules_handler(r2, _updater(r2, MagicMock()), owed=False)
    h.dispatch(FileModifiedEvent(str(r2 / ".git" / "index")))
    assert h._needs_full_rebuild

    res = runner.invoke(
        app,
        [
            "start",
            "--repo-path",
            str(r2),
            "--no-start-stack",
            "--no-embeddings",
            "--update-graph",
        ],
    )
    out = " ".join(click.unstyle(res.output).split())
    assert res.exit_code == 1
    assert "symbolic link" in out
    assert "Traceback" not in out
    cli_sync.assert_not_called()

    if hasattr(os, "O_NOFOLLOW"):
        real_is_symlink = Path.is_symlink
        checks: list[Path] = []
        with patch.object(
            Path,
            "is_symlink",
            lambda p: (checks.append(p), len(checks) > 1 and real_is_symlink(p))[1],
        ):
            with pytest.raises(UnsafeSyncLockError):
                with repo_sync_lock(r2, "click"):
                    pass
        assert checks == [lp, lp]
    assert outside.read_bytes() == b"do not touch\n"

    # Dangling symlink creates nothing.
    dangling = outside.with_name("planted.txt")
    lp.unlink()
    lp.symlink_to(dangling)
    _target = _updater(r2, MagicMock())
    with pytest.raises(UnsafeSyncLockError):
        _target.run()
    assert not dangling.exists()
