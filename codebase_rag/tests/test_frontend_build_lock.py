# Issue #1227: the build lock shared by the Go, C# and Java frontends must
# survive a holder killed at any point. It is an OS-level file lock (flock /
# msvcrt.locking), so the kernel releases it on process death and no stale
# lock can exist; these tests prove mutual exclusion against a real second
# process and automatic release when that process is SIGKILLed. Issue #3794:
# a lock that cannot be created at all is told apart from one another process
# holds, and only the second is waited for.
import errno
import os
import shutil
import subprocess
import sys
import textwrap
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import pytest
from loguru import logger

from codebase_rag import constants as cs
from codebase_rag import logs as ls
from codebase_rag.config import settings
from codebase_rag.parsers import build_lock
from codebase_rag.parsers.build_lock import (
    CachedArtifact,
    LockWait,
    acquire_build_lock,
    build_cached_artifact,
    release_build_lock,
    wait_for_build_lock,
)
from codebase_rag.parsers.csharp_frontend import frontend as csharp_fe
from codebase_rag.parsers.go_frontend import frontend as go_fe
from codebase_rag.parsers.java_frontend import frontend as java_fe
from codebase_rag.tests.conftest import needs_binding_permissions

_HOLDER_SCRIPT = textwrap.dedent(
    """
    import sys, time
    from pathlib import Path
    from codebase_rag.parsers.build_lock import acquire_build_lock

    handle = acquire_build_lock(Path(sys.argv[1]), lambda: False, 1, 0.0)
    print("locked" if handle else "busy", flush=True)
    if handle:
        time.sleep(600)
    """
)


def _spawn_holder(lock: Path) -> subprocess.Popen:
    proc = subprocess.Popen(
        [sys.executable, "-c", _HOLDER_SCRIPT, str(lock)],
        stdout=subprocess.PIPE,
        text=True,
        encoding=cs.ENCODING_UTF8,
    )
    assert proc.stdout is not None
    reported = proc.stdout.readline().strip()
    # A holder that reports nothing died before taking the lock; its exit
    # status (negative: the signal that killed it) tells that apart from a
    # lock that was busy.
    assert reported == "locked", (reported, proc.wait(timeout=30))
    return proc


class _Polls:
    """Stands in for build_lock's `time`: each poll is recorded, not slept,
    so a test sees how long a wait would have been without taking it."""

    def __init__(self) -> None:
        self.slept: list[float] = []

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)

    def time(self) -> float:
        return time.time()


@pytest.fixture
def polls(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    fake = _Polls()
    monkeypatch.setattr(build_lock, "time", fake)
    return fake.slept


def test_os_file_lock_acquire_release_exclusion_and_sigkill_recovery(
    tmp_path: Path,
) -> None:
    lock = tmp_path / ".build-lock"
    handle = acquire_build_lock(lock, lambda: False, tries=1, poll_seconds=0.0)
    assert handle is not None
    release_build_lock(handle)
    again = acquire_build_lock(lock, lambda: False, tries=1, poll_seconds=0.0)
    assert again is not None
    release_build_lock(again)

    # Live holder excludes other processes and waiter yields to fresh artifact.
    holder = _spawn_holder(lock)
    try:
        assert (
            acquire_build_lock(lock, lambda: False, tries=3, poll_seconds=0.05) is None
        )
        assert (
            acquire_build_lock(lock, lambda: True, tries=50, poll_seconds=0.01) is None
        )
    finally:
        holder.kill()
        holder.wait()

    # After SIGKILL the OS releases the lock so the next worker acquires promptly.
    deadline = time.time() + 30
    recovered = None
    while recovered is None and time.time() < deadline:
        recovered = acquire_build_lock(lock, lambda: False, tries=1, poll_seconds=0.0)
    assert recovered is not None
    release_build_lock(recovered)


def test_legacy_mkdir_lock_reclamation_and_live_guard(
    tmp_path: Path, polls: list[float]
) -> None:
    # Dead legacy holder directory is displaced.
    dead_lock = tmp_path / "dead" / ".build-lock"
    dead_lock.mkdir(parents=True)
    if os.name == "posix":
        proc = subprocess.run(
            [sys.executable, "-c", "import os; print(os.getpid())"],
            capture_output=True,
            text=True,
            encoding=cs.ENCODING_UTF8,
            check=True,
        )
        (dead_lock / "pid").write_text(proc.stdout.strip())
    else:
        stale = time.time() - 3600
        os.utime(dead_lock, (stale, stale))
    handle = acquire_build_lock(dead_lock, lambda: False, tries=1, poll_seconds=0.0)
    assert handle is not None
    assert dead_lock.is_file()
    release_build_lock(handle)

    # Old bare legacy directory is reclaimed.
    bare_lock = tmp_path / "bare" / ".build-lock"
    bare_lock.mkdir(parents=True)
    stale = time.time() - 3600
    os.utime(bare_lock, (stale, stale))
    handle = acquire_build_lock(bare_lock, lambda: False, tries=1, poll_seconds=0.0)
    assert handle is not None
    assert bare_lock.is_file()
    release_build_lock(handle)

    # Live legacy holder keeps the path busy and is waited for.
    live_lock = tmp_path / "live" / ".build-lock"
    live_lock.mkdir(parents=True)
    (live_lock / "pid").write_text(str(os.getpid()))
    assert (
        acquire_build_lock(live_lock, lambda: False, tries=3, poll_seconds=0.0) is None
    )
    assert live_lock.is_dir()
    assert polls == [0.0, 0.0, 0.0]

    # Unusable PIDs fall back to age-based reclamation.
    for idx, bad_pid in enumerate(("0", "-5", str(10**100), "not-a-pid")):
        bad_lock = tmp_path / f"bad_{idx}" / ".build-lock"
        bad_lock.mkdir(parents=True)
        (bad_lock / "pid").write_text(bad_pid)
        assert (
            acquire_build_lock(bad_lock, lambda: False, tries=2, poll_seconds=0.0)
            is None
        )
        assert bad_lock.is_dir()
        os.utime(bad_lock, (stale, stale))
        reclaimed = acquire_build_lock(
            bad_lock, lambda: False, tries=1, poll_seconds=0.0
        )
        assert reclaimed is not None, bad_pid
        assert bad_lock.is_file(), bad_pid
        release_build_lock(reclaimed)


def test_only_a_wait_whose_tries_run_out_is_timed_out(
    tmp_path: Path, polls: list[float]
) -> None:
    # Of the ways a wait ends without the lock, only a holder that kept it
    # throughout says nothing of the next run's: its build may well be done
    # by then. The Go frontend's caller has that run read again what this
    # one linked by name (#1462); a lock that cannot be created stays so,
    # and an artifact another worker produced is there.
    lock = tmp_path / ".build-lock"
    holder = _spawn_holder(lock)
    try:
        ran_out = wait_for_build_lock(lock, lambda: False, tries=2, poll_seconds=0.0)
        produced = wait_for_build_lock(lock, lambda: True, tries=2, poll_seconds=0.0)
    finally:
        holder.kill()
        holder.wait()
    blocked = tmp_path / "a-file"
    blocked.write_text("", encoding=cs.ENCODING_UTF8)
    refused = wait_for_build_lock(
        blocked / ".build-lock", lambda: False, tries=2, poll_seconds=0.0
    )

    assert ran_out == LockWait(None, timed_out=True)
    assert produced == LockWait(None)
    assert refused == LockWait(None)
    assert polls == [0.0, 0.0, 0.0]


@pytest.mark.parametrize(
    ("built", "timed_out"), [(False, False), (None, True)], ids=["fails", "times-out"]
)
def test_a_build_that_runs_out_is_told_apart_from_one_that_fails(
    tmp_path: Path, built: bool | None, timed_out: bool
) -> None:
    # A compile that answers None ran out of time, which says nothing of
    # whether the artifact builds; one that answers False failed.
    found = build_cached_artifact(
        tmp_path, tmp_path / "tool", lambda: False, lambda: built, ".build-lock", 1, 0.0
    )

    assert found == CachedArtifact(None, timed_out=timed_out)


def test_toolchain_runs_non_utf8_and_programming_error_handling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from codebase_rag.parsers.build_lock import toolchain_runs

    if sys.platform != "win32":
        probe = tmp_path / "probe.py"
        probe.write_text(
            "#!/usr/bin/env python3\n"
            "import sys\n"
            "sys.stdout.buffer.write(b'openjdk version \\x80\\n')\n"
            "sys.exit(0)\n",
            encoding="utf-8",
        )
        probe.chmod(0o755)
        monkeypatch.setenv(
            "PATH", f"{tmp_path}{os.pathsep}{os.environ.get('PATH', '')}"
        )
        assert toolchain_runs(probe.name, timeout=10.0) is True

    # Programming errors must propagate rather than silently reporting unavailable.
    def _exploding_run(*args: object, **kwargs: object) -> object:
        raise TypeError("subprocess.run() got an unexpected keyword argument")

    monkeypatch.setattr(build_lock, "program_on_path", lambda _binary: "/usr/bin/true")
    monkeypatch.setattr(build_lock.subprocess, "run", _exploding_run)
    with pytest.raises(TypeError):
        build_lock.toolchain_runs("anything", timeout=1.0)


@dataclass(frozen=True)
class _Frontend:
    """A frontend that builds its tool under the shared lock."""

    name: str
    module: ModuleType
    repo_file: str
    repo_text: str
    entry: str
    built: str

    def repo(self, tmp_path: Path) -> Path:
        repo = tmp_path / f"repo_{self.name}"
        repo.mkdir(parents=True, exist_ok=True)
        (repo / self.repo_file).write_text(self.repo_text, encoding=cs.ENCODING_UTF8)
        return repo

    def cache(self) -> Path:
        return self.module._cache_dir()

    def lock(self) -> Path:
        return self.cache() / self.module._BUILD_LOCK

    def artifact(self) -> Path:
        return self.cache() / self.built

    def run(self, repo: Path) -> tuple[bool, list[str]]:
        warnings: list[str] = []
        sink = logger.add(warnings.append, level="WARNING", format="{message}")
        try:
            facts = getattr(self.module, self.entry)(repo)
        finally:
            logger.remove(sink)
        return bool(facts.call_sites), [w.rstrip("\n") for w in warnings]


_FRONTENDS = (
    _Frontend(
        "go",
        go_fe,
        "go.mod",
        "module example.com/demo\n",
        "run_go_frontend",
        f"out/{go_fe._BINARY_NAME}",
    ),
    _Frontend(
        "csharp",
        csharp_fe,
        "Demo.csproj",
        '<Project Sdk="Microsoft.NET.Sdk" />\n',
        "run_csharp_frontend",
        f"out/{csharp_fe._DLL_NAME}",
    ),
    _Frontend(
        "java", java_fe, "Demo.java", "class Demo {}\n", "run_java_frontend", "out"
    ),
)


class _FakeToolchain:
    """Stands in for go, dotnet and javac."""

    def __init__(self) -> None:
        self.time_out = False
        self.exit_code = 1
        self.builds: list[list[str]] = []

    def __call__(
        self, cmd: Sequence[str], **kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        if list(cmd[1:]) == ["env", "GOVERSION"]:
            floor = go_fe._dotted(go_fe._required_go_version() or (1,))
            return subprocess.CompletedProcess(cmd, 0, stdout=f"go{floor}\n")
        self.builds.append(list(cmd))
        if self.time_out:
            raise subprocess.TimeoutExpired(cmd, timeout=1)
        return subprocess.CompletedProcess(
            cmd, self.exit_code, stdout="", stderr="build failed"
        )


@pytest.fixture
def cgr_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "cgr_home"
    monkeypatch.setattr(settings, "CGR_HOME", home)
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")
    return home


@pytest.fixture
def toolchain(monkeypatch: pytest.MonkeyPatch) -> _FakeToolchain:
    fake = _FakeToolchain()
    monkeypatch.setattr(subprocess, "run", fake)
    return fake


def _refuse_lock(monkeypatch: pytest.MonkeyPatch, lock: Path, code: int) -> None:
    real_open = os.open

    def refusing_open(path: str | Path, flags: int, *args: int, **kwargs: int) -> int:
        if Path(path) == lock:
            raise OSError(code, os.strerror(code), str(lock))
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(build_lock.os, "open", refusing_open)


@needs_binding_permissions
def test_read_only_cache_folder_falls_back_at_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cgr_home: Path,
    toolchain: _FakeToolchain,
    polls: list[float],
) -> None:
    for frontend in _FRONTENDS:
        monkeypatch.setattr(settings, "CGR_HOME", tmp_path / f"ro_{frontend.name}")
        repo = frontend.repo(tmp_path)
        frontend.cache().mkdir(parents=True)
        frontend.cache().chmod(0o555)
        try:
            found, warnings = frontend.run(repo)
        finally:
            frontend.cache().chmod(0o755)
        error = OSError(errno.EACCES, os.strerror(errno.EACCES), str(frontend.lock()))
        assert polls == []
        assert not found
        assert toolchain.builds == []
        assert warnings == [ls.FRONTEND_BUILD_LOCK_UNUSABLE.format(error=error)]


def test_unusable_locks_fall_back_at_once_for_all_frontends(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cgr_home: Path,
    toolchain: _FakeToolchain,
    polls: list[float],
) -> None:
    for frontend in _FRONTENDS:
        repo = frontend.repo(tmp_path)

        # OS refusal (EACCES, EROFS) falls back without waiting and is retried.
        for code in (errno.EACCES, errno.EROFS):
            home = tmp_path / f"refuse_{frontend.name}_{code}"
            monkeypatch.setattr(settings, "CGR_HOME", home)
            _refuse_lock(monkeypatch, frontend.lock(), code)
            first, warnings = frontend.run(repo)
            second, later = frontend.run(repo)
            error = OSError(code, os.strerror(code), str(frontend.lock()))
            expected = ls.FRONTEND_BUILD_LOCK_UNUSABLE.format(error=error)
            assert polls == []
            assert not first
            assert not second
            assert toolchain.builds == []
            assert warnings == [expected]
            assert later == [expected]
            assert [p.name for p in home.rglob("*")] == [frontend.cache().name]

        # A lock whose folder is a file falls back immediately.
        monkeypatch.setattr(settings, "CGR_HOME", tmp_path / f"file_{frontend.name}")
        frontend.cache().parent.mkdir(parents=True)
        frontend.cache().write_text("", encoding=cs.ENCODING_UTF8)
        found, warnings = frontend.run(repo)
        assert polls == []
        assert not found
        assert toolchain.builds == []
        assert len(warnings) == 1
        assert warnings[0].startswith(ls.FRONTEND_BUILD_LOCK_UNUSABLE.partition("{")[0])
        assert repr(str(frontend.cache())) in warnings[0]


def test_held_lock_waits_and_failed_or_stale_builds_warn_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cgr_home: Path,
    toolchain: _FakeToolchain,
    polls: list[float],
) -> None:
    for frontend in _FRONTENDS:
        repo = frontend.repo(tmp_path)

        # Held lock is waited for until retries run out.
        polls.clear()
        toolchain.builds.clear()
        monkeypatch.setattr(settings, "CGR_HOME", tmp_path / f"held_{frontend.name}")
        frontend.cache().mkdir(parents=True)
        holder = _spawn_holder(frontend.lock())
        try:
            found, warnings = frontend.run(repo)
        finally:
            holder.kill()
            holder.wait()
        tries, poll = frontend.module._LOCK_TRIES, frontend.module._LOCK_POLL_SECONDS
        assert polls == [poll] * tries
        assert not found
        assert toolchain.builds == []
        assert warnings == [
            ls.FRONTEND_BUILD_LOCK_TIMED_OUT.format(
                lock=frontend.lock(), seconds=tries * poll
            )
        ]

        # Failed build and timed-out build warn once each.
        for time_out in (False, True):
            toolchain.builds.clear()
            toolchain.time_out = time_out
            toolchain.exit_code = 1
            monkeypatch.setattr(
                settings, "CGR_HOME", tmp_path / f"fail_{frontend.name}_{time_out}"
            )
            found, warnings = frontend.run(repo)
            assert len(toolchain.builds) == 1
            assert len(warnings) == 1
            assert not found

        # Exit-0 build leaving no fresh artifact warns once.
        toolchain.builds.clear()
        toolchain.time_out = False
        toolchain.exit_code = 0
        monkeypatch.setattr(settings, "CGR_HOME", tmp_path / f"stale_{frontend.name}")
        found, warnings = frontend.run(repo)
        assert len(toolchain.builds) == 1
        assert not found
        assert warnings == [
            ls.FRONTEND_BUILD_ARTIFACT_STALE.format(artifact=frontend.artifact())
        ]
