"""Crash-safe build lock shared by the semantic frontends (issue #1227).

The Go, C# and Java frontends serialise their one tool build across parallel
workers. A mkdir lock needs staleness heuristics (and those heuristics race:
a waiter that classified a lock stale can delete a lock another waiter
already reclaimed), so the lock is an OS-level file lock instead: flock on
POSIX, msvcrt.locking on Windows. The kernel releases either one when the
holding process dies, however it dies, so an abandoned lock cannot exist and
nothing ever needs reclaiming.

Only a lock another process holds is waited for. One that cannot be created
(no permission, a read-only file system, a path component that is a file)
stays that way for every retry, so it fails at once (issue #3794).

A wait that runs out, and a build that does, are told apart from every other
way there is no artifact: time running out says nothing of the next run's,
which the Go frontend's caller reads to have the next run read again what
this one could only link by name (#1462).
"""

import os
import subprocess
import sys
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import NamedTuple

from loguru import logger

from .. import logs as ls
from ..constants import ENCODING_UTF8
from ..utils.path_utils import program_on_path

if sys.platform == "win32":
    import msvcrt
else:
    import fcntl


class BuildLock:
    """An acquired lock: an open descriptor holding the OS lock."""

    def __init__(self, fd: int) -> None:
        self.fd = fd


class LockWait(NamedTuple):
    """How a wait for the build lock ended."""

    # The lock, held, or None: another worker produced the artifact
    # meanwhile, or, after one warning, the lock cannot be created or the
    # tries ran out.
    held: BuildLock | None
    # Whether the tries ran out, another holder keeping the lock throughout:
    # its build may well be done by the next run, where a lock that cannot
    # be created stays so.
    timed_out: bool = False


class CachedArtifact(NamedTuple):
    """What `build_cached_artifact` found."""

    # The artifact, fresh, or None after one warning.
    path: Path | None
    # Whether None is down to time running out, the wait for the lock's or
    # the build's: that says nothing of whether the artifact builds, so the
    # next run tries again, where every other cause holds for it too.
    timed_out: bool = False


def _try_lock(fd: int) -> bool:
    try:
        if sys.platform == "win32":
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    return True


_LEGACY_STALE_SECONDS = 600.0


_HOLDER_ALIVE = "alive"
_HOLDER_DEAD = "dead"
_HOLDER_UNKNOWN = "unknown"


def _legacy_holder_pid(lock: Path) -> int | None:
    try:
        pid = int((lock / "pid").read_text().strip())
    except (OSError, ValueError):
        return None
    # 0 probes the caller's own process group (always alive) and a negative
    # value targets a group, so neither identifies a holder.
    return pid if pid > 0 else None


def _legacy_holder_state(lock: Path) -> str:
    pid = _legacy_holder_pid(lock)
    if pid is None or os.name != "posix":
        return _HOLDER_UNKNOWN
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return _HOLDER_DEAD
    except OverflowError:
        return _HOLDER_UNKNOWN
    except OSError:
        return _HOLDER_ALIVE
    return _HOLDER_ALIVE


def _legacy_dir_expired(lock: Path) -> bool:
    try:
        return time.time() - lock.stat().st_mtime > _LEGACY_STALE_SECONDS
    except OSError:
        return False


def _clear_stale_legacy_lock_dir(lock: Path) -> None:
    # Pre-#1227 versions used a mkdir lock at this same path; a crashed
    # holder's leftover directory would otherwise block the lock file from
    # ever being created. During a mixed-version upgrade window that
    # directory can belong to a LIVE old-version builder, so it is removed
    # only when its holder is provably dead (POSIX pid liveness) or the
    # directory has outlived any plausible build; otherwise the acquire loop
    # just keeps polling.
    if not lock.is_dir():
        return None
    state = _legacy_holder_state(lock)
    if state == _HOLDER_ALIVE:
        return None
    if state == _HOLDER_UNKNOWN and not _legacy_dir_expired(lock):
        return None
    try:
        (lock / "pid").unlink(missing_ok=True)
        lock.rmdir()
    except OSError:
        return None


def _open_lock_file(lock: Path) -> int | None:
    """A descriptor on the lock file, made with its folder when missing, or
    None while a pre-#1227 lock directory holds the path. Any other OSError
    is raised: the lock cannot be created there, and no holder frees it."""
    lock.parent.mkdir(parents=True, exist_ok=True)
    try:
        return os.open(lock, os.O_RDWR | os.O_CREAT, 0o644)
    except OSError:
        # The legacy directory refuses the open (EISDIR on POSIX, EACCES on
        # Windows) only until its holder is gone, so it is waited for.
        if lock.is_dir():
            return None
    # Not a directory now, though it may have been one at the open, which
    # its holder has just removed: the second open succeeds then, and raises
    # the error that holds for every retry otherwise.
    return os.open(lock, os.O_RDWR | os.O_CREAT, 0o644)


def wait_for_build_lock(
    lock: Path,
    artifact_fresh: Callable[[], bool],
    tries: int,
    poll_seconds: float,
) -> LockWait:
    """Take the build lock, polling until it frees or the artifact appears.

    The held lock (caller must release_build_lock), or none when another
    worker already produced a fresh artifact, and, after one warning, when
    the lock cannot be created or the tries ran out; `timed_out` tells the
    last apart, the one a later run may well find otherwise.
    """
    fd: int | None = None
    try:
        for _ in range(tries):
            if fd is None:
                _clear_stale_legacy_lock_dir(lock)
                try:
                    fd = _open_lock_file(lock)
                except OSError as error:
                    logger.warning(ls.FRONTEND_BUILD_LOCK_UNUSABLE.format(error=error))
                    return LockWait(None)
            if fd is not None and _try_lock(fd):
                handle, fd = BuildLock(fd), None
                return LockWait(handle)
            time.sleep(poll_seconds)
            if artifact_fresh():
                return LockWait(None)
        logger.warning(
            ls.FRONTEND_BUILD_LOCK_TIMED_OUT.format(
                lock=lock, seconds=tries * poll_seconds
            )
        )
        return LockWait(None, timed_out=True)
    finally:
        if fd is not None:
            os.close(fd)


def acquire_build_lock(
    lock: Path,
    artifact_fresh: Callable[[], bool],
    tries: int,
    poll_seconds: float,
) -> BuildLock | None:
    """The lock `wait_for_build_lock` takes, held (caller must
    release_build_lock), or None."""
    return wait_for_build_lock(lock, artifact_fresh, tries, poll_seconds).held


def release_build_lock(handle: BuildLock | None) -> None:
    if handle is None:
        return None
    try:
        if sys.platform == "win32":
            os.lseek(handle.fd, 0, os.SEEK_SET)
            msvcrt.locking(handle.fd, msvcrt.LK_UNLCK, 1)
    except OSError:
        pass
    finally:
        os.close(handle.fd)


def newest_source_mtime(src: Path, names: Iterable[str]) -> float:
    """The newest mtime among a frontend's bundled tool sources."""
    return max((src / name).stat().st_mtime for name in names)


def artifact_fresh(artifact: Path, sources_mtime: Callable[[], float]) -> bool:
    """Whether `artifact` exists and is no older than its newest source. The
    sources are only read once the artifact exists."""
    return artifact.is_file() and artifact.stat().st_mtime >= sources_mtime()


def build_cached_artifact(
    cache: Path,
    artifact: Path,
    artifact_fresh: Callable[[], bool],
    compile_tool: Callable[[], bool | None],
    lock_name: str,
    tries: int,
    poll_seconds: float,
) -> CachedArtifact:
    """Produce `artifact` under `cache`, at most once across parallel workers.

    Shared by every semantic frontend: they differ only in what the artifact
    is (a binary, a dll, a class output dir) and how it compiles. The
    artifact when it is fresh afterwards, else none, after one warning, so
    the caller can fall back to tree-sitter. `compile_tool` answers whether
    it built, or None when it ran out of time.
    """
    if artifact_fresh():
        return CachedArtifact(artifact)
    wait = wait_for_build_lock(cache / lock_name, artifact_fresh, tries, poll_seconds)
    if wait.held is None:
        if artifact_fresh():
            return CachedArtifact(artifact)
        return CachedArtifact(None, timed_out=wait.timed_out)
    try:
        built = True if artifact_fresh() else compile_tool()
    finally:
        release_build_lock(wait.held)
    if not built:
        return CachedArtifact(None, timed_out=built is None)
    if artifact_fresh():
        return CachedArtifact(artifact)
    # The build reported success, so neither it nor the lock has said why
    # there is no tool: a build that wrote elsewhere, or clocks that make
    # what it wrote older than its sources (PR #3800 review).
    logger.warning(ls.FRONTEND_BUILD_ARTIFACT_STALE.format(artifact=artifact))
    return CachedArtifact(None)


def toolchain_runs(binary: str, timeout: float, probe_arg: str = "-version") -> bool:
    """True when `binary` is on PATH and exits 0 for a version probe.

    Finding it only proves the file exists. macOS ships /usr/bin/java and
    /usr/bin/javac as stub shims that exist with no JDK installed and exit
    non-zero ("Unable to locate a Java Runtime") the moment they run, so a
    check of the file alone reports a toolchain that is not there.
    """
    path = program_on_path(binary)
    if path is None:
        return False
    try:
        proc = subprocess.run(
            [path, probe_arg],
            capture_output=True,
            text=True,
            encoding=ENCODING_UTF8,
            # A version banner is not required to be UTF-8: a vendor JDK or a
            # non-UTF-8 locale can emit a stray byte. Strict decoding would
            # raise UnicodeDecodeError, which is a ValueError and so escapes
            # the handler below -- turning an availability CHECK into a crash
            # and denying callers the fallback that answering False gives them.
            # The output is never parsed, only the exit status is read.
            errors="replace",
            check=False,
            timeout=timeout,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return proc.returncode == 0
