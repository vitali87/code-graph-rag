"""The go/types helper's Go floor, and how an older Go is handled (issue #2395).

The helper builds with GOTOOLCHAIN=local, so its `go` directive is the oldest
Go that gets go/types facts. An older Go is named in one warning and falls
back to Tree-sitter, a failed build is logged once, and it is not retried on
every sync.
"""

from __future__ import annotations

import os
import re
import stat
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import pytest
from loguru import logger

from codebase_rag import constants as cs
from codebase_rag import logs as ls
from codebase_rag.config import settings
from codebase_rag.parsers import build_lock
from codebase_rag.parsers.go_frontend import frontend as fe

REPO_ROOT = Path(__file__).resolve().parents[2]
HELPER = REPO_ROOT / "codebase_rag" / "parsers" / "go_frontend" / "gotypes"
# The oldest Go the helper asks for: the first release with no open advisory
# against the stdlib it links or the cmd/go that go/packages drives to load
# the indexed repository. GO-2026-6179 and GO-2026-6180 (sumdb bypasses in
# cmd/go and in golang.org/x/mod, which x/mod v0.40.0 fixes and which needs
# go 1.25.0) and GO-2026-6601 and GO-2026-6602 (checksum bypasses in cmd/go)
# are fixed on the newest line only in 1.27.2; 1.27.0 and 1.27.1 lack them,
# so no lower floor admits only fixed toolchains.
SUPPORTED_FLOOR = (1, 27, 2)
# Bounds every wait in the two-worker tests, so a regression fails them
# instead of hanging the run.
_RACE_TIMEOUT_S = 30.0
# Kept before a test replaces `subprocess.run`, so a fake `go` can still
# start a real process and have `subprocess` decode its output exactly as the
# frontend asks it to, on every platform.
_REAL_RUN = subprocess.run


def _directive(name: str) -> str | None:
    for line in (HELPER / "go.mod").read_text(encoding=cs.ENCODING_UTF8).splitlines():
        if line.startswith(f"{name} "):
            return line.split()[1]
    return None


def _version(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in re.findall(r"\d+", text))


class _FakeGo:
    """Answers the two commands the frontend runs before any analysis."""

    def __init__(
        self, version: str, build_ok: bool, time_out_first: bool = False
    ) -> None:
        self.version = version
        self.build_ok = build_ok
        self.time_out_first = time_out_first
        self.builds = 0
        self.runs = 0

    def __call__(
        self, cmd: Sequence[str], **kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        if list(cmd[1:]) == ["env", "GOVERSION"]:
            return subprocess.CompletedProcess(cmd, 0, stdout=f"{self.version}\n")
        if len(cmd) > 1 and cmd[1] == "build":
            self.builds += 1
            if self.time_out_first and self.builds == 1:
                raise subprocess.TimeoutExpired(cmd, timeout=1)
            if self.build_ok:
                out = Path(cmd[cmd.index("-o") + 1])
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text("binary", encoding=cs.ENCODING_UTF8)
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
            return subprocess.CompletedProcess(
                cmd, 1, stdout="", stderr="go: go.mod requires go >= 9.0"
            )
        self.runs += 1
        return subprocess.CompletedProcess(cmd, 0, stdout='{"calls": []}\n', stderr="")


class _PrintingFakeGo(_FakeGo):
    """A `go` whose build fails printing `stderr`, which need not be UTF-8,
    from a real process."""

    def __init__(self, stderr: bytes) -> None:
        super().__init__("go1.27.2", build_ok=False)
        self.stderr = stderr

    def __call__(
        self, cmd: Sequence[str], **kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        if len(cmd) > 1 and cmd[1] == "build":
            self.builds += 1
            script = (
                f"import sys; sys.stderr.buffer.write({self.stderr!r}); sys.exit(1)"
            )
            return _REAL_RUN([sys.executable, "-c", script], **kwargs)
        return super().__call__(cmd, **kwargs)


class _GatedFakeGo(_FakeGo):
    """A `go` whose first build holds the build lock until a second worker is
    queued on that lock, so the two syncs race the same way on every run."""

    def __init__(self, version: str, build_ok: bool) -> None:
        super().__init__(version, build_ok)
        self.building = threading.Event()
        self.waiter_queued = threading.Event()

    def watch_lock(self, try_lock: Callable[[int], bool]) -> Callable[[int], bool]:
        def spy(fd: int) -> bool:
            taken = try_lock(fd)
            if not taken:
                self.waiter_queued.set()
            return taken

        return spy

    def __call__(
        self, cmd: Sequence[str], **kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        if len(cmd) > 1 and cmd[1] == "build" and not self.building.is_set():
            self.building.set()
            self.waiter_queued.wait(_RACE_TIMEOUT_S)
        return super().__call__(cmd, **kwargs)


class _Clock:
    """Stands in for the frontend's `time` module, so a test can age a failure
    marker without sleeping."""

    def __init__(self) -> None:
        self.now = time.time()

    def time(self) -> float:
        return self.now


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    fake = _Clock()
    monkeypatch.setattr(fe, "time", fake)
    return fake


@pytest.fixture
def go_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "go.mod").write_text("module example.com/demo\n\ngo 1.22\n")
    (repo / "main.go").write_text("package main\n\nfunc main() {}\n")
    return repo


@pytest.fixture
def cgr_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "cgr_home"
    monkeypatch.setattr(settings, "CGR_HOME", home)
    monkeypatch.setattr(fe.shutil, "which", lambda _name: "/usr/bin/go")
    return home


def _run(
    monkeypatch: pytest.MonkeyPatch, repo: Path, fake: _FakeGo
) -> tuple[fe.GoSemanticFacts, list[str]]:
    monkeypatch.setattr(fe.subprocess, "run", fake)
    warnings: list[str] = []
    sink = logger.add(warnings.append, level="WARNING", format="{message}")
    try:
        facts = fe.run_go_frontend(repo)
    finally:
        logger.remove(sink)
    return facts, warnings


def _race_two_workers(
    monkeypatch: pytest.MonkeyPatch, fake: _GatedFakeGo
) -> tuple[dict[str, Path | None], list[str]]:
    """Two syncs build the helper at once over the real build lock: the second
    starts while the first is building, and the first's build returns only
    once the second is queued on the lock. The lock is an OS file lock taken
    through a descriptor of its own per acquire (flock / msvcrt.locking), so
    two threads exclude each other just as two processes do."""
    monkeypatch.setattr(fe.subprocess, "run", fake)
    monkeypatch.setattr(build_lock, "_try_lock", fake.watch_lock(build_lock._try_lock))
    monkeypatch.setattr(fe, "_LOCK_POLL_SECONDS", 0.01)
    results: dict[str, Path | None] = {}

    def worker(name: str) -> None:
        results[name] = fe._build_tool("/usr/bin/go").path

    first = threading.Thread(target=worker, args=("first",))
    second = threading.Thread(target=worker, args=("second",))
    warnings: list[str] = []
    sink = logger.add(warnings.append, level="WARNING", format="{message}")
    try:
        first.start()
        fake.building.wait(_RACE_TIMEOUT_S)
        second.start()
        first.join(_RACE_TIMEOUT_S)
        second.join(_RACE_TIMEOUT_S)
    finally:
        logger.remove(sink)
    assert fake.waiter_queued.is_set()
    return results, warnings


def test_parallel_syncs_share_failed_and_expired_builds(
    monkeypatch: pytest.MonkeyPatch, go_repo: Path, cgr_home: Path, clock: _Clock
) -> None:
    # Both syncs pass the marker check before the first build fails; the queued
    # worker must find the marker instead of building again.
    fake = _GatedFakeGo("go1.27.2", build_ok=False)
    results, warnings = _race_two_workers(monkeypatch, fake)

    assert fake.builds == 1
    assert results == {"first": None, "second": None}
    assert len(warnings) == 2
    assert sum("go.mod requires go" in w for w in warnings) == 1
    assert sum("go1.27.2" in w for w in warnings) == 1

    # Past the TTL, racing syncs still retry only once.
    clock.now += cs.GO_FRONTEND_BUILD_FAILURE_TTL_S + 1
    retry_fake = _GatedFakeGo("go1.27.2", build_ok=False)
    retry_results, _ = _race_two_workers(monkeypatch, retry_fake)
    assert retry_fake.builds == 1
    assert retry_results == {"first": None, "second": None}


def test_a_queued_sync_reuses_the_helper_just_built(
    monkeypatch: pytest.MonkeyPatch, cgr_home: Path
) -> None:
    fake = _GatedFakeGo("go1.27.2", build_ok=True)
    results, warnings = _race_two_workers(monkeypatch, fake)

    binary = fe._cache_dir() / "out" / fe._BINARY_NAME
    assert fake.builds == 1
    assert results == {"first": binary, "second": binary}
    assert warnings == []


def test_helper_go_mod_floor_and_alias_directive() -> None:
    # The helper must require exactly the fixed-stdlib floor and keep type
    # aliases distinct on every supported Go.
    directive = _directive("go")
    assert directive is not None
    assert _version(directive) == SUPPORTED_FLOOR
    toolchain = _directive("toolchain")
    assert toolchain is None or _version(toolchain) <= SUPPORTED_FLOOR
    main = (HELPER / "main.go").read_text(encoding=cs.ENCODING_UTF8)
    assert "//go:debug gotypesalias=1" in main


def test_old_new_and_unreadable_go_versions(
    monkeypatch: pytest.MonkeyPatch, go_repo: Path, cgr_home: Path, tmp_path: Path
) -> None:
    for found in ("1.23.12", "1.26.9", "1.27.1"):
        fake = _FakeGo(f"go{found}", build_ok=True)
        facts, warnings = _run(monkeypatch, go_repo, fake)
        assert fake.builds == 0
        assert not facts.call_sites
        assert len(warnings) == 1
        assert found in warnings[0]
        assert "1.27.2" in warnings[0]

    # A fresh enough Go or a devel/unreadable version builds the helper.
    for idx, ver in enumerate(("go1.27.2", "devel +abcdef")):
        monkeypatch.setattr(settings, "CGR_HOME", tmp_path / f"ok_{idx}")
        fake = _FakeGo(ver, build_ok=True)
        _facts, warnings = _run(monkeypatch, go_repo, fake)
        assert fake.builds == 1
        assert warnings == []

    # An unreadable floor gets its own sibling cache directory.
    monkeypatch.setattr(settings, "CGR_HOME", cgr_home)
    monkeypatch.setattr(fe, "_required_go_version", lambda: None)
    unknown = fe._cache_dir()
    monkeypatch.setattr(fe, "_required_go_version", lambda: SUPPORTED_FLOOR)
    assert unknown != fe._cache_dir()
    assert unknown.parent == fe._cache_dir().parent


def test_failed_build_logged_once_and_ttl_honoured(
    monkeypatch: pytest.MonkeyPatch, go_repo: Path, cgr_home: Path, clock: _Clock
) -> None:
    fake = _FakeGo("go1.27.2", build_ok=False)
    _facts, first_warnings = _run(monkeypatch, go_repo, fake)
    assert len(first_warnings) == 1
    assert "go.mod requires go" in first_warnings[0]

    # Within TTL: skips rebuild and warns once.
    clock.now += cs.GO_FRONTEND_BUILD_FAILURE_TTL_S - 1
    _facts, cached_warnings = _run(monkeypatch, go_repo, fake)
    assert fake.builds == 1
    assert len(cached_warnings) == 1
    assert "go1.27.2" in cached_warnings[0]

    # Past TTL (even if marker mtime was refreshed): rebuilds.
    [marker] = cgr_home.rglob(fe._BUILD_FAILED_MARKER)
    clock.now += 2
    os.utime(marker, (clock.now, clock.now))
    _run(monkeypatch, go_repo, fake)
    assert fake.builds == 2

    # Clock rollback (marker dated after now): rebuilds.
    fake.build_ok = True
    clock.now -= 24 * cs.GO_FRONTEND_BUILD_FAILURE_TTL_S
    _facts, recovered_warnings = _run(monkeypatch, go_repo, fake)
    assert fake.builds == 3
    assert recovered_warnings == []


def test_timeout_and_os_errors_fall_back_without_caching_failure(
    monkeypatch: pytest.MonkeyPatch, go_repo: Path, tmp_path: Path
) -> None:
    # Timeout is retried on the next sync.
    home_timeout = tmp_path / "home_timeout"
    monkeypatch.setattr(settings, "CGR_HOME", home_timeout)
    monkeypatch.setattr(fe.shutil, "which", lambda _name: "/usr/bin/go")
    timed = _FakeGo("go1.27.2", build_ok=True, time_out_first=True)
    _run(monkeypatch, go_repo, timed)
    _facts, warnings = _run(monkeypatch, go_repo, timed)
    assert timed.builds == 2
    assert warnings == []

    # Unwritable CGR_HOME (a file) falls back with one warning.
    home_file = tmp_path / "home_file"
    home_file.write_text("", encoding=cs.ENCODING_UTF8)
    monkeypatch.setattr(settings, "CGR_HOME", home_file)
    unwritable = _FakeGo("go1.27.2", build_ok=True)
    facts, warnings = _run(monkeypatch, go_repo, unwritable)
    assert not facts.call_sites
    assert unwritable.builds == 0
    assert unwritable.runs == 0
    assert len(warnings) == 1
    assert home_file.name in warnings[0]

    # A broken `go` binary on PATH falls back with a warning and caches no marker.
    home_broken = tmp_path / "home_broken"
    monkeypatch.setattr(settings, "CGR_HOME", home_broken)
    go = tmp_path / "bin" / "go"
    go.parent.mkdir()
    go.write_bytes(b"\x00\x01 not a program\n")
    go.chmod(go.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setattr(fe.shutil, "which", lambda _name: str(go))
    monkeypatch.setattr(fe.subprocess, "run", _REAL_RUN)
    broken_warnings: list[str] = []
    sink = logger.add(broken_warnings.append, level="WARNING", format="{message}")
    try:
        first = fe.run_go_frontend(go_repo)
        second = fe.run_go_frontend(go_repo)
    finally:
        logger.remove(sink)
    failed = ls.GO_FRONTEND_BUILD_FAILED.partition("{")[0]
    assert not first.call_sites
    assert not second.call_sites
    assert len(broken_warnings) == 2
    assert all(w.startswith(failed) for w in broken_warnings)
    assert not list(home_broken.rglob(fe._BUILD_FAILED_MARKER))


def test_a_failed_build_that_prints_bytes_that_are_not_utf8_is_a_failed_build(
    monkeypatch: pytest.MonkeyPatch, go_repo: Path, cgr_home: Path
) -> None:
    fake = _PrintingFakeGo(b"go: cannot write /srv/caf\xe9/out: read-only\n")

    facts, warnings = _run(monkeypatch, go_repo, fake)
    _again, later = _run(monkeypatch, go_repo, fake)

    assert not facts.call_sites
    assert len(warnings) == 1
    assert "/srv/caf\\xe9/out: read-only" in warnings[0]
    assert fake.builds == 1
    assert len(later) == 1
    assert "go1.27.2" in later[0]


def _set_env(monkeypatch: pytest.MonkeyPatch, name: str, value: str | None) -> None:
    if value is None:
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, value)


def test_remembered_failure_invalidation_and_redaction(
    monkeypatch: pytest.MonkeyPatch, go_repo: Path, tmp_path: Path
) -> None:
    monkeypatch.setattr(fe.shutil, "which", lambda _name: "/usr/bin/go")

    # Secret GOPROXY is never written in the clear; new toolchain retries.
    home = tmp_path / "toolchain"
    monkeypatch.setattr(settings, "CGR_HOME", home)
    monkeypatch.setenv("GOPROXY", "https://user:s3cr3t-token@proxy.example.com")
    _run(monkeypatch, go_repo, _FakeGo("go1.27.2", build_ok=False))
    [marker] = home.rglob(fe._BUILD_FAILED_MARKER)
    assert "s3cr3t-token" not in marker.read_text(encoding=cs.ENCODING_UTF8)
    upgraded = _FakeGo("go1.27.3", build_ok=True)
    _run(monkeypatch, go_repo, upgraded)
    assert upgraded.builds == 1

    # Changed helper source mtime retries.
    home_src = tmp_path / "src"
    monkeypatch.setattr(settings, "CGR_HOME", home_src)
    fake_src = _FakeGo("go1.27.2", build_ok=False)
    _run(monkeypatch, go_repo, fake_src)
    with monkeypatch.context() as mp:
        mp.setattr(fe, "_newest_source_mtime", lambda: 4102444800.0)
        _run(monkeypatch, go_repo, fake_src)
    assert fake_src.builds == 2

    # Changing build-visible Go env settings retries; invisible settings keep marker.
    for idx, (name, failed_under, now) in enumerate(
        (
            ("GOPROXY", "off", "https://proxy.golang.org"),
            ("GOSUMDB", "sum.example.com", None),
            ("GOMODCACHE", None, "/warm/cache"),
            ("GOFLAGS", "-mod=vendor", "-mod=vendor -modcacherw"),
        )
    ):
        monkeypatch.setattr(settings, "CGR_HOME", tmp_path / f"vis_{idx}")
        _set_env(monkeypatch, name, failed_under)
        fake = _FakeGo("go1.27.2", build_ok=False)
        _run(monkeypatch, go_repo, fake)
        _set_env(monkeypatch, name, now)
        fake.build_ok = True
        _facts, warnings = _run(monkeypatch, go_repo, fake)
        assert fake.builds == 2, name
        assert warnings == [], name

    for idx, (name, failed_under, now) in enumerate(
        (
            ("GOFLAGS", "-modfile=alt.mod", "-modfile=other.mod"),
            ("GOFLAGS", "-mod=vendor", "-mod=mod"),
            ("GOFLAGS", None, "-tags=x"),
            ("GOWORK", "/elsewhere/go.work", None),
            ("GOOS", "linux", "windows"),
            ("CGR_UNRELATED", None, "1"),
        )
    ):
        monkeypatch.setattr(settings, "CGR_HOME", tmp_path / f"invis_{idx}")
        _set_env(monkeypatch, name, failed_under)
        fake = _FakeGo("go1.27.2", build_ok=False)
        _run(monkeypatch, go_repo, fake)
        _set_env(monkeypatch, name, now)
        _facts, warnings = _run(monkeypatch, go_repo, fake)
        assert fake.builds == 1, name
        assert len(warnings) == 1, name


def test_goenv_file_changes_retry_unless_masked_by_env(
    monkeypatch: pytest.MonkeyPatch, go_repo: Path, tmp_path: Path
) -> None:
    monkeypatch.setattr(fe.shutil, "which", lambda _name: "/usr/bin/go")

    # Unset or empty env var picks up GOENV changes.
    for idx, env_val in enumerate((None, "")):
        monkeypatch.setattr(settings, "CGR_HOME", tmp_path / f"goenv_{idx}")
        env_file = tmp_path / f"go-env-{idx}"
        env_file.write_text("GOPROXY=off\n", encoding=cs.ENCODING_UTF8)
        _set_env(monkeypatch, "GOPROXY", env_val)
        monkeypatch.setenv(cs.GO_ENV_GOENV, str(env_file))
        fake = _FakeGo("go1.27.2", build_ok=False)
        _run(monkeypatch, go_repo, fake)

        env_file.write_text(
            "GOPROXY=https://proxy.golang.org\n", encoding=cs.ENCODING_UTF8
        )
        fake.build_ok = True
        _facts, warnings = _run(monkeypatch, go_repo, fake)
        assert fake.builds == 2
        assert warnings == []

    # When env masks GOENV, editing only GOENV keeps the remembered failure.
    monkeypatch.setattr(settings, "CGR_HOME", tmp_path / "goenv_masked")
    env_file = tmp_path / "go-env-masked"
    env_file.write_text("GOPROXY=off\nGOFLAGS=-mod=vendor\n", encoding=cs.ENCODING_UTF8)
    monkeypatch.setenv("GOPROXY", "https://proxy.golang.org")
    monkeypatch.delenv(cs.GO_ENV_GOFLAGS, raising=False)
    monkeypatch.setenv(cs.GO_ENV_GOENV, str(env_file))
    fake_masked = _FakeGo("go1.27.2", build_ok=False)
    _run(monkeypatch, go_repo, fake_masked)
    env_file.write_text("GOPROXY=direct\nGOFLAGS=-mod=mod\n", encoding=cs.ENCODING_UTF8)
    _facts, warnings = _run(monkeypatch, go_repo, fake_masked)
    assert fake_masked.builds == 1
    assert len(warnings) == 1


def test_cached_helper_reuse_and_floor_guards(
    monkeypatch: pytest.MonkeyPatch, go_repo: Path, tmp_path: Path
) -> None:
    monkeypatch.setattr(fe.shutil, "which", lambda _name: "/usr/bin/go")

    # Current-floor helper is reused, but never handed to an older Go.
    monkeypatch.setattr(settings, "CGR_HOME", tmp_path / "reuse")
    fake = _FakeGo("go1.27.2", build_ok=True)
    monkeypatch.setattr(fe.subprocess, "run", fake)
    first = fe._build_tool("/usr/bin/go").path
    second = fe._build_tool("/usr/bin/go").path
    assert first is not None
    assert second == first
    assert fake.builds == 1

    older = _FakeGo("go1.27.1", build_ok=True)
    facts, warnings = _run(monkeypatch, go_repo, older)
    assert older.builds == 0
    assert older.runs == 0
    assert not facts.call_sites
    assert len(warnings) == 1
    assert "1.27.1" in warnings[0]
    assert "1.27.2" in warnings[0]

    # A helper built under a lower floor is not reused once the floor rises.
    monkeypatch.setattr(settings, "CGR_HOME", tmp_path / "lower_floor")
    current_floor = fe._required_go_version
    old_go = _FakeGo("go1.22.6", build_ok=True)
    monkeypatch.setattr(fe.subprocess, "run", old_go)
    monkeypatch.setattr(fe, "_required_go_version", lambda: (1, 22))
    assert fe._build_tool("/usr/bin/go").path is not None
    monkeypatch.setattr(fe, "_required_go_version", current_floor)
    floor_warnings: list[str] = []
    sink = logger.add(floor_warnings.append, level="WARNING", format="{message}")
    try:
        binary = fe._build_tool("/usr/bin/go").path
    finally:
        logger.remove(sink)
    assert binary is None
    assert old_go.builds == 1
    assert len(floor_warnings) == 1
    assert "1.27.2" in floor_warnings[0]


_ALIAS_FIXTURE = """package main

type Speaker interface{ Speak() string }

type Dog struct{}

func (d Dog) Speak() string { return "woof" }

type Pup = Dog

func main() { _ = Pup{} }
"""


def test_an_alias_is_not_a_second_implementer(tmp_path: Path) -> None:
    go = fe.shutil.which("go")
    if go is None:
        pytest.skip("go toolchain not available")
    if fe._build_tool(go).path is None:
        pytest.skip("gotypes tool could not build in this environment")
    (tmp_path / "go.mod").write_text("module example.com/alias\n\ngo 1.22\n")
    (tmp_path / "main.go").write_text(_ALIAS_FIXTURE, encoding=cs.ENCODING_UTF8)

    facts = fe.run_go_frontend(tmp_path)

    assert [pair.impl_line for pair in facts.implements] == [5]
