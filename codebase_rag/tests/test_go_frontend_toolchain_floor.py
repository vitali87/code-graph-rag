"""The go/types helper's Go floor, and how an older Go is handled (issue #2395).

The helper builds with GOTOOLCHAIN=local, so its `go` directive is the oldest
Go that gets go/types facts. An older Go is named in one warning and falls
back to Tree-sitter, a failed build is logged once, and it is not retried on
every sync.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import stat
import threading
import time
from pathlib import Path

import pytest
from loguru import logger

from codebase_rag import constants as cs
from codebase_rag import go_type_checker
from codebase_rag import logs as ls
from codebase_rag.config import settings
from codebase_rag.parsers.go_frontend import GoSemanticFacts
from codebase_rag.tests.fake_go_toolchain import (
    BUILD_FAILS,
    BUILD_FAILS_NOT_UTF8,
    BUILD_HANGS,
    BUILD_OK,
    FLOOR,
    FakeGo,
    helper_cache,
    needs_go_type_checker,
    needs_posix,
)

HELPER = go_type_checker.HELPER_SOURCES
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
_BUILD_FAILED_MARKER = ".build-failed"
_FAILED_AT = "failed_at"
_LONG_AGO = 1_000_000_000.0
_ANSWER = "echo '{\"calls\": []}'\n"
# A build that says it began, then waits for the test before it ends as `then`
# does.
_GATED_BUILD = (
    ': > "$fake/building"\nwhile [ ! -e "$fake/go-on" ]; do sleep 0.01; done\n{then}'
)


def _directive(name: str) -> str | None:
    for line in (HELPER / "go.mod").read_text(encoding=cs.ENCODING_UTF8).splitlines():
        if line.startswith(f"{name} "):
            return line.split()[1]
    return None


def _version(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in re.findall(r"\d+", text))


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
    return home


@pytest.fixture
def old_helper(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The helper's sources, last changed long ago. A failure older than the
    sources is not remembered, and a checkout's sources are as old as the
    checkout, so a test that dates a failure needs older ones."""
    sources = _helper_copy(tmp_path / "old_gotypes")
    for source in sources.iterdir():
        os.utime(source, (_LONG_AGO, _LONG_AGO))
    monkeypatch.setattr(go_type_checker, "HELPER_SOURCES", sources)
    return sources


def _run(
    repo: Path, limits: dict[str, float | int] | None = None
) -> tuple[GoSemanticFacts, list[str]]:
    warnings: list[str] = []
    sink = logger.add(warnings.append, level="WARNING", format="{message}")
    try:
        facts = go_type_checker.engine_go_facts(repo, limits=limits)
    finally:
        logger.remove(sink)
    return facts, warnings


def _age(marker: Path, seconds: float) -> None:
    """Date the failure `marker` remembers `seconds` before now."""
    held = json.loads(marker.read_text(encoding=cs.ENCODING_UTF8))
    held[_FAILED_AT] = time.time() - seconds
    marker.write_text(json.dumps(held), encoding=cs.ENCODING_UTF8)


def _race_two_workers(fake: FakeGo, repo: Path) -> dict[str, GoSemanticFacts]:
    """Two syncs that need the helper at once, over the real build lock: the
    second starts while the first is building, and the first's build ends
    once the second has had time to queue on the lock."""
    for name in ("building", "go-on"):
        (fake.folder / name).unlink(missing_ok=True)
    results: dict[str, GoSemanticFacts] = {}

    def worker(name: str) -> None:
        results[name] = go_type_checker.engine_go_facts(
            repo, limits={"lock_poll": 0.01}
        )

    first = threading.Thread(target=worker, args=("first",))
    second = threading.Thread(target=worker, args=("second",))
    first.start()
    deadline = time.monotonic() + _RACE_TIMEOUT_S
    while not (fake.folder / "building").exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    second.start()
    time.sleep(0.2)
    (fake.folder / "go-on").touch()
    first.join(_RACE_TIMEOUT_S)
    second.join(_RACE_TIMEOUT_S)
    return results


@needs_posix
def test_parallel_syncs_share_failed_and_expired_builds(
    fake_go: FakeGo, go_repo: Path, cgr_home: Path, old_helper: Path
) -> None:
    # Both syncs pass the marker check before the first build fails; the
    # queued worker must find the marker instead of building again.
    fake_go.set(build=_GATED_BUILD.format(then=BUILD_FAILS))
    warnings: list[str] = []
    sink = logger.add(warnings.append, level="WARNING", format="{message}")
    try:
        results = _race_two_workers(fake_go, go_repo)
    finally:
        logger.remove(sink)

    assert fake_go.builds() == 1
    assert [facts.analysed_modules for facts in results.values()] == [(), ()]
    assert len(warnings) == 2
    assert sum("go.mod requires go" in w for w in warnings) == 1
    assert sum(FLOOR in w for w in warnings) == 1

    # Past the TTL, racing syncs still retry only once.
    _age(helper_cache() / _BUILD_FAILED_MARKER, cs.GO_FRONTEND_BUILD_FAILURE_TTL_S + 1)
    results = _race_two_workers(fake_go, go_repo)
    assert fake_go.builds() == 2
    assert [facts.analysed_modules for facts in results.values()] == [(), ()]


@needs_posix
def test_a_queued_sync_reuses_the_helper_just_built(
    fake_go: FakeGo, go_repo: Path, cgr_home: Path
) -> None:
    fake_go.set(build=_GATED_BUILD.format(then=BUILD_OK), helper=_ANSWER)

    results = _race_two_workers(fake_go, go_repo)

    assert fake_go.builds() == 1
    assert [facts.analysed_modules for facts in results.values()] == [(".",), (".",)]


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


@needs_posix
def test_old_new_and_unreadable_go_versions(
    monkeypatch: pytest.MonkeyPatch,
    fake_go: FakeGo,
    go_repo: Path,
    cgr_home: Path,
    tmp_path: Path,
) -> None:
    for found in ("1.23.12", "1.26.9", "1.27.1"):
        fake_go.set(version=f"go{found}", helper=_ANSWER)
        facts, warnings = _run(go_repo)
        assert fake_go.builds() == 0
        assert facts.analysed_modules == ()
        assert len(warnings) == 1
        assert found in warnings[0]
        assert "1.27.2" in warnings[0]

    # A fresh enough Go or a devel/unreadable version builds the helper.
    for built, ver in enumerate(("go1.27.2", "devel +abcdef"), start=1):
        monkeypatch.setattr(settings, "CGR_HOME", tmp_path / f"ok_{built}")
        fake_go.set(version=ver, helper=_ANSWER)
        facts, warnings = _run(go_repo)
        assert fake_go.builds() == built
        assert facts.analysed_modules == (".",)
        assert warnings == []


@needs_posix
def test_failed_build_logged_once_and_ttl_honoured(
    fake_go: FakeGo, go_repo: Path, cgr_home: Path, old_helper: Path
) -> None:
    fake_go.set(build=BUILD_FAILS)
    _facts, first_warnings = _run(go_repo)
    assert len(first_warnings) == 1
    assert "go.mod requires go" in first_warnings[0]

    # Within TTL: skips rebuild and warns once.
    [marker] = cgr_home.rglob(_BUILD_FAILED_MARKER)
    _age(marker, cs.GO_FRONTEND_BUILD_FAILURE_TTL_S - 60)
    _facts, cached_warnings = _run(go_repo)
    assert fake_go.builds() == 1
    assert len(cached_warnings) == 1
    assert FLOOR in cached_warnings[0]

    # Past TTL, whatever the marker's own mtime says: rebuilds.
    _age(marker, cs.GO_FRONTEND_BUILD_FAILURE_TTL_S + 1)
    _run(go_repo)
    assert fake_go.builds() == 2

    # Clock rollback (marker dated after now): rebuilds.
    fake_go.set(helper=_ANSWER)
    _age(marker, -24 * cs.GO_FRONTEND_BUILD_FAILURE_TTL_S)
    _facts, recovered_warnings = _run(go_repo)
    assert fake_go.builds() == 3
    assert recovered_warnings == []


@needs_posix
def test_timeout_and_os_errors_fall_back_without_caching_failure(
    monkeypatch: pytest.MonkeyPatch, fake_go: FakeGo, go_repo: Path, tmp_path: Path
) -> None:
    # Timeout is retried on the next sync.
    monkeypatch.setattr(settings, "CGR_HOME", tmp_path / "home_timeout")
    fake_go.set(build=BUILD_HANGS)
    _run(go_repo, limits={"build_timeout": 1})
    fake_go.set(helper=_ANSWER)
    _facts, warnings = _run(go_repo)
    assert fake_go.builds() == 2
    assert warnings == []

    # Unwritable CGR_HOME (a file) falls back with one warning.
    home_file = tmp_path / "home_file"
    home_file.write_text("", encoding=cs.ENCODING_UTF8)
    monkeypatch.setattr(settings, "CGR_HOME", home_file)
    facts, warnings = _run(go_repo)
    assert facts.analysed_modules == ()
    assert fake_go.builds() == 2
    assert len(warnings) == 1
    assert home_file.name in warnings[0]

    # A broken `go` binary on PATH falls back with a warning and caches no marker.
    home_broken = tmp_path / "home_broken"
    monkeypatch.setattr(settings, "CGR_HOME", home_broken)
    go = tmp_path / "bin" / "go"
    go.parent.mkdir()
    go.write_bytes(b"\x00\x01 not a program\n")
    go.chmod(go.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("PATH", str(go.parent))
    failed = ls.GO_FRONTEND_BUILD_FAILED.partition("{")[0]
    for _ in range(2):
        facts, warnings = _run(go_repo)
        assert facts.analysed_modules == ()
        assert len(warnings) == 1
        assert warnings[0].startswith(failed)
    assert not list(home_broken.rglob(_BUILD_FAILED_MARKER))


@needs_posix
def test_a_failed_build_that_prints_bytes_that_are_not_utf8_is_a_failed_build(
    fake_go: FakeGo, go_repo: Path, cgr_home: Path
) -> None:
    fake_go.set(build=BUILD_FAILS_NOT_UTF8)

    facts, warnings = _run(go_repo)
    _again, later = _run(go_repo)

    assert facts.analysed_modules == ()
    assert len(warnings) == 1
    assert "/srv/caf\\xe9/out" in warnings[0]
    assert fake_go.builds() == 1
    assert len(later) == 1
    assert FLOOR in later[0]


def _set_env(monkeypatch: pytest.MonkeyPatch, name: str, value: str | None) -> None:
    if value is None:
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, value)


def _helper_copy(folder: Path) -> Path:
    """The helper's sources at `folder`, to be changed by a test."""
    return Path(shutil.copytree(HELPER, folder))


def _builds_again(
    fake: FakeGo, repo: Path, home: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[int, list[str]]:
    """How many builds a sync makes under `home`, where an earlier one
    remembered a failure, and what it warns of."""
    monkeypatch.setattr(settings, "CGR_HOME", home)
    before = fake.builds()
    _facts, warnings = _run(repo)
    return fake.builds() - before, warnings


@needs_posix
def test_remembered_failure_invalidation_and_redaction(
    monkeypatch: pytest.MonkeyPatch, fake_go: FakeGo, go_repo: Path, tmp_path: Path
) -> None:
    # Secret GOPROXY is never written in the clear; new toolchain retries.
    home = tmp_path / "toolchain"
    monkeypatch.setenv("GOPROXY", "https://user:s3cr3t-token@proxy.example.com")
    fake_go.set(build=BUILD_FAILS)
    assert _builds_again(fake_go, go_repo, home, monkeypatch)[0] == 1
    [marker] = home.rglob(_BUILD_FAILED_MARKER)
    assert "s3cr3t-token" not in marker.read_text(encoding=cs.ENCODING_UTF8)
    fake_go.set(version="go1.27.3", helper=_ANSWER)
    assert _builds_again(fake_go, go_repo, home, monkeypatch) == (1, [])

    # Changed helper source mtime retries.
    sources = _helper_copy(tmp_path / "gotypes")
    monkeypatch.setattr(go_type_checker, "HELPER_SOURCES", sources)
    home_src = tmp_path / "src"
    fake_go.set(build=BUILD_FAILS)
    assert _builds_again(fake_go, go_repo, home_src, monkeypatch)[0] == 1
    assert _builds_again(fake_go, go_repo, home_src, monkeypatch)[0] == 0
    os.utime(sources / "main.go", (4102444800.0, 4102444800.0))
    assert _builds_again(fake_go, go_repo, home_src, monkeypatch)[0] == 1
    monkeypatch.setattr(go_type_checker, "HELPER_SOURCES", HELPER)

    # Changing build-visible Go env settings retries; invisible settings keep marker.
    for idx, (name, failed_under, now) in enumerate(
        (
            ("GOPROXY", "off", "https://proxy.golang.org"),
            ("GOSUMDB", "sum.example.com", None),
            ("GOMODCACHE", None, "/warm/cache"),
            ("GOFLAGS", "-mod=vendor", "-mod=vendor -modcacherw"),
        )
    ):
        home = tmp_path / f"vis_{idx}"
        _set_env(monkeypatch, name, failed_under)
        fake_go.set(build=BUILD_FAILS)
        assert _builds_again(fake_go, go_repo, home, monkeypatch)[0] == 1
        _set_env(monkeypatch, name, now)
        fake_go.set(helper=_ANSWER)
        assert _builds_again(fake_go, go_repo, home, monkeypatch) == (1, []), name

    fake_go.set(build=BUILD_FAILS)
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
        home = tmp_path / f"invis_{idx}"
        _set_env(monkeypatch, name, failed_under)
        assert _builds_again(fake_go, go_repo, home, monkeypatch)[0] == 1
        _set_env(monkeypatch, name, now)
        builds, warnings = _builds_again(fake_go, go_repo, home, monkeypatch)
        assert builds == 0, name
        assert len(warnings) == 1, name


@needs_posix
def test_goenv_file_changes_retry_unless_masked_by_env(
    monkeypatch: pytest.MonkeyPatch, fake_go: FakeGo, go_repo: Path, tmp_path: Path
) -> None:
    # Unset or empty env var picks up GOENV changes.
    for idx, env_val in enumerate((None, "")):
        home = tmp_path / f"goenv_{idx}"
        env_file = tmp_path / f"go-env-{idx}"
        env_file.write_text("GOPROXY=off\n", encoding=cs.ENCODING_UTF8)
        _set_env(monkeypatch, "GOPROXY", env_val)
        monkeypatch.setenv(cs.GO_ENV_GOENV, str(env_file))
        fake_go.set(build=BUILD_FAILS)
        assert _builds_again(fake_go, go_repo, home, monkeypatch)[0] == 1

        env_file.write_text(
            "GOPROXY=https://proxy.golang.org\n", encoding=cs.ENCODING_UTF8
        )
        fake_go.set(helper=_ANSWER)
        assert _builds_again(fake_go, go_repo, home, monkeypatch) == (1, [])

    # When env masks GOENV, editing only GOENV keeps the remembered failure.
    home = tmp_path / "goenv_masked"
    env_file = tmp_path / "go-env-masked"
    env_file.write_text("GOPROXY=off\nGOFLAGS=-mod=vendor\n", encoding=cs.ENCODING_UTF8)
    monkeypatch.setenv("GOPROXY", "https://proxy.golang.org")
    monkeypatch.delenv(cs.GO_ENV_GOFLAGS, raising=False)
    monkeypatch.setenv(cs.GO_ENV_GOENV, str(env_file))
    fake_go.set(build=BUILD_FAILS)
    assert _builds_again(fake_go, go_repo, home, monkeypatch)[0] == 1
    env_file.write_text("GOPROXY=direct\nGOFLAGS=-mod=mod\n", encoding=cs.ENCODING_UTF8)
    builds, warnings = _builds_again(fake_go, go_repo, home, monkeypatch)
    assert builds == 0
    assert len(warnings) == 1


@needs_posix
def test_cached_helper_reuse_and_floor_guards(
    monkeypatch: pytest.MonkeyPatch, fake_go: FakeGo, go_repo: Path, tmp_path: Path
) -> None:
    # Current-floor helper is reused, but never handed to an older Go.
    home = tmp_path / "reuse"
    fake_go.set(helper=_ANSWER)
    assert _builds_again(fake_go, go_repo, home, monkeypatch) == (1, [])
    assert _builds_again(fake_go, go_repo, home, monkeypatch) == (0, [])

    fake_go.set(version="go1.27.1", helper=_ANSWER)
    facts, warnings = _run(go_repo)
    assert fake_go.builds() == 1
    assert facts.analysed_modules == ()
    assert len(warnings) == 1
    assert "1.27.1" in warnings[0]
    assert "1.27.2" in warnings[0]

    # A helper built under a lower floor is not reused once the floor rises.
    home = tmp_path / "lower_floor"
    sources = _helper_copy(tmp_path / "gotypes")
    module = sources / "go.mod"
    text = module.read_text(encoding=cs.ENCODING_UTF8)
    module.write_text(
        re.sub(r"(?m)^go .*$", "go 1.22", text), encoding=cs.ENCODING_UTF8
    )
    fake_go.set(version="go1.22.6", helper=_ANSWER)
    with monkeypatch.context() as lowered:
        lowered.setattr(go_type_checker, "HELPER_SOURCES", sources)
        assert _builds_again(fake_go, go_repo, home, monkeypatch) == (1, [])
    builds, warnings = _builds_again(fake_go, go_repo, home, monkeypatch)
    assert builds == 0
    assert len(warnings) == 1
    assert "1.27.2" in warnings[0]


_ALIAS_FIXTURE = """package main

type Speaker interface{ Speak() string }

type Dog struct{}

func (d Dog) Speak() string { return "woof" }

type Pup = Dog

func main() { _ = Pup{} }
"""


def test_an_alias_is_not_a_second_implementer(tmp_path: Path) -> None:
    needs_go_type_checker()
    (tmp_path / "go.mod").write_text("module example.com/alias\n\ngo 1.22\n")
    (tmp_path / "main.go").write_text(_ALIAS_FIXTURE, encoding=cs.ENCODING_UTF8)

    facts, _warnings = _run(tmp_path)

    assert [pair.impl_line for pair in facts.implements] == [5]
