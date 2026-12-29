"""A fake `go` first on `PATH`, for tests of the Go type checker's driver.

The fake answers `go env GOVERSION` with the version a test sets, runs the
build a test sets in place of `go build` (by default, writing the helper the
test sets to the build's `-o` path), and hands anything else to the real
`go`, where there is one. The helper it builds is a shell script, so the
fake runs on POSIX systems only. `conftest.py` loads this module as a
plugin, which gives every test the `fake_go` fixture.

Beside it, what the tests of the real helper share: whether the Rust
engine's driver builds and runs the helper here, and one helper cache for a
session.
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
from functools import cache
from pathlib import Path
from typing import NamedTuple

import pytest

from codebase_rag import constants as cs
from codebase_rag.config import settings

# The oldest Go the helper builds with.
FLOOR = "go1.27.2"

needs_posix = pytest.mark.skipif(
    sys.platform == "win32", reason="the fake toolchain is a shell script"
)
# The PATH the session started with, before any test puts a fake `go` first.
_SESSION_PATH = os.environ.get("PATH", "")
# The helper's cache folder under a CGR_HOME: its prefix and the Go its
# module requires, as the driver names it.
_CACHE_DIR_FMT = "go_gotypes-{floor}"
_GO_DIRECTIVE = "go "
_PROBE_MODULE = {
    "go.mod": "module example.com/probe\n\ngo 1.21\n",
    "probe.go": "package probe\n\nfunc F() {}\n",
}


def _helper_floor() -> str:
    """The Go the helper's module requires, from its `go` directive."""
    # Imported here: the driver's module imports the parsers, which a plugin
    # loaded before them must not.
    from codebase_rag.go_type_checker import HELPER_SOURCES

    for line in (
        (HELPER_SOURCES / "go.mod").read_text(encoding=cs.ENCODING_UTF8).splitlines()
    ):
        if line.startswith(_GO_DIRECTIVE):
            return line.removeprefix(_GO_DIRECTIVE).strip()
    raise AssertionError("the helper's go.mod has no go directive")


def helper_cache() -> Path:
    """Where the driver keeps the helper it builds, under this test's
    CGR_HOME."""
    home = settings.CGR_HOME.expanduser().absolute()
    return home / _CACHE_DIR_FMT.format(floor=_helper_floor())


def share_go_helper_cache(shared: Path) -> None:
    """Have the Rust driver use `shared` as the helper's cache under this
    test's CGR_HOME, so a session builds the helper once. Where no link can
    be made the test builds its own."""
    cache_dir = helper_cache()
    cache_dir.parent.mkdir(parents=True, exist_ok=True)
    if cache_dir.exists() or cache_dir.is_symlink():
        return
    try:
        cache_dir.symlink_to(shared, target_is_directory=True)
    except OSError:
        return


# Where the driver puts the helper it built under a cache folder, and the
# names it may have there.
_HELPER_OUT = "out"
_HELPER_NAMES = ("gotypes", "gotypes.exe")


class _Probe(NamedTuple):
    """One run of the Rust driver over a one-file module: the helper it
    built, if it could, whether its run analysed the module, and what the
    run logged."""

    helper: Path | None
    analysed: bool
    messages: list[str]


@cache
def _probe() -> _Probe | None:
    """The probe run, or None without the session's `go`. Its cache is of
    this process's own, so a test's cache never answers for it."""
    from codebase_rag.go_type_checker import engine_go_run, go_type_event_text

    go = shutil.which(cs.GO_TOOLCHAIN_COMMAND, path=_SESSION_PATH)
    if go is None:
        return None
    root = Path(tempfile.mkdtemp(prefix="cgr-go-helper-probe-"))
    module = root / "probe"
    module.mkdir()
    for name, text in _PROBE_MODULE.items():
        (module / name).write_text(text, encoding=cs.ENCODING_UTF8)
    home = root / "home"
    path = os.environ.get("PATH", "")
    os.environ["PATH"] = _SESSION_PATH
    try:
        facts, events = engine_go_run(module, cgr_home=home)
    finally:
        os.environ["PATH"] = path
    out = home / _CACHE_DIR_FMT.format(floor=_helper_floor()) / _HELPER_OUT
    built = (out / name for name in _HELPER_NAMES)
    return _Probe(
        helper=next((path for path in built if path.is_file()), None),
        analysed=facts.analysed_modules == (".",) and not facts.degraded_modules,
        messages=[text for _level, text in map(go_type_event_text, events)],
    )


def needs_go_type_checker() -> Path:
    """The helper the Rust engine's driver built. Skip unless `go` is on
    the session's PATH and the driver builds the helper with it; fail where
    the helper built but its run over a one-file module did not analyse it,
    which is the driver's fault, not the environment's."""
    probe = _probe()
    if probe is None:
        pytest.skip("go toolchain not available")
    if probe.helper is None:
        pytest.skip("gotypes tool could not build in this environment")
    if not probe.analysed:
        pytest.fail(
            "the go/types helper built but its run over a one-file module "
            f"failed: {probe.messages}"
        )
    return probe.helper


_FAKE_GO = """#!/bin/sh
# A stand-in for `go`: the version and the build the test sets, and the
# real `go`, where there is one, for anything else. Each command's
# arguments are recorded, one line a command.
fake='{fake}'
printf '%s\n' "$*" >> "$fake/commands"
if [ "$1 $2" = "env GOVERSION" ]; then cat "$fake/version"; exit 0; fi
if [ "$1" = build ]; then
  echo x >> "$fake/builds"
  . "$fake/build.sh"
fi
if [ -x "$fake/real-go" ]; then exec "$fake/real-go" "$@"; fi
exit 1
"""
# The builds the fake runs: the helper written to `-o`'s path, a failure,
# and a build that never ends. The helper gets its name once it can run, as a
# sync that waits for the build lock uses it as soon as it is there.
BUILD_OK = 'cp "$fake/helper" "$3.new"; chmod +x "$3.new"; mv "$3.new" "$3"; exit 0\n'
BUILD_FAILS = "echo 'go: go.mod requires go >= 9.0' >&2; exit 1\n"
BUILD_HANGS = "exec sleep 60\n"
# A byte that is not UTF-8 in a build's output, which is shown escaped and
# leaves the exit status to decide (#3792).
BUILD_FAILS_NOT_UTF8 = "printf 'go: cannot write /srv/caf\\351/out\\n' >&2; exit 1\n"
BUILD_OK_NOT_UTF8 = "printf 'caf\\351\\n' >&2; " + BUILD_OK


class FakeGo(NamedTuple):
    """A fake `go` first on `PATH`, and the folder its behaviour is in."""

    folder: Path

    def set(
        self, version: str = FLOOR, build: str = BUILD_OK, helper: str = ""
    ) -> None:
        (self.folder / "version").write_text(f"{version}\n", encoding=cs.ENCODING_UTF8)
        (self.folder / "build.sh").write_text(build, encoding=cs.ENCODING_UTF8)
        (self.folder / "helper").write_text(
            f"#!/bin/sh\n{helper}", encoding=cs.ENCODING_UTF8
        )

    def commands(self) -> list[str]:
        """The arguments of each `go` command started since the last call,
        space-joined, leaving out the version asked and the builds."""
        record = self.folder / "commands"
        if not record.exists():
            return []
        return [
            line
            for line in records(record)
            if line != "env GOVERSION" and not line.startswith("build ")
        ]

    def builds(self) -> int:
        record = self.folder / "builds"
        return len(record.read_text().splitlines()) if record.exists() else 0


@pytest.fixture
def fake_go(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeGo:
    folder = tmp_path / "fake-go"
    folder.mkdir()
    real = shutil.which(cs.GO_TOOLCHAIN_COMMAND)
    if real is not None:
        (folder / "real-go").symlink_to(real)
    go = folder / cs.GO_TOOLCHAIN_COMMAND
    go.write_text(_FAKE_GO.format(fake=folder), encoding=cs.ENCODING_UTF8)
    go.chmod(0o755)
    monkeypatch.setenv("PATH", f"{folder}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.delenv(cs.GO_ENV_GOWORK, raising=False)
    fake = FakeGo(folder)
    fake.set()
    return fake


NOT_SET = "<unset>"
# The helper that records the GOFLAGS, the module file and the GOWORK each
# run is handed, one line a run.
RUN_ENV_RECORDER = (
    'printf "%s|%s|%s\\n" "${{GOFLAGS-{unset}}}" "${{CGR_GO_MODFILE-{unset}}}" '
    "\"${{GOWORK-{unset}}}\" >> {record}\necho '{{}}'\n"
)
# A build that records the GOFLAGS, GOWORK, GOOS and GOARCH it is handed.
BUILD_ENV_RECORDER = (
    'printf "%s|%s|%s|%s\\n" "${GOFLAGS-<unset>}" "${GOWORK-<unset>}" '
    '"${GOOS-<unset>}" "${GOARCH-<unset>}" >> "$fake/build-env"\n' + BUILD_OK
)


def records(path: Path) -> list[str]:
    """The lines a recorder wrote, read and cleared."""
    lines = path.read_text(encoding=cs.ENCODING_UTF8).splitlines()
    path.unlink()
    return lines
