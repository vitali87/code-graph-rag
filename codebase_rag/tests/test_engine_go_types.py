"""The Rust engine's Go type checker driver against `frontend.py`.

Phase 3's step 5 (docs/reports/PHASE3_GO.md, section 10) ports the driver
of the Go helper to `rust/cgr_graph_rs/src/engine/go/gotypes`: the build,
its cache, lock and marker, one run per module anchor, the overlay with
#3744's `replace` and `go.work` folders, the reader of each answer, and the
events Python logs. Each is held to `frontend.py` here:

- the bounds and templates the engine holds are Python's;
- its reader accepts and refuses what `_parse_payload` does, with the same
  error, on a corpus of answers;
- through one fake `go` on `PATH`, which both drivers run, the version
  floor, a failed build and its marker, a timed-out build, a timed-out
  run, a crash, a refused answer and an empty one give the same events, in
  order; and the two share one cache and its lock;
- the overlay each hands the helper is the same, for pipes in the
  repository, in local `replace` targets and in a go.work's `use` folders,
  and in the `replace` targets of the module file a GOFLAGS -modfile names
  (#3804);
- each build and each run is handed the same GOFLAGS, GOWORK and module
  file, and a failed build's marker, keyed on the build's Go settings, is
  written alike and honoured by either side (#3807);
- with the real helper, under a -modfile, relative or absolute, and a
  go.work named by GOWORK, the facts are the same, and so is the graph the
  updater writes from each side's facts; a cold cache under -mod=vendor
  builds on both;
- a GOFLAGS or GOWORK kept in Go's settings file, where `go env -w` keeps
  one, is read alike, by the scan, each run, the build and its marker,
  with the real helper too (#3804, #3807); and a build that exits 0 but
  leaves no fresh helper is warned of once, alike (#3800);
- a pipe behind a link to a folder is hidden alike, under each spelling,
  with loops stopped and each linked folder bounded on its own (#3814); the
  marker's digest holds the settings kept in Go's settings file and no
  empty variable (#3815); and that file reads as lossy UTF-8 (#3817);
- with the real helper, uuid and afero give the same facts, where the Go
  Frontend job turns `--go-types-parity` on.

`go_types_parity.py` compares every other run of the type checker the Go
tests make.
"""

from __future__ import annotations

import errno
import inspect
import json
import os
import random
import re
import shutil
import sys
import threading
import time
from collections import Counter
from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path
from typing import NamedTuple

import pytest
from loguru import logger

from codebase_rag import constants as cs
from codebase_rag import engine_frame
from codebase_rag import logs as ls
from codebase_rag.config import settings
from codebase_rag.go_type_checker import (
    HELPER_SOURCES,
    engine_go_payload,
    engine_go_run,
    go_type_event_text,
    log_go_type_events,
)
from codebase_rag.parsers import build_lock
from codebase_rag.parsers.frontends import go as go_frontend_adapter
from codebase_rag.parsers.go.module_paths import discover_go_module_paths
from codebase_rag.parsers.go_frontend import GoSemanticFacts, frontend
from codebase_rag.tests.go_types_parity import DEST, OPTION
from codebase_rag.tests.test_go_frontend_modfile import (
    _graph,
    _keep_goflags,
    _module_with_alt_mod,
)
from codebase_rag.tests.test_symlink_policy import (
    _MODFILE_FLAGS,
    _REPLACE_LAYOUTS,
    _WORKSPACE_LAYOUTS,
    _go_module_repo,
    _go_settings_file,
    _kept_by_go_env,
    _link,
    _modfile_layout,
    _needs_go_type_checker,
    _replace_layout,
    _replacing_module,
    _workspace_layout,
    _write,
)
from codebase_rag.types_defs import ReferenceRepo
from scripts.reference_graphs import DEFAULT_CACHE, fetch, load_manifest

SEED = 3629
PAYLOADS = 2500
SHOWN = 10
# Where Python's driver and its build lock log from, and this module, which
# logs for it where it stands in for `_run_tool_once`.
FRONTEND_LOGGERS = (
    "codebase_rag.parsers.go_frontend",
    "codebase_rag.parsers.build_lock",
    __name__,
)
SHOWN_LEVELS = frozenset({"WARNING", "ERROR"})
ALL_LEVELS = frozenset({"DEBUG", "INFO", *SHOWN_LEVELS})
FLOOR = "go1.27.2"
# `afero` until its entry in `repos.json` lands (#3782), at its v1.15.0.
AFERO = ReferenceRepo(
    name="afero",
    language="go",
    repository="spf13/afero",
    commit="399bb34ad9fd8a252ad1d8bfaef96279b66dc774",
)
PINNED = ("uuid", "afero")

needs_posix = pytest.mark.skipif(
    sys.platform == "win32", reason="the fake toolchain is a shell script"
)
needs_fifos = pytest.mark.skipif(
    not hasattr(os, "mkfifo"), reason="the system makes no named pipes"
)
# The real toolchain, found before the `fake_go` fixture puts its own `go`
# first on PATH: a test that hands Go's own questions to the real one must
# skip when there is none, whatever the fake answers (#3943 review).
_REAL_GO = shutil.which(cs.GO_TOOLCHAIN_COMMAND)

type Message = tuple[str, str]


@pytest.fixture(scope="module")
def engine() -> engine_frame.Engine:
    made = engine_frame.new_engine(1)
    # The checkout builds its own crate, so the engine is always there.
    assert made is not None, "the extension lacks the engine; rebuild the crate"
    return made


@contextmanager
def python_messages(levels: frozenset[str] = SHOWN_LEVELS) -> Generator[list[Message]]:
    """What `frontend.py` logs meanwhile, at `levels`."""
    found: list[Message] = []
    handle = logger.add(
        lambda message: found.append(
            (message.record["level"].name, message.record["message"])
        ),
        level=0,
        format="{message}",
        filter=lambda record: (
            record["level"].name in levels
            and record["name"] is not None
            and record["name"].startswith(FRONTEND_LOGGERS)
        ),
    )
    try:
        yield found
    finally:
        logger.remove(handle)


def python_run(
    repo: Path, levels: frozenset[str] = SHOWN_LEVELS
) -> tuple[GoSemanticFacts, list[Message]]:
    # Python's own run, not the comparison `--go-types-parity` wraps it in.
    run = inspect.unwrap(frontend.run_go_frontend)
    with python_messages(levels) as found:
        facts = run(repo)
    return facts, found


def rust_run(
    repo: Path,
    engine: engine_frame.Engine,
    levels: frozenset[str] = SHOWN_LEVELS,
    limits: dict[str, float | int] | None = None,
    cgr_home: Path | None = None,
) -> tuple[GoSemanticFacts, list[Message]]:
    facts, events = engine_go_run(repo, engine=engine, limits=limits, cgr_home=cgr_home)
    messages = [text for text in map(go_type_event_text, events) if text[0] in levels]
    return facts, messages


# --- the bounds and templates ------------------------------------------------


def test_the_engines_bounds_and_templates_are_frontend_pys(
    engine: engine_frame.Engine,
) -> None:
    assert engine.GO_TYPES_LIMITS == {
        "probe_timeout": frontend._VERSION_PROBE_TIMEOUT,
        "build_timeout": frontend._BUILD_TIMEOUT,
        "run_timeout": frontend._RUN_TIMEOUT,
        "query_timeout": cs.GO_QUERY_TIMEOUT_S,
        "listing_limit": cs.GO_REPLACE_TARGET_MAX_ENTRIES,
        "failure_ttl": cs.GO_FRONTEND_BUILD_FAILURE_TTL_S,
        "lock_tries": frontend._LOCK_TRIES,
        "lock_poll": frontend._LOCK_POLL_SECONDS,
    }
    # Every template `frontend.py` and its build lock log, and none they do
    # not.
    logged = set(
        re.findall(
            r"ls\.(GO_FRONTEND_\w+)",
            Path(frontend.__file__).read_text(encoding=cs.ENCODING_UTF8),
        )
    ) | set(
        re.findall(
            r"ls\.(FRONTEND_BUILD_\w+)",
            Path(build_lock.__file__).read_text(encoding=cs.ENCODING_UTF8),
        )
    )
    assert set(engine.GO_TYPES_EVENTS) == logged
    assert all(isinstance(getattr(ls, name), str) for name in logged)
    assert HELPER_SOURCES == frontend._TOOL_SRC.resolve()


# --- the reader --------------------------------------------------------------

_STRINGS = ["a.go", "sub/b.go", "", "café.go", "F", "Println", "x y.go"]
_INTS = ["1", "0", "-3", "42", "7", "12"]
# Positions `int()` takes though they are no int, and ones it refuses.
_ODD_INTS = [
    "true",
    "false",
    "3.7",
    "-2.5",
    "1e2",
    '"12"',
    '" 7 "',
    '"1_0"',
    '"+4"',
    '"-0"',
]
_BAD_INTS = ['"x"', '""', '"1.5"', '"1__0"', "null", "[1]", "{}", "NaN"]
_SECTIONS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "calls": (("file", "name", "tfile"), ("line", "col", "tline", "tcol")),
    "externals": (("file", "name"), ("line", "col")),
    "implements": (("file", "ifile"), ("line", "col", "iline", "icol")),
    "compared": (("file",), ("line", "col")),
}
# Sections Python iterates to nothing, or to strs.
_ODD_SECTIONS = ["{}", '""', '"ab"']
_BAD_SECTIONS = ["null", '{"k": 1}', "5", "[1]", '[["x"]]']
_TOPS = ["[1, 2]", '"x"', "garbage", '{"calls": [', "", "{} {}", "\ufeff{}"]
_LIB_MODULE = "example.com/lib"


class _Corpus(NamedTuple):
    """One payload's generator: its randomness, and whether it may hold
    what Python refuses."""

    rng: random.Random
    noisy: bool
    lib: Path

    def chance(self, p: float) -> bool:
        return self.rng.random() < p

    def value(self, ints: bool) -> str:
        if not ints:
            return json.dumps(self.rng.choice(_STRINGS))
        if self.noisy and self.chance(0.05):
            return self.rng.choice(_BAD_INTS)
        return (
            self.rng.choice(_ODD_INTS) if self.chance(0.15) else self.rng.choice(_INTS)
        )

    def entry(self, section: str) -> str:
        texts, numbers = _SECTIONS[section]
        members = [(key, False) for key in texts] + [(key, True) for key in numbers]
        self.rng.shuffle(members)
        parts = [
            f'"{key}": {self.value(ints)}'
            for key, ints in members
            if not (self.noisy and self.chance(0.03))
        ]
        if self.chance(0.05):
            key, ints = self.rng.choice(members)
            parts.append(f'"{key}": {self.value(ints)}')
        if section == "externals" and self.chance(0.5):
            module = self.rng.choice([_LIB_MODULE, "example.com/other", None])
            if module is not None:
                parts.append(f'"module": {json.dumps(module)}')
            directory = self.rng.choice(
                [str(self.lib), str(self.lib / "x" / ".."), "/elsewhere", None, 7]
            )
            if self.chance(0.7):
                parts.append(f'"dir": {json.dumps(directory)}')
        return "{" + ", ".join(parts) + "}"

    def section(self, name: str) -> str:
        if self.chance(0.1):
            odd = _ODD_SECTIONS + (_BAD_SECTIONS if self.noisy else [])
            return self.rng.choice(odd)
        if name == "checked":
            files = [
                json.dumps(self.rng.choice(_STRINGS))
                for _ in range(self.rng.randint(0, 3))
            ]
            if self.noisy and self.chance(0.05):
                files.append(self.rng.choice(["1", "null"]))
            return "[" + ", ".join(files) + "]"
        entries = [self.entry(name) for _ in range(self.rng.randint(0, 3))]
        return "[" + ", ".join(entries) + "]"

    def payload(self) -> tuple[bytes, bytes]:
        if self.noisy and self.chance(0.1):
            line = self.rng.choice(_TOPS)
        else:
            names = [*_SECTIONS, "checked"]
            self.rng.shuffle(names)
            members = [
                f'"{name}": {self.section(name)}' for name in names if self.chance(0.8)
            ]
            line = "{" + ", ".join(members) + "}"
        end = self.rng.choice(["\n", "\r\n", ""])
        lines = [
            self.rng.choice(["go: downloading x", "", "  "])
            for _ in range(self.rng.randint(0, 2))
        ]
        lines += [line] + [""] * self.rng.randint(0, 2)
        stderr = self.rng.choice(["", "", "  go: warning\n", "a\r\nb", "\t"])
        out = end.join(lines).encode(cs.ENCODING_UTF8)
        err = stderr.encode(cs.ENCODING_UTF8)
        # A byte that is not UTF-8, in a file name or a diagnostic (#3792).
        if self.noisy and self.chance(0.05):
            cut = self.rng.randint(0, len(out))
            out = (
                out[:cut] + self.rng.choice([b"\xe9", b"\xff", b"\xf0\x9f"]) + out[cut:]
            )
        if self.noisy and self.chance(0.03):
            err += b"caf\xe9\n"
        return out, err


def _payload(rng: random.Random, lib: Path) -> tuple[bytes, bytes]:
    return _Corpus(rng, rng.random() < 0.5, lib).payload()


def _decoded(raw: bytes) -> str:
    # As `subprocess` hands a helper's output back (#3792).
    text = raw.decode(cs.ENCODING_UTF8, cs.DECODE_ERRORS_SURROGATEESCAPE)
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _python_reading(
    stdout: bytes, stderr: bytes, in_repo: dict[str, frozenset[Path]]
) -> GoSemanticFacts | None:
    """What `_run_tool_once` makes of the output of a run that exited 0."""
    out, err = _decoded(stdout), _decoded(stderr)
    if not frontend._is_utf8(out, err):
        logger.warning(ls.GO_FRONTEND_RUN_NOT_UTF8)
        return None
    return frontend._parse_payload(out, err, in_repo)


HAND_PAYLOADS: list[tuple[bytes, bytes]] = [
    (b"", b""),
    (b"not json at all", b""),
    (b"[1, 2, 3]", b""),
    (b'{"calls": [{"file": "s.go"}]}', b""),
    (b'{"calls": [], "externals": []}', b"  diagnostics\n"),
    (b'{"checked": ["a.go", 3]}', b""),
    (b'{"compared": [{"file": 1, "line": 1, "col": 1}]}', b""),
    (b'{"checked": "ab", "compared": {}}', b""),
    (b"progress\n" + b'{"calls": []}\n\n', b""),
    ('{"calls": []}\u0085{"calls": [}'.encode(), b""),
    ('{"checked": ["a\u2028b"]}'.encode(), b""),
    (b'{"externals": [{"module": "example.com/lib"}]}', b""),
    (b'{"externals": [{"module": "example.com/lib", "dir": "a\\u0000b"}]}', b""),
    # What ended the index before #3792: a position of Infinity, an int past
    # the int-string limit, nesting past the recursion limit, and output
    # that is not UTF-8.
    (
        b'{"calls": [{"file": "a", "line": Infinity, "col": 1, "name": "F", '
        b'"tfile": "a", "tline": 1, "tcol": 1}]}',
        b"",
    ),
    (b'{"calls": [{"file": "a", "line": ' + b"9" * 4301 + b"}]}", b""),
    (b'{"calls": ' + b"[" * 100_000 + b"]" * 100_000 + b"}", b""),
    (b'{"checked": ["caf\xe9.go"]}', b""),
    (b'{"checked": ["a.go"]}', b"caf\xe9\n"),
]


def test_the_reader_accepts_and_refuses_what_run_tool_once_does(
    engine: engine_frame.Engine, tmp_path: Path
) -> None:
    lib = tmp_path / "lib"
    lib.mkdir()
    in_repo = {_LIB_MODULE: frozenset({lib.resolve()})}
    rng = random.Random(SEED)  # noqa: S311 - a reproducible corpus, not a secret
    cases = HAND_PAYLOADS + [_payload(rng, lib) for _ in range(PAYLOADS)]
    differing: list[str] = []
    outcomes: list[str] = []
    with python_messages(ALL_LEVELS) as logged:
        for stdout, stderr in cases:
            logged.clear()
            expected = _python_reading(stdout, stderr, in_repo)
            expected_messages = list(logged)
            actual, events = engine_go_payload(stdout, stderr, in_repo, engine)
            actual_messages = [go_type_event_text(event) for event in events]
            if (expected, expected_messages) != (actual, actual_messages):
                differing.append(
                    f"{stdout!r} / {stderr!r}: Python {expected!r} "
                    f"{expected_messages!r}, Rust {actual!r} {actual_messages!r}"
                )
            outcomes.append(
                "refused" if expected is None else "facts" if any(expected) else "empty"
            )
            outcomes.extend(level for level, _ in expected_messages)
    assert not differing, f"{len(differing)} of {len(cases)} differ:\n" + "\n".join(
        differing[:SHOWN]
    )
    # The corpus reaches every kind of answer and both messages, each often.
    counts = Counter(outcomes)
    assert min(counts["refused"], counts["facts"], counts["ERROR"]) > 500, counts
    assert min(counts["empty"], counts["WARNING"]) > 10, counts


# --- the build, the runs and their events, through a fake `go` ---------------

_FAKE_GO = """#!/bin/sh
# A stand-in for `go`: the version and the build the test sets, and the
# real `go`, where there is one, for anything else.
fake='{fake}'
if [ "$1 $2" = "env GOVERSION" ]; then cat "$fake/version"; exit 0; fi
if [ "$1" = build ]; then
  echo x >> "$fake/builds"
  . "$fake/build.sh"
fi
if [ -x "$fake/real-go" ]; then exec "$fake/real-go" "$@"; fi
exit 1
"""
# The builds the fake runs: the helper written to `-o`'s path, a failure,
# and a build that never ends.
BUILD_OK = 'cp "$fake/helper" "$3"; chmod +x "$3"; exit 0\n'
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


def _two_modules(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    _write(repo / "go.mod", "module example.com/root\n\ngo 1.22\n")
    _write(repo / "sub" / "go.mod", "module example.com/sub\n\ngo 1.22\n")
    return repo


def _home(tmp_path: Path, name: str) -> Path:
    home = tmp_path / name
    home.mkdir()
    return home


def _build_settings_digest() -> str:
    """The digest of the Go settings Python's build of the helper takes."""
    return frontend._go_settings(
        frontend._host_build_env(), str(frontend._cache_dir() / frontend._BUILD_SRC)
    )


def _in(home: Path, messages: list[Message]) -> list[Message]:
    # A message names its cache; two homes are told apart only by that.
    return [(level, text.replace(str(home), "<home>")) for level, text in messages]


@needs_posix
def test_an_old_go_is_named_alike_and_never_built(
    fake_go: FakeGo, tmp_path: Path, engine: engine_frame.Engine
) -> None:
    fake_go.set(version="go1.27.1")
    repo = _two_modules(tmp_path)

    expected = python_run(repo)
    actual = rust_run(repo, engine)

    assert actual == expected
    assert [text for _, text in expected[1]] == [
        ls.GO_FRONTEND_TOOLCHAIN_TOO_OLD.format(required="1.27.2", found="1.27.1")
    ]
    assert fake_go.builds() == 0


@needs_posix
@pytest.mark.parametrize(
    "build", [BUILD_FAILS, BUILD_FAILS_NOT_UTF8], ids=["utf8", "not-utf8"]
)
def test_a_failed_build_is_warned_of_remembered_and_shared_alike(
    fake_go: FakeGo,
    tmp_path: Path,
    engine: engine_frame.Engine,
    monkeypatch: pytest.MonkeyPatch,
    build: str,
) -> None:
    fake_go.set(build=build)
    repo = _two_modules(tmp_path)
    python_home = _home(tmp_path, "python-home")
    rust_home = _home(tmp_path, "rust-home")
    monkeypatch.setattr(settings, "CGR_HOME", python_home)

    expected = [python_run(repo), python_run(repo)]
    actual = [rust_run(repo, engine, cgr_home=rust_home) for _ in range(2)]

    assert [_in(python_home, run[1]) for run in expected] == [
        _in(rust_home, run[1]) for run in actual
    ]
    assert [run[0] for run in actual] == [run[0] for run in expected]
    assert expected[0][1][0][1].startswith(ls.GO_FRONTEND_BUILD_FAILED.split("{")[0])
    assert expected[1][1][0][1].startswith(
        ls.GO_FRONTEND_BUILD_FAILED_EARLIER.split("{")[0]
    )
    assert fake_go.builds() == 2
    # Each reads the other's marker: neither builds again within the hour.
    assert _in(python_home, rust_run(repo, engine, cgr_home=python_home)[1]) == _in(
        python_home, expected[1][1]
    )
    monkeypatch.setattr(settings, "CGR_HOME", rust_home)
    assert _in(rust_home, python_run(repo)[1]) == _in(rust_home, actual[1][1])
    assert fake_go.builds() == 2
    # An hour on, both build again.
    for home in (python_home, rust_home):
        [marker] = home.rglob(frontend._BUILD_FAILED_MARKER)
        aged = time.time() - cs.GO_FRONTEND_BUILD_FAILURE_TTL_S - 1
        marker.write_text(
            json.dumps(
                {
                    "go_version": FLOOR,
                    "go_settings": _build_settings_digest(),
                    "failed_at": aged,
                }
            ),
            encoding=cs.ENCODING_UTF8,
        )
    monkeypatch.setattr(settings, "CGR_HOME", python_home)
    python_again = python_run(repo)
    rust_again = rust_run(repo, engine, cgr_home=rust_home)
    assert _in(python_home, python_again[1]) == _in(rust_home, rust_again[1])
    assert fake_go.builds() == 4


@needs_posix
def test_a_timed_out_build_is_warned_of_alike_and_not_remembered(
    fake_go: FakeGo,
    tmp_path: Path,
    engine: engine_frame.Engine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_go.set(build=BUILD_HANGS)
    repo = _two_modules(tmp_path)
    monkeypatch.setattr(frontend, "_BUILD_TIMEOUT", 1)

    expected = python_run(repo)
    actual = rust_run(repo, engine, limits={"build_timeout": 1})

    assert actual == expected
    assert [text for _, text in expected[1]] == [
        ls.GO_FRONTEND_BUILD_FAILED.format(stderr="timed out after 1s")
    ]
    assert not list(settings.CGR_HOME.rglob(frontend._BUILD_FAILED_MARKER))


# The helper the fake builds: the root module's run as each case has it,
# `sub`'s answering one call site.
_SUB_ANSWER = (
    '{"calls": [{"file": "s.go", "line": 3, "col": 1, "name": "Do", '
    '"tfile": "s.go", "tline": 1, "tcol": 5}], "checked": ["s.go"]}'
)
RUNS = {
    "a timeout": "exec sleep 60",
    "a crash": "echo boom >&2; exit 2",
    "a signal": "kill -9 $$",
    "an answer refused": "echo 'not json'; echo oops >&2",
    "an answer of the wrong shape": "echo '[1, 2]'",
    "an empty answer with diagnostics": "echo '{}'; echo 'go: no Go files' >&2",
    "an answer": 'echo \'{"externals": [{"file": "m.go", "line": 1, "col": 0, "name": "F"}]}\'',
    # What ended the index before #3792.
    "a position of Infinity": (
        'echo \'{"calls": [{"file": "m.go", "line": Infinity, "col": 1, '
        '"name": "F", "tfile": "m.go", "tline": 1, "tcol": 1}]}\''
    ),
    "an answer that is not UTF-8": 'printf \'{"checked": ["caf\\351.go"]}\\n\'',
    "diagnostics that are not UTF-8": "echo '{}'; printf 'caf\\351\\n' >&2",
}


@needs_posix
@pytest.mark.parametrize("case", sorted(RUNS))
def test_each_way_a_run_ends_gives_the_same_events(
    fake_go: FakeGo,
    tmp_path: Path,
    engine: engine_frame.Engine,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    fake_go.set(
        helper=f"case \"$1\" in\n*/sub) echo '{_SUB_ANSWER}' ;;\n*) {RUNS[case]} ;;\nesac\n"
    )
    repo = _two_modules(tmp_path)
    monkeypatch.setattr(frontend, "_RUN_TIMEOUT", 1)

    expected = python_run(repo)
    # The same cache: the engine reuses the helper Python just built.
    actual = rust_run(repo, engine, limits={"run_timeout": 1})

    assert actual == expected
    assert fake_go.builds() == 1
    assert expected[0].call_sites
    failed = expected[0].degraded_modules == (".",)
    assert failed == (case not in {"an answer", "an empty answer with diagnostics"})


@needs_posix
def test_a_helper_either_builds_is_the_others(
    fake_go: FakeGo,
    tmp_path: Path,
    engine: engine_frame.Engine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_go.set(helper="echo '{}'")
    repo = _two_modules(tmp_path)

    python_run(repo)
    rust_run(repo, engine)
    assert fake_go.builds() == 1
    monkeypatch.setattr(settings, "CGR_HOME", _home(tmp_path, "other-home"))
    rust_run(repo, engine)
    python_run(repo)
    assert fake_go.builds() == 2


@needs_posix
def test_a_build_that_prints_bytes_that_are_not_utf8_succeeds_alike(
    fake_go: FakeGo, tmp_path: Path, engine: engine_frame.Engine
) -> None:
    fake_go.set(build=BUILD_OK_NOT_UTF8, helper="echo '{}'")
    repo = _two_modules(tmp_path)

    expected = python_run(repo)
    actual = rust_run(repo, engine, cgr_home=_home(tmp_path, "rust-home"))

    assert actual == expected
    assert expected[1] == []
    assert expected[0].analysed_modules == (".", "sub")
    assert fake_go.builds() == 2


def test_a_relative_home_s_cache_is_absolute_on_both_sides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # `go build` runs in the cache's `src` folder, so the helper's `-o` must
    # not be relative to the working folder (#3943 review).
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(settings, "CGR_HOME", Path("relative-home"))

    cache = frontend._cache_dir()

    assert cache.is_absolute()
    assert cache.parent == tmp_path / "relative-home"


@needs_posix
def test_a_cache_that_cannot_be_written_is_a_failed_build_alike(
    fake_go: FakeGo,
    tmp_path: Path,
    engine: engine_frame.Engine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A file where CGR_HOME must be: the cache cannot be made (#3792).
    home = tmp_path / "home-file"
    home.write_text("", encoding=cs.ENCODING_UTF8)
    monkeypatch.setattr(settings, "CGR_HOME", home)
    repo = _two_modules(tmp_path)

    expected = [python_run(repo), python_run(repo)]
    actual = [rust_run(repo, engine) for _ in range(2)]

    assert actual == expected
    # The build lock makes the cache's folder, and cannot (#3794).
    cache = frontend._cache_dir()
    assert [text for _, text in expected[0][1]] == [
        ls.FRONTEND_BUILD_LOCK_UNUSABLE.format(
            error=f"[Errno 20] Not a directory: {str(cache)!r}"
        )
    ]
    # Not remembered: the second sync says the same, not "earlier".
    assert expected[1] == expected[0]
    assert fake_go.builds() == 0


@needs_posix
def test_a_go_that_cannot_start_for_the_build_is_a_failed_build_alike(
    tmp_path: Path, engine: engine_frame.Engine
) -> None:
    repo = _two_modules(tmp_path)
    missing = tmp_path / "no-go-here"

    with python_messages() as expected:
        assert frontend._build_tool(str(missing)) is None
    _raw, events = engine.go_type_facts(
        repo,
        discover_go_module_paths(repo),
        missing,
        HELPER_SOURCES,
        _home(tmp_path, "rust-home"),
        [],
    )
    actual = [
        text for text in map(go_type_event_text, events) if text[0] in SHOWN_LEVELS
    ]

    assert actual == expected
    assert expected == [
        (
            "WARNING",
            ls.GO_FRONTEND_BUILD_FAILED.format(
                stderr=f"[Errno 2] No such file or directory: {str(missing)!r}"
            ),
        )
    ]
    assert not list(tmp_path.rglob(frontend._BUILD_FAILED_MARKER))


def _lock() -> Path:
    return frontend._cache_dir() / frontend._BUILD_LOCK


def _quick_locks(monkeypatch: pytest.MonkeyPatch) -> dict[str, float | int]:
    """Python's build lock and the engine's given the same short wait."""
    monkeypatch.setattr(frontend, "_LOCK_TRIES", 3)
    monkeypatch.setattr(frontend, "_LOCK_POLL_SECONDS", 0.01)
    return {"lock_tries": 3, "lock_poll": 0.01}


@contextmanager
def _held_lock() -> Generator[None]:
    """The helper's build lock, held as another process holds it."""
    _lock().parent.mkdir(parents=True, exist_ok=True)
    held = build_lock.acquire_build_lock(_lock(), lambda: False, 1, 0)
    assert held is not None
    try:
        yield
    finally:
        build_lock.release_build_lock(held)


@needs_posix
def test_a_wait_for_a_held_lock_that_runs_out_is_warned_of_alike(
    fake_go: FakeGo,
    tmp_path: Path,
    engine: engine_frame.Engine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_go.set(helper="echo '{}'")
    repo = _two_modules(tmp_path)
    limits = _quick_locks(monkeypatch)

    with _held_lock():
        expected = python_run(repo)
        actual = rust_run(repo, engine, limits=limits)

    assert actual == expected
    assert [text for _, text in expected[1]] == [
        ls.FRONTEND_BUILD_LOCK_TIMED_OUT.format(lock=_lock(), seconds=0.03)
    ]
    assert fake_go.builds() == 0


@needs_posix
def test_a_held_lock_is_waited_for_until_it_frees_alike(
    fake_go: FakeGo,
    tmp_path: Path,
    engine: engine_frame.Engine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_go.set(helper="echo '{}'")
    repo = _two_modules(tmp_path)
    monkeypatch.setattr(frontend, "_LOCK_POLL_SECONDS", 0.01)
    limits = {"lock_poll": 0.01}

    # Held by another holder, which lets go part way through the wait.
    runs = []
    for run in (
        lambda: python_run(repo),
        lambda: rust_run(repo, engine, limits=limits),
    ):
        monkeypatch.setattr(settings, "CGR_HOME", _home(tmp_path, f"home{len(runs)}"))
        held = build_lock.acquire_build_lock(_lock(), lambda: False, 1, 0)
        assert held is not None
        threading.Timer(0.3, build_lock.release_build_lock, (held,)).start()
        runs.append(run())

    assert runs[1] == runs[0]
    assert runs[0][1] == []
    assert runs[0][0].analysed_modules == (".", "sub")
    assert fake_go.builds() == 2


@needs_posix
def test_a_lock_whose_folder_is_a_file_is_given_up_alike(
    fake_go: FakeGo, tmp_path: Path, engine: engine_frame.Engine
) -> None:
    repo = _two_modules(tmp_path)
    cache = frontend._cache_dir()
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text("", encoding=cs.ENCODING_UTF8)

    expected = python_run(repo)
    actual = rust_run(repo, engine)

    assert actual == expected
    assert [text for _, text in expected[1]] == [
        ls.FRONTEND_BUILD_LOCK_UNUSABLE.format(
            error=f"[Errno 17] File exists: {str(cache)!r}"
        )
    ]
    assert fake_go.builds() == 0


@needs_posix
@pytest.mark.parametrize("refusal", ["dangling-link", "read-only-folder"])
def test_a_lock_the_os_refuses_is_given_up_at_once_alike(
    fake_go: FakeGo,
    tmp_path: Path,
    engine: engine_frame.Engine,
    monkeypatch: pytest.MonkeyPatch,
    refusal: str,
) -> None:
    # Each refusal holds for every retry, so neither waits: a wait would
    # take the five minutes of the default polls.
    repo = _two_modules(tmp_path)
    cache = frontend._cache_dir()
    cache.mkdir(parents=True)
    if refusal == "dangling-link":
        _link(_lock(), str(tmp_path / "missing" / "lock"))
        code = errno.ENOENT
    else:
        if os.geteuid() == 0:
            pytest.skip("root writes a read-only folder anyway")
        cache.chmod(0o555)
        code = errno.EACCES
    try:
        started = time.monotonic()
        expected = [python_run(repo), python_run(repo)]
        actual = [rust_run(repo, engine) for _ in range(2)]
        elapsed = time.monotonic() - started
    finally:
        cache.chmod(0o755)

    assert actual == expected
    error = OSError(code, os.strerror(code), str(_lock()))
    assert [text for _, text in expected[0][1]] == [
        ls.FRONTEND_BUILD_LOCK_UNUSABLE.format(error=error)
    ]
    # Not remembered: each sync asks the OS again.
    assert expected[1] == expected[0]
    assert elapsed < frontend._LOCK_POLL_SECONDS * 4
    assert fake_go.builds() == 0


# --- the overlay -------------------------------------------------------------

# The helper that records the overlay each run is handed, one line a run.
_RECORDER = (
    'if [ -n "$CGR_GO_OVERLAY" ]; then cat "$CGR_GO_OVERLAY" >> {record}; '
    "else printf none >> {record}; fi\necho >> {record}\necho '{{}}'\n"
)


def _overlays(
    fake: FakeGo, run: Callable[[], tuple[GoSemanticFacts, list[Message]]]
) -> tuple[list[str], GoSemanticFacts, list[Message]]:
    record = fake.folder / "overlays"
    record.unlink(missing_ok=True)
    facts, messages = run()
    handed = record.read_text(encoding=cs.ENCODING_UTF8).splitlines()
    return handed, facts, messages


def _repository_pipes(root: Path) -> Path:
    repo = _go_module_repo(root)
    os.mkfifo(repo / "zz.go")
    (repo / "build").mkdir()
    os.mkfifo(repo / "build" / "zz.go")
    pipe = root / "pipe"
    os.mkfifo(pipe)
    _link(repo / "yy.go", str(pipe))
    _link(repo / "alias.go", "m.go")
    _link(repo / "dangling.go", "missing.go")
    return repo


def _sibling_modules(root: Path) -> Path:
    repo = root / "repo"
    _write(repo / "lib" / "go.mod", "module example.com/lib\n\ngo 1.21\n")
    _write(repo / "lib" / "lib.go", "package lib\n\nfunc F() {}\n")
    _replacing_module(repo / "app", "../lib")
    os.mkfifo(repo / "lib" / "zz.go")
    return repo


def _broken_replace(root: Path) -> Path:
    # `go mod edit -json` refuses it, which Python logs at debug.
    repo = root / "repo"
    _write(repo / "go.mod", "module example.com/app\n\ngo 1.21\n\nreplace (\n")
    os.mkfifo(repo / "zz.go")
    return repo


# Where the linked package's module is, from the repository, for each kind
# of #3814's layouts but the module itself: a `replace` target outside it or
# inside it, or a module a go.work beside it uses.
_LINKED_LIBS = {
    "outside replace": "../lib",
    "in-repo replace": "./vendor_lib",
    "use": "../lib",
}
_IMPORTER = (
    'package main\n\nimport "example.com/{module}/sub"\n\n'
    "func main() {{\n\tsub.G()\n}}\n"
)


def _linked_package(root: Path, kind: str) -> Path:
    """A package behind a link to a folder, holding a pipe, which Go opens by
    the link's spelling (#3814), in the module itself or in a module of
    `_LINKED_LIBS`."""
    target = root / "ext_sub"
    _write(target / "sub.go", "package sub\n\nfunc G() {}\n")
    os.mkfifo(target / "zz.go")
    repo = root / "repo"
    module = "app" if kind == "the module" else "lib"
    _write(repo / "main.go", _IMPORTER.format(module=module))
    gomod = "module example.com/app\n\ngo 1.21\n"
    if kind == "the module":
        _link(repo / "sub", str(target), directory=True)
    else:
        lib = Path(os.path.normpath(repo / _LINKED_LIBS[kind]))
        _write(lib / "go.mod", "module example.com/lib\n\ngo 1.21\n")
        _link(lib / "sub", str(target), directory=True)
    if kind == "use":
        _write(root / "go.work", "go 1.21\n\nuse (\n\t./repo\n\t./lib\n)\n")
    elif kind != "the module":
        gomod += (
            "\nrequire example.com/lib v0.0.0\n\n"
            f"replace example.com/lib => {_LINKED_LIBS[kind]}\n"
        )
    _write(repo / "go.mod", gomod)
    return repo


def _linked_spellings_and_loops(root: Path) -> Path:
    """One folder reached by two links, and links back up the way down: one
    to its own folder, and a cycle of two (#3814)."""
    shared = root / "shared"
    shared.mkdir()
    os.mkfifo(shared / "zz.go")
    repo = _go_module_repo(root)
    (repo / "a").mkdir()
    (repo / "b").mkdir()
    os.mkfifo(repo / "a" / "p.go")
    _link(repo / "link_one", str(shared), directory=True)
    _link(repo / "link_two", str(shared), directory=True)
    _link(repo / "a" / "self_loop", str(repo / "a"), directory=True)
    _link(repo / "a" / "to_b", str(repo / "b"), directory=True)
    _link(repo / "b" / "to_a", str(repo / "a"), directory=True)
    return repo


LAYOUTS: dict[str, Callable[[Path], Path]] = {
    "pipes in the repository": _repository_pipes,
    **{
        f"a linked package, {kind}": (
            lambda root, kind=kind: _linked_package(root, kind)
        )
        for kind in ("the module", *_LINKED_LIBS)
    },
    "linked folders under two spellings and loops": _linked_spellings_and_loops,
    "a sibling module": _sibling_modules,
    "a go.mod go cannot read": _broken_replace,
    **{
        f"a replace, {layout}": (
            lambda root, layout=layout: _replace_layout(root, layout)[0]
        )
        for layout in _REPLACE_LAYOUTS
    },
    **{
        f"a workspace, {layout}": (
            lambda root, layout=layout: _workspace_layout(root, layout)[0]
        )
        for layout in _WORKSPACE_LAYOUTS
    },
}


def _needs_go() -> None:
    if _REAL_GO is None:
        pytest.skip("go toolchain not available")


@needs_posix
@pytest.mark.parametrize("layout", sorted(LAYOUTS))
def test_each_driver_hands_the_helper_the_same_overlay(
    fake_go: FakeGo, tmp_path: Path, engine: engine_frame.Engine, layout: str
) -> None:
    _needs_go()
    record = fake_go.folder / "overlays"
    fake_go.set(helper=_RECORDER.format(record=record))
    repo = LAYOUTS[layout](tmp_path)

    expected = _overlays(fake_go, lambda: python_run(repo, ALL_LEVELS))
    actual = _overlays(fake_go, lambda: rust_run(repo, engine, ALL_LEVELS))

    assert actual == expected
    assert all(overlay != "none" for overlay in expected[0])
    assert expected[1].degraded_modules == ()


@needs_posix
def test_a_workspace_turned_off_hands_the_same_overlay(
    fake_go: FakeGo,
    tmp_path: Path,
    engine: engine_frame.Engine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _needs_go()
    fake_go.set(helper=_RECORDER.format(record=fake_go.folder / "overlays"))
    monkeypatch.setenv(cs.GO_ENV_GOWORK, cs.GO_WORK_OFF)
    repo, _pipe = _workspace_layout(tmp_path, "use")

    expected = _overlays(fake_go, lambda: python_run(repo, ALL_LEVELS))
    actual = _overlays(fake_go, lambda: rust_run(repo, engine, ALL_LEVELS))

    assert actual == expected
    assert expected[0] == ["none"]


@needs_posix
def test_a_replace_targets_listing_is_cut_at_the_same_entry(
    fake_go: FakeGo,
    tmp_path: Path,
    engine: engine_frame.Engine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _needs_go()
    fake_go.set(helper=_RECORDER.format(record=fake_go.folder / "overlays"))
    repo, _pipe, _opened, _module = _replace_layout(tmp_path, "outside")
    for extra in range(3):
        _write(tmp_path / "lib" / f"extra{extra}.go", "package lib\n")
    monkeypatch.setattr(cs, "GO_REPLACE_TARGET_MAX_ENTRIES", 2)

    expected = _overlays(fake_go, lambda: python_run(repo))
    actual = _overlays(
        fake_go, lambda: rust_run(repo, engine, limits={"listing_limit": 2})
    )

    assert actual == expected
    assert [text for _, text in expected[2]] == [
        ls.GO_FRONTEND_REPLACE_LISTING_CUT.format(target=tmp_path / "lib", limit=2)
    ]


@needs_posix
def test_a_link_to_the_root_folder_is_cut_alike_and_hides_no_other_pipe(
    fake_go: FakeGo,
    tmp_path: Path,
    engine: engine_frame.Engine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Each linked folder is listed after every unlinked one and bounded on
    # its own, with the warning a cut `replace` listing gives (#3814).
    _needs_go()
    fake_go.set(helper=_RECORDER.format(record=fake_go.folder / "overlays"))
    repo = _go_module_repo(tmp_path)
    (repo / "real").mkdir()
    os.mkfifo(repo / "real" / "unlinked.go")
    other = tmp_path / "other"
    other.mkdir()
    os.mkfifo(other / "linked.go")
    _link(repo / "a_to_root", "/", directory=True)
    _link(repo / "z_other", str(other), directory=True)
    monkeypatch.setattr(cs, "GO_REPLACE_TARGET_MAX_ENTRIES", 5)

    expected = _overlays(fake_go, lambda: python_run(repo))
    actual = _overlays(
        fake_go, lambda: rust_run(repo, engine, limits={"listing_limit": 5})
    )

    assert actual == expected
    [overlay] = {json.dumps(json.loads(text)) for text in expected[0]}
    assert {
        str(repo / "real" / "unlinked.go"),
        str(repo / "z_other" / "linked.go"),
    } <= set(json.loads(overlay)["Replace"])
    assert [text for _, text in expected[2]] == [
        ls.GO_FRONTEND_REPLACE_LISTING_CUT.format(target=repo / "a_to_root", limit=5)
    ]


# --- a -modfile in GOFLAGS and the user's go.work (#3804, #3807) -------------

_NOT_SET = "<unset>"
# The helper that records the GOFLAGS, the module file and the GOWORK each
# run is handed, one line a run.
_ENV_RECORDER = (
    'printf "%s|%s|%s\\n" "${{GOFLAGS-{unset}}}" "${{CGR_GO_MODFILE-{unset}}}" '
    "\"${{GOWORK-{unset}}}\" >> {record}\necho '{{}}'\n"
)
# A build that records the GOFLAGS, GOWORK, GOOS and GOARCH it is handed.
_BUILD_ENV_RECORDER = (
    'printf "%s|%s|%s|%s\\n" "${GOFLAGS-<unset>}" "${GOWORK-<unset>}" '
    '"${GOOS-<unset>}" "${GOARCH-<unset>}" >> "$fake/build-env"\n' + BUILD_OK
)


def _set_env(monkeypatch: pytest.MonkeyPatch, name: str, value: str | None) -> None:
    if value is None:
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, value)


def _records(path: Path) -> list[str]:
    lines = path.read_text(encoding=cs.ENCODING_UTF8).splitlines()
    path.unlink()
    return lines


# GOFLAGS and GOWORK, and the run of each anchor is handed the GOFLAGS
# without its -modfile fields, the module file the last names, and the
# user's GOWORK, as `_run_tool_once` hands them (#3805).
_RUN_SETTINGS = [
    (None, None),
    ("", None),
    ("-modfile=alt.mod", None),
    ("-mod=mod --modfile=alt.mod", None),
    ("-modfile=alt.mod -mod=mod", None),
    ("-tags=x '-modfile=alt b.mod' -mod=mod", None),
    ('-tags=x\t"-modfile=alt b.mod"', None),
    ("-modfile=other.mod -modfile=/abs/alt.mod", None),
    ("-modfile=alt.mod -modfile=", None),
    ("-modfile", None),
    ("-mod=mod", None),
    ("-modfile=alt.mod", "{root}/go.work"),
]


@needs_posix
@pytest.mark.parametrize(("goflags", "gowork"), _RUN_SETTINGS)
def test_each_run_is_handed_the_same_goflags_module_file_and_go_work(
    fake_go: FakeGo,
    tmp_path: Path,
    engine: engine_frame.Engine,
    monkeypatch: pytest.MonkeyPatch,
    goflags: str | None,
    gowork: str | None,
) -> None:
    _needs_go()
    record = fake_go.folder / "run-env"
    fake_go.set(helper=_ENV_RECORDER.format(record=record, unset=_NOT_SET))
    repo = _two_modules(tmp_path)
    _set_env(monkeypatch, cs.GO_ENV_GOFLAGS, goflags)
    _set_env(monkeypatch, cs.GO_ENV_GOWORK, gowork and gowork.format(root=tmp_path))

    expected = python_run(repo, ALL_LEVELS)
    expected_records = _records(record)
    actual = rust_run(repo, engine, ALL_LEVELS)

    assert (actual, _records(record)) == (expected, expected_records)
    assert len(expected_records) == 2
    assert expected[0].analysed_modules == (".", "sub")


# GOFLAGS, each with the user's GOWORK and a GOOS of their own: the helper's
# build keeps -modcacherw alone and takes GOWORK=off and the host's target
# (#3806).
_BUILD_GOFLAGS = [
    None,
    "",
    "-modfile=alt.mod",
    "-mod=vendor -tags=x",
    "-mod=vendor -modcacherw",
    "--modcacherw '-modfile=alt b.mod' -mod=mod",
    "'-modcacherw=false'\t-modfile=alt.mod",
]


@needs_posix
@pytest.mark.parametrize("goflags", _BUILD_GOFLAGS)
def test_each_build_is_handed_the_same_goflags_and_go_work(
    fake_go: FakeGo,
    tmp_path: Path,
    engine: engine_frame.Engine,
    monkeypatch: pytest.MonkeyPatch,
    goflags: str | None,
) -> None:
    fake_go.set(build=_BUILD_ENV_RECORDER, helper="echo '{}'")
    record = fake_go.folder / "build-env"
    repo = _two_modules(tmp_path)
    _set_env(monkeypatch, cs.GO_ENV_GOFLAGS, goflags)
    monkeypatch.setenv(cs.GO_ENV_GOWORK, str(tmp_path / "go.work"))
    monkeypatch.setenv("GOOS", "windows")

    expected = python_run(repo)
    expected_records = _records(record)
    actual = rust_run(repo, engine, cgr_home=_home(tmp_path, "rust-home"))

    assert (actual, _records(record)) == (expected, expected_records)
    [built] = expected_records
    assert built.split("|")[1:] == [cs.GO_WORK_OFF, _NOT_SET, _NOT_SET]
    assert fake_go.builds() == 2


@needs_posix
def test_a_failed_builds_marker_is_written_and_honoured_alike(
    fake_go: FakeGo,
    tmp_path: Path,
    engine: engine_frame.Engine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # One cache, as a user's is: each side honours the other's marker while
    # the Go settings the build reads stay as they were, and builds again
    # once one changes (#3806). A value that is not UTF-8 is digested as
    # Python's os.environ holds it.
    fake_go.set(build=BUILD_FAILS)
    repo = _two_modules(tmp_path)
    monkeypatch.setenv("GOPROXY", "off")
    monkeypatch.setenv("GONOSUMDB", "caf\udce9.example.com")
    marker = frontend._cache_dir() / frontend._BUILD_FAILED_MARKER

    python_fails = python_run(repo)
    by_python = json.loads(marker.read_text(encoding=cs.ENCODING_UTF8))
    rust_honours = rust_run(repo, engine)
    monkeypatch.setenv("GOPROXY", "https://proxy.example.com")
    rust_fails = rust_run(repo, engine)
    by_rust = json.loads(marker.read_text(encoding=cs.ENCODING_UTF8))
    python_honours = python_run(repo)
    # Settings the build never reads keep the failure on both sides.
    monkeypatch.setenv(cs.GO_ENV_GOFLAGS, "-modfile=alt.mod -mod=vendor")
    monkeypatch.setenv(cs.GO_ENV_GOWORK, str(tmp_path / "go.work"))
    monkeypatch.setenv("GOOS", "windows")
    still = [rust_run(repo, engine), python_run(repo)]

    assert rust_fails == python_fails
    assert rust_honours == python_honours == still[0] == still[1]
    assert python_fails[1][0][1].startswith(ls.GO_FRONTEND_BUILD_FAILED.split("{")[0])
    assert python_honours[1][0][1].startswith(
        ls.GO_FRONTEND_BUILD_FAILED_EARLIER.split("{")[0]
    )
    assert (
        list(by_python)
        == list(by_rust)
        == [
            "go_version",
            "go_settings",
            "failed_at",
        ]
    )
    assert by_rust["go_settings"] == _build_settings_digest()
    assert by_python["go_settings"] != by_rust["go_settings"]
    assert fake_go.builds() == 2


# What the indexed module's settings name: a -modfile by its path from the
# module and by an absolute one, and a go.work of the user's that uses the
# module and `lib`, named by GOWORK. Each is meant for the loads and never
# for the helper's build.
_USER_MODULE_SETTINGS = {
    "relative-modfile": (cs.GO_ENV_GOFLAGS, "-modfile=alt.mod"),
    "absolute-modfile": (cs.GO_ENV_GOFLAGS, "-modfile={repo}/alt.mod"),
    "named-go-work": (cs.GO_ENV_GOWORK, "{root}/ws/go.work"),
}


def _no_user_go_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """No GOFLAGS or GOWORK from the host, and no module fetched."""
    monkeypatch.delenv(cs.GO_ENV_GOFLAGS, raising=False)
    monkeypatch.delenv(cs.GO_ENV_GOWORK, raising=False)
    monkeypatch.setenv("GOPROXY", "off")


def _engine_frontend(
    engine: engine_frame.Engine, home: Path
) -> Callable[[Path, frozenset[str]], GoSemanticFacts]:
    """`run_go_frontend` on the engine, its cache at `home`."""

    def run(
        repo_path: Path, ignored_dirs: frozenset[str] = cs.IGNORE_PATTERNS
    ) -> GoSemanticFacts:
        facts, events = engine_go_run(repo_path, ignored_dirs, engine, cgr_home=home)
        log_go_type_events(events)
        return facts

    return run


@pytest.mark.parametrize("setting", sorted(_USER_MODULE_SETTINGS))
def test_the_facts_and_graph_are_pythons_under_the_modules_own_settings(
    tmp_path: Path,
    engine: engine_frame.Engine,
    monkeypatch: pytest.MonkeyPatch,
    setting: str,
) -> None:
    # Each side builds the helper in a cold cache of its own under the
    # setting, then runs it.
    _needs_go_type_checker()
    _no_user_go_settings(monkeypatch)
    monkeypatch.setattr(settings, "GO_FRONTEND", cs.GoFrontend.GOTYPES)
    monkeypatch.setattr(settings, "CGR_HOME", _home(tmp_path, "python-home"))
    rust_home = _home(tmp_path, "rust-home")
    repo = _module_with_alt_mod(tmp_path)
    _write(tmp_path / "ws" / "go.work", "go 1.21\n\nuse (\n\t../repo\n\t../lib\n)\n")
    name, value = _USER_MODULE_SETTINGS[setting]
    monkeypatch.setenv(name, value.format(repo=repo, root=tmp_path))

    expected = python_run(repo)
    actual = rust_run(repo, engine, cgr_home=rust_home)
    python_graph = _graph(repo)
    # Step 5 has no engine preview yet (step 4 adds it), so the engine's
    # graph is the updater's, on the engine's facts.
    monkeypatch.setattr(
        go_frontend_adapter, "run_go_frontend", _engine_frontend(engine, rust_home)
    )
    rust_graph = _graph(repo)

    assert actual == expected
    assert rust_graph == python_graph
    facts, messages = expected
    assert messages == []
    assert facts.degraded_modules == ()
    assert facts.analysed_modules == (".",)
    # Only the type checker finds both, through `example.com/lib`.
    assert facts.implements
    assert facts.external_sites


@pytest.mark.parametrize("goflags", ["-mod=vendor", "-mod=vendor -modcacherw"])
def test_a_cold_helper_cache_builds_alike_under_vendoring(
    tmp_path: Path,
    engine: engine_frame.Engine,
    monkeypatch: pytest.MonkeyPatch,
    goflags: str,
) -> None:
    # The helper's folder holds no vendor folder, so a build that took
    # -mod=vendor failed (#3806).
    _needs_go_type_checker()
    _no_user_go_settings(monkeypatch)
    python_home = _home(tmp_path, "python-home")
    rust_home = _home(tmp_path, "rust-home")
    monkeypatch.setattr(settings, "CGR_HOME", python_home)
    monkeypatch.setenv(cs.GO_ENV_GOFLAGS, goflags)
    repo = _go_module_repo(tmp_path)

    expected = python_run(repo)
    actual = rust_run(repo, engine, cgr_home=rust_home)

    assert actual == expected
    assert expected[1] == []
    assert expected[0].analysed_modules == (".",)
    for home in (python_home, rust_home):
        assert [path.name for path in home.rglob(frontend._BINARY_NAME)] == [
            frontend._BINARY_NAME
        ]
        assert not list(home.rglob(frontend._BUILD_FAILED_MARKER))


@needs_posix
@pytest.mark.parametrize(
    ("modfile", "goflags"), [*_MODFILE_FLAGS, ("alt.mod", "-modfile=alt.mod -modfile=")]
)
def test_the_scan_under_a_modfile_hands_the_same_overlay(
    fake_go: FakeGo,
    tmp_path: Path,
    engine: engine_frame.Engine,
    monkeypatch: pytest.MonkeyPatch,
    modfile: str,
    goflags: str,
) -> None:
    # The pipe is reached through the module file's `replace` alone (#3797);
    # an empty last -modfile is go.mod, which replaces nothing.
    _needs_go()
    fake_go.set(helper=_RECORDER.format(record=fake_go.folder / "overlays"))
    monkeypatch.setenv(cs.GO_ENV_GOFLAGS, goflags.format(root=tmp_path))
    repo, _pipe = _modfile_layout(tmp_path, modfile)

    expected = _overlays(fake_go, lambda: python_run(repo, ALL_LEVELS))
    actual = _overlays(fake_go, lambda: rust_run(repo, engine, ALL_LEVELS))

    assert actual == expected
    assert (expected[0] == ["none"]) == goflags.endswith("-modfile=")
    assert expected[1].degraded_modules == ()


@needs_posix
def test_a_workspace_under_a_modfile_adds_nothing_to_the_overlay_alike(
    fake_go: FakeGo,
    tmp_path: Path,
    engine: engine_frame.Engine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Go refuses -modfile in a workspace before it loads a package (#3797).
    _needs_go()
    fake_go.set(helper=_RECORDER.format(record=fake_go.folder / "overlays"))
    monkeypatch.setenv(cs.GO_ENV_GOFLAGS, "-modfile=alt.mod")
    repo, _pipe = _workspace_layout(tmp_path, "replace")
    shutil.copy(repo / "go.mod", repo / "alt.mod")

    expected = _overlays(fake_go, lambda: python_run(repo, ALL_LEVELS))
    actual = _overlays(fake_go, lambda: rust_run(repo, engine, ALL_LEVELS))

    assert actual == expected
    assert expected[0] == ["none"]


# --- Go's settings file and a build that leaves no tool (#3804, #3807, #3800)

# GOFLAGS kept in Go's settings file, the GOFLAGS each run is handed, `None`
# for the environment's own, and the module file: a kept -modfile is cut out
# and the rest set over the file's; a kept GOFLAGS without one is left for Go
# to read itself (PR #3807 review).
_KEPT_RUN_GOFLAGS = [
    ("-modfile=alt.mod", frontend._NO_GOFLAGS, "alt.mod"),
    ("-tags=x '-modfile=alt b.mod'", "-tags=x", "alt b.mod"),
    ("-mod=mod", None, ""),
]


@needs_posix
@pytest.mark.parametrize("environment", [None, ""])
@pytest.mark.parametrize(("kept", "handed", "modfile"), _KEPT_RUN_GOFLAGS)
def test_each_run_is_handed_the_same_goflags_and_module_file_from_go_settings(
    fake_go: FakeGo,
    tmp_path: Path,
    engine: engine_frame.Engine,
    monkeypatch: pytest.MonkeyPatch,
    kept: str,
    handed: str | None,
    modfile: str,
    environment: str | None,
) -> None:
    # A GOFLAGS the environment leaves unset or empty is read from the file.
    record = fake_go.folder / "run-env"
    fake_go.set(helper=_ENV_RECORDER.format(record=record, unset=_NOT_SET))
    repo = _two_modules(tmp_path)
    _keep_goflags(tmp_path, monkeypatch, kept)
    _set_env(monkeypatch, cs.GO_ENV_GOFLAGS, environment)

    expected = python_run(repo, ALL_LEVELS)
    expected_records = _records(record)
    actual = rust_run(repo, engine, ALL_LEVELS)

    assert (actual, _records(record)) == (expected, expected_records)
    goflags = _NOT_SET if environment is None else environment
    assert expected_records == [f"{handed or goflags}|{modfile}|{_NOT_SET}"] * 2
    assert expected[0].analysed_modules == (".", "sub")


@needs_posix
def test_a_relative_goenv_is_read_from_each_modules_folder_alike(
    fake_go: FakeGo,
    tmp_path: Path,
    engine: engine_frame.Engine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Go opens a relative GOENV from the folder it runs in, each module's
    # for its loads: the root module's names a -modfile, `sub` has none.
    record = fake_go.folder / "run-env"
    fake_go.set(helper=_ENV_RECORDER.format(record=record, unset=_NOT_SET))
    repo = _two_modules(tmp_path)
    _write(repo / "go-settings.env", "GOFLAGS=-modfile=alt.mod\n")
    monkeypatch.delenv(cs.GO_ENV_GOFLAGS, raising=False)
    monkeypatch.setenv(cs.GO_ENV_GOENV, "go-settings.env")

    expected = python_run(repo, ALL_LEVELS)
    expected_records = _records(record)
    actual = rust_run(repo, engine, ALL_LEVELS)

    assert (actual, _records(record)) == (expected, expected_records)
    assert expected_records == [
        f"{frontend._NO_GOFLAGS}|alt.mod|{_NOT_SET}",
        f"{_NOT_SET}||{_NOT_SET}",
    ]


_KEPT_BUILD_GOFLAGS = "GOFLAGS=-mod=vendor -modcacherw"


@needs_posix
@pytest.mark.parametrize("goenv", ["absolute", "relative"])
def test_each_build_keeps_a_kept_modcacherw_alone_alike(
    fake_go: FakeGo,
    tmp_path: Path,
    engine: engine_frame.Engine,
    monkeypatch: pytest.MonkeyPatch,
    goenv: str,
) -> None:
    # `go env -w GOFLAGS=-modcacherw` is the usual way to keep it; the build
    # opens a relative GOENV from `<cache>/src`, where it runs.
    fake_go.set(build=_BUILD_ENV_RECORDER, helper="echo '{}'")
    record = fake_go.folder / "build-env"
    repo = _two_modules(tmp_path)
    rust_home = _home(tmp_path, "rust-home")
    monkeypatch.delenv(cs.GO_ENV_GOFLAGS, raising=False)
    if goenv == "absolute":
        _go_settings_file(tmp_path, monkeypatch, _KEPT_BUILD_GOFLAGS)
    else:
        for home in (settings.CGR_HOME, rust_home):
            cache = home / frontend._cache_dir().name
            _write(cache / frontend._BUILD_SRC / "go-settings.env", _KEPT_BUILD_GOFLAGS)
        monkeypatch.setenv(cs.GO_ENV_GOENV, "go-settings.env")

    expected = python_run(repo)
    expected_records = _records(record)
    actual = rust_run(repo, engine, cgr_home=rust_home)

    assert (actual, _records(record)) == (expected, expected_records)
    assert expected_records == [f"-modcacherw|{cs.GO_WORK_OFF}|{_NOT_SET}|{_NOT_SET}"]
    assert fake_go.builds() == 2


@needs_posix
def test_a_failed_builds_marker_under_a_kept_goflags_is_honoured_alike(
    fake_go: FakeGo,
    tmp_path: Path,
    engine: engine_frame.Engine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The kept -modcacherw is one of the build's Go settings, so it is in
    # the marker's digest on both sides, and a change to it builds again.
    fake_go.set(build=BUILD_FAILS)
    repo = _two_modules(tmp_path)
    _keep_goflags(tmp_path, monkeypatch, "-modcacherw")

    python_fails = python_run(repo)
    rust_honours = rust_run(repo, engine)
    _keep_goflags(tmp_path, monkeypatch, "-mod=mod")
    rust_fails = rust_run(repo, engine)
    python_honours = python_run(repo)

    assert rust_fails == python_fails
    assert rust_honours == python_honours
    assert python_fails[1][0][1].startswith(ls.GO_FRONTEND_BUILD_FAILED.split("{")[0])
    assert python_honours[1][0][1].startswith(
        ls.GO_FRONTEND_BUILD_FAILED_EARLIER.split("{")[0]
    )
    assert fake_go.builds() == 2


@needs_posix
@pytest.mark.parametrize("environment", [None, ""])
@pytest.mark.parametrize("setting", [cs.GO_ENV_GOFLAGS, cs.GO_ENV_GOWORK])
def test_the_scan_under_a_kept_go_setting_hands_the_same_overlay(
    fake_go: FakeGo,
    tmp_path: Path,
    engine: engine_frame.Engine,
    monkeypatch: pytest.MonkeyPatch,
    setting: str,
    environment: str | None,
) -> None:
    # A -modfile or a go.work kept in Go's settings file sends the loads to
    # the pipe; the scan reads each as the loads do (PR #3804 review).
    _needs_go()
    fake_go.set(helper=_RECORDER.format(record=fake_go.folder / "overlays"))
    repo, pipe = _kept_by_go_env(tmp_path, monkeypatch, setting)
    _set_env(monkeypatch, setting, environment)

    expected = _overlays(fake_go, lambda: python_run(repo, ALL_LEVELS))
    actual = _overlays(fake_go, lambda: rust_run(repo, engine, ALL_LEVELS))

    assert actual == expected
    assert expected[0] == [json.dumps({"Replace": {str(pipe): ""}})]
    assert expected[1].degraded_modules == ()


@needs_posix
@pytest.mark.parametrize("setting", [cs.GO_ENV_GOFLAGS, cs.GO_ENV_GOWORK])
def test_a_go_setting_the_environment_gives_wins_over_the_kept_one_alike(
    fake_go: FakeGo,
    tmp_path: Path,
    engine: engine_frame.Engine,
    monkeypatch: pytest.MonkeyPatch,
    setting: str,
) -> None:
    _needs_go()
    fake_go.set(helper=_RECORDER.format(record=fake_go.folder / "overlays"))
    repo, _pipe = _kept_by_go_env(tmp_path, monkeypatch, setting)
    given = "-mod=mod" if setting == cs.GO_ENV_GOFLAGS else cs.GO_WORK_OFF
    monkeypatch.setenv(setting, given)

    expected = _overlays(fake_go, lambda: python_run(repo, ALL_LEVELS))
    actual = _overlays(fake_go, lambda: rust_run(repo, engine, ALL_LEVELS))

    assert actual == expected
    assert expected[0] == ["none"]


# Long enough for the real helper's run on a small module, and short enough
# that a run blocked on the pipe fails the test soon.
_KEPT_RUN_TIMEOUT = 60
_PIPE_RELEASES = 20


def _release(pipe: Path) -> None:
    """Each open of `pipe` still blocked, by a load the helper left behind
    when its run was stopped, let through: opened for writing, a reader's
    open returns."""
    for _ in range(_PIPE_RELEASES):
        try:
            os.close(os.open(pipe, os.O_WRONLY | os.O_NONBLOCK))
        except OSError:
            return
        time.sleep(0.05)


@needs_fifos
@pytest.mark.parametrize("setting", [cs.GO_ENV_GOFLAGS, cs.GO_ENV_GOWORK])
def test_the_facts_and_graph_are_pythons_under_a_kept_go_setting(
    tmp_path: Path,
    engine: engine_frame.Engine,
    monkeypatch: pytest.MonkeyPatch,
    setting: str,
) -> None:
    # Kept in Go's settings file, a -modfile or a go.work reaches the
    # helper's loads, the pipe in `lib` with them; each side builds the
    # helper in a cold cache of its own, then runs it.
    _needs_go_type_checker()
    _no_user_go_settings(monkeypatch)
    monkeypatch.setattr(settings, "GO_FRONTEND", cs.GoFrontend.GOTYPES)
    monkeypatch.setattr(settings, "CGR_HOME", _home(tmp_path, "python-home"))
    monkeypatch.setattr(frontend, "_RUN_TIMEOUT", _KEPT_RUN_TIMEOUT)
    rust_home = _home(tmp_path, "rust-home")
    repo, pipe = _kept_by_go_env(tmp_path, monkeypatch, setting)
    limits: dict[str, float | int] = {"run_timeout": _KEPT_RUN_TIMEOUT}

    try:
        expected = python_run(repo)
        actual = rust_run(repo, engine, limits=limits, cgr_home=rust_home)
    finally:
        _release(pipe)

    assert actual == expected
    facts, messages = expected
    assert messages == []
    assert facts.degraded_modules == ()
    assert facts.analysed_modules == (".",)
    assert facts.external_sites
    python_graph = _graph(repo)
    monkeypatch.setattr(
        go_frontend_adapter, "run_go_frontend", _engine_frontend(engine, rust_home)
    )
    assert _graph(repo) == python_graph


# A build that exits 0 and leaves no fresh helper: none at all, or one older
# than its sources, as clocks that disagree leave it.
_BUILDS_LEAVING_NO_TOOL = {
    "missing": "exit 0\n",
    "older than its sources": (
        'cp "$fake/helper" "$3"; chmod +x "$3"; touch -t 197001020000 "$3"; exit 0\n'
    ),
}


@needs_posix
@pytest.mark.parametrize("left", sorted(_BUILDS_LEAVING_NO_TOOL))
def test_a_build_that_leaves_no_fresh_tool_is_warned_of_once_alike(
    fake_go: FakeGo, tmp_path: Path, engine: engine_frame.Engine, left: str
) -> None:
    # Neither the build nor the lock says why the type checker is skipped
    # then (PR #3800 review).
    fake_go.set(build=_BUILDS_LEAVING_NO_TOOL[left])
    repo = _two_modules(tmp_path)
    rust_home = _home(tmp_path, "rust-home")

    expected = python_run(repo)
    actual = rust_run(repo, engine, cgr_home=rust_home)

    assert _in(settings.CGR_HOME, expected[1]) == _in(rust_home, actual[1])
    assert actual[0] == expected[0]
    binary = frontend._cache_dir() / "out" / frontend._BINARY_NAME
    assert expected[1] == [
        ("WARNING", ls.FRONTEND_BUILD_ARTIFACT_STALE.format(artifact=binary))
    ]
    assert fake_go.builds() == 2
    for home in (settings.CGR_HOME, rust_home):
        assert not list(home.rglob(frontend._BUILD_FAILED_MARKER))


# --- the real helper on the pinned repositories ------------------------------


# --- Go's settings in the marker, and read as lossy UTF-8 (#3815, #3817) ------


def _keep_go_settings(root: Path, monkeypatch: pytest.MonkeyPatch, data: bytes) -> None:
    """Go's settings file, named by GOENV, holding exactly `data`."""
    settings_file = root / "go-settings" / "env"
    settings_file.parent.mkdir(parents=True, exist_ok=True)
    settings_file.write_bytes(data)
    monkeypatch.setenv(cs.GO_ENV_GOENV, str(settings_file))


@needs_posix
def test_a_failed_builds_marker_under_a_kept_go_setting_is_honoured_alike(
    fake_go: FakeGo,
    tmp_path: Path,
    engine: engine_frame.Engine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The marker's digest holds the Go settings the build takes from Go's
    # settings file too, and no variable left empty (#3815): one side
    # honours the other's marker until a kept setting changes.
    fake_go.set(build=BUILD_FAILS)
    repo = _two_modules(tmp_path)
    monkeypatch.delenv("GOPROXY", raising=False)
    monkeypatch.setenv("GOPRIVATE", "")
    _keep_go_settings(tmp_path, monkeypatch, b"GOPROXY=off\n")

    python_fails = python_run(repo)
    rust_honours = rust_run(repo, engine)
    monkeypatch.delenv("GOPRIVATE")
    still = [rust_run(repo, engine), python_run(repo)]
    _keep_go_settings(tmp_path, monkeypatch, b"GOPROXY=https://proxy.example.com\n")
    rust_fails = rust_run(repo, engine)
    python_honours = python_run(repo)

    assert rust_fails == python_fails
    assert rust_honours == python_honours == still[0] == still[1]
    assert python_fails[1][0][1].startswith(ls.GO_FRONTEND_BUILD_FAILED.split("{")[0])
    assert python_honours[1][0][1].startswith(
        ls.GO_FRONTEND_BUILD_FAILED_EARLIER.split("{")[0]
    )
    assert fake_go.builds() == 2


@needs_posix
def test_each_run_is_handed_a_kept_goflags_that_is_not_utf8_alike(
    fake_go: FakeGo,
    tmp_path: Path,
    engine: engine_frame.Engine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Go's settings file is read as lossy UTF-8 (#3817), so a kept GOFLAGS
    # and its -modfile reach each run with U+FFFD in each byte's place.
    record = fake_go.folder / "run-env"
    fake_go.set(helper=_ENV_RECORDER.format(record=record, unset=_NOT_SET))
    repo = _two_modules(tmp_path)
    monkeypatch.delenv(cs.GO_ENV_GOFLAGS, raising=False)
    _keep_go_settings(
        tmp_path, monkeypatch, b"GOFLAGS=-tags=caf\xe9 -modfile=alt\xff.mod\n"
    )

    expected = python_run(repo, ALL_LEVELS)
    expected_records = record.read_bytes()
    record.unlink()
    actual = rust_run(repo, engine, ALL_LEVELS)

    assert (actual, record.read_bytes()) == (expected, expected_records)
    handed = f"-tags=caf\ufffd|alt\ufffd.mod|{_NOT_SET}\n".encode()
    assert expected_records == handed * 2


def _pinned(name: str) -> ReferenceRepo:
    found = {repo["name"]: repo for repo in load_manifest()}
    if name == AFERO["name"]:
        return found.get(name, AFERO)
    return found[name]


@pytest.mark.parametrize("name", PINNED)
def test_the_pinned_repositories_get_the_same_facts(
    pytestconfig: pytest.Config, engine: engine_frame.Engine, name: str
) -> None:
    # Fetching them and their modules is the Go Frontend job's to do.
    if not pytestconfig.getoption(DEST, default=False):
        pytest.skip(f"runs with {OPTION}, as the Go Frontend job does")
    _needs_go()
    if frontend._build_tool(shutil.which(cs.GO_TOOLCHAIN_COMMAND) or "") is None:
        pytest.skip("gotypes tool could not build in this environment")
    repo = fetch(_pinned(name), DEFAULT_CACHE)

    expected = python_run(repo)
    actual = rust_run(repo, engine)

    assert actual == expected
    assert expected[0].degraded_modules == ()
    assert expected[0].call_sites
    assert expected[0].external_sites
