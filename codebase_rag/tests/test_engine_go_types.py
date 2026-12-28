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
- a build, or a wait for its lock, that runs out of time records every
  module degraded alike, for the next run to read again, and no other way
  there is no helper records any (#1462);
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
    go_facts_from_engine,
    go_type_event_text,
    log_go_type_events,
)
from codebase_rag.parsers import build_lock
from codebase_rag.parsers.frontends import go as go_frontend_adapter
from codebase_rag.parsers.go.module_paths import discover_go_module_paths
from codebase_rag.parsers.go_frontend import GoSemanticFacts, frontend
from codebase_rag.tests.fake_go_toolchain import (
    BUILD_ENV_RECORDER,
    BUILD_FAILS,
    BUILD_FAILS_NOT_UTF8,
    BUILD_HANGS,
    BUILD_OK,
    BUILD_OK_NOT_UTF8,
    FLOOR,
    NOT_SET,
    RUN_ENV_RECORDER,
    FakeGo,
    needs_posix,
    records,
)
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
# `afero` until its entry in `repos.json` lands (#3782), at its v1.15.0.
AFERO = ReferenceRepo(
    name="afero",
    language="go",
    repository="spf13/afero",
    commit="399bb34ad9fd8a252ad1d8bfaef96279b66dc774",
)
PINNED = ("uuid", "afero")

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


def _reset_builds(fake_go: FakeGo) -> None:
    (fake_go.folder / "builds").unlink(missing_ok=True)


def _two_modules(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    _write(repo / "go.mod", "module example.com/root\n\ngo 1.22\n")
    _write(repo / "sub" / "go.mod", "module example.com/sub\n\ngo 1.22\n")
    return repo


def _home(tmp_path: Path, name: str) -> Path:
    home = tmp_path / name
    home.mkdir(parents=True, exist_ok=True)
    return home


def _build_settings_digest() -> str:
    return frontend._go_settings(
        frontend._host_build_env(), str(frontend._cache_dir() / frontend._BUILD_SRC)
    )


def _in(home: Path, messages: list[Message]) -> list[Message]:
    return [(level, text.replace(str(home), "<home>")) for level, text in messages]


@needs_posix
def test_old_go_failed_timed_out_and_stale_builds_match_python(
    fake_go: FakeGo,
    tmp_path: Path,
    engine: engine_frame.Engine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = _two_modules(tmp_path)

    # Old Go is named alike and never built.
    fake_go.set(version="go1.27.1")
    expected_old = python_run(repo)
    assert rust_run(repo, engine) == expected_old
    assert [t for _, t in expected_old[1]] == [
        ls.GO_FRONTEND_TOOLCHAIN_TOO_OLD.format(required="1.27.2", found="1.27.1")
    ]
    # The next run meets the same Go: no module is recorded for it.
    assert expected_old[0].degraded_modules == ()
    assert fake_go.builds() == 0

    # Failed builds (UTF-8 and non-UTF-8) are warned, shared via marker, and retried past TTL.
    for idx, build in enumerate((BUILD_FAILS, BUILD_FAILS_NOT_UTF8)):
        _reset_builds(fake_go)
        fake_go.set(version=FLOOR, build=build)
        py_home = _home(tmp_path, f"py_fail_{idx}")
        rs_home = _home(tmp_path, f"rs_fail_{idx}")
        monkeypatch.setattr(settings, "CGR_HOME", py_home)
        expected = [python_run(repo), python_run(repo)]
        actual = [rust_run(repo, engine, cgr_home=rs_home) for _ in range(2)]
        assert [_in(py_home, r[1]) for r in expected] == [
            _in(rs_home, r[1]) for r in actual
        ]
        assert [r[0] for r in actual] == [r[0] for r in expected]
        assert fake_go.builds() == 2
        # Remembered for an hour, the failure holds for the next run: no
        # module is recorded for it.
        assert [r[0].degraded_modules for r in expected] == [(), ()]
        assert _in(py_home, rust_run(repo, engine, cgr_home=py_home)[1]) == _in(
            py_home, expected[1][1]
        )
        monkeypatch.setattr(settings, "CGR_HOME", rs_home)
        assert _in(rs_home, python_run(repo)[1]) == _in(rs_home, actual[1][1])
        assert fake_go.builds() == 2
        for home in (py_home, rs_home):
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
        monkeypatch.setattr(settings, "CGR_HOME", py_home)
        assert _in(py_home, python_run(repo)[1]) == _in(
            rs_home, rust_run(repo, engine, cgr_home=rs_home)[1]
        )
        assert fake_go.builds() == 4

    # Timed-out build is warned alike and not cached.
    timeout_home = _home(tmp_path, "timeout_home")
    monkeypatch.setattr(settings, "CGR_HOME", timeout_home)
    fake_go.set(version=FLOOR, build=BUILD_HANGS)
    # The stale-artifact cases below need the regular build deadline.
    with monkeypatch.context() as timeout:
        timeout.setattr(frontend, "_BUILD_TIMEOUT", 1)
        expected_to = python_run(repo)
    assert rust_run(repo, engine, limits={"build_timeout": 1}) == expected_to
    assert [t for _, t in expected_to[1]] == [
        ls.GO_FRONTEND_BUILD_FAILED.format(stderr="timed out after 1s")
    ]
    assert not list(timeout_home.rglob(frontend._BUILD_FAILED_MARKER))
    # Not remembered, and every module linked by name is recorded, so the
    # next run, which builds again, reads each again (#1462).
    assert expected_to[0].degraded_modules == (".", "sub")
    assert expected_to[0].analysed_modules == ()

    # Build printing non-UTF-8 that succeeds works alike.
    _reset_builds(fake_go)
    monkeypatch.setattr(settings, "CGR_HOME", _home(tmp_path, "ok_nonutf8_py"))
    fake_go.set(version=FLOOR, build=BUILD_OK_NOT_UTF8, helper="echo '{}'")
    expected_ok = python_run(repo)
    actual_ok = rust_run(repo, engine, cgr_home=_home(tmp_path, "ok_nonutf8_rs"))
    assert actual_ok == expected_ok
    assert expected_ok[1] == []
    assert expected_ok[0].analysed_modules == (".", "sub")
    assert fake_go.builds() == 2

    # Unwritable CGR_HOME file and missing go binary fail alike without markers.
    home_file = tmp_path / "home-file"
    home_file.write_text("", encoding=cs.ENCODING_UTF8)
    monkeypatch.setattr(settings, "CGR_HOME", home_file)
    _reset_builds(fake_go)
    actual_unwritable = [rust_run(repo, engine) for _ in range(2)]
    expected_unwritable = [python_run(repo), python_run(repo)]
    assert actual_unwritable == expected_unwritable
    # Nor recorded: the next sync meets the same cache.
    assert expected_unwritable[0][0].degraded_modules == ()
    assert fake_go.builds() == 0

    missing = tmp_path / "no-go-here"
    monkeypatch.setattr(settings, "CGR_HOME", _home(tmp_path, "missing_py"))
    with python_messages() as expected_missing:
        # Not a timeout: the next sync meets the same `go`.
        assert frontend._build_tool(str(missing)) == build_lock.CachedArtifact(None)
    raw, evs = engine.go_type_facts(
        repo,
        discover_go_module_paths(repo),
        missing,
        HELPER_SOURCES,
        _home(tmp_path, "missing_rs"),
        [],
    )
    assert [
        text for text in map(go_type_event_text, evs) if text[0] in SHOWN_LEVELS
    ] == expected_missing
    assert go_facts_from_engine(raw).degraded_modules == ()

    # Builds exiting 0 without leaving a fresh artifact warn once alike.
    stale_builds = (
        ("missing", "exit 0\n"),
        (
            "stale",
            'cp "$fake/helper" "$3"; chmod +x "$3"; touch -t 197001020000 "$3"; exit 0\n',
        ),
    )
    for label, script in stale_builds:
        _reset_builds(fake_go)
        fake_go.set(version=FLOOR, build=script, helper="echo '{}'")
        py_h = _home(tmp_path, f"stale_py_{label}")
        rs_h = _home(tmp_path, f"stale_rs_{label}")
        monkeypatch.setattr(settings, "CGR_HOME", py_h)
        exp = python_run(repo)
        act = rust_run(repo, engine, cgr_home=rs_h)
        assert _in(py_h, exp[1]) == _in(rs_h, act[1])
        assert act[0] == exp[0]
        binary = frontend._cache_dir() / "out" / frontend._BINARY_NAME
        assert exp[1] == [
            ("WARNING", ls.FRONTEND_BUILD_ARTIFACT_STALE.format(artifact=binary))
        ]
        assert fake_go.builds() == 2

    # Relative CGR_HOME resolves to an absolute cache path.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(settings, "CGR_HOME", Path("relative-home"))
    cache = frontend._cache_dir()
    assert cache.is_absolute()
    assert cache.parent == tmp_path / "relative-home"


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
    "a position of Infinity": (
        'echo \'{"calls": [{"file": "m.go", "line": Infinity, "col": 1, '
        '"name": "F", "tfile": "m.go", "tline": 1, "tcol": 1}]}\''
    ),
    "an answer that is not UTF-8": 'printf \'{"checked": ["caf\\351.go"]}\\n\'',
    "diagnostics that are not UTF-8": "echo '{}'; printf 'caf\\351\\n' >&2",
}


@needs_posix
def test_each_way_a_run_ends_gives_the_same_events(
    fake_go: FakeGo,
    tmp_path: Path,
    engine: engine_frame.Engine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = _two_modules(tmp_path)
    monkeypatch.setattr(frontend, "_RUN_TIMEOUT", 1)
    for idx, case in enumerate(sorted(RUNS)):
        _reset_builds(fake_go)
        monkeypatch.setattr(settings, "CGR_HOME", _home(tmp_path, f"run_{idx}"))
        fake_go.set(
            helper=f"case \"$1\" in\n*/sub) echo '{_SUB_ANSWER}' ;;\n*) {RUNS[case]} ;;\nesac\n"
        )
        expected = python_run(repo)
        actual = rust_run(repo, engine, limits={"run_timeout": 1})
        assert actual == expected, case
        assert fake_go.builds() == 1
        assert expected[0].call_sites
        failed = expected[0].degraded_modules == (".",)
        assert failed == (case not in {"an answer", "an empty answer with diagnostics"})


@needs_posix
@pytest.mark.parametrize("selection", [None, "local", "auto", "path"])
def test_only_the_build_forces_the_local_toolchain(
    fake_go: FakeGo,
    tmp_path: Path,
    engine: engine_frame.Engine,
    monkeypatch: pytest.MonkeyPatch,
    selection: str | None,
) -> None:
    repo = _two_modules(tmp_path)
    if selection is None:
        monkeypatch.delenv("GOTOOLCHAIN", raising=False)
    else:
        monkeypatch.setenv("GOTOOLCHAIN", selection)
    monkeypatch.setenv("CGO_ENABLED", "1")
    fake_go.set(
        build='[ "$GOTOOLCHAIN:$CGO_ENABLED" = local:0 ] || exit 1\n' + BUILD_OK,
        helper=(
            f'[ "${{GOTOOLCHAIN-unset}}:$CGO_ENABLED" = "{selection or "unset"}:0" ] || exit 1\n'
            f"echo '{_SUB_ANSWER}'"
        ),
    )
    # Build on each engine, so a cache hit cannot hide a changed build.
    monkeypatch.setattr(settings, "CGR_HOME", _home(tmp_path, "py"))
    expected = python_run(repo)
    actual = rust_run(repo, engine, cgr_home=_home(tmp_path, "rs"))
    assert actual == expected
    assert expected[0].analysed_modules == (".", "sub")
    assert expected[0].call_sites


@needs_posix
def test_a_newer_module_reports_both_versions_in_one_warning(
    fake_go: FakeGo,
    tmp_path: Path,
    engine: engine_frame.Engine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = _two_modules(tmp_path)
    monkeypatch.setattr(settings, "CGR_HOME", _home(tmp_path, "home"))
    reason = "go: go.mod requires go >= 1.98.0 (running go 1.27.2; GOTOOLCHAIN=local)"
    fake_go.set(
        helper=(
            f"case \"$1\" in\n*/sub) echo '{_SUB_ANSWER}' ;;\n"
            f"*) printf 'packages.Load: exit status 1\\n\\t{reason}\\n' >&2; exit 1 ;;\nesac\n"
        )
    )
    expected = python_run(repo)
    actual = rust_run(repo, engine)
    assert actual == expected
    facts, messages = expected
    assert facts.degraded_modules == (".",)
    assert facts.analysed_modules == ("sub",)
    assert facts.call_sites
    assert (
        len(
            [
                text
                for level, text in messages
                if level == "WARNING"
                and reason in text
                and str(repo) in text
                and "\n" not in text
            ]
        )
        == 1
    )


def _lock() -> Path:
    return frontend._cache_dir() / frontend._BUILD_LOCK


def _quick_locks(monkeypatch: pytest.MonkeyPatch) -> dict[str, float | int]:
    monkeypatch.setattr(frontend, "_LOCK_TRIES", 3)
    monkeypatch.setattr(frontend, "_LOCK_POLL_SECONDS", 0.01)
    return {"lock_tries": 3, "lock_poll": 0.01}


@contextmanager
def _held_lock() -> Generator[None]:
    _lock().parent.mkdir(parents=True, exist_ok=True)
    held = build_lock.acquire_build_lock(_lock(), lambda: False, 1, 0)
    assert held is not None
    try:
        yield
    finally:
        build_lock.release_build_lock(held)


@needs_posix
def test_shared_helper_cache_and_build_lock_parity(
    fake_go: FakeGo,
    tmp_path: Path,
    engine: engine_frame.Engine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_go.set(helper="echo '{}'")
    repo = _two_modules(tmp_path)

    # Either side reuses the binary the other built.
    monkeypatch.setattr(settings, "CGR_HOME", _home(tmp_path, "share1"))
    python_run(repo)
    rust_run(repo, engine)
    assert fake_go.builds() == 1
    monkeypatch.setattr(settings, "CGR_HOME", _home(tmp_path, "share2"))
    rust_run(repo, engine)
    python_run(repo)
    assert fake_go.builds() == 2

    # Held lock timeout matches Python.
    _reset_builds(fake_go)
    monkeypatch.setattr(settings, "CGR_HOME", _home(tmp_path, "lock_to"))
    limits = _quick_locks(monkeypatch)
    with _held_lock():
        expected_to = python_run(repo)
        actual_to = rust_run(repo, engine, limits=limits)
    assert actual_to == expected_to
    assert fake_go.builds() == 0
    assert [t for _, t in expected_to[1]] == [
        ls.FRONTEND_BUILD_LOCK_TIMED_OUT.format(lock=_lock(), seconds=0.03)
    ]
    # Its holder's build may well be done by the next run, which reads
    # every module linked by name here again (#1462).
    assert expected_to[0].degraded_modules == (".", "sub")

    # Held lock freed mid-wait succeeds alike.
    _reset_builds(fake_go)
    monkeypatch.setattr(frontend, "_LOCK_TRIES", 100)
    monkeypatch.setattr(frontend, "_LOCK_POLL_SECONDS", 0.01)
    runs = []
    for run in (
        lambda: python_run(repo),
        lambda: rust_run(repo, engine, limits={"lock_poll": 0.01}),
    ):
        monkeypatch.setattr(settings, "CGR_HOME", _home(tmp_path, f"wait_{len(runs)}"))
        _lock().parent.mkdir(parents=True, exist_ok=True)
        held = build_lock.acquire_build_lock(_lock(), lambda: False, 1, 0)
        assert held is not None
        threading.Timer(0.2, build_lock.release_build_lock, (held,)).start()
        runs.append(run())
    assert runs[1] == runs[0]
    assert runs[0][1] == []
    assert fake_go.builds() == 2

    # Unusable locks (cache folder is a file, dangling link, read-only dir) fail at once alike.
    _reset_builds(fake_go)
    monkeypatch.setattr(settings, "CGR_HOME", _home(tmp_path, "file_cache"))
    cache = frontend._cache_dir()
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text("", encoding=cs.ENCODING_UTF8)
    actual_file = rust_run(repo, engine)
    expected_file = python_run(repo)
    assert actual_file == expected_file
    assert expected_file[0].degraded_modules == ()
    assert fake_go.builds() == 0

    for refusal in ("dangling-link", "read-only-folder"):
        if refusal == "read-only-folder" and os.geteuid() == 0:
            continue
        monkeypatch.setattr(settings, "CGR_HOME", _home(tmp_path, f"ref_{refusal}"))
        cdir = frontend._cache_dir()
        cdir.mkdir(parents=True)
        if refusal == "dangling-link":
            _link(_lock(), str(tmp_path / "missing" / "lock"))
            code = errno.ENOENT
        else:
            cdir.chmod(0o555)
            code = errno.EACCES
        try:
            exp = [python_run(repo), python_run(repo)]
            act = [rust_run(repo, engine) for _ in range(2)]
        finally:
            cdir.chmod(0o755)
        assert act == exp
        # Not remembered: each sync asks the OS again. Nor recorded, as the
        # next sync meets the same refusal.
        assert exp[1] == exp[0]
        assert exp[0][0].degraded_modules == ()
        assert fake_go.builds() == 0
        error = OSError(code, os.strerror(code), str(_lock()))
        assert [t for _, t in exp[0][1]] == [
            ls.FRONTEND_BUILD_LOCK_UNUSABLE.format(error=error)
        ]


# --- the overlay -------------------------------------------------------------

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
    repo = root / "repo"
    _write(repo / "go.mod", "module example.com/app\n\ngo 1.21\n\nreplace (\n")
    os.mkfifo(repo / "zz.go")
    return repo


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
def test_overlay_parity_across_layouts_and_workspaces(
    fake_go: FakeGo,
    tmp_path: Path,
    engine: engine_frame.Engine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _needs_go()
    record = fake_go.folder / "overlays"
    fake_go.set(helper=_RECORDER.format(record=record))

    for idx, layout in enumerate(sorted(LAYOUTS)):
        sub = _home(tmp_path, f"layout_{idx}")
        repo = LAYOUTS[layout](sub)
        expected = _overlays(fake_go, lambda: python_run(repo, ALL_LEVELS))
        actual = _overlays(fake_go, lambda: rust_run(repo, engine, ALL_LEVELS))
        assert actual == expected, layout
        assert all(overlay != "none" for overlay in expected[0])
        assert expected[1].degraded_modules == ()

    # GOWORK=off and -modfile in a workspace both produce no overlay alike.
    monkeypatch.setenv(cs.GO_ENV_GOWORK, cs.GO_WORK_OFF)
    ws_off, _ = _workspace_layout(_home(tmp_path, "ws_off"), "use")
    expected_off = _overlays(fake_go, lambda: python_run(ws_off, ALL_LEVELS))
    assert (
        _overlays(fake_go, lambda: rust_run(ws_off, engine, ALL_LEVELS)) == expected_off
    )
    assert expected_off[0] == ["none"]

    monkeypatch.delenv(cs.GO_ENV_GOWORK, raising=False)
    monkeypatch.setenv(cs.GO_ENV_GOFLAGS, "-modfile=alt.mod")
    ws_mod, _ = _workspace_layout(_home(tmp_path, "ws_mod"), "replace")
    shutil.copy(ws_mod / "go.mod", ws_mod / "alt.mod")
    expected_mod = _overlays(fake_go, lambda: python_run(ws_mod, ALL_LEVELS))
    assert (
        _overlays(fake_go, lambda: rust_run(ws_mod, engine, ALL_LEVELS)) == expected_mod
    )
    assert expected_mod[0] == ["none"]


@needs_posix
def test_overlay_listing_limits_and_symlink_root_cut_parity(
    fake_go: FakeGo,
    tmp_path: Path,
    engine: engine_frame.Engine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _needs_go()
    fake_go.set(helper=_RECORDER.format(record=fake_go.folder / "overlays"))

    # Replace target listing cut at entry limit.
    rep_dir = _home(tmp_path, "rep_cut")
    repo, _, _, _ = _replace_layout(rep_dir, "outside")
    for extra in range(3):
        _write(rep_dir / "lib" / f"extra{extra}.go", "package lib\n")
    monkeypatch.setattr(cs, "GO_REPLACE_TARGET_MAX_ENTRIES", 2)
    expected = _overlays(fake_go, lambda: python_run(repo))
    actual = _overlays(
        fake_go, lambda: rust_run(repo, engine, limits={"listing_limit": 2})
    )
    assert actual == expected
    assert [t for _, t in expected[2]] == [
        ls.GO_FRONTEND_REPLACE_LISTING_CUT.format(target=rep_dir / "lib", limit=2)
    ]

    # Link to `/` cut on its own without hiding other pipes.
    root_dir = _home(tmp_path, "root_cut")
    repo2 = _go_module_repo(root_dir)
    (repo2 / "real").mkdir()
    os.mkfifo(repo2 / "real" / "unlinked.go")
    other = root_dir / "other"
    other.mkdir()
    os.mkfifo(other / "linked.go")
    _link(repo2 / "a_to_root", "/", directory=True)
    _link(repo2 / "z_other", str(other), directory=True)
    monkeypatch.setattr(cs, "GO_REPLACE_TARGET_MAX_ENTRIES", 5)
    expected2 = _overlays(fake_go, lambda: python_run(repo2))
    actual2 = _overlays(
        fake_go, lambda: rust_run(repo2, engine, limits={"listing_limit": 5})
    )
    assert actual2 == expected2
    [overlay] = {json.dumps(json.loads(text)) for text in expected2[0]}
    assert {
        str(repo2 / "real" / "unlinked.go"),
        str(repo2 / "z_other" / "linked.go"),
    } <= set(json.loads(overlay)["Replace"])
    assert [t for _, t in expected2[2]] == [
        ls.GO_FRONTEND_REPLACE_LISTING_CUT.format(target=repo2 / "a_to_root", limit=5)
    ]


# --- a -modfile in GOFLAGS and the user's go.work (#3804, #3807) -------------


def _set_env(monkeypatch: pytest.MonkeyPatch, name: str, value: str | None) -> None:
    if value is None:
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, value)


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
def test_run_build_and_modfile_scan_goflags_gowork_parity(
    fake_go: FakeGo,
    tmp_path: Path,
    engine: engine_frame.Engine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _needs_go()
    repo = _two_modules(tmp_path)

    # Every run receives identical GOFLAGS, CGR_GO_MODFILE, and GOWORK.
    run_record = fake_go.folder / "run-env"
    fake_go.set(helper=RUN_ENV_RECORDER.format(record=run_record, unset=NOT_SET))
    for goflags, gowork in _RUN_SETTINGS:
        _set_env(monkeypatch, cs.GO_ENV_GOFLAGS, goflags)
        _set_env(monkeypatch, cs.GO_ENV_GOWORK, gowork and gowork.format(root=tmp_path))
        exp = python_run(repo, ALL_LEVELS)
        exp_rec = records(run_record)
        act = rust_run(repo, engine, ALL_LEVELS)
        assert (act, records(run_record)) == (exp, exp_rec), (goflags, gowork)
        assert len(exp_rec) == 2
        assert exp[0].analysed_modules == (".", "sub")

    # Every build receives identical GOFLAGS (-modcacherw only), GOWORK=off, unset GOOS/GOARCH.
    build_record = fake_go.folder / "build-env"
    fake_go.set(build=BUILD_ENV_RECORDER, helper="echo '{}'")
    monkeypatch.setenv(cs.GO_ENV_GOWORK, str(tmp_path / "go.work"))
    monkeypatch.setenv("GOOS", "windows")
    for idx, goflags in enumerate(_BUILD_GOFLAGS):
        _reset_builds(fake_go)
        monkeypatch.setattr(settings, "CGR_HOME", _home(tmp_path, f"b_py_{idx}"))
        _set_env(monkeypatch, cs.GO_ENV_GOFLAGS, goflags)
        exp = python_run(repo)
        exp_rec = records(build_record)
        act = rust_run(repo, engine, cgr_home=_home(tmp_path, f"b_rs_{idx}"))
        assert (act, records(build_record)) == (exp, exp_rec), goflags
        [built] = exp_rec
        assert built.split("|")[1:] == [cs.GO_WORK_OFF, NOT_SET, NOT_SET]
        assert fake_go.builds() == 2

    # Overlay scan under -modfile flags matches Python.
    monkeypatch.delenv(cs.GO_ENV_GOWORK, raising=False)
    monkeypatch.delenv("GOOS", raising=False)
    monkeypatch.setattr(settings, "CGR_HOME", _home(tmp_path, "mod_scan"))
    fake_go.set(helper=_RECORDER.format(record=fake_go.folder / "overlays"))
    for idx, (modfile, goflags) in enumerate(
        [*_MODFILE_FLAGS, ("alt.mod", "-modfile=alt.mod -modfile=")]
    ):
        sub = _home(tmp_path, f"mod_{idx}")
        monkeypatch.setenv(cs.GO_ENV_GOFLAGS, goflags.format(root=sub))
        mod_repo, _ = _modfile_layout(sub, modfile)
        exp_ov = _overlays(fake_go, lambda: python_run(mod_repo, ALL_LEVELS))
        act_ov = _overlays(fake_go, lambda: rust_run(mod_repo, engine, ALL_LEVELS))
        assert act_ov == exp_ov, (modfile, goflags)
        assert (exp_ov[0] == ["none"]) == goflags.endswith("-modfile=")


def _keep_go_settings(root: Path, monkeypatch: pytest.MonkeyPatch, data: bytes) -> None:
    settings_file = root / "go-settings" / "env"
    settings_file.parent.mkdir(parents=True, exist_ok=True)
    settings_file.write_bytes(data)
    monkeypatch.setenv(cs.GO_ENV_GOENV, str(settings_file))


@needs_posix
def test_failed_build_marker_settings_digest_and_goenv_parity(
    fake_go: FakeGo,
    tmp_path: Path,
    engine: engine_frame.Engine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_go.set(build=BUILD_FAILS)
    repo = _two_modules(tmp_path)

    # Env settings (including non-UTF-8 value) digest alike; invisible settings keep marker.
    monkeypatch.setattr(settings, "CGR_HOME", _home(tmp_path, "marker_env"))
    monkeypatch.setenv("GOPROXY", "off")
    monkeypatch.setenv("GONOSUMDB", "caf\udce9.example.com")
    marker = frontend._cache_dir() / frontend._BUILD_FAILED_MARKER
    py_fails = python_run(repo)
    by_py = json.loads(marker.read_text(encoding=cs.ENCODING_UTF8))
    rs_honours = rust_run(repo, engine)
    monkeypatch.setenv("GOPROXY", "https://proxy.example.com")
    rs_fails = rust_run(repo, engine)
    by_rs = json.loads(marker.read_text(encoding=cs.ENCODING_UTF8))
    py_honours = python_run(repo)
    monkeypatch.setenv(cs.GO_ENV_GOFLAGS, "-modfile=alt.mod -mod=vendor")
    monkeypatch.setenv(cs.GO_ENV_GOWORK, str(tmp_path / "go.work"))
    monkeypatch.setenv("GOOS", "windows")
    still = [rust_run(repo, engine), python_run(repo)]
    assert rs_fails == py_fails
    assert rs_honours == py_honours == still[0] == still[1]
    assert list(by_py) == list(by_rs) == ["go_version", "go_settings", "failed_at"]
    assert by_rs["go_settings"] == _build_settings_digest() != by_py["go_settings"]
    assert fake_go.builds() == 2

    # Kept GOFLAGS (-modcacherw) and kept GOPROXY in GOENV invalidate markers alike.
    _reset_builds(fake_go)
    monkeypatch.setattr(settings, "CGR_HOME", _home(tmp_path, "marker_goflags"))
    monkeypatch.delenv(cs.GO_ENV_GOFLAGS, raising=False)
    _keep_goflags(tmp_path, monkeypatch, "-modcacherw")
    py_f = python_run(repo)
    rs_h = rust_run(repo, engine)
    _keep_goflags(tmp_path, monkeypatch, "-mod=mod")
    assert rust_run(repo, engine) == py_f
    assert python_run(repo) == rs_h
    assert fake_go.builds() == 2

    _reset_builds(fake_go)
    monkeypatch.setattr(settings, "CGR_HOME", _home(tmp_path, "marker_goenv"))
    monkeypatch.delenv("GOPROXY", raising=False)
    monkeypatch.setenv("GOPRIVATE", "")
    _keep_go_settings(tmp_path, monkeypatch, b"GOPROXY=off\n")
    py_f2 = python_run(repo)
    rs_h2 = rust_run(repo, engine)
    monkeypatch.delenv("GOPRIVATE")
    assert [rust_run(repo, engine), python_run(repo)] == [rs_h2, rs_h2]
    _keep_go_settings(tmp_path, monkeypatch, b"GOPROXY=https://proxy.example.com\n")
    assert rust_run(repo, engine) == py_f2
    assert python_run(repo) == rs_h2
    assert fake_go.builds() == 2


_KEPT_RUN_GOFLAGS = [
    ("-modfile=alt.mod", frontend._NO_GOFLAGS, "alt.mod"),
    ("-tags=x '-modfile=alt b.mod'", "-tags=x", "alt b.mod"),
    ("-mod=mod", None, ""),
]
_KEPT_BUILD_GOFLAGS = "GOFLAGS=-mod=vendor -modcacherw"


@needs_posix
def test_go_settings_file_goflags_gowork_and_lossy_utf8_parity(
    fake_go: FakeGo,
    tmp_path: Path,
    engine: engine_frame.Engine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _needs_go()
    repo = _two_modules(tmp_path)
    run_record = fake_go.folder / "run-env"
    fake_go.set(helper=RUN_ENV_RECORDER.format(record=run_record, unset=NOT_SET))

    # Kept GOFLAGS in settings file read when env is unset or empty.
    for kept, handed, modfile in _KEPT_RUN_GOFLAGS:
        for environment in (None, ""):
            _keep_goflags(tmp_path, monkeypatch, kept)
            _set_env(monkeypatch, cs.GO_ENV_GOFLAGS, environment)
            exp = python_run(repo, ALL_LEVELS)
            exp_rec = records(run_record)
            act = rust_run(repo, engine, ALL_LEVELS)
            assert (act, records(run_record)) == (exp, exp_rec)
            goflags = NOT_SET if environment is None else environment
            assert exp_rec == [f"{handed or goflags}|{modfile}|{NOT_SET}"] * 2

    # Relative GOENV resolved per module folder.
    _write(repo / "go-settings.env", "GOFLAGS=-modfile=alt.mod\n")
    monkeypatch.delenv(cs.GO_ENV_GOFLAGS, raising=False)
    monkeypatch.setenv(cs.GO_ENV_GOENV, "go-settings.env")
    exp_rel = python_run(repo, ALL_LEVELS)
    exp_rel_rec = records(run_record)
    assert (rust_run(repo, engine, ALL_LEVELS), records(run_record)) == (
        exp_rel,
        exp_rel_rec,
    )
    assert exp_rel_rec == [
        f"{frontend._NO_GOFLAGS}|alt.mod|{NOT_SET}",
        f"{NOT_SET}||{NOT_SET}",
    ]

    # Lossy UTF-8 kept GOFLAGS decoded alike with U+FFFD.
    _keep_go_settings(
        tmp_path, monkeypatch, b"GOFLAGS=-tags=caf\xe9 -modfile=alt\xff.mod\n"
    )
    exp_lossy = python_run(repo, ALL_LEVELS)
    exp_lossy_bytes = run_record.read_bytes()
    run_record.unlink()
    assert (rust_run(repo, engine, ALL_LEVELS), run_record.read_bytes()) == (
        exp_lossy,
        exp_lossy_bytes,
    )
    assert exp_lossy_bytes == f"-tags=caf\ufffd|alt\ufffd.mod|{NOT_SET}\n".encode() * 2
    run_record.unlink()

    # Kept -modcacherw in absolute & relative GOENV preserved in build env.
    build_record = fake_go.folder / "build-env"
    fake_go.set(build=BUILD_ENV_RECORDER, helper="echo '{}'")
    for goenv in ("absolute", "relative"):
        _reset_builds(fake_go)
        py_h = _home(tmp_path, f"kb_py_{goenv}")
        rs_h = _home(tmp_path, f"kb_rs_{goenv}")
        monkeypatch.setattr(settings, "CGR_HOME", py_h)
        if goenv == "absolute":
            _go_settings_file(tmp_path, monkeypatch, _KEPT_BUILD_GOFLAGS)
        else:
            for home in (py_h, rs_h):
                cache = home / frontend._cache_dir().name
                _write(
                    cache / frontend._BUILD_SRC / "go-settings.env", _KEPT_BUILD_GOFLAGS
                )
            monkeypatch.setenv(cs.GO_ENV_GOENV, "go-settings.env")
        exp_b = python_run(repo)
        exp_b_rec = records(build_record)
        assert (rust_run(repo, engine, cgr_home=rs_h), records(build_record)) == (
            exp_b,
            exp_b_rec,
        )
        assert exp_b_rec == [f"-modcacherw|{cs.GO_WORK_OFF}|{NOT_SET}|{NOT_SET}"]
        assert fake_go.builds() == 2

    # Overlay scan reads kept GOFLAGS/GOWORK unless overridden by env.
    monkeypatch.setattr(settings, "CGR_HOME", _home(tmp_path, "kept_ov_home"))
    fake_go.set(helper=_RECORDER.format(record=fake_go.folder / "overlays"))
    for setting in (cs.GO_ENV_GOFLAGS, cs.GO_ENV_GOWORK):
        for env_val in (None, ""):
            sub = _home(tmp_path, f"kept_ov_{setting}_{env_val is None}")
            ov_repo, pipe = _kept_by_go_env(sub, monkeypatch, setting)
            _set_env(monkeypatch, setting, env_val)
            exp_ov = _overlays(fake_go, lambda: python_run(ov_repo, ALL_LEVELS))
            act_ov = _overlays(fake_go, lambda: rust_run(ov_repo, engine, ALL_LEVELS))
            assert act_ov == exp_ov
            assert exp_ov[0] == [json.dumps({"Replace": {str(pipe): ""}})]

        sub_ovr = _home(tmp_path, f"ovr_ov_{setting}")
        ov_repo2, _ = _kept_by_go_env(sub_ovr, monkeypatch, setting)
        given = "-mod=mod" if setting == cs.GO_ENV_GOFLAGS else cs.GO_WORK_OFF
        monkeypatch.setenv(setting, given)
        exp_ovr = _overlays(fake_go, lambda: python_run(ov_repo2, ALL_LEVELS))
        assert (
            _overlays(fake_go, lambda: rust_run(ov_repo2, engine, ALL_LEVELS))
            == exp_ovr
        )
        assert exp_ovr[0] == ["none"]
        monkeypatch.delenv(setting, raising=False)


# --- the real helper ---------------------------------------------------------

_USER_MODULE_SETTINGS = {
    "relative-modfile": (cs.GO_ENV_GOFLAGS, "-modfile=alt.mod"),
    "absolute-modfile": (cs.GO_ENV_GOFLAGS, "-modfile={repo}/alt.mod"),
    "named-go-work": (cs.GO_ENV_GOWORK, "{root}/ws/go.work"),
}
_KEPT_RUN_TIMEOUT = 60
_PIPE_RELEASES = 20


def _no_user_go_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(cs.GO_ENV_GOFLAGS, raising=False)
    monkeypatch.delenv(cs.GO_ENV_GOWORK, raising=False)
    monkeypatch.setenv("GOPROXY", "off")


def _engine_frontend(
    engine: engine_frame.Engine, home: Path
) -> Callable[[Path, frozenset[str]], GoSemanticFacts]:
    def run(
        repo_path: Path, ignored_dirs: frozenset[str] = cs.IGNORE_PATTERNS
    ) -> GoSemanticFacts:
        facts, events = engine_go_run(repo_path, ignored_dirs, engine, cgr_home=home)
        log_go_type_events(events)
        return facts

    return run


def _release(pipe: Path) -> None:
    for _ in range(_PIPE_RELEASES):
        try:
            os.close(os.open(pipe, os.O_WRONLY | os.O_NONBLOCK))
        except OSError:
            return
        time.sleep(0.05)


def test_real_helper_facts_graph_and_vendoring_parity(
    tmp_path: Path,
    engine: engine_frame.Engine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _needs_go_type_checker()
    _no_user_go_settings(monkeypatch)
    monkeypatch.setattr(settings, "GO_FRONTEND", cs.GoFrontend.GOTYPES)

    # Module-own settings (-modfile relative/absolute and named go.work).
    for setting in sorted(_USER_MODULE_SETTINGS):
        sub = _home(tmp_path, f"modset_{setting}")
        _no_user_go_settings(monkeypatch)
        py_home = _home(sub, "py-home")
        rs_home = _home(sub, "rs-home")
        monkeypatch.setattr(settings, "CGR_HOME", py_home)
        repo = _module_with_alt_mod(sub)
        _write(sub / "ws" / "go.work", "go 1.21\n\nuse (\n\t../repo\n\t../lib\n)\n")
        name, value = _USER_MODULE_SETTINGS[setting]
        monkeypatch.setenv(name, value.format(repo=repo, root=sub))
        expected = python_run(repo)
        actual = rust_run(repo, engine, cgr_home=rs_home)
        assert actual == expected
        facts, messages = expected
        assert messages == []
        assert facts.degraded_modules == ()
        assert facts.analysed_modules == (".",)
        assert facts.implements
        assert facts.external_sites
        py_graph = _graph(repo)
        orig = go_frontend_adapter.run_go_frontend
        monkeypatch.setattr(
            go_frontend_adapter, "run_go_frontend", _engine_frontend(engine, rs_home)
        )
        try:
            assert _graph(repo) == py_graph
        finally:
            monkeypatch.setattr(go_frontend_adapter, "run_go_frontend", orig)

    # Cold cache builds cleanly under -mod=vendor (with and without -modcacherw).
    for idx, goflags in enumerate(("-mod=vendor", "-mod=vendor -modcacherw")):
        sub = _home(tmp_path, f"vendor_{idx}")
        _no_user_go_settings(monkeypatch)
        py_home = _home(sub, "py-home")
        rs_home = _home(sub, "rs-home")
        monkeypatch.setattr(settings, "CGR_HOME", py_home)
        monkeypatch.setenv(cs.GO_ENV_GOFLAGS, goflags)
        vrepo = _go_module_repo(sub)
        exp_v = python_run(vrepo)
        assert rust_run(vrepo, engine, cgr_home=rs_home) == exp_v
        assert exp_v[1] == []
        assert exp_v[0].analysed_modules == (".",)
        for home in (py_home, rs_home):
            assert [p.name for p in home.rglob(frontend._BINARY_NAME)] == [
                frontend._BINARY_NAME
            ]
            assert not list(home.rglob(frontend._BUILD_FAILED_MARKER))

    # Kept GOFLAGS/GOWORK with real helper and FIFO pipe overlay.
    if hasattr(os, "mkfifo"):
        monkeypatch.setattr(frontend, "_RUN_TIMEOUT", _KEPT_RUN_TIMEOUT)
        for setting in (cs.GO_ENV_GOFLAGS, cs.GO_ENV_GOWORK):
            sub = _home(tmp_path, f"kept_real_{setting}")
            _no_user_go_settings(monkeypatch)
            py_home = _home(sub, "py-home")
            rs_home = _home(sub, "rs-home")
            monkeypatch.setattr(settings, "CGR_HOME", py_home)
            krepo, pipe = _kept_by_go_env(sub, monkeypatch, setting)
            try:
                exp_k = python_run(krepo)
                act_k = rust_run(
                    krepo,
                    engine,
                    limits={"run_timeout": _KEPT_RUN_TIMEOUT},
                    cgr_home=rs_home,
                )
            finally:
                _release(pipe)
            assert act_k == exp_k
            assert exp_k[1] == []
            assert exp_k[0].external_sites


def _pinned(name: str) -> ReferenceRepo:
    found = {repo["name"]: repo for repo in load_manifest()}
    if name == AFERO["name"]:
        return found.get(name, AFERO)
    return found[name]


def test_the_pinned_repositories_get_the_same_facts(
    pytestconfig: pytest.Config, engine: engine_frame.Engine
) -> None:
    if not pytestconfig.getoption(DEST, default=False):
        pytest.skip(f"runs with {OPTION}, as the Go Frontend job does")
    _needs_go()
    if frontend._build_tool(shutil.which(cs.GO_TOOLCHAIN_COMMAND) or "").path is None:
        pytest.skip("gotypes tool could not build in this environment")
    for name in PINNED:
        repo = fetch(_pinned(name), DEFAULT_CACHE)
        expected = python_run(repo)
        actual = rust_run(repo, engine)
        assert actual == expected, name
        assert expected[0].degraded_modules == ()
        assert expected[0].call_sites
        assert expected[0].external_sites
