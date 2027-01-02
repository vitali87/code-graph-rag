"""The Rust engine's Go type checker driver.

docs/reports/PHASE3_GO.md, section 2: the driver of the Go helper is the
engine's (`rust/cgr_graph_rs/src/engine/go/gotypes`): the build, its cache,
lock and marker, one run per module anchor, the overlay with #3744's
`replace` and `go.work` folders, the reader of each answer, and the events
Python logs. What each does was Python's, and is held to it here:

- the reader accepts and refuses what Python's did, with the same error, on a
  corpus of answers recorded from it (`fixtures/go_answers/payloads.json`);
- through a fake `go` on `PATH`, the version floor, a failed build and its
  marker, a timed-out build, a timed-out run, a crash, a refused answer and an
  empty one give their events, in order; and two runs share one cache and its
  lock;
- a build, or a wait for its lock, that runs out of time records every module
  degraded, for the next run to read again, and no other way there is no
  helper records any (#1462);
- the overlay handed to the helper hides the pipes in the repository, in local
  `replace` targets and in a go.work's `use` folders, and in the `replace`
  targets of the module file a GOFLAGS -modfile names (#3804);
- each build and each run is handed its GOFLAGS, GOWORK and module file, and a
  failed build's marker is keyed on the build's Go settings (#3807);
- with the real helper, under a -modfile, relative or absolute, and a go.work
  named by GOWORK, the module is analysed; a cold cache under -mod=vendor
  builds;
- a GOFLAGS or GOWORK kept in Go's settings file, where `go env -w` keeps one,
  is read by the scan, each run, the build and its marker, with the real
  helper too (#3804, #3807); and a build that exits 0 but leaves no fresh
  helper is warned of once (#3800);
- a pipe behind a link to a folder is hidden, under each spelling, with loops
  stopped and each linked folder bounded on its own (#3814); the marker's
  digest holds the settings kept in Go's settings file and no empty variable
  (#3815); and that file reads as lossy UTF-8 (#3817).
"""

from __future__ import annotations

import errno
import itertools
import json
import os
import shutil
import threading
import time
from collections import Counter
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag import engine_frame
from codebase_rag import logs as ls
from codebase_rag.config import settings
from codebase_rag.go_sources import discover_go_module_paths
from codebase_rag.go_type_checker import (
    HELPER_SOURCES,
    engine_go_payload,
    engine_go_run,
    go_facts_from_engine,
    go_type_event_text,
)
from codebase_rag.parsers import build_lock
from codebase_rag.parsers.go_frontend import (
    GoCallSite,
    GoImplements,
    GoSemanticFacts,
)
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
    helper_cache,
    needs_posix,
    records,
)
from codebase_rag.tests.recorded_answers import GO_ANSWERS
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
from scripts.reference_graphs import DEFAULT_CACHE, fetch, load_manifest

SHOWN_LEVELS = frozenset({"WARNING", "ERROR"})
ALL_LEVELS = frozenset({"DEBUG", "INFO", *SHOWN_LEVELS})
_PAYLOADS = GO_ANSWERS.folder / "payloads.json"
# Set to fetch the pinned repositories and run the type checker over them, as
# the Go Frontend job does.
_RUN_PINNED = "CGR_TEST_PINNED_GO"
# The driver's own names, under the helper's cache: the marker of a failed
# build, the lock, and the folder it copies the sources to and builds in.
_BUILD_FAILED_MARKER = ".build-failed"
_BUILD_LOCK = ".build-lock"
_BUILD_SRC = "src"
_BINARY = "gotypes"
# A GOFLAGS with nothing in it, which go reads instead of a kept one.
_NO_GOFLAGS = " "

# The real toolchain, found before the `fake_go` fixture puts its own `go`
# first on PATH: a test that hands Go's own questions to the real one must
# skip when there is none, whatever the fake answers (#3943 review).
_REAL_GO = shutil.which(cs.GO_TOOLCHAIN_COMMAND)

type Message = tuple[str, str]
type Run = tuple[GoSemanticFacts, list[Message]]


@pytest.fixture(scope="module")
def engine() -> engine_frame.Engine:
    made = engine_frame.new_engine(1)
    # The checkout builds its own crate, so the engine is always there.
    assert made is not None, "the extension lacks the engine; rebuild the crate"
    return made


def _run(
    repo: Path,
    engine: engine_frame.Engine,
    levels: frozenset[str] = SHOWN_LEVELS,
    limits: dict[str, float | int] | None = None,
) -> Run:
    """The type checker over `repo`, with `settings.CGR_HOME` as its home:
    its facts, and what it has Python log at `levels`."""
    facts, events = engine_go_run(repo, engine=engine, limits=limits)
    messages = [text for text in map(go_type_event_text, events) if text[0] in levels]
    return facts, messages


# --- the bounds and templates ------------------------------------------------


def test_the_engines_bounds_and_templates(engine: engine_frame.Engine) -> None:
    assert engine.GO_TYPES_LIMITS == {
        "probe_timeout": 30,
        "build_timeout": 300,
        "run_timeout": 900,
        "query_timeout": cs.GO_QUERY_TIMEOUT_S,
        "listing_limit": cs.GO_REPLACE_TARGET_MAX_ENTRIES,
        "failure_ttl": cs.GO_FRONTEND_BUILD_FAILURE_TTL_S,
        "lock_tries": 600,
        "lock_poll": 0.5,
    }
    # Each event it can return has a template here to be logged with.
    assert len(engine.GO_TYPES_EVENTS) == 13
    assert all(isinstance(getattr(ls, name), str) for name in engine.GO_TYPES_EVENTS)
    assert sorted(path.name for path in HELPER_SOURCES.glob("go.*")) == [
        "go.mod",
        "go.sum",
    ]


# --- the reader --------------------------------------------------------------

_LIB_MODULE = "example.com/lib"
_REFUSED = "ERROR"
_NOT_UTF8 = "WARNING"


def _facts(held: Mapping[str, list[list[str | int]]] | None) -> GoSemanticFacts | None:
    """The facts an answer of the fixture lists; None for a refused one."""
    if held is None:
        return None
    return GoSemanticFacts(
        call_sites={
            (str(file), int(line), int(col), str(name)): GoCallSite(*site)
            for file, line, col, name, *site in held.get("calls", [])
        },
        external_sites={tuple(site) for site in held.get("externals", [])},
        implements=[GoImplements(*pair) for pair in held.get("implements", [])],
        checked_files=frozenset(held.get("checked", [])),
        compared_types=frozenset(map(tuple, held.get("compared", []))),
    )


# Each payload by hand, with what is read of it: the files checked, where it
# is read, else the level its refusal is logged at.
HAND_PAYLOADS: list[tuple[bytes, bytes, set[str] | str]] = [
    (b"", b"", _REFUSED),
    (b"not json at all", b"", _REFUSED),
    (b"[1, 2, 3]", b"", _REFUSED),
    (b'{"calls": [{"file": "s.go"}]}', b"", _REFUSED),
    (b'{"checked": ["a.go", 3]}', b"", _REFUSED),
    (b'{"compared": [{"file": 1, "line": 1, "col": 1}]}', b"", _REFUSED),
    (b'{"checked": "ab", "compared": {}}', b"", {"a", "b"}),
    (b"progress\n" + b'{"calls": []}\n\n', b"", set()),
    ('{"calls": []}\u0085{"calls": [}'.encode(), b"", _REFUSED),
    ('{"checked": ["a\u2028b"]}'.encode(), b"", _REFUSED),
    (b'{"externals": [{"module": "example.com/lib"}]}', b"", set()),
    (
        b'{"externals": [{"module": "example.com/lib", "dir": "a\\u0000b"}]}',
        b"",
        _REFUSED,
    ),
    # What ended the index before #3792: a position of Infinity, an int past
    # the int-string limit, nesting past the recursion limit, and output
    # that is not UTF-8.
    (
        b'{"calls": [{"file": "a", "line": Infinity, "col": 1, "name": "F", '
        b'"tfile": "a", "tline": 1, "tcol": 1}]}',
        b"",
        _REFUSED,
    ),
    (b'{"calls": [{"file": "a", "line": ' + b"9" * 4301 + b"}]}", b"", _REFUSED),
    (b'{"calls": ' + b"[" * 100_000 + b"]" * 100_000 + b"}", b"", _REFUSED),
    (b'{"checked": ["caf\xe9.go"]}', b"", _NOT_UTF8),
    (b'{"checked": ["a.go"]}', b"caf\xe9\n", _NOT_UTF8),
]


def test_the_reader_answers_each_payload_by_hand(engine: engine_frame.Engine) -> None:
    in_repo = {_LIB_MODULE: frozenset({Path("lib").resolve()})}
    for stdout, stderr, answer in HAND_PAYLOADS:
        facts, events = engine_go_payload(stdout, stderr, in_repo, engine)
        messages = [go_type_event_text(event) for event in events]
        if isinstance(answer, str):
            assert facts is None, stdout[:80]
            [(level, text)] = messages
            assert level == answer
            assert (text == ls.GO_FRONTEND_RUN_NOT_UTF8) == (answer == _NOT_UTF8)
        else:
            assert facts == GoSemanticFacts({}, set(), [], checked_files=answer)
            assert messages == []

    # An answer with nothing in it is taken, and its diagnostics shown.
    facts, events = engine_go_payload(
        b'{"calls": [], "externals": []}', b"  diagnostics\n", {}, engine
    )
    assert facts == GoSemanticFacts({}, set(), [])
    assert [go_type_event_text(event) for event in events] == [
        ("WARNING", ls.GO_FRONTEND_NO_FACTS.format(stderr="diagnostics"))
    ]


def test_the_reader_answers_the_recorded_corpus_as_recorded(
    engine: engine_frame.Engine, tmp_path: Path
) -> None:
    lib = tmp_path / "lib"
    lib.mkdir()
    in_repo = {_LIB_MODULE: frozenset({lib.resolve()})}
    # The folder as a payload spells it, inside a JSON string.
    spelled = json.dumps(str(lib))[1:-1]
    outcomes: Counter[str] = Counter()
    for held in json.loads(_PAYLOADS.read_text(encoding=cs.ENCODING_UTF8)):
        stdout, stderr = (
            held[name]
            .replace("{lib}", spelled)
            .encode(cs.ENCODING_UTF8, cs.DECODE_ERRORS_SURROGATEESCAPE)
            for name in ("stdout", "stderr")
        )
        facts, events = engine_go_payload(stdout, stderr, in_repo, engine)
        logged = [list(go_type_event_text(event)) for event in events]
        expected = [
            [level, text.replace("{lib}", spelled)] for level, text in held["log"]
        ]
        assert (facts, logged) == (_facts(held["facts"]), expected), stdout
        if facts is None:
            outcomes["refused"] += 1
        else:
            outcomes["facts" if any(facts) else "empty"] += 1
        outcomes.update(level for level, _ in logged)

    # The corpus reaches every kind of answer and both messages.
    assert min(outcomes["refused"], outcomes["facts"], outcomes["ERROR"]) > 70
    assert min(outcomes["empty"], outcomes["WARNING"]) > 5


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


def _lock() -> Path:
    return helper_cache() / _BUILD_LOCK


@needs_posix
def test_an_old_go_a_failed_a_timed_out_and_a_stale_build(
    fake_go: FakeGo,
    tmp_path: Path,
    engine: engine_frame.Engine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = _two_modules(tmp_path)

    # Old Go is named and never built with.
    fake_go.set(version="go1.27.1")
    facts, messages = _run(repo, engine)
    assert [text for _, text in messages] == [
        ls.GO_FRONTEND_TOOLCHAIN_TOO_OLD.format(required="1.27.2", found="1.27.1")
    ]
    # The next run meets the same Go: no module is recorded for it.
    assert facts.degraded_modules == ()
    assert fake_go.builds() == 0

    # Failed builds (UTF-8 and not) are warned of, remembered by a marker, and
    # retried past its hour.
    shown = {
        BUILD_FAILS: "go: go.mod requires go >= 9.0",
        BUILD_FAILS_NOT_UTF8: r"go: cannot write /srv/caf\xe9/out",
    }
    for idx, (build, stderr) in enumerate(shown.items()):
        _reset_builds(fake_go)
        fake_go.set(version=FLOOR, build=build)
        monkeypatch.setattr(settings, "CGR_HOME", _home(tmp_path, f"fail_{idx}"))
        marker = helper_cache() / _BUILD_FAILED_MARKER
        failed = [("WARNING", ls.GO_FRONTEND_BUILD_FAILED.format(stderr=stderr))]
        remembered = [
            (
                "WARNING",
                ls.GO_FRONTEND_BUILD_FAILED_EARLIER.format(
                    version=FLOOR, minutes=60, marker=marker
                ),
            )
        ]
        runs = [_run(repo, engine), _run(repo, engine)]
        assert [messages for _, messages in runs] == [failed, remembered]
        assert fake_go.builds() == 1
        # Remembered for an hour, the failure holds for the next run: no
        # module is recorded for it.
        assert [facts.degraded_modules for facts, _ in runs] == [(), ()]
        held = json.loads(marker.read_text(encoding=cs.ENCODING_UTF8))
        assert held["go_version"] == FLOOR
        held["failed_at"] = time.time() - cs.GO_FRONTEND_BUILD_FAILURE_TTL_S - 1
        marker.write_text(json.dumps(held), encoding=cs.ENCODING_UTF8)
        assert _run(repo, engine)[1] == failed
        assert fake_go.builds() == 2

    # A timed-out build is warned of and not remembered, and every module
    # linked by name is recorded, so the next run, which builds again, reads
    # each again (#1462).
    monkeypatch.setattr(settings, "CGR_HOME", _home(tmp_path, "timeout_home"))
    fake_go.set(version=FLOOR, build=BUILD_HANGS)
    facts, messages = _run(repo, engine, limits={"build_timeout": 1})
    assert [text for _, text in messages] == [
        ls.GO_FRONTEND_BUILD_FAILED.format(stderr="timed out after 1s")
    ]
    assert not list((tmp_path / "timeout_home").rglob(_BUILD_FAILED_MARKER))
    assert facts.degraded_modules == (".", "sub")
    assert facts.analysed_modules == ()

    # A build that prints what is not UTF-8 and succeeds is used.
    _reset_builds(fake_go)
    monkeypatch.setattr(settings, "CGR_HOME", _home(tmp_path, "ok_nonutf8"))
    fake_go.set(version=FLOOR, build=BUILD_OK_NOT_UTF8, helper="echo '{}'")
    facts, messages = _run(repo, engine)
    assert messages == []
    assert facts.analysed_modules == (".", "sub")
    assert fake_go.builds() == 1

    # A CGR_HOME that is a file fails without a marker, and records no module:
    # the next sync meets the same cache.
    home_file = tmp_path / "home-file"
    home_file.write_text("", encoding=cs.ENCODING_UTF8)
    monkeypatch.setattr(settings, "CGR_HOME", home_file)
    _reset_builds(fake_go)
    unwritable = [_run(repo, engine), _run(repo, engine)]
    assert unwritable[0] == unwritable[1]
    refused = OSError(errno.ENOTDIR, os.strerror(errno.ENOTDIR), str(helper_cache()))
    assert unwritable[0][1] == [
        ("WARNING", ls.FRONTEND_BUILD_LOCK_UNUSABLE.format(error=refused))
    ]
    assert unwritable[0][0].degraded_modules == ()
    assert fake_go.builds() == 0

    # So does a `go` that is gone by the time it is run.
    missing = tmp_path / "no-go-here"
    raw, events = engine.go_type_facts(
        repo,
        discover_go_module_paths(repo),
        missing,
        HELPER_SOURCES,
        _home(tmp_path, "missing"),
        [],
    )
    error = OSError(errno.ENOENT, os.strerror(errno.ENOENT), str(missing))
    assert [
        text for text in map(go_type_event_text, events) if text[0] in SHOWN_LEVELS
    ] == [("WARNING", ls.GO_FRONTEND_BUILD_FAILED.format(stderr=error))]
    assert go_facts_from_engine(raw).degraded_modules == ()

    # A build that exits 0 without a fresh artifact is warned of once.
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
        monkeypatch.setattr(settings, "CGR_HOME", _home(tmp_path, f"stale_{label}"))
        assert _run(repo, engine)[1] == [
            (
                "WARNING",
                ls.FRONTEND_BUILD_ARTIFACT_STALE.format(
                    artifact=helper_cache() / "out" / _BINARY
                ),
            )
        ]
        assert fake_go.builds() == 1

    # A relative CGR_HOME is one under the current folder.
    _reset_builds(fake_go)
    fake_go.set(version=FLOOR, helper="echo '{}'")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(settings, "CGR_HOME", Path("relative-home"))
    assert _run(repo, engine)[1] == []
    assert list((tmp_path / "relative-home").rglob(_BINARY))


_SUB_ANSWER = (
    '{"calls": [{"file": "s.go", "line": 3, "col": 1, "name": "Do", '
    '"tfile": "s.go", "tline": 1, "tcol": 5}], "checked": ["s.go"]}'
)
RUNS: dict[str, str] = {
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


# What each way the root module's run ends logs, before that the module is
# linked by name; `{root}` is the module, `{helper}` the helper.
_PARSE_FAILED = ("ERROR", ls.GO_FRONTEND_PARSE_FAILED)
_RUN_EVENTS: dict[str, Message | None] = {
    "a timeout": (
        "WARNING",
        ls.GO_FRONTEND_RUN_FAILED.format(
            anchor="{root}",
            error="Command '['{helper}', '{root}']' timed out after 1 seconds",
        ),
    ),
    "a crash": (
        "WARNING",
        ls.GO_FRONTEND_RUN_FAILED.format(anchor="{root}", error="exit 2: boom"),
    ),
    "a signal": (
        "WARNING",
        ls.GO_FRONTEND_RUN_FAILED.format(anchor="{root}", error="exit -9"),
    ),
    "an answer refused": (
        "ERROR",
        ls.GO_FRONTEND_PARSE_FAILED.format(stdout="not json\n", stderr="oops\n"),
    ),
    "an answer of the wrong shape": (
        "ERROR",
        ls.GO_FRONTEND_PARSE_FAILED.format(stdout="[1, 2]\n", stderr=""),
    ),
    "an empty answer with diagnostics": (
        "WARNING",
        ls.GO_FRONTEND_NO_FACTS.format(stderr="go: no Go files"),
    ),
    "an answer": None,
    "a position of Infinity": (
        "ERROR",
        ls.GO_FRONTEND_PARSE_FAILED.format(
            stdout='{"calls": [{"file": "m.go", "line": Infinity, "col": 1, '
            '"name": "F", "tfile": "m.go", "tline": 1, "tcol": 1}]}\n',
            stderr="",
        ),
    ),
    "an answer that is not UTF-8": ("WARNING", ls.GO_FRONTEND_RUN_NOT_UTF8),
    "diagnostics that are not UTF-8": ("WARNING", ls.GO_FRONTEND_RUN_NOT_UTF8),
}
_ANSWERED = frozenset({"an answer", "an empty answer with diagnostics"})


@needs_posix
def test_each_way_a_run_ends_gives_its_events(
    fake_go: FakeGo,
    tmp_path: Path,
    engine: engine_frame.Engine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = _two_modules(tmp_path)
    degraded = ("WARNING", ls.GO_FRONTEND_ANCHOR_DEGRADED.format(anchor=repo))
    for idx, case in enumerate(sorted(RUNS)):
        _reset_builds(fake_go)
        monkeypatch.setattr(settings, "CGR_HOME", _home(tmp_path, f"run_{idx}"))
        fake_go.set(
            helper=f"case \"$1\" in\n*/sub) echo '{_SUB_ANSWER}' ;;\n*) {RUNS[case]} ;;\nesac\n"
        )
        facts, messages = _run(repo, engine, limits={"run_timeout": 1})
        expected: list[Message] = []
        if (event := _RUN_EVENTS[case]) is not None:
            helper = str(helper_cache() / "out" / _BINARY)
            level, text = event
            text = text.replace("{root}", str(repo)).replace("{helper}", helper)
            expected.append((level, text))
        failed = case not in _ANSWERED
        assert messages == [*expected, *([degraded] if failed else [])], case
        assert facts.degraded_modules == ((".",) if failed else ())
        assert fake_go.builds() == 1
        # The other module's facts are kept.
        assert facts.call_sites == {
            ("sub/s.go", 3, 1, "Do"): GoCallSite("Do", "sub/s.go", 1, 5)
        }
        assert facts.checked_files == {"sub/s.go"}
        assert facts.external_sites == (
            {("m.go", 1, 0, "F")} if case == "an answer" else set()
        )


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
    monkeypatch.setattr(settings, "CGR_HOME", _home(tmp_path, "home"))
    facts, messages = _run(repo, engine)
    assert messages == []
    assert facts.analysed_modules == (".", "sub")
    assert facts.call_sites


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
    facts, messages = _run(repo, engine)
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
def test_two_runs_share_the_helpers_cache_and_its_build_lock(
    fake_go: FakeGo,
    tmp_path: Path,
    engine: engine_frame.Engine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_go.set(helper="echo '{}'")
    repo = _two_modules(tmp_path)

    # The second run reuses the binary the first built.
    monkeypatch.setattr(settings, "CGR_HOME", _home(tmp_path, "shared"))
    first = _run(repo, engine)
    assert _run(repo, engine) == first
    assert fake_go.builds() == 1

    # A lock held past the wait: its holder's build may well be done by the
    # next run, which reads every module linked by name here again (#1462).
    _reset_builds(fake_go)
    monkeypatch.setattr(settings, "CGR_HOME", _home(tmp_path, "lock_to"))
    with _held_lock():
        facts, messages = _run(
            repo, engine, limits={"lock_tries": 3, "lock_poll": 0.01}
        )
    assert fake_go.builds() == 0
    assert [text for _, text in messages] == [
        ls.FRONTEND_BUILD_LOCK_TIMED_OUT.format(lock=_lock(), seconds=0.03)
    ]
    assert facts.degraded_modules == (".", "sub")

    # A lock freed while the run waits.
    _reset_builds(fake_go)
    monkeypatch.setattr(settings, "CGR_HOME", _home(tmp_path, "wait"))
    _lock().parent.mkdir(parents=True, exist_ok=True)
    held = build_lock.acquire_build_lock(_lock(), lambda: False, 1, 0)
    assert held is not None
    threading.Timer(0.2, build_lock.release_build_lock, (held,)).start()
    facts, messages = _run(repo, engine, limits={"lock_poll": 0.01})
    assert messages == []
    assert facts.analysed_modules == (".", "sub")
    assert fake_go.builds() == 1

    # A lock that cannot be made (the cache folder is a file, a dangling link,
    # a read-only folder) fails at once. It is not remembered: each sync asks
    # the system again. Nor is a module recorded, as the next sync meets the
    # same refusal.
    _reset_builds(fake_go)
    for refusal in ("file", "dangling-link", "read-only-folder"):
        if refusal == "read-only-folder" and os.geteuid() == 0:
            continue
        monkeypatch.setattr(settings, "CGR_HOME", _home(tmp_path, f"ref_{refusal}"))
        cache = helper_cache()
        refused = _lock()
        if refusal == "file":
            cache.write_text("", encoding=cs.ENCODING_UTF8)
            code, refused = errno.EEXIST, cache
        elif refusal == "dangling-link":
            cache.mkdir(parents=True)
            _link(_lock(), str(tmp_path / "missing" / "lock"))
            code = errno.ENOENT
        else:
            cache.mkdir(parents=True)
            cache.chmod(0o555)
            code = errno.EACCES
        try:
            runs = [_run(repo, engine) for _ in range(2)]
        finally:
            if cache.is_dir():
                cache.chmod(0o755)
        assert runs[0] == runs[1]
        error = OSError(code, os.strerror(code), str(refused))
        assert [text for _, text in runs[0][1]] == [
            ls.FRONTEND_BUILD_LOCK_UNUSABLE.format(error=error)
        ]
        assert runs[0][0].degraded_modules == ()
        assert fake_go.builds() == 0


# --- the overlay -------------------------------------------------------------

_RECORDER = (
    'if [ -n "$CGR_GO_OVERLAY" ]; then cat "$CGR_GO_OVERLAY" >> {record}; '
    "else printf none >> {record}; fi\necho >> {record}\necho '{{}}'\n"
)


def _overlays(
    fake: FakeGo, run: Callable[[], Run]
) -> tuple[list[str], GoSemanticFacts, list[Message]]:
    """The overlay handed to each run, as the helper reads it, and the run."""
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


# The pipes each layout's overlay hides, from the layout's folder.
_HIDDEN: dict[str, tuple[str, ...]] = {
    "pipes in the repository": ("repo/build/zz.go", "repo/yy.go", "repo/zz.go"),
    "a linked package, the module": ("repo/sub/zz.go",),
    "a linked package, outside replace": ("lib/sub/zz.go",),
    "a linked package, in-repo replace": ("repo/vendor_lib/sub/zz.go",),
    "a linked package, use": ("lib/sub/zz.go",),
    "linked folders under two spellings and loops": (
        "repo/a/p.go",
        "repo/b/to_a/p.go",
        "repo/link_one/zz.go",
        "repo/link_two/zz.go",
    ),
    "a sibling module": ("repo/lib/zz.go",),
    "a go.mod go cannot read": ("repo/zz.go",),
    "a replace, absolute": ("lib/zz.go",),
    "a replace, inside-link": ("repo/alias/zz.go", "repo/lib/zz.go"),
    "a replace, outside": ("lib/zz.go",),
    "a replace, outside-link": ("alias/zz.go",),
    "a workspace, replace": ("lib/zz.go",),
    "a workspace, use": ("lib/zz.go",),
    "a workspace, use-replace": ("dep/zz.go",),
}
# The layouts of two modules, each run handed the overlay.
_TWO_MODULES = {
    "a linked package, in-repo replace": (".", "vendor_lib"),
    "a replace, inside-link": ("app", "lib"),
    "a sibling module": ("app", "lib"),
}


def _needs_go() -> None:
    if _REAL_GO is None:
        pytest.skip("go toolchain not available")


@needs_posix
def test_the_overlay_across_layouts_and_workspaces(
    fake_go: FakeGo,
    tmp_path: Path,
    engine: engine_frame.Engine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _needs_go()
    fake_go.set(helper=_RECORDER.format(record=fake_go.folder / "overlays"))

    assert set(_HIDDEN) == set(LAYOUTS)
    for idx, layout in enumerate(sorted(LAYOUTS)):
        sub = _home(tmp_path, f"layout_{idx}")
        repo = LAYOUTS[layout](sub)
        handed, facts, messages = _overlays(
            fake_go, lambda repo=repo: _run(repo, engine, ALL_LEVELS)
        )
        modules = _TWO_MODULES.get(layout, (".",))
        hidden = {str(sub / pipe): "" for pipe in _HIDDEN[layout]}
        assert [json.loads(overlay) for overlay in handed] == [
            {"Replace": hidden} for _ in modules
        ], layout
        assert facts.analysed_modules == modules
        assert facts.degraded_modules == ()
        # Only the go.mod go cannot read is named, by the question it failed.
        assert [level for level, _ in messages] == (
            ["DEBUG"] if layout == "a go.mod go cannot read" else []
        ), messages

    # GOWORK=off, and a -modfile in a workspace, both give no overlay.
    monkeypatch.setenv(cs.GO_ENV_GOWORK, cs.GO_WORK_OFF)
    ws_off, _ = _workspace_layout(_home(tmp_path, "ws_off"), "use")
    assert _overlays(fake_go, lambda: _run(ws_off, engine))[0] == ["none"]

    monkeypatch.delenv(cs.GO_ENV_GOWORK, raising=False)
    monkeypatch.setenv(cs.GO_ENV_GOFLAGS, "-modfile=alt.mod")
    ws_mod, _ = _workspace_layout(_home(tmp_path, "ws_mod"), "replace")
    shutil.copy(ws_mod / "go.mod", ws_mod / "alt.mod")
    assert _overlays(fake_go, lambda: _run(ws_mod, engine))[0] == ["none"]


@needs_posix
def test_the_overlay_stops_at_its_listing_limit_and_at_a_link_to_the_root(
    fake_go: FakeGo,
    tmp_path: Path,
    engine: engine_frame.Engine,
) -> None:
    _needs_go()
    fake_go.set(helper=_RECORDER.format(record=fake_go.folder / "overlays"))

    # Replace target listing cut at entry limit.
    rep_dir = _home(tmp_path, "rep_cut")
    repo, _, _, _ = _replace_layout(rep_dir, "outside")
    for extra in range(3):
        _write(rep_dir / "lib" / f"extra{extra}.go", "package lib\n")
    _handed, _facts_found, messages = _overlays(
        fake_go, lambda: _run(repo, engine, limits={"listing_limit": 2})
    )
    assert [text for _, text in messages] == [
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
    handed, _facts_found, messages = _overlays(
        fake_go, lambda: _run(repo2, engine, limits={"listing_limit": 5})
    )
    [overlay] = {json.dumps(json.loads(text)) for text in handed}
    assert {
        str(repo2 / "real" / "unlinked.go"),
        str(repo2 / "z_other" / "linked.go"),
    } <= set(json.loads(overlay)["Replace"])
    assert [text for _, text in messages] == [
        ls.GO_FRONTEND_REPLACE_LISTING_CUT.format(target=repo2 / "a_to_root", limit=5)
    ]


# --- a -modfile in GOFLAGS and the user's go.work (#3804, #3807) -------------


def _set_env(monkeypatch: pytest.MonkeyPatch, name: str, value: str | None) -> None:
    if value is None:
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, value)


# The GOFLAGS and GOWORK of cgr's own environment, and the GOFLAGS and module
# file each run is handed.
_RUN_SETTINGS = [
    (None, None, NOT_SET, ""),
    ("", None, "", ""),
    ("-modfile=alt.mod", None, _NO_GOFLAGS, "alt.mod"),
    ("-mod=mod --modfile=alt.mod", None, "-mod=mod", "alt.mod"),
    ("-modfile=alt.mod -mod=mod", None, " -mod=mod", "alt.mod"),
    ("-tags=x '-modfile=alt b.mod' -mod=mod", None, "-tags=x -mod=mod", "alt b.mod"),
    ('-tags=x\t"-modfile=alt b.mod"', None, "-tags=x", "alt b.mod"),
    ("-modfile=other.mod -modfile=/abs/alt.mod", None, _NO_GOFLAGS, "/abs/alt.mod"),
    ("-modfile=alt.mod -modfile=", None, _NO_GOFLAGS, ""),
    ("-modfile", None, "-modfile", ""),
    ("-mod=mod", None, "-mod=mod", ""),
    ("-modfile=alt.mod", "{root}/go.work", _NO_GOFLAGS, "alt.mod"),
]

# The GOFLAGS of cgr's own environment, and the one its build is handed.
_BUILD_GOFLAGS = [
    (None, _NO_GOFLAGS),
    ("", _NO_GOFLAGS),
    ("-modfile=alt.mod", _NO_GOFLAGS),
    ("-mod=vendor -tags=x", _NO_GOFLAGS),
    ("-mod=vendor -modcacherw", "-modcacherw"),
    ("--modcacherw '-modfile=alt b.mod' -mod=mod", "--modcacherw"),
    ("'-modcacherw=false'\t-modfile=alt.mod", "'-modcacherw=false'"),
]


@needs_posix
def test_the_goflags_and_gowork_each_run_and_each_build_is_handed(
    fake_go: FakeGo,
    tmp_path: Path,
    engine: engine_frame.Engine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _needs_go()
    repo = _two_modules(tmp_path)

    # A run's GOFLAGS lose each -modfile, handed in CGR_GO_MODFILE instead.
    run_record = fake_go.folder / "run-env"
    fake_go.set(helper=RUN_ENV_RECORDER.format(record=run_record, unset=NOT_SET))
    for goflags, gowork, handed, modfile in _RUN_SETTINGS:
        work = gowork and gowork.format(root=tmp_path)
        _set_env(monkeypatch, cs.GO_ENV_GOFLAGS, goflags)
        _set_env(monkeypatch, cs.GO_ENV_GOWORK, work)
        facts, _messages = _run(repo, engine)
        expected = f"{handed}|{modfile}|{work or NOT_SET}"
        assert records(run_record) == [expected] * 2, (goflags, gowork)
        assert facts.analysed_modules == (".", "sub")

    # A build's GOFLAGS keep -modcacherw alone, with GOWORK=off and no GOOS or
    # GOARCH.
    build_record = fake_go.folder / "build-env"
    fake_go.set(build=BUILD_ENV_RECORDER, helper="echo '{}'")
    monkeypatch.setenv(cs.GO_ENV_GOWORK, str(tmp_path / "go.work"))
    monkeypatch.setenv("GOOS", "windows")
    for idx, (goflags, handed) in enumerate(_BUILD_GOFLAGS):
        monkeypatch.setattr(settings, "CGR_HOME", _home(tmp_path, f"build_{idx}"))
        _set_env(monkeypatch, cs.GO_ENV_GOFLAGS, goflags)
        assert _run(repo, engine)[1] == []
        assert records(build_record) == [
            f"{handed}|{cs.GO_WORK_OFF}|{NOT_SET}|{NOT_SET}"
        ], goflags

    # The overlay hides the pipes of the module file a -modfile names.
    monkeypatch.delenv(cs.GO_ENV_GOWORK, raising=False)
    monkeypatch.delenv("GOOS", raising=False)
    monkeypatch.setattr(settings, "CGR_HOME", _home(tmp_path, "mod_scan"))
    fake_go.set(helper=_RECORDER.format(record=fake_go.folder / "overlays"))
    for idx, (modfile, goflags) in enumerate(
        [*_MODFILE_FLAGS, ("alt.mod", "-modfile=alt.mod -modfile=")]
    ):
        sub = _home(tmp_path, f"mod_{idx}")
        monkeypatch.setenv(cs.GO_ENV_GOFLAGS, goflags.format(root=sub))
        mod_repo, pipe = _modfile_layout(sub, modfile)
        handed_overlays, _facts_found, messages = _overlays(
            fake_go, lambda mod_repo=mod_repo: _run(mod_repo, engine, ALL_LEVELS)
        )
        unnamed = goflags.endswith("-modfile=")
        assert handed_overlays == [
            "none" if unnamed else json.dumps({"Replace": {str(pipe): ""}})
        ], (modfile, goflags)
        assert messages == []


def _keep_go_settings(root: Path, monkeypatch: pytest.MonkeyPatch, data: bytes) -> None:
    settings_file = root / "go-settings" / "env"
    settings_file.parent.mkdir(parents=True, exist_ok=True)
    settings_file.write_bytes(data)
    monkeypatch.setenv(cs.GO_ENV_GOENV, str(settings_file))


@needs_posix
def test_a_failed_build_is_remembered_for_its_go_settings(
    fake_go: FakeGo,
    tmp_path: Path,
    engine: engine_frame.Engine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_go.set(build=BUILD_FAILS)
    repo = _two_modules(tmp_path)

    def failed(messages: list[Message]) -> bool:
        # The build ran and failed, rather than being remembered as failed.
        [(level, text)] = messages
        assert level == "WARNING"
        return text.startswith(ls.GO_FRONTEND_BUILD_FAILED.partition("{")[0])

    # A setting of the environment the build reads, one that is not UTF-8
    # among them, is part of the marker; one it is not handed is not.
    monkeypatch.setattr(settings, "CGR_HOME", _home(tmp_path, "marker_env"))
    monkeypatch.setenv("GOPROXY", "off")
    monkeypatch.setenv("GONOSUMDB", "caf\udce9.example.com")
    marker = helper_cache() / _BUILD_FAILED_MARKER
    assert failed(_run(repo, engine)[1])
    first = json.loads(marker.read_text(encoding=cs.ENCODING_UTF8))
    assert not failed(_run(repo, engine)[1])
    monkeypatch.setenv("GOPROXY", "https://proxy.example.com")
    assert failed(_run(repo, engine)[1])
    second = json.loads(marker.read_text(encoding=cs.ENCODING_UTF8))
    assert list(first) == list(second) == ["go_version", "go_settings", "failed_at"]
    assert first["go_settings"] != second["go_settings"]
    monkeypatch.setenv(cs.GO_ENV_GOFLAGS, "-modfile=alt.mod -mod=vendor")
    monkeypatch.setenv(cs.GO_ENV_GOWORK, str(tmp_path / "go.work"))
    monkeypatch.setenv("GOOS", "windows")
    assert not failed(_run(repo, engine)[1])
    assert fake_go.builds() == 2

    # So is a -modcacherw kept in Go's settings file,
    _reset_builds(fake_go)
    monkeypatch.setattr(settings, "CGR_HOME", _home(tmp_path, "marker_goflags"))
    monkeypatch.delenv(cs.GO_ENV_GOFLAGS, raising=False)
    _keep_goflags(tmp_path, monkeypatch, "-modcacherw")
    assert failed(_run(repo, engine)[1])
    assert not failed(_run(repo, engine)[1])
    _keep_goflags(tmp_path, monkeypatch, "-mod=mod")
    assert failed(_run(repo, engine)[1])
    assert not failed(_run(repo, engine)[1])
    assert fake_go.builds() == 2

    # and any other setting kept there, where an empty variable is as good as
    # none.
    _reset_builds(fake_go)
    monkeypatch.setattr(settings, "CGR_HOME", _home(tmp_path, "marker_goenv"))
    monkeypatch.delenv("GOPROXY", raising=False)
    monkeypatch.setenv("GOPRIVATE", "")
    _keep_go_settings(tmp_path, monkeypatch, b"GOPROXY=off\n")
    assert failed(_run(repo, engine)[1])
    monkeypatch.delenv("GOPRIVATE")
    assert not failed(_run(repo, engine)[1])
    _keep_go_settings(tmp_path, monkeypatch, b"GOPROXY=https://proxy.example.com\n")
    assert failed(_run(repo, engine)[1])
    assert not failed(_run(repo, engine)[1])
    assert fake_go.builds() == 2


_KEPT_RUN_GOFLAGS = [
    ("-modfile=alt.mod", _NO_GOFLAGS, "alt.mod"),
    ("-tags=x '-modfile=alt b.mod'", "-tags=x", "alt b.mod"),
    ("-mod=mod", None, ""),
]
_KEPT_BUILD_GOFLAGS = "GOFLAGS=-mod=vendor -modcacherw"


@needs_posix
def test_the_goflags_and_gowork_kept_in_gos_settings_file_are_read(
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
    for (kept, handed, modfile), environment in itertools.product(
        _KEPT_RUN_GOFLAGS, (None, "")
    ):
        _keep_goflags(tmp_path, monkeypatch, kept)
        _set_env(monkeypatch, cs.GO_ENV_GOFLAGS, environment)
        assert _run(repo, engine)[1] == []
        goflags = NOT_SET if environment is None else environment
        assert records(run_record) == [f"{handed or goflags}|{modfile}|{NOT_SET}"] * 2

    # Relative GOENV resolved per module folder.
    _write(repo / "go-settings.env", "GOFLAGS=-modfile=alt.mod\n")
    monkeypatch.delenv(cs.GO_ENV_GOFLAGS, raising=False)
    monkeypatch.setenv(cs.GO_ENV_GOENV, "go-settings.env")
    assert _run(repo, engine)[1] == []
    assert records(run_record) == [
        f"{_NO_GOFLAGS}|alt.mod|{NOT_SET}",
        f"{NOT_SET}||{NOT_SET}",
    ]

    # Kept GOFLAGS that are not UTF-8 are read with U+FFFD in their place.
    _keep_go_settings(
        tmp_path, monkeypatch, b"GOFLAGS=-tags=caf\xe9 -modfile=alt\xff.mod\n"
    )
    assert _run(repo, engine)[1] == []
    lossy = f"-tags=caf\ufffd|alt\ufffd.mod|{NOT_SET}\n"
    assert run_record.read_bytes() == lossy.encode() * 2
    run_record.unlink()

    # Kept -modcacherw in absolute & relative GOENV preserved in build env.
    build_record = fake_go.folder / "build-env"
    fake_go.set(build=BUILD_ENV_RECORDER, helper="echo '{}'")
    for goenv in ("absolute", "relative"):
        monkeypatch.setattr(settings, "CGR_HOME", _home(tmp_path, f"kept_{goenv}"))
        if goenv == "absolute":
            _go_settings_file(tmp_path, monkeypatch, _KEPT_BUILD_GOFLAGS)
        else:
            _write(helper_cache() / _BUILD_SRC / "go-settings.env", _KEPT_BUILD_GOFLAGS)
            monkeypatch.setenv(cs.GO_ENV_GOENV, "go-settings.env")
        assert _run(repo, engine)[1] == []
        assert records(build_record) == [
            f"-modcacherw|{cs.GO_WORK_OFF}|{NOT_SET}|{NOT_SET}"
        ]

    # Overlay scan reads kept GOFLAGS/GOWORK unless overridden by env.
    monkeypatch.setattr(settings, "CGR_HOME", _home(tmp_path, "kept_ov_home"))
    fake_go.set(helper=_RECORDER.format(record=fake_go.folder / "overlays"))
    for setting in (cs.GO_ENV_GOFLAGS, cs.GO_ENV_GOWORK):
        for env_val in (None, ""):
            sub = _home(tmp_path, f"kept_ov_{setting}_{env_val is None}")
            ov_repo, pipe = _kept_by_go_env(sub, monkeypatch, setting)
            _set_env(monkeypatch, setting, env_val)
            handed_overlays, _facts_found, messages = _overlays(
                fake_go, lambda ov_repo=ov_repo: _run(ov_repo, engine, ALL_LEVELS)
            )
            assert handed_overlays == [json.dumps({"Replace": {str(pipe): ""}})]
            assert messages == []

        sub_ovr = _home(tmp_path, f"ovr_ov_{setting}")
        ov_repo2, _ = _kept_by_go_env(sub_ovr, monkeypatch, setting)
        given = "-mod=mod" if setting == cs.GO_ENV_GOFLAGS else cs.GO_WORK_OFF
        monkeypatch.setenv(setting, given)
        handed_overlays, _facts_found, _messages = _overlays(
            fake_go, lambda ov_repo2=ov_repo2: _run(ov_repo2, engine)
        )
        assert handed_overlays == ["none"]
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


def _release(pipe: Path) -> None:
    for _ in range(_PIPE_RELEASES):
        try:
            os.close(os.open(pipe, os.O_WRONLY | os.O_NONBLOCK))
        except OSError:
            return
        time.sleep(0.05)


def test_the_real_helper_under_module_settings_and_vendoring(
    tmp_path: Path,
    engine: engine_frame.Engine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _needs_go_type_checker()
    monkeypatch.setattr(settings, "GO_FRONTEND", cs.GoFrontend.GOTYPES)

    # A module that builds only with the settings its user has: a -modfile,
    # relative or absolute, and a go.work named by GOWORK.
    for setting in sorted(_USER_MODULE_SETTINGS):
        sub = _home(tmp_path, f"modset_{setting}")
        _no_user_go_settings(monkeypatch)
        monkeypatch.setattr(settings, "CGR_HOME", _home(sub, "home"))
        repo = _module_with_alt_mod(sub)
        _write(sub / "ws" / "go.work", "go 1.21\n\nuse (\n\t../repo\n\t../lib\n)\n")
        name, value = _USER_MODULE_SETTINGS[setting]
        monkeypatch.setenv(name, value.format(repo=repo, root=sub))
        facts, messages = _run(repo, engine)
        assert messages == []
        assert facts.degraded_modules == ()
        assert facts.analysed_modules == (".",)
        assert facts.implements
        assert facts.external_sites
        assert any("IMPLEMENTS" in line for line in _graph(repo))

    # A cold cache builds under -mod=vendor, with and without -modcacherw.
    for idx, goflags in enumerate(("-mod=vendor", "-mod=vendor -modcacherw")):
        sub = _home(tmp_path, f"vendor_{idx}")
        home = _home(sub, "home")
        _no_user_go_settings(monkeypatch)
        monkeypatch.setattr(settings, "CGR_HOME", home)
        monkeypatch.setenv(cs.GO_ENV_GOFLAGS, goflags)
        facts, messages = _run(_go_module_repo(sub), engine)
        assert messages == []
        assert facts.analysed_modules == (".",)
        assert len(list(home.rglob(_BINARY))) == 1
        assert not list(home.rglob(_BUILD_FAILED_MARKER))

    # A kept GOFLAGS or GOWORK, whose module holds a pipe.
    if hasattr(os, "mkfifo"):
        for setting in (cs.GO_ENV_GOFLAGS, cs.GO_ENV_GOWORK):
            sub = _home(tmp_path, f"kept_real_{setting}")
            _no_user_go_settings(monkeypatch)
            monkeypatch.setattr(settings, "CGR_HOME", _home(sub, "home"))
            repo, pipe = _kept_by_go_env(sub, monkeypatch, setting)
            try:
                facts, messages = _run(
                    repo, engine, limits={"run_timeout": _KEPT_RUN_TIMEOUT}
                )
            finally:
                _release(pipe)
            assert messages == []
            assert facts.external_sites


# How many calls, external calls, IMPLEMENTS pairs, files checked, types
# compared and pairs refuted Python's driver read of each pinned repository,
# and the modules it analysed.
_PINNED: dict[str, tuple[tuple[int, ...], tuple[str, ...]]] = {
    "uuid": ((279, 327, 0, 20, 11, 0), (".",)),
    "afero": ((1500, 1988, 63, 58, 80, 1), (".", "gcsfs", "sftpfs")),
}


@pytest.mark.skipif(
    not os.environ.get(_RUN_PINNED), reason=f"runs with {_RUN_PINNED} set"
)
def test_the_pinned_repositories_give_the_recorded_facts(
    engine: engine_frame.Engine,
) -> None:
    _needs_go_type_checker()
    pinned = {repo["name"]: repo for repo in load_manifest()}
    for name, (counts, modules) in _PINNED.items():
        facts, messages = _run(fetch(pinned[name], DEFAULT_CACHE), engine)
        assert messages == []
        assert facts.degraded_modules == ()
        assert facts.analysed_modules == modules
        found = (
            len(facts.call_sites),
            len(facts.external_sites),
            len(facts.implements),
            len(facts.checked_files),
            len(facts.compared_types),
            len(facts.refuted),
        )
        assert found == counts, name
