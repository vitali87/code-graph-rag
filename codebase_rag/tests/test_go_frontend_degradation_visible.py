# A per-module tool failure must be VISIBLE, not merely survivable (#1462).
#
# The type checker's driver merges facts across every Go module anchor, and a
# failed anchor drops only its own module to the heuristics -- a deliberate
# choice, and the right one: a repo with ten modules and one wedged build
# should not lose the other nine.
#
# What was missing is the record. A failed run returned empty facts, which is
# indistinguishable from "this module genuinely has no facts to report", so
# the resulting graph was compiler-accurate for some modules and heuristic for
# others with nothing saying which.
#
# That is the same distinction the protocol already draws correctly for call
# sites: `external_sites` exists so "resolved to nothing" and "not analysed"
# are different facts. This applies it at the module level.
#
# The driver is the Rust engine's (phase 3, step 5), run through a fake `go`
# whose helper answers each anchor as the test says.
from __future__ import annotations

import errno
import json
import os
import shutil
import sys
from collections.abc import Callable, Generator, Mapping
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path
from typing import NamedTuple

import pytest

from codebase_rag import cli
from codebase_rag import constants as cs
from codebase_rag import graph_updater as graph_updater_module
from codebase_rag import logs as ls
from codebase_rag.config import settings
from codebase_rag.go_type_checker import (
    engine_go_facts,
    engine_go_run,
    go_type_event_text,
)
from codebase_rag.parsers.frontends import go as go_adapter
from codebase_rag.parsers.go_frontend import GoSemanticFacts, frontend
from codebase_rag.tests.fake_go_toolchain import (
    BUILD_FAILS,
    BUILD_OK,
    FLOOR,
    FakeGo,
    needs_posix,
)
from codebase_rag.tests.test_cli_smoke import run_cli_process
from codebase_rag.tests.test_engine_go_types import _held_lock
from codebase_rag.tests.test_engine_merge import _warnings
from codebase_rag.tests.test_go_engine_incremental import Synced, _assert_same

pytestmark = needs_posix

# Deeper than the limit any interpreter puts on decoding nested JSON.
_DEPTH = 100_000

_PAYLOAD = json.dumps(
    {
        "calls": [
            {
                "file": "s.go",
                "line": 3,
                "col": 1,
                "name": "Helper",
                "tfile": "s.go",
                "tline": 9,
                "tcol": 5,
            }
        ],
        "external": [],
        "implements": [],
    }
)
_EMPTY = json.dumps({"calls": [], "external": [], "implements": []})


def _call_payload(line: str) -> str:
    """A one-call payload whose call is on `line`, spelled as JSON text."""
    return (
        '{"calls": [{"file": "s.go", "line": ' + line + ', "col": 1, '
        '"name": "Helper", "tfile": "s.go", "tline": 9, "tcol": 5}]}'
    )


def _two_module_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    (repo / "sub").mkdir(parents=True)
    (repo / "go.mod").write_text("module example.com/root\n\ngo 1.22\n")
    (repo / "sub" / "go.mod").write_text("module example.com/sub\n\ngo 1.22\n")
    return repo


def _answer(
    fake_go: FakeGo,
    root: bytes = b"",
    root_stderr: bytes = b"",
    root_status: int = 0,
    root_runs: str | None = None,
    sub: bytes = _PAYLOAD.encode(),
) -> None:
    """The helper prints `sub` for the `sub` module, and for the root module
    prints `root` and `root_stderr` and exits `root_status`, or runs
    `root_runs` in its place."""
    folder = fake_go.folder
    for name, data in (("sub", sub), ("root", root), ("root-err", root_stderr)):
        (folder / f"{name}.out").write_bytes(data)
    if root_runs is None:
        root_runs = (
            f'cat "{folder}/root.out"; cat "{folder}/root-err.out" >&2; '
            f"exit {root_status}"
        )
    fake_go.set(
        helper=(
            f'case "$1" in\n*/sub) cat "{folder}/sub.out" ;;\n*) {root_runs} ;;\nesac\n'
        )
    )


def _run(repo: Path, tmp_path: Path) -> tuple[GoSemanticFacts, list[tuple[str, str]]]:
    facts, events = engine_go_run(
        repo, cgr_home=tmp_path / "home", limits={"run_timeout": 1}
    )
    return facts, [go_type_event_text(event) for event in events]


def test_a_failed_anchor_is_recorded_in_the_facts(
    tmp_path: Path, fake_go: FakeGo
) -> None:
    """The surviving module's facts must carry the fact that one module did not.

    Without this, a consumer cannot tell a repository where every module was
    analysed from one where half the tool runs timed out, and a query that
    returns fewer results looks like a correct answer about a smaller
    codebase.
    """
    repo = _two_module_repo(tmp_path)
    _answer(fake_go, root_runs="exec sleep 60")

    facts, _ = _run(repo, tmp_path)

    assert facts.degraded_modules, "a failed anchor left no record"
    assert facts.call_sites, "the surviving module's facts were discarded"


def test_a_fully_successful_run_records_no_degradation(
    tmp_path: Path, fake_go: FakeGo
) -> None:
    """The paired control, and the one that gives the field meaning.

    A field that is always populated says nothing. Asserting only that it is
    non-empty on failure would pass against an implementation that marked
    every run degraded.
    """
    repo = _two_module_repo(tmp_path)
    _answer(fake_go, root=_PAYLOAD.encode())

    facts, _ = _run(repo, tmp_path)

    assert not facts.degraded_modules, facts.degraded_modules
    assert facts.analysed_modules == (".", "sub")


def test_a_module_with_no_facts_is_not_recorded_as_degraded(
    tmp_path: Path, fake_go: FakeGo
) -> None:
    """Empty is not failure -- the distinction the bug erased.

    A module the tool analysed successfully and found nothing in must not be
    reported as degraded, or the field becomes noise and stops being read.
    """
    repo = _two_module_repo(tmp_path)
    _answer(fake_go, root=_EMPTY.encode(), sub=_EMPTY.encode())

    facts, _ = _run(repo, tmp_path)

    assert not facts.degraded_modules, facts.degraded_modules


def test_a_crashed_tool_is_recorded_as_degraded(
    tmp_path: Path, fake_go: FakeGo
) -> None:
    """A non-zero exit is a failure, not an empty result.

    The tool's own exit code was never checked, so a crashed run whose stdout
    happened to parse -- or was simply empty -- looked exactly like a module
    with nothing to report.
    """
    repo = _two_module_repo(tmp_path)
    _answer(fake_go, root_stderr=b"boom", root_status=2)

    facts, _ = _run(repo, tmp_path)

    assert facts.degraded_modules, "a crashed tool left no record"
    assert facts.call_sites, "the surviving module's facts were discarded"


@pytest.mark.parametrize(
    ("stdout", "why"),
    [
        ("", "no output at all"),
        ("not json at all", "unparseable JSON"),
        ("[1, 2, 3]", "well-formed JSON of the wrong shape"),
        ('{"calls": [{"file": "s.go"}]}', "a malformed fact entry"),
        # Each of the next three is JSON `json.loads` reads or refuses with
        # an error other than JSONDecodeError, which ended the index (#3792).
        pytest.param(
            _call_payload("Infinity"), "a position of Infinity", id="infinity"
        ),
        pytest.param(
            _call_payload("9" * (sys.get_int_max_str_digits() + 1)),
            "an integer past the int-string limit",
            id="huge-integer",
        ),
        pytest.param(
            '{"calls": ' + "[" * _DEPTH + "]" * _DEPTH + "}",
            "nesting past the recursion limit",
            id="deep-nesting",
        ),
    ],
)
def test_every_parse_failure_is_recorded_as_degraded(
    tmp_path: Path, fake_go: FakeGo, stdout: str, why: str
) -> None:
    """Each parse-failure path must degrade visibly, not silently.

    All four returned empty facts, which is the answer for a module that was
    analysed and had nothing -- so a tool contract violation was indingishable
    from a quiet success. Parametrised because they are separate returns and
    fixing one would otherwise leave the rest silent.
    """
    repo = _two_module_repo(tmp_path)
    _answer(fake_go, root=stdout.encode())

    facts, _ = _run(repo, tmp_path)

    assert facts.degraded_modules, f"{why} left no record"


@pytest.mark.parametrize(
    ("stdout", "stderr"),
    [
        pytest.param(_call_payload("3").encode() + b"\n", b"caf\xe9\n", id="stderr"),
        pytest.param(
            _call_payload("3").replace("s.go", "caf\xe9.go").encode("latin-1"),
            b"",
            id="stdout",
        ),
    ],
)
def test_output_that_is_not_utf8_is_a_failed_run(
    tmp_path: Path, fake_go: FakeGo, stdout: bytes, stderr: bytes
) -> None:
    """A helper whose output is not UTF-8 failed, like one that crashed.

    The strict decode raised out of `subprocess.run` and ended the index
    (#3792). Read leniently instead, the byte in a payload's file name would
    have read as U+FFFD and joined nothing, so the module's facts must go,
    with one warning, and the other module's stay.
    """
    repo = _two_module_repo(tmp_path)
    _answer(fake_go, root=stdout, root_stderr=stderr)

    facts, messages = _run(repo, tmp_path)

    assert facts.degraded_modules == (".",)
    assert facts.analysed_modules == ("sub",)
    assert set(facts.call_sites) == {("sub/s.go", 3, 1, "Helper")}
    assert [text for level, text in messages if level == "WARNING"] == [
        ls.GO_FRONTEND_RUN_NOT_UTF8,
        ls.GO_FRONTEND_ANCHOR_DEGRADED.format(anchor=repo),
    ]


# What the run does with the record: the graph a run without a module's
# facts leaves, and the next run's. One module, `.`; its helper's run is
# killed (SIGKILL, as the kernel's OOM killer ended it on a loaded machine,
# where a golang/tools sync relabelled 654 of gopls' IMPLEMENTS and
# OVERRIDES edges heuristic) while `killed` exists, and otherwise answers
# what go/types proves: T implements I.
_SOURCES = {
    "go.mod": "module example.com/m\n\ngo 1.22\n",
    "p/i.go": "package p\n\ntype I interface {\n\tM() int\n}\n",
    "p/t.go": (
        "package p\n\ntype T struct{ n int }\n\nfunc (t *T) M() int { return t.n }\n"
    ),
    "q/q.go": "package q\n\nfunc Q() int { return 1 }\n",
}
_GO_FILES = ("p/i.go", "p/t.go", "q/q.go")
# Each declaration by its file, line and the byte column of its name.
_T = {"file": "p/t.go", "line": 3, "col": 5}
_I = {"file": "p/i.go", "line": 3, "col": 5}
_PROVEN = json.dumps(
    {
        "calls": [],
        "externals": [],
        "implements": [
            {
                **_T,
                "name": "T",
                "ifile": _I["file"],
                "iline": _I["line"],
                "icol": _I["col"],
                "iname": "I",
            }
        ],
        "checked": list(_GO_FILES),
        "compared": [_I, _T],
    }
)


def _killable_helper(fake_go: FakeGo) -> Path:
    """The helper answers `_PROVEN`, or is killed while the returned file
    exists."""
    folder = fake_go.folder
    (folder / "proven.json").write_text(_PROVEN, encoding=cs.ENCODING_UTF8)
    killed = folder / "killed"
    fake_go.set(
        helper=f'if [ -e "{killed}" ]; then kill -9 $$; fi\ncat "{folder}/proven.json"\n'
    )
    return killed


def _implements_lines(synced: Synced) -> list[str]:
    return [line for line in synced.graph if "\tIMPLEMENTS\t" in line]


_PROVEN_LINE = 'E\tIMPLEMENTS\tClass\t"demo.p.t.T"\tInterface\t"demo.p.i.I"\t{}'
_GUESSED_LINE = (
    'E\tIMPLEMENTS\tClass\t"demo.p.t.T"\tInterface\t"demo.p.i.I"'
    '\t{"resolution":"heuristic"}'
)


class _Degraded(NamedTuple):
    """A run whose type check was killed, on a graph indexed under `spec`:
    its updater's records, what it warned, and the fresh index's graph of
    the repository it left."""

    synced: Synced
    warned: list[str]
    fresh: Synced


@contextmanager
def _while_present(path: Path) -> Generator[None]:
    """`path` there meanwhile."""
    path.touch()
    try:
        yield
    finally:
        path.unlink()


# The file each sync or re-ingest edits, beside the pair.
_EDITED = "q/q.go"


def _checker_off(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    spec: str,
    off_in: str,
    off: Callable[[], AbstractContextManager[None]],
    sources: Mapping[str, str] = _SOURCES,
) -> _Degraded:
    """The repository of `sources` indexed under `spec` with the type
    checker, which `off` keeps from answering for the fresh index (`off_in`
    "index"), or, after an edit beside the pair, for a sync ("sync") or a
    re-ingest of the edited file ("reingest"); and a fresh index of the
    repository it left, the type checker back."""
    monkeypatch.setattr(settings, "GO_FRONTEND", cs.GoFrontend.GOTYPES)
    repo = tmp_path / "repo"
    for rel, text in sources.items():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(text, encoding=cs.ENCODING_UTF8)
    scratch = tmp_path / "synced"
    if off_in == "index":
        made: list[Synced] = []
        with off():
            warned = _warnings(lambda: made.append(Synced(repo, scratch, spec)))
        (synced,) = made
    else:
        synced = Synced(repo, scratch, spec)
        (repo / _EDITED).write_text(
            sources[_EDITED] + "\nfunc R() int { return 2 }\n",
            encoding=cs.ENCODING_UTF8,
        )
        run = synced.run if off_in == "sync" else lambda: synced.reingest([_EDITED], [])
        with off():
            warned = _warnings(run)
    fresh = Synced(repo, tmp_path / "fresh", spec)
    return _Degraded(synced, warned, fresh)


def _degraded(
    tmp_path: Path,
    fake_go: FakeGo,
    monkeypatch: pytest.MonkeyPatch,
    spec: str,
    killed_in: str,
) -> _Degraded:
    """The repository indexed under `spec` with the type checker, its
    helper killed in the fresh index (`killed_in` "index"), or after an
    edit beside the pair in a sync ("sync") or a re-ingest of the edited
    file ("reingest")."""
    killed = _killable_helper(fake_go)
    return _checker_off(
        tmp_path, monkeypatch, spec, killed_in, lambda: _while_present(killed)
    )


def _hashes(synced: Synced) -> dict[str, str]:
    """The hash cache the run published."""
    cache = synced.scratch / "state" / cs.HASH_CACHE_FILENAME
    return json.loads(cache.read_text(encoding=cs.ENCODING_UTF8))


def _summary(monkeypatch: pytest.MonkeyPatch, modules: tuple[str, ...]) -> list[str]:
    """What the sync summary prints of `modules`."""
    printed: list[str] = []
    with monkeypatch.context() as patch:
        patch.setattr(
            cli.app_context.console, "print", lambda *a, **k: printed.append(str(a[0]))
        )
        cli._report_go_types_degraded(modules)
    return printed


_SPECS = pytest.mark.parametrize("spec", ["go=python", "go=rust"])
_KILLED_IN = pytest.mark.parametrize("killed_in", ["index", "sync", "reingest"])


class TestAModuleWhoseTypeCheckDidNotFinish:
    """A run whose type check of a module did not finish (a timeout, a
    crash, a helper the kernel killed) links the module by name and arity
    alone: T's IMPLEMENTS and OVERRIDES carry the heuristic label. That run
    warns, names the module in its report and marks the module's files in
    the hash cache, so the next run reads them again with the type checker
    and leaves what a fresh index does. Unmarked, the next run was already
    in sync, or left those files alone, and a pair the type checker proved
    again only added to the edge the guess wrote, which kept its label: the
    graph stayed so until an edit touched each file."""

    @_SPECS
    @_KILLED_IN
    def test_the_next_run_leaves_what_a_fresh_index_does(
        self,
        tmp_path: Path,
        fake_go: FakeGo,
        monkeypatch: pytest.MonkeyPatch,
        spec: str,
        killed_in: str,
    ) -> None:
        degraded = _degraded(tmp_path, fake_go, monkeypatch, spec, killed_in)
        assert _implements_lines(degraded.fresh) == [_PROVEN_LINE]
        assert _implements_lines(degraded.synced) == [_GUESSED_LINE]

        degraded.synced.run()

        _assert_same(
            degraded.fresh.graph, degraded.synced.graph, "graph against a fresh index"
        )

    @_SPECS
    @_KILLED_IN
    def test_is_warned_of_marked_and_reported(
        self,
        tmp_path: Path,
        fake_go: FakeGo,
        monkeypatch: pytest.MonkeyPatch,
        spec: str,
        killed_in: str,
    ) -> None:
        degraded = _degraded(tmp_path, fake_go, monkeypatch, spec, killed_in)

        hashes = _hashes(degraded.synced)
        assert {rel: hashes[rel] for rel in _GO_FILES} == dict.fromkeys(
            _GO_FILES, cs.HASH_CACHE_UNREADABLE
        )
        assert degraded.synced.held is not None
        assert degraded.synced.held.go_types_degraded == (".",)
        expected = ls.GO_FRONTEND_DEGRADED_RETRY.format(modules=".", count=3)
        assert any(expected in line for line in degraded.warned), degraded.warned
        degraded.synced.run()
        assert not degraded.synced.held.go_types_degraded

    def test_the_sync_summary_names_the_modules(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        assert _summary(monkeypatch, ()) == []
        printed = _summary(monkeypatch, (".", "gopls"))

        assert len(printed) == 1
        assert (
            cs.CLI_MSG_GO_TYPES_DEGRADED.format(count=2, modules="., gopls")
            in printed[0]
        )


# The type checker off for the whole run, not one module: the helper's
# build ran out of time, or the wait for its build lock did, which another
# cgr holds while it builds the helper (five minutes each by default, on a
# loaded machine). Neither is remembered, so the next run builds the
# helper again; every module the run linked by name has to be read again
# by it, as a module whose own run ran out is. Two modules, so the record
# names each: the repository's own and `sub`.
_TWO_MODULES = {
    **_SOURCES,
    "sub/go.mod": "module example.com/sub\n\ngo 1.22\n",
    "sub/s.go": "package sub\n\nfunc S() int { return 1 }\n",
}
_TWO_MODULES_GO_FILES = (*_GO_FILES, "sub/s.go")
_SUB_ANSWER = json.dumps({"calls": [], "checked": ["s.go"]})
# The files in the fake's folder that make its build of the helper hang,
# or fail, while they exist.
_HANG = "hang"
_FAIL = "fail"
# A Go just below the helper's floor.
_OLD_GO = "go1.27.1"


def _built_helper(fake_go: FakeGo, version: str = FLOOR) -> None:
    """The fake `go`, at `version`, builds the helper, unless `_HANG`
    exists, when the build never ends, or `_FAIL` does, when it fails. The
    helper answers `_PROVEN` for the repository's own module, and nothing
    for `sub`."""
    folder = fake_go.folder
    (folder / "proven.json").write_text(_PROVEN, encoding=cs.ENCODING_UTF8)
    fake_go.set(
        version=version,
        build=(
            f'if [ -e "$fake/{_HANG}" ]; then exec sleep 60; fi\n'
            f'if [ -e "$fake/{_FAIL}" ]; then {BUILD_FAILS}fi\n{BUILD_OK}'
        ),
        helper=(
            f"case \"$1\" in\n*/sub) echo '{_SUB_ANSWER}' ;;\n"
            f'*) cat "{folder}/proven.json" ;;\nesac\n'
        ),
    )


def _quick(
    patch: pytest.MonkeyPatch,
    constants: Mapping[str, float],
    limits: dict[str, float | int],
) -> None:
    """Python's driver given `constants`, and the engine's `limits`, the
    same short wait on either side, until `patch` is undone."""
    for name, value in constants.items():
        patch.setattr(frontend, name, value)
    patch.setattr(
        go_adapter,
        "engine_go_facts",
        lambda repo, ignored: engine_go_facts(repo, ignored, limits=limits),
    )


@contextmanager
def _build_runs_out(fake_go: FakeGo) -> Generator[None]:
    """No helper in the cache, and a build of it that never ends, given a
    second."""
    with pytest.MonkeyPatch.context() as patch:
        _quick(patch, {"_BUILD_TIMEOUT": 1}, {"build_timeout": 1})
        shutil.rmtree(frontend._cache_dir(), ignore_errors=True)
        with _while_present(fake_go.folder / _HANG):
            yield


@contextmanager
def _lock_wait_runs_out(_fake_go: FakeGo) -> Generator[None]:
    """No helper in the cache, and its build lock held throughout, as a cgr
    building the helper holds it, past three short tries."""
    with pytest.MonkeyPatch.context() as patch:
        _quick(
            patch,
            {"_LOCK_TRIES": 3, "_LOCK_POLL_SECONDS": 0.01},
            {"lock_tries": 3, "lock_poll": 0.01},
        )
        shutil.rmtree(frontend._cache_dir(), ignore_errors=True)
        with _held_lock():
            yield


_RUNS_OUT = {
    "the helper's build": _build_runs_out,
    "the wait for its build lock": _lock_wait_runs_out,
}
_OFF_IN = pytest.mark.parametrize("off_in", ["index", "sync", "reingest"])


class TestATypeCheckThatRanOutOfTimeForTheWholeRun:
    """A run whose helper's build, or whose wait for the build lock, ran
    out of time has no type checker for any module, and links each by name
    and arity alone. Time running out says nothing of the next run's, so
    the run records every module as degraded: it warns, names them in its
    report and marks their files in the hash cache, and the next run reads
    them again with the type checker and leaves what a fresh index does.
    Recorded for none, as it was, the heuristic links stayed until an edit
    touched each file, across the whole repository."""

    @_SPECS
    @_OFF_IN
    @pytest.mark.parametrize("runs_out", sorted(_RUNS_OUT))
    def test_every_module_is_named_marked_and_read_again(
        self,
        tmp_path: Path,
        fake_go: FakeGo,
        monkeypatch: pytest.MonkeyPatch,
        spec: str,
        off_in: str,
        runs_out: str,
    ) -> None:
        _built_helper(fake_go)

        degraded = _checker_off(
            tmp_path,
            monkeypatch,
            spec,
            off_in,
            lambda: _RUNS_OUT[runs_out](fake_go),
            _TWO_MODULES,
        )

        assert _implements_lines(degraded.fresh) == [_PROVEN_LINE]
        assert _implements_lines(degraded.synced) == [_GUESSED_LINE]
        hashes = _hashes(degraded.synced)
        assert {rel: hashes[rel] for rel in _TWO_MODULES_GO_FILES} == dict.fromkeys(
            _TWO_MODULES_GO_FILES, cs.HASH_CACHE_UNREADABLE
        )
        assert degraded.synced.held is not None
        assert degraded.synced.held.go_types_degraded == (".", "sub")
        expected = ls.GO_FRONTEND_DEGRADED_RETRY.format(modules="., sub", count=4)
        assert any(expected in line for line in degraded.warned), degraded.warned
        [printed] = _summary(monkeypatch, degraded.synced.held.go_types_degraded)
        assert cs.CLI_MSG_GO_TYPES_DEGRADED.format(count=2, modules="., sub") in printed

        degraded.synced.run()

        assert not degraded.synced.held.go_types_degraded
        _assert_same(
            degraded.fresh.graph, degraded.synced.graph, "graph against a fresh index"
        )


@contextmanager
def _no_go(_fake_go: FakeGo) -> Generator[None]:
    """No `go` on PATH, the fake's or any other."""
    folders = os.environ["PATH"].split(os.pathsep)
    kept = [
        folder
        for folder in folders
        if shutil.which(cs.GO_TOOLCHAIN_COMMAND, path=folder) is None
    ]
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("PATH", os.pathsep.join(kept))
        yield


@contextmanager
def _old_go(fake_go: FakeGo) -> Generator[None]:
    """A `go` below the helper's floor."""
    _built_helper(fake_go, version=_OLD_GO)
    try:
        yield
    finally:
        _built_helper(fake_go)


@contextmanager
def _failed_build(fake_go: FakeGo) -> Generator[None]:
    """No helper in the cache, and a build of it that fails."""
    shutil.rmtree(frontend._cache_dir(), ignore_errors=True)
    with _while_present(fake_go.folder / _FAIL):
        yield


@contextmanager
def _unusable_lock(_fake_go: FakeGo) -> Generator[None]:
    """A file where the helper's cache must be, so its build lock cannot be
    made."""
    cache = frontend._cache_dir()
    shutil.rmtree(cache, ignore_errors=True)
    with _while_present(cache):
        yield


class _Configuration(NamedTuple):
    """A state that keeps the type checker off for a whole run, and the
    warning the run gives of it."""

    off: Callable[[FakeGo], AbstractContextManager[None]]
    warning: str


def _opening(template: str) -> str:
    return template.split("{", 1)[0]


_CONFIGURATIONS = {
    "no go toolchain": _Configuration(
        _no_go,
        "Go frontend enabled but the go toolchain is unavailable; using tree-sitter",
    ),
    "a go below the floor": _Configuration(
        _old_go,
        ls.GO_FRONTEND_TOOLCHAIN_TOO_OLD.format(
            required=FLOOR.removeprefix("go"), found=_OLD_GO.removeprefix("go")
        ),
    ),
    "a failed build": _Configuration(
        _failed_build, _opening(ls.GO_FRONTEND_BUILD_FAILED)
    ),
    "a lock that cannot be made": _Configuration(
        _unusable_lock, _opening(ls.FRONTEND_BUILD_LOCK_UNUSABLE)
    ),
}


class TestATypeCheckOffForAReasonTheNextRunMeetsAgain:
    """A missing toolchain, a Go below the helper's floor, a build that
    failed (remembered for an hour) and a cache whose build lock cannot be
    made each keep the type checker off for every run until the user
    changes something. Marking every Go file for each of those runs would
    re-read the whole repository's Go on every sync and change nothing, so
    the run warns as it did and marks none, and the next run is in sync.
    The toolchain the parser fingerprint holds (`GO_VERSION`) is what reads
    everything again once one is installed or upgraded; a build or a lock
    that starts working leaves it alone, and the record of the modules owed
    a type check has the first run that checks them read them again
    (`TestATypeCheckStillOwedOutlivesTheRun`)."""

    @_SPECS
    @pytest.mark.parametrize("configuration", sorted(_CONFIGURATIONS))
    def test_no_file_is_marked(
        self,
        tmp_path: Path,
        fake_go: FakeGo,
        monkeypatch: pytest.MonkeyPatch,
        spec: str,
        configuration: str,
    ) -> None:
        _built_helper(fake_go)
        off, warning = _CONFIGURATIONS[configuration]

        degraded = _checker_off(
            tmp_path, monkeypatch, spec, "sync", lambda: off(fake_go), _TWO_MODULES
        )

        assert any(warning in line for line in degraded.warned), degraded.warned
        assert _implements_lines(degraded.synced) == [_GUESSED_LINE]
        assert cs.HASH_CACHE_UNREADABLE not in _hashes(degraded.synced).values()
        assert degraded.synced.held is not None
        assert degraded.synced.held.go_types_degraded == ()
        retry = _opening(ls.GO_FRONTEND_DEGRADED_RETRY)
        assert not any(retry in line for line in degraded.warned), degraded.warned


# What outlives a run: the Go modules still owed a type check, kept in the
# state folder beside the hash cache until a run checks each one. The marks
# in the cache serve the next run alone. A run that could not check a module
# (its build lock refused, its build failed and remembered for an hour) read
# the marked files, linked them by name again and published fresh hashes in
# their place; a sync or re-ingest whose cache failed to publish never left
# them. Either way the next healthy sync left the name-matched links alone.


def _owed_state(synced: Synced) -> Path:
    """Where the runs of `synced` keep the Go modules owed a type check."""
    return synced.scratch / "state" / cs.GO_TYPES_OWED_STATE


def _publish_refused(cache_path: Path) -> tuple[int, str]:
    """The hash cache's publish failing, as on a full disk."""
    raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC), str(cache_path))


@contextmanager
def _killed_and_unpublished(killed: Path) -> Generator[None]:
    """The helper killed, and the hash cache's publish failing."""
    with pytest.MonkeyPatch.context() as patch, _while_present(killed):
        patch.setattr(graph_updater_module, "_open_exclusive_temp", _publish_refused)
        yield


@contextmanager
def _unread_and_unpublished(*rels: str) -> Generator[None]:
    """The files at `rels` out of reach when the run reads them, and the
    hash cache's publish failing."""
    real = graph_updater_module._hash_file_with_bytes

    def hashed(filepath: Path) -> tuple[str, bytes] | None:
        unread = any(filepath.as_posix().endswith(f"/{rel}") for rel in rels)
        return None if unread else real(filepath)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(graph_updater_module, "_hash_file_with_bytes", hashed)
        patch.setattr(graph_updater_module, "_open_exclusive_temp", _publish_refused)
        yield


def _hour_passes() -> None:
    """The hour a failed build of the helper is remembered for passes: the
    helper's cache goes, and the failure it records with it."""
    shutil.rmtree(frontend._cache_dir(), ignore_errors=True)


@contextmanager
def _tree_sitter_only(_fake_go: FakeGo) -> Generator[None]:
    """The Go frontend set to tree-sitter: no type check is asked for."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(settings, "GO_FRONTEND", cs.GoFrontend.TREESITTER)
        yield


_CARRIERS = pytest.mark.parametrize(
    "carrier", ["a failed build", "a lock that cannot be made"]
)
_TURNED_OFF = {
    "the go frontend set to tree-sitter": _tree_sitter_only,
    "no go toolchain": _no_go,
}


def _assert_in_sync_next(synced: Synced) -> None:
    """The next sync of `synced`, nothing changed, finds the graph in sync."""
    synced.run()
    assert synced.held is not None
    assert synced.held.skipped_because_in_sync


class TestATypeCheckStillOwedOutlivesTheRun:
    """A module the type checker did not cover keeps its debt, in the state
    folder, until a run checks it and reads its files again, however many
    runs come between that cannot."""

    @_SPECS
    @_CARRIERS
    @pytest.mark.parametrize("runs_out", sorted(_RUNS_OUT))
    def test_a_run_that_cannot_check_them_carries_the_retry(
        self,
        tmp_path: Path,
        fake_go: FakeGo,
        monkeypatch: pytest.MonkeyPatch,
        spec: str,
        carrier: str,
        runs_out: str,
    ) -> None:
        _built_helper(fake_go)
        degraded = _checker_off(
            tmp_path,
            monkeypatch,
            spec,
            "sync",
            lambda: _RUNS_OUT[runs_out](fake_go),
            _TWO_MODULES,
        )
        off, warning = _CONFIGURATIONS[carrier]
        with off(fake_go):
            warned = _warnings(degraded.synced.run)
        assert any(warning in line for line in warned), warned
        assert _implements_lines(degraded.synced) == [_GUESSED_LINE]
        _hour_passes()

        degraded.synced.run()

        _assert_same(
            degraded.fresh.graph, degraded.synced.graph, "graph against a fresh index"
        )
        _assert_in_sync_next(degraded.synced)

    @_SPECS
    @pytest.mark.parametrize("off_in", ["sync", "reingest"])
    def test_a_retry_outlives_a_hash_cache_that_was_not_published(
        self,
        tmp_path: Path,
        fake_go: FakeGo,
        monkeypatch: pytest.MonkeyPatch,
        spec: str,
        off_in: str,
    ) -> None:
        killed = _killable_helper(fake_go)
        degraded = _checker_off(
            tmp_path,
            monkeypatch,
            spec,
            off_in,
            lambda: _killed_and_unpublished(killed),
        )
        assert _implements_lines(degraded.synced) == [_GUESSED_LINE]
        assert cs.HASH_CACHE_UNREADABLE not in _hashes(degraded.synced).values()

        degraded.synced.run()

        _assert_same(
            degraded.fresh.graph, degraded.synced.graph, "graph against a fresh index"
        )
        _assert_in_sync_next(degraded.synced)

    @_SPECS
    @_CARRIERS
    def test_a_build_that_starts_working_reads_them_again(
        self,
        tmp_path: Path,
        fake_go: FakeGo,
        monkeypatch: pytest.MonkeyPatch,
        spec: str,
        carrier: str,
    ) -> None:
        """A build that failed, or a lock that could not be made, holds for
        the runs after it, so its run marks nothing (the class above). Once
        the build works, nothing in the parser fingerprint has changed, and
        the first run that checks the modules reads them again; a sync with
        nothing to read stays in sync meanwhile, spending no run on it."""
        _built_helper(fake_go)
        off, _warning = _CONFIGURATIONS[carrier]
        degraded = _checker_off(
            tmp_path, monkeypatch, spec, "sync", lambda: off(fake_go), _TWO_MODULES
        )
        assert _implements_lines(degraded.synced) == [_GUESSED_LINE]
        _hour_passes()
        _assert_in_sync_next(degraded.synced)
        repo = degraded.synced.repo
        (repo / _EDITED).write_text(
            _TWO_MODULES[_EDITED] + "\nfunc U() int { return 3 }\n",
            encoding=cs.ENCODING_UTF8,
        )

        degraded.synced.run()

        fresh = Synced(repo, tmp_path / "fresh-after", spec)
        assert _implements_lines(fresh) == [_PROVEN_LINE]
        _assert_same(fresh.graph, degraded.synced.graph, "graph against a fresh index")

    @_SPECS
    @_CARRIERS
    def test_a_file_the_check_could_not_read_again_keeps_it_owed(
        self,
        tmp_path: Path,
        fake_go: FakeGo,
        monkeypatch: pytest.MonkeyPatch,
        spec: str,
        carrier: str,
    ) -> None:
        """A run that checks a module owed a check, but cannot read its
        files again (here the pair's two), marks them only in a cache that
        may not publish; the module stays owed, a retry now, so the next
        sync reads them again whatever the cache holds."""
        _built_helper(fake_go)
        off, _warning = _CONFIGURATIONS[carrier]
        degraded = _checker_off(
            tmp_path, monkeypatch, spec, "sync", lambda: off(fake_go), _TWO_MODULES
        )
        assert _implements_lines(degraded.synced) == [_GUESSED_LINE]
        _hour_passes()
        repo = degraded.synced.repo
        (repo / _EDITED).write_text(
            _TWO_MODULES[_EDITED] + "\nfunc U() int { return 3 }\n",
            encoding=cs.ENCODING_UTF8,
        )
        with _unread_and_unpublished(_I["file"], _T["file"]):
            degraded.synced.run()

        degraded.synced.run()

        fresh = Synced(repo, tmp_path / "fresh-after", spec)
        assert _implements_lines(fresh) == [_PROVEN_LINE]
        _assert_same(fresh.graph, degraded.synced.graph, "graph against a fresh index")
        _assert_in_sync_next(degraded.synced)

    @_SPECS
    def test_a_run_that_checks_them_clears_the_record(
        self,
        tmp_path: Path,
        fake_go: FakeGo,
        monkeypatch: pytest.MonkeyPatch,
        spec: str,
    ) -> None:
        _built_helper(fake_go)
        degraded = _checker_off(
            tmp_path,
            monkeypatch,
            spec,
            "index",
            lambda: _build_runs_out(fake_go),
            _TWO_MODULES,
        )
        state = _owed_state(degraded.synced)
        assert json.loads(state.read_text(encoding=cs.ENCODING_UTF8)) == {
            cs.GoTypesOwedKey.VERSION: cs.GO_TYPES_OWED_VERSION,
            cs.GoTypesOwedKey.RETRY: [".", "sub"],
            cs.GoTypesOwedKey.UNCHECKED: [],
        }

        degraded.synced.run()

        _assert_same(
            degraded.fresh.graph, degraded.synced.graph, "graph against a fresh index"
        )
        assert not state.exists()
        _assert_in_sync_next(degraded.synced)

    @_SPECS
    @pytest.mark.parametrize(
        "record",
        [
            pytest.param("{not json", id="not-json"),
            pytest.param(
                '{"version": 99, "retry": ["."], "unchecked": []}',
                id="unknown-version",
            ),
        ],
    )
    def test_an_unreadable_record_is_warned_of_and_owes_nothing(
        self,
        tmp_path: Path,
        fake_go: FakeGo,
        monkeypatch: pytest.MonkeyPatch,
        spec: str,
        record: str,
    ) -> None:
        """Read as owing nothing, with a warning; the marks the hash cache
        holds still have the next run read the modules again, and the run
        writes the record afresh."""
        _built_helper(fake_go)
        degraded = _checker_off(
            tmp_path,
            monkeypatch,
            spec,
            "index",
            lambda: _build_runs_out(fake_go),
            _TWO_MODULES,
        )
        state = _owed_state(degraded.synced)
        state.write_text(record, encoding=cs.ENCODING_UTF8)

        warned = _warnings(degraded.synced.run)

        unreadable = _opening(ls.GO_TYPES_OWED_UNREADABLE)
        assert any(unreadable in line for line in warned), warned
        _assert_same(
            degraded.fresh.graph, degraded.synced.graph, "graph against a fresh index"
        )
        assert not state.exists()
        _assert_in_sync_next(degraded.synced)

    @_SPECS
    def test_a_missing_record_owes_nothing_and_is_not_warned_of(
        self,
        tmp_path: Path,
        fake_go: FakeGo,
        monkeypatch: pytest.MonkeyPatch,
        spec: str,
    ) -> None:
        _built_helper(fake_go)
        degraded = _checker_off(
            tmp_path,
            monkeypatch,
            spec,
            "index",
            lambda: _build_runs_out(fake_go),
            _TWO_MODULES,
        )
        _owed_state(degraded.synced).unlink()

        warned = _warnings(degraded.synced.run)

        unreadable = _opening(ls.GO_TYPES_OWED_UNREADABLE)
        assert not any(unreadable in line for line in warned), warned
        _assert_same(
            degraded.fresh.graph, degraded.synced.graph, "graph against a fresh index"
        )
        _assert_in_sync_next(degraded.synced)

    @_SPECS
    @pytest.mark.parametrize("turned_off", sorted(_TURNED_OFF))
    def test_a_type_checker_turned_off_settles_the_record(
        self,
        tmp_path: Path,
        fake_go: FakeGo,
        monkeypatch: pytest.MonkeyPatch,
        spec: str,
        turned_off: str,
    ) -> None:
        """With the type checker off by setting, or for want of a toolchain,
        no run can pay the debt, and keeping it would cost every sync the
        in-sync check. Turning the checker back on changes the parser
        fingerprint, which reads every file again."""
        _built_helper(fake_go)
        degraded = _checker_off(
            tmp_path,
            monkeypatch,
            spec,
            "index",
            lambda: _build_runs_out(fake_go),
            _TWO_MODULES,
        )
        state = _owed_state(degraded.synced)
        assert state.is_file()
        off = _TURNED_OFF[turned_off]
        with off(fake_go):
            degraded.synced.run()
            assert not state.exists()
            _assert_in_sync_next(degraded.synced)

        degraded.synced.run()

        _assert_same(
            degraded.fresh.graph, degraded.synced.graph, "graph against a fresh index"
        )


# The nested module's own run of the helper hangs while this file exists in
# the fake's folder; the repository's own module answers as ever.
_HANG_SUB = "hang-sub"
# Where the nested module goes when it is moved away.
_MOVED_SUB = "lib"


def _nested_module_hangs(fake_go: FakeGo) -> None:
    """The helper answers `_PROVEN` for the repository's own module and
    nothing for `sub`, or for `sub` moved to `_MOVED_SUB`, whose run never
    ends while `_HANG_SUB` exists."""
    folder = fake_go.folder
    (folder / "proven.json").write_text(_PROVEN, encoding=cs.ENCODING_UTF8)
    fake_go.set(
        helper=(
            f'case "$1" in\n*/sub|*/{_MOVED_SUB})\n'
            f'  if [ -e "{folder}/{_HANG_SUB}" ]; then exec sleep 60; fi\n'
            f"  echo '{_SUB_ANSWER}' ;;\n"
            f'*) cat "{folder}/proven.json" ;;\nesac\n'
        )
    )


@contextmanager
def _nested_module_runs_out(fake_go: FakeGo) -> Generator[None]:
    """The nested module's run of the helper out of time, given a second."""
    with pytest.MonkeyPatch.context() as patch:
        _quick(patch, {"_RUN_TIMEOUT": 1}, {"run_timeout": 1})
        with _while_present(fake_go.folder / _HANG_SUB):
            yield


def _nested_module_gone(repo: Path, how: str) -> None:
    sub = repo / "sub"
    match how:
        case "deleted":
            shutil.rmtree(sub)
        case "moved away":
            sub.rename(repo / _MOVED_SUB)
        case _:
            (sub / "go.mod").unlink()


def _owed_retry(synced: Synced) -> list[str]:
    record = json.loads(_owed_state(synced).read_text(encoding=cs.ENCODING_UTF8))
    return record[cs.GoTypesOwedKey.RETRY]


class TestADebtOfAModuleThatIsGone:
    """A nested module deleted, moved away or folded into its parent after
    its type check did not finish is never checked again under its old
    root, so its retry, kept, refused every later sync the in-sync check.
    A run whose type check ran settles it, or passes it to the modules that
    now hold its Go files; a module still there stays owed."""

    @_SPECS
    @pytest.mark.parametrize("gone", ["deleted", "moved away", "its go.mod removed"])
    def test_a_healthy_sync_settles_it(
        self,
        tmp_path: Path,
        fake_go: FakeGo,
        monkeypatch: pytest.MonkeyPatch,
        spec: str,
        gone: str,
    ) -> None:
        _nested_module_hangs(fake_go)
        degraded = _checker_off(
            tmp_path,
            monkeypatch,
            spec,
            "index",
            lambda: _nested_module_runs_out(fake_go),
            _TWO_MODULES,
        )
        assert _owed_retry(degraded.synced) == ["sub"]
        repo = degraded.synced.repo
        _nested_module_gone(repo, gone)

        degraded.synced.run()

        _assert_in_sync_next(degraded.synced)
        assert not _owed_state(degraded.synced).exists()
        fresh = Synced(repo, tmp_path / "fresh-after", spec)
        assert _implements_lines(fresh) == [_PROVEN_LINE]
        _assert_same(fresh.graph, degraded.synced.graph, "graph against a fresh index")

    @_SPECS
    def test_a_module_degraded_again_stays_owed(
        self,
        tmp_path: Path,
        fake_go: FakeGo,
        monkeypatch: pytest.MonkeyPatch,
        spec: str,
    ) -> None:
        _nested_module_hangs(fake_go)
        degraded = _checker_off(
            tmp_path,
            monkeypatch,
            spec,
            "index",
            lambda: _nested_module_runs_out(fake_go),
            _TWO_MODULES,
        )
        with _nested_module_runs_out(fake_go):
            degraded.synced.run()
        assert _owed_retry(degraded.synced) == ["sub"]

        degraded.synced.run()

        _assert_same(
            degraded.fresh.graph, degraded.synced.graph, "graph against a fresh index"
        )
        _assert_in_sync_next(degraded.synced)

    @_SPECS
    def test_a_reingest_leaves_it_to_the_next_sync(
        self,
        tmp_path: Path,
        fake_go: FakeGo,
        monkeypatch: pytest.MonkeyPatch,
        spec: str,
    ) -> None:
        """A re-ingest only adds to the record: it reads the files it is
        given, not the repository, so the sync after it settles the debt."""
        _nested_module_hangs(fake_go)
        degraded = _checker_off(
            tmp_path,
            monkeypatch,
            spec,
            "index",
            lambda: _nested_module_runs_out(fake_go),
            _TWO_MODULES,
        )
        repo = degraded.synced.repo
        _nested_module_gone(repo, "deleted")
        (repo / _EDITED).write_text(
            _TWO_MODULES[_EDITED] + "\nfunc U() int { return 3 }\n",
            encoding=cs.ENCODING_UTF8,
        )
        degraded.synced.reingest([_EDITED], ["sub/s.go", "sub/go.mod"])
        assert _owed_retry(degraded.synced) == ["sub"]

        degraded.synced.run()

        _assert_in_sync_next(degraded.synced)
        assert not _owed_state(degraded.synced).exists()
        fresh = Synced(repo, tmp_path / "fresh-after", spec)
        _assert_same(fresh.graph, degraded.synced.graph, "graph against a fresh index")


# The pair lives in the nested module, whose type check is the one that does
# not finish; the repository's own module checks nothing of note.
_NESTED_PAIR = {
    "go.mod": "module example.com/m\n\ngo 1.22\n",
    "q/q.go": _SOURCES["q/q.go"],
    "sub/go.mod": "module example.com/sub\n\ngo 1.22\n",
    "sub/p/i.go": _SOURCES["p/i.go"],
    "sub/p/t.go": _SOURCES["p/t.go"],
}
_ROOT_ANSWER = json.dumps({"calls": [], "checked": ["q/q.go"]})


def _nested_pair_checked(fake_go: FakeGo) -> None:
    """The fake `go` builds the helper, unless `_FAIL` exists. The helper
    answers `_PROVEN` for `sub`, whose run never ends while `_HANG_SUB`
    exists, and `_ROOT_ANSWER` for the repository's own module."""
    folder = fake_go.folder
    (folder / "proven.json").write_text(_PROVEN, encoding=cs.ENCODING_UTF8)
    fake_go.set(
        build=f'if [ -e "$fake/{_FAIL}" ]; then {BUILD_FAILS}fi\n{BUILD_OK}',
        helper=(
            'case "$1" in\n*/sub)\n'
            f'  if [ -e "{folder}/{_HANG_SUB}" ]; then exec sleep 60; fi\n'
            f'  cat "{folder}/proven.json" ;;\n'
            f"*) echo '{_ROOT_ANSWER}' ;;\nesac\n"
        ),
    )


@contextmanager
def _go_mod_unreadable(folder: str) -> Generator[None]:
    """The `go.mod` in `folder` still there, but every read of its text
    refused, as with its permission taken away."""
    real = Path.read_text
    name = f"/{folder}/{cs.DEP_FILE_GOMOD}"

    def read_text(
        self: Path, encoding: str | None = None, errors: str | None = None
    ) -> str:
        if self.as_posix().endswith(name):
            raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(self))
        return real(self, encoding, errors)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Path, "read_text", read_text)
        yield


def _heuristic(synced: Synced) -> list[str]:
    return [line for line in _implements_lines(synced) if "heuristic" in line]


class TestAModuleTheDiscoveryCannotRead:
    """A `go.mod` the module discovery cannot read leaves its module out of
    the type checker's run, which is no proof the module is gone: its files
    are still its own, and so is the debt a check that did not finish left
    it. Read as gone, the debt was settled, and the next healthy sync left
    the module's name-matched links alone."""

    @_SPECS
    @_CARRIERS
    def test_its_retry_is_kept_until_a_run_checks_it(
        self,
        tmp_path: Path,
        fake_go: FakeGo,
        monkeypatch: pytest.MonkeyPatch,
        spec: str,
        carrier: str,
    ) -> None:
        _nested_pair_checked(fake_go)
        degraded = _checker_off(
            tmp_path,
            monkeypatch,
            spec,
            "index",
            lambda: _nested_module_runs_out(fake_go),
            _NESTED_PAIR,
        )
        assert _owed_retry(degraded.synced) == ["sub"]
        assert _heuristic(degraded.synced)
        assert _implements_lines(degraded.fresh)
        assert not _heuristic(degraded.fresh)
        off, _warning = _CONFIGURATIONS[carrier]
        with off(fake_go), _go_mod_unreadable("sub"):
            degraded.synced.run()
        _hour_passes()

        degraded.synced.run()

        _assert_same(
            degraded.fresh.graph, degraded.synced.graph, "graph against a fresh index"
        )
        _assert_in_sync_next(degraded.synced)
        assert not _owed_state(degraded.synced).exists()

    @_SPECS
    @pytest.mark.parametrize("off_in", ["sync", "reingest"])
    def test_unchecked_modules_are_marked_when_the_owed_record_cannot_save(
        self,
        tmp_path: Path,
        fake_go: FakeGo,
        monkeypatch: pytest.MonkeyPatch,
        spec: str,
        off_in: str,
    ) -> None:
        """When the type checker leaves modules unchecked and saving the debt
        record fails, their Go files must be marked for retry in the hash cache
        before it publishes so the next run rereads them even after process exit."""
        from codebase_rag import go_types_owed

        _built_helper(fake_go)

        @contextmanager
        def failed_build_and_unsaved_owed() -> Generator[None]:
            with pytest.MonkeyPatch.context() as patch, _failed_build(fake_go):
                patch.setattr(go_types_owed, "_save", lambda _path, _owed: False)
                yield

        degraded = _checker_off(
            tmp_path,
            monkeypatch,
            spec,
            off_in,
            failed_build_and_unsaved_owed,
            _TWO_MODULES,
        )
        assert _implements_lines(degraded.synced) == [_GUESSED_LINE]
        assert not _owed_state(degraded.synced).exists()
        hashes = _hashes(degraded.synced)
        assert {rel: hashes[rel] for rel in _TWO_MODULES_GO_FILES} == dict.fromkeys(
            _TWO_MODULES_GO_FILES, cs.HASH_CACHE_UNREADABLE
        )

        _hour_passes()
        degraded.synced.run()

        fresh = Synced(degraded.synced.repo, tmp_path / "fresh-after", spec)
        assert _implements_lines(fresh) == [_PROVEN_LINE]
        _assert_same(fresh.graph, degraded.synced.graph, "graph against a fresh index")
        _assert_in_sync_next(degraded.synced)

    @_SPECS
    def test_an_unreadable_only_go_mod_keeps_the_retry_until_readable(
        self,
        tmp_path: Path,
        fake_go: FakeGo,
        monkeypatch: pytest.MonkeyPatch,
        spec: str,
    ) -> None:
        """When the repository's only go.mod cannot be read during discovery,
        the Go frontend returns no facts, yet the checker is still enabled and
        the manifest still exists: the owed retry must survive until readable."""
        _built_helper(fake_go)
        degraded = _checker_off(
            tmp_path,
            monkeypatch,
            spec,
            "index",
            lambda: _build_runs_out(fake_go),
            _SOURCES,
        )
        assert _owed_retry(degraded.synced) == ["."]
        assert _heuristic(degraded.synced)
        sole_mod = degraded.synced.repo / cs.DEP_FILE_GOMOD
        real = Path.read_text

        def read_text(
            self: Path, encoding: str | None = None, errors: str | None = None
        ) -> str:
            if self == sole_mod:
                raise PermissionError(
                    errno.EACCES, os.strerror(errno.EACCES), str(self)
                )
            return real(self, encoding, errors)

        with monkeypatch.context() as patch:
            patch.setattr(Path, "read_text", read_text)
            degraded.synced.run()

        assert _owed_retry(degraded.synced) == ["."]

        degraded.synced.run()

        _assert_same(
            degraded.fresh.graph, degraded.synced.graph, "graph against a fresh index"
        )
        _assert_in_sync_next(degraded.synced)
        assert not _owed_state(degraded.synced).exists()


# The pair two modules down, in `mid/sub`, inside `mid`. Once `mid/sub`'s
# go.mod goes, its files are `mid`'s, whose helper run then answers the pair.
_DEEP_PAIR = {
    "go.mod": "module example.com/m\n\ngo 1.22\n",
    "q/q.go": _SOURCES["q/q.go"],
    "mid/go.mod": "module example.com/mid\n\ngo 1.22\n",
    "mid/sub/go.mod": "module example.com/sub\n\ngo 1.22\n",
    "mid/sub/p/i.go": _SOURCES["p/i.go"],
    "mid/sub/p/t.go": _SOURCES["p/t.go"],
}
_T_IN_MID = {**_T, "file": "sub/p/t.go"}
_I_IN_MID = {**_I, "file": "sub/p/i.go"}
_PROVEN_IN_MID = json.dumps(
    {
        "calls": [],
        "externals": [],
        "implements": [
            {
                **_T_IN_MID,
                "name": "T",
                "ifile": _I_IN_MID["file"],
                "iline": _I_IN_MID["line"],
                "icol": _I_IN_MID["col"],
                "iname": "I",
            }
        ],
        "checked": [_I_IN_MID["file"], _T_IN_MID["file"]],
        "compared": [_I_IN_MID, _T_IN_MID],
    }
)
_MID_ANSWER = json.dumps({"calls": [], "checked": []})


def _deep_pair_checked(fake_go: FakeGo) -> None:
    """The helper answers `_PROVEN` for `mid/sub`, whose run never ends
    while `_HANG_SUB` exists; for `mid`, the pair it holds once `mid/sub`
    has no go.mod; and `_ROOT_ANSWER` for the repository's own module."""
    folder = fake_go.folder
    (folder / "proven.json").write_text(_PROVEN, encoding=cs.ENCODING_UTF8)
    (folder / "proven-mid.json").write_text(_PROVEN_IN_MID, encoding=cs.ENCODING_UTF8)
    fake_go.set(
        helper=(
            'case "$1" in\n*/mid/sub)\n'
            f'  if [ -e "{folder}/{_HANG_SUB}" ]; then exec sleep 60; fi\n'
            f'  cat "{folder}/proven.json" ;;\n'
            "*/mid)\n"
            f"  if [ -e \"$1/sub/go.mod\" ]; then echo '{_MID_ANSWER}'; "
            f'else cat "{folder}/proven-mid.json"; fi ;;\n'
            f"*) echo '{_ROOT_ANSWER}' ;;\nesac\n"
        ),
    )


class TestADebtPassedToAModuleTheDiscoveryCannotRead:
    """A module whose go.mod is removed passes its debt to the module that
    now holds its files. That module is owed their check even while the
    discovery cannot read its own go.mod and leaves it out of the type
    checker's run: dropped as an heir, the debt was settled with nothing to
    take its place, and the next healthy sync left the name-matched links
    alone."""

    @_SPECS
    def test_the_holder_owes_it_until_a_run_checks_it(
        self,
        tmp_path: Path,
        fake_go: FakeGo,
        monkeypatch: pytest.MonkeyPatch,
        spec: str,
    ) -> None:
        _deep_pair_checked(fake_go)
        degraded = _checker_off(
            tmp_path,
            monkeypatch,
            spec,
            "index",
            lambda: _nested_module_runs_out(fake_go),
            _DEEP_PAIR,
        )
        assert _owed_retry(degraded.synced) == ["mid/sub"]
        assert _heuristic(degraded.synced)
        repo = degraded.synced.repo
        (repo / "mid" / "sub" / cs.DEP_FILE_GOMOD).unlink()
        with _go_mod_unreadable("mid"):
            degraded.synced.run()

        degraded.synced.run()

        fresh = Synced(repo, tmp_path / "fresh-after", spec)
        assert _implements_lines(fresh)
        assert not _heuristic(fresh)
        _assert_same(fresh.graph, degraded.synced.graph, "graph against a fresh index")
        _assert_in_sync_next(degraded.synced)
        assert not _owed_state(degraded.synced).exists()


def test_with_go_importers_does_not_probe_go_parser_when_folders_empty() -> None:
    from collections.abc import Iterator

    from tree_sitter import Parser

    from codebase_rag.graph_updater import GraphUpdater

    class _FailOnGoLookup(Mapping[cs.SupportedLanguage, Parser]):
        def __getitem__(self, key: cs.SupportedLanguage) -> Parser:
            raise AssertionError(f"unexpected parser lookup for {key}")

        def __iter__(self) -> Iterator[cs.SupportedLanguage]:
            return iter(())

        def __len__(self) -> int:
            return 0

    updater = GraphUpdater.__new__(GraphUpdater)
    updater.parsers = _FailOnGoLookup()
    assert updater._with_go_importers(set(), {}) == set()


@pytest.mark.parametrize("mode", ["gotypes", "auto"])
def test_quiet_sync_explains_only_an_explicit_type_check_failure(
    fake_go: FakeGo, tmp_path: Path, mode: str
) -> None:
    repo = tmp_path / "project"
    repo.mkdir()
    (repo / "go.mod").write_text("module example.com/main\n\ngo 1.22\n")
    (repo / "main.go").write_text("package main\nfunc main() {}\n")
    reason = "go: go.mod requires go >= 1.98.0 (running go 1.27.2; GOTOOLCHAIN=local)"
    fake_go.set(helper=f"echo '{reason}' >&2\nexit 1\n")
    result = run_cli_process(
        "-q",
        "start",
        "--repo-path",
        str(repo),
        "--project-name",
        "project",
        "--update-graph",
        "--no-embeddings",
        "--no-start-stack",
        "--yes",
        env={
            **os.environ,
            "GO_FRONTEND": mode,
            "GRAPH_BACKEND": "sqlite",
            "CGR_HOME": str(tmp_path / "home"),
            "NO_COLOR": "1",
        },
    )
    assert result.returncode == 0, result.stderr
    assert reason not in result.stdout
    assert result.stderr.count(reason) == (1 if mode == "gotypes" else 0)
