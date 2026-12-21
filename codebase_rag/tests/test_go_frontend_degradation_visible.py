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

import json
import os
import sys
from pathlib import Path
from typing import NamedTuple

import pytest

from codebase_rag import cli
from codebase_rag import constants as cs
from codebase_rag import logs as ls
from codebase_rag.config import settings
from codebase_rag.go_type_checker import engine_go_run, go_type_event_text
from codebase_rag.parsers.go_frontend import GoSemanticFacts
from codebase_rag.tests.fake_go_toolchain import FakeGo, needs_posix
from codebase_rag.tests.test_cli_smoke import run_cli_process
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
    monkeypatch.setattr(settings, "GO_FRONTEND", cs.GoFrontend.GOTYPES)
    killed = _killable_helper(fake_go)
    repo = tmp_path / "repo"
    for rel, text in _SOURCES.items():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(text, encoding=cs.ENCODING_UTF8)
    if killed_in == "index":
        killed.touch()
        made: list[Synced] = []
        warned = _warnings(lambda: made.append(Synced(repo, tmp_path / "synced", spec)))
        (synced,) = made
    else:
        synced = Synced(repo, tmp_path / "synced", spec)
        killed.touch()
        (repo / "q/q.go").write_text(
            _SOURCES["q/q.go"] + "\nfunc R() int { return 2 }\n",
            encoding=cs.ENCODING_UTF8,
        )
        if killed_in == "sync":
            warned = _warnings(synced.run)
        else:
            warned = _warnings(lambda: synced.reingest(["q/q.go"], []))
    killed.unlink()
    fresh = Synced(repo, tmp_path / "fresh", spec)
    return _Degraded(synced, warned, fresh)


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

        hashes = json.loads(
            (tmp_path / "synced" / "state" / cs.HASH_CACHE_FILENAME).read_text(
                encoding=cs.ENCODING_UTF8
            )
        )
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
        printed: list[str] = []
        monkeypatch.setattr(
            cli.app_context.console, "print", lambda *a, **k: printed.append(str(a[0]))
        )

        cli._report_go_types_degraded(())
        assert printed == []
        cli._report_go_types_degraded((".", "gopls"))

        assert len(printed) == 1
        assert (
            cs.CLI_MSG_GO_TYPES_DEGRADED.format(count=2, modules="., gopls")
            in printed[0]
        )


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
