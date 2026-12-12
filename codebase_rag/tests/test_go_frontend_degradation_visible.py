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
import sys
from pathlib import Path

import pytest

from codebase_rag import logs as ls
from codebase_rag.go_type_checker import engine_go_run, go_type_event_text
from codebase_rag.parsers.go_frontend import GoSemanticFacts
from codebase_rag.tests.fake_go_toolchain import FakeGo, needs_posix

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
            f'case "$1" in\n*/sub) cat "{folder}/sub.out" ;;\n'
            f"*) {root_runs} ;;\nesac\n"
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
