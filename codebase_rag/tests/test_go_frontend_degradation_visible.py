# A per-module tool failure must be VISIBLE, not merely survivable (#1462).
#
# `run_go_frontend` merges facts across every Go module anchor, and a failed
# anchor drops only its own module to the heuristics -- a deliberate choice
# (test_go_frontend.py::test_one_failing_module_degrades_only_itself), and the
# right one: a repo with ten modules and one wedged build should not lose the
# other nine.
#
# What was missing is the record. `_run_tool_once` returned `_empty_facts()` on
# failure, which is indistinguishable from "this module genuinely has no facts
# to report", so the resulting graph was compiler-accurate for some modules and
# heuristic for others with nothing saying which.
#
# That is the same distinction the protocol already draws correctly for call
# sites: `external_sites` exists so "resolved to nothing" and "not analysed"
# are different facts. This applies it at the module level.
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from loguru import logger

import codebase_rag.parsers.go_frontend.frontend as fe
from codebase_rag import logs as ls
from codebase_rag.parsers.go_frontend import run_go_frontend

# Kept before a test replaces `subprocess.run`, so a fake helper can still
# start a real process and have `subprocess` decode its output exactly as the
# frontend asks it to, on every platform.
_REAL_RUN = subprocess.run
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


def _call_payload(line: str) -> str:
    """A one-call payload whose call is on `line`, spelled as JSON text."""
    return (
        '{"calls": [{"file": "s.go", "line": ' + line + ', "col": 1, '
        '"name": "Helper", "tfile": "s.go", "tline": 9, "tcol": 5}]}'
    )


def _printing(stdout: bytes, stderr: bytes) -> list[str]:
    """A command that prints these bytes as they are."""
    script = (
        "import sys; "
        f"sys.stdout.buffer.write({stdout!r}); sys.stderr.buffer.write({stderr!r})"
    )
    return [sys.executable, "-c", script]


def _two_module_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    (repo / "sub").mkdir(parents=True)
    (repo / "go.mod").write_text("module example.com/root\n\ngo 1.22\n")
    (repo / "sub" / "go.mod").write_text("module example.com/sub\n\ngo 1.22\n")
    return repo


def _patch_toolchain(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fe.shutil, "which", lambda _name: "/usr/bin/go")
    monkeypatch.setattr(fe, "_build_tool", lambda _go: Path("/fake/gotypes"))


def test_a_failed_anchor_is_recorded_in_the_facts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Timeout and non-zero exit degrade visibly; clean and empty runs do not."""
    _patch_toolchain(monkeypatch)

    # Control: fully successful run and genuinely empty module record no degradation.
    for label, payload in (
        ("success", _PAYLOAD),
        ("empty", json.dumps({"calls": [], "external": [], "implements": []})),
    ):
        repo = _two_module_repo(tmp_path / label)
        monkeypatch.setattr(
            fe.subprocess,
            "run",
            lambda cmd, _p=payload, **_k: subprocess.CompletedProcess(
                cmd, 0, stdout=_p, stderr=""
            ),
        )
        facts = run_go_frontend(repo)
        assert not facts.degraded_modules, (label, facts.degraded_modules)

    # Timeout degrades only the timed-out anchor and records it.
    timeout_repo = _two_module_repo(tmp_path / "timeout")

    def _run_timeout(cmd, **_kwargs):
        if Path(cmd[1]) == timeout_repo:
            raise subprocess.TimeoutExpired(cmd, 1)
        return subprocess.CompletedProcess(cmd, 0, stdout=_PAYLOAD, stderr="")

    monkeypatch.setattr(fe.subprocess, "run", _run_timeout)
    timeout_facts = run_go_frontend(timeout_repo)
    assert timeout_facts.degraded_modules, "a failed anchor left no record"
    assert timeout_facts.call_sites, "the surviving module's facts were discarded"

    # Non-zero exit is a failure, not an empty result.
    crash_repo = _two_module_repo(tmp_path / "crash")

    def _run_crash(cmd, **_kwargs):
        if Path(cmd[1]) == crash_repo:
            return subprocess.CompletedProcess(cmd, 2, stdout="", stderr="boom")
        return subprocess.CompletedProcess(cmd, 0, stdout=_PAYLOAD, stderr="")

    monkeypatch.setattr(fe.subprocess, "run", _run_crash)
    crash_facts = run_go_frontend(crash_repo)
    assert crash_facts.degraded_modules, "a crashed tool left no record"
    assert crash_facts.call_sites, "the surviving module's facts were discarded"


def test_every_parse_failure_is_recorded_as_degraded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each parse-failure path must degrade visibly, not silently."""
    cases = [
        ("", "no output at all"),
        ("not json at all", "unparseable JSON"),
        ("[1, 2, 3]", "well-formed JSON of the wrong shape"),
        ('{"calls": [{"file": "s.go"}]}', "a malformed fact entry"),
        (_call_payload("Infinity"), "a position of Infinity"),
        (
            _call_payload("9" * (sys.get_int_max_str_digits() + 1)),
            "an integer past the int-string limit",
        ),
        (
            '{"calls": ' + "[" * _DEPTH + "]" * _DEPTH + "}",
            "nesting past the recursion limit",
        ),
    ]
    repo = _two_module_repo(tmp_path)
    _patch_toolchain(monkeypatch)
    for stdout, why in cases:

        def _run(cmd, _out=stdout, **_kwargs):
            if Path(cmd[1]) == repo:
                return subprocess.CompletedProcess(cmd, 0, stdout=_out, stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout=_PAYLOAD, stderr="")

        monkeypatch.setattr(fe.subprocess, "run", _run)
        facts = run_go_frontend(repo)
        assert facts.degraded_modules, f"{why} left no record"


def test_output_that_is_not_utf8_is_a_failed_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A helper whose stdout or stderr is not UTF-8 failed, like one that crashed."""
    cases = [
        ("stderr", _call_payload("3").encode() + b"\n", b"caf\xe9\n"),
        (
            "stdout",
            _call_payload("3").replace("s.go", "caf\xe9.go").encode("latin-1"),
            b"",
        ),
    ]
    _patch_toolchain(monkeypatch)
    for label, stdout, stderr in cases:
        repo = _two_module_repo(tmp_path / label)

        def _run(cmd, _repo=repo, _out=stdout, _err=stderr, **kwargs):
            if Path(cmd[1]) == _repo:
                return _REAL_RUN(_printing(_out, _err), **kwargs)
            return subprocess.CompletedProcess(cmd, 0, stdout=_PAYLOAD, stderr="")

        monkeypatch.setattr(fe.subprocess, "run", _run)
        warnings: list[str] = []
        sink = logger.add(warnings.append, level="WARNING", format="{message}")
        try:
            facts = run_go_frontend(repo)
        finally:
            logger.remove(sink)

        assert facts.degraded_modules == (".",), label
        assert facts.analysed_modules == ("sub",), label
        assert set(facts.call_sites) == {("sub/s.go", 3, 1, "Helper")}, label
        assert [w.rstrip("\n") for w in warnings] == [
            ls.GO_FRONTEND_RUN_NOT_UTF8,
            ls.GO_FRONTEND_ANCHOR_DEGRADED.format(anchor=repo),
        ], label
