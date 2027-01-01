"""`cgr doctor` reports what the runtime actually needs (issue #1910).

One run on a Windows terminal produced three results that were not about
the user's setup:

* the pass/fail marks are `✓`/`✗`, which a CP950 stdout cannot encode, so
  doctor crashed before a single check was shown;
* "Orchestrator API key" and "Cypher API key" failed on an install whose
  default model (Ollama) needs no key, and the runtime's own start-up
  gate would have accepted it;
* "cmake is not installed" failed although cmake only builds pymgclient,
  which doctor has already imported by the time it runs.

"ripgrep is not installed" was the same kind of result once the chat agent
was removed (#3860): only the agent's shell tool ran `rg`.

The model checks are held to one rule: doctor's verdict for a role must
equal the verdict of the gate `cgr start` applies (`validate_api_key`).
"""

from __future__ import annotations

import io
import subprocess

import pytest
from click.testing import Result
from rich.console import Console
from typer.testing import CliRunner

from codebase_rag import cli as cli_module
from codebase_rag import constants as cs
from codebase_rag.console_marks import status_mark
from codebase_rag.schemas import HealthCheckResult
from codebase_rag.tools.health_checker import HealthChecker

runner = CliRunner()

_PASS = HealthCheckResult(name="Docker daemon is running", passed=True, message="ok")
_FAIL = HealthCheckResult(
    name="Memgraph connection failed", passed=False, message="no", error="down"
)


class _StubChecker:
    """Two fixed results, so the test is about rendering, not probing."""

    def run_all_checks(self) -> list[HealthCheckResult]:
        return [_PASS, _FAIL]

    def get_summary(self) -> tuple[int, int]:
        return 1, 2


def _run_doctor(monkeypatch: pytest.MonkeyPatch, encoding: str) -> tuple[Result, str]:
    """Run `cgr doctor` against a console whose stdout uses `encoding`."""
    raw = io.BytesIO()
    stream = io.TextIOWrapper(raw, encoding=encoding, write_through=True)
    console = Console(file=stream, force_terminal=False, width=80)
    monkeypatch.setattr(cli_module.app_context, "console", console)
    monkeypatch.setattr(cli_module, "HealthChecker", _StubChecker)
    result = runner.invoke(cli_module.app, ["doctor"])
    stream.flush()
    return result, raw.getvalue().decode(encoding, errors="replace")


def test_marks_match_console_encoding(monkeypatch: pytest.MonkeyPatch) -> None:
    for encoding, expected_pass, expected_fail in (
        ("cp950", cs.HEALTH_MARK_PASS_ASCII, cs.HEALTH_MARK_FAIL_ASCII),
        (cs.ENCODING_UTF8, cs.HEALTH_MARK_PASS, cs.HEALTH_MARK_FAIL),
        ("cp65001", status_mark(True, "cp65001"), status_mark(False, "cp65001")),
    ):
        result, text = _run_doctor(monkeypatch, encoding)
        assert isinstance(result.exception, SystemExit), (encoding, result.exception)
        assert result.exit_code == 1, result.output
        assert f"{expected_pass} {_PASS.name}" in text, (encoding, text)
        assert f"{expected_fail} {_FAIL.name}" in text, (encoding, text)
        assert f"{status_mark(True, encoding)} {_PASS.name}" in text
        assert f"{status_mark(False, encoding)} {_FAIL.name}" in text


def test_run_all_checks_measures_only_what_matters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(HealthChecker, "check_docker", lambda self: _PASS)
    monkeypatch.setattr(HealthChecker, "check_memgraph_connection", lambda self: _FAIL)
    monkeypatch.setattr(HealthChecker, "check_graph_integrity", lambda self: [])
    monkeypatch.setattr(HealthChecker, "check_tree_sitter_grammars", lambda self: _PASS)
    started: list[list[str]] = []

    def record(
        argv: list[str], **_: str | float | bool
    ) -> subprocess.CompletedProcess[str]:
        started.append(argv)
        return subprocess.CompletedProcess(argv, 1, "", "")

    monkeypatch.setattr(subprocess, "run", record)
    monkeypatch.setenv("GEMINI_API_KEY", "placeholder-for-test")

    checker = HealthChecker()
    names = [r.name for r in checker.run_all_checks()]
    assert started == [], "doctor looked for a program cgr does not run"
    assert not any("Gemini" in n or "OpenAI" in n for n in names)
    assert not any("model" in n.lower() for n in names)
    assert checker.get_summary() == (len(names) - 1, len(names))
