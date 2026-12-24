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

The model checks are held to one rule: doctor's verdict for a role must
equal the verdict of the gate `cgr start` applies (`validate_api_key`).
"""

from __future__ import annotations

import io

import pytest
from click.testing import Result
from rich.console import Console
from typer.testing import CliRunner

from codebase_rag import cli as cli_module
from codebase_rag import constants as cs
from codebase_rag.config import PROVIDER_ENV_KEYS, settings
from codebase_rag.console_marks import status_mark
from codebase_rag.schemas import HealthCheckResult
from codebase_rag.tests.conftest import patch_active_model
from codebase_rag.tools import health_checker
from codebase_rag.tools.health_checker import HealthChecker

runner = CliRunner()

_PASS = HealthCheckResult(name="Docker daemon is running", passed=True, message="ok")
_FAIL = HealthCheckResult(
    name="Memgraph connection failed", passed=False, message="no", error="down"
)

_KEY_VARIABLES = (
    "ORCHESTRATOR_API_KEY",
    "CYPHER_API_KEY",
    cs.ENV_OPENAI_API_KEY,
    cs.ENV_GOOGLE_API_KEY,
    cs.ENV_ANTHROPIC_API_KEY,
    cs.ENV_AZURE_API_KEY,
    cs.ENV_MINIMAX_API_KEY,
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


@pytest.fixture
def bare_model_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for role in ("ORCHESTRATOR", "CYPHER"):
        monkeypatch.setattr(settings, f"{role}_PROVIDER", "")
        monkeypatch.setattr(settings, f"{role}_MODEL", "")
        monkeypatch.setattr(settings, f"{role}_API_KEY", None)
        monkeypatch.setattr(settings, f"{role}_PROVIDER_TYPE", None)
    patch_active_model(monkeypatch, "_active_orchestrator", None)
    patch_active_model(monkeypatch, "_active_cypher", None)
    for name in _KEY_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(
        health_checker, "_ollama_models", lambda _url: [cs.DEFAULT_MODEL, "test-model"]
    )


def _runtime_accepts(role: cs.ModelRole) -> bool:
    config = (
        settings.active_orchestrator_config
        if role == cs.ModelRole.ORCHESTRATOR
        else settings.active_cypher_config
    )
    try:
        config.validate_api_key(role)
    except ValueError:
        return False
    return True


def _role_results() -> dict[cs.ModelRole, HealthCheckResult]:
    results = HealthChecker().check_model_roles()
    assert len(results) == len(cs.ModelRole), [r.name for r in results]
    return dict(zip(cs.ModelRole, results, strict=True))


def test_model_checks_agree_with_startup_gate_and_remediation(
    monkeypatch: pytest.MonkeyPatch, bare_model_env: None
) -> None:
    # Default local Ollama needs no key.
    for role, result in _role_results().items():
        assert result.passed
        assert cs.Provider.OLLAMA in result.name
        assert _runtime_accepts(role)

    # Provider env var satisfies orchestrator.
    with monkeypatch.context() as mp:
        mp.setattr(settings, "ORCHESTRATOR_PROVIDER", cs.Provider.ANTHROPIC)
        mp.setattr(settings, "ORCHESTRATOR_MODEL", "claude-test")
        mp.setenv(cs.ENV_ANTHROPIC_API_KEY, "placeholder-for-test")
        patch_active_model(mp, "_active_orchestrator", None)
        assert _role_results()[cs.ModelRole.ORCHESTRATOR].passed
        assert _runtime_accepts(cs.ModelRole.ORCHESTRATOR)

    # Missing key fails naming role var; setting role var satisfies.
    with monkeypatch.context() as mp:
        mp.setattr(settings, "CYPHER_PROVIDER", cs.Provider.OPENAI)
        mp.setattr(settings, "CYPHER_MODEL", "gpt-test")
        patch_active_model(mp, "_active_cypher", None)
        res_fail = _role_results()[cs.ModelRole.CYPHER]
        assert not res_fail.passed
        assert "CYPHER_API_KEY" in (res_fail.error or "")
        assert f"{cs.Provider.OPENAI}:gpt-test" in res_fail.name
        assert not _runtime_accepts(cs.ModelRole.CYPHER)

        mp.setattr(settings, "CYPHER_API_KEY", "placeholder-for-test")
        patch_active_model(mp, "_active_cypher", None)
        assert _role_results()[cs.ModelRole.CYPHER].passed
        assert _runtime_accepts(cs.ModelRole.CYPHER)

    # Every provider's remediation names only a variable the gate actually accepts.
    for provider in sorted(p.value for p in cs.Provider):
        with monkeypatch.context() as mp:
            mp.setattr(settings, "CYPHER_PROVIDER", provider)
            mp.setattr(settings, "CYPHER_MODEL", "test-model")
            patch_active_model(mp, "_active_cypher", None)
            result = HealthChecker().check_model_role(cs.ModelRole.CYPHER)
            if result.passed:
                continue
            error = result.error or ""
            assert "CYPHER_API_KEY" in error, (provider, error)
            provider_var = PROVIDER_ENV_KEYS.get(provider)
            if provider_var:
                assert provider_var in error, (provider, error)
                mp.setenv(provider_var, "placeholder-for-test")
                patch_active_model(mp, "_active_cypher", None)
                assert HealthChecker().check_model_role(cs.ModelRole.CYPHER).passed
            else:
                assert f"{provider.upper()}_API_KEY" not in error, (provider, error)


def test_run_all_checks_measures_only_what_matters(
    monkeypatch: pytest.MonkeyPatch, bare_model_env: None
) -> None:
    monkeypatch.setattr(HealthChecker, "check_docker", lambda self: _PASS)
    monkeypatch.setattr(HealthChecker, "check_memgraph_connection", lambda self: _FAIL)
    monkeypatch.setattr(HealthChecker, "check_graph_integrity", lambda self: [])
    monkeypatch.setattr(HealthChecker, "check_tree_sitter_grammars", lambda self: _PASS)
    probed: list[str] = []

    def fake_tool(
        self: HealthChecker, tool_name: str, command: str | None = None
    ) -> HealthCheckResult:
        probed.append(command or tool_name)
        return HealthCheckResult(
            name=f"{tool_name} is installed", passed=True, message="ok"
        )

    monkeypatch.setattr(HealthChecker, "check_external_tool", fake_tool)
    monkeypatch.setenv("GEMINI_API_KEY", "placeholder-for-test")

    checker = HealthChecker()
    names = [r.name for r in checker.run_all_checks()]
    assert "cmake" not in probed
    assert "rg" in probed
    assert not any("Gemini" in n or "OpenAI" in n for n in names)
    assert sum("model" in n for n in names) == len(cs.ModelRole)
    assert checker.get_summary() == (len(names) - 1, len(names))
