"""Issue #2423: `cgr doctor` says an Ollama model is ready only when Ollama
answers and has the model.

The model check only asked whether the role's credentials would pass the
start-up gate. Ollama needs none, so with nothing listening on
localhost:11434 doctor still printed "Orchestrator model ready
(ollama:llama3.2)", the one thing it exists to catch before a first
`cgr start` fails. Key-based providers are not probed over the network, so
their passing state now says what was checked: the credentials.
"""

from __future__ import annotations

import json
import socket
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from codebase_rag import constants as cs
from codebase_rag.config import settings
from codebase_rag.schemas import HealthCheckResult
from codebase_rag.tests.conftest import patch_active_model
from codebase_rag.tools.health_checker import HealthChecker


@pytest.fixture(autouse=True)
def default_roles(monkeypatch: pytest.MonkeyPatch) -> None:
    for role in ("ORCHESTRATOR", "CYPHER"):
        monkeypatch.setattr(settings, f"{role}_PROVIDER", "")
        monkeypatch.setattr(settings, f"{role}_MODEL", "")
        monkeypatch.setattr(settings, f"{role}_API_KEY", None)
        monkeypatch.setattr(settings, f"{role}_ENDPOINT", None)
        monkeypatch.setattr(settings, f"{role}_PROVIDER_TYPE", None)
    patch_active_model(monkeypatch, "_active_orchestrator", None)
    patch_active_model(monkeypatch, "_active_cypher", None)


def _serving(body: bytes, requests: list[str]) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            requests.append(self.path)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: str | int) -> None:
            pass

    return Handler


@contextmanager
def _ollama(body: bytes) -> Iterator[tuple[str, list[str]]]:
    requests: list[str] = []
    server = HTTPServer(("127.0.0.1", 0), _serving(body, requests))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}", requests
    finally:
        server.shutdown()
        server.server_close()


def _tags(*names: str) -> bytes:
    return json.dumps({"models": [{"name": n, "model": n} for n in names]}).encode()


def _unused_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def _orchestrator() -> HealthCheckResult:
    return HealthChecker().check_model_role(cs.ModelRole.ORCHESTRATOR)


@pytest.fixture
def nothing_listening(monkeypatch: pytest.MonkeyPatch) -> str:
    url = f"http://127.0.0.1:{_unused_port()}"
    monkeypatch.setattr(settings, "OLLAMA_BASE_URL", url)
    return url


def test_ollama_probe_failures_for_unreachable_unpulled_and_wrong_server(
    nothing_listening: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    res = _orchestrator()
    assert not res.passed
    assert "ready" not in res.name.replace("not ", "")
    assert nothing_listening in (res.error or "")
    assert "ORCHESTRATOR_PROVIDER" in (res.error or "")

    with _ollama(_tags("qwen2.5:7b")) as (url, _):
        monkeypatch.setattr(settings, "OLLAMA_BASE_URL", url)
        res_missing = _orchestrator()
    assert not res_missing.passed
    assert f"ollama pull {cs.DEFAULT_MODEL}" in (res_missing.error or "")

    with _ollama(b"<html>not ollama</html>") as (url, _):
        monkeypatch.setattr(settings, "OLLAMA_BASE_URL", url)
        assert not _orchestrator().passed

    monkeypatch.setattr(settings, "ORCHESTRATOR_PROVIDER", cs.Provider.OLLAMA)
    monkeypatch.setattr(settings, "ORCHESTRATOR_MODEL", "llama3.2:3b")
    with _ollama(_tags("llama3.2:latest")) as (url, _):
        monkeypatch.setattr(settings, "OLLAMA_BASE_URL", url)
        assert not _orchestrator().passed


def test_ollama_probe_pulled_models_and_path_prefix_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from codebase_rag.providers.base import OllamaProvider

    for configured, pulled in (
        (cs.DEFAULT_MODEL, f"{cs.DEFAULT_MODEL}:latest"),
        (cs.DEFAULT_MODEL, cs.DEFAULT_MODEL),
        ("llama3.2:3b", "llama3.2:3b"),
    ):
        monkeypatch.setattr(settings, "ORCHESTRATOR_PROVIDER", cs.Provider.OLLAMA)
        monkeypatch.setattr(settings, "ORCHESTRATOR_MODEL", configured)
        patch_active_model(monkeypatch, "_active_orchestrator", None)
        with _ollama(_tags(pulled)) as (url, requests):
            monkeypatch.setattr(settings, "OLLAMA_BASE_URL", url)
            result = _orchestrator()
        assert result.passed
        assert "ready" in result.name
        assert requests == [cs.OLLAMA_HEALTH_PATH]

    monkeypatch.setattr(settings, "ORCHESTRATOR_MODEL", cs.DEFAULT_MODEL)
    patch_active_model(monkeypatch, "_active_orchestrator", None)
    for prefix in ("/ollama", "/proxy/ollama/"):
        with _ollama(_tags(cs.DEFAULT_MODEL)) as (url, requests):
            monkeypatch.setattr(settings, "OLLAMA_BASE_URL", f"{url}{prefix}")
            _orchestrator()
        assert requests == [f"{prefix.rstrip('/')}{cs.OLLAMA_HEALTH_PATH}"]

    for prefix in ("/ollama", "/ollama/v1"):
        with _ollama(_tags(cs.DEFAULT_MODEL)) as (url, requests):
            OllamaProvider(endpoint=f"{url}{prefix}").validate_config()
        assert requests == [f"/ollama{cs.OLLAMA_HEALTH_PATH}"]

    for configured in ("", "/"):
        with _ollama(_tags(cs.DEFAULT_MODEL)) as (url, requests):
            monkeypatch.setattr(settings, "OLLAMA_BASE_URL", f"{url}{configured}")
            assert _orchestrator().passed
        assert requests == [cs.OLLAMA_HEALTH_PATH]


def test_key_based_provider_reports_credentials_without_probing(
    monkeypatch: pytest.MonkeyPatch, nothing_listening: str
) -> None:
    monkeypatch.setattr(settings, "ORCHESTRATOR_PROVIDER", cs.Provider.OPENAI)
    monkeypatch.setattr(settings, "ORCHESTRATOR_MODEL", "gpt-4o")
    monkeypatch.setattr(settings, "ORCHESTRATOR_API_KEY", "sk-test")
    result = _orchestrator()
    assert result.passed
    assert "credentials" in result.name
    assert "ready" not in result.name

    monkeypatch.setattr(settings, "ORCHESTRATOR_API_KEY", None)
    monkeypatch.delenv(cs.ENV_OPENAI_API_KEY, raising=False)
    patch_active_model(monkeypatch, "_active_orchestrator", None)
    assert not _orchestrator().passed
