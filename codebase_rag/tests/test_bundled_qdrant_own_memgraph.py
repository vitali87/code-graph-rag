"""The stack's Qdrant takes the embeddings only of the stack's own Memgraph."""

from __future__ import annotations

import socket
from pathlib import Path

import pytest

from codebase_rag import vector_store as vs
from codebase_rag.config import settings
from codebase_rag.graph_dialects import DIALECT_NEO4J, DIALECT_SQLITE
from codebase_rag.stack import constants as stack_cs
from codebase_rag.stack import manager
from codebase_rag.tests.test_bundled_qdrant_default import (
    _bundled,
    _Compose,
    _embedded,
    _fresh_client,
    _Server,
    _stack_on,
    compose,
    open_qdrant,
    stack_home,
)
from codebase_rag.tests.test_bundled_qdrant_default import (
    _client_kwargs as _raw_client_kwargs,
)
from codebase_rag.tests.test_bundled_qdrant_default import (
    _client_kwargs_logged as _raw_client_kwargs_logged,
)

__all__ = ["_fresh_client", "compose", "open_qdrant", "stack_home"]


def _client_kwargs() -> dict[str, object]:
    vs.close_vector_store_client()
    return _raw_client_kwargs()


def _client_kwargs_logged(level: str) -> tuple[dict[str, object], list[str]]:
    vs.close_vector_store_client()
    return _raw_client_kwargs_logged(level)


_STACK_BOLT = (stack_cs.LOOPBACK_HOST, 7687)
_V6 = (socket.AF_INET6, ("::1", 7687, 0, 0))
_V4 = (socket.AF_INET, (stack_cs.LOOPBACK_HOST, 7687))
_REMOTE = (socket.AF_INET, ("10.255.255.1", 7687))
_WINDOWS_REFUSAL_DELAY_S = 2.0


def _machine(
    monkeypatch: pytest.MonkeyPatch,
    order: list[tuple[int, tuple[str, int] | tuple[str, int, int, int]]],
    listening: set[str],
) -> None:
    monkeypatch.setattr(manager, "_addresses_to_try", lambda _h, _p: order)
    monkeypatch.setattr(
        manager, "_is_local_address", lambda h: h in {"::1", "127.0.0.1"}
    )
    monkeypatch.setattr(
        manager, "_takes_connections", lambda _f, addr: addr[0] in listening
    )


class _SlowRefusal:
    def __init__(self, listening: set[str], silent: set[str]) -> None:
        self._listening = listening
        self._silent = silent
        self._timeout: float | None = None

    def __enter__(self) -> _SlowRefusal:
        return self

    def __exit__(self, *_exc: object) -> None:
        return None

    def settimeout(self, timeout: float) -> None:
        self._timeout = timeout

    def connect(self, address: tuple[str, int] | tuple[str, int, int, int]) -> None:
        if address[0] in self._listening:
            return
        if (
            self._timeout is None or self._timeout > _WINDOWS_REFUSAL_DELAY_S
        ) and address[0] not in self._silent:
            raise ConnectionRefusedError
        raise TimeoutError


class _WindowsSockets:
    AF_INET = socket.AF_INET
    AF_INET6 = socket.AF_INET6
    SOCK_STREAM = socket.SOCK_STREAM

    def __init__(self, listening: set[str], silent: set[str]) -> None:
        self._listening = listening
        self._silent = silent

    def socket(self, _family: int, _type: int) -> _SlowRefusal:
        return _SlowRefusal(self._listening, self._silent)


def _windows(
    monkeypatch: pytest.MonkeyPatch,
    order: list[tuple[int, tuple[str, int] | tuple[str, int, int, int]]],
    listening: set[str],
    silent: frozenset[str] = frozenset(),
) -> None:
    monkeypatch.setattr(manager, "_addresses_to_try", lambda _h, _p: order)
    monkeypatch.setattr(
        manager, "_is_local_address", lambda h: h in {"::1", "127.0.0.1"}
    )
    monkeypatch.setattr(manager, "socket", _WindowsSockets(listening, set(silent)))
    monkeypatch.setattr(settings, "MEMGRAPH_HOST", "localhost")
    monkeypatch.setattr(settings, "MEMGRAPH_PORT", 7687)


@pytest.mark.usefixtures("stack_home")
def test_non_stack_memgraph_and_other_backends_stay_embedded(
    open_qdrant: _Server, compose: _Compose, monkeypatch: pytest.MonkeyPatch
) -> None:
    compose.memgraph_published = [_STACK_BOLT]
    _stack_on(open_qdrant.port, compose, monkeypatch)

    # Scratch Memgraph or remote host keeps embeddings out of stack Qdrant.
    for host, port in [("localhost", 7704), ("10.255.255.1", 7687)]:
        monkeypatch.setattr(settings, "MEMGRAPH_HOST", host)
        monkeypatch.setattr(settings, "MEMGRAPH_PORT", port)
        kwargs, messages = _client_kwargs_logged("INFO")
        assert kwargs == _embedded()
        assert open_qdrant.paths == []
        said = " ".join(messages)
        assert f"{host}:{port}" in said
        assert "QDRANT_URL" in said

    # SQLite and Neo4j backends never auto-adopt stack Qdrant or call Docker, unless explicit QDRANT_URL.
    monkeypatch.setattr(settings, "MEMGRAPH_HOST", "localhost")
    monkeypatch.setattr(settings, "MEMGRAPH_PORT", 7687)
    for backend in (DIALECT_SQLITE, DIALECT_NEO4J):
        compose.calls.clear()
        monkeypatch.setattr(settings, "GRAPH_BACKEND", backend)
        monkeypatch.setattr(settings, "QDRANT_URL", None)
        kwargs, messages = _client_kwargs_logged("INFO")
        assert kwargs == _embedded()
        assert open_qdrant.paths == []
        assert compose.calls == []
        assert f"GRAPH_BACKEND={backend}" in " ".join(messages)

        monkeypatch.setattr(settings, "QDRANT_URL", _bundled(open_qdrant.port)["url"])
        assert _client_kwargs() == _bundled(open_qdrant.port)

    # Unpublished or stopped stack Memgraph falls back to embedded.
    monkeypatch.setattr(settings, "GRAPH_BACKEND", "memgraph")
    monkeypatch.setattr(settings, "QDRANT_URL", None)
    compose.memgraph_published = []
    assert _client_kwargs() == _embedded()
    compose.memgraph_published = [_STACK_BOLT]
    compose.memgraph_running = False
    assert _client_kwargs() == _embedded()


@pytest.mark.usefixtures("stack_home")
def test_stack_memgraph_loopback_and_wildcard_binds_share_qdrant(
    open_qdrant: _Server, compose: _Compose, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stack_on(open_qdrant.port, compose, monkeypatch)
    compose.memgraph_published = [_STACK_BOLT]
    monkeypatch.setattr(settings, "MEMGRAPH_PORT", 7687)
    for host in ("localhost", "127.0.0.1"):
        monkeypatch.setattr(settings, "MEMGRAPH_HOST", host)
        assert _client_kwargs() == _bundled(open_qdrant.port)

    compose.memgraph_published = [("0.0.0.0", 7687)]  # noqa: S104
    monkeypatch.setattr(settings, "MEMGRAPH_HOST", "127.0.0.1")
    assert _client_kwargs() == _bundled(open_qdrant.port)

    compose_file = Path(__file__).resolve().parents[1] / "docker-compose.yaml"
    assert "${MEMGRAPH_PORT:-7687}:7687" in compose_file.read_text(encoding="utf-8")


@pytest.mark.usefixtures("stack_home")
def test_multi_address_resolution_and_udp_mapping(
    open_qdrant: _Server, compose: _Compose, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stack_on(open_qdrant.port, compose, monkeypatch)
    monkeypatch.setattr(settings, "MEMGRAPH_PORT", 7687)

    # Non-matching address (IPv4 wildcard vs ::1, or earlier answering ::1) uses embedded.
    for host, order, published in [
        ("::1", [_V6], [("0.0.0.0", 7687)]),  # noqa: S104
        ("localhost", [_V6, _V4], [_STACK_BOLT]),
    ]:
        compose.memgraph_published = published
        _machine(monkeypatch, order, listening={"::1", stack_cs.LOOPBACK_HOST})
        monkeypatch.setattr(settings, "MEMGRAPH_HOST", host)
        assert _client_kwargs() == _embedded()
        assert open_qdrant.paths == []

    # Free ::1 falls through to 127.0.0.1; dual-stack wildcard serves ::1.
    for host, published, order, listening in [
        ("localhost", [_STACK_BOLT], [_V6, _V4], {stack_cs.LOOPBACK_HOST}),
        ("::1", [("0.0.0.0", 7687), ("::", 7687)], [_V6], {"::1"}),  # noqa: S104
    ]:
        compose.memgraph_published = published
        _machine(monkeypatch, order, listening=listening)
        monkeypatch.setattr(settings, "MEMGRAPH_HOST", host)
        assert _client_kwargs() == _bundled(open_qdrant.port)

    # Refusing stack address ahead of answering ::1, and UDP mapping on 7687 -> embedded.
    open_qdrant.paths.clear()
    compose.memgraph_published = [_STACK_BOLT]
    _machine(monkeypatch, [_V4, _V6], listening={"::1"})
    monkeypatch.setattr(settings, "MEMGRAPH_HOST", "localhost")
    assert _client_kwargs() == _embedded()
    assert open_qdrant.paths == []

    compose.memgraph_protocol = "udp"
    _machine(monkeypatch, [_V4], listening={stack_cs.LOOPBACK_HOST})
    monkeypatch.setattr(settings, "MEMGRAPH_HOST", stack_cs.LOOPBACK_HOST)
    assert _client_kwargs() == _embedded()
    assert open_qdrant.paths == []


@pytest.mark.usefixtures("stack_home")
def test_windows_slow_refusal_and_slow_server_probe_semantics(
    open_qdrant: _Server, compose: _Compose, monkeypatch: pytest.MonkeyPatch
) -> None:
    compose.memgraph_published = [_STACK_BOLT]
    _stack_on(open_qdrant.port, compose, monkeypatch)

    # Late Windows refusal on ::1 falls through to stack 127.0.0.1.
    _windows(monkeypatch, [_V6, _V4], listening=set())
    assert _client_kwargs() == _bundled(open_qdrant.port)

    # Answering ::1, silent remote address, or slow local server ahead of stack keeps it out.
    open_qdrant.paths.clear()
    for order, listening, silent in [
        ([_V6, _V4], {"::1"}, frozenset()),
        ([_REMOTE, _V4], set(), frozenset()),
        ([_V6, _V4], set(), frozenset({"::1"})),
    ]:
        _windows(monkeypatch, order, listening, silent)
        assert _client_kwargs() == _embedded()
    assert open_qdrant.paths == []
