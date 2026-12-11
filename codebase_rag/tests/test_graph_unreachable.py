"""Issue #2443: a graph that cannot be connected to is one actionable line
and exit 1, not a traceback.

With the stack down (or a wrong port, or missing credentials), every command
that reads the graph ended in mgclient's `TransientError` /
`OperationalError` traceback: 13 lines for `stats`, 148 for
`start --update-graph`. `cgr doctor` and `cgr status` already knew how to say
it; the ingestor now raises one typed error at connect time and the CLI
renders it once for every command.
"""

from __future__ import annotations

import contextlib
import socket
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import click
import mgclient
import pytest
from loguru import logger
from typer.testing import CliRunner

from codebase_rag.cli import app
from codebase_rag.config import settings
from codebase_rag.services.graph_service import GraphUnavailableError, MemgraphIngestor

runner = CliRunner()


def _unused_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


@pytest.fixture
def nothing_listening(monkeypatch: pytest.MonkeyPatch) -> int:
    port = _unused_port()
    monkeypatch.setattr(settings, "MEMGRAPH_HOST", "127.0.0.1")
    monkeypatch.setattr(settings, "MEMGRAPH_PORT", port)
    monkeypatch.setattr(settings, "MEMGRAPH_USERNAME", None)
    monkeypatch.setattr(settings, "MEMGRAPH_PASSWORD", None)
    return port


def test_ingestor_unreachable_auth_and_post_connect_errors(
    nothing_listening: int,
) -> None:
    with pytest.raises(GraphUnavailableError) as raised:
        with MemgraphIngestor(host="127.0.0.1", port=nothing_listening):
            pass
    msg = str(raised.value)
    assert f"127.0.0.1:{nothing_listening}" in msg
    assert all(tok in msg for tok in ("cgr daemon up", "MEMGRAPH_PORT", "cgr doctor"))

    refused = mgclient.OperationalError("Authentication failure")
    with patch.object(mgclient, "connect", side_effect=refused):
        with pytest.raises(GraphUnavailableError) as auth_err:
            with MemgraphIngestor(
                host="127.0.0.1", port=7687, username="me", password="wrong"
            ):
                pass
    auth_msg = str(auth_err.value)
    assert all(
        tok in auth_msg
        for tok in ("Authentication failure", "MEMGRAPH_USERNAME", "MEMGRAPH_PASSWORD")
    )

    class _Conn:
        autocommit = False

        def close(self) -> None:
            pass

    err = RuntimeError("query broke")
    ingestor = MemgraphIngestor(host="127.0.0.1", port=nothing_listening)
    with patch.object(MemgraphIngestor, "_create_connection", return_value=_Conn()):
        with pytest.raises(RuntimeError, match="query broke"), ingestor:
            raise err


def test_cli_commands_and_sync_print_one_line_and_exit_1(
    nothing_listening: int, tmp_path: Path
) -> None:
    for args in (
        ["stats"],
        ["export", "-o", "graph.json"],
        ["dead-code"],
        ["duplicates"],
        ["delete-project", "-n", "x"],
        ["graph", "resolve", "foo"],
    ):
        errors: list[str] = []
        sink = logger.add(errors.append, level="ERROR", format="{message}")
        try:
            result = runner.invoke(app, args)
        finally:
            logger.remove(sink)
        output = "".join(click.unstyle(result.output).split())
        assert result.exit_code == 1, (args, output)
        assert output.count(f"127.0.0.1:{nothing_listening}") == 1, (args, output)
        assert "Traceback" not in output
        assert "TransientError" not in output
        assert not isinstance(result.exception, mgclient.Error)
        assert errors == [], (args, errors)

    sync_res = runner.invoke(
        app,
        [
            "start",
            "--repo-path",
            str(tmp_path),
            "--update-graph",
            "--no-start-stack",
            "--no-embeddings",
        ],
    )
    assert sync_res.exit_code == 1
    assert "cgr daemon up" in " ".join(click.unstyle(sync_res.output).split())
    assert not isinstance(sync_res.exception, mgclient.Error)


def _mcp_server(ingestor: MemgraphIngestor) -> tuple[MagicMock, MagicMock]:
    server = MagicMock()
    server.run = AsyncMock()
    return server, patch(
        "codebase_rag.mcp.server.create_server", return_value=(server, ingestor)
    )


@pytest.fixture
def mcp_http_port(monkeypatch: pytest.MonkeyPatch) -> int:
    port = _unused_port()
    monkeypatch.setattr(settings, "MCP_HTTP_PORT", port)
    return port


class _Connection:
    autocommit = False

    def close(self) -> None:
        pass


@pytest.fixture
def graph_answers() -> Iterator[None]:
    with patch.object(
        MemgraphIngestor, "_create_connection", return_value=_Connection()
    ):
        yield


def test_mcp_server_unreachable_exits_1_and_healthy_starts(
    nothing_listening: int, mcp_http_port: int
) -> None:
    for transport in ("stdio", "http"):
        ingestor = MemgraphIngestor(host="127.0.0.1", port=nothing_listening)
        _, server = _mcp_server(ingestor)
        with server:
            result = runner.invoke(app, ["mcp-server", "--transport", transport])
        output = " ".join(click.unstyle(result.output).split())
        assert result.exit_code == 1, (transport, output)
        assert result.stdout == "", (transport, output)
        assert output.count(f"127.0.0.1:{nothing_listening}") == 1
        assert "cgr daemon up" in output
        assert "Traceback" not in output

    @contextlib.asynccontextmanager
    async def streams() -> AsyncIterator[tuple[MagicMock, MagicMock]]:
        yield (MagicMock(), MagicMock())

    with patch.object(
        MemgraphIngestor, "_create_connection", return_value=_Connection()
    ):
        srv_stdio, created_stdio = _mcp_server(
            MemgraphIngestor(host="127.0.0.1", port=nothing_listening)
        )
        with created_stdio, patch("codebase_rag.mcp.server.stdio_server", streams):
            res_stdio = runner.invoke(app, ["mcp-server", "--transport", "stdio"])
        assert res_stdio.exit_code == 0, res_stdio.output
        srv_stdio.run.assert_awaited_once()

        _, created_http = _mcp_server(
            MemgraphIngestor(host="127.0.0.1", port=nothing_listening)
        )
        with (
            created_http,
            patch("uvicorn.Server.serve", new_callable=AsyncMock) as serve,
        ):
            res_http = runner.invoke(app, ["mcp-server", "--transport", "http"])
        assert res_http.exit_code == 0, res_http.output
        serve.assert_awaited_once()
