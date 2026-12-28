"""`cgr mcp-server` starts and serves deterministic tools with zero LLM config or SDKs (issues #2518, #3860)."""

from __future__ import annotations

import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import typer

from codebase_rag import cli
from codebase_rag import constants as cs
from codebase_rag.mcp import server as srv
from codebase_rag.mcp.tools import MCPToolsRegistry
from codebase_rag.services.graph_service import MemgraphIngestor
from codebase_rag.workspaces import WorkspaceConfig

NO_LLM_TOOLS = (
    cs.MCPToolName.INDEX_REPOSITORY,
    cs.MCPToolName.RESOLVE,
    cs.MCPToolName.DEFINITION,
    cs.MCPToolName.CALLERS,
    cs.MCPToolName.CALLEES,
    cs.MCPToolName.TESTS_REACHING,
    cs.MCPToolName.LIST_PROJECTS,
    cs.MCPToolName.READ_FILE,
    cs.MCPToolName.RUN_CYPHER,
)


@contextmanager
def _server_without_llm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[tuple[MCPToolsRegistry, MagicMock]]:
    (tmp_path / "calc.py").write_text("def add(a, b):\n    return a + b\n")
    monkeypatch.setenv(cs.MCPEnvVar.TARGET_REPO_PATH, str(tmp_path))
    built: list[MCPToolsRegistry] = []
    real_registry = srv.create_mcp_tools_registry

    def capture(
        project_root: str,
        ingestor: MemgraphIngestor,
        workspace: WorkspaceConfig | None = None,
    ) -> MCPToolsRegistry:
        reg = real_registry(
            project_root=project_root,
            ingestor=ingestor,
            workspace=workspace,
        )
        built.append(reg)
        return reg

    ingestor = MagicMock()
    ingestor.fetch_all.return_value = []
    ingestor.list_projects.return_value = ["proj"]
    with (
        patch.object(srv, "setup_logging"),
        patch.object(srv, "MemgraphIngestor", return_value=ingestor),
        patch.object(srv, "create_mcp_tools_registry", side_effect=capture),
    ):
        server, _ = srv.create_server()
        assert server is not None
        yield built[0], ingestor


async def test_server_starts_and_serves_deterministic_tools_without_llm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with _server_without_llm(tmp_path, monkeypatch) as (registry, _ingestor):
        served = {s.name for s in registry.get_tool_schemas()}
        for tool in NO_LLM_TOOLS:
            assert tool in served
            assert registry.get_tool_handler(tool) is not None

        for removed in ("query_code_graph", "ask_agent"):
            assert removed not in served
            assert registry.get_tool_handler(removed) is None

        handler, _ = registry.get_tool_handler(cs.MCPToolName.READ_FILE) or (None, None)
        assert handler is not None
        assert "def add" in str(await handler(file_path="calc.py"))

        projects = await registry.list_projects()
        assert projects["projects"] == ["proj"]
        assert projects["count"] == 1

    for sdk in ("pydantic_ai", "openai", "anthropic", "google.genai"):
        assert sdk not in sys.modules


def test_cli_keeps_stdout_clean_for_protocol_across_outcomes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def _run_cli(
        serve: AsyncMock, transport: cs.MCPTransport = cs.MCPTransport.STDIO
    ) -> int:
        target = (
            "codebase_rag.mcp.serve_http"
            if transport == cs.MCPTransport.HTTP
            else "codebase_rag.mcp.serve_stdio"
        )
        with patch(target, serve):
            try:
                cli.mcp_server(
                    transport=transport, host=None, port=None, workspace=None
                )
            except typer.Exit as exit_:
                return exit_.exit_code
        return 0

    for serve, transport, exp_code, exp_err in [
        (AsyncMock(side_effect=RuntimeError("boom")), cs.MCPTransport.STDIO, 1, "boom"),
        (
            AsyncMock(side_effect=RuntimeError("port taken")),
            cs.MCPTransport.HTTP,
            1,
            "port taken",
        ),
        (AsyncMock(side_effect=KeyboardInterrupt), cs.MCPTransport.STDIO, 0, ""),
        (AsyncMock(return_value=None), cs.MCPTransport.STDIO, 0, ""),
    ]:
        code = _run_cli(serve, transport)
        out, err = capsys.readouterr()
        assert code == exp_code
        assert out == ""
        if exp_err:
            assert exp_err in err

    missing = tmp_path / "missing"
    monkeypatch.setenv(cs.MCPEnvVar.TARGET_REPO_PATH, str(missing))
    with patch.object(srv, "setup_logging"):
        code = _run_cli(AsyncMock(wraps=srv.serve_stdio))
    out, err = capsys.readouterr()
    assert code == 1
    assert out == ""
    assert str(missing) in err
