"""`cgr mcp-server` must start without a reachable Cypher model (issue #2518)."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import typer
from pydantic_ai.exceptions import ModelAPIError

from codebase_rag import cli
from codebase_rag import constants as cs
from codebase_rag import exceptions as ex
from codebase_rag.config import ModelConfig
from codebase_rag.mcp import server as srv
from codebase_rag.mcp.tools import MCPToolsRegistry
from codebase_rag.services import llm
from codebase_rag.services.graph_service import MemgraphIngestor
from codebase_rag.services.llm import CypherQueryGenerator
from codebase_rag.tools.codebase_query import create_query_tool
from codebase_rag.workspaces import WorkspaceConfig

OLLAMA_DOWN = "Ollama server not responding"
GENERATED_QUERY = "MATCH (f:Function) RETURN f.qualified_name AS qualified_name;"
ROW = {"qualified_name": "proj.calc.add"}
NO_LLM_TOOLS = (
    cs.MCPToolName.INDEX_REPOSITORY,
    cs.MCPToolName.RESOLVE,
    cs.MCPToolName.DEFINITION,
    cs.MCPToolName.CALLERS,
    cs.MCPToolName.CALLEES,
    cs.MCPToolName.TESTS_REACHING,
    cs.MCPToolName.LIST_PROJECTS,
    cs.MCPToolName.READ_FILE,
)


def _ollama() -> ModelConfig:
    return ModelConfig(provider="ollama", model_id="llama3.2", api_key=None)


@contextmanager
def _server_without_cypher_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[tuple[MCPToolsRegistry, MagicMock, MagicMock]]:
    (tmp_path / "calc.py").write_text("def add(a, b):\n    return a + b\n")
    monkeypatch.setenv(cs.MCPEnvVar.TARGET_REPO_PATH, str(tmp_path))
    built: list[MCPToolsRegistry] = []
    real_registry = srv.create_mcp_tools_registry

    def capture(
        project_root: str,
        ingestor: MemgraphIngestor,
        cypher_gen: CypherQueryGenerator,
        workspace: WorkspaceConfig | None = None,
    ) -> MCPToolsRegistry:
        reg = real_registry(
            project_root=project_root,
            ingestor=ingestor,
            cypher_gen=cypher_gen,
            workspace=workspace,
        )
        built.append(reg)
        return reg

    ingestor = MagicMock()
    ingestor.fetch_all.return_value = []
    ingestor.fetch_read_only.return_value = [ROW]
    with (
        patch.object(srv, "setup_logging"),
        patch.object(
            type(srv.settings),
            "active_orchestrator_config",
            property(lambda _: _ollama()),
        ),
        patch.object(
            type(srv.settings), "active_cypher_config", property(lambda _: _ollama())
        ),
        patch(
            "codebase_rag.providers.base.check_ollama_running", return_value=False
        ) as ollama_up,
        patch("codebase_rag.services.llm.Agent") as agent_cls,
        patch.object(srv, "MemgraphIngestor", return_value=ingestor),
        patch.object(srv, "create_mcp_tools_registry", side_effect=capture),
    ):
        agent_cls.return_value.run = AsyncMock(
            return_value=MagicMock(output=GENERATED_QUERY)
        )
        server, _ = srv.create_server()
        assert server is not None
        yield built[0], ingestor, ollama_up


async def test_server_starts_serves_deterministic_tools_and_recovers_when_model_returns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with _server_without_cypher_model(tmp_path, monkeypatch) as (
        registry,
        ingestor,
        ollama_up,
    ):
        served = {s.name for s in registry.get_tool_schemas()}
        for tool in NO_LLM_TOOLS:
            assert tool in served and registry.get_tool_handler(tool) is not None

        handler, _ = registry.get_tool_handler(cs.MCPToolName.READ_FILE) or (None, None)
        assert handler is not None and "def add" in str(
            await handler(file_path="calc.py")
        )

        # Natural language query & ask_agent fail cleanly while unreachable.
        first = await registry.query_code_graph("Which functions call add?")
        assert (
            OLLAMA_DOWN in first.get("error", "")
            and "CYPHER_PROVIDER" in first["error"]
        )
        assert first["results"] == [] and first["query_used"] == cs.QUERY_NOT_AVAILABLE
        ingestor.fetch_read_only.assert_not_called()
        assert OLLAMA_DOWN in (await registry.ask_agent("What does add do?")).get(
            "error", ""
        )

        # Once provider comes up, queries succeed without server restart.
        ollama_up.return_value = True
        second = await registry.query_code_graph("Which functions call add?")
        assert (
            "error" not in second
            and second["query_used"] == GENERATED_QUERY
            and second["results"] == [ROW]
        )


async def test_query_tool_failure_shapes_and_lazy_cypher_generator() -> None:
    # Bad translation is reported in summary without error key; ModelAPIError sets error key.
    cypher_gen = MagicMock()
    cypher_gen.generate = AsyncMock(
        side_effect=ex.LLMGenerationError("model returned prose")
    )
    ing = MagicMock()
    bad_trans = await create_query_tool(ingestor=ing, cypher_gen=cypher_gen).function(
        natural_language_query="Which functions call add?"
    )
    assert bad_trans.error is None and "model returned prose" in bad_trans.summary
    ing.fetch_read_only.assert_not_called()

    with (
        patch.object(llm, "_create_provider_model"),
        patch.object(llm, "Agent") as agent_cls,
    ):
        agent_cls.return_value.run = AsyncMock(
            side_effect=ModelAPIError("llama3.2", "Connection error.")
        )
        api_err = await create_query_tool(
            ingestor=ing, cypher_gen=llm.CypherGenerator()
        ).function(natural_language_query="Which functions call add?")
    assert "Connection error." in (api_err.error or "") and "CYPHER_PROVIDER" in (
        api_err.error or ""
    )
    assert api_err.query_used == cs.QUERY_NOT_AVAILABLE

    # LazyCypherGenerator defers build, reuses across calls, handles repair, and wraps init failures.
    with patch.object(llm, "CypherGenerator") as gen_cls:
        gen_cls.return_value.generate = AsyncMock(return_value="MATCH (n)")
        lazy = llm.LazyCypherGenerator(active_projects=["proj"])
        gen_cls.assert_not_called()
        assert await lazy.generate("q1") == "MATCH (n)"
        assert await lazy.generate("q2") == "MATCH (n)"
        assert await lazy.repair("q", "MATCH (", "syntax error") == "MATCH (n)"
        gen_cls.assert_called_once_with(active_projects=["proj"])
        sent = gen_cls.return_value.generate.await_args.args[0]
        assert "MATCH (" in sent and "syntax error" in sent

    with patch.object(
        llm,
        "CypherGenerator",
        side_effect=ex.LLMGenerationError(ex.LLM_INIT_CYPHER.format(error="down")),
    ):
        lazy_err = llm.LazyCypherGenerator()
        with pytest.raises(ex.CypherModelUnavailableError, match="down"):
            await lazy_err.generate("q")
        with pytest.raises(ex.CypherModelUnavailableError, match="down"):
            await lazy_err.repair("q", "MATCH (", "syntax error")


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
        assert code == exp_code and out == ""
        if exp_err:
            assert exp_err in err

    missing = tmp_path / "missing"
    monkeypatch.setenv(cs.MCPEnvVar.TARGET_REPO_PATH, str(missing))
    with patch.object(srv, "setup_logging"):
        code = _run_cli(AsyncMock(wraps=srv.serve_stdio))
    out, err = capsys.readouterr()
    assert code == 1 and out == "" and str(missing) in err
