"""A service can select a project but cannot widen a workspace."""

import asyncio
import inspect
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag import cypher_queries as cq
from codebase_rag.mcp.tools import _READS_THE_GRAPH, MCPToolsRegistry
from codebase_rag.tests.test_database_schema import _build, _db
from codebase_rag.tests.test_deployment_linking import _CAPTURE, _stack
from codebase_rag.workspaces import WorkspaceConfig, WorkspaceRepo


@pytest.mark.anyio
async def test_service_selectors_and_read_only_deployment_tools(tmp_path: Path) -> None:
    with _db(tmp_path) as db:
        _stack(tmp_path, db)
        tools = MCPToolsRegistry(
            project_root=str(tmp_path / "infra"), ingestor=db, cypher_gen=MagicMock()
        )
        endpoints, _ = tools.get_tool_handler("endpoints")
        schemas = {s.name: s.inputSchema for s in tools.get_tool_schemas()}
        for name in cs.MCP_DEPLOYMENT_TOOLS:
            assert name in cs.MCP_READ_ONLY_TOOLS
            assert {"service", "project"} <= schemas[name]["properties"].keys()
        assert cs.MCP_SERVICE_SCOPED_TOOLS <= _READS_THE_GRAPH
        assert {
            name
            for name, schema in schemas.items()
            if "service" in schema["properties"]
        } == cs.MCP_SERVICE_SCOPED_TOOLS
        for tool, schema in schemas.items():
            if "service" in schema["properties"]:
                handler = tools.get_tool_handler(tool)
                assert handler and "service" in inspect.signature(handler[0]).parameters
                assert tool in cs.MCP_READ_ONLY_TOOLS
        assert [u["name"] for u in await tools.services(project="infra")] == [
            "api",
            "ui",
        ]
        assert await endpoints(service="api") == await tools.endpoints(
            project="backend"
        )
        assert await endpoints(service="api")
        api, ui = await asyncio.gather(
            endpoints(service="api"), endpoints(service="ui")
        )
        assert api == await endpoints("backend")
        assert api and not ui
        assert "error" in await endpoints(service="missing")
        assert await tools.endpoints(project="backend") == api
        definition = await tools.config_definitions("RATE_LIMIT", service="api")
        assert definition[0]["services"] == ["service::infra::api"]
        assert "value" not in definition[0]
        readers = await tools.config_readers("RATE_LIMIT", service="api")
        assert [r["caller"] for r in readers] == ["backend.server.limit"]
        assert await tools.unresolved_config(service="api") == []
        missing = await tools.unresolved_config(
            service="ui", environment="compose:default"
        )
        assert [r["key"] for r in missing] == ["RATE_LIMIT"]
        assert len((await tools.topology(project="infra"))["edges"]) == 2
        assert "error" in await tools.services(project="infra", service="api")
        assert "error" in await tools.config_readers("X", service="absent")
        assert "error" in await endpoints(service="absent")
        assert "error" in await tools.unresolved_config(project="missing")
        _build(
            tmp_path / "extra",
            db,
            "extra",
            _CAPTURE,
            {"compose.yml": "services:\n  api: {image: other}\n"},
        )
        assert "ambiguous" in (await tools.services(service="api"))["error"]
        assert await tools.services(
            service="service::infra::api"
        ) == await tools.services(project="backend")


@pytest.mark.anyio
async def test_service_cannot_route_a_read_outside_a_workspace(tmp_path: Path) -> None:
    with _db(tmp_path) as db:
        _stack(tmp_path, db)
        workspace = WorkspaceConfig(
            name="ws",
            repos=[
                WorkspaceRepo(path=str(tmp_path / p), project_name=p)
                for p in ("infra", "backend")
            ],
        )
        tools = MCPToolsRegistry(
            project_root=str(tmp_path / "infra"),
            ingestor=db,
            cypher_gen=MagicMock(),
            workspace=workspace,
        )
        endpoints, _ = tools.get_tool_handler("endpoints")
        assert "error" in await endpoints(service="ui")
        assert "error" in await tools.config_readers(
            "TOKEN", service="service::infra::ui"
        )
        readers = await tools.config_readers("TOKEN", project="infra")
        assert [r["project"] for r in readers] == ["backend"]
        network = await tools.topology(project="infra")
        assert network["edges"] == []
        assert [s["name"] for s in network["services"]] == ["api"]
        assert await endpoints(service="api")
        db.execute_write(
            cq.CYPHER_MARK_PROJECT_INCOMPLETE,
            {"project_name": "infra", "run_id": "busy", "writing": True},
        )
        assert "error" in await endpoints(service="api")
        assert "error" in await tools.config_definitions("TOKEN", project="backend")
