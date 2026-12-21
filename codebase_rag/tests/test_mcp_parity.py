"""MCP exposure of `find_duplicate_code` and `get_function_source` (issue #1342)."""

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from codebase_rag import constants as cs
from codebase_rag.mcp.tools import MCPToolsRegistry
from codebase_rag.tools import tool_descriptions as td
from codebase_rag.utils.path_utils import derive_project_name

pytestmark = [pytest.mark.anyio]


@pytest.fixture
def mcp_registry(tmp_path: Path) -> MCPToolsRegistry:
    (tmp_path / "app.py").write_text("def main(): pass\n", encoding="utf-8")
    return MCPToolsRegistry(
        project_root=str(tmp_path), ingestor=MagicMock(), cypher_gen=MagicMock()
    )


def _schema(registry: MCPToolsRegistry, name: str):
    return next((s for s in registry.get_tool_schemas() if s.name == name), None)


async def test_find_duplicate_code_and_get_function_source_exposure_and_dispatch(
    mcp_registry: MCPToolsRegistry,
) -> None:
    # find_duplicate_code schema, dispatch, arg forwarding, and CLI-matching defaults.
    dup_schema = _schema(mcp_registry, cs.MCPToolName.FIND_DUPLICATE_CODE)
    assert dup_schema is not None
    assert dup_schema.description == td.MCP_TOOLS[cs.MCPToolName.FIND_DUPLICATE_CODE]
    assert "duplicat" in dup_schema.description.lower()
    assert dup_schema.inputSchema["required"] == []
    assert {
        cs.MCPParamName.THRESHOLD,
        cs.MCPParamName.MIN_SIZE,
        cs.MCPParamName.LIMIT,
        cs.MCPParamName.PROJECT,
    } <= set(dup_schema.inputSchema["properties"])
    entry = mcp_registry.get_tool_handler(cs.MCPToolName.FIND_DUPLICATE_CODE)
    assert entry is not None
    assert callable(entry[0])
    assert entry[1] is False

    mcp_registry._find_duplicates_tool = MagicMock()
    mcp_registry._find_duplicates_tool.function = AsyncMock(
        return_value="2 duplicate groups"
    )
    assert await mcp_registry.find_duplicate_code() == "2 duplicate groups"
    mcp_registry._find_duplicates_tool.function.assert_awaited_once_with(
        project=derive_project_name(Path(mcp_registry.project_root)),
        threshold=cs.DUPLICATES_DEFAULT_THRESHOLD,
        min_size=cs.DUPLICATES_DEFAULT_MIN_NODES,
        limit=cs.DUPLICATES_DEFAULT_GROUP_LIMIT,
        include_generated=False,
    )
    mcp_registry._find_duplicates_tool.function.reset_mock()
    await mcp_registry.find_duplicate_code(
        project="proj", threshold=0.5, min_size=7, limit=3, include_generated=True
    )
    mcp_registry._find_duplicates_tool.function.assert_awaited_once_with(
        project="proj", threshold=0.5, min_size=7, limit=3, include_generated=True
    )

    # get_function_source schema, dispatch, and node_id forwarding.
    src_schema = _schema(mcp_registry, cs.MCPToolName.GET_FUNCTION_SOURCE)
    assert src_schema is not None
    assert src_schema.description == td.MCP_TOOLS[cs.MCPToolName.GET_FUNCTION_SOURCE]
    assert "source" in src_schema.description.lower()
    assert src_schema.inputSchema["required"] == []
    props = src_schema.inputSchema["properties"]
    assert props[cs.MCPParamName.NODE_ID]["type"] == cs.MCPSchemaType.INTEGER
    assert props[cs.MCPParamName.QUALIFIED_NAME]["type"] == cs.MCPSchemaType.STRING
    src_entry = mcp_registry.get_tool_handler(cs.MCPToolName.GET_FUNCTION_SOURCE)
    assert src_entry is not None
    assert callable(src_entry[0])
    assert src_entry[1] is False

    mcp_registry._function_source_tool = MagicMock()
    mcp_registry._function_source_tool.function = AsyncMock(return_value="def f(): ...")
    assert await mcp_registry.get_function_source(node_id=42) == "def f(): ..."
    mcp_registry._function_source_tool.function.assert_awaited_once_with(node_id=42)


async def test_graph_reads_hold_and_release_ingestor_lock(
    mcp_registry: MCPToolsRegistry,
) -> None:
    held: list[tuple[str, bool]] = []

    async def _probe_dup(**_kw: object) -> str:
        held.append(("dup", mcp_registry._ingestor_lock.locked()))
        return "no duplicates"

    async def _probe_src(**_kw: object) -> str:
        held.append(("src", mcp_registry._ingestor_lock.locked()))
        return "def f(): ..."

    mcp_registry._find_duplicates_tool = MagicMock()
    mcp_registry._find_duplicates_tool.function = _probe_dup
    mcp_registry._function_source_tool = MagicMock()
    mcp_registry._function_source_tool.function = _probe_src

    await mcp_registry.find_duplicate_code()
    assert not mcp_registry._ingestor_lock.locked()
    await mcp_registry.get_function_source(node_id=1)
    assert not mcp_registry._ingestor_lock.locked()
    assert held == [("dup", True), ("src", True)]


def test_deliberate_mcp_absences_and_agent_toolset_preserved(
    mcp_registry: MCPToolsRegistry,
) -> None:
    for absent in ("web_search", "research", "execute_shell"):
        assert _schema(mcp_registry, absent) is None

    with patch("codebase_rag.mcp.tools.create_rag_orchestrator") as mock_create:
        mock_create.return_value = (MagicMock(), MagicMock())
        _ = mcp_registry.rag_agent
    names = {getattr(t, "name", None) for t in mock_create.call_args.kwargs["tools"]}
    assert td.AgenticToolName.GET_FUNCTION_SOURCE in names


async def test_generated_code_is_opt_in_for_mcp_reports(
    mcp_registry: MCPToolsRegistry,
) -> None:
    for tool in (
        cs.MCPToolName.FIND_DUPLICATE_CODE,
        cs.MCPToolName.DEAD_CODE,
        cs.MCPToolName.CHECK,
    ):
        schema = _schema(mcp_registry, tool)
        assert schema is not None
        option = cs.MCPParamName.INCLUDE_GENERATED
        assert schema.inputSchema["properties"][option]["type"] == "boolean"
        assert option not in schema.inputSchema["required"]

    mcp_registry.ingestor.list_projects.return_value = ["proj"]
    with patch.object(mcp_registry, "_run_dead_code", return_value={}) as dead:
        await mcp_registry.dead_code(project="proj")
        await mcp_registry.dead_code(project="proj", include_generated=True)
        assert [call.args[-1] for call in dead.call_args_list] == [False, True]

    with patch.object(mcp_registry, "_run_check_sync", return_value={}) as check:
        await mcp_registry.check(project="proj")
        await mcp_registry.check(project="proj", include_generated=True)
        assert [call.args[-1] for call in check.call_args_list] == [False, True]
