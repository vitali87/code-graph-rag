from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from codebase_rag.mcp.tools import MCPToolsRegistry

pytestmark = [pytest.mark.anyio]


@pytest.fixture(params=["asyncio"])
def anyio_backend(request: pytest.FixtureRequest) -> str:
    return str(request.param)


@pytest.fixture
def mcp_registry(tmp_path: Path) -> MCPToolsRegistry:
    registry = MCPToolsRegistry(
        project_root=str(tmp_path), ingestor=MagicMock(), cypher_gen=MagicMock()
    )
    registry._file_editor_tool = MagicMock()
    registry._file_editor_tool.function = AsyncMock()
    return registry


async def test_surgical_replace_forwards_arguments_and_returns_tool_output(
    mcp_registry: MCPToolsRegistry,
) -> None:
    mock_func = mcp_registry._file_editor_tool.function
    assert isinstance(mock_func, AsyncMock)
    mock_func.return_value = "Successfully replaced code in sample.py"

    for path, target, replacement in [
        ("sample.py", '    print("Hello, World!")', '    print("Hello, Universe!")'),
        ("unicode.py", 'print("Hello 世界")', 'print("你好 世界")'),
        ("subdir/module.py", "def func():", ""),
    ]:
        mock_func.reset_mock()
        res = await mcp_registry.surgical_replace_code(path, target, replacement)
        assert "Error:" not in res
        assert "replaced" in res.lower()
        mock_func.assert_called_once_with(
            file_path=path, target_code=target, replacement_code=replacement
        )


async def test_surgical_replace_propagates_errors_and_catches_exceptions(
    mcp_registry: MCPToolsRegistry,
) -> None:
    mock_func = mcp_registry._file_editor_tool.function
    assert isinstance(mock_func, AsyncMock)

    for err_msg in (
        "Error: File not found: nonexistent.py",
        "Error: Target code not found in file",
        "Error: Security risk - path traversal detected",
    ):
        mock_func.return_value = err_msg
        res = await mcp_registry.surgical_replace_code("f.py", "old", "new")
        assert "Error:" in res

    mock_func.side_effect = Exception("Permission denied")
    res_exc = await mcp_registry.surgical_replace_code(
        "sample.py", "target", "replacement"
    )
    assert "Error:" in res_exc
