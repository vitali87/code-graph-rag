from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag.mcp.tools import MCPToolsRegistry
from codebase_rag.schemas import EditResult

pytestmark = [pytest.mark.anyio]


@pytest.fixture
def mcp_registry(tmp_path: Path) -> MCPToolsRegistry:
    registry = MCPToolsRegistry(project_root=str(tmp_path), ingestor=MagicMock())
    registry.file_editor = MagicMock()
    return registry


async def test_surgical_replace_forwards_arguments_and_returns_tool_output(
    mcp_registry: MCPToolsRegistry,
) -> None:
    mock_func = mcp_registry.file_editor.apply_code_block
    assert isinstance(mock_func, MagicMock)

    for path, target, replacement in [
        ("sample.py", '    print("Hello, World!")', '    print("Hello, Universe!")'),
        ("unicode.py", 'print("Hello 世界")', 'print("你好 世界")'),
        ("subdir/module.py", "def func():", ""),
    ]:
        mock_func.reset_mock()
        mock_func.return_value = EditResult(file_path=path, success=True)
        res = await mcp_registry.surgical_replace_code(path, target, replacement)
        assert "Error:" not in res
        assert "replacement" in res.lower()
        mock_func.assert_called_once_with(path, target, replacement)


async def test_surgical_replace_propagates_errors_and_catches_exceptions(
    mcp_registry: MCPToolsRegistry,
) -> None:
    mock_func = mcp_registry.file_editor.apply_code_block
    assert isinstance(mock_func, MagicMock)

    for err_msg in (
        "Error: File not found: nonexistent.py",
        "Error: Target code not found in file",
        "Error: Security risk - path traversal detected",
    ):
        mock_func.return_value = EditResult(
            file_path="f.py", success=False, error_message=err_msg
        )
        res = await mcp_registry.surgical_replace_code("f.py", "old", "new")
        assert "Error:" in res

    mock_func.side_effect = Exception("Permission denied")
    res_exc = await mcp_registry.surgical_replace_code(
        "sample.py", "target", "replacement"
    )
    assert "Error:" in res_exc
