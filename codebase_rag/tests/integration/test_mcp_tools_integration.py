from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag.mcp.tools import MCPToolsRegistry

pytestmark = [pytest.mark.anyio, pytest.mark.integration]


@pytest.fixture
def temp_test_repo(tmp_path: Path) -> Path:
    """Create a temporary test repository with sample code."""
    sample_file = tmp_path / "sample.py"
    sample_file.write_text(
        '''def hello_world():
    """Say hello to the world."""
    print("Hello, World!")

class Calculator:
    """Simple calculator class."""

    def add(self, a: int, b: int) -> int:
        """Add two numbers."""
        return a + b
''',
        encoding="utf-8",
    )
    return tmp_path


@pytest.fixture
def mcp_registry(temp_test_repo: Path) -> MCPToolsRegistry:
    """Create MCP tools registry with minimal mocks."""
    mock_ingestor = MagicMock()

    return MCPToolsRegistry(
        project_root=str(temp_test_repo),
        ingestor=mock_ingestor,
    )


class TestMCPToolsIntegration:
    """Integration tests that call real MCP tool handlers (no function mocking)."""

    async def test_read_file_works(self, mcp_registry: MCPToolsRegistry) -> None:
        """Verify read_file tool works without mocking."""
        result = await mcp_registry.read_file("sample.py")

        assert "Error" not in result
        assert "def hello_world()" in result
        assert "class Calculator:" in result

    async def test_get_code_snippet_actual_behavior(
        self, mcp_registry: MCPToolsRegistry
    ) -> None:
        """Test get_code_snippet works correctly after the fix."""
        mcp_registry.ingestor.fetch_all.return_value = [
            {
                "name": "hello_world",
                "start": 1,
                "end": 3,
                "path": "sample.py",
                "docstring": "Say hello to the world.",
            }
        ]

        result = await mcp_registry.get_code_snippet("sample.hello_world")

        assert result["found"] is True
        assert "def hello_world()" in result["source_code"]
        assert result["line_start"] == 1
        assert result["line_end"] == 3

    async def test_list_directory_works(self, mcp_registry: MCPToolsRegistry) -> None:
        """Verify list_directory tool works without mocking."""
        result = await mcp_registry.list_directory(".")

        assert "Error" not in result
        assert "sample.py" in result
