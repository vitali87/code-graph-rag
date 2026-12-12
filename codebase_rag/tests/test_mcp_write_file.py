import os
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag.mcp.tools import MCPToolsRegistry

pytestmark = [pytest.mark.anyio]


@pytest.fixture(params=["asyncio"])
def anyio_backend(request: pytest.FixtureRequest) -> str:
    return str(request.param)


@pytest.fixture
def mcp_registry(tmp_path: Path) -> MCPToolsRegistry:
    return MCPToolsRegistry(
        project_root=str(tmp_path), ingestor=MagicMock(), cypher_gen=MagicMock()
    )


async def test_write_file_creates_overwrites_subdirs_unicode_and_large_content(
    mcp_registry: MCPToolsRegistry, tmp_path: Path
) -> None:
    cases = [
        ("test.txt", "Hello, World!"),
        ("subdir/nested/file.txt", "Nested content"),
        ("./relative/path.txt", "relative"),
        ("empty.txt", ""),
        ("unicode.txt", "Hello 世界\nПривет мир\nمرحبا بالعالم\n🎉 Emoji"),
        ("file-with_special@chars.txt", "special"),
        ("file with spaces.txt", "spaces"),
        ("data.json", '{"name": "test", "value": 123}'),
        ("large.txt", "x" * (1024 * 1024)),
    ]
    for rel, content in cases:
        res = await mcp_registry.write_file(rel, content)
        assert "Error:" not in res, (rel, res)
        target = (tmp_path / rel).resolve()
        assert target.exists()
        assert target.read_text(encoding="utf-8") == content

    # Overwrite existing file.
    res_over = await mcp_registry.write_file("test.txt", "Overwritten")
    assert "Error:" not in res_over
    assert (tmp_path / "test.txt").read_text(encoding="utf-8") == "Overwritten"


async def test_write_file_blocks_traversal_and_readonly_directory(
    mcp_registry: MCPToolsRegistry, tmp_path: Path
) -> None:
    res = await mcp_registry.write_file("../../../etc/malicious.txt", "bad")
    assert "Error:" in res or "denied" in res.lower() or "Security" in res
    assert not (tmp_path.parent.parent.parent / "etc" / "malicious.txt").exists()

    if os.name != "nt" and not (hasattr(os, "getuid") and os.getuid() == 0):
        ro = tmp_path / "readonly"
        ro.mkdir()
        ro.chmod(0o444)
        try:
            res_ro = await mcp_registry.write_file("readonly/file.txt", "content")
            assert "Error:" in res_ro
        finally:
            ro.chmod(0o755)
