from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import tool_errors as te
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


async def test_read_file_full_paginated_large_and_unicode(
    mcp_registry: MCPToolsRegistry, tmp_path: Path
) -> None:
    sample = tmp_path / "test_file.txt"
    sample_content = "\n".join(f"Line {i}" for i in range(1, 101))
    sample.write_text(sample_content, encoding="utf-8")

    # Full read, offset-only, limit-only, offset+limit, zero offset.
    assert await mcp_registry.read_file("test_file.txt") == sample_content

    off_only = await mcp_registry.read_file("test_file.txt", offset=10)
    assert (
        off_only.splitlines()[:2] == ["# Lines 11-100 of 100", "Line 11"]
        and "Line 100" in off_only
    )

    lim_only = await mcp_registry.read_file("test_file.txt", limit=10)
    lim_lines = lim_only.splitlines()
    assert (
        lim_lines[0] == "# Lines 1-10 of 100"
        and lim_lines[1] == "Line 1"
        and lim_lines[10] == "Line 10"
        and "Line 11" not in lim_only
    )

    window = await mcp_registry.read_file("test_file.txt", offset=20, limit=10)
    w_lines = window.splitlines()
    assert (
        w_lines[0] == "# Lines 21-30 of 100"
        and w_lines[1] == "Line 21"
        and w_lines[10] == "Line 30"
    )
    assert "Line 20" not in window and "Line 31" not in window

    zero = await mcp_registry.read_file("test_file.txt", offset=0, limit=5)
    assert (
        zero.splitlines()[0] == "# Lines 1-5 of 100"
        and zero.splitlines()[5] == "Line 5"
    )

    # Empty, single-line, unicode, and 10k-line middle/tail reads.
    (tmp_path / "empty.txt").write_text("", encoding="utf-8")
    assert (await mcp_registry.read_file("empty.txt", offset=0, limit=10)).splitlines()[
        0
    ] == "# Lines 1-0 of 0"

    (tmp_path / "single.txt").write_text("Only one line", encoding="utf-8")
    assert (
        await mcp_registry.read_file("single.txt", offset=0, limit=10)
    ).splitlines() == ["# Lines 1-1 of 1", "Only one line"]

    (tmp_path / "unicode.txt").write_text(
        "\n".join(["Hello 世界", "Привет мир", "مرحبا بالعالم", "🎉 Emoji line"]),
        encoding="utf-8",
    )
    uni = await mcp_registry.read_file("unicode.txt", offset=1, limit=2)
    assert "Привет мир" in uni and "مرحبا بالعالم" in uni and "Hello 世界" not in uni

    large = tmp_path / "large_file.txt"
    large.write_text(
        "".join(f"This is line {i} with some content\n" for i in range(1, 10001)),
        encoding="utf-8",
    )
    mid = await mcp_registry.read_file("large_file.txt", offset=5000, limit=10)
    assert (
        mid.splitlines()[0] == "# Lines 5001-5010 of 10000"
        and "This is line 5001" in mid
        and "line 1 " not in mid
    )
    tail = await mcp_registry.read_file("large_file.txt", offset=9995, limit=10)
    assert "Lines 9996-10000" in tail.splitlines()[0] and "This is line 10000" in tail


async def test_read_file_errors_and_path_traversal(
    mcp_registry: MCPToolsRegistry, tmp_path: Path
) -> None:
    (tmp_path / "test_file.txt").write_text(
        "\n".join(f"Line {i}" for i in range(1, 101)), encoding="utf-8"
    )

    past_end = await mcp_registry.read_file("test_file.txt", offset=150)
    assert isinstance(past_end, te.ToolFailure)
    assert past_end == "Error: offset 150 is past the end of test_file.txt (100 lines)"

    assert "Error:" in await mcp_registry.read_file(
        "nonexistent.txt", offset=0, limit=10
    )

    secret = tmp_path.parent / "secret_read_test.txt"
    secret.write_text("TOP SECRET", encoding="utf-8")
    try:
        for path in (str(secret), f"../{secret.name}"):
            res = await mcp_registry.read_file(path, offset=0, limit=5)
            assert "TOP SECRET" not in res and "outside of project root" in res
    finally:
        secret.unlink(missing_ok=True)
