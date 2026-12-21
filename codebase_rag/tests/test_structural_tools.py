# Tests for the structural search/replace tool wrappers and their MCP
# registration (#415): guard/error/no-match branches the service tests do
# not reach, plus end-to-end MCP handler delegation.
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import MagicMock

import pytest

if TYPE_CHECKING:
    from codebase_rag.mcp.tools import MCPToolsRegistry

pytest.importorskip("ast_grep_py")

from codebase_rag import constants as cs
from codebase_rag.tools.ast_grep_service import AstGrepService
from codebase_rag.tools.structural_editor import create_structural_editor_tool
from codebase_rag.tools.structural_search import create_structural_search_tool


async def test_structural_search_and_editor_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Search: format match, no-match, unknown language.
    r1 = tmp_path / "basic"
    r1.mkdir()
    (r1 / "a.py").write_text("print(x)\n")
    search = create_structural_search_tool(AstGrepService(str(r1)))
    out = await search.function(pattern="print($A)")
    assert "a.py:1:0" in out
    assert "print(x)" in out

    (r1 / "a.py").write_text("x = 1\n")
    assert await search.function(pattern="print($A)") == cs.AST_GREP_NO_MATCHES.format(
        pattern="print($A)"
    )
    assert "cobol" in await search.function(pattern="print($A)", language="cobol")

    # Search: truncation limit.
    r2 = tmp_path / "trunc"
    r2.mkdir()
    (r2 / "a.py").write_text(
        "".join(f"print({i})\n" for i in range(cs.AST_GREP_MAX_RESULTS + 5))
    )
    trunc_search = create_structural_search_tool(AstGrepService(str(r2)))
    assert cs.AST_GREP_TRUNCATED.format(
        limit=cs.AST_GREP_MAX_RESULTS
    ) in await trunc_search.function(pattern="print($A)")

    # Editor: dry-run leaves file untouched, then apply rewrites it.
    r3 = tmp_path / "edit"
    r3.mkdir()
    target = r3 / "a.py"
    target.write_text("print(x)\n")
    editor = create_structural_editor_tool(AstGrepService(str(r3)))
    dry = await editor.function(pattern="print($A)", rewrite="log($A)", dry_run=True)
    assert "Dry run" in dry
    assert target.read_text() == "print(x)\n"
    await editor.function(pattern="print($A)", rewrite="log($A)", dry_run=False)
    assert "log(x)" in target.read_text()

    # Unavailable guards for both search and editor.
    with monkeypatch.context() as mp:
        mp.setattr("codebase_rag.tools.structural_search.has_ast_grep", lambda: False)
        mp.setattr("codebase_rag.tools.structural_editor.has_ast_grep", lambda: False)
        assert await search.function(pattern="print($A)") == cs.AST_GREP_NOT_AVAILABLE
        assert (
            await editor.function(pattern="print($A)", rewrite="log($A)")
            == cs.AST_GREP_NOT_AVAILABLE
        )


def _registry(root: Path) -> MCPToolsRegistry:
    from codebase_rag.mcp.tools import MCPToolsRegistry

    return MCPToolsRegistry(str(root), MagicMock(), MagicMock())


async def test_mcp_structural_tools_registration_and_handlers(tmp_path: Path) -> None:
    target = tmp_path / "a.py"
    target.write_text("print(x)\n")
    reg = _registry(tmp_path)

    names = {schema.name for schema in reg.get_tool_schemas()}
    assert cs.MCPToolName.STRUCTURAL_SEARCH in names
    assert cs.MCPToolName.STRUCTURAL_REPLACE in names

    assert "a.py:1:0" in await reg.structural_search("print($A)")
    await reg.structural_replace("print($A)", "log($A)", dry_run=False)
    assert "log(x)" in target.read_text()
