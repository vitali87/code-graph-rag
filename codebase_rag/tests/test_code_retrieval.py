from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from codebase_rag.schemas import CodeSnippet
from codebase_rag.tools.code_retrieval import CodeRetriever, create_code_retrieval_tool


@pytest.mark.asyncio
async def test_retriever_init_query_not_found_and_ingestor_error() -> None:
    mock_ingestor = MagicMock()
    retriever = CodeRetriever("/tmp/project", mock_ingestor)
    assert retriever.project_root == Path("/tmp/project").resolve()
    assert retriever.ingestor is mock_ingestor

    mock_ingestor.fetch_all.return_value = []
    missing = await retriever.find_code_snippet("module.func")
    assert missing.found is False
    assert missing.error_message == "Entity not found in graph."
    assert missing.qualified_name == "module.func"
    query, params = mock_ingestor.fetch_all.call_args[0][:2]
    assert "qualified_name" in query
    assert params == {"qn": "module.func"}

    mock_ingestor.fetch_all.side_effect = RuntimeError("Database error")
    err = await retriever.find_code_snippet("module.func")
    assert err.found is False
    assert err.error_message is not None
    assert "Database error" in err.error_message


@pytest.mark.asyncio
async def test_find_code_snippet_rejects_bad_paths_and_missing_lines() -> None:
    mock_ingestor = MagicMock()
    retriever = CodeRetriever("/tmp/project", mock_ingestor)

    for bad_path in (None, "", "   ", 123, {"path": "module.py"}):
        mock_ingestor.fetch_all.return_value = [
            {"path": bad_path, "start": 1, "end": 1, "name": "func"}
        ]
        res = await retriever.find_code_snippet("module.func")
        assert res.found is False
        assert res.error_message is not None
        assert "missing location data" in res.error_message, bad_path

    for row in (
        {"path": "src/mod.py", "start": None, "end": 10, "name": "func"},
        {"path": "src/mod.py", "start": 1, "end": None, "name": "func"},
    ):
        mock_ingestor.fetch_all.return_value = [row]
        assert (await retriever.find_code_snippet("module.func")).found is False


@pytest.mark.asyncio
async def test_find_code_snippet_rejects_invalid_ranges_and_root_escape(
    tmp_path: Path,
) -> None:
    project_root = tmp_path / "project"
    project_root.mkdir()
    (project_root / "module.py").write_text("line1\nline2\n", encoding="utf-8")
    outside_file = tmp_path / "outside.py"
    outside_file.write_text("secret\n", encoding="utf-8")
    mock_ingestor = MagicMock()
    retriever = CodeRetriever(str(project_root), mock_ingestor)

    for start_line, end_line in (
        (-1, 2),
        (2, -1),
        (3, 2),
        (True, 2),
        (1, False),
        (1, 3),
    ):
        mock_ingestor.fetch_all.return_value = [
            {"path": "module.py", "start": start_line, "end": end_line, "name": "func"}
        ]
        res = await retriever.find_code_snippet("module.func")
        assert res.found is False
        assert res.source_code == ""
        assert res.error_message is not None
        assert "missing location data" in res.error_message

    for bad_path in (str(outside_file), "../outside.py"):
        mock_ingestor.fetch_all.return_value = [
            {"path": bad_path, "start": 1, "end": 1, "name": "func"}
        ]
        res = await retriever.find_code_snippet("module.func")
        assert res.found is False
        assert res.source_code == ""
        assert res.error_message is not None
        assert "missing location data" in res.error_message


@pytest.mark.asyncio
async def test_create_code_retrieval_tool_wiring() -> None:
    mock_retriever = MagicMock(spec=CodeRetriever)
    mock_retriever.find_code_snippet = AsyncMock(
        return_value=CodeSnippet(
            qualified_name="test.func",
            source_code="def func(): pass",
            file_path="test.py",
            line_start=1,
            line_end=1,
        )
    )
    tool = create_code_retrieval_tool(mock_retriever)
    assert tool is not None
    assert tool.description is not None
    assert "qualified name" in tool.description.lower()
    result = await tool.function("test.func")
    mock_retriever.find_code_snippet.assert_called_once_with("test.func")
    assert result.qualified_name == "test.func"
