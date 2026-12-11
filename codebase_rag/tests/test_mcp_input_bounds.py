"""MCP tools answer out-of-range input and unknown symbols cleanly (issue #3244)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import jsonschema
import pytest

from codebase_rag import constants as cs
from codebase_rag import graph_query
from codebase_rag import tool_errors as te
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.mcp.server import _reports_failure
from codebase_rag.mcp.tools import MCPToolsRegistry
from codebase_rag.parser_loader import load_parsers
from codebase_rag.types_defs import PropertyDict, ResultRow
from codebase_rag.utils.path_utils import derive_project_name
from evals.cgr_graph import _StatefulIngestor

pytestmark = [pytest.mark.anyio]

A_TS = (
    "export function f(x: number): number {\n  return x + 1;\n}\n\n"
    "export function g(): number {\n  return f(1);\n}\n"
)


@pytest.fixture(params=["asyncio"])
def anyio_backend(request: pytest.FixtureRequest) -> str:
    return str(request.param)


def _registry(root: Path) -> MCPToolsRegistry:
    (root / "web").mkdir(parents=True, exist_ok=True)
    (root / "web/a.ts").write_text(A_TS, encoding="utf-8")
    project = derive_project_name(root)
    store = _StatefulIngestor()
    parsers, queries = load_parsers()
    GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name=project,
    ).run(force=True)
    ingestor = MagicMock()
    ingestor.fetch_all = store.fetch_all
    ingestor.list_projects.return_value = [project]
    return MCPToolsRegistry(
        project_root=str(root), ingestor=ingestor, cypher_gen=MagicMock()
    )


async def test_read_file_input_bounds_and_schema(temp_repo: Path) -> None:
    registry = _registry(temp_repo)
    (schema_obj,) = [
        s for s in registry.get_tool_schemas() if s.name == cs.MCPToolName.READ_FILE
    ]
    schema = {**schema_obj.inputSchema}
    for bad in ({"offset": -1}, {"limit": 0}):
        with pytest.raises(jsonschema.ValidationError):
            jsonschema.validate({"file_path": "web/a.ts", **bad}, schema)
    jsonschema.validate({"file_path": "web/a.ts", "offset": 0, "limit": 1}, schema)

    for args, msg in [
        ({"offset": -1}, "offset -1 is negative"),
        ({"limit": -1}, "limit -1 is not positive"),
        ({"limit": 0}, "limit 0 is not positive"),
        ({"offset": 1000}, "offset 1000 is past the end of web/a.ts (7 lines)"),
        ({"offset": 7, "limit": 2}, "offset 7 is past the end of web/a.ts (7 lines)"),
        (
            {"offset": 10**20, "limit": 1},
            f"offset {10**20} is past the end of web/a.ts (7 lines)",
        ),
    ]:
        res = await registry.read_file("web/a.ts", **args)
        assert isinstance(res, te.ToolFailure) and str(res) == f"Error: {msg}"

    for args, header in [
        ({"offset": 2, "limit": 3}, "# Lines 3-5 of 7\n"),
        ({"offset": 6}, "# Lines 7-7 of 7\n"),
        ({"offset": 5, "limit": 100}, "# Lines 6-7 of 7\n"),
    ]:
        ok = await registry.read_file("web/a.ts", **args)
        assert not isinstance(ok, te.ToolFailure) and ok.startswith(header)

    (temp_repo / "empty.ts").write_text("", encoding="utf-8")
    empty_past = await registry.read_file("empty.ts", offset=1, limit=5)
    assert (
        isinstance(empty_past, te.ToolFailure)
        and str(empty_past) == "Error: offset 1 is past the end of empty.ts (0 lines)"
    )
    assert not isinstance(
        await registry.read_file("empty.ts", offset=0, limit=5), te.ToolFailure
    )


async def test_resolve_out_of_range_and_valid_line(temp_repo: Path) -> None:
    registry = _registry(temp_repo)
    huge = await registry.resolve("web/a.ts:99999999999999999999")
    assert isinstance(huge, dict) and _reports_failure(huge)
    assert (
        huge[cs.DICT_KEY_ERROR]
        == "Line 99999999999999999999 of web/a.ts is out of range."
    )

    def fetch_guard(_query: str, params: PropertyDict | None = None) -> list[ResultRow]:
        for value in (params or {}).values():
            if isinstance(value, int) and value > 2**63 - 1:
                raise OverflowError("int too big to convert")
        return []

    assert graph_query.resolve(fetch_guard, "p", "web/a.ts:99999999999999999999") == []

    valid = await registry.resolve("web/a.ts:2")
    assert isinstance(valid, list) and [
        r["qualified_name"].rsplit(".", 1)[-1] for r in valid
    ] == ["f"]


async def test_structural_search_matcherless_patterns_and_valid_match(
    temp_repo: Path,
) -> None:
    pytest.importorskip("ast_grep_py")
    registry = _registry(temp_repo)
    for pattern, cause in [
        ("", "No AST root is detected"),
        ("   ", "No AST root is detected"),
        ("$$$", "Standalone multi meta variable"),
    ]:
        text = str(
            await registry.structural_search(pattern=pattern, language="typescript")
        )
        assert (
            cause in text and "Stack backtrace" not in text and "\n" not in text.strip()
        )
    assert "f(1)" in str(
        await registry.structural_search(pattern="f($X)", language="typescript")
    )


async def test_unknown_symbol_refusal_consistency(temp_repo: Path) -> None:
    registry = _registry(temp_repo)
    project = derive_project_name(temp_repo)

    known = await registry.definition(f"{project}.web.a.f")
    assert (
        isinstance(known, dict)
        and not _reports_failure(known)
        and known["found"] is True
    )

    definition = await registry.definition("no.such.symbol")
    callers = await registry.callers("no.such.symbol")
    assert isinstance(definition, dict) and isinstance(callers, dict)
    assert _reports_failure(definition) and _reports_failure(callers)
    assert (
        definition[cs.DICT_KEY_ERROR] == callers[cs.DICT_KEY_ERROR]
        and definition["found"] is False
    )

    registry._code_tool = MagicMock()

    async def not_found(qualified_name: str) -> MagicMock:
        return MagicMock(
            model_dump=lambda: {
                "qualified_name": qualified_name,
                "source_code": "",
                "file_path": "",
                "line_start": 0,
                "line_end": 0,
                "found": False,
                "error_message": te.CODE_ENTITY_NOT_FOUND,
            }
        )

    registry._code_tool.function = not_found
    snip = await registry.get_code_snippet("no.such.symbol")
    assert (
        _reports_failure(snip)
        and snip.get(cs.DICT_KEY_ERROR) == callers[cs.DICT_KEY_ERROR]
        and snip["found"] is False
    )
