"""A query the database rejects gets one regeneration fed the engine's error (#2361)."""

from __future__ import annotations

import io
from unittest.mock import AsyncMock, MagicMock, patch

import mgclient
import pytest
from pydantic_ai import Tool
from rich.console import Console

from codebase_rag.constants import EG_MEMORY_PATH
from codebase_rag.embedded_graph.connection import EmbeddedConnection
from codebase_rag.prompts import build_cypher_repair_request
from codebase_rag.services.graph_service import is_query_rejection
from codebase_rag.services.llm import CypherGenerator
from codebase_rag.tools.codebase_query import create_query_tool

_LIST_SORT_ERROR = "Comparison is not defined for values of type list."
_QUESTION = "what is this repo about?"
_REJECTED = (
    "MATCH (n) WHERE n.qualified_name STARTS WITH 'proj.' "
    "RETURN n.qualified_name AS qualified_name, labels(n) AS type ORDER BY type;"
)
_REPAIRED = _REJECTED.replace("ORDER BY type", "ORDER BY type[0]")
_ROWS = [{"qualified_name": "proj.mod", "type": ["Module"]}]

_DatabaseError: type[Exception] = mgclient.DatabaseError  # ty: ignore[unresolved-attribute]
_ProgrammingError: type[Exception] = mgclient.ProgrammingError  # ty: ignore[unresolved-attribute]
_OperationalError: type[Exception] = mgclient.OperationalError  # ty: ignore[unresolved-attribute]


def _tool(
    fetch_effects: list[object],
    repaired: str = _REPAIRED,
    project_name: str | None = None,
) -> tuple[Tool, MagicMock, MagicMock]:
    ingestor = MagicMock()
    ingestor.fetch_read_only.side_effect = fetch_effects
    cypher_gen = MagicMock(
        generate=AsyncMock(return_value=_REJECTED),
        repair=AsyncMock(return_value=repaired),
    )
    console = Console(file=io.StringIO(), force_terminal=True, width=200)
    return (
        create_query_tool(
            ingestor, cypher_gen, console=console, project_name=project_name
        ),
        ingestor,
        cypher_gen,
    )


def test_is_query_rejection_across_memgraph_embedded_and_neo4j() -> None:
    assert is_query_rejection(_DatabaseError(_LIST_SORT_ERROR))
    assert is_query_rejection(_ProgrammingError("syntax error"))
    assert not is_query_rejection(_OperationalError("Connection refused"))
    assert not is_query_rejection(TimeoutError())
    assert not is_query_rejection(ValueError("not from engine"))

    with EmbeddedConnection(EG_MEMORY_PATH) as conn:
        for bad_q in ("MATCH (n RETURN n", "MATCH (n) RETURN nodes(n) AS path"):
            with pytest.raises(ValueError) as refused:
                conn.run(bad_q)
            assert is_query_rejection(refused.value), bad_q

    try:
        import neo4j.exceptions as neo_ex
    except ImportError:
        return
    assert is_query_rejection(neo_ex.CypherTypeError())
    assert is_query_rejection(neo_ex.CypherSyntaxError())
    for non_rej in (
        neo_ex.AuthError(),
        neo_ex.TokenExpired(),
        neo_ex.Forbidden(),
        neo_ex.ServiceUnavailable(),
    ):
        assert not is_query_rejection(non_rej)


async def test_rejected_query_retries_once_and_non_rejections_do_not_retry() -> None:
    tool, ingestor, cg = _tool([_DatabaseError(_LIST_SORT_ERROR), _ROWS])
    res = await tool.function(natural_language_query=_QUESTION)
    cg.repair.assert_awaited_once_with(_QUESTION, _REJECTED, _LIST_SORT_ERROR)
    assert [c.args[0] for c in ingestor.fetch_read_only.call_args_list] == [
        _REJECTED,
        _REPAIRED,
    ]
    assert res.query_used == _REPAIRED
    assert res.results == _ROWS

    tool2, _, cg2 = _tool([_OperationalError("connection refused")])
    res2 = await tool2.function(natural_language_query=_QUESTION)
    cg2.repair.assert_not_awaited()
    assert res2.results == []
    assert "connection refused" in res2.summary

    tool3, ing3, cg3 = _tool(
        [_DatabaseError(_LIST_SORT_ERROR), _DatabaseError("still bad")]
    )
    res3 = await tool3.function(natural_language_query=_QUESTION)
    cg3.repair.assert_awaited_once()
    assert ing3.fetch_read_only.call_count == 2
    assert "still bad" in res3.summary


async def test_repaired_query_keeps_project_scope_and_repair_prompt_format() -> None:
    unscoped = "MATCH (n) RETURN n.name AS name ORDER BY name;"
    tool, ingestor, _ = _tool(
        [_DatabaseError(_LIST_SORT_ERROR)], repaired=unscoped, project_name="proj"
    )
    res = await tool.function(natural_language_query=_QUESTION)
    assert ingestor.fetch_read_only.call_count == 1
    assert res.query_used == unscoped
    assert res.error

    gen = CypherGenerator.__new__(CypherGenerator)
    with patch.object(
        CypherGenerator, "generate", AsyncMock(return_value=_REPAIRED)
    ) as generate:
        assert await gen.repair(_QUESTION, _REJECTED, _LIST_SORT_ERROR) == _REPAIRED
    request = generate.await_args.args[0]
    assert request == build_cypher_repair_request(
        _QUESTION, _REJECTED, _LIST_SORT_ERROR
    )
    assert _QUESTION in request
    assert _REJECTED in request
    assert _LIST_SORT_ERROR in request
