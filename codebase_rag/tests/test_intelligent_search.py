"""Hybrid plans use a single project and keep the evidence for each hop."""

from collections.abc import Iterator
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.graph_dialects import DIALECT_SQLITE, get_dialect
from codebase_rag.mcp.tools import MCPToolsRegistry
from codebase_rag.services.graph_service import MemgraphIngestor
from codebase_rag.tools.intelligent_retrieval import SearchResult
from codebase_rag.types_defs import RetrievalHopInput

_PAY = "shop.order.pay"
_CHECKOUT = "shop.web.checkout"
_TEST = "shop.test_order.test_card"
_GRAPH: list[RetrievalHopInput] = [
    {"step": 1, "type": "graph", "query": "resolve pay"},
    {"step": 2, "type": "graph", "query": "callers", "extract": "entity_ids"},
    {"step": 3, "type": "graph", "query": "tests_reaching"},
]


@pytest.fixture
def store(tmp_path: Path) -> Iterator[MemgraphIngestor]:
    with MemgraphIngestor(
        host="unused",
        port=0,
        dialect=get_dialect(DIALECT_SQLITE),
        sqlite_path=str(tmp_path / "shop.sqlite"),
    ) as graph:
        for name in ("shop", "shop.private"):
            graph.ensure_node_batch("Project", {"name": name})
        for qn in (_PAY, _CHECKOUT, _TEST, "shop.private.card.pay"):
            _, module, name = qn.rsplit(".", 2)
            graph.ensure_node_batch(
                "Function",
                {
                    "qualified_name": qn,
                    "path": f"{module}.py",
                    "name": name,
                    "start_line": 1,
                    "end_line": 2,
                },
            )
        for caller, callee in (
            (_TEST, _CHECKOUT),
            (_CHECKOUT, _PAY),
            ("shop.private.card.pay", _PAY),
        ):
            graph.ensure_relationship_batch(
                ("Function", "qualified_name", caller),
                "CALLS",
                ("Function", "qualified_name", callee),
                {"line": 2},
            )
        graph.flush_all()
        yield graph


@pytest.fixture
def registry(store: MemgraphIngestor, tmp_path: Path) -> MCPToolsRegistry:
    return MCPToolsRegistry(
        project_root=str(tmp_path), ingestor=store, cypher_gen=MagicMock()
    )


async def test_plan_is_a_read_only_mcp_tool_with_a_three_step_trail(
    registry: MCPToolsRegistry,
) -> None:
    meta = registry.get_tool_handler("intelligent_code_search")
    assert meta is not None
    handler, as_json = meta
    assert as_json
    assert "intelligent_code_search" in cs.MCP_READ_ONLY_TOOLS
    response = await handler(
        natural_language_query="Which tests cover payment?", project="shop", plan=_GRAPH
    )
    assert isinstance(response, dict)
    assert response["status"] == "complete"
    assert [r["qualified_name"] for r in response["final"]] == [_TEST]
    assert [(r["qualified_name"], r["steps"]) for r in response["merged"]] == [
        (_PAY, [1]),
        (_CHECKOUT, [2]),
        (_TEST, [3]),
    ]
    hops = response["hops"]
    assert hops[1]["depends_on"] == [1]
    assert hops[1]["extracted"] == [hops[1]["results"][0]["node_id"]]
    assert isinstance(hops[1]["extracted"][0], int)
    assert hops[2]["results"][0]["via"] == [_CHECKOUT]


def _vectors(store: MemgraphIngestor) -> MagicMock:
    names = store.fetch_all(
        "MATCH (n:Function) RETURN n.qualified_name AS qn, id(n) AS node_id"
    )
    ids = {row["qn"]: row["node_id"] for row in names}
    # A dotted sibling, an obsolete vector and an allowed hit in another file
    # must not sneak past a small top_k before the requested file is considered.
    return MagicMock(
        return_value=[
            {
                "qualified_name": "shop.private.card.pay",
                "score": 1.0,
                "node_id": ids["shop.private.card.pay"],
            },
            {"qualified_name": _CHECKOUT, "score": 0.99, "node_id": ids[_PAY]},
            {"qualified_name": _TEST, "score": 0.96, "node_id": ids[_TEST]},
            {"qualified_name": _CHECKOUT, "score": 0.91, "node_id": ids[_CHECKOUT]},
            {"qualified_name": _PAY, "score": 0.83, "node_id": ids[_PAY]},
        ]
    )


@pytest.fixture
def vectors(store: MemgraphIngestor, monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    from codebase_rag.tools import intelligent_retrieval

    results = _vectors(store)
    monkeypatch.setattr(
        intelligent_retrieval, "has_semantic_dependencies", lambda: True
    )
    monkeypatch.setattr(intelligent_retrieval, "semantic_matches", results)
    return results


@pytest.mark.parametrize("extract", ["entity_ids", "file_paths"])
async def test_graph_to_semantic_filters_before_limiting_and_preserves_provenance(
    registry: MCPToolsRegistry, vectors: MagicMock, extract: str
) -> None:
    result = SearchResult.model_validate(
        await registry.intelligent_code_search(
            "checkout",
            project="shop",
            top_k=1,
            plan=[
                {"step": 1, "type": "graph", "query": "pay"},
                {"step": 2, "type": "graph", "query": "callers", "extract": extract},
                {"step": 3, "type": "semantic", "query": "charge a card"},
            ],
        )
    )
    assert result.status == "complete"
    assert [(h.qualified_name, h.score) for h in result.final] == [(_CHECKOUT, 0.91)]
    assert result.merged[1].steps == [2, 3]
    assert result.hops[1].results[0].steps == [2]
    assert vectors.call_args.kwargs["project"] == "shop"


async def test_semantic_seed_early_stop_and_explicit_symbol_context(
    registry: MCPToolsRegistry,
    vectors: MagicMock,
) -> None:
    response = SearchResult.model_validate(
        await registry.intelligent_code_search(
            "payment",
            project="shop",
            confidence=0.99,
            stop_conditions=["confidence>0.85"],
            plan=[
                {"step": 1, "type": "graph", "query": "pay"},
                {"step": 2, "type": "semantic", "query": "charge"},
                {"step": 3, "type": "graph", "query": "callees"},
            ],
        )
    )
    assert response.status == "stopped"
    assert response.stopped_by == "confidence>0.85"
    assert len(response.hops) == 2
    assert vectors.call_args.args[1] == f"charge {_PAY}"
    assert [h.qualified_name for h in response.final] == [_TEST, _CHECKOUT, _PAY]


async def test_two_independent_hops_can_join_and_deduplicate_a_test(
    registry: MCPToolsRegistry,
) -> None:
    response = SearchResult.model_validate(
        await registry.intelligent_code_search(
            "coverage",
            top_k=1,
            project="shop",
            plan=[
                {"step": 1, "type": "graph", "query": "checkout"},
                {"step": 2, "type": "graph", "query": "pay", "depends_on": []},
                {
                    "step": 3,
                    "type": "graph",
                    "query": "tests_reaching",
                    "depends_on": [1, 2],
                },
            ],
        )
    )
    assert len(response.final) == 1
    assert response.final[0].qualified_name == _TEST
    assert response.final[0].via == [_CHECKOUT, _PAY]


async def test_failed_hop_keeps_scoped_evidence_and_blocks_its_dependents(
    registry: MCPToolsRegistry,
    vectors: MagicMock,
) -> None:
    vectors.side_effect = RuntimeError("private diagnostic")
    response = SearchResult.model_validate(
        await registry.intelligent_code_search(
            "coverage",
            project="shop",
            plan=[
                {"step": 1, "type": "graph", "query": "pay"},
                {"step": 2, "type": "semantic", "query": "charge"},
                {"step": 3, "type": "graph", "query": "callers"},
            ],
        )
    )
    assert response.status == "partial"
    assert [r.status for r in response.hops] == ["ok", "failed", "blocked"]
    assert [h.qualified_name for h in response.final] == [_PAY]
    assert "private diagnostic" not in str(response)
    vectors.assert_called_once()


async def test_no_planner_and_failed_first_step_use_the_original_symbol(
    registry: MCPToolsRegistry,
    vectors: MagicMock,
) -> None:
    vectors.side_effect = TimeoutError
    plans: list[list[RetrievalHopInput] | None] = [
        None,
        [{"step": 1, "type": "semantic", "query": "charge"}],
    ]
    for strategy in plans:
        result = SearchResult.model_validate(
            await registry.intelligent_code_search("pay", project="shop", plan=strategy)
        )
        assert result.status == "fallback"
        assert [h.qualified_name for h in result.final] == [_PAY]
    vectors.assert_called_once()


async def test_enough_results_stops_before_a_costly_hop(
    registry: MCPToolsRegistry,
    vectors: MagicMock,
) -> None:
    result = SearchResult.model_validate(
        await registry.intelligent_code_search(
            "pay",
            project="shop",
            top_k=1,
            stop_conditions=["enough_results"],
            plan=[
                {"step": 1, "type": "graph", "query": "pay"},
                {"step": 2, "type": "semantic", "query": "invoice"},
            ],
        )
    )
    assert result.stopped_by == "enough_results"
    assert len(result.hops) == 1
    vectors.assert_not_called()


async def test_scope_and_incomplete_graph_block_the_whole_plan(
    registry: MCPToolsRegistry,
    vectors: MagicMock,
) -> None:
    from codebase_rag.workspaces.models import WorkspaceConfig, WorkspaceRepo

    registry.workspace = WorkspaceConfig(
        name="one",
        repos=[WorkspaceRepo(path=registry.project_root, project_name="shop")],
    )
    plan: list[RetrievalHopInput] = [{"step": 1, "type": "semantic", "query": "pay"}]
    refused = await registry.intelligent_code_search(
        "pay", project="shop.private", plan=plan
    )
    assert "error" in refused
    registry._graph_incomplete = True
    registry._incomplete_project = "shop"
    partial = await registry.intelligent_code_search("pay", project="shop", plan=plan)
    assert "error" in partial
    vectors.assert_not_called()


async def test_plan_bounds_and_invalid_dependencies_are_refused_before_search(
    registry: MCPToolsRegistry,
    vectors: MagicMock,
) -> None:
    first: RetrievalHopInput = {"step": 1, "type": "semantic", "query": "pay"}
    for parents in ([2], [1, 1], [0], [-1]):
        invalid = await registry.intelligent_code_search(
            "pay",
            project="shop",
            plan=[
                first,
                {"step": 2, "type": "graph", "query": "callers", "depends_on": parents},
            ],
        )
        assert "error" in invalid
    assert "error" in await registry.intelligent_code_search(
        "pay", project="shop", plan=[first], top_k=21
    )
    assert "error" in await registry.intelligent_code_search(
        "pay", project="shop", plan=[first], stop_conditions=["confidence>5"]
    )
    assert "error" in await registry.intelligent_code_search(
        "pay", project="shop", plan=[{**first, "step": i + 1} for i in range(13)]
    )
    vectors.assert_not_called()


@pytest.mark.parametrize("structured", [True, False])
async def test_client_accepts_the_planner_wire_formats_and_owns_scope(
    structured: bool,
) -> None:
    import json

    from mcp import ClientSession
    from mcp.types import CallToolResult, TextContent

    from codebase_rag.mcp.client import planned_search

    server = MagicMock(spec=ClientSession)
    planner = MagicMock(spec=ClientSession)
    strategy = {
        "plan": _GRAPH,
        "confidence": 0.9,
        "stop_conditions": ["enough_results"],
    }
    planner.call_tool.return_value = CallToolResult(
        content=[]
        if structured
        else [TextContent(type="text", text=json.dumps(strategy))],
        structured_content=strategy if structured else None,
    )
    await planned_search(server, planner, "make_plan", "pay", project="shop", top_k=3)
    assert planner.call_tool.await_args.args == ("make_plan", {"query": "pay"})
    name, args = server.call_tool.await_args.args
    assert name == "intelligent_code_search"
    assert args["plan"][2]["query"] == "tests_reaching"
    assert args["confidence"] == 0.9
    assert args["stop_conditions"] == ["enough_results"]
    assert args["project"] == "shop"
    assert args["top_k"] == 3


async def test_unavailable_planner_and_scope_override_use_scoped_fallback() -> None:
    from mcp import ClientSession
    from mcp.types import CallToolResult

    from codebase_rag.mcp.client import planned_search

    server = MagicMock(spec=ClientSession)
    planner = MagicMock(spec=ClientSession)
    planner.call_tool.side_effect = [
        TimeoutError(),
        CallToolResult(
            content=[], structured_content={"plan": _GRAPH, "project": "shop.private"}
        ),
        CallToolResult(is_error=True, content=[], structured_content={"plan": _GRAPH}),
    ]
    for _ in range(3):
        await planned_search(server, planner, "make_plan", "pay", project="shop")
        assert server.call_tool.await_args.args[1] == {
            "natural_language_query": "pay",
            "project": "shop",
            "top_k": 5,
        }


async def test_a_planner_that_never_answers_does_not_hold_up_the_search(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    from mcp import ClientSession

    from codebase_rag.mcp.client import planned_search

    # The call was answered; what hangs is the tool list the session asks for
    # next, which the call's own read timeout does not cover.
    async def hang(*_args: object, **_kwargs: object) -> None:
        await asyncio.Event().wait()

    monkeypatch.setattr(cs, "RETRIEVAL_PLANNER_TIMEOUT", 0.05)
    server = MagicMock(spec=ClientSession)
    planner = MagicMock(spec=ClientSession)
    planner.call_tool.side_effect = hang
    async with asyncio.timeout(10):
        await planned_search(server, planner, "make_plan", "pay")
    assert "plan" not in server.call_tool.await_args.args[1]


def test_clients_can_discover_the_hop_schema(registry: MCPToolsRegistry) -> None:
    from codebase_rag.mcp.server import _invalid_arguments, _plain_input_schema
    from codebase_rag.tools.retrieval_plan import Hop

    schema = next(
        tool.inputSchema
        for tool in registry.get_tool_schemas()
        if tool.name == "intelligent_code_search"
    )
    schema = _plain_input_schema(schema)
    plan = schema["properties"]["plan"]
    assert plan["items"] == Hop.model_json_schema()
    assert plan["minItems"] == 1
    assert plan["maxItems"] == 12
    assert schema["properties"]["top_k"]["maximum"] == 20
    assert (
        _invalid_arguments(
            registry,
            "intelligent_code_search",
            {"natural_language_query": "pay", "plan": _GRAPH},
        )
        is None
    )
    assert _invalid_arguments(
        registry,
        "intelligent_code_search",
        {
            "natural_language_query": "pay",
            "plan": [{"step": 1, "type": "bad", "query": "payment"}],
        },
    )


async def test_first_semantic_step_skips_child_project_hits_with_small_top_k(
    store: MemgraphIngestor,
    registry: MCPToolsRegistry,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Greptile P1, PR #4229: with `project="shop"` and `top_k=1`, higher-ranked
    # `shop.private.*` hits must not starve owned `shop.*` matches, including
    # when child-project hits exceed the initial semantic window.
    from codebase_rag.tools import intelligent_retrieval

    rows = store.fetch_all(
        "MATCH (n:Function) RETURN n.qualified_name AS qn, id(n) AS node_id"
    )
    ids = {row["qn"]: row["node_id"] for row in rows}
    ranked = [
        {
            "qualified_name": f"shop.private.card.extra_{i}",
            "score": 1.0 - i * 0.001,
            "node_id": 10_000 + i,
        }
        for i in range(cs.RETRIEVAL_SEMANTIC_WINDOW + 5)
    ] + [{"qualified_name": _PAY, "score": 0.5, "node_id": ids[_PAY]}]
    seen_limits: list[int] = []

    def limited_search(
        _store: object, _query: str, *, top_k: int = 5, project: str | None = None
    ) -> list[dict[str, object]]:
        assert project == "shop"
        seen_limits.append(top_k)
        return ranked[:top_k]

    monkeypatch.setattr(
        intelligent_retrieval, "has_semantic_dependencies", lambda: True
    )
    monkeypatch.setattr(intelligent_retrieval, "semantic_matches", limited_search)

    result = SearchResult.model_validate(
        await registry.intelligent_code_search(
            "payment",
            project="shop",
            top_k=1,
            plan=[{"step": 1, "type": "semantic", "query": "charge"}],
        )
    )
    assert result.status == "complete"
    assert [h.qualified_name for h in result.final] == [_PAY]
    assert seen_limits == [
        cs.RETRIEVAL_SEMANTIC_WINDOW,
        cs.RETRIEVAL_SEMANTIC_WINDOW * 2,
    ]


@pytest.mark.parametrize("broken", ["embed_code", "search_embeddings"])
async def test_a_failing_semantic_backend_is_asked_once_and_reported(
    registry: MCPToolsRegistry, monkeypatch: pytest.MonkeyPatch, broken: str
) -> None:
    # CodeRabbit, PR #4295: a backend that timed out read as too few matches,
    # so each wider window waited for it again, and the step said "empty".
    from codebase_rag import embedder, vector_store
    from codebase_rag.tools import intelligent_retrieval

    def fail(*_args: object, **_kwargs: object) -> None:
        raise TimeoutError("no answer")

    store = MagicMock(search_embeddings=MagicMock(side_effect=fail))
    embed = MagicMock(return_value=[0.1, 0.2])
    if broken == "embed_code":
        embed.side_effect = fail
    monkeypatch.setattr(embedder, "embed_code", embed)
    monkeypatch.setattr(vector_store, "_get_vector_store", lambda: store)
    monkeypatch.setattr(vector_store, "_check_vector_dims", lambda *_args: None)
    monkeypatch.setattr(
        intelligent_retrieval, "has_semantic_dependencies", lambda: True
    )

    result = SearchResult.model_validate(
        await registry.intelligent_code_search(
            "payment",
            project="shop",
            plan=[{"step": 1, "type": "semantic", "query": "charge"}],
        )
    )
    # The planned step, and the fallback's semantic step.
    failed = [hop.type for hop in result.hops if hop.status == "failed"]
    assert failed == ["semantic", "semantic"]
    assert embed.call_count == len(failed)
    searched = len(failed) if broken == "search_embeddings" else 0
    assert store.search_embeddings.call_count == searched


async def test_semantic_expands_past_deleted_ids_when_raw_count_is_short(
    registry: MCPToolsRegistry,
    store: MemgraphIngestor,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Codex P2, PR #4229: when deleted graph IDs drop entries inside
    # `semantic_matches`, `len(raw) < window` does not imply vector
    # exhaustion; bounded expansion must still reach an owned match past rank 100.
    from codebase_rag.tools import intelligent_retrieval

    rows = store.fetch_all(
        "MATCH (n:Function) RETURN n.qualified_name AS qn, id(n) AS node_id"
    )
    ids = {row["qn"]: row["node_id"] for row in rows}
    deleted_slot = {"deleted": True}
    ranked: list[dict[str, object]] = (
        [deleted_slot]
        + [
            {
                "qualified_name": f"shop.private.card.extra_{i}",
                "score": 0.99 - i * 0.001,
                "node_id": 20_000 + i,
            }
            for i in range(cs.RETRIEVAL_SEMANTIC_WINDOW - 1)
        ]
        + [{"qualified_name": _PAY, "score": 0.5, "node_id": ids[_PAY]}]
    )
    seen_limits: list[int] = []

    def search_dropping_deleted(
        _store: object, _query: str, *, top_k: int = 5, project: str | None = None
    ) -> list[dict[str, object]]:
        assert project == "shop"
        seen_limits.append(top_k)
        return [entry for entry in ranked[:top_k] if "deleted" not in entry]

    monkeypatch.setattr(
        intelligent_retrieval, "has_semantic_dependencies", lambda: True
    )
    monkeypatch.setattr(
        intelligent_retrieval, "semantic_matches", search_dropping_deleted
    )

    result = SearchResult.model_validate(
        await registry.intelligent_code_search(
            "payment",
            project="shop",
            top_k=1,
            plan=[{"step": 1, "type": "semantic", "query": "charge"}],
        )
    )
    assert result.status == "complete"
    assert [h.qualified_name for h in result.final] == [_PAY]
    assert seen_limits == [
        cs.RETRIEVAL_SEMANTIC_WINDOW,
        cs.RETRIEVAL_SEMANTIC_WINDOW * 2,
    ]
