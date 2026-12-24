"""Scoped MCP/CLI queries return nothing from other projects (issue #1494) and
incomplete-graph guards block reads on partial graphs."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from codebase_rag import constants as cs
from codebase_rag.main import _cli_query_scope
from codebase_rag.mcp.tools import MCPToolsRegistry
from codebase_rag.schemas import QueryGraphData
from codebase_rag.tools.codebase_query import (
    create_query_tool,
    has_duplicate_return_columns,
    requires_project_evidence,
    scope_rows_to_project,
)
from codebase_rag.utils.dependencies import has_semantic_dependencies
from codebase_rag.utils.path_utils import derive_project_name

ALPHA = "alpha__aaaa1111"
BETA = "beta__bbbb2222"
GAMMA = "gamma__cccc3333"

_QN_CYPHER = "MATCH (n) RETURN n.qualified_name AS qualified_name"
_ROWS = [
    {"qualified_name": f"{ALPHA}.service.handler", "name": "handler"},
    {"qualified_name": f"{BETA}.service.handler", "name": "handler"},
    {"qualified_name": f"{ALPHA}.models.User", "name": "User"},
    {"qualified_name": f"{BETA}.models.User", "name": "User"},
]


class _NullLock:
    async def __aenter__(self) -> None:
        return None

    async def __aexit__(self, *_: object) -> None:
        return None


def _prefixes(result: dict) -> set[str]:
    return {row["qualified_name"].split(".")[0] for row in result["results"]}


def _registry_over_graph(rows: list[dict], cypher: str) -> MCPToolsRegistry:
    handler = MCPToolsRegistry.__new__(MCPToolsRegistry)
    handler._ingestor_lock = _NullLock()
    handler._graph_incomplete = False
    handler._persisted_incomplete = lambda _project: False
    handler.project_root = "/repo"
    handler.ingestor = MagicMock()
    handler.ingestor.fetch_all = MagicMock(return_value=list(rows))
    handler.ingestor.fetch_read_only = handler.ingestor.fetch_all
    handler.ingestor.list_projects = MagicMock(return_value=[ALPHA, BETA])
    handler.cypher_gen = MagicMock()
    handler.cypher_gen.generate = AsyncMock(return_value=cypher)
    handler._stderr_console = MagicMock()
    handler._query_tool = create_query_tool(
        ingestor=handler.ingestor,
        cypher_gen=handler.cypher_gen,
        console=handler._stderr_console,
    )
    return handler


def _handler_returning(
    rows: list[dict],
    query_used: str = _QN_CYPHER,
    summary: str = "ok",
) -> MCPToolsRegistry:
    handler = MCPToolsRegistry.__new__(MCPToolsRegistry)
    handler._ingestor_lock = _NullLock()
    handler._graph_incomplete = False
    handler._persisted_incomplete = lambda _project: False
    handler.project_root = "/repo"
    handler._query_tool = MagicMock()
    handler._query_tool.function = AsyncMock(
        return_value=QueryGraphData(
            query_used=query_used, results=list(rows), summary=summary
        )
    )
    handler.ingestor = MagicMock()
    handler.ingestor.list_projects = MagicMock(return_value=[ALPHA, BETA])
    handler.cypher_gen = MagicMock()
    handler._stderr_console = MagicMock()
    return handler


# --------------------------------------------------------------- Row Filtering


class TestRowScopingFilter:
    def test_scope_rows_filters_foreign_nested_opaque_and_prefix_collisions(
        self, tmp_path: Path
    ) -> None:
        # Unscoped returns everything unchanged.
        assert scope_rows_to_project(_ROWS, None) == _ROWS

        # Colliding symbol names keep only requested project.
        kept = scope_rows_to_project(_ROWS, ALPHA)
        assert [r["qualified_name"] for r in kept] == [
            f"{ALPHA}.service.handler",
            f"{ALPHA}.models.User",
        ]

        # Strict prefix collision with derived names requires dot separator.
        base_dir = tmp_path / "alpha"
        base_dir.mkdir()
        base = derive_project_name(base_dir)
        nested_dir = tmp_path / f"{base}_extra"
        nested_dir.mkdir()
        nested = derive_project_name(nested_dir)
        assert nested.startswith(base)
        assert scope_rows_to_project(
            [
                {"qualified_name": f"{base}.real.T"},
                {"qualified_name": f"{nested}.other.T"},
            ],
            base,
        ) == [{"qualified_name": f"{base}.real.T"}]

        # Custom aliases and cross-project edges.
        edge_rows = [
            {"from_qn": f"{ALPHA}.a.f", "to_qn": f"{ALPHA}.b.g"},
            {"from_qn": f"{BETA}.a.f", "to_qn": f"{BETA}.b.g"},
            {"from_qn": f"{ALPHA}.a.f", "to_qn": f"{BETA}.b.g"},
        ]
        assert scope_rows_to_project(edge_rows, ALPHA) == [edge_rows[0]]

        # Nested lists, dicts, dict keys, and opaque objects.
        class _Opaque:
            def __str__(self) -> str:
                return f"{BETA}.secret.fn"

        assert (
            scope_rows_to_project([{"items": [f"{ALPHA}.a", f"{BETA}.b"]}], ALPHA) == []
        )
        assert scope_rows_to_project([{"meta": {"x": f"{BETA}.b"}}], ALPHA) == []
        assert scope_rows_to_project([{"meta": {f"{BETA}.b": 1}}], ALPHA) == []
        assert scope_rows_to_project([{"obj": _Opaque()}], ALPHA) == []
        assert scope_rows_to_project(
            [{"items": [f"{ALPHA}.a"], "meta": {f"{ALPHA}.k": 1}}], ALPHA
        )

        # Dunder names, free text with dots, and genuine aggregates survive.
        for dunder in ("__init__", "__main__", "__repr__", "_private", "__"):
            row = {"name": dunder, "qualified_name": f"{ALPHA}.m.{dunder}"}
            assert scope_rows_to_project([row], ALPHA) == [row]
        prose_row = {
            "qualified_name": f"{ALPHA}.mod.f",
            "docstring": "Reads config.yaml and writes out.json",
            "path": "src/alpha/mod.py",
        }
        assert scope_rows_to_project([prose_row], ALPHA) == [prose_row]
        assert scope_rows_to_project([{"total": 42, "label": "Function"}], ALPHA) == [
            {"total": 42, "label": "Function"}
        ]

    @pytest.mark.asyncio
    async def test_positive_ownership_drops_unqualified_null_and_custom_project_rows(
        self,
    ) -> None:
        # Unqualified node labels (File/Folder/Project/External*/Resource) produce
        # NULL or external qualified_name and must be dropped under scoped queries.
        for cypher, row in (
            (
                "MATCH (f:File) RETURN f.qualified_name AS qn, f.path AS path",
                {"qn": None, "path": "/beta/secret.py"},
            ),
            (
                "MATCH (d:Folder) RETURN d.qualified_name AS qn, d.path AS path",
                {"qn": None, "path": "/beta/dir"},
            ),
            (
                "MATCH (p:Project) RETURN p.qualified_name AS qn, p.name AS name",
                {"qn": None, "name": BETA},
            ),
            (
                "MATCH (e:ExternalPackage) RETURN e.qualified_name AS qn, e.name AS name",
                {"qn": None, "name": "requests"},
            ),
            ("MATCH (e:ExternalModule) RETURN e.qualified_name AS qn", {"qn": "os"}),
            (
                "MATCH (r:Resource) RETURN r.qualified_name AS qn, r.name AS name",
                {"qn": None, "name": "config.yaml"},
            ),
        ):
            cg = MagicMock()
            cg.generate = AsyncMock(return_value=cypher)
            ing = MagicMock(fetch_read_only=MagicMock(return_value=[row]))
            res = await create_query_tool(ing, cg, project_name=ALPHA).function(
                "inspect"
            )
            assert res.results == [], cypher

        # Unlabeled query drops NULL QN, custom non-derived foreign names, and derived foreign names.
        cg = MagicMock(
            generate=AsyncMock(
                return_value="MATCH (n) RETURN n.qualified_name AS qn, n.path AS path"
            )
        )
        ing = MagicMock(
            fetch_read_only=MagicMock(
                return_value=[
                    {"qn": f"{ALPHA}.mod.fn", "path": "alpha/mod.py"},
                    {"qn": None, "path": "/secret-beta/auth.py"},
                    {"qn": "custom_other_repo.auth.login", "path": "other/auth.py"},
                    {"qn": f"{BETA}.mod.fn", "path": "beta/mod.py"},
                ]
            )
        )
        res = await create_query_tool(ing, cg, project_name=ALPHA).function("list")
        assert res.results == [{"qn": f"{ALPHA}.mod.fn", "path": "alpha/mod.py"}]

        # OPTIONAL MATCH NULL second entity is dropped.
        cg2 = MagicMock(
            generate=AsyncMock(
                return_value=(
                    "MATCH (a:Function) OPTIONAL MATCH (b) "
                    "RETURN a.qualified_name AS a_qn, b.qualified_name AS b_qn, b.path AS path"
                )
            )
        )
        ing2 = MagicMock(
            fetch_read_only=MagicMock(
                return_value=[
                    {
                        "a_qn": f"{ALPHA}.mod.fn",
                        "b_qn": None,
                        "path": "/secret-beta/c.py",
                    },
                    {
                        "a_qn": f"{ALPHA}.mod.fn",
                        "b_qn": f"{ALPHA}.mod.h",
                        "path": "alpha/m.py",
                    },
                ]
            )
        )
        res2 = await create_query_tool(ing2, cg2, project_name=ALPHA).function("opt")
        assert res2.results == [
            {"a_qn": f"{ALPHA}.mod.fn", "b_qn": f"{ALPHA}.mod.h", "path": "alpha/m.py"}
        ]


# --------------------------------------------------- Cypher Evidence Contract


class TestRequiresProjectEvidence:
    def test_rejects_unscopeable_projections_and_bypasses(self) -> None:
        for cypher in (
            "MATCH (n:Function) RETURN n.name AS name, n.path AS path",
            f"MATCH (n) WHERE n.qualified_name STARTS WITH '{ALPHA}.' RETURN n.name AS name",
            "MATCH (n) RETURN n.name AS name ORDER BY n.qualified_name",
            "MATCH (n) RETURN n.name AS qualified_name",
            'MATCH (n) RETURN "n.qualified_name" AS qn',
            "MATCH (n) RETURN 'n.qualified_name' AS qn",
            "MATCH (n) RETURN /* n.qualified_name */ n.name AS name",
            "MATCH (a:Function)-[:CALLS]->(b:Function) RETURN a.qualified_name AS qn, b.name AS b_name",
            "MATCH (a:Function), (b:Function) RETURN a.qualified_name AS qn, b { .name } AS leak",
            "MATCH (a:Function), (b:Function) RETURN a.qualified_name AS qn, b { .* } AS leak",
            "MATCH (a:Function), (b:Function) RETURN a.qualified_name AS qn, b['name'] AS leak",
            'MATCH (a:Function), (b:Function) RETURN a.qualified_name AS qn, b["name"] AS leak',
            "MATCH (a:Function), (b:Function) RETURN a.qualified_name AS qn, b.`name` AS leak",
            "MATCH (a:Function), (b:Function) RETURN a.qualified_name AS qn, properties(b) AS leak",
            "MATCH (a:Function), (b:Function) RETURN a.qualified_name AS qn, labels(b) AS leak",
            "MATCH (a:Function), (b:Function) RETURN a.qualified_name AS qn, keys(b) AS leak",
            "MATCH (a:Function), (b:Function) RETURN a.qualified_name AS qn, b AS leak",
            "MATCH (a:Function), (b:Function) RETURN a.qualified_name AS qn, [x IN [b] | x.name] AS leak",
            "MATCH (b:Function) UNWIND [b.name] AS x RETURN x",
            "MATCH (a), (b) WHERE a.name = 'ßßßßßßßßßßßßß' RETURN b.name AS x, a.qualified_name AS qn",
            "MATCH (n) RETURN n.name\nORDER BY n.qualified_name",
            "MATCH (n) RETURN n.name\nSKIP 1",
            "MATCH (n) RETURN n.name\nLIMIT 5",
            "MATCH (n) RETURN n.qualified_name AS qn UNION MATCH (m) RETURN m.name AS qn",
        ):
            assert not requires_project_evidence(cypher, ALPHA), cypher

    def test_rejects_unrestricted_or_bypassed_aggregates(self) -> None:
        for cypher in (
            "MATCH (n:Function) RETURN count(n) AS total",
            f"MATCH (n) WHERE n.qualified_name STARTS WITH '{ALPHA}.' RETURN count(*) AS total",
            f"MATCH (n) WHERE n.qualified_name STARTS WITH '{ALPHA}.' RETURN count(DISTINCT *) AS total",
            f"MATCH (n) WHERE n.qualified_name STARTS WITH '{ALPHA}.' RETURN count('x') AS total",
            f"MATCH (n) WHERE n.qualified_name STARTS WITH '{ALPHA}.' RETURN count(true) AS total",
            "MATCH (n) WHERE n.qualified_name IS NOT NULL RETURN count(n) AS total",
            f"MATCH (n) WHERE n.qualified_name STARTS WITH '{BETA}.' RETURN count(n) AS total",
            f"MATCH (a)-[:CALLS]->(b) WHERE a.qualified_name STARTS WITH '{ALPHA}.' RETURN count(b) AS total",
            f"MATCH (a)-[:CALLS]->(b) WHERE a.qualified_name STARTS WITH '{ALPHA}.' RETURN count(a.qualified_name) + left(b.qualified_name, 3) AS leak",
            f"MATCH (n) WHERE n.qualified_name =~ '{ALPHA}|.*' RETURN count(n) AS total",
            f"MATCH (n) WHERE n.qualified_name =~ '{ALPHA}\\..*' RETURN count(n) AS total",
            f"MATCH (n) WHERE n.qualified_name STARTS WITH '{ALPHA}.' OR TRUE RETURN count(n) AS total",
            f"MATCH (n) WHERE n.qualified_name STARTS WITH '{ALPHA}.'\nOR 1=1 RETURN count(n) AS total",
            f"MATCH (n) WHERE n.qualified_name STARTS WITH '{ALPHA}.'\tOR 1=1 RETURN count(n) AS total",
            f"MATCH (n) WHERE CASE WHEN true THEN true ELSE n.qualified_name STARTS WITH '{ALPHA}.' END RETURN count(n) AS total",
            f"MATCH (n) WHERE coalesce(true, n.qualified_name STARTS WITH '{ALPHA}.') RETURN count(n) AS total",
            f"MATCH (n) /* WHERE n.qualified_name STARTS WITH '{ALPHA}.' */ RETURN count(n) AS total",
            f"MATCH (n) // WHERE n.qualified_name STARTS WITH '{ALPHA}.'\nRETURN count(n) AS total",
            "MATCH (n:Function) RETURN count(n.name) AS total",
            "MATCH (n:Function) RETURN count(DISTINCT n.name) AS total",
            "MATCH (n:Function) RETURN collect(n.name) AS names",
            f"MATCH (n:Function) WHERE n.qualified_name STARTS WITH '{ALPHA}.' RETURN n.name AS name, count(n) AS total",
            f"MATCH (n) WHERE n:Function OR n.qualified_name STARTS WITH '{ALPHA}.' RETURN count(n)",
            f"MATCH (n) WHERE (n:Function) OR (n:Method) AND n.qualified_name STARTS WITH '{ALPHA}.' RETURN count(n)",
            f"MATCH (n) WHERE (n:Function OR TRUE) AND n.qualified_name STARTS WITH '{ALPHA}.' RETURN count(n)",
            f"MATCH (n) WHERE NOT (n:Function OR n:Method) AND n.qualified_name STARTS WITH '{ALPHA}.' RETURN count(n)",
            f"MATCH (n) WHERE (n:Function OR n:Method) AND n.qualified_name STARTS WITH '{BETA}.' RETURN count(n)",
            f"MATCH (n) WHERE (n:Function OR (n:Method AND n.qualified_name STARTS WITH '{ALPHA}.')) RETURN count(n)",
            f"MATCH (a)-[r:CALLS]->(b) WHERE a.qualified_name STARTS WITH '{ALPHA}.' RETURN count(r) AS total",
        ):
            assert not requires_project_evidence(cypher, ALPHA), cypher

    def test_accepts_valid_scoped_queries_and_aggregates(self) -> None:
        for cypher in (
            "MATCH (n:Function) RETURN n.qualified_name AS qn, n.name AS name",
            "MATCH (n:Function) RETURN DISTINCT n.qualified_name AS qn, n.name AS name",
            "MATCH (a:Function)-[:CALLS]->(b:Function) RETURN a.qualified_name AS a_qn, b.qualified_name AS b_qn",
            "MATCH (n:Function) RETURN 'tag, with comma' AS tag, n.qualified_name AS qn",
            "MATCH (f:File)-[:CONTAINS]->(m:Module) RETURN m.qualified_name AS qn",
            "MATCH (n:Function) RETURN n.qualified_name AS qn, 'a LIMIT clause' AS note",
            "MATCH (n:Function) RETURN n.qualified_name AS qn /* evidence */, n.name AS name",
            "MATCH (n:Function) RETURN n.qualified_name /* c */ AS /* c */ qn, n.name AS name",
            "MATCH (n:Function) RETURN n.qualified_name AS qn;",
            "MATCH (a:Function)-[r]->(b:Function) RETURN a.qualified_name AS qn, type(r) AS relationship;",
            "MATCH (n:Function) RETURN n.qualified_name AS qn, labels(n) AS kind;",
            "MATCH (n:Function) RETURN n.qualified_name AS qn\nORDER BY n.name",
            f"MATCH (n:Function) WHERE n.qualified_name STARTS WITH '{ALPHA}.' RETURN count(n) AS total;",
            f"MATCH (n:Function) WHERE n.qualified_name STARTS WITH '{ALPHA}.' RETURN count(n.qualified_name) AS total",
            f"MATCH (n) WHERE (n:Function OR n:Method) AND n.qualified_name STARTS WITH '{ALPHA}.' RETURN count(n)",
            f"MATCH (n) WHERE n.qualified_name STARTS WITH '{ALPHA}.' AND (n:Function OR n:Method OR n:Class) RETURN count(n)",
            f"MATCH (n) WHERE n:Function:Async AND n.qualified_name STARTS WITH '{ALPHA}.' RETURN count(n)",
            f"MATCH (a:Function)-[:CALLS]->(b:Function) WHERE b.qualified_name STARTS WITH '{ALPHA}.' RETURN a.qualified_name AS a_qn, count(b) AS total",
        ):
            assert requires_project_evidence(cypher, ALPHA), cypher

    @pytest.mark.asyncio
    async def test_duplicate_return_columns_refused_in_scoped_tool(self) -> None:
        for dup_query in (
            "MATCH (f:File), (a:Function) RETURN f.qualified_name AS qn, a.qualified_name AS qn, f.path AS path",
            "MATCH (f:File), (a:Function) RETURN f.qualified_name AS qn, f.path AS path, a.qualified_name AS qn;",
            f"MATCH (f:File) RETURN f.qualified_name AS qn, '{ALPHA}.mod.fn' AS qn, f.path AS path;",
            f"MATCH (f:File) RETURN '{ALPHA}.mod.fn' AS qn, f.qualified_name AS qn, f.path AS path;",
            'MATCH (f:File) RETURN f.qualified_name AS qn, "" AS qn, f.path AS path;',
            "MATCH (f:File) RETURN DISTINCT f.qualified_name, f.qualified_name;",
        ):
            assert has_duplicate_return_columns(dup_query), dup_query
            cg = MagicMock(generate=AsyncMock(return_value=dup_query))
            ing = MagicMock(
                fetch_read_only=MagicMock(return_value=[{"qn": f"{ALPHA}.m.f"}])
            )
            scoped = await create_query_tool(ing, cg, project_name=ALPHA).function(
                "dup"
            )
            assert scoped.error is not None
            assert scoped.results == []
            ing.fetch_read_only.assert_not_called()

        # Unscoped runs normally; unique literal aliases pass evidence check.
        cg_ok = MagicMock(
            generate=AsyncMock(
                return_value="MATCH (f:File), (a:Function) RETURN f.qualified_name AS qn, a.qualified_name AS qn"
            )
        )
        ing_ok = MagicMock(
            fetch_read_only=MagicMock(return_value=[{"qn": f"{ALPHA}.m.f"}])
        )
        assert (
            await create_query_tool(ing_ok, cg_ok, project_name=None).function("dup")
        ).error is None
        ing_ok.fetch_read_only.assert_called_once()

        for unique in (
            "MATCH (n:Function) RETURN n.qualified_name AS qn, 'tag' AS label;",
            "MATCH (n:Function) RETURN 'a, b AS qn' AS label, n.qualified_name AS qn;",
        ):
            assert not has_duplicate_return_columns(unique)
            assert requires_project_evidence(unique, ALPHA)


# ---------------------------------------------- CLI, MCP Handler & Budget


class TestHandlerCliSchemaAndBudget:
    @pytest.mark.asyncio
    async def test_cli_query_tool_evidence_guard_unfiltered_enforcement_and_scope(
        self,
    ) -> None:
        assert _cli_query_scope([ALPHA]) == ALPHA
        assert _cli_query_scope([ALPHA, BETA]) is None
        assert _cli_query_scope([]) is None
        assert _cli_query_scope(None) is None

        # Unscopeable query is refused BEFORE hitting the graph.
        cg_bad = MagicMock(
            generate=AsyncMock(
                return_value="MATCH (n:Function) RETURN n.name AS name, n.path AS path"
            )
        )
        ing = MagicMock(fetch_read_only=MagicMock(return_value=_ROWS))
        res_bad = await create_query_tool(ing, cg_bad, project_name=ALPHA).function(
            "names"
        )
        assert res_bad.error is not None
        assert res_bad.results == []
        ing.fetch_read_only.assert_not_called()

        # Unfiltered query projecting QN still scopes rows; unscoped returns both.
        cg_unfilt = MagicMock(
            generate=AsyncMock(
                return_value="MATCH (n:Function) RETURN n.qualified_name, n.name"
            )
        )
        scoped = await create_query_tool(ing, cg_unfilt, project_name=ALPHA).function(
            "all"
        )
        assert scoped.results
        assert all(r["qualified_name"].startswith(f"{ALPHA}.") for r in scoped.results)
        unscoped = await create_query_tool(ing, cg_unfilt).function("all")
        assert {r["qualified_name"].split(".")[0] for r in unscoped.results} == {
            ALPHA,
            BETA,
        }

    @pytest.mark.asyncio
    async def test_mcp_per_request_scope_aggregates_and_unknown_project(self) -> None:
        handler = _registry_over_graph(_ROWS, cypher=_QN_CYPHER)
        alpha = await handler.query_code_graph("everything", project=ALPHA)
        beta = await handler.query_code_graph("everything", project=BETA)
        assert _prefixes(alpha) == {ALPHA}
        assert cs.MCP_KEY_ERROR not in alpha
        assert _prefixes(beta) == {BETA}
        assert cs.MCP_KEY_ERROR not in beta

        both = await _handler_returning(_ROWS).query_code_graph("everything")
        assert _prefixes(both) == {ALPHA, BETA}
        assert cs.MCP_KEY_ERROR not in both

        unknown = await _handler_returning(_ROWS).query_code_graph(
            "x", project="no-such"
        )
        assert unknown.get("error")
        assert "no-such" in str(unknown["error"])

        # Handler refuses cross-project aggregate & unscopeable query, allows own aggregate.
        foreign_agg = _registry_over_graph(
            [{"total": 99}],
            cypher=f'MATCH (n) WHERE n.qualified_name STARTS WITH "{BETA}." RETURN count(n) AS total',
        )
        res_foreign = await foreign_agg.query_code_graph("how many", project=ALPHA)
        assert res_foreign.get("error")
        assert res_foreign["results"] == []

        own_agg = _registry_over_graph(
            [{"total": 99}],
            cypher=f'MATCH (n) WHERE n.qualified_name STARTS WITH "{ALPHA}." RETURN count(n) AS total',
        )
        res_own = await own_agg.query_code_graph("how many", project=ALPHA)
        assert not res_own.get("error")
        assert res_own["results"] == [{"total": 99}]

        unjudgeable = _registry_over_graph(
            [{"name": "h"}], cypher="MATCH (n:Function) RETURN n.name AS name"
        )
        res_unj = await unjudgeable.query_code_graph("names", project=ALPHA)
        assert res_unj.get("error")
        assert res_unj["results"] == []

        # Translation error survives rather than reading as unscopeable.
        err_handler = _registry_over_graph([], cypher=_QN_CYPHER)
        err_handler.cypher_gen.generate = AsyncMock(
            side_effect=RuntimeError("LLM failed")
        )
        res_err = await err_handler.query_code_graph("x", project=ALPHA)
        assert "LLM failed" in str(res_err.get("summary"))

    @pytest.mark.asyncio
    async def test_mcp_scoped_budget_applies_after_filtering(self) -> None:
        foreign = [{"qualified_name": f"{BETA}.mod.f{i}"} for i in range(4)]
        own = [{"qualified_name": f"{ALPHA}.mod.f{i}"} for i in range(2)]
        handler = _registry_over_graph(foreign + own, cypher=_QN_CYPHER)

        with patch("codebase_rag.tools.codebase_query.settings") as s:
            s.QUERY_RESULT_ROW_CAP = 2
            s.QUERY_RESULT_MAX_TOKENS = 16000
            s.QUERY_TIMEOUT_S = 60.0
            result = await handler.query_code_graph("functions", project=ALPHA)

        assert not result.get("error")
        assert _prefixes(result) == {ALPHA}
        assert len(result["results"]) == 2
        assert result["summary"] == cs.QUERY_SUMMARY_SUCCESS.format(count=2)

        # Unscoped uses prebuilt tool; scoped constructs per-request tool bound to project.
        h2 = _handler_returning(_ROWS)
        with patch("codebase_rag.mcp.tools.create_query_tool") as factory:
            await h2.query_code_graph("everything")
            factory.assert_not_called()

    @pytest.mark.asyncio
    async def test_mcp_declared_schema_and_semantic_search_scope(
        self, tmp_path: Path
    ) -> None:
        registry = MCPToolsRegistry(
            project_root=str(tmp_path), ingestor=MagicMock(), cypher_gen=MagicMock()
        )
        for tool_name in (
            cs.MCPToolName.QUERY_CODE_GRAPH,
            cs.MCPToolName.SEMANTIC_SEARCH,
        ):
            if tool_name not in registry._tools and not has_semantic_dependencies():
                continue
            schema = registry._tools[tool_name].input_schema
            assert cs.MCPParamName.PROJECT in schema["properties"]
            assert cs.MCPParamName.PROJECT not in (schema.get("required") or [])

        handler = MCPToolsRegistry.__new__(MCPToolsRegistry)
        handler._ingestor_lock = _NullLock()
        handler._graph_incomplete = False
        handler._persisted_incomplete = lambda _p: False
        handler.project_root = "/repo"
        handler._semantic_search_tool = MagicMock(function=AsyncMock(return_value="ok"))
        handler.ingestor = MagicMock(
            list_projects=MagicMock(return_value=[ALPHA, BETA])
        )

        await handler.semantic_search("intent", project=ALPHA)
        assert (
            handler._semantic_search_tool.function.call_args.kwargs["project"] == ALPHA
        )
        await handler.semantic_search("intent")
        assert (
            handler._semantic_search_tool.function.call_args.kwargs["project"] is None
        )

    def test_cached_updater_is_scoped_to_its_project(self, tmp_path: Path) -> None:
        registry = MCPToolsRegistry(
            project_root=str(tmp_path), ingestor=MagicMock(), cypher_gen=MagicMock()
        )
        cached = MagicMock(project_name=ALPHA)
        registry._live_updater = cached
        registry.ingestor.list_projects.return_value = []

        with pytest.raises(ValueError):
            registry._hydrate_reingest_updater(BETA)

        callback = registry._guarded_rename_reingest(ALPHA)
        assert callback is not None
        assert callback.__closure__ is not None
        assert any(cell.cell_contents is cached for cell in callback.__closure__)


# ---------------------------------------------- Incomplete-Graph Read Guards


class TestIncompleteGraphReadGuards:
    @pytest.mark.asyncio
    async def test_reads_refuse_on_incomplete_graph_while_writes_proceed(self) -> None:
        def _make(
            in_process: bool, persisted: bool, project: str | None = None
        ) -> MCPToolsRegistry:
            h = MCPToolsRegistry.__new__(MCPToolsRegistry)
            h._ingestor_lock = _NullLock()
            h.ingestor = MagicMock(
                list_projects=MagicMock(return_value=[ALPHA, BETA]),
                fetch_all=MagicMock(return_value=[]),
            )
            h.project_root = "/repo"
            h._graph_incomplete = in_process
            if project is not None:
                h._incomplete_project = project
            h._persisted_incomplete = MagicMock(return_value=persisted)
            return h

        # In-process flag and durable marker both block reads.
        for flags in ((True, False), (False, True)):
            ran: list[str] = []
            res = await _make(*flags)._graph_query(
                cs.MCPToolName.DEFINITION, ALPHA, ran.append
            )
            assert ran == []
            assert cs.DICT_KEY_ERROR in res

        # Whole graph runs normally; writes bypass the read guard.
        ran_ok: list[str] = []
        ok = await _make(False, False)._graph_query(
            cs.MCPToolName.DEFINITION, ALPHA, lambda n: ran_ok.append(n) or {"ok": True}
        )
        assert ran_ok == [ALPHA]
        assert ok == {"ok": True}

        ran_write: list[str] = []
        wr = await _make(True, True)._graph_query(
            cs.MCPToolName.RENAME,
            ALPHA,
            lambda n: ran_write.append(n) or {"applied": True},
        )
        assert ran_write == [ALPHA]
        assert wr == {"applied": True}

        # Per-project isolation: ALPHA damage does not block healthy BETA; None blocks all.
        scoped_dmg = _make(True, False, project=ALPHA)
        assert (
            scoped_dmg._incomplete_refusal(ALPHA, cs.MCPToolName.DEFINITION) is not None
        )
        assert scoped_dmg._incomplete_refusal(BETA, cs.MCPToolName.DEFINITION) is None

        unattrib = _make(True, False)
        unattrib._incomplete_project = None
        assert (
            unattrib._incomplete_refusal(ALPHA, cs.MCPToolName.DEFINITION) is not None
        )
        assert unattrib._incomplete_refusal(BETA, cs.MCPToolName.DEFINITION) is not None

    @pytest.mark.asyncio
    async def test_query_code_graph_and_dead_store_asymmetry(self) -> None:
        h = MCPToolsRegistry.__new__(MCPToolsRegistry)
        h._ingestor_lock = _NullLock()
        h.ingestor = MagicMock(list_projects=MagicMock(return_value=[ALPHA]))
        h.project_root = "/repo"
        h._graph_incomplete = True
        h._persisted_incomplete = MagicMock(return_value=True)
        h._query_tool = MagicMock(function=AsyncMock())
        h.cypher_gen = MagicMock()
        h._stderr_console = MagicMock()

        refused = await h.query_code_graph("anything", project=ALPHA)
        h._query_tool.function.assert_not_awaited()
        assert refused[cs.DICT_KEY_RESULTS] == []
        assert ALPHA in refused[cs.MCP_KEY_ERROR]

        # Store outage: reads do not falsely report incomplete, reingest fails closed.
        dead = MCPToolsRegistry.__new__(MCPToolsRegistry)
        dead._ingestor_lock = _NullLock()
        dead.ingestor = MagicMock(
            fetch_all=MagicMock(side_effect=RuntimeError("store down")),
            list_projects=MagicMock(return_value=[ALPHA]),
        )
        dead.project_root = "/repo"
        dead._graph_incomplete = False
        assert dead._marker_says_incomplete(ALPHA) is False
        assert (
            dead._incomplete_refusal(ALPHA, cs.MCPToolName.GET_FUNCTION_SOURCE) is None
        )
        assert dead._persisted_incomplete(ALPHA) is True

    def test_rename_rollback_failure_persists_incomplete_marker(self) -> None:
        def _run(
            graph_incomplete: bool, persist_ok: bool
        ) -> tuple[MCPToolsRegistry, dict]:
            h = MCPToolsRegistry.__new__(MCPToolsRegistry)
            h.ingestor = MagicMock(list_projects=MagicMock(return_value=[]))
            h.project_root = "/repo"
            h._live_updater = None
            h._graph_incomplete = False
            h._persist_incomplete = MagicMock(return_value=persist_ok)
            report = MagicMock(
                graph_incomplete=graph_incomplete,
                verdict=None,
                sites=[],
                ambiguous=[],
                _asdict=MagicMock(return_value={"applied": True}),
            )
            with (
                patch(
                    "codebase_rag.graph_query.source_root_for",
                    return_value=Path("/repo"),
                ),
                patch("codebase_rag.editing.rename.rename", return_value=report),
                patch("codebase_rag.editing.rename.sites_for", return_value=[]),
            ):
                return h, h._run_rename(ALPHA, "p.m.f", "g", False, False)

        h1, _ = _run(graph_incomplete=True, persist_ok=True)
        h1._persist_incomplete.assert_called_once()
        assert h1._persist_incomplete.call_args.kwargs["writing"] is True
        assert h1._graph_incomplete is True

        _, p2 = _run(graph_incomplete=True, persist_ok=False)
        assert cs.DICT_KEY_ERROR in p2
        assert ALPHA in p2[cs.DICT_KEY_ERROR]

        h3, p3 = _run(graph_incomplete=False, persist_ok=True)
        h3._persist_incomplete.assert_not_called()
        assert h3._graph_incomplete is False
        assert cs.DICT_KEY_ERROR not in p3

    def test_reader_inventory_covers_every_mcp_tool(self) -> None:
        from codebase_rag.mcp import tools as mcp_tools

        covered = mcp_tools._GRAPH_READING_TOOLS | mcp_tools._NOT_GRAPH_READERS
        assert covered == frozenset(cs.MCPToolName)
        assert not (mcp_tools._GRAPH_READING_TOOLS & mcp_tools._NOT_GRAPH_READERS)
