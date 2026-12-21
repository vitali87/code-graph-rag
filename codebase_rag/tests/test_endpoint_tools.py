"""Cross-service edges as questions (issue #1603).

`EXPOSES` and `RESOLVES_TO` were written and never read: no tool could ask
"who calls this endpoint" or "what does this service depend on", and
`dead-code` rooted every route handler by its decorator, so an endpoint
nobody calls was never reported. Three deterministic tools and one
dead-code switch consume the edges. Every read is project-scoped by the
HANDLER; the callers are counted across the whole graph by design.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from codebase_rag import constants as cs
from codebase_rag import cypher_queries as cq
from codebase_rag import graph_query
from codebase_rag.dead_code import (
    collect_dead_code,
    dead_code_from_graph,
    default_dead_code_config,
)
from codebase_rag.mcp.tools import MCPToolsRegistry
from codebase_rag.tools import tool_descriptions as td
from codebase_rag.types_defs import PropertyDict, ResultRow

P = "users"
HANDLER = f"{P}.api.get_user"
ENDPOINT = "GET /users/{id}"
CALLER = "orders.client.fetch_user"


class FakeGraph:
    """Answers the four cross-service reads from explicit rows."""

    def __init__(self) -> None:
        self.rows: dict[str, list[ResultRow]] = {}
        self.calls: list[tuple[str, PropertyDict | None]] = []

    def fetch_all(
        self, query: str, params: PropertyDict | None = None
    ) -> list[ResultRow]:
        self.calls.append((query, params))
        if query in self.rows:
            return list(self.rows[query])
        raise AssertionError(f"unexpected query: {query[:60]}")


def test_endpoint_queries_cypher_scoping_and_schema_docs() -> None:
    # endpoints()
    graph = FakeGraph()
    graph.rows[cq.CYPHER_GRAPH_ENDPOINTS] = [
        {
            "endpoint": ENDPOINT,
            "kind": "ENDPOINT",
            "label": "Function",
            "handler": HANDLER,
            "path": "api.py",
            "callers": 2,
        },
        {
            "endpoint": "POST /users",
            "kind": "ENDPOINT",
            "label": "Function",
            "handler": f"{P}.api.create_user",
            "path": "api.py",
            "callers": 0,
        },
    ]
    rows = graph_query.endpoints(graph.fetch_all, P)
    assert [(r["endpoint"], r["handler"], r["callers"]) for r in rows] == [
        (ENDPOINT, HANDLER, 2),
        ("POST /users", f"{P}.api.create_user", 0),
    ]
    assert graph.calls[0][1] == {cs.KEY_PROJECT_PREFIX: f"{P}."}

    # endpoint_callers() joins resolved and direct rows
    graph = FakeGraph()
    graph.rows[cq.CYPHER_GRAPH_EXPOSED_ENDPOINTS] = [
        {"endpoint": ENDPOINT, "handler": HANDLER}
    ]
    graph.rows[cq.CYPHER_GRAPH_ENDPOINT_CALLERS] = [
        {
            "label": "Function",
            "qualified_name": CALLER,
            "path": "client.py",
            "url": "http://users:8000/users/42",
            "direction": "READS_FROM",
            "endpoint": ENDPOINT,
            "handler": HANDLER,
        }
    ]
    graph.rows[cq.CYPHER_GRAPH_ENDPOINT_DIRECT_CALLERS] = [
        {
            "label": "Method",
            "qualified_name": "billing.rpc.Client.get_user",
            "path": "rpc.py",
            "url": ENDPOINT,
            "direction": "READS_FROM",
            "endpoint": ENDPOINT,
            "handler": HANDLER,
        }
    ]
    caller_rows = graph_query.endpoint_callers(graph.fetch_all, P, ENDPOINT)
    assert [r["qualified_name"] for r in caller_rows] == [
        "billing.rpc.Client.get_user",
        CALLER,
    ]
    assert caller_rows[1]["url"] == "http://users:8000/users/42"
    assert all(
        params[cs.KEY_QN] == ENDPOINT
        for query, params in graph.calls
        if query not in (cq.CYPHER_GRAPH_EXPOSED_ENDPOINTS, cq.CYPHER_LIST_PROJECTS)
    )

    # remote_dependencies() keeps unresolved rows
    graph = FakeGraph()
    graph.rows[cq.CYPHER_GRAPH_REMOTE_DEPENDENCIES] = [
        {
            "label": "Function",
            "qualified_name": CALLER,
            "path": "client.py",
            "url": "http://users:8000/users/42",
            "direction": "READS_FROM",
            "endpoint": ENDPOINT,
            "handler": HANDLER,
            "handler_project": P,
        },
        {
            "label": "Function",
            "qualified_name": "orders.client.ping",
            "path": "client.py",
            "url": "http://unknown/health",
            "direction": "READS_FROM",
            "endpoint": None,
            "handler": None,
            "handler_project": None,
        },
    ]
    dep_rows = graph_query.remote_dependencies(graph.fetch_all, "orders")
    assert [(r["url"], r["handler"], r["handler_project"]) for r in dep_rows] == [
        ("http://users:8000/users/42", HANDLER, P),
        ("http://unknown/health", None, None),
    ]

    # Cypher query scoping invariants
    for query in (
        cq.CYPHER_GRAPH_ENDPOINTS,
        cq.CYPHER_GRAPH_ENDPOINT_CALLERS,
        cq.CYPHER_GRAPH_ENDPOINT_DIRECT_CALLERS,
        cq.CYPHER_DEAD_CODE_ENDPOINT_LINKS,
    ):
        assert "h.qualified_name STARTS WITH $project_prefix" in query
        assert "EXPOSES" in query
    for query in (cq.CYPHER_GRAPH_ENDPOINTS, cq.CYPHER_DEAD_CODE_ENDPOINT_LINKS):
        assert "OPTIONAL MATCH" in query
        assert "count(DISTINCT" in query
    assert "RESOLVES_TO" in cq.CYPHER_GRAPH_ENDPOINT_CALLERS
    assert "RESOLVES_TO" not in cq.CYPHER_GRAPH_ENDPOINT_DIRECT_CALLERS
    assert "c.qualified_name STARTS WITH $project_prefix" in (
        cq.CYPHER_GRAPH_REMOTE_DEPENDENCIES
    )
    assert "e.project AS handler_project" in cq.CYPHER_GRAPH_REMOTE_DEPENDENCIES

    # Resource kinds and cross-service edges stay documented in graph-schema.md
    from codebase_rag.parsers.io_access.constants import ResourceKind

    doc = (
        Path(__file__).resolve().parents[2] / "docs/architecture/graph-schema.md"
    ).read_text()
    table = doc[
        doc.index("## Resource Kinds") : doc.index("## I/O and Data-Flow Edges")
    ]
    documented = {
        line.split("|")[1].strip()
        for line in table.splitlines()
        if line.startswith("| ")
    }
    relationships = doc.split("<!-- SECTION:relationship_schemas -->", 1)[1].split(
        "<!-- /SECTION:relationship_schemas -->", 1
    )[0]
    assert {
        line.split("|")[2].strip().split()[0]
        for line in relationships.splitlines()
        if line.startswith("| ") and not line.startswith("| Source |")
    } == {relationship.value for relationship in cs.RelationshipType}
    documented.discard("Kind")
    assert documented == {kind.value for kind in ResourceKind}
    for rel in (
        cs.RelationshipType.EXPOSES.value,
        cs.RelationshipType.RESOLVES_TO.value,
    ):
        assert rel in table


@pytest.mark.anyio
async def test_mcp_endpoint_tools_schemas_and_project_guard(tmp_path: Path) -> None:
    ingestor = MagicMock()
    ingestor.list_projects.return_value = [P]
    with patch("codebase_rag.mcp.tools.load_parsers", return_value=({}, {})):
        registry = MCPToolsRegistry(
            project_root=str(tmp_path), ingestor=ingestor, cypher_gen=MagicMock()
        )
    schemas = {s.name: s for s in registry.get_tool_schemas()}
    for name in (
        cs.MCPToolName.ENDPOINTS,
        cs.MCPToolName.ENDPOINT_CALLERS,
        cs.MCPToolName.REMOTE_DEPENDENCIES,
    ):
        assert schemas[name].description == td.MCP_TOOLS[name]
        assert cs.MCPParamName.PROJECT in schemas[name].inputSchema["properties"]
        assert registry._tools[name].returns_json is True
    assert schemas[cs.MCPToolName.ENDPOINT_CALLERS].inputSchema["required"] == [
        cs.MCPParamName.TARGET
    ]

    refused = await registry.endpoint_callers(ENDPOINT, project="nope")
    assert "Unknown project" in refused["error"]


# --- dead endpoints ----------------------------------------------------------

_FUNCTION = cs.NodeLabel.FUNCTION.value


def _handler(qn: str) -> tuple[tuple[str, str], PropertyDict]:
    return (
        (_FUNCTION, qn),
        {
            cs.KEY_QUALIFIED_NAME: qn,
            cs.KEY_NAME: qn.rsplit(".", 1)[-1],
            cs.KEY_PATH: "api.py",
            cs.KEY_DECORATORS: ["@app.get('/users/{id}')"],
        },
    )


class _Ingestor:
    def __init__(self, links: list[ResultRow]) -> None:
        self.links = links
        self.queries: list[str] = []

    def fetch_all(
        self, query: str, params: PropertyDict | None = None
    ) -> list[ResultRow]:
        self.queries.append(query)
        if query == cq.CYPHER_DEAD_CODE_NODES:
            return [
                {
                    "label": _FUNCTION,
                    "qualified_name": HANDLER,
                    "name": "get_user",
                    "path": "api.py",
                    "decorators": ["@app.get('/users/{id}')"],
                }
            ]
        if query == cq.CYPHER_DEAD_CODE_RELS:
            return []
        if query == cq.CYPHER_DEAD_CODE_ENDPOINT_LINKS:
            return list(self.links)
        raise AssertionError(query[:60])


def test_dead_code_endpoint_roots_collector_and_cli_config() -> None:
    from codebase_rag.cli import _dead_code_config

    # Route handler dead only when endpoint_roots=False and links evidence exists.
    nodes = dict([_handler(HANDLER), _handler(f"{P}.api.create_user")])
    links = {HANDLER: 0, f"{P}.api.create_user": 1}
    on = default_dead_code_config(include_tests=True, include_classes=False)
    off = on._replace(endpoint_roots=False)
    assert dead_code_from_graph(nodes, [], f"{P}.", on, links) == set()
    assert dead_code_from_graph(nodes, [], f"{P}.", off, links) == {HANDLER}
    assert dead_code_from_graph(nodes, [], f"{P}.", off, None) == set()

    # Second root decorator keeps handler live; non-root or dispatch registrar does not.
    (_key, props) = _handler(HANDLER)
    props[cs.KEY_DECORATORS] = ["@app.get('/users/{id}')", "@app.command()"]
    twin = _handler(f"{P}.api.other")
    logged = _handler(f"{P}.api.logged")
    logged[1][cs.KEY_DECORATORS] = ["@app.get('/users/{id}')", "@log_calls"]
    task = _handler(f"{P}.jobs.nightly")
    task[1][cs.KEY_DECORATORS] = ["@task"]
    mixed = {
        (_FUNCTION, HANDLER): props,
        twin[0]: twin[1],
        logged[0]: logged[1],
        task[0]: task[1],
    }
    assert dead_code_from_graph(
        mixed, [], f"{P}.", off, {qn: 0 for _label, qn in mixed}
    ) == {f"{P}.api.other", f"{P}.api.logged", f"{P}.jobs.nightly"}

    # Decorated non-handler stays a root.
    (_key, cli_props) = _handler(f"{P}.cli.main")
    cli_props[cs.KEY_DECORATORS] = ["@app.command()"]
    assert (
        dead_code_from_graph(
            {(_FUNCTION, f"{P}.cli.main"): cli_props}, [], f"{P}.", off, {}
        )
        == set()
    )

    # Collector queries links only when asked, and sums callers across multiple endpoints.
    store = _Ingestor([{"handler": HANDLER, "endpoint": ENDPOINT, "callers": 0}])
    assert collect_dead_code(store, P, on) == []  # type: ignore[arg-type]
    assert cq.CYPHER_DEAD_CODE_ENDPOINT_LINKS not in store.queries
    rows = collect_dead_code(store, P, off)  # type: ignore[arg-type]
    assert [r["qualified_name"] for r in rows] == [HANDLER]
    assert cq.CYPHER_DEAD_CODE_ENDPOINT_LINKS in store.queries
    multi_store = _Ingestor(
        [
            {"handler": HANDLER, "endpoint": ENDPOINT, "callers": 0},
            {"handler": HANDLER, "endpoint": "HEAD /users/{id}", "callers": 1},
        ]
    )
    assert collect_dead_code(multi_store, P, off) == []  # type: ignore[arg-type]

    # CLI helper carries endpoint_roots switch.
    assert _dead_code_config(True, False, [], []).endpoint_roots is True
    assert _dead_code_config(True, False, [], [], None, False).endpoint_roots is False
