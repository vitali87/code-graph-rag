"""The MCP server scoped to a workspace (issue #1494, #3937)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from codebase_rag import cli
from codebase_rag import constants as cs
from codebase_rag import cypher_queries as cq
from codebase_rag import tool_errors as te
from codebase_rag.mcp import server as mcp_server
from codebase_rag.mcp.tools import MCPToolsRegistry
from codebase_rag.utils.path_utils import derive_project_name
from codebase_rag.workspaces import WorkspaceConfig, WorkspaceError, WorkspaceRepo

ALPHA = "alpha__1111"
BETA = "beta__2222"
GAMMA = "gamma__3333"  # in workspace, never indexed


def _workspace(tmp_path: Path, *repos: tuple[str, str]) -> WorkspaceConfig:
    return WorkspaceConfig(
        name="ws",
        repos=[
            WorkspaceRepo(path=str(tmp_path / folder), project_name=name)
            for folder, name in repos
        ],
    )


def _registry(
    tmp_path: Path, workspace: WorkspaceConfig | None, root: str = "root"
) -> MCPToolsRegistry:
    root_dir = tmp_path / root
    root_dir.mkdir(parents=True, exist_ok=True)
    ingestor = MagicMock()
    ingestor.list_projects.return_value = [ALPHA, BETA, "other__9999"]
    ingestor.fetch_all.return_value = []
    with patch("codebase_rag.mcp.tools.load_parsers", return_value=({}, {})):
        return MCPToolsRegistry(
            project_root=str(root_dir),
            ingestor=ingestor,
            cypher_gen=MagicMock(),
            workspace=workspace,
        )


@pytest.mark.anyio
async def test_workspace_allowlist_defaults_and_project_tools(tmp_path: Path) -> None:
    (tmp_path / "b").mkdir()
    ws = _workspace(tmp_path, ("a", ALPHA), ("b", BETA), ("g", GAMMA))
    reg_b = _registry(tmp_path, ws, root="b")
    reg_out = _registry(
        tmp_path, _workspace(tmp_path, ("a", ALPHA), ("b", BETA)), root="elsewhere"
    )

    # list_projects splits served+indexed vs not_indexed; non-workspace shows all.
    listed = await reg_b.list_projects()
    assert listed["projects"] == [ALPHA, BETA]
    assert listed["count"] == 2
    assert listed.get("not_indexed") == [GAMMA]
    assert (await _registry(tmp_path, None).list_projects())["projects"] == [
        ALPHA,
        BETA,
        "other__9999",
    ]

    # Default project matches current root or sole repo; ambiguous bare calls refuse.
    assert reg_b._workspace_default_project() == BETA
    assert (
        _registry(
            tmp_path, _workspace(tmp_path, ("a", ALPHA)), root="elsewhere"
        )._workspace_default_project()
        == ALPHA
    )

    outside = cs.MCP_PROJECT_OUTSIDE_WORKSPACE.format(
        project="other__9999", workspace="ws", known=f"{ALPHA}, {BETA}"
    )
    ambiguous = cs.MCP_WORKSPACE_DEFAULT_AMBIGUOUS.format(
        workspace="ws", count=2, known=f"{ALPHA}, {BETA}"
    )

    assert await reg_out.resolve("x", project="other__9999") == {"error": outside}
    assert await reg_out.resolve("x") == {"error": ambiguous}
    assert (await reg_b.resolve("x", project=GAMMA))["error"].startswith(
        f"Unknown project {GAMMA!r}"
    )

    # Every project-taking tool (query_code_graph, semantic_search, find_duplicate_code, delete_project) enforces allowlist.
    reg_out._semantic_search_tool = MagicMock()
    reg_out._find_duplicates_tool = MagicMock()
    assert (
        await reg_out.query_code_graph("q", project="other__9999")
        == {"error": outside, "results": []}
        or (await reg_out.query_code_graph("q", project="other__9999"))["error"]
        == outside
    )
    assert (await reg_out.query_code_graph("q"))["error"] == ambiguous
    assert await reg_out.semantic_search("q", project="other__9999") == outside
    assert await reg_out.semantic_search("q") == ambiguous
    assert await reg_out.find_duplicate_code(project="other__9999") == outside
    assert await reg_out.find_duplicate_code() == ambiguous
    reg_out._semantic_search_tool.function.assert_not_called()
    reg_out._find_duplicates_tool.function.assert_not_called()

    del_res = await reg_out.delete_project("other__9999")
    assert del_res["success"] is False
    assert del_res["error"] == outside
    reg_out.ingestor.delete_project.assert_not_called()

    # Source root resolves per member repo and falls back to server root for others.
    with patch("codebase_rag.mcp.tools.graph_query.source_root_for") as root_for:
        reg_b._source_root_for(ALPHA)
        reg_b._source_root_for("other__9999")
    assert root_for.call_args_list[0].args[2] == (tmp_path / "a").resolve()
    assert root_for.call_args_list[1].args[2] == Path(str(tmp_path / "b"))


def test_server_and_cli_workspace_wiring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert cs.MCPEnvVar.MCP_WORKSPACE == "MCP_WORKSPACE"
    ws = _workspace(tmp_path, ("a", ALPHA), ("b", BETA))

    with patch.object(mcp_server, "load_workspace", return_value=ws) as load:
        assert mcp_server.get_workspace("ws") is ws
        load.assert_called_once_with("ws")
    monkeypatch.setenv(cs.MCPEnvVar.MCP_WORKSPACE, "from-env")
    with patch.object(mcp_server, "load_workspace", return_value=ws) as load:
        assert mcp_server.get_workspace(None) is ws
        load.assert_called_once_with("from-env")
    monkeypatch.delenv(cs.MCPEnvVar.MCP_WORKSPACE)
    assert mcp_server.get_workspace(None) is None

    with (
        patch.object(mcp_server, "load_workspace", side_effect=WorkspaceError("no")),
        pytest.raises(ValueError, match="no"),
    ):
        mcp_server.get_workspace("absent")

    monkeypatch.setenv(cs.MCPEnvVar.TARGET_REPO_PATH, str(tmp_path))
    with (
        patch.object(mcp_server, "setup_logging"),
        patch.object(mcp_server, "load_workspace", return_value=ws),
        patch.object(mcp_server, "MemgraphIngestor"),
        patch.object(mcp_server, "LazyCypherGenerator") as cypher,
        patch.object(mcp_server, "create_mcp_tools_registry") as reg_fn,
        patch.object(
            type(mcp_server.settings), "active_orchestrator_config", MagicMock()
        ),
        patch.object(type(mcp_server.settings), "active_cypher_config", MagicMock()),
    ):
        mcp_server.create_server("ws")
    cypher.assert_called_once_with(active_projects=[ALPHA, BETA])
    assert reg_fn.call_args.kwargs["workspace"] is ws

    with patch("codebase_rag.mcp.serve_stdio") as stdio:
        cli.mcp_server(
            transport=cs.MCPTransport.STDIO, host=None, port=None, workspace="ws"
        )
    assert stdio.call_args.kwargs == {"workspace": "ws"}
    with patch("codebase_rag.mcp.serve_http") as http:
        cli.mcp_server(transport=cs.MCPTransport.HTTP, host="h", port=1, workspace="ws")
    assert http.call_args.kwargs["workspace"] == "ws"


@pytest.mark.anyio
async def test_agent_tools_and_direct_handlers_enforce_workspace_and_prefix_longest_match(
    tmp_path: Path,
) -> None:
    (tmp_path / "a").mkdir()
    ws = _workspace(tmp_path, ("a", ALPHA), ("b", BETA))
    registry = _registry(tmp_path, ws, root="a")

    # Direct handlers built with real wrapped tools refuse outside names & node ids.
    registry.ingestor.fetch_all.side_effect = lambda q, p=None: (
        [{"qualified_name": "other__9999.pkg.g"}] if p and p.get("node_id") == 8 else []
    )
    refused = cs.MCP_NAME_OUTSIDE_WORKSPACE.format(
        name="other__9999.pkg.g", workspace="ws", known=f"{ALPHA}, {BETA}"
    )
    raw_snip = await registry.get_code_snippet("other__9999.pkg.g")
    assert raw_snip["found"] is False
    assert raw_snip["error_message"] == refused
    assert await registry.get_function_source(8) == refused

    # Agent toolset wraps duplicates, code snippet, function source, and checks stored root proof.
    async def duplicates(project: str | None = None) -> str:
        return f"dups:{project}"

    async def snippet(qualified_name: str) -> SimpleNamespace:
        return SimpleNamespace(
            model_dump=lambda: {"found": True, "qualified_name": qualified_name}
        )

    async def source(node_id: int) -> str:
        return f"source:{node_id}"

    for attr, name, fn in [
        ("_find_duplicates_tool", "find_duplicate_code", duplicates),
        ("_code_tool", "get_code_snippet", snippet),
        ("_function_source_tool", "get_function_source_by_id", source),
    ]:
        t = MagicMock()
        t.function = fn
        t.name = name
        t.description = "d"
        if attr == "_code_tool":
            t = registry._workspace_scoped_by_name(t)
        elif attr == "_function_source_tool":
            t = registry._workspace_scoped_by_node(t)
        setattr(registry, attr, t)

    by_id = {7: f"{BETA}.pkg.f", 8: "other__9999.pkg.g", 10: f"{ALPHA}.pkg.h"}
    stored_roots = {
        BETA: str((tmp_path / "b").resolve()),
        ALPHA: str((tmp_path / "moved").resolve()),
    }

    def graph(query: str, params: dict | None = None) -> list[dict]:
        params = params or {}
        if query == cq.CYPHER_PROJECT_ROOT_PATH:
            r = stored_roots.get(params.get(cs.KEY_PROJECT_NAME))
            return [{cs.KEY_ROOT_PATH: r}] if r else []
        return (
            [{"qualified_name": by_id[params["node_id"]]}]
            if params.get("node_id") in by_id
            else []
        )

    registry.ingestor.fetch_all.side_effect = graph
    with (
        patch(
            "codebase_rag.mcp.tools.create_rag_orchestrator",
            return_value=(MagicMock(), None),
        ) as build,
        patch("codebase_rag.mcp.tools.create_query_tool") as query_tool,
    ):
        _ = registry.rag_agent
    assert query_tool.call_args.kwargs["project_name"] == ALPHA
    tools = {t.name: t for t in build.call_args.kwargs["tools"] if hasattr(t, "name")}
    assert await tools["find_duplicate_code"].function(
        project="other__9999"
    ) == cs.MCP_PROJECT_OUTSIDE_WORKSPACE.format(
        project="other__9999", workspace="ws", known=f"{ALPHA}, {BETA}"
    )
    assert await tools["find_duplicate_code"].function() == f"dups:{ALPHA}"
    assert await tools["find_duplicate_code"].function(project=BETA) == f"dups:{BETA}"
    assert await tools["get_code_snippet"].function("other__9999.pkg.g") == refused
    assert (await tools["get_code_snippet"].function(f"{BETA}.pkg.f")).model_dump()[
        "qualified_name"
    ] == f"{BETA}.pkg.f"
    assert await tools["get_function_source_by_id"].function(7) == "source:7"
    assert await tools["get_function_source_by_id"].function(8) == refused
    assert await tools["get_function_source_by_id"].function(9) == "source:9"
    unproven = cs.MCP_WORKSPACE_SOURCE_UNPROVEN.format(
        name=f"{ALPHA}.pkg.h", project=ALPHA, workspace="ws"
    )
    assert await tools["get_code_snippet"].function(f"{ALPHA}.pkg.h") == unproven
    assert await tools["get_function_source_by_id"].function(10) == unproven

    # Longer indexed project `foo.bar` outside workspace `foo` is refused (longest prefix match).
    reg_foo = _registry(tmp_path, _workspace(tmp_path, ("a", "foo")), root="a")
    reg_foo.ingestor.list_projects.return_value = ["foo", "foo.bar"]
    refused_foo = cs.MCP_NAME_OUTSIDE_WORKSPACE.format(
        name="foo.bar.pkg.fn", workspace="ws", known="foo"
    )
    assert reg_foo._workspace_name_refusal("foo.bar.pkg.fn") == refused_foo
    assert reg_foo._workspace_name_refusal("foo.pkg.fn") is None
    assert reg_foo._workspace_name_refusal("foo") is None
    assert (await reg_foo.get_code_snippet("foo.bar.pkg.fn"))[
        "error_message"
    ] == refused_foo


@pytest.mark.anyio
async def test_fixed_root_handlers_and_agent_query_tool_binding(tmp_path: Path) -> None:
    (tmp_path / "b").mkdir()
    (tmp_path / "g").mkdir()
    ws = _workspace(tmp_path, ("a", ALPHA), ("b", BETA))

    # Fixed-root handlers take workspace default, refuse ambiguity without querying graph, keep non-workspace intact.
    assert _registry(tmp_path, ws, root="b")._fixed_root_project() == (BETA, None)
    proj, refusal = _registry(tmp_path, ws, root="elsewhere")._fixed_root_project()
    assert proj is None
    assert refusal is not None
    assert "ws" in refusal
    plain_proj, plain_ref = _registry(tmp_path, None)._fixed_root_project()
    assert plain_proj is not None
    assert plain_ref is None

    ambig_reg = _registry(tmp_path, ws, root="elsewhere")
    for res in [
        await ambig_reg.flow_verdict("pkg.source", "pkg.sink"),
        await ambig_reg.explain_traceback("Traceback (most recent call last):\n"),
        await ambig_reg.rank_root_causes("Traceback (most recent call last):\n"),
    ]:
        assert "ws" in res[cs.DICT_KEY_ERROR]
    ambig_reg.ingestor.fetch_all.assert_not_called()

    # Agent query tool refuses ambiguous or unindexed default, binds real tool for indexed default, unchanged without ws.
    assert ambig_reg._agent_query_tool().function(
        "anything"
    ) == cs.MCP_WORKSPACE_DEFAULT_AMBIGUOUS.format(
        workspace="ws", count=2, known=f"{ALPHA}, {BETA}"
    )
    plain = _registry(tmp_path, None)
    assert plain._agent_query_tool() is plain._query_tool
    assert GAMMA in str(
        _registry(tmp_path, _workspace(tmp_path, ("g", GAMMA)), root="g")
        ._agent_query_tool()
        .function("x")
    )
    assert (
        _registry(tmp_path, _workspace(tmp_path, ("b", BETA)), root="b")
        ._agent_query_tool()
        .function.__name__
        == "query_codebase_knowledge_graph"
    )


@pytest.mark.anyio
async def test_workspace_read_only_file_tools_target_member_repos_and_enforce_scope(
    tmp_path: Path,
) -> None:
    repo_a, repo_b = tmp_path / "a", tmp_path / "b"
    repo_a.mkdir()
    repo_b.mkdir()
    (repo_a / "a_mod.py").write_text("ALPHA_MARKER = 1\n", encoding="utf-8")
    (repo_b / "b_mod.py").write_text(
        "BETA_MARKER = 2\nSECOND_LINE = 3\n", encoding="utf-8"
    )
    (repo_b / ".env").write_text("SECRET=topsecret\n", encoding="utf-8")

    ws = _workspace(tmp_path, ("a", ALPHA), ("b", BETA))
    out_reg = _registry(tmp_path, ws, root="elsewhere")

    schemas = {s.name: s for s in out_reg.get_tool_schemas()}
    for name in (
        cs.MCPToolName.FIND_FILES,
        cs.MCPToolName.SEARCH_TEXT,
        cs.MCPToolName.READ_FILE,
        cs.MCPToolName.LIST_DIRECTORY,
    ):
        assert cs.MCPParamName.PROJECT in schemas[name].inputSchema["properties"]
        assert cs.MCPParamName.PROJECT not in schemas[name].inputSchema["required"]

    assert (await out_reg.find_files(pattern="*.py", project=BETA))["files"] == [
        "b_mod.py"
    ]
    assert (await out_reg.search_text("BETA_MARKER", project=BETA))["matches"][0][
        "path"
    ] == "b_mod.py"
    assert "BETA_MARKER = 2" in await out_reg.read_file("b_mod.py", project=BETA)
    sliced = await out_reg.read_file("b_mod.py", offset=0, limit=1, project=BETA)
    assert "BETA_MARKER = 2" in sliced
    assert "SECOND_LINE" not in sliced
    assert "b_mod.py" in await out_reg.list_directory(".", project=BETA)
    assert isinstance(await out_reg.read_file(".env", project=BETA), te.ToolFailure)

    ambig = cs.MCP_WORKSPACE_DEFAULT_AMBIGUOUS.format(
        workspace="ws", count=2, known=f"{ALPHA}, {BETA}"
    )
    outside = cs.MCP_PROJECT_OUTSIDE_WORKSPACE.format(
        project="other__9999", workspace="ws", known=f"{ALPHA}, {BETA}"
    )
    assert await out_reg.find_files() == {cs.DICT_KEY_ERROR: ambig}
    assert await out_reg.search_text("x") == {cs.DICT_KEY_ERROR: ambig}
    assert await out_reg.read_file("b_mod.py") == te.failure(ambig)
    assert await out_reg.list_directory(".") == te.failure(ambig)
    assert await out_reg.find_files(project="other__9999") == {
        cs.DICT_KEY_ERROR: outside
    }
    assert await out_reg.search_text("x", project="other__9999") == {
        cs.DICT_KEY_ERROR: outside
    }
    assert await out_reg.read_file("b_mod.py", project="other__9999") == te.failure(
        outside
    )
    assert await out_reg.list_directory(".", project="other__9999") == te.failure(
        outside
    )

    in_a = _registry(tmp_path, ws, root="a")
    assert (await in_a.find_files(pattern="*.py"))["files"] == ["a_mod.py"]
    assert (await in_a.find_files(pattern="*.py", project=BETA))["files"] == [
        "b_mod.py"
    ]

    plain = _registry(tmp_path, None, root="a")
    own = derive_project_name(repo_a)
    assert (await plain.find_files(pattern="*.py"))["files"] == ["a_mod.py"]
    assert (await plain.find_files(pattern="*.py", project=own))["files"] == [
        "a_mod.py"
    ]
    assert await plain.find_files(project="foreign__9999") == {
        cs.DICT_KEY_ERROR: cs.RENAME_WRONG_ROOT.format(project="foreign__9999")
    }
    assert isinstance(
        await plain.read_file("a_mod.py", project="foreign__9999"), te.ToolFailure
    )
