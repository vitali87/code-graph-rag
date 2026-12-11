"""A workspace MCP server names only the projects it serves when refusing one (CWE-200)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

from codebase_rag import constants as cs
from codebase_rag import graph_query
from codebase_rag.mcp.tools import MCPToolsRegistry
from codebase_rag.utils.path_utils import derive_project_name
from codebase_rag.workspaces import WorkspaceConfig, WorkspaceRepo

ALPHA = "alpha__11111111"
SERVED = "gq__e7a07870"
OUTSIDE = "gq__e7a07807"
TWIN = "gq__0badc0de"
OTHER = "other__99999999"
GAMMA = "gamma__33333333"
INDEXED: dict[str, str | None] = {
    ALPHA: "/repos/alpha",
    OUTSIDE: "/repos/gq",
    TWIN: "/elsewhere/gq",
    OTHER: "/repos/other",
}
NOT_SERVED = (OUTSIDE, TWIN, OTHER)
WS = "ws"
TOOLS = ("resolve", "callers", "query_code_graph", "semantic_search")


def _workspace(root: Path, *projects: str) -> WorkspaceConfig:
    return WorkspaceConfig(
        name=WS,
        repos=[
            WorkspaceRepo(path=str(root / name), project_name=name) for name in projects
        ],
    )


def _registry(
    root: Path,
    workspace: WorkspaceConfig | None,
    roots: dict[str, str | None] | None = None,
) -> MCPToolsRegistry:
    graph = dict(INDEXED if roots is None else roots)
    ingestor = MagicMock()
    ingestor.list_projects.side_effect = lambda: sorted(graph)
    ingestor.list_project_roots.side_effect = lambda: dict(graph)
    ingestor.fetch_all.return_value = []
    with patch("codebase_rag.mcp.tools.load_parsers", return_value=({}, {})):
        reg = MCPToolsRegistry(
            project_root=str(root),
            ingestor=ingestor,
            cypher_gen=MagicMock(),
            workspace=workspace,
        )
    reg._semantic_search_tool = MagicMock()
    return reg


async def _refusal(registry: MCPToolsRegistry, tool: str, project: str) -> str:
    if tool == "query_code_graph":
        return str(
            (await registry.query_code_graph("what calls total", project=project)).get(
                cs.DICT_KEY_ERROR
            )
        )
    if tool == "semantic_search":
        return await registry.semantic_search("totals", project=project)
    res = await getattr(registry, tool)(f"{project}.app.total", project=project)
    assert isinstance(res, dict)
    return str(res[cs.DICT_KEY_ERROR])


def _rooted_here_and_spelled_close(
    root: Path, roots: dict[str, str | None]
) -> tuple[str, str]:
    derived = derive_project_name(root)
    near = f"{derived[:-1]}{'1' if derived.endswith('0') else '0'}"
    roots["custom"] = str(root)
    roots[near] = "/elsewhere/near"
    return derived, near


async def test_workspace_refusals_never_leak_outside_projects(tmp_path: Path) -> None:
    reg_some = _registry(tmp_path, _workspace(tmp_path, SERVED, ALPHA))
    reg_gamma = _registry(tmp_path, _workspace(tmp_path, GAMMA, ALPHA))
    reg_none = _registry(tmp_path, _workspace(tmp_path, SERVED, GAMMA))

    for tool in TOOLS:
        ref_close = await _refusal(reg_some, tool, SERVED)
        assert (
            ref_close.startswith(f"Unknown project {SERVED!r}") and ALPHA in ref_close
        )
        assert [n for n in NOT_SERVED if n in ref_close] == []

        assert await _refusal(
            reg_gamma, tool, GAMMA
        ) == cs.MCP_UNKNOWN_WORKSPACE_PROJECT.format(
            project=GAMMA, workspace=WS, known=ALPHA
        )
        assert await _refusal(
            reg_none, tool, SERVED
        ) == cs.MCP_UNKNOWN_WORKSPACE_PROJECT_NONE_INDEXED.format(
            project=SERVED, workspace=WS
        )

    assert str(
        _registry(tmp_path, _workspace(tmp_path, SERVED))
        ._agent_query_tool()
        .function("x")
    ) == (
        cs.MCP_UNKNOWN_WORKSPACE_PROJECT_NONE_INDEXED.format(
            project=SERVED, workspace=WS
        )
    )
    roots = dict(INDEXED)
    derived, _ = _rooted_here_and_spelled_close(tmp_path, roots)
    assert _registry(
        tmp_path, _workspace(tmp_path, SERVED), roots
    )._root_not_indexed_error(derived, sorted(roots)) == cs.MCP_ROOT_NOT_INDEXED.format(
        path=tmp_path.resolve()
    )


async def test_workspace_close_matches_and_served_reads_still_work(
    tmp_path: Path,
) -> None:
    reg_twin = _registry(tmp_path, _workspace(tmp_path, SERVED, TWIN))
    assert await _refusal(reg_twin, "resolve", SERVED) == (
        cs.MCP_UNKNOWN_PROJECT_NAMED.format(project=SERVED)
        + graph_query.did_you_mean([TWIN])
    )

    roots = dict(INDEXED)
    derived, near = _rooted_here_and_spelled_close(tmp_path, roots)
    ref_root = _registry(
        tmp_path, _workspace(tmp_path, SERVED, "custom"), roots
    )._root_not_indexed_error(derived, sorted(roots))
    assert (
        ref_root.endswith(graph_query.did_you_mean(["custom"])) and near not in ref_root
    )

    reg_ok = _registry(tmp_path, _workspace(tmp_path, SERVED, ALPHA))
    assert await reg_ok.resolve("total", project=ALPHA) == []
    assert await reg_ok.resolve("total", project=OUTSIDE) == {
        cs.DICT_KEY_ERROR: cs.MCP_PROJECT_OUTSIDE_WORKSPACE.format(
            project=OUTSIDE, workspace=WS, known=f"{SERVED}, {ALPHA}"
        )
    }


async def test_without_workspace_all_indexed_projects_remain_discoverable(
    tmp_path: Path,
) -> None:
    reg = _registry(tmp_path, None)
    for tool in TOOLS:
        assert await _refusal(reg, tool, SERVED) == (
            cs.MCP_UNKNOWN_PROJECT_NAMED.format(project=SERVED)
            + graph_query.did_you_mean([OUTSIDE, TWIN])
        )
        assert await _refusal(reg, tool, GAMMA) == cs.MCP_UNKNOWN_PROJECT.format(
            project=GAMMA, known=cs.SEPARATOR_COMMA_SPACE.join(sorted(INDEXED))
        )

    roots = dict(INDEXED)
    derived, near = _rooted_here_and_spelled_close(tmp_path, roots)
    assert _registry(tmp_path, None, roots)._root_not_indexed_error(
        derived, sorted(roots)
    ) == (
        cs.MCP_ROOT_NOT_INDEXED.format(path=tmp_path.resolve())
        + graph_query.did_you_mean(["custom", near])
    )
    assert await _refusal(_registry(tmp_path, None, roots={}), "resolve", GAMMA) == (
        cs.MCP_UNKNOWN_PROJECT.format(project=GAMMA, known="")
    )
