"""Cross-project retrieval must work from any working directory (issue #425).

Nodes store ``absolute_path`` at index time; retrieval tools must fall back to
it when the relative ``path`` does not resolve against the current project
root, so snippets from other indexed projects (or after a cwd change) are
still readable. MCP indexing must also derive the same collision-resistant
project name as the CLI, otherwise two repos with the same directory name
delete each other's graphs.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from codebase_rag.cypher_queries import (
    CYPHER_FIND_BY_QUALIFIED_NAME,
    CYPHER_GET_FUNCTION_SOURCE_LOCATION,
    CYPHER_LIST_PROJECTS,
)
from codebase_rag.mcp.tools import MCPToolsRegistry
from codebase_rag.tools.code_retrieval import CodeRetriever
from codebase_rag.tools.semantic_search import get_function_source_code
from codebase_rag.utils.path_utils import derive_project_name

_SOURCE = "def get_user(user_id):\n    return user_id\n"


def _bounded_ingestor(target: Path, roots: dict[str, str | None]) -> MagicMock:
    node_rows = [
        {
            "name": "get_user",
            "path": "src/handlers.py",
            "absolute_path": str(target),
            "start": 1,
            "end": 2,
            "docstring": None,
        }
    ]
    roots_rows = [{"name": name, "root_path": root} for name, root in roots.items()]
    ingestor = MagicMock()
    ingestor.fetch_all.side_effect = lambda query, params=None: (
        roots_rows if query == CYPHER_LIST_PROJECTS else node_rows
    )
    return ingestor


@pytest.mark.asyncio
async def test_code_retriever_cross_project_resolution_and_roots_caching(
    tmp_path: Path,
) -> None:
    assert "absolute_path" in CYPHER_FIND_BY_QUALIFIED_NAME
    current_repo = tmp_path / "order-service"
    (current_repo / "src").mkdir(parents=True)
    other_target = tmp_path / "user-service" / "src" / "handlers.py"
    other_target.parent.mkdir(parents=True)
    other_target.write_text(_SOURCE, encoding="utf-8")

    # Falls back to absolute_path outside project root, and absolute_path beats colliding local file.
    (current_repo / "src" / "handlers.py").write_text("# local\n", encoding="utf-8")
    ingestor = MagicMock()
    ingestor.fetch_all.return_value = [
        {
            "name": "get_user",
            "path": "src/handlers.py",
            "absolute_path": str(other_target),
            "start": 1,
            "end": 2,
            "docstring": None,
        }
    ]
    res = await CodeRetriever(str(current_repo), ingestor).find_code_snippet(
        "user-service.src.handlers.get_user"
    )
    assert res.found is True
    assert res.source_code == _SOURCE

    # Falls back to project root when absolute_path is stale; returns error if neither exists.
    (current_repo / "src" / "handlers.py").write_text(_SOURCE, encoding="utf-8")
    stale_ingestor = MagicMock()
    stale_ingestor.fetch_all.return_value = [
        {
            "name": "get_user",
            "path": "src/handlers.py",
            "absolute_path": str(tmp_path / "gone" / "handlers.py"),
            "start": 1,
            "end": 2,
            "docstring": None,
        }
    ]
    res_stale = await CodeRetriever(
        str(current_repo), stale_ingestor
    ).find_code_snippet("order-service.src.handlers.get_user")
    assert res_stale.found is True
    assert res_stale.source_code == _SOURCE

    empty_repo = tmp_path / "empty-service"
    empty_repo.mkdir()
    res_miss = await CodeRetriever(str(empty_repo), stale_ingestor).find_code_snippet(
        "order-service.src.handlers.get_user"
    )
    assert res_miss.found is False
    assert "Source file not found" in str(res_miss.error_message)

    # Project roots are fetched once and cached per retriever.
    cached_ing = _bounded_ingestor(
        other_target, {"user-service": str(tmp_path / "user-service")}
    )
    cached_ret = CodeRetriever(str(empty_repo), cached_ing)
    for _ in range(3):
        assert (
            await cached_ret.find_code_snippet("user-service.src.handlers.get_user")
        ).found is True
    roots_calls = [
        c
        for c in cached_ing.fetch_all.call_args_list
        if c.args[0] == CYPHER_LIST_PROJECTS
    ]
    assert len(roots_calls) == 1


@pytest.mark.asyncio
async def test_bounded_absolute_path_reads_and_dotted_project_names(
    tmp_path: Path,
) -> None:
    from codebase_rag.utils.path_utils import absolute_path_within_project_root

    current_repo = tmp_path / "order-service"
    current_repo.mkdir()
    outside = tmp_path / "elsewhere" / "handlers.py"
    outside.parent.mkdir(parents=True)
    outside.write_text(_SOURCE, encoding="utf-8")

    # Reject outside recorded root (before any fallback file exists in user-service).
    out_res = await CodeRetriever(
        str(current_repo),
        _bounded_ingestor(outside, {"user-service": str(tmp_path / "user-service")}),
    ).find_code_snippet("user-service.src.handlers.get_user")
    assert out_res.found is False

    # get_function_source_code rejects outside recorded root too.
    node_rows = [
        {
            "qualified_name": "user-service.src.handlers.get_user",
            "path": "definitely/not/here/handlers.py",
            "absolute_path": str(outside),
            "start_line": 1,
            "end_line": 2,
        }
    ]
    roots_rows = [{"name": "user-service", "root_path": str(tmp_path / "user-service")}]
    fn_ing = MagicMock()
    fn_ing.fetch_all.side_effect = lambda query, params=None: (
        roots_rows if query == CYPHER_LIST_PROJECTS else node_rows
    )
    assert get_function_source_code(fn_ing, node_id=1) is None

    # Allow inside recorded root and allow when root unknown.
    inside = tmp_path / "user-service" / "src" / "handlers.py"
    inside.parent.mkdir(parents=True)
    inside.write_text(_SOURCE, encoding="utf-8")

    in_res = await CodeRetriever(
        str(current_repo),
        _bounded_ingestor(inside, {"user-service": str(tmp_path / "user-service")}),
    ).find_code_snippet("user-service.src.handlers.get_user")
    assert in_res.found is True
    assert in_res.source_code == _SOURCE

    unk_res = await CodeRetriever(
        str(current_repo), _bounded_ingestor(inside, {})
    ).find_code_snippet("user-service.src.handlers.get_user")
    assert unk_res.found is True

    # Dotted project names and longest-prefix matching.
    assert (
        absolute_path_within_project_root(
            "my.service.handlers.get_user",
            str(outside),
            {"my.service": str(tmp_path / "my.service")},
        )
        is False
    )
    v2_inside = tmp_path / "svc-v2" / "handlers.py"
    v2_inside.parent.mkdir(parents=True)
    v2_inside.write_text(_SOURCE, encoding="utf-8")
    assert (
        absolute_path_within_project_root(
            "svc.v2.handlers.get_user",
            str(v2_inside),
            {"svc": str(tmp_path / "svc"), "svc.v2": str(tmp_path / "svc-v2")},
        )
        is True
    )


def test_function_source_across_projects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert "absolute_path" in CYPHER_GET_FUNCTION_SOURCE_LOCATION
    cwd = tmp_path / "elsewhere"
    (cwd / "src").mkdir(parents=True)
    (cwd / "src" / "handlers.py").write_text("# unrelated cwd file\n", encoding="utf-8")
    monkeypatch.chdir(cwd)

    target = tmp_path / "user-service" / "src" / "handlers.py"
    target.parent.mkdir(parents=True)
    target.write_text(_SOURCE, encoding="utf-8")

    for rel_path in ("definitely/not/here/handlers.py", "src/handlers.py"):
        ingestor = MagicMock()
        ingestor.fetch_all.return_value = [
            {
                "qualified_name": "user-service.src.handlers.get_user",
                "path": rel_path,
                "absolute_path": str(target),
                "start_line": 1,
                "end_line": 2,
            }
        ]
        source = get_function_source_code(ingestor, node_id=1)
        assert source is not None
        assert "def get_user" in source


def test_mcp_project_naming_and_server_scope(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "backend"
    repo.mkdir()
    derived = derive_project_name(repo)
    registry = MCPToolsRegistry(
        project_root=str(repo), ingestor=MagicMock(), cypher_gen=MagicMock()
    )
    with patch("codebase_rag.mcp.tools.GraphUpdater") as updater_cls:
        registry._index_repository_sync()
        registry.ingestor.delete_project.assert_called_once_with(derived)
        assert updater_cls.call_args.kwargs["project_name"] == derived
        updater_cls.reset_mock()
        registry._update_repository_sync()
        assert updater_cls.call_args.kwargs["project_name"] == derived

    monkeypatch.setenv("TARGET_REPO_PATH", str(repo))
    from codebase_rag.mcp import server as srv

    with (
        patch.object(srv, "MemgraphIngestor"),
        patch.object(srv, "LazyCypherGenerator") as cypher_cls,
        patch.object(srv, "create_mcp_tools_registry"),
    ):
        srv.create_server()
    assert cypher_cls.call_args.kwargs.get("active_projects") == [derived]
