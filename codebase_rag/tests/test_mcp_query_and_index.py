from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from codebase_rag.mcp.tools import MCPToolsRegistry
from codebase_rag.utils.path_utils import derive_project_name

pytestmark = [pytest.mark.anyio]


@pytest.fixture(params=["asyncio"])
def anyio_backend(request: pytest.FixtureRequest) -> str:
    return str(request.param)


@pytest.fixture
def temp_project_root(tmp_path: Path) -> Path:
    (tmp_path / "calculator.py").write_text(
        "def add(a: int, b: int) -> int:\n    return a + b\n", encoding="utf-8"
    )
    return tmp_path


@pytest.fixture
def mcp_registry(temp_project_root: Path) -> MCPToolsRegistry:
    registry = MCPToolsRegistry(
        project_root=str(temp_project_root),
        ingestor=MagicMock(),
        cypher_gen=MagicMock(),
    )
    registry._query_tool = MagicMock()
    registry._query_tool.function = AsyncMock()
    return registry


async def test_query_code_graph_forwarding_results_and_errors(
    mcp_registry: MCPToolsRegistry,
) -> None:
    mock_func = mcp_registry._query_tool.function
    assert isinstance(mock_func, AsyncMock)

    mock_func.return_value = MagicMock(
        model_dump=lambda: {
            "cypher_query": "MATCH (f:Function) RETURN f.name",
            "results": [{"name": "add"}, {"name": "你好"}],
            "summary": "Found 2 functions",
        }
    )
    res = await mcp_registry.query_code_graph("Find function 你好")
    mock_func.assert_called_once_with("Find function 你好")
    assert len(res["results"]) == 2
    assert "cypher_query" in res
    assert "summary" in res

    mock_func.return_value = MagicMock(
        model_dump=lambda: {
            "cypher_query": "MATCH (n:X) RETURN n",
            "results": [],
            "summary": "No results",
        }
    )
    empty = await mcp_registry.query_code_graph("Find nonexistent")
    assert empty["results"] == []
    assert "No results" in empty["summary"]

    mock_func.side_effect = Exception("Database error")
    err = await mcp_registry.query_code_graph("Find all nodes")
    assert "error" in err
    assert err["results"] == []


async def test_index_and_update_repository_ordering_constraints_and_isolation(
    temp_project_root: Path, tmp_path: Path
) -> None:
    # Ensures constraints -> pre-flush -> delete_project -> updater.run -> post-flush, passing right kwargs.
    manager = MagicMock()
    registry = MCPToolsRegistry(
        project_root=str(temp_project_root),
        ingestor=manager.ingestor,
        cypher_gen=MagicMock(),
    )
    tracked = {
        "ingestor.ensure_constraints",
        "ingestor.flush_all",
        "ingestor.delete_project",
        "updater.run",
    }
    with patch("codebase_rag.mcp.tools.GraphUpdater") as mock_updater_cls:
        mock_updater_cls.return_value = manager.updater
        manager.updater.run.return_value = None

        res = await registry.index_repository()
        assert "Error:" not in res
        assert str(temp_project_root) in res
        kw = mock_updater_cls.call_args.kwargs
        assert kw["ingestor"] is manager.ingestor
        assert kw["repo_path"] == Path(temp_project_root)
        assert "parsers" in kw
        assert "queries" in kw
        calls = [name for name, _, _ in manager.mock_calls if name in tracked]
        assert calls == [
            "ingestor.delete_project",
            "ingestor.ensure_constraints",
            "ingestor.flush_all",
            "updater.run",
            "ingestor.flush_all",
        ]
        manager.ingestor.delete_project.assert_called_once_with(
            derive_project_name(temp_project_root)
        )

        # update_repository also ensures constraints and flushes around run.
        manager.reset_mock()
        await registry.update_repository()
        upd_calls = [name for name, _, _ in manager.mock_calls if name in tracked]
        assert upd_calls == [
            "ingestor.ensure_constraints",
            "ingestor.flush_all",
            "updater.run",
            "ingestor.flush_all",
        ]

        # Error propagation.
        manager.updater.run.side_effect = Exception("Indexing failed")
        err = await registry.index_repository()
        assert "Error" in err
        assert "Indexing failed" in err

    # Sequential index across two projects only clears each project's own data.
    shared_ing = MagicMock()
    p1, p2 = tmp_path / "p1", tmp_path / "p2"
    p1.mkdir()
    p2.mkdir()
    r1 = MCPToolsRegistry(
        project_root=str(p1), ingestor=shared_ing, cypher_gen=MagicMock()
    )
    r2 = MCPToolsRegistry(
        project_root=str(p2), ingestor=shared_ing, cypher_gen=MagicMock()
    )
    with patch("codebase_rag.mcp.tools.GraphUpdater") as mock_updater_cls:
        mock_updater_cls.return_value.run.return_value = None
        await r1.index_repository()
        shared_ing.delete_project.assert_called_with(derive_project_name(p1))
        await r2.index_repository()
        shared_ing.delete_project.assert_called_with(derive_project_name(p2))
        assert shared_ing.delete_project.call_count == 2


async def test_list_and_delete_projects(mcp_registry: MCPToolsRegistry) -> None:
    mcp_registry.ingestor.list_projects.return_value = ["project1", "project2"]  # type: ignore[attr-defined]
    res = await mcp_registry.list_projects()
    assert res["projects"] == ["project1", "project2"]
    assert res["count"] == 2
    assert "error" not in res

    mcp_registry.ingestor.list_projects.return_value = []  # type: ignore[attr-defined]
    assert (await mcp_registry.list_projects())["count"] == 0

    mcp_registry.ingestor.list_projects.side_effect = Exception("DB error")  # type: ignore[attr-defined]
    err_list = await mcp_registry.list_projects()
    assert "error" in err_list
    assert err_list["projects"] == []
    assert err_list["count"] == 0

    mcp_registry.ingestor.list_projects.side_effect = None  # type: ignore[attr-defined]
    mcp_registry.ingestor.list_projects.return_value = ["my-project", "other"]  # type: ignore[attr-defined]
    ok = await mcp_registry.delete_project("my-project")
    assert ok["success"] is True
    assert ok["project"] == "my-project"
    mcp_registry.ingestor.delete_project.assert_called_once_with("my-project")  # type: ignore[attr-defined]

    mcp_registry.ingestor.delete_project.reset_mock()  # type: ignore[attr-defined]
    missing = await mcp_registry.delete_project("nonexistent")
    assert missing["success"] is False
    assert "not found" in missing["error"].lower()
    mcp_registry.ingestor.delete_project.assert_not_called()  # type: ignore[attr-defined]

    mcp_registry.ingestor.delete_project.side_effect = Exception("Delete failed")  # type: ignore[attr-defined]
    failed = await mcp_registry.delete_project("my-project")
    assert failed["success"] is False
    assert "error" in failed


async def test_wipe_database_confirmation_vector_purge_and_retry(
    mcp_registry: MCPToolsRegistry,
) -> None:
    cancelled = await mcp_registry.wipe_database(confirm=False)
    assert "cancelled" in cancelled.lower()
    mcp_registry.ingestor.clean_database.assert_not_called()  # type: ignore[attr-defined]

    # Confirmed wipe marks incomplete during vector purge, then clears it.
    incomplete_during: list[bool] = []
    with patch(
        "codebase_rag.mcp.tools.clear_all_embeddings",
        side_effect=lambda: incomplete_during.append(mcp_registry._graph_incomplete),
    ) as clear:
        ok = await mcp_registry.wipe_database(confirm=True)
    assert "wiped" in ok.lower()
    assert incomplete_during == [True]
    assert mcp_registry._graph_incomplete is False
    clear.assert_called_once()

    # Vector purge failure leaves graph incomplete & clears live updater; retry succeeds and clears flag.
    with patch(
        "codebase_rag.mcp.tools.clear_all_embeddings",
        side_effect=[RuntimeError("purge failed"), None],
    ) as clear:
        failed = await mcp_registry.wipe_database(confirm=True)
        assert "purge failed" in failed
        assert mcp_registry._graph_incomplete is True
        assert mcp_registry._flag_from_failed_clear is None
        assert mcp_registry._live_updater is None

        retried = await mcp_registry.wipe_database(confirm=True)
        assert "wiped" in retried.lower()
        assert mcp_registry._graph_incomplete is False
        assert clear.call_count == 2

    # Database clean error marks incomplete.
    mcp_registry.ingestor.clean_database.side_effect = Exception("Wipe failed")  # type: ignore[attr-defined]
    err = await mcp_registry.wipe_database(confirm=True)
    assert "error" in err.lower()
    assert mcp_registry._graph_incomplete is True
