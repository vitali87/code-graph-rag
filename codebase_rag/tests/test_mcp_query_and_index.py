from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from codebase_rag.mcp.tools import MCPToolsRegistry
from codebase_rag.utils.path_utils import derive_project_name

pytestmark = [pytest.mark.anyio]


@pytest.fixture
def temp_project_root(tmp_path: Path) -> Path:
    (tmp_path / "calculator.py").write_text(
        "def add(a: int, b: int) -> int:\n    return a + b\n", encoding="utf-8"
    )
    return tmp_path


@pytest.fixture
def mcp_registry(temp_project_root: Path) -> MCPToolsRegistry:
    return MCPToolsRegistry(
        project_root=str(temp_project_root),
        ingestor=MagicMock(),
    )


async def test_index_and_update_repository_ordering_constraints_and_isolation(
    temp_project_root: Path, tmp_path: Path
) -> None:
    # Ensures constraints -> pre-flush -> delete_project -> updater.run -> post-flush, passing right kwargs.
    manager = MagicMock()
    registry = MCPToolsRegistry(
        project_root=str(temp_project_root),
        ingestor=manager.ingestor,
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
    r1 = MCPToolsRegistry(project_root=str(p1), ingestor=shared_ing)
    r2 = MCPToolsRegistry(project_root=str(p2), ingestor=shared_ing)
    with patch("codebase_rag.mcp.tools.GraphUpdater") as mock_updater_cls:
        mock_updater_cls.return_value.run.return_value = None
        await r1.index_repository()
        shared_ing.delete_project.assert_called_with(derive_project_name(p1))
        await r2.index_repository()
        shared_ing.delete_project.assert_called_with(derive_project_name(p2))
        assert shared_ing.delete_project.call_count == 2


async def test_list_and_delete_projects(mcp_registry: MCPToolsRegistry) -> None:
    mcp_registry.ingestor.list_projects.return_value = ["project1", "project2"]
    res = await mcp_registry.list_projects()
    assert res["projects"] == ["project1", "project2"]
    assert res["count"] == 2
    assert "error" not in res

    mcp_registry.ingestor.list_projects.return_value = []
    assert (await mcp_registry.list_projects())["count"] == 0

    mcp_registry.ingestor.list_projects.side_effect = Exception("DB error")
    err_list = await mcp_registry.list_projects()
    assert "error" in err_list
    assert err_list["projects"] == []
    assert err_list["count"] == 0

    mcp_registry.ingestor.list_projects.side_effect = None
    mcp_registry.ingestor.list_projects.return_value = ["my-project", "other"]
    ok = await mcp_registry.delete_project("my-project")
    assert ok["success"] is True
    assert ok["project"] == "my-project"
    mcp_registry.ingestor.delete_project.assert_called_once_with("my-project")

    mcp_registry.ingestor.delete_project.reset_mock()
    missing = await mcp_registry.delete_project("nonexistent")
    assert missing["success"] is False
    assert "not found" in missing["error"].lower()
    mcp_registry.ingestor.delete_project.assert_not_called()

    mcp_registry.ingestor.delete_project.side_effect = Exception("Delete failed")
    failed = await mcp_registry.delete_project("my-project")
    assert failed["success"] is False
    assert "error" in failed


async def test_wipe_database_confirmation_vector_purge_and_retry(
    mcp_registry: MCPToolsRegistry,
) -> None:
    cancelled = await mcp_registry.wipe_database(confirm=False)
    assert "cancelled" in cancelled.lower()
    mcp_registry.ingestor.clean_database.assert_not_called()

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
    mcp_registry.ingestor.clean_database.side_effect = Exception("Wipe failed")
    err = await mcp_registry.wipe_database(confirm=True)
    assert "error" in err.lower()
    assert mcp_registry._graph_incomplete is True
