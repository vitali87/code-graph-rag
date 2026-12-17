from __future__ import annotations

import io
import sys
from pathlib import Path
from unittest.mock import ANY, AsyncMock, MagicMock, call, patch

import pytest
from mcp.types import ImageContent, TextContent

from codebase_rag import constants as cs
from codebase_rag.graph_updater import ReingestAborted
from codebase_rag.mcp.client import _query_with_errlog, query_mcp_server
from codebase_rag.mcp.tools import MCPToolsRegistry
from codebase_rag.tools.tool_descriptions import MCP_INDEX_REPOSITORY, MCP_TOOLS
from codebase_rag.utils.path_utils import derive_project_name

pytestmark = [pytest.mark.anyio]


@pytest.fixture(params=["asyncio"])
def anyio_backend(request: pytest.FixtureRequest) -> str:
    return str(request.param)


@pytest.fixture
def temp_project_root(tmp_path: Path) -> Path:
    (tmp_path / "app.py").write_text("def main(): pass\n", encoding="utf-8")
    return tmp_path


@pytest.fixture
def mcp_registry(temp_project_root: Path) -> MCPToolsRegistry:
    return MCPToolsRegistry(
        project_root=str(temp_project_root),
        ingestor=MagicMock(),
        cypher_gen=MagicMock(),
    )


def _mark_indexed(registry: MCPToolsRegistry) -> str:
    project = derive_project_name(Path(registry.project_root))
    registry.ingestor.list_projects.return_value = [project]
    return project


def _durable_store() -> MagicMock:
    """In-memory ingestor persisting run-scoped incomplete markers across registries."""
    store: dict[str, bool] = {}
    runs: dict[str, set[str]] = {}
    writing: dict[tuple[str, str], bool] = {}
    failing: set[str] = set()
    ingestor = MagicMock()

    def _write(query: str, params: dict | None = None) -> None:
        name = str((params or {}).get(cs.KEY_PROJECT_NAME))
        if "clear" in failing and "DELETE m" in query:
            raise RuntimeError("clear write refused")
        if "mark" in failing and "SET m.run_incomplete" in query:
            raise RuntimeError("mark write refused")
        run_id = str((params or {}).get(cs.KEY_RUN_ID, ""))
        if "SET m.run_incomplete" in query:
            if query.lstrip().startswith("MERGE") or name in store:
                runs.setdefault(name, set()).add(run_id)
                store[name] = True
                writing[(name, run_id)] = writing.get((name, run_id), False) or bool(
                    (params or {}).get(cs.KEY_WRITING, True)
                )
        elif "DELETE m" in query:
            if "m.run_id IS NULL" in query:
                if writing.get((name, ""), True):
                    return
                remaining = runs.get(name, set())
                remaining.discard("")
                writing.pop((name, ""), None)
                if remaining:
                    return
            elif "run_id" in query:
                remaining = runs.get(name, set())
                remaining.discard(run_id)
                writing.pop((name, run_id), None)
                if remaining:
                    return
            elif "coalesce(m.writing, true) = false" in query:
                still_writing = {
                    r for r in runs.get(name, set()) if writing.get((name, r), True)
                }
                if still_writing:
                    for r in runs.get(name, set()) - still_writing:
                        writing.pop((name, r), None)
                    runs[name] = still_writing
                    return
            for r in runs.get(name, set()):
                writing.pop((name, r), None)
            runs.pop(name, None)
            store.pop(name, None)

    def _read(query: str, params: dict | None = None) -> list[dict]:
        if "run_incomplete" not in query:
            return []
        if "read" in failing:
            raise RuntimeError("marker read refused")
        name = str((params or {}).get(cs.KEY_PROJECT_NAME))
        if not store.get(name):
            return []
        any_writing = any(writing.get((name, r), True) for r in runs.get(name, {""}))
        return [{"run_incomplete": True, "writing": any_writing}]

    ingestor.execute_write.side_effect = _write
    ingestor.fetch_all.side_effect = _read
    ingestor._marker_store = store
    ingestor._marker_runs = runs
    ingestor._writing_by_marker = writing
    ingestor._failing = failing
    return ingestor


# ----------------------------------------------- Update, Search, Agent & CLI


class TestUpdateSearchAgentAndClient:
    async def test_update_repository_success_no_wipe_and_error(
        self, mcp_registry: MCPToolsRegistry
    ) -> None:
        assert cs.MCPToolName.UPDATE_REPOSITORY in mcp_registry._tools
        assert {
            cs.MCPToolName.UPDATE_REPOSITORY,
            cs.MCPToolName.SEMANTIC_SEARCH,
            cs.MCPToolName.ASK_AGENT,
        } <= set(MCP_TOOLS)
        assert "current project" in MCP_INDEX_REPOSITORY
        assert "entire database" not in MCP_INDEX_REPOSITORY

        with patch("codebase_rag.mcp.tools.GraphUpdater") as mock_cls:
            res = await mcp_registry.update_repository()
            mock_cls.assert_called_once()
            mock_cls.return_value.run.assert_called_once()
            assert mcp_registry.project_root in res
            mcp_registry.ingestor.delete_project.assert_not_called()
            mcp_registry.ingestor.clean_database.assert_not_called()

        with patch(
            "codebase_rag.mcp.tools.GraphUpdater",
            side_effect=RuntimeError("parse error"),
        ):
            assert "Error" in await mcp_registry.update_repository()

    async def test_semantic_search_registration_and_forwarding(
        self, temp_project_root: Path
    ) -> None:
        with patch(
            "codebase_rag.mcp.tools.has_semantic_dependencies", return_value=False
        ):
            reg_off = MCPToolsRegistry(str(temp_project_root), MagicMock(), MagicMock())
        assert cs.MCPToolName.SEMANTIC_SEARCH not in reg_off._tools
        assert reg_off._semantic_search_available is False

        with (
            patch(
                "codebase_rag.mcp.tools.has_semantic_dependencies", return_value=True
            ),
            patch(
                "codebase_rag.tools.semantic_search.create_semantic_search_tool"
            ) as mk,
        ):
            mk.return_value = MagicMock(function=AsyncMock(return_value="result1"))
            reg_on = MCPToolsRegistry(str(temp_project_root), MagicMock(), MagicMock())
            assert cs.MCPToolName.SEMANTIC_SEARCH in reg_on._tools
            assert "result1" in await reg_on.semantic_search("find auth", top_k=3)
            mk.return_value.function.assert_called_once_with(
                query="find auth", top_k=3, project=None
            )

    async def test_ask_agent_and_rag_agent_lazy_init_caching(
        self, temp_project_root: Path
    ) -> None:
        with (
            patch(
                "codebase_rag.mcp.tools.has_semantic_dependencies", return_value=True
            ),
            patch(
                "codebase_rag.tools.semantic_search.create_semantic_search_tool"
            ) as mk_ss,
        ):
            ss_tool = MagicMock()
            mk_ss.return_value = ss_tool
            reg = MCPToolsRegistry(str(temp_project_root), MagicMock(), MagicMock())

        assert cs.MCPToolName.ASK_AGENT in reg._tools
        assert reg._rag_agent is None
        with patch("codebase_rag.mcp.tools.create_rag_orchestrator") as mk_orch:
            orch = MagicMock()
            mk_orch.return_value = (orch, "system prompt")
            assert reg.rag_agent is orch
            assert reg.rag_agent is orch
            mk_orch.assert_called_once()
            tools_arg = mk_orch.call_args.kwargs["tools"]
            assert reg._function_source_tool in tools_arg
            assert ss_tool in tools_arg

        mock_agent = MagicMock(
            run=AsyncMock(return_value=MagicMock(output="JWT tokens."))
        )
        reg.rag_agent = mock_agent
        assert (await reg.ask_agent("How is auth implemented?"))[
            "output"
        ] == "JWT tokens."
        mock_agent.run.assert_called_once_with(
            "How is auth implemented?", message_history=[]
        )

        mock_agent.run = AsyncMock(side_effect=RuntimeError("LLM unavailable"))
        assert "error" in await reg.ask_agent("What?")

    def test_main_single_query_outputs_to_stdout_and_logs_to_stderr(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        from codebase_rag.main import main_single_query

        with (
            patch("codebase_rag.main.connect_memgraph") as mock_conn,
            patch("codebase_rag.main._initialize_services_and_agent") as mock_init,
            patch("codebase_rag.main._setup_common_initialization"),
            patch("codebase_rag.main.logger") as mock_logger,
        ):
            agent = MagicMock(run=AsyncMock(return_value=MagicMock(output="Answer 42")))
            mock_init.return_value = (agent, [], "prompt")
            mock_conn.return_value.__enter__ = MagicMock(return_value=MagicMock())
            mock_conn.return_value.__exit__ = MagicMock(return_value=False)
            main_single_query(str(tmp_path), 1000, "question")
            assert "Answer 42" in capsys.readouterr().out
            mock_logger.remove.assert_called_once()
            assert mock_logger.add.call_args[0][0] is sys.stderr

    async def test_mcp_client_handles_json_plain_empty_and_non_text_responses(
        self,
    ) -> None:
        for content, expected in (
            ([TextContent(type="text", text='{"output": "ok"}')], {"output": "ok"}),
            ([TextContent(type="text", text="plain text")], {"output": "plain text"}),
            ([], {"output": "No response from server"}),
            (
                [ImageContent(type="image", data="aGk=", mime_type="image/png")],
                {"output": "No response from server"},
            ),
        ):
            session = AsyncMock()
            session.call_tool = AsyncMock(return_value=MagicMock(content=content))
            session.__aenter__ = AsyncMock(return_value=session)
            session.__aexit__ = AsyncMock(return_value=False)
            transport = AsyncMock()
            transport.__aenter__ = AsyncMock(return_value=(MagicMock(), MagicMock()))
            transport.__aexit__ = AsyncMock(return_value=False)
            with (
                patch("codebase_rag.mcp.client.stdio_client", return_value=transport),
                patch("codebase_rag.mcp.client.ClientSession", return_value=session),
            ):
                assert await _query_with_errlog("q", io.StringIO()) == expected

        with (
            patch("codebase_rag.mcp.client.asyncio") as mock_asyncio,
            patch("builtins.open", MagicMock()) as mock_open,
        ):
            mock_asyncio.run.return_value = {"output": "ok"}
            assert query_mcp_server("q") == {"output": "ok"}
            mock_open.assert_called_once()


# -------------------------------------------- Reingest & Retained Updater


class TestReingestAndLifecycle:
    async def test_reingest_schema_reuse_and_ignore_sets(
        self, mcp_registry: MCPToolsRegistry
    ) -> None:
        meta = mcp_registry._tools[cs.MCPToolName.REINGEST]
        assert meta.returns_json is True
        assert meta.input_schema["required"] == [cs.MCPParamName.PATHS]

        _mark_indexed(mcp_registry)
        exclude, unignore = frozenset({"vendor"}), frozenset({"vendor/keep"})
        with (
            patch.object(
                mcp_registry, "_ignore_sets", return_value=(exclude, unignore)
            ),
            patch("codebase_rag.mcp.tools.GraphUpdater") as mock_cls,
        ):
            mock_cls.return_value.reingest.return_value = MagicMock(
                reparsed=("a.py",),
                affected=("b.py",),
                removed=(),
                skipped=(),
                elapsed_ms=12.34,
            )
            first = await mcp_registry.reingest(["a.py"])
            second = await mcp_registry.reingest(["a.py"], deleted=["c.py"])
            mock_cls.assert_called_once()
            assert mock_cls.call_args.kwargs["exclude_paths"] == exclude
            assert mock_cls.call_args.kwargs["unignore_paths"] == unignore
            assert mock_cls.return_value.reingest.call_args_list == [
                call(["a.py"], deleted=[], before_write=ANY),
                call(["a.py"], deleted=["c.py"], before_write=ANY),
            ]
            assert (
                first
                == second
                == {
                    "reparsed": ["a.py"],
                    "affected": ["b.py"],
                    "removed": [],
                    "skipped": [],
                    "elapsed_ms": 12.3,
                }
            )

    async def test_reingest_reuses_update_updater_and_preserves_it_on_abort_or_refusal(
        self, mcp_registry: MCPToolsRegistry
    ) -> None:
        _mark_indexed(mcp_registry)
        with patch("codebase_rag.mcp.tools.GraphUpdater") as mock_cls:
            updater = mock_cls.return_value
            updater.reingest.return_value = MagicMock(
                reparsed=(), affected=(), removed=(), skipped=(), elapsed_ms=0.1
            )
            await mcp_registry.update_repository()
            await mcp_registry.reingest(["a.py"])
            mock_cls.assert_called_once()

            for exc in (
                ReingestAborted("read failed"),
                ValueError("Path is outside: ../x"),
            ):
                updater.reingest.side_effect = exc
                err = await mcp_registry.reingest(["a.py"])
                assert "error" in err
                assert err["reparsed"] == []
                assert err["skipped"] == []
                assert mcp_registry._live_updater is updater

            updater.reingest.side_effect = None
            assert "error" not in await mcp_registry.reingest(["a.py"])
            mock_cls.assert_called_once()

    async def test_destructive_ops_and_failures_drop_retained_updater_and_flag_incomplete(
        self, temp_project_root: Path
    ) -> None:
        # Clean delete/wipe drops updater and refuses reingest as "not indexed".
        reg = MCPToolsRegistry(str(temp_project_root), MagicMock(), MagicMock())
        project = _mark_indexed(reg)
        with patch("codebase_rag.mcp.tools.GraphUpdater") as mock_cls:
            mock_cls.return_value.reingest.return_value = MagicMock(
                reparsed=(), affected=(), removed=(), skipped=(), elapsed_ms=0.1
            )
            await reg.reingest(["a.py"])
            reg.ingestor.list_projects.return_value = [project, "other"]
            await reg.delete_project(project)
            reg.ingestor.list_projects.return_value = ["other"]
            assert "not indexed" in (await reg.reingest(["a.py"]))["error"]
            await reg.wipe_database(confirm=True)
            assert reg._live_updater is None

        # Failed update, failed reingest, failed delete, failed wipe all mark incomplete
        # until a completed update lifts the refusal.
        for fail_step in ("update", "reingest", "delete", "wipe"):
            r = MCPToolsRegistry(str(temp_project_root), MagicMock(), MagicMock())
            proj = _mark_indexed(r)
            with patch("codebase_rag.mcp.tools.GraphUpdater") as mock_cls:
                updater = MagicMock()
                updater.reingest.return_value = MagicMock(
                    reparsed=(), affected=(), removed=(), skipped=(), elapsed_ms=0.1
                )
                mock_cls.return_value = updater
                if fail_step == "update":
                    updater.run.side_effect = RuntimeError("died")
                    assert "Error" in await r.update_repository()
                    updater.run.side_effect = None
                elif fail_step == "reingest":
                    updater.reingest.side_effect = RuntimeError("died")
                    assert "died" in (await r.reingest(["a.py"]))["error"]
                    updater.reingest.side_effect = None
                elif fail_step == "delete":
                    r.ingestor.delete_project.side_effect = RuntimeError("died")
                    assert (await r.delete_project(proj))["success"] is False
                    r.ingestor.delete_project.side_effect = None
                else:
                    r.ingestor.clean_database.side_effect = RuntimeError("died")
                    assert "died" in await r.wipe_database(confirm=True)
                    r.ingestor.clean_database.side_effect = None

                assert r._live_updater is None
                assert "failed part way" in (await r.reingest(["a.py"]))["error"], (
                    fail_step
                )
                assert "Error" not in await r.update_repository()
                assert "error" not in await r.reingest(["a.py"])


# -------------------------------------------- Durable Incomplete Marker


class TestDurableIncompleteMarker:
    async def test_marker_persists_across_processes_and_clean_update_clears_own_marker(
        self, temp_project_root: Path
    ) -> None:
        ingestor = _durable_store()
        project = derive_project_name(temp_project_root)
        ingestor.list_projects.return_value = [project]

        # Clean update marks and then clears its own marker so a fresh registry succeeds.
        clean = MCPToolsRegistry(str(temp_project_root), ingestor, MagicMock())
        with patch("codebase_rag.mcp.tools.GraphUpdater") as mock_cls:
            mock_cls.return_value.reingest.return_value = MagicMock(
                reparsed=(), affected=(), removed=(), skipped=(), elapsed_ms=0.1
            )
            assert "Error" not in await clean.update_repository()
            assert project not in ingestor._marker_store
            fresh_ok = MCPToolsRegistry(str(temp_project_root), ingestor, MagicMock())
            assert "error" not in await fresh_ok.reingest(["app.py"])

        # A crashed update leaves its durable marker so a fresh process refuses reingest.
        crashing = MCPToolsRegistry(str(temp_project_root), ingestor, MagicMock())
        with patch("codebase_rag.mcp.tools.GraphUpdater") as mock_cls:
            mock_cls.return_value.run.side_effect = RuntimeError("crash")
            assert "crash" in await crashing.update_repository()
        assert ingestor._marker_store.get(project) is True

        restarted = MCPToolsRegistry(str(temp_project_root), ingestor, MagicMock())
        assert restarted._graph_incomplete is False
        assert "failed part way" in (await restarted.reingest(["app.py"]))["error"]

    async def test_marker_write_read_and_clear_failures_fail_closed(
        self, temp_project_root: Path
    ) -> None:
        ingestor = _durable_store()
        project = derive_project_name(temp_project_root)
        ingestor.list_projects.return_value = [project]
        reg = MCPToolsRegistry(str(temp_project_root), ingestor, MagicMock())

        # Unwritable marker aborts BEFORE destructive work.
        ingestor._failing.add("mark")
        with patch("codebase_rag.mcp.tools.GraphUpdater") as mock_cls:
            out = await reg.index_repository()
            assert "Error" in out
            ingestor.delete_project.assert_not_called()
            mock_cls.assert_not_called()
        ingestor._failing.clear()

        # Unreadable marker refuses reingest.
        ingestor._failing.add("read")
        assert "failed part way" in (await reg.reingest(["app.py"]))["error"]
        ingestor._failing.clear()

        # Failed clear does not report run complete and keeps project flagged.
        ingestor._failing.add("clear")
        with patch("codebase_rag.mcp.tools.GraphUpdater"):
            out = await reg.update_repository()
            assert "Error" in out
            assert reg._graph_incomplete is True
        ingestor._failing.clear()

    async def test_concurrent_runs_and_phase_monotonicity(
        self, temp_project_root: Path
    ) -> None:
        from codebase_rag import cypher_queries as cq

        ingestor = _durable_store()
        project = derive_project_name(temp_project_root)
        ingestor.list_projects.return_value = [project]

        # Run A leaves a writing marker; Run B completing must not clear Run A's marker.
        ingestor._marker_store[project] = True
        ingestor._marker_runs[project] = {"run-A"}
        ingestor._writing_by_marker[(project, "run-A")] = True

        reg = MCPToolsRegistry(str(temp_project_root), ingestor, MagicMock())
        with patch("codebase_rag.mcp.tools.GraphUpdater"):
            await reg.update_repository()
        assert "run-A" in ingestor._marker_runs.get(project, set())
        assert ingestor._marker_store.get(project) is True

        # A read-only (writing=False) stranded marker IS recoverable by a fresh process.
        ingestor._marker_runs[project] = {"stale-readonly"}
        ingestor._writing_by_marker.clear()
        ingestor._writing_by_marker[(project, "stale-readonly")] = False
        fresh = MCPToolsRegistry(str(temp_project_root), ingestor, MagicMock())
        with patch("codebase_rag.mcp.tools.GraphUpdater") as mock_cls:
            mock_cls.return_value.reingest.return_value = MagicMock(
                reparsed=(), affected=(), removed=(), skipped=(), elapsed_ms=0.1
            )
            res = await fresh.reingest(["app.py"])
            assert "error" not in res
            assert project not in ingestor._marker_store

        # Production mark Cypher never lowers m.writing from true to false.
        assert (
            "coalesce(m.writing, false) OR $writing"
            in cq.CYPHER_MARK_PROJECT_INCOMPLETE
        )
        assert "m.writing = $writing" not in cq.CYPHER_MARK_PROJECT_INCOMPLETE

    async def test_delete_project_clears_own_marker_but_never_settles_failed_wipe(
        self, temp_project_root: Path
    ) -> None:
        ingestor = _durable_store()
        project = derive_project_name(temp_project_root)
        ingestor.list_projects.return_value = [project, "other"]
        reg = MCPToolsRegistry(str(temp_project_root), ingestor, MagicMock())

        # Intentional delete marks and clears its own marker cleanly.
        assert (await reg.delete_project(project))["success"] is True
        assert project not in ingestor._marker_store

        # Failed wipe raises unattributed flag that another project's clear cannot settle.
        ingestor.clean_database.side_effect = RuntimeError("wipe failed")
        assert "wipe failed" in await reg.wipe_database(confirm=True)
        assert reg._graph_incomplete is True
        ingestor.clean_database.side_effect = None

        await reg.delete_project("other")
        assert reg._graph_incomplete is True
        assert "failed part way" in (await reg.reingest(["app.py"]))["error"]

    async def test_reingest_abort_before_write_releases_marker_while_post_write_keeps_it(
        self, temp_project_root: Path
    ) -> None:
        ingestor = _durable_store()
        project = derive_project_name(temp_project_root)
        ingestor.list_projects.return_value = [project]
        reg = MCPToolsRegistry(str(temp_project_root), ingestor, MagicMock())

        with patch("codebase_rag.mcp.tools.GraphUpdater") as mock_cls:
            # Abort before before_write() releases the marker.
            mock_cls.return_value.reingest.side_effect = ReingestAborted("pre-write")
            assert "pre-write" in (await reg.reingest(["app.py"]))["error"]
            assert project not in ingestor._marker_store

            # Failure AFTER before_write() keeps writing=True marker.
            def _fail_after_write(_paths, *, deleted=(), before_write=None):
                assert before_write is not None
                before_write()
                raise RuntimeError("mid-write crash")

            mock_cls.return_value.reingest.side_effect = _fail_after_write
            assert "mid-write crash" in (await reg.reingest(["app.py"]))["error"]
            assert ingestor._marker_store.get(project) is True
            assert any(
                v is True
                for (p, _), v in ingestor._writing_by_marker.items()
                if p == project
            )
