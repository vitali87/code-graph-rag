"""End-to-end tests for MCP indexing progress reporting (#4379)."""

from __future__ import annotations

import asyncio
import json
import re
import threading
from pathlib import Path
from typing import Literal
from unittest.mock import patch

import anyio
import pytest
from mcp import Client
from mcp.types import CallToolResult, TextContent

from codebase_rag import constants as cs
from codebase_rag.capture import default_capture
from codebase_rag.config import settings
from codebase_rag.graph_dialects import DIALECT_SQLITE
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.indexing_progress import (
    IndexingPhase,
    IndexingProgressEvent,
    MCPProgressReporter,
    format_progress_message,
)
from codebase_rag.mcp import server as mcp_server
from codebase_rag.services.filtering import FilteringIngestor
from codebase_rag.sync_lock import SyncInProgressError, repo_sync_lock
from codebase_rag.tests.time_bounds import HANDOFF_TIMEOUT_S
from codebase_rag.utils.path_utils import derive_project_name

pytestmark = [pytest.mark.anyio]


@pytest.fixture(autouse=True)
def _isolated_sqlite_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CGR_SKIP_EMBEDDINGS", "1")
    monkeypatch.setattr(settings, "SKIP_EMBEDDINGS", True)
    monkeypatch.setattr(settings, "GRAPH_BACKEND", DIALECT_SQLITE)
    monkeypatch.setattr(settings, "CGR_HOME", tmp_path / "cgr_home")
    monkeypatch.setenv("CGR_HOME", str(tmp_path / "cgr_home"))
    monkeypatch.setattr(settings, "SQLITE_GRAPH_PATH", tmp_path / "graph.db")
    monkeypatch.setenv("SQLITE_GRAPH_PATH", str(tmp_path / "graph.db"))


@pytest.fixture
def sample_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "demo_repo"
    pkg = root / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "math_ops.py").write_text(
        "def add(a: int, b: int) -> int:\n    return a + b\n",
        encoding="utf-8",
    )
    (pkg / "service.py").write_text(
        "from pkg.math_ops import add\n\n"
        "def compute(x: int) -> int:\n    return add(x, 1)\n",
        encoding="utf-8",
    )
    monkeypatch.setenv(cs.MCPEnvVar.TARGET_REPO_PATH, str(root))
    return root


def _text(result: CallToolResult) -> str:
    (content,) = result.content
    assert isinstance(content, TextContent)
    return content.text


def _parse_metric(message: str, key: str) -> int:
    match = re.search(rf"\b{key}=(\d+)\b", message)
    assert match is not None, f"missing {key} in {message!r}"
    return int(match.group(1))


def test_format_progress_message_marks_unknown_totals_and_never_invents_eta() -> None:
    unknown_event = IndexingProgressEvent(
        phase=IndexingPhase.STRUCTURE,
        elapsed_seconds=1.25,
        nodes_created=12,
        relationships_created=7,
    )
    unknown_msg = format_progress_message(unknown_event)
    assert "phase=structure" in unknown_msg
    assert "elapsed=1.2s" in unknown_msg or "elapsed=1.3s" in unknown_msg
    assert "total unknown" in unknown_msg
    assert "nodes=12" in unknown_msg
    assert "relationships=7" in unknown_msg
    assert "overall_total=unknown" in unknown_msg
    assert "%" not in unknown_msg
    assert "ETA" not in unknown_msg

    known_files_event = IndexingProgressEvent(
        phase=IndexingPhase.PARSING_FILES,
        elapsed_seconds=3.5,
        files_processed=2,
        files_total=5,
        nodes_created=40,
        relationships_created=65,
    )
    known_msg = format_progress_message(known_files_event)
    assert "phase=parsing_files" in known_msg
    assert "files=2/5" in known_msg
    assert "nodes=40" in known_msg
    assert "relationships=65" in known_msg
    # Multi-phase overall progress remains explicitly unknown.
    assert "overall_total=unknown" in known_msg
    assert "%" not in known_msg
    assert "ETA" not in known_msg


@pytest.mark.parametrize("mode", ["legacy", "auto"])
async def test_index_repository_end_to_end_progress_over_sqlite(
    sample_repo: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: Literal["legacy", "auto"],
) -> None:
    # Deliver every file update without throttling so phase and count progression
    # is verified end-to-end against embedded SQLite.
    orig_init = MCPProgressReporter.__init__

    def _unthrottled_init(self: MCPProgressReporter, session, **kwargs) -> None:
        kwargs["min_interval_seconds"] = 0.0
        orig_init(self, session, **kwargs)

    monkeypatch.setattr(MCPProgressReporter, "__init__", _unthrottled_init)

    progress_events: list[tuple[float, float | None, str | None]] = []

    async def on_progress(
        progress: float, total: float | None, message: str | None
    ) -> None:
        progress_events.append((progress, total, message))

    server, ingestor = mcp_server.create_server()
    with ingestor:
        async with Client(server, mode=mode) as client:
            idle = json.loads(
                _text(await client.call_tool(cs.MCPToolName.INDEXING_STATUS, {}))
            )
            assert idle["state"] == "idle"
            assert idle["files_total_known"] is False
            assert idle["overall_progress_known"] is False

            result = await client.call_tool(
                cs.MCPToolName.INDEX_REPOSITORY,
                {},
                progress_callback=on_progress,
            )
            status = json.loads(
                _text(await client.call_tool(cs.MCPToolName.INDEXING_STATUS, {}))
            )

    # Exact final success result preserved.
    project_name = derive_project_name(sample_repo)
    assert result.is_error is False
    assert _text(result) == cs.MCP_INDEX_SUCCESS_PROJECT.format(
        path=sample_repo, project_name=project_name
    )

    # Progress notifications arrived in strictly increasing order with unknown overall total.
    assert len(progress_events) >= 6
    seqs = [p for p, _, _ in progress_events]
    assert seqs == sorted(seqs)
    assert len(set(seqs)) == len(seqs)
    assert all(total is None for _, total, _ in progress_events)

    messages = [msg or "" for _, _, msg in progress_events]
    for msg in messages:
        assert "%" not in msg
        assert "ETA" not in msg
        assert "elapsed=" in msg
        assert "nodes=" in msg
        assert "relationships=" in msg

    # Key phases appeared in lifecycle order.
    phases = [
        match.group(1)
        for msg in messages
        if (match := re.search(r"phase=([a-z_]+)", msg)) is not None
    ]
    assert phases[0] == IndexingPhase.CLEARING.value
    assert phases[-1] == IndexingPhase.COMPLETED.value
    for expected_phase in (
        IndexingPhase.PREPARING.value,
        IndexingPhase.STRUCTURE.value,
        IndexingPhase.PARSING_FILES.value,
        IndexingPhase.RESOLVING_CALLS.value,
        IndexingPhase.FINALIZING.value,
        IndexingPhase.COMMITTING.value,
    ):
        assert expected_phase in phases

    # Unknown totals were marked explicitly before scanning finished, then concrete file
    # counts appeared once files were enumerated.
    assert any("total unknown" in msg for msg in messages)
    assert any("files=3/3" in msg for msg in messages)

    # Cumulative node and relationship counts were monotonically non-decreasing and positive.
    node_counts = [_parse_metric(msg, "nodes") for msg in messages]
    rel_counts = [_parse_metric(msg, "relationships") for msg in messages]
    assert node_counts == sorted(node_counts)
    assert rel_counts == sorted(rel_counts)
    assert node_counts[-1] > 0
    assert rel_counts[-1] > 0

    # Status snapshot reflects the completed run accurately.
    assert status["state"] == "completed"
    assert status["operation"] == cs.MCPToolName.INDEX_REPOSITORY.value
    assert status["project"] == project_name
    assert status["phase"] == IndexingPhase.COMPLETED.value
    assert status["files_total"] == 3
    assert status["files_processed"] == 3
    assert status["files_total_known"] is True
    assert status["nodes_created"] == node_counts[-1]
    assert status["relationships_created"] == rel_counts[-1]
    assert status["updates_sent"] == len(progress_events)
    assert status["error"] is None


async def test_update_repository_reports_progress_including_in_sync_path(
    sample_repo: Path,
) -> None:
    server, ingestor = mcp_server.create_server()
    with ingestor:
        async with Client(server, mode="legacy") as client:
            first_events: list[tuple[float, float | None, str | None]] = []

            async def on_first(
                progress: float, total: float | None, message: str | None
            ) -> None:
                first_events.append((progress, total, message))

            first = await client.call_tool(
                cs.MCPToolName.INDEX_REPOSITORY, {}, progress_callback=on_first
            )
            assert first.is_error is False
            assert len(first_events) >= 2

            # Incremental update when already in sync still emits progress and preserves output.
            upd_events: list[tuple[float, float | None, str | None]] = []

            async def on_upd(
                progress: float, total: float | None, message: str | None
            ) -> None:
                upd_events.append((progress, total, message))

            upd = await client.call_tool(
                cs.MCPToolName.UPDATE_REPOSITORY, {}, progress_callback=on_upd
            )
            assert upd.is_error is False
            assert _text(upd) == cs.MCP_UPDATE_SUCCESS.format(path=sample_repo)
            assert len(upd_events) >= 2
            assert any("already in sync" in (m or "") for _, _, m in upd_events)
            assert any("phase=completed" in (m or "") for _, _, m in upd_events)


async def test_a_finished_run_keeps_its_status_when_its_updater_is_used_again(
    sample_repo: Path,
) -> None:
    """`reingest` works on the updater the index left behind."""
    server, ingestor = mcp_server.create_server()
    with ingestor:
        async with Client(server) as client:
            indexed = await client.call_tool("index_repository")
            assert not indexed.is_error
            finished = _text(await client.call_tool("indexing_status"))
            assert json.loads(finished)["phase"] == IndexingPhase.COMPLETED

            edited = sample_repo / "pkg" / "service.py"
            edited.write_text(
                edited.read_text(encoding="utf-8")
                + "\n\ndef twice(x: int) -> int:\n    return compute(compute(x))\n",
                encoding="utf-8",
            )
            again = await client.call_tool("reingest", {"paths": ["pkg/service.py"]})
            assert not again.is_error, _text(again)
            assert "pkg/service.py" in _text(again)

            assert _text(await client.call_tool("indexing_status")) == finished


async def test_long_run_delivers_heartbeats_and_nonblocking_indexing_status(
    sample_repo: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """During a long blocked phase, MCP progress heartbeats keep arriving and
    clients that do not display notifications can poll `indexing_status`
    without waiting for `_ingestor_lock`."""
    entered = threading.Event()
    release = threading.Event()

    orig_init = MCPProgressReporter.__init__

    def _fast_heartbeat_init(self: MCPProgressReporter, session, **kwargs) -> None:
        kwargs["min_interval_seconds"] = 0.0
        kwargs["heartbeat_interval_seconds"] = 0.05
        orig_init(self, session, **kwargs)

    monkeypatch.setattr(MCPProgressReporter, "__init__", _fast_heartbeat_init)

    def _slow_run(self: GraphUpdater, force: bool = False) -> None:
        self._go_rows.reset_counts()
        self._run_started_at = 0.0
        self._emit_progress(
            IndexingPhase.PARSING_FILES,
            files_processed=1,
            files_total=4,
            detail="simulating long file parse",
        )
        self._go_rows.nodes_emitted = 17
        self._go_rows.relationships_emitted = 29
        entered.set()
        assert release.wait(HANDOFF_TIMEOUT_S)
        self._emit_progress(
            IndexingPhase.PARSING_FILES,
            files_processed=4,
            files_total=4,
        )

    progress_events: list[tuple[float, float | None, str | None]] = []
    heartbeat_seen = asyncio.Event()

    async def on_progress(
        progress: float, total: float | None, message: str | None
    ) -> None:
        progress_events.append((progress, total, message))
        # After entered is set, waiting for at least two events while blocked
        # proves the periodic heartbeat fired during the stall.
        if entered.is_set() and len(progress_events) >= 4:
            heartbeat_seen.set()

    server, ingestor = mcp_server.create_server()
    with patch.object(GraphUpdater, "run", _slow_run), ingestor:
        async with Client(server, mode="legacy") as client:
            index_task = asyncio.create_task(
                client.call_tool(
                    cs.MCPToolName.INDEX_REPOSITORY,
                    {},
                    progress_callback=on_progress,
                )
            )
            try:
                assert await asyncio.to_thread(entered.wait, HANDOFF_TIMEOUT_S)
                # Poll indexing_status while index_repository still holds _ingestor_lock.
                with anyio.fail_after(HANDOFF_TIMEOUT_S):
                    mid_res = await client.call_tool(cs.MCPToolName.INDEXING_STATUS, {})
                mid = json.loads(_text(mid_res))
                assert mid["state"] == "running"
                assert mid["operation"] == cs.MCPToolName.INDEX_REPOSITORY.value
                assert mid["phase"] == IndexingPhase.PARSING_FILES.value
                assert mid["files_processed"] == 1
                assert mid["files_total"] == 4
                assert mid["files_total_known"] is True
                assert mid["nodes_created"] == 17
                assert mid["relationships_created"] == 29
                assert mid["overall_progress_known"] is False

                # Wait for heartbeat notifications while the worker remains blocked.
                with anyio.fail_after(HANDOFF_TIMEOUT_S):
                    await heartbeat_seen.wait()

                release.set()
                with anyio.fail_after(HANDOFF_TIMEOUT_S):
                    final_res = await index_task
            finally:
                release.set()
                if not index_task.done():
                    index_task.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await index_task

            after = json.loads(
                _text(await client.call_tool(cs.MCPToolName.INDEXING_STATUS, {}))
            )

    assert final_res.is_error is False
    assert _text(final_res) == cs.MCP_INDEX_SUCCESS_PROJECT.format(
        path=sample_repo, project_name=derive_project_name(sample_repo)
    )
    assert len(progress_events) >= 5
    # Heartbeat carried live node/relationship counts even while GraphUpdater.run was blocked.
    assert any(
        "nodes=17" in (msg or "") and "relationships=29" in (msg or "")
        for _, _, msg in progress_events
    )
    assert after["state"] == "completed"
    assert after["files_processed"] == 4
    assert after["files_total"] == 4


async def test_index_repository_error_preserves_failure_result_and_updates_status(
    sample_repo: Path,
) -> None:
    def _boom(self: GraphUpdater, force: bool = False) -> None:
        self._emit_progress(
            IndexingPhase.PARSING_FILES, files_processed=0, files_total=3
        )
        raise RuntimeError("disk full")

    progress_events: list[tuple[float, float | None, str | None]] = []

    async def on_progress(
        progress: float, total: float | None, message: str | None
    ) -> None:
        progress_events.append((progress, total, message))

    server, ingestor = mcp_server.create_server()
    with patch.object(GraphUpdater, "run", _boom), ingestor:
        async with Client(server, mode="legacy") as client:
            result = await client.call_tool(
                cs.MCPToolName.INDEX_REPOSITORY,
                {},
                progress_callback=on_progress,
            )
            status = json.loads(
                _text(await client.call_tool(cs.MCPToolName.INDEXING_STATUS, {}))
            )

    assert _text(result) == cs.MCP_INDEX_ERROR.format(error="disk full")
    assert any("phase=failed" in (msg or "") for _, _, msg in progress_events)
    assert status["state"] == "failed"
    assert status["phase"] == IndexingPhase.FAILED.value
    assert status["error"] == "disk full"


async def test_cancelled_index_stops_progress_and_keeps_session_alive(
    sample_repo: Path,
) -> None:
    entered = threading.Event()
    release = threading.Event()

    def _blocked_run(self: GraphUpdater, force: bool = False) -> None:
        entered.set()
        release.wait(HANDOFF_TIMEOUT_S)

    async def on_progress(
        progress: float, total: float | None, message: str | None
    ) -> None:
        return None

    server, ingestor = mcp_server.create_server()
    with patch.object(GraphUpdater, "run", _blocked_run), ingestor:
        async with Client(server, mode="legacy") as client:
            try:
                async with anyio.create_task_group() as calls:
                    calls.start_soon(
                        client.call_tool,
                        cs.MCPToolName.INDEX_REPOSITORY,
                        {},
                        None,
                        on_progress,
                    )
                    assert await asyncio.to_thread(entered.wait, HANDOFF_TIMEOUT_S)
                    calls.cancel_scope.cancel()
                release.set()
                with anyio.fail_after(HANDOFF_TIMEOUT_S):
                    status_res = await client.call_tool(
                        cs.MCPToolName.INDEXING_STATUS, {}
                    )
                assert status_res.is_error is False
            finally:
                release.set()


async def test_progress_reporter_throttling_and_filtering_counts() -> None:
    sent: list[tuple[float, float | None, str | None]] = []

    class _FakeSession:
        async def report_progress(
            self,
            progress: float,
            total: float | None = None,
            message: str | None = None,
        ) -> None:
            sent.append((progress, total, message))

    reporter = MCPProgressReporter(
        _FakeSession(),
        min_interval_seconds=60.0,
    )
    # First event and total-becoming-known emit immediately.
    assert reporter.emit(
        IndexingProgressEvent(phase=IndexingPhase.PARSING_FILES, elapsed_seconds=0.1)
    )
    assert reporter.emit(
        IndexingProgressEvent(
            phase=IndexingPhase.PARSING_FILES,
            elapsed_seconds=0.2,
            files_processed=0,
            files_total=10,
        )
    )
    # High-frequency same-phase updates within min_interval_seconds are throttled.
    assert not reporter.emit(
        IndexingProgressEvent(
            phase=IndexingPhase.PARSING_FILES,
            elapsed_seconds=0.3,
            files_processed=1,
            files_total=10,
        )
    )
    # Phase transitions and terminal events bypass throttling immediately.
    assert reporter.emit(
        IndexingProgressEvent(
            phase=IndexingPhase.RESOLVING_CALLS,
            elapsed_seconds=0.4,
            files_processed=0,
            files_total=10,
        )
    )
    assert reporter.emit(
        IndexingProgressEvent(
            phase=IndexingPhase.COMPLETED,
            elapsed_seconds=0.5,
            files_processed=10,
            files_total=10,
            nodes_created=5,
            relationships_created=3,
        )
    )
    await reporter.drain()
    assert [seq for seq, _, _ in sent] == [1.0, 2.0, 3.0, 4.0]
    assert all(total is None for _, total, _ in sent)

    # FilteringIngestor counts only emitted rows and resets cleanly between runs.
    class _NoopIngestor:
        def ensure_node_batch(self, label: str, properties: object) -> None:
            pass

        def ensure_relationship_batch(
            self,
            from_spec: object,
            rel_type: str,
            to_spec: object,
            *args: object,
            **kwargs: object,
        ) -> None:
            pass

        def flush_all(self) -> None:
            pass

    gate = FilteringIngestor(_NoopIngestor(), default_capture())  # type: ignore[arg-type]
    gate.ensure_node_batch(cs.NodeLabel.FUNCTION, {"qualified_name": "a.f"})
    gate.ensure_relationship_batch(
        (cs.NodeLabel.FUNCTION, "qualified_name", "a.f"),
        cs.RelationshipType.CALLS,
        (cs.NodeLabel.FUNCTION, "qualified_name", "a.g"),
    )
    assert gate.nodes_emitted == 1
    assert gate.relationships_emitted == 1
    gate.reset_counts()
    assert gate.nodes_emitted == 0
    assert gate.relationships_emitted == 0


def test_graph_updater_holds_sync_lock_across_progress_callbacks(
    sample_repo: Path,
) -> None:
    """Progress emission must run inside run()'s checkout lock, not take its own."""
    from codebase_rag import sync_lock
    from codebase_rag.parser_loader import load_parsers

    parsers, queries = load_parsers()
    project_name = derive_project_name(sample_repo)
    observed_phases: list[IndexingPhase] = []
    other_thread_blocked: list[bool] = []
    acquire_calls = 0
    real_try_acquire = sync_lock._try_acquire

    def _counting_try_acquire(
        key: str, repo_path: Path, lock_path: Path, project_name: str
    ) -> bool:
        nonlocal acquire_calls
        acquire_calls += 1
        return real_try_acquire(key, repo_path, lock_path, project_name)

    def _on_progress(event: IndexingProgressEvent) -> None:
        observed_phases.append(event.phase)
        # While run() is in progress, another thread cannot acquire the checkout lock.
        blocked = False

        def _probe() -> None:
            nonlocal blocked
            try:
                with repo_sync_lock(sample_repo, project_name):
                    pass
            except SyncInProgressError:
                blocked = True

        probe = threading.Thread(target=_probe)
        probe.start()
        probe.join(timeout=HANDOFF_TIMEOUT_S)
        assert not probe.is_alive()
        other_thread_blocked.append(blocked)

    _server, ingestor = mcp_server.create_server()
    with (
        patch.object(sync_lock, "_try_acquire", side_effect=_counting_try_acquire),
        ingestor,
    ):
        updater = GraphUpdater(
            ingestor=ingestor,
            repo_path=sample_repo,
            parsers=parsers,
            queries=queries,
            project_name=project_name,
            progress_callback=_on_progress,
        )
        updater.run()

    assert len(observed_phases) >= 3
    assert IndexingPhase.PREPARING in observed_phases
    assert IndexingPhase.COMPLETED in observed_phases
    assert all(other_thread_blocked)
    # One acquire by run(), plus one refused attempt per progress probe (never
    # re-acquired/released inside _emit_progress).
    assert acquire_calls == 1 + len(observed_phases)
    # After run() returns, the checkout sync lock must be released cleanly.
    with repo_sync_lock(sample_repo, project_name):
        pass


def test_an_unchanged_file_that_parses_again_is_counted_once(tmp_path: Path) -> None:
    """`util.js` beside `util.py` renames both modules, so the unchanged
    `util.py` parses again: an update must not report "5 of 4 files"."""
    from codebase_rag.parser_loader import load_parsers

    parsers, queries = load_parsers()
    if cs.SupportedLanguage.JS not in parsers:
        pytest.skip("the JavaScript grammar is not installed")
    root = tmp_path / "repo"
    root.mkdir()
    for name in ("a", "util", "z"):
        (root / f"{name}.py").write_text(f"def {name}(): pass\n", encoding="utf-8")
    events: list[IndexingProgressEvent] = []
    _server, ingestor = mcp_server.create_server()
    with ingestor:
        for callback in (None, events.append):
            GraphUpdater(
                ingestor=ingestor,
                repo_path=root,
                parsers=parsers,
                queries=queries,
                progress_callback=callback,
            ).run()
            (root / "util.js").write_text("function u() {}\n", encoding="utf-8")

    parsing = [
        (e.files_processed, e.files_total)
        for e in events
        if e.phase == IndexingPhase.PARSING_FILES and e.files_total is not None
    ]
    assert parsing == [(2, 4), (3, 4), (4, 4)]


@pytest.mark.parametrize("engine", ["python", "rust"])
def test_every_file_is_counted_whichever_engine_walks_its_calls(
    tmp_path: Path, engine: str
) -> None:
    """The Rust engine walks the calls of its files at once, before the loop
    that counts them: a finished run must not report "0 of 3 files"."""
    from codebase_rag.index_engine import parse_index_engine
    from codebase_rag.parser_loader import load_parsers

    parsers, queries = load_parsers()
    if cs.SupportedLanguage.JS not in parsers:
        pytest.skip("the JavaScript grammar is not installed")
    root = tmp_path / "js_repo"
    root.mkdir()
    for name in ("a", "b", "c"):
        (root / f"{name}.js").write_text(
            f"function {name}() {{}}\nfunction call_{name}() {{ {name}() }}\n",
            encoding="utf-8",
        )
    events: list[IndexingProgressEvent] = []
    _server, ingestor = mcp_server.create_server()
    with ingestor:
        GraphUpdater(
            ingestor=ingestor,
            repo_path=root,
            parsers=parsers,
            queries=queries,
            index_engine=parse_index_engine(engine),
            progress_callback=events.append,
        ).run()

    resolving = [e for e in events if e.phase == IndexingPhase.RESOLVING_CALLS]
    assert (resolving[-1].files_processed, resolving[-1].files_total) == (3, 3)
    assert events[-1].phase == IndexingPhase.COMPLETED
    assert (events[-1].files_processed, events[-1].files_total) == (3, 3)
