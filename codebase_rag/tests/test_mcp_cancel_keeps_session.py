"""A cancelled MCP call must end that call only, never the client's session.

An MCP server cancels a request through the call's own anyio cancel scope. The
scope recognises only the cancellation it delivered: `_run_in_thread` swallowed
that one while its thread finished and then raised a new one, which passed the
scope, cancelled the session's task group and shut the server down. The next
call was answered "Connection closed".
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import MagicMock, patch

import anyio
import pytest
from mcp import Client
from mcp.types import CallToolResult, TextContent

from codebase_rag import constants as cs
from codebase_rag import cypher_queries as cq
from codebase_rag.graph_updater import ReingestAborted
from codebase_rag.mcp import server as mcp_server
from codebase_rag.mcp.tools import MCPToolsRegistry, _run_in_thread
from codebase_rag.tests.time_bounds import HANDOFF_TIMEOUT_S
from codebase_rag.types_defs import PropertyValue, ResultRow
from codebase_rag.utils.path_utils import derive_project_name

# A loop with nothing to do schedules a handful of callbacks in this long; one
# that is handed the same cancellation again on every pass, thousands.
IDLE_WINDOW_S = 0.05
IDLE_CALLBACKS = 25


class _Gate:
    """A thread body that runs until the test lets it finish."""

    def __init__(self, failure: Exception | None = None) -> None:
        self.started = threading.Event()
        self.release = threading.Event()
        self.finished = threading.Event()
        self.failure = failure

    def __call__(self, *_args: str) -> str:
        self.started.set()
        self.release.wait(HANDOFF_TIMEOUT_S)
        self.finished.set()
        if self.failure is not None:
            raise self.failure
        return "indexed"

    async def wait_started(self) -> None:
        assert await asyncio.to_thread(self.started.wait, HANDOFF_TIMEOUT_S)


@pytest.fixture
def gate() -> Iterator[_Gate]:
    gate = _Gate()
    yield gate
    gate.release.set()


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "proj"
    root.mkdir()
    (root / "lib.py").write_text("def helper():\n    return 1\n", encoding="utf-8")
    monkeypatch.setenv(cs.MCPEnvVar.TARGET_REPO_PATH, str(root))
    return root


def _text(result: CallToolResult) -> str:
    (content,) = result.content
    assert isinstance(content, TextContent)
    return content.text


@pytest.mark.parametrize(
    "failure", [None, RuntimeError("store down")], ids=["finishes", "fails"]
)
async def test_the_session_answers_after_a_cancelled_call(
    repo: Path, failure: Exception | None
) -> None:
    gate = _Gate(failure)
    ran_after_index: list[bool] = []

    def delete(_registry: MCPToolsRegistry, project_name: str) -> dict[str, str | bool]:
        ran_after_index.append(gate.finished.is_set())
        return {"success": True, "project": project_name}

    with (
        patch.object(mcp_server, "LazyCypherGenerator", MagicMock()),
        patch.object(MCPToolsRegistry, "_index_repository_sync", gate),
        patch.object(MCPToolsRegistry, "_delete_project_sync", delete),
    ):
        server, _ingestor = mcp_server.create_server()
        async with Client(server, mode="legacy") as client:
            try:
                async with anyio.create_task_group() as calls:
                    calls.start_soon(client.call_tool, cs.MCPToolName.INDEX_REPOSITORY)
                    await gate.wait_started()
                    calls.cancel_scope.cancel()

                with anyio.fail_after(HANDOFF_TIMEOUT_S):
                    async with anyio.create_task_group() as calls:
                        calls.start_soon(
                            client.call_tool,
                            cs.MCPToolName.DELETE_PROJECT,
                            {"project_name": "proj"},
                        )
                        # The delete waits for the lock the cancelled index
                        # still holds, so its thread is let go only now.
                        await asyncio.sleep(IDLE_WINDOW_S)
                        gate.release.set()
                    after = await client.call_tool(
                        cs.MCPToolName.READ_FILE, {"file_path": "lib.py"}
                    )
            finally:
                gate.release.set()

    assert ran_after_index == [True]
    assert after.is_error is False
    assert "def helper" in _text(after)


async def test_a_cancelled_scope_ends_without_cancelling_its_caller(
    gate: _Gate,
) -> None:
    async def cancel_once_running(scope: anyio.CancelScope) -> None:
        await gate.wait_started()
        scope.cancel()
        gate.release.set()

    async with anyio.create_task_group() as tasks:
        with anyio.CancelScope() as scope:
            tasks.start_soon(cancel_once_running, scope)
            await _run_in_thread(gate)

    assert scope.cancelled_caught
    assert gate.finished.is_set()


async def test_waiting_for_a_cancelled_thread_leaves_the_event_loop_idle(
    gate: _Gate,
) -> None:
    scope = anyio.CancelScope()

    async def call() -> None:
        with scope:
            await _run_in_thread(gate)

    loop = asyncio.get_running_loop()
    async with anyio.create_task_group() as tasks:
        tasks.start_soon(call)
        await gate.wait_started()
        scope.cancel()
        with patch.object(loop, "call_soon", wraps=loop.call_soon) as scheduled:
            await asyncio.sleep(IDLE_WINDOW_S)
        assert not gate.finished.is_set()
        gate.release.set()

    assert scheduled.call_count < IDLE_CALLBACKS


# Negative: what must not change.


async def test_a_call_nobody_cancelled_still_raises_its_own_failure() -> None:
    failing = _Gate(RuntimeError("store down"))
    failing.release.set()

    with anyio.CancelScope() as scope:
        with pytest.raises(RuntimeError, match="store down"):
            await _run_in_thread(failing)

    assert not scope.cancelled_caught


async def test_cancelling_the_whole_session_is_not_swallowed(gate: _Gate) -> None:
    # A shutdown cancels the scope around every call: the call has to pass it
    # on, or the server would go on serving a client that has left.
    reached = False
    with anyio.CancelScope() as session:
        async with anyio.create_task_group() as tasks:

            async def shut_down() -> None:
                await gate.wait_started()
                session.cancel()
                gate.release.set()

            tasks.start_soon(shut_down)
            await _run_in_thread(gate)
            reached = True

    assert session.cancelled_caught
    assert not reached


async def test_cancelling_wipe_preserves_database_wide_guard(
    repo: Path, gate: _Gate
) -> None:
    ingestor = MagicMock()
    ingestor.clean_database.side_effect = gate
    registry = MCPToolsRegistry(
        project_root=str(repo), ingestor=ingestor, cypher_gen=MagicMock()
    )
    clear_embeddings = MagicMock()

    with patch("codebase_rag.mcp.tools.clear_all_embeddings", clear_embeddings):
        with anyio.CancelScope() as scope:
            async with anyio.create_task_group() as tasks:

                async def cancel_mid_wipe() -> None:
                    await gate.wait_started()
                    scope.cancel()
                    gate.release.set()

                tasks.start_soon(cancel_mid_wipe)
                await registry.wipe_database(confirm=True)

    assert scope.cancelled_caught
    assert gate.finished.is_set()
    clear_embeddings.assert_not_called()
    assert registry._graph_incomplete is True
    assert registry._incomplete_unbounded is True
    assert registry._incomplete_project is None
    # A single-project clear must not retire the database-wide guard.
    assert registry._require_marker_cleared("proj") is None
    assert registry._graph_incomplete is True
    assert registry._incomplete_unbounded is True
    assert (
        registry._incomplete_refusal("proj", cs.MCPToolName.QUERY_CODE_GRAPH)
        is not None
    )


@pytest.mark.parametrize("tool", ["write_file", "surgical_replace_code"])
async def test_cancelling_file_edit_still_refreshes_graph_before_unlocking(
    repo: Path, gate: _Gate, tool: str
) -> None:
    registry = MCPToolsRegistry(
        project_root=str(repo), ingestor=MagicMock(), cypher_gen=MagicMock()
    )
    delta_calls: list[list[str]] = []

    def record_delta(
        paths: list[str], _bases: dict[str, bytes | None] | None = None
    ) -> tuple[str, str]:
        delta_calls.append(paths)
        return "", ""

    if tool == "write_file":
        orig_write = registry._write_file_and_record

        def gated_write(
            file_path: str, content: str
        ) -> tuple[dict[str, bytes | None], object]:
            gate()
            return orig_write(file_path, content)

        patch_target = patch.object(
            registry, "_write_file_and_record", side_effect=gated_write
        )
    else:
        orig_replace = registry._surgical_replace_and_record

        def gated_replace(
            file_path: str, target_code: str, replacement_code: str
        ) -> tuple[dict[str, bytes | None], str]:
            gate()
            return orig_replace(file_path, target_code, replacement_code)

        patch_target = patch.object(
            registry, "_surgical_replace_and_record", side_effect=gated_replace
        )

    with (
        patch_target,
        patch.object(registry, "_write_delta", side_effect=record_delta),
    ):
        with anyio.CancelScope() as scope:
            async with anyio.create_task_group() as tasks:

                async def cancel_mid_edit() -> None:
                    await gate.wait_started()
                    scope.cancel()
                    gate.release.set()

                tasks.start_soon(cancel_mid_edit)
                if tool == "write_file":
                    await registry.write_file("lib.py", "def helper():\n    return 2\n")
                else:
                    await registry.surgical_replace_code(
                        "lib.py", "return 1", "return 2"
                    )

    assert scope.cancelled_caught
    assert gate.finished.is_set()
    assert "return 2" in (repo / "lib.py").read_text(encoding="utf-8")
    assert delta_calls == [["lib.py"]]


def _keep_run_marks(ingestor: MagicMock) -> None:
    """Have `ingestor` keep the incomplete-run marks written to it."""
    marks: dict[PropertyValue, PropertyValue] = {}

    def write(query: str, params: dict[str, PropertyValue]) -> None:
        if query == cq.CYPHER_MARK_RUN_INCOMPLETE:
            marks[params[cs.KEY_RUN_ID]] = params[cs.KEY_WRITING]
        elif query == cq.CYPHER_CLEAR_PROJECT_INCOMPLETE:
            marks.pop(params[cs.KEY_RUN_ID], None)

    def read(query: str, _params: object = None) -> list[ResultRow]:
        if query != cq.CYPHER_PROJECT_IS_INCOMPLETE:
            return []
        return [
            {"run_incomplete": True, "writing": writing} for writing in marks.values()
        ]

    ingestor.execute_write.side_effect = write
    ingestor.fetch_all.side_effect = read


@pytest.mark.parametrize("cancelled", [True, False], ids=["cancelled", "answered"])
@pytest.mark.parametrize("tool", ["write_file", "surgical_replace_code"])
async def test_a_cancelled_edit_whose_refresh_aborts_refuses_later_reads(
    repo: Path, gate: _Gate, tool: str, cancelled: bool
) -> None:
    # The refresh stops before its first graph write and says so in the
    # result. A cancelled caller never gets that result, so the graph's reads
    # have to refuse in its place (#4268 review).
    ingestor = MagicMock()
    project = derive_project_name(repo)
    ingestor.list_projects.return_value = [project]
    _keep_run_marks(ingestor)
    registry = MCPToolsRegistry(
        project_root=str(repo), ingestor=ingestor, cypher_gen=MagicMock()
    )

    def aborted_observe(*_args: object, **_kwargs: object) -> None:
        gate()
        raise ReingestAborted("lib.py could not be read")

    with (
        patch.object(registry, "_hydrate_reingest_updater", MagicMock()),
        patch("codebase_rag.mcp.tools.sd.observe", side_effect=aborted_observe),
    ):
        answers: list[str] = []
        with anyio.CancelScope() as scope:
            async with anyio.create_task_group() as tasks:

                async def let_go() -> None:
                    await gate.wait_started()
                    if cancelled:
                        scope.cancel()
                    gate.release.set()

                tasks.start_soon(let_go)
                if tool == "write_file":
                    answer = await registry.write_file(
                        "lib.py", "def helper():\n    return 2\n"
                    )
                else:
                    answer = await registry.surgical_replace_code(
                        "lib.py", "return 1", "return 2"
                    )
                answers.append(str(answer))

    assert "return 2" in (repo / "lib.py").read_text(encoding="utf-8")
    assert scope.cancelled_caught is cancelled
    # A server started later knows only what the graph's store says.
    restarted = MCPToolsRegistry(
        project_root=str(repo), ingestor=ingestor, cypher_gen=MagicMock()
    )
    refusals = [
        server._incomplete_refusal(project, cs.MCPToolName.QUERY_CODE_GRAPH)
        for server in (registry, restarted)
    ]
    if cancelled:
        assert None not in refusals
    else:
        assert "could not be read" in answers[0]
        assert refusals == [None, None]


async def test_an_edit_of_another_file_does_not_reopen_the_graph(
    repo: Path, gate: _Gate
) -> None:
    # The next edit refreshes its own file only, so it must not settle the
    # mark a cancelled one left (#4268 review).
    ingestor = MagicMock()
    project = derive_project_name(repo)
    ingestor.list_projects.return_value = [project]
    ingestor.fetch_all.return_value = []
    registry = MCPToolsRegistry(
        project_root=str(repo), ingestor=ingestor, cypher_gen=MagicMock()
    )
    registry._live_updater = MagicMock(repo_path=repo, project_name=project)

    def aborted_observe(*_args: object, **_kwargs: object) -> None:
        gate()
        raise ReingestAborted("lib.py could not be read")

    with patch("codebase_rag.mcp.tools.sd.observe", side_effect=aborted_observe):
        with anyio.CancelScope() as scope:
            async with anyio.create_task_group() as tasks:

                async def cancel_mid_refresh() -> None:
                    await gate.wait_started()
                    scope.cancel()
                    gate.release.set()

                tasks.start_soon(cancel_mid_refresh)
                await registry.write_file("lib.py", "def helper():\n    return 2\n")
    assert scope.cancelled_caught

    with patch("codebase_rag.mcp.tools.sd.observe", return_value={}) as observe:
        await registry.write_file("other.py", "X = 1\n")

    observe.assert_not_called()
    assert registry._incomplete_refusal(project, cs.MCPToolName.QUERY_CODE_GRAPH)


@pytest.mark.asyncio
async def test_cancelling_structural_replace_waits_for_worker_and_refreshes_graph(
    repo: Path, gate: _Gate
) -> None:
    target = repo / "lib.py"
    target.write_text("def helper():\n    return 1\n", encoding="utf-8")

    registry = MCPToolsRegistry(
        project_root=str(repo), ingestor=MagicMock(), cypher_gen=MagicMock()
    )
    delta_calls: list[list[str]] = []

    def record_delta(paths: list[str]) -> str:
        delta_calls.append(paths)
        return ""

    def gated_replace(
        _pattern: str,
        _rewrite: str,
        *,
        language: str | None = None,
        dry_run: bool = True,
        skipped: list[str] | None = None,
    ) -> list[dict[str, object]]:
        del language, skipped
        gate()
        if not dry_run:
            target.write_text("def helper():\n    return 2\n", encoding="utf-8")
        return [
            {
                "file": "lib.py",
                "matches": 1,
                "diff": "-    return 1\n+    return 2\n",
                "applied": not dry_run,
            }
        ]

    with (
        patch("codebase_rag.tools.structural_editor.has_ast_grep", return_value=True),
        patch.object(
            type(registry.ast_grep_service), "replace", side_effect=gated_replace
        ),
        patch.object(registry, "_delta_after_write", side_effect=record_delta),
    ):
        with anyio.CancelScope() as scope:
            async with anyio.create_task_group() as tasks:

                async def cancel_mid_replace() -> None:
                    await gate.wait_started()
                    scope.cancel()
                    gate.release.set()

                tasks.start_soon(cancel_mid_replace)
                await registry.structural_replace("return 1", "return 2", dry_run=False)

    assert scope.cancelled_caught
    assert gate.finished.is_set()
    assert "return 2" in target.read_text(encoding="utf-8")
    assert delta_calls == [["lib.py"]]
