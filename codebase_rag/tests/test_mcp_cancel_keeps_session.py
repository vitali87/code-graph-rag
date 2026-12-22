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
from codebase_rag.mcp import server as mcp_server
from codebase_rag.mcp.tools import MCPToolsRegistry, _run_in_thread
from codebase_rag.tests.time_bounds import HANDOFF_TIMEOUT_S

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
