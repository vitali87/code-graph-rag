"""Markers of runs whose process exited, for a deleted or pruned project (#2479).

A marker sits on its own node, out of a delete's reach. One whose run died
after its first write kept the project in `cgr status` as interrupted once
the project was gone, and kept `cgr prune` from removing a project whose
sync died with its checkout. Only a run this host can prove exited goes; a
run elsewhere may still be writing (#1709).
"""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Iterator
from unittest.mock import MagicMock, patch

import pytest

from codebase_rag import constants as cs
from codebase_rag import cypher_queries as cq
from codebase_rag.sync_guard import (
    StrandedRun,
    WritingRuns,
    exited_runs,
    retire_exited_runs,
    take_over_runs,
    writing_runs,
)
from codebase_rag.types_defs import PropertyDict, ResultRow
from codebase_rag.utils.process_owner import process_host


@pytest.fixture(autouse=True)
def _identified_process_table() -> Iterator[None]:
    with patch(
        "codebase_rag.utils.process_owner.process_table_identified", return_value=True
    ):
        yield


def _gone_pid() -> int:
    child = subprocess.Popen([sys.executable, "-c", ""])
    child.wait()
    return child.pid


def _owner(run_id: str, pid: int, host: str | None = None) -> ResultRow:
    return {
        cs.KEY_RUN_ID: run_id,
        cs.KEY_OWNER_HOST: process_host() if host is None else host,
        cs.KEY_OWNER_PID: pid,
    }


class Store:
    def __init__(self, owners: list[ResultRow]) -> None:
        self.owners = owners
        self.writes: list[tuple[str, PropertyDict]] = []
        self.ingestor = MagicMock()
        self.ingestor.fetch_all.side_effect = self.fetch_all
        self.ingestor.execute_write.side_effect = self.execute_write

    def fetch_all(
        self, query: str, params: PropertyDict | None = None
    ) -> list[ResultRow]:
        assert query == cq.CYPHER_WRITING_RUNS, query
        assert params == {cs.KEY_PROJECT_NAME: "gone"}
        return self.owners

    def execute_write(self, query: str, params: PropertyDict | None = None) -> None:
        self.writes.append((query, dict(params or {})))


def test_exited_runs_and_retire_exited_runs() -> None:
    dead = _gone_pid()
    store = Store(
        [
            _owner("mcp-dead", dead),
            _owner("mcp-alive", os.getppid()),
            _owner("elsewhere", dead, host="another-host"),
        ]
    )
    assert exited_runs(store.ingestor, "gone") == [
        StrandedRun("mcp-dead", process_host(), dead)
    ]

    retire_store = Store([_owner("cli-sync", dead)])
    retire_exited_runs(retire_store.ingestor, "gone")
    assert retire_store.writes == [
        (
            cq.CYPHER_RETIRE_STRANDED_RUN,
            {
                cs.KEY_PROJECT_NAME: "gone",
                cs.KEY_RUN_ID: "cli-sync",
                cs.KEY_OWNER_HOST: process_host(),
                cs.KEY_OWNER_PID: dead,
            },
        )
    ]

    # Unreadable store and failed retire both fail softly.
    broken = MagicMock()
    broken.fetch_all.side_effect = RuntimeError("store down")
    retire_exited_runs(broken, "gone")
    broken.execute_write.assert_not_called()

    fail_store = Store([_owner("mcp-dead", dead)])
    fail_store.ingestor.execute_write.side_effect = RuntimeError("connection reset")
    retire_exited_runs(fail_store.ingestor, "gone")


def test_writing_runs_and_take_over_runs() -> None:
    dead = _gone_pid()

    # Legacy marker with no process info is treated as live, never exited.
    legacy = Store(
        [{cs.KEY_RUN_ID: None, cs.KEY_OWNER_HOST: None, cs.KEY_OWNER_PID: None}]
    )
    assert writing_runs(legacy.ingestor, "gone", own_run_id="prune-1") == WritingRuns(
        live=True, exited=[]
    )
    assert exited_runs(legacy.ingestor, "gone") == []

    # Mixed markers split live/exited and ignore caller's own run id.
    mixed = Store(
        [
            _owner("prune-1", os.getpid()),
            _owner("mcp-dead", dead),
            _owner("elsewhere", dead, host="another-host"),
        ]
    )
    assert writing_runs(mixed.ingestor, "gone", own_run_id="prune-1") == WritingRuns(
        live=True, exited=[StrandedRun("mcp-dead", process_host(), dead)]
    )

    own_only = Store([_owner("prune-1", os.getpid())])
    assert writing_runs(own_only.ingestor, "gone", own_run_id="prune-1") == WritingRuns(
        live=False, exited=[]
    )

    broken = MagicMock()
    broken.fetch_all.side_effect = RuntimeError("store down")
    with pytest.raises(RuntimeError):
        writing_runs(broken, "gone", own_run_id="prune-1")

    # take_over_runs marks before retiring, no-ops on empty, stops if mark fails.
    take_store = Store([])
    run = StrandedRun("mcp-dead", process_host(), dead)
    take_over_runs(take_store.ingestor, "gone", "prune-1", [run])
    (mark, mark_params), (retire, retire_params) = take_store.writes
    assert mark == cq.CYPHER_MARK_RUN_INCOMPLETE
    assert mark_params[cs.KEY_RUN_ID] == "prune-1"
    assert mark_params[cs.KEY_WRITING] is True
    assert mark_params[cs.KEY_OWNER_PID] == os.getpid()
    assert retire == cq.CYPHER_RETIRE_STRANDED_RUN
    assert retire_params[cs.KEY_RUN_ID] == "mcp-dead"

    empty_store = Store([])
    take_over_runs(empty_store.ingestor, "gone", "prune-1", [])
    assert empty_store.writes == []

    fail_store = Store([])
    fail_store.ingestor.execute_write.side_effect = RuntimeError("connection reset")
    with pytest.raises(RuntimeError):
        take_over_runs(fail_store.ingestor, "gone", "prune-1", [run])
    assert fail_store.ingestor.execute_write.call_count == 1
