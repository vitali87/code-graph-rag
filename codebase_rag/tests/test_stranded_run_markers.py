# A full rebuild retires the incomplete-run markers of runs it supersedes
# (review of PR #3493). An MCP server marks with a run id of its own and
# only that run cleared it, so one whose process died after its first write
# left the project refused for good: by its reads, by `cgr rename` and
# `cgr change-signature`, and in `cgr status`. The CLI sync's side is in
# test_cli_sync_incomplete_marker.py and test_status_syncs_from_graph.py.

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from codebase_rag import constants as cs
from codebase_rag import cypher_queries as cq
from codebase_rag.mcp.tools import MCPToolsRegistry
from codebase_rag.sync_guard import StrandedRun, retire_stranded_runs, stranded_runs
from codebase_rag.types_defs import PropertyDict, ResultRow
from codebase_rag.utils.path_utils import derive_project_name
from codebase_rag.utils.process_owner import process_host

DEAD_RUN = "mcp-dead"


@pytest.fixture(autouse=True)
def _identified_process_table() -> Iterator[None]:
    """A host whose name tells its process table apart, as Linux's does.

    On Windows the name is the hostname alone, so nothing is
    stranded there; these tests are about what follows once a run is.
    """
    with patch(
        "codebase_rag.utils.process_owner.process_table_identified", return_value=True
    ):
        yield


def _gone_pid() -> int:
    """The pid of a process that has exited and been reaped."""
    child = subprocess.Popen([sys.executable, "-c", ""])
    child.wait()
    return child.pid


def _marker(run_id: str, pid: int | None, host: str | None = None) -> ResultRow:
    """A marker row as `CYPHER_STRANDED_RUN_IDS` returns it."""
    return {
        cs.KEY_RUN_ID: run_id,
        cs.KEY_OWNER_HOST: process_host() if host is None else host,
        cs.KEY_OWNER_PID: pid,
    }


class Store:
    """The ingestor double: the other runs' markers, and every write recorded."""

    def __init__(self, stranded: list[ResultRow]) -> None:
        self.stranded = stranded
        self.reads: list[PropertyDict] = []
        self.writes: list[tuple[str, PropertyDict]] = []
        self.ingestor = MagicMock()
        self.ingestor.fetch_all.side_effect = self.fetch_all
        self.ingestor.execute_write.side_effect = self.execute_write

    def fetch_all(
        self, query: str, params: PropertyDict | None = None
    ) -> list[ResultRow]:
        if query == cq.CYPHER_STRANDED_RUN_IDS:
            self.reads.append(dict(params or {}))
            return self.stranded
        return []

    def execute_write(self, query: str, params: PropertyDict | None = None) -> None:
        self.writes.append((query, dict(params or {})))

    def queries(self) -> list[str]:
        return [query for query, _params in self.writes]


@pytest.fixture
def project_root(tmp_path: Path) -> Path:
    (tmp_path / "app.py").write_text("def main(): pass\n", encoding="utf-8")
    return tmp_path


def _registry(root: Path, store: Store) -> MCPToolsRegistry:
    registry = MCPToolsRegistry(
        project_root=str(root), ingestor=store.ingestor, cypher_gen=MagicMock()
    )
    store.ingestor.list_projects.return_value = [derive_project_name(root)]
    return registry


# --- the MCP server's full update and re-index ----------------------------------


async def test_mcp_update_handles_stranded_live_empty_and_failing_runs(
    project_root: Path,
) -> None:
    dead = _gone_pid()
    # Stranded run forces full rebuild and retires it after clearing own marker.
    store = Store([_marker(DEAD_RUN, dead)])
    registry = _registry(project_root, store)
    with patch("codebase_rag.mcp.tools.GraphUpdater") as updater_cls:
        result = await registry.update_repository()
    assert "Error" not in result, result
    updater_cls.return_value.run.assert_called_once_with(force=True)
    assert store.reads == [
        {
            cs.KEY_PROJECT_NAME: derive_project_name(project_root),
            cs.KEY_RUN_ID: registry._run_id,
        }
    ]
    queries = store.queries()
    assert queries.index(cq.CYPHER_RETIRE_STRANDED_RUN) > queries.index(
        cq.CYPHER_CLEAR_PROJECT_INCOMPLETE
    )
    assert store.writes[-1] == (
        cq.CYPHER_RETIRE_STRANDED_RUN,
        {cs.KEY_PROJECT_NAME: derive_project_name(project_root)}
        | _marker(DEAD_RUN, dead),
    )

    # Empty store: stays incremental, marks own process owner, retires nothing.
    empty_store = Store([])
    empty_reg = _registry(project_root, empty_store)
    with patch("codebase_rag.mcp.tools.GraphUpdater") as updater_cls:
        await empty_reg.update_repository()
    updater_cls.return_value.run.assert_called_once_with(force=False)
    assert cq.CYPHER_RETIRE_STRANDED_RUN not in empty_store.queries()
    marks = [
        params
        for query, params in empty_store.writes
        if query == cq.CYPHER_MARK_RUN_INCOMPLETE
    ]
    assert marks
    for params in marks:
        assert params[cs.KEY_RUN_ID] == empty_reg._run_id
        assert params[cs.KEY_OWNER_HOST] == process_host()
        assert params[cs.KEY_OWNER_PID] == os.getpid()

    # Live run on another process is left untouched and stays incremental.
    live_store = Store([_marker("mcp-elsewhere", os.getppid())])
    live_reg = _registry(project_root, live_store)
    with patch("codebase_rag.mcp.tools.GraphUpdater") as updater_cls:
        await live_reg.update_repository()
    updater_cls.return_value.run.assert_called_once_with(force=False)
    assert cq.CYPHER_RETIRE_STRANDED_RUN not in live_store.queries()

    # Failing update retires nothing.
    fail_store = Store([_marker(DEAD_RUN, dead)])
    fail_reg = _registry(project_root, fail_store)
    with patch("codebase_rag.mcp.tools.GraphUpdater") as updater_cls:
        updater_cls.return_value.run.side_effect = RuntimeError("update died")
        fail_result = await fail_reg.update_repository()
    assert "update died" in fail_result
    assert cq.CYPHER_RETIRE_STRANDED_RUN not in fail_store.queries()


async def test_mcp_reindex_retires_stranded_on_success_not_failure(
    project_root: Path,
) -> None:
    dead = _gone_pid()
    store = Store([_marker(DEAD_RUN, dead)])
    registry = _registry(project_root, store)
    with (
        patch("codebase_rag.mcp.tools.GraphUpdater"),
        patch("codebase_rag.mcp.tools.delete_project_embeddings"),
    ):
        result = await registry.index_repository()
    assert "Error" not in result, result
    queries = store.queries()
    assert queries.index(cq.CYPHER_RETIRE_STRANDED_RUN) > queries.index(
        cq.CYPHER_CLEAR_PROJECT_INCOMPLETE
    )

    fail_store = Store([_marker(DEAD_RUN, dead)])
    fail_reg = _registry(project_root, fail_store)
    with (
        patch("codebase_rag.mcp.tools.GraphUpdater") as updater_cls,
        patch("codebase_rag.mcp.tools.delete_project_embeddings"),
    ):
        updater_cls.return_value.run.side_effect = RuntimeError("index died")
        await fail_reg.index_repository()
    assert cq.CYPHER_RETIRE_STRANDED_RUN not in fail_store.queries()


# --- the helpers ----------------------------------------------------------------


def test_stranded_runs_and_retire_helpers() -> None:
    dead = _gone_pid()
    store = Store(
        [
            _marker("dead", dead),
            _marker("live", os.getppid()),
            _marker("mine", os.getpid()),
            _marker("far", dead, host="another-machine"),
            {cs.KEY_RUN_ID: "old"},
        ]
    )
    assert stranded_runs(store.ingestor, "proj", "own") == [
        StrandedRun("dead", process_host(), dead)
    ]
    assert store.reads == [{cs.KEY_PROJECT_NAME: "proj", cs.KEY_RUN_ID: "own"}]

    with patch(
        "codebase_rag.utils.process_owner.process_table_identified", return_value=False
    ):
        assert (
            stranded_runs(Store([_marker(DEAD_RUN, dead)]).ingestor, "proj", "own")
            == []
        )

    broken = MagicMock()
    broken.fetch_all.side_effect = ConnectionError("graph unreachable")
    assert stranded_runs(broken, "proj", "own") == []

    noop = MagicMock()
    retire_stranded_runs(noop, "proj", [])
    noop.execute_write.assert_not_called()

    failing = MagicMock()
    failing.execute_write.side_effect = ConnectionError("graph unreachable")
    retire_stranded_runs(failing, "proj", [StrandedRun(DEAD_RUN, "host", 4242)])
    failing.execute_write.assert_called_once()

    retire_store = Store([])
    runs = [StrandedRun("run-a", "host", 4242), StrandedRun("run-b", "host", 4243)]
    retire_stranded_runs(retire_store.ingestor, "proj", runs)
    assert retire_store.writes == [
        (
            cq.CYPHER_RETIRE_STRANDED_RUN,
            {
                cs.KEY_PROJECT_NAME: "proj",
                cs.KEY_RUN_ID: run.run_id,
                cs.KEY_OWNER_HOST: run.owner_host,
                cs.KEY_OWNER_PID: run.owner_pid,
            },
        )
        for run in runs
    ]
