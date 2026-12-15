"""`cgr watch`: the real-time watcher ships with the package (issue #2433)."""

from __future__ import annotations

import os
import re
import runpy
import subprocess
import sys
import threading
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager, nullcontext
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import MagicMock, patch

import click
import pytest
import typer
from click.testing import Result
from loguru import logger
from typer.testing import CliRunner
from watchdog.events import (
    FileClosedEvent,
    FileClosedNoWriteEvent,
    FileCreatedEvent,
    FileModifiedEvent,
    FileOpenedEvent,
)
from watchdog.observers.api import BaseObserver

from codebase_rag import cli_help as ch
from codebase_rag import cli_runtime, sync_lock, watch
from codebase_rag import constants as cs
from codebase_rag import cypher_queries as cq
from codebase_rag.cli import app
from codebase_rag.config import settings
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.sync_lock import SyncInProgressError, repo_sync_lock
from codebase_rag.types_defs import (
    PropertyDict,
    PropertyValue,
    ResultRow,
)
from codebase_rag.utils.path_utils import derive_project_name
from evals.cgr_graph import _StatefulIngestor

if TYPE_CHECKING:
    from codebase_rag.watch import CodeChangeEventHandler

runner = CliRunner()
_REPO_ROOT = Path(__file__).resolve().parents[2]
_SHIM = _REPO_ROOT / "realtime_updater.py"
_ORIGINAL = "def a():\n    return 1\n"
_EDITED = "def a():\n    return 1\n\ndef b_added():\n    return a()\n"
_DEPENDENT = "from m import a\n\n\ndef b():\n    return a()\n"

_HOLDER = """
import os, sys
from pathlib import Path
from codebase_rag.sync_lock import repo_sync_lock
with repo_sync_lock(Path(sys.argv[1]), sys.argv[2]):
    print("held", os.getpid(), flush=True)
    sys.stdin.readline()
"""


class _Graph(_StatefulIngestor):
    def ensure_constraints(self) -> None:
        return None


class _MarkedGraph(_Graph):
    def __init__(self) -> None:
        super().__init__()
        self.marker_down = False
        self.marker_owner: PropertyValue = None
        self.events: list[str] = []
        self.unmarked_writes: list[str] = []
        self.timeline: list[str] = []

    def _put_marker_down(self, params: PropertyDict | None) -> None:
        self.marker_down = True
        self.marker_owner = (params or {}).get(cs.KEY_OWNER_TOKEN)
        self.events.append("mark")
        self.timeline.append("mark")

    def put_foreign_marker(self, token: str) -> None:
        self.marker_down = True
        self.marker_owner = token
        self.timeline.append(f"mark by {token}")

    def _lift_marker(self) -> None:
        self.marker_down = False
        self.marker_owner = None
        self.events.append("clear")
        self.timeline.append("clear")

    def _wrote(self, what: str) -> None:
        if not self.marker_down:
            self.unmarked_writes.append(what)
        if self.timeline[-1:] != ["write"]:
            self.timeline.append("write")

    def ensure_constraints(self) -> None:
        self.timeline.append("constraints")

    def fetch_all(
        self, query: str, params: PropertyDict | None = None
    ) -> list[ResultRow]:
        if query == cq.CYPHER_CLI_SYNC_MARKER_OWNER:
            return [{cs.KEY_OWNER_TOKEN: "held"}] if self.marker_down else []
        rows = super().fetch_all(query, params)
        if query == cq.CYPHER_MARK_CLAIMED_PROJECT_INCOMPLETE and rows:
            self._put_marker_down(params)
        return rows

    def execute_write(self, query: str, params: PropertyDict | None = None) -> None:
        if query == cq.CYPHER_MARK_CLI_SYNC_INCOMPLETE:
            self._put_marker_down(params)
            return
        if query == cq.CYPHER_CLEAR_PROJECT_INCOMPLETE:
            self._lift_marker()
            return
        if query == cq.CYPHER_CLEAR_STOPPED_CLI_SYNC_MARKER:
            if (
                self.marker_down
                and (params or {}).get(cs.KEY_OWNER_TOKEN) == self.marker_owner
            ):
                self._lift_marker()
            return
        if query == cq.CYPHER_RELEASE_PROJECT_CLAIM:
            self.timeline.append("release")
            super().execute_write(query, params)
            return
        self._wrote(query)
        super().execute_write(query, params)

    def ensure_node_batch(self, label: str, properties: PropertyDict) -> None:
        self._wrote(label)
        super().ensure_node_batch(label, properties)

    def ensure_relationship_batch(
        self,
        from_spec: tuple[str, str, PropertyValue],
        rel_type: str,
        to_spec: tuple[str, str, PropertyValue],
        properties: PropertyDict | None = None,
    ) -> None:
        self._wrote(rel_type)
        super().ensure_relationship_batch(from_spec, rel_type, to_spec, properties)

    def _release_project_claim(self, params: PropertyDict) -> None:
        if not self.marker_down:
            super()._release_project_claim(params)


class _ConstraintsFail(_MarkedGraph):
    def ensure_constraints(self) -> None:
        super().ensure_constraints()
        raise ConnectionError("lost connection")


class _OwnerUnreadable(_Graph):
    def fetch_all(
        self, query: str, params: PropertyDict | None = None
    ) -> list[ResultRow]:
        if query == cq.CYPHER_CLAIM_PROJECT_ROOT:
            raise ConnectionError("lost connection")
        return super().fetch_all(query, params)


class _MarkerRefused(_Graph):
    def __init__(self) -> None:
        super().__init__()
        self.refusing = True

    def fetch_all(
        self, query: str, params: PropertyDict | None = None
    ) -> list[ResultRow]:
        if self.refusing and query == cq.CYPHER_MARK_CLAIMED_PROJECT_INCOMPLETE:
            raise ConnectionError("store refused the write")
        return super().fetch_all(query, params)


class _QueuedTimer:
    def __init__(
        self,
        queue: list[_QueuedTimer],
        interval: float,
        function: Callable[..., None],
        args: Sequence[str] = (),
    ) -> None:
        self._queue, self.interval, self.function, self.args = (
            queue,
            interval,
            function,
            tuple(args),
        )
        self.daemon = False
        self.cancelled = False

    def start(self) -> None:
        self._queue.append(self)

    def cancel(self) -> None:
        self.cancelled = True


class _Timers:
    def __init__(self) -> None:
        self.scheduled: list[_QueuedTimer] = []

    def factory(
        self, interval: float, fn: Callable[..., None], args: Sequence[str] = ()
    ) -> _QueuedTimer:
        return _QueuedTimer(self.scheduled, interval, fn, args)

    def live(self) -> list[_QueuedTimer]:
        return [t for t in self.scheduled if not t.cancelled]

    def fire_all(self) -> None:
        for t in self.live():
            t.cancelled = True
            t.function(*t.args)


class _Watch:
    def __init__(self, graph: _Graph) -> None:
        self.graph = graph
        self.observer_cls = MagicMock()
        self.timers = _Timers()
        self.batch_sizes: list[int] = []
        self.while_watching: Callable[[CodeChangeEventHandler], None] = lambda _h: None
        self.slept = False

    def reset(self, graph: _Graph | None = None) -> None:
        if graph is not None:
            self.graph = graph
        self.observer_cls.reset_mock()
        self.timers.scheduled.clear()
        self.batch_sizes.clear()
        self.while_watching = lambda _h: None
        self.slept = False

    def connect(self, batch_size: int) -> AbstractContextManager[_Graph]:
        self.batch_sizes.append(batch_size)
        return nullcontext(self.graph)

    @property
    def observer(self) -> MagicMock:
        return self.observer_cls.return_value

    def handler(self) -> CodeChangeEventHandler:
        return self.observer.schedule.call_args_list[0].args[0]

    def sleep(self, _interval: float) -> None:
        if not self.slept:
            self.slept = True
            self.while_watching(self.handler())
        raise KeyboardInterrupt


class _Holder:
    def __init__(self, repo: Path, project: str) -> None:
        env = {**os.environ, "CGR_HOME": str(settings.CGR_HOME)}
        self.process = subprocess.Popen(
            [sys.executable, "-c", _HOLDER, str(repo), project],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding=cs.ENCODING_UTF8,
            env=env,
        )
        assert self.process.stdout is not None
        started = self.process.stdout.readline().strip()
        if not started.startswith("held"):
            self.process.kill()
            _, err = self.process.communicate(timeout=30)
            pytest.fail(f"lock holder did not start: {err}")

    def release(self) -> None:
        if self.process.poll() is None:
            assert self.process.stdin is not None
            self.process.stdin.close()
            self.process.wait(timeout=30)


def _mk_shop(tmp_path: Path, name: str = "shop") -> Path:
    repo = (tmp_path / "watchdemo" / name).resolve()
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "m.py").write_text(_ORIGINAL, encoding="utf-8")
    return repo


@pytest.fixture
def shop(tmp_path: Path) -> Path:
    return _mk_shop(tmp_path)


@pytest.fixture
def billing(tmp_path: Path) -> Path:
    repo = (tmp_path / "orgA" / "billing").resolve()
    repo.mkdir(parents=True)
    (repo / "billing.py").write_text(
        "def charge_card():\n    return 1\n", encoding="utf-8"
    )
    return repo


@pytest.fixture
def watching(monkeypatch: pytest.MonkeyPatch) -> _Watch:
    harness = _Watch(_Graph())
    monkeypatch.setattr(watch, "connect_memgraph", harness.connect)
    monkeypatch.setattr(watch, "Observer", harness.observer_cls)
    monkeypatch.setattr(
        watch, "time", SimpleNamespace(sleep=harness.sleep, time=lambda: 1000.0)
    )
    monkeypatch.setattr(
        watch,
        "CodeChangeEventHandler",
        partial(watch.CodeChangeEventHandler, timer_factory=harness.timers.factory),
    )
    return harness


@pytest.fixture
def scans(monkeypatch: pytest.MonkeyPatch) -> list[GraphUpdater]:
    started: list[GraphUpdater] = []
    original = GraphUpdater.run

    def record(self: GraphUpdater, force: bool = False) -> None:
        started.append(self)
        original(self, force=force)

    monkeypatch.setattr(GraphUpdater, "run", record)
    return started


@pytest.fixture
def messages() -> Iterator[list[str]]:
    captured: list[str] = []
    sink = logger.add(lambda m: captured.append(str(m)), level="DEBUG")
    yield captured
    logger.remove(sink)


def _watch(*args: str) -> Result:
    return runner.invoke(app, ["watch", *args])


def _cgr_start(
    graph: _Graph, repo: Path, *extra: str, connected: list[int] | None = None
) -> Result:
    def connect(batch_size: int) -> AbstractContextManager[_Graph]:
        if connected is not None:
            connected.append(batch_size)
        return nullcontext(graph)

    with (
        patch("codebase_rag.cli.connect_memgraph", connect),
        patch("codebase_rag.cli._update_and_validate_models"),
    ):
        return runner.invoke(
            app,
            [
                "start",
                "--repo-path",
                str(repo),
                "--update-graph",
                "--no-start-stack",
                "--no-embeddings",
                *extra,
            ],
        )


def _functions(graph: _Graph) -> list[str]:
    return sorted(str(uid) for label, uid in graph.nodes if label == "Function")


def _projects(graph: _Graph) -> list[str]:
    return sorted(str(uid) for label, uid in graph.nodes if label == "Project")


def _project_root(graph: _Graph, project: str) -> PropertyValue:
    return graph.nodes[(cs.NodeLabel.PROJECT.value, project)][cs.KEY_ROOT_PATH]


def _edit(handler: CodeChangeEventHandler, source: Path) -> None:
    source.write_text(_EDITED, encoding="utf-8")
    for event in (FileOpenedEvent, FileModifiedEvent, FileClosedEvent):
        handler.dispatch(event(str(source)))


def _output(result: Result) -> str:
    return " ".join(click.unstyle(result.output).split())


def _squashed(text: str) -> str:
    return "".join(click.unstyle(text).split())


def test_package_command_help_and_contributor_shim(
    shop: Path,
    watching: _Watch,
    scans: list[GraphUpdater],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert (
        Path(watch.__file__).resolve().parent == (_REPO_ROOT / "codebase_rag").resolve()
    )
    handler_cls = getattr(
        watch.CodeChangeEventHandler, "func", watch.CodeChangeEventHandler
    )
    assert handler_cls.__module__ == "codebase_rag.watch"
    assert ch.CLICommandName.WATCH == "watch"
    assert "watch" in typer.main.get_group(app).commands

    help_text = _output(_watch("--help"))
    for flag in (
        "--repo-path",
        "--project-name",
        "--debounce",
        "--max-wait",
        "--batch-size",
        "--no-start-stack",
        "--yes",
    ):
        assert flag in help_text, flag
    assert re.search(
        r"\bwatch\b", _output(runner.invoke(app, ["help"], prog_name="cgr"))
    )
    start_help = _output(runner.invoke(app, ["start", "--help"]))
    assert "--debounce" not in start_help
    assert "--max-wait" not in start_help

    for argv, expected in (
        (["/r"], ["watch", "--repo-path", "/r"]),
        (["/r", "-d", "0"], ["watch", "--repo-path", "/r", "-d", "0"]),
        (["--repo-path", "/r"], ["watch", "--repo-path", "/r"]),
        ([], ["watch"]),
    ):
        assert watch.script_args(argv) == expected

    ns = runpy.run_path(str(_SHIM), run_name="realtime_updater")
    assert "CodeChangeEventHandler" not in ns
    assert "start_watcher" not in ns

    monkeypatch.setattr(
        sys, "argv", [str(_SHIM), str(shop), "--no-start-stack", "-d", "0"]
    )
    with pytest.raises(SystemExit) as stopped:
        runpy.run_path(str(_SHIM), run_name="__main__")
    assert stopped.value.code == 0
    assert scans[0].project_name == derive_project_name(shop)
    assert watching.handler().debounce_seconds == 0.0


def test_events_debounce_options_and_ignored_paths(
    shop: Path,
    watching: _Watch,
    scans: list[GraphUpdater],
    messages: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Default debounce coalesces & applies edit, starts/stops observer, logs project+path.
    seen: dict[str, object] = {}

    def save(handler: CodeChangeEventHandler) -> None:
        _edit(handler, shop / "m.py")
        seen["timers"] = [t.interval for t in watching.timers.live()]
        seen["before"] = _functions(watching.graph)
        watching.timers.fire_all()

    watching.while_watching = save
    res = _watch("--repo-path", str(shop), "--no-start-stack")
    assert res.exit_code == 0, res.output
    project = derive_project_name(shop)
    assert seen["timers"] == [float(cs.DEFAULT_DEBOUNCE_SECONDS)]
    assert seen["before"] == [f"{project}.m.a"]
    assert _functions(watching.graph) == [f"{project}.m.a", f"{project}.m.b_added"]
    assert any("Graph updated successfully for change in: m.py" in m for m in messages)
    assert any(project in m and str(shop) in m for m in messages)
    handler, path = watching.observer.schedule.call_args_list[0].args
    assert path == str(shop)
    assert handler.updater is scans[0]
    watching.observer.start.assert_called_once()
    watching.observer.stop.assert_called_once()
    watching.observer.join.assert_called_once()

    # 2. Custom options, max_wait clamp, and debounce=0.
    watching.reset(_Graph())
    assert (
        _watch(
            "--repo-path",
            str(shop),
            "--no-start-stack",
            "--debounce",
            "2",
            "--max-wait",
            "9",
            "--batch-size",
            "321",
        ).exit_code
        == 0
    )
    assert (
        watching.handler().debounce_seconds,
        watching.handler().max_wait_seconds,
    ) == (2.0, 9.0)
    assert watching.batch_sizes == [321]

    watching.reset(_Graph())
    assert (
        _watch(
            "--repo-path", str(shop), "--no-start-stack", "-d", "8", "-m", "3"
        ).exit_code
        == 0
    )
    assert (
        watching.handler().debounce_seconds,
        watching.handler().max_wait_seconds,
    ) == (8.0, 8.0)

    # 3. Ignored paths & read-only open/close schedule nothing.
    watching.reset(_Graph())
    (shop / ".cgrignore").write_text("generated/\n", encoding="utf-8")
    reingested: list[object] = []
    monkeypatch.setattr(
        GraphUpdater, "reingest", lambda self, *a, **k: reingested.append(a)
    )
    ignored_timers: list[object] = []

    def touch_ignored(h: CodeChangeEventHandler) -> None:
        h.dispatch(FileOpenedEvent(str(shop / "m.py")))
        h.dispatch(FileClosedNoWriteEvent(str(shop / "m.py")))
        for rel in (
            "node_modules/dep.py",
            ".venv/lib/site.py",
            "__pycache__/m.cpython-312.pyc",
            "build/gen.py",
            "m.py~",
            "generated/stub.py",
        ):
            t = shop / rel
            t.parent.mkdir(parents=True, exist_ok=True)
            t.write_text("def leaked(): return 1\n", encoding="utf-8")
            h.dispatch(FileCreatedEvent(str(t)))
            h.dispatch(FileModifiedEvent(str(t)))
        ignored_timers.extend(watching.timers.scheduled)
        watching.timers.fire_all()

    watching.while_watching = touch_ignored
    assert _watch("--repo-path", str(shop), "--no-start-stack").exit_code == 0
    assert ignored_timers == []
    assert reingested == []
    assert not any("leaked" in n for n in _functions(watching.graph))


def test_project_name_and_path_resolution_matches_cgr_start(
    shop: Path,
    tmp_path: Path,
    watching: _Watch,
    scans: list[GraphUpdater],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # `cgr start` starts no observer, and `cgr watch` edits land in the exact same project.
    with patch.object(BaseObserver, "start") as obs_start:
        assert _cgr_start(watching.graph, shop).exit_code == 0
    obs_start.assert_not_called()
    watching.while_watching = lambda h: _edit(h, shop / "m.py")
    assert (
        _watch("--repo-path", str(shop), "--no-start-stack", "-d", "0").exit_code == 0
    )
    project = derive_project_name(shop)
    assert _projects(watching.graph) == [project]
    assert _functions(watching.graph) == [f"{project}.m.a", f"{project}.m.b_added"]

    # Derived / named / blank --project-name match `cgr start` (project_name & project_named).
    for named in ((), ("--project-name", "shop-live"), ("--project-name", "  ")):
        scans.clear()
        watching.reset(_Graph())
        assert _cgr_start(watching.graph, shop, *named).exit_code == 0
        assert (
            _watch("--repo-path", str(shop), "--no-start-stack", *named).exit_code == 0
        )
        cli_s, watch_s = scans
        assert (watch_s.project_name, watch_s.project_named) == (
            cli_s.project_name,
            cli_s.project_named,
        )

    # Relative, dotdot, cwd, and TARGET_REPO_PATH all resolve to `shop`.
    for spelling in ("relative", "dotdot", "cwd", "env"):
        scans.clear()
        watching.reset(_Graph())
        if spelling == "cwd":
            monkeypatch.chdir(shop)
            args: tuple[str, ...] = ()
        elif spelling == "env":
            monkeypatch.setattr(settings, "TARGET_REPO_PATH", str(shop))
            monkeypatch.chdir(tmp_path)
            args = ()
        else:
            monkeypatch.chdir(shop.parent)
            args = (
                "--repo-path",
                "shop" if spelling == "relative" else str(shop / ".." / "shop"),
            )
        assert _watch(*args, "--no-start-stack").exit_code == 0
        assert scans[0].repo_path == shop
        assert scans[0].project_name == project


def test_refused_inputs_and_home_or_root_guard(
    shop: Path,
    tmp_path: Path,
    watching: _Watch,
    scans: list[GraphUpdater],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert _watch("--repo-path", str(shop), "--project-name", "acme.web").exit_code == 2
    for flag in ("--debounce", "--max-wait"):
        assert _watch("--repo-path", str(shop), flag, "-1").exit_code == 2
    for flag in ("--host", "--port"):
        assert _watch("--repo-path", str(shop), flag, "7687").exit_code == 2
    miss = _watch("--repo-path", str(tmp_path / "nope"), "--no-start-stack")
    assert miss.exit_code == 1
    assert "does not exist" in _output(miss)
    assert scans == []
    assert watching.batch_sizes == []

    # $HOME, /, and cwd=$HOME refused before starting stack; --yes/-y and subdir inside $HOME allowed.
    user_home = (tmp_path / "me").resolve()
    user_home.mkdir()
    (user_home / "m.py").write_text(_ORIGINAL, encoding="utf-8")
    monkeypatch.setenv("HOME", str(user_home))
    monkeypatch.setenv("USERPROFILE", str(user_home))

    with patch("codebase_rag.cli._maybe_start_stack") as start_stack:
        for target_args in (
            ("--repo-path", str(user_home)),
            ("--repo-path", str(Path(user_home.anchor))),
        ):
            res = _watch(*target_args)
            assert res.exit_code == 1
            assert "--yes" in _output(res)
        monkeypatch.chdir(user_home)
        assert _watch().exit_code == 1
        start_stack.assert_not_called()
    assert scans == []

    for flag in ("--yes", "-y"):
        scans.clear()
        watching.reset(_Graph())
        assert (
            _watch("--repo-path", str(user_home), "--no-start-stack", flag).exit_code
            == 0
        )
        assert scans[0].repo_path == user_home

    sub = user_home / "src" / "api"
    sub.mkdir(parents=True)
    (sub / "m.py").write_text(_ORIGINAL, encoding="utf-8")
    scans.clear()
    watching.reset(_Graph())
    assert _watch("--repo-path", str(sub), "--no-start-stack").exit_code == 0
    assert scans[0].repo_path == sub


def test_project_ownership_claims_takeover_and_mid_watch_loss(
    shop: Path,
    billing: Path,
    watching: _Watch,
    scans: list[GraphUpdater],
    messages: list[str],
) -> None:
    # 1. Another repo's project name is refused; --yes/-y takes over; own repo keeps watching.
    assert _cgr_start(watching.graph, billing, "--project-name", "api2").exit_code == 0
    scans.clear()
    refused = _watch(
        "--repo-path", str(shop), "--project-name", "api2", "--no-start-stack"
    )
    assert refused.exit_code == 1
    assert str(billing) in _squashed(refused.output)
    assert "--yes" in _output(refused)
    assert scans == []
    assert _project_root(watching.graph, "api2") == str(billing)

    for flag in ("--yes", "-y"):
        watching.reset(_Graph())
        assert (
            _cgr_start(watching.graph, billing, "--project-name", "api2").exit_code == 0
        )
        assert (
            _watch(
                "--repo-path",
                str(shop),
                "--project-name",
                "api2",
                "--no-start-stack",
                flag,
            ).exit_code
            == 0
        )
        assert _project_root(watching.graph, "api2") == str(shop)
        assert _functions(watching.graph) == ["api2.m.a"]

    # Claimed by watcher blocks later `cgr start` of billing without --yes.
    assert _cgr_start(watching.graph, billing, "--project-name", "api2").exit_code == 1
    assert _project_root(watching.graph, "api2") == str(shop)

    # 2. Unreadable owner refused unless --yes.
    scans.clear()
    watching.reset(_OwnerUnreadable())
    unr = _watch("--repo-path", str(shop), "--project-name", "api2", "--no-start-stack")
    assert unr.exit_code == 1
    assert "lost connection" in _output(unr)
    assert scans == []
    watching.reset(_OwnerUnreadable())
    assert (
        _watch(
            "--repo-path",
            str(shop),
            "--project-name",
            "api2",
            "--no-start-stack",
            "--yes",
        ).exit_code
        == 0
    )

    # 3. Failed marker releases new claim, but keeps pre-existing claim.
    g_ref = _MarkerRefused()
    watching.reset(g_ref)
    assert (
        _watch(
            "--repo-path", str(shop), "--project-name", "api2", "--no-start-stack"
        ).exit_code
        == 1
    )
    assert _projects(g_ref) == []
    g_ref.refusing = False
    assert _cgr_start(g_ref, shop, "--project-name", "api2").exit_code == 0
    g_ref.refusing = True
    watching.reset(g_ref)
    assert (
        _watch(
            "--repo-path", str(shop), "--project-name", "api2", "--no-start-stack"
        ).exit_code
        == 1
    )
    assert _project_root(g_ref, "api2") == str(shop)

    # 4. Claim lost mid-watch refuses next edit.
    watching.reset(_Graph())

    def takeover_then_edit(h: CodeChangeEventHandler) -> None:
        assert (
            _cgr_start(
                watching.graph, billing, "--project-name", "api2", "--yes"
            ).exit_code
            == 0
        )
        _edit(h, shop / "m.py")

    watching.while_watching = takeover_then_edit
    assert (
        _watch(
            "--repo-path",
            str(shop),
            "--project-name",
            "api2",
            "--no-start-stack",
            "-d",
            "0",
        ).exit_code
        == 0
    )
    assert _project_root(watching.graph, "api2") == str(billing)
    assert any(
        "Re-ingest refused" in m and str(billing) in _squashed(m) for m in messages
    )


def test_incomplete_run_marker_constraints_and_failure_recovery(
    shop: Path,
    watching: _Watch,
    scans: list[GraphUpdater],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Scan ensures constraints once under marker; edit, rules resync, and failed-reingest rebuild all write under marker.
    g = _MarkedGraph()
    watching.reset(g)
    original_reparse = GraphUpdater._reingest_reparse
    fails = [RuntimeError("store went away")]
    mid_state: dict[str, object] = {}

    def _reparse_once_fail(self, reparse, gone):
        if fails:
            raise fails.pop()
        return original_reparse(self, reparse, gone)

    def _drive(h: CodeChangeEventHandler) -> None:
        assert g.timeline == ["mark", "constraints", "write", "clear"]
        _edit(h, shop / "m.py")
        rules = shop / ".cgrignore"
        rules.write_text("generated/\n", encoding="utf-8")
        h.dispatch(FileModifiedEvent(str(rules)))
        monkeypatch.setattr(GraphUpdater, "_reingest_reparse", _reparse_once_fail)
        _edit(h, shop / "m.py")
        mid_state["down"] = g.marker_down
        _edit(h, shop / "m.py")

    watching.while_watching = _drive
    assert (
        _watch("--repo-path", str(shop), "--no-start-stack", "-d", "0").exit_code == 0
    )
    assert mid_state["down"] is True
    assert g.marker_down is False
    assert g.timeline.count("constraints") == 1
    assert g.unmarked_writes == []
    assert len(scans) == 3

    # 2. Read-only prologue failure leaves no marker; foreign marker triggers full rebuild on edit.
    g2 = _MarkedGraph()
    watching.reset(g2)
    scans.clear()
    with monkeypatch.context() as mp:

        def _prologue_fail(h: CodeChangeEventHandler) -> None:
            mp.setattr(
                GraphUpdater,
                "_capture_inbound_edges",
                lambda *_: (_ for _ in ()).throw(ConnectionError("read fail")),
            )
            _edit(h, shop / "m.py")

        watching.while_watching = _prologue_fail
        assert (
            _watch("--repo-path", str(shop), "--no-start-stack", "-d", "0").exit_code
            == 0
        )
    assert g2.events == ["mark", "clear"]
    assert g2.marker_down is False

    g3 = _MarkedGraph()
    watching.reset(g3)
    scans.clear()
    watching.while_watching = lambda h: (
        setattr(g3, "marker_down", True),
        _edit(h, shop / "m.py"),
    )
    assert (
        _watch("--repo-path", str(shop), "--no-start-stack", "-d", "0").exit_code == 0
    )
    assert len(scans) == 2
    assert g3.marker_down is False

    # 3. Constraint failure, scan crash, pre-commit Ctrl+C keep marker; post-commit Ctrl+C clears marker.
    cf = _ConstraintsFail()
    watching.reset(cf)
    res_cf = _watch("--repo-path", str(shop), "--no-start-stack")
    assert res_cf.exit_code == 1
    assert cf.timeline == ["mark", "constraints", "release"]
    assert cf.marker_down is True

    real_run = GraphUpdater.run
    for kind, fn, exp_down in (
        (
            "crash",
            lambda s, force=False: (_ for _ in ()).throw(RuntimeError("boom")),
            True,
        ),
        (
            "pre_int",
            lambda s, force=False: (_ for _ in ()).throw(KeyboardInterrupt),
            True,
        ),
        (
            "post_int",
            lambda s, force=False: (
                real_run(s, force=force),
                (_ for _ in ()).throw(KeyboardInterrupt),
            ),
            False,
        ),
    ):
        gx = _MarkedGraph()
        watching.reset(gx)
        with monkeypatch.context() as mp:
            mp.setattr(GraphUpdater, "run", fn)
            r = _watch("--repo-path", str(shop), "--no-start-stack")
        assert r.exit_code != 0, kind
        assert gx.marker_down is exp_down, kind


def test_marker_coordination_against_other_writers(
    shop: Path, watching: _Watch, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Lock stays held until reingest clears its marker; foreign marker during reingest/full run stays untouched.
    g = _MarkedGraph()
    watching.reset(g)
    seen: list[str] = []
    orig_reingest = GraphUpdater.reingest

    def _check_lock_during_reingest(self, paths, deleted=(), before_write=None):
        rep = orig_reingest(self, paths, deleted, before_write)

        def _try():
            try:
                with repo_sync_lock(shop, "shop__other"):
                    seen.append("marked")
            except SyncInProgressError:
                seen.append("refused")

        t = threading.Thread(target=_try, daemon=True)
        t.start()
        t.join(60)
        return rep

    with monkeypatch.context() as mp:
        mp.setattr(GraphUpdater, "reingest", _check_lock_during_reingest)
        watching.while_watching = lambda h: _edit(h, shop / "m.py")
        assert (
            _watch("--repo-path", str(shop), "--no-start-stack", "-d", "0").exit_code
            == 0
        )
    assert seen == ["refused"]
    assert g.marker_down is False

    for target_attr in ("reingest", "run"):
        gx = _MarkedGraph()
        watching.reset(gx)
        orig = getattr(GraphUpdater, target_attr)
        with monkeypatch.context() as mp:

            def _foreign(self, *a, _o=orig, **kw):
                res = _o(self, *a, **kw)
                gx.put_foreign_marker("other-checkout")
                return res

            mp.setattr(GraphUpdater, target_attr, _foreign)
            if target_attr == "reingest":
                watching.while_watching = lambda h: _edit(h, shop / "m.py")
            assert (
                _watch(
                    "--repo-path", str(shop), "--no-start-stack", "-d", "0"
                ).exit_code
                == 0
            )
        assert gx.marker_down is True
        assert gx.marker_owner == "other-checkout"

    # 2. Scan or rules-change finding earlier writer's marker rebuilds (force=True); clean state stays incremental (force=False).
    (shop / "n.py").write_text(_DEPENDENT, encoding="utf-8")
    g_rec = _MarkedGraph()
    forces: list[bool] = []
    orig_run = GraphUpdater.run
    monkeypatch.setattr(
        GraphUpdater,
        "run",
        lambda self, force=False: (forces.append(force), orig_run(self, force=force))[
            1
        ],
    )

    watching.reset(g_rec)
    assert _watch("--repo-path", str(shop), "--no-start-stack").exit_code == 0
    dep = f"{derive_project_name(shop)}.n.b"
    assert dep in _functions(g_rec)
    g_rec._detach_delete({(cs.NodeLabel.FUNCTION.value, dep)})
    g_rec.put_foreign_marker("dead-watcher")
    watching.slept = False
    assert _watch("--repo-path", str(shop), "--no-start-stack").exit_code == 0
    assert dep in _functions(g_rec)
    assert forces == [False, True]
    assert g_rec.marker_down is False

    # Clean restart stays incremental; rules-change rebuilds only over foreign marker.
    forces.clear()
    watching.slept = False
    assert _watch("--repo-path", str(shop), "--no-start-stack").exit_code == 0
    assert forces == [False]

    for foreign, exp in ((True, [False, True]), (False, [False, False])):
        forces.clear()
        g_r = _MarkedGraph()
        watching.reset(g_r)

        def _rc(h: CodeChangeEventHandler, _f=foreign, _g=g_r) -> None:
            if _f:
                _g.put_foreign_marker("dead-sync")
            rules = shop / ".cgrignore"
            rules.write_text(f"gen_{_f}/\n", encoding="utf-8")
            h.dispatch(FileModifiedEvent(str(rules)))

        watching.while_watching = _rc
        assert (
            _watch("--repo-path", str(shop), "--no-start-stack", "-d", "0").exit_code
            == 0
        )
        assert forces == exp
        assert g_r.marker_down is False


def test_connection_settings_stack_and_lock_contention(
    shop: Path,
    watching: _Watch,
    scans: list[GraphUpdater],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Stack started unless --no-start-stack; Memgraph host/port/batch_size wired.
    with patch("codebase_rag.cli._maybe_start_stack") as start_stack:
        assert _watch("--repo-path", str(shop)).exit_code == 0
        start_stack.assert_called_once_with()
        start_stack.reset_mock()
        watching.slept = False
        assert _watch("--repo-path", str(shop), "--no-start-stack").exit_code == 0
        start_stack.assert_not_called()

    ing_cls = MagicMock()
    ing_cls.return_value.__enter__.return_value = _Graph()
    ing_cls.return_value.__exit__.return_value = False
    with monkeypatch.context() as mp:
        mp.setattr(cli_runtime, "MemgraphIngestor", ing_cls)
        mp.setattr(watch, "connect_memgraph", cli_runtime.connect_memgraph)
        mp.setattr(watch, "Observer", MagicMock())
        mp.setattr(
            watch,
            "time",
            SimpleNamespace(
                sleep=lambda _: (_ for _ in ()).throw(KeyboardInterrupt),
                time=lambda: 1000.0,
            ),
        )
        mp.setattr(settings, "MEMGRAPH_HOST", "graph.internal")
        mp.setattr(settings, "MEMGRAPH_PORT", 7699)
        assert _watch("--repo-path", str(shop), "--no-start-stack").exit_code == 0
    assert (ing_cls.call_args.kwargs["host"], ing_cls.call_args.kwargs["port"]) == (
        "graph.internal",
        7699,
    )

    # 2. First scan & live edit wait for a running _Holder; cgr start refused while watcher writes.
    actions: list[Callable[[], None]] = []
    polls = [0]

    def _poll(_s: float) -> None:
        polls[0] += 1
        if polls[0] > 500:
            raise RuntimeError("lock never released")
        if actions:
            actions.pop(0)()

    monkeypatch.setattr(sync_lock, "time", SimpleNamespace(sleep=_poll))
    watching.reset(_Graph())
    scans.clear()
    order: list[str] = []
    h1 = _Holder(shop, "shop__running")
    actions.append(
        lambda: (
            order.append(f"waited:{len(scans)}"),
            h1.release(),
            order.append("released"),
        )
    )
    try:
        assert _watch("--repo-path", str(shop), "--no-start-stack").exit_code == 0
    finally:
        h1.release()
    assert order == ["waited:0", "released"]
    assert len(scans) == 1

    # Edit waits for running sync; manual cgr start refused while watcher holds lock.
    watching.reset(_Graph())
    holders: list[_Holder] = []
    seen: dict[str, object] = {}

    def _edit_under_holder(h: CodeChangeEventHandler) -> None:
        holders.append(_Holder(shop, "shop__running"))
        actions.append(
            lambda: (
                seen.setdefault("while_held", _functions(watching.graph)),
                holders[0].release(),
            )
        )
        _edit(h, shop / "m.py")

    watching.while_watching = _edit_under_holder
    manual: list[Result] = []
    connected: list[int] = []
    orig_split = GraphUpdater._reingest_split

    def _during_reingest(self, paths, deleted):
        t = threading.Thread(
            target=lambda: manual.append(
                _cgr_start(watching.graph, shop, connected=connected)
            ),
            daemon=True,
        )
        t.start()
        t.join(120)
        return orig_split(self, paths, deleted)

    monkeypatch.setattr(GraphUpdater, "_reingest_split", _during_reingest)
    try:
        assert (
            _watch("--repo-path", str(shop), "--no-start-stack", "-d", "0").exit_code
            == 0
        )
    finally:
        for h in holders:
            h.release()
    proj = derive_project_name(shop)
    assert seen["while_held"] == [f"{proj}.m.a"]
    assert _functions(watching.graph) == [f"{proj}.m.a", f"{proj}.m.b_added"]
    assert manual[0].exit_code == 1
    assert "Another sync of" in _output(manual[0])
    assert connected == []
