# Tests for the watcher's debouncing (codebase_rag/watch.py): the hybrid strategy that prevents
# redundant graph updates during rapid file saves.

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any, ClassVar
from unittest.mock import MagicMock

import pytest
from watchdog.events import FileCreatedEvent, FileDeletedEvent, FileModifiedEvent

from codebase_rag.constants import DEFAULT_DEBOUNCE_SECONDS, DEFAULT_MAX_WAIT_SECONDS
from codebase_rag.services import QueryProtocol

# The debounce flush runs on a daemon timer thread. A fixed sleep sized to the
# debounce window races that thread's scheduling on a loaded runner, which is
# what made these tests fail on unrelated PRs and pass on re-run (issue #1005).
# Waiting on the CONDITION instead makes each assertion depend on ordering, and
# a generous deadline costs nothing when the thread is prompt.
WAIT_TIMEOUT_SECONDS = 10.0
POLL_SECONDS = 0.01


def _wait_until(predicate: Any, timeout: float = WAIT_TIMEOUT_SECONDS) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(POLL_SECONDS)
    return predicate()


def _wait_for_flushes(
    mock_ingestor: MockQueryIngestor,
    count: int = 1,
    timeout: float = WAIT_TIMEOUT_SECONDS,
) -> int:
    _wait_until(lambda: mock_ingestor.flush_all.call_count >= count, timeout)
    return int(mock_ingestor.flush_all.call_count)


def _wait_for_quiescence(handler: Any, timeout: float = WAIT_TIMEOUT_SECONDS) -> bool:
    """Wait until no debounce timer and no pending event remain.

    Reading `flush_all.call_count` before this holds samples a batch that is
    still forming: the max-wait flush can land while the final event's timer
    is still scheduled, so the count reflects an intermediate state.
    """
    return _wait_until(
        lambda: not handler.timers and not handler.pending_events, timeout
    )


class ManualTimer:
    """A `threading.Timer` stand-in that only fires when the test says so.

    Removes the wall clock from the batching assertions entirely: no elapsed
    time can flush a batch mid-dispatch, so the assertion depends on ordering
    alone rather than on the runner keeping up.
    """

    pending: ClassVar[list[ManualTimer]] = []

    def __init__(
        self, interval: float, function: Any, args: Any = None, kwargs: Any = None
    ) -> None:
        self.interval = interval
        self.function = function
        self.args = args or []
        self.kwargs = kwargs or {}
        self.daemon = True
        self.cancelled = False

    def start(self) -> None:
        ManualTimer.pending.append(self)

    def cancel(self) -> None:
        self.cancelled = True
        if self in ManualTimer.pending:
            ManualTimer.pending.remove(self)

    @classmethod
    def fire_all(cls) -> int:
        """Run every scheduled callback, newest schedule per path last."""
        fired = 0
        while cls.pending:
            timer = cls.pending.pop(0)
            if timer.cancelled:
                continue
            timer.function(*timer.args, **timer.kwargs)
            fired += 1
        return fired

    @classmethod
    def reset(cls) -> None:
        cls.pending = []


class MockQueryIngestor:
    def __init__(self) -> None:
        self.execute_write = MagicMock()
        self.flush_all = MagicMock()
        self.fetch_all = MagicMock(return_value=[])
        self.ensure_node_batch = MagicMock()
        self.ensure_relationship_batch = MagicMock()

    def __enter__(self) -> MockQueryIngestor:
        return self

    def __exit__(self, *args: Any) -> None:
        pass


# Register MockQueryIngestor as implementing QueryProtocol for isinstance checks
QueryProtocol.register(MockQueryIngestor)


class TestCodeChangeEventHandlerDebounce:
    @pytest.fixture(autouse=True)
    def _patch_ignore(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from codebase_rag import constants as cs

        patched = cs.IGNORE_PATTERNS - {"tmp"}
        monkeypatch.setattr(cs, "IGNORE_PATTERNS", patched)

    @pytest.fixture
    def mock_ingestor(self) -> MockQueryIngestor:
        return MockQueryIngestor()

    @pytest.fixture
    def mock_updater(
        self, tmp_path: Path, mock_ingestor: MockQueryIngestor
    ) -> MagicMock:
        updater = MagicMock()
        updater.repo_path = tmp_path
        updater.ingestor = mock_ingestor
        updater.remove_file_from_state = MagicMock()
        updater.factory = MagicMock()
        updater.factory.definition_processor.process_file = MagicMock(return_value=None)
        # The graph work moved into GraphUpdater.reingest (issue #1524); one
        # flush per processed batch is what the debounce assertions count.
        updater.reingest = MagicMock(
            side_effect=lambda *a, **k: mock_ingestor.flush_all()
        )
        updater._process_function_calls = MagicMock()
        updater.parsers = {}
        updater.queries = {}
        updater.ast_cache = {}
        return updater

    @pytest.fixture
    def sample_file(self, tmp_path: Path) -> Path:
        test_file = tmp_path / "test.py"
        test_file.write_text("# test file")
        return test_file

    def test_init_filtering_and_manual_timer_batching(
        self,
        mock_updater: MagicMock,
        mock_ingestor: MockQueryIngestor,
        sample_file: Path,
        tmp_path: Path,
    ) -> None:
        from codebase_rag.watch import CodeChangeEventHandler

        h_on = CodeChangeEventHandler(
            mock_updater, debounce_seconds=5, max_wait_seconds=30
        )
        assert h_on.debounce_seconds == 5
        assert h_on.max_wait_seconds == 30
        assert h_on.debounce_enabled is True
        assert not h_on.timers
        assert not h_on.first_event_time
        assert not h_on.pending_events

        h_off = CodeChangeEventHandler(
            mock_updater, debounce_seconds=0, max_wait_seconds=30
        )
        assert h_off.debounce_seconds == 0
        assert h_off.debounce_enabled is False

        h_def = CodeChangeEventHandler(mock_updater)
        assert h_def.debounce_seconds == DEFAULT_DEBOUNCE_SECONDS
        assert h_def.max_wait_seconds == DEFAULT_MAX_WAIT_SECONDS

        for ignored in (
            tmp_path / ".git" / "config",
            tmp_path / "node_modules" / "pkg.js",
            tmp_path / "__pycache__" / "mod.pyc",
        ):
            assert h_def._is_relevant(str(ignored)) is False
        for relevant in (
            tmp_path / "main.py",
            tmp_path / "src" / "lib.rs",
            tmp_path / "app.js",
        ):
            assert h_def._is_relevant(str(relevant)) is True

        # Directories are ignored; zero debounce flushes immediately.
        dir_ev = FileModifiedEvent(str(tmp_path / "some_dir"))
        object.__setattr__(dir_ev, "is_directory", True)
        h_dir = CodeChangeEventHandler(
            mock_updater, debounce_seconds=0.1, max_wait_seconds=1
        )
        h_dir.dispatch(dir_ev)
        assert not h_dir.timers
        assert not mock_ingestor.execute_write.called

        h_off.dispatch(FileModifiedEvent(str(sample_file)))
        assert not h_off.pending_events
        assert not h_off.timers
        mock_ingestor.flush_all.assert_called_once()
        mock_ingestor.flush_all.reset_mock()

        # ManualTimer contract: start() queues without firing, superseding cancels prior timer,
        # rapid saves coalesce into one flush, and separate files/event types track independently.
        ManualTimer.reset()
        fired: list[str] = []
        probe = ManualTimer(0.0, lambda: fired.append("fired"))
        probe.start()
        assert fired == []
        assert ManualTimer.pending == [probe]

        ManualTimer.reset()
        h_man = CodeChangeEventHandler(
            mock_updater,
            debounce_seconds=1.0,
            max_wait_seconds=30,
            timer_factory=ManualTimer,
        )
        h_man.dispatch(FileModifiedEvent(str(sample_file)))
        first_timer = h_man.timers[next(iter(h_man.timers))]
        for _ in range(4):
            h_man.dispatch(FileModifiedEvent(str(sample_file)))
        assert first_timer.cancelled
        assert first_timer.daemon is True
        assert len(h_man.pending_events) == 1
        assert mock_ingestor.flush_all.call_count == 0
        ManualTimer.fire_all()
        assert mock_ingestor.flush_all.call_count == 1
        assert h_man.pending_events == {}

        f1 = tmp_path / "file1.py"
        f2 = tmp_path / "file2.py"
        f1.write_text("# 1")
        f2.write_text("# 2")
        ManualTimer.reset()
        h_man.dispatch(FileCreatedEvent(str(f1)))
        h_man.dispatch(FileDeletedEvent(str(f2)))
        assert len(h_man.pending_events) == 2
        assert len(h_man.timers) == 2

    def test_timer_cleanup_max_wait_and_thread_safety(
        self,
        mock_updater: MagicMock,
        mock_ingestor: MockQueryIngestor,
        sample_file: Path,
        tmp_path: Path,
    ) -> None:
        from codebase_rag.watch import CodeChangeEventHandler

        # Timer cleanup after real timer fires.
        h_clean = CodeChangeEventHandler(
            mock_updater, debounce_seconds=0.05, max_wait_seconds=5
        )
        h_clean.dispatch(FileModifiedEvent(str(sample_file)))
        assert len(h_clean.pending_events) == 1
        assert len(h_clean.first_event_time) == 1
        assert _wait_until(lambda: not h_clean.timers)
        assert not h_clean.pending_events
        assert not h_clean.first_event_time

        # Max wait forces flush even while debounce window would extend.
        mock_ingestor.flush_all.reset_mock()
        h_max = CodeChangeEventHandler(
            mock_updater, debounce_seconds=0.5, max_wait_seconds=0.2
        )
        h_max.dispatch(FileModifiedEvent(str(sample_file)))
        time.sleep(0.25)
        h_max.dispatch(FileModifiedEvent(str(sample_file)))
        assert _wait_for_flushes(mock_ingestor) >= 1
        assert _wait_for_quiescence(h_max)

        # Concurrent dispatch across threads.
        h_thr = CodeChangeEventHandler(
            mock_updater, debounce_seconds=5.0, max_wait_seconds=30
        )
        files = [tmp_path / f"file{i}.py" for i in range(5)]
        for f in files:
            f.write_text(f"# {f.name}")

        def send_events(file_path: Path) -> None:
            for _ in range(5):
                h_thr.dispatch(FileModifiedEvent(str(file_path)))
                time.sleep(0.01)

        threads = [threading.Thread(target=send_events, args=(f,)) for f in files]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert len(h_thr.pending_events) == 5
        for timer in list(h_thr.timers.values()):
            timer.cancel()

    def test_rapid_save_batching_and_single_edit(
        self, mock_updater: MagicMock, mock_ingestor: MockQueryIngestor, tmp_path: Path
    ) -> None:
        from codebase_rag.watch import CodeChangeEventHandler

        single = tmp_path / "single.py"
        single.write_text("# single edit")
        h_single = CodeChangeEventHandler(
            mock_updater, debounce_seconds=0.05, max_wait_seconds=5
        )
        h_single.dispatch(FileModifiedEvent(str(single)))
        assert _wait_for_flushes(mock_ingestor) == 1
        assert _wait_for_quiescence(h_single), "debounce never settled"
        assert mock_ingestor.flush_all.call_count == 1

        mock_ingestor.flush_all.reset_mock()
        editor = tmp_path / "editor.py"
        editor.write_text("# editing")
        h_rapid = CodeChangeEventHandler(
            mock_updater, debounce_seconds=0.2, max_wait_seconds=0.6
        )
        for _ in range(10):
            h_rapid.dispatch(FileModifiedEvent(str(editor)))
            time.sleep(0.08)
        assert _wait_for_quiescence(h_rapid), "debounce never settled"
        call_count = mock_ingestor.flush_all.call_count
        assert 1 <= call_count < 10, f"Expected batching, got {call_count} updates"
