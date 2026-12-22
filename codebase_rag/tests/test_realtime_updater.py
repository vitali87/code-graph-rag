from __future__ import annotations

from collections.abc import Generator
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from watchdog.events import (
    DirCreatedEvent,
    FileCreatedEvent,
    FileDeletedEvent,
    FileModifiedEvent,
)

from codebase_rag.constants import (
    DEFAULT_MAX_WAIT_SECONDS,
    WATCHER_DEFERRED_RETRIES,
    WATCHER_DEFERRED_RETRY_SECONDS,
)
from codebase_rag.tests.test_realtime_debounce import ManualTimer
from codebase_rag.types_defs import ReingestReport
from codebase_rag.watch import CodeChangeEventHandler


@pytest.fixture
def event_handler(mock_updater: MagicMock) -> CodeChangeEventHandler:
    handler = CodeChangeEventHandler(mock_updater, debounce_seconds=0)
    return handler


# The watcher owns event filtering and debouncing only; everything a change
# does to the graph (delete, re-parse, scoped call resolution, restore) is
# GraphUpdater.reingest, shared with the MCP tool (issue #1524). These tests
# pin the hand-off, and test_reingest.py pins what reingest itself does.


def test_file_creation_flow(
    event_handler: CodeChangeEventHandler, mock_updater: MagicMock, temp_repo: Path
) -> None:
    """Creating a file re-ingests exactly that file."""
    test_file = temp_repo / "new_file.py"
    test_file.write_text(encoding="utf-8", data="def new_func(): pass")

    event_handler.dispatch(FileCreatedEvent(str(test_file)))

    mock_updater.reingest.assert_called_once_with((test_file,))


def test_file_modification_flow(
    event_handler: CodeChangeEventHandler, mock_updater: MagicMock, temp_repo: Path
) -> None:
    """Modifying a file re-ingests exactly that file."""
    test_file = temp_repo / "existing_file.py"
    test_file.touch()

    event_handler.dispatch(FileModifiedEvent(str(test_file)))

    mock_updater.reingest.assert_called_once_with((test_file,))


def test_file_deletion_flow(
    event_handler: CodeChangeEventHandler, mock_updater: MagicMock, temp_repo: Path
) -> None:
    """Deleting a file removes it through the deleted channel.

    A DELETE event names the removal explicitly rather than relying on the
    file being absent: an atomic save can recreate the path before the
    debounced handler runs, and the graph must still drop the old subtree.
    """
    test_file = temp_repo / "deleted_file.py"

    event_handler.dispatch(FileDeletedEvent(str(test_file)))

    mock_updater.reingest.assert_called_once_with((), deleted=(test_file,))


def test_irrelevant_files_are_ignored(
    event_handler: CodeChangeEventHandler, mock_updater: MagicMock, temp_repo: Path
) -> None:
    """Files in ignored directories never reach the updater."""
    ignored_dir = temp_repo / ".git"
    ignored_dir.mkdir()
    ignored_file = ignored_dir / "config"
    ignored_file.touch()

    event_handler.dispatch(FileCreatedEvent(str(ignored_file)))

    mock_updater.reingest.assert_not_called()


def test_directory_creation_is_ignored(
    event_handler: CodeChangeEventHandler, mock_updater: MagicMock, temp_repo: Path
) -> None:
    """Creating a directory triggers no graph operation."""
    event_handler.dispatch(DirCreatedEvent(str(temp_repo / "new_dir")))

    mock_updater.reingest.assert_not_called()


def test_non_code_files_are_reingested_too(
    event_handler: CodeChangeEventHandler, mock_updater: MagicMock, temp_repo: Path
) -> None:
    """A non-code file (e.g. Markdown) still goes through reingest.

    reingest routes it to the secondary tiers and creates its File node;
    the watcher does not decide per extension.
    """
    non_code_file = temp_repo / "document.md"
    non_code_file.write_text(encoding="utf-8", data="# Markdown file")

    event_handler.dispatch(FileModifiedEvent(str(non_code_file)))

    mock_updater.reingest.assert_called_once_with((non_code_file,))


def test_read_only_events_are_ignored(
    event_handler: CodeChangeEventHandler, mock_updater: MagicMock, temp_repo: Path
) -> None:
    """An 'opened' or 'closed_no_write' event changes nothing."""
    test_file = temp_repo / "read.py"
    test_file.touch()
    event = FileModifiedEvent(str(test_file))
    event.event_type = "opened"  # type: ignore[misc]

    event_handler._process_change(event)

    mock_updater.reingest.assert_not_called()


def test_a_refused_path_is_logged_and_later_events_still_run(
    event_handler: CodeChangeEventHandler, mock_updater: MagicMock, temp_repo: Path
) -> None:
    """reingest refuses a path outside the repo with ValueError; the callback
    must log it and keep serving events rather than die on the timer thread."""
    outside = temp_repo / "escape.py"
    outside.touch()
    inside = temp_repo / "kept.py"
    inside.touch()
    mock_updater.reingest.side_effect = [
        ValueError("Path is outside the repository: escape.py"),
        None,
    ]

    event_handler.dispatch(FileModifiedEvent(str(outside)))
    event_handler.dispatch(FileModifiedEvent(str(inside)))

    assert mock_updater.reingest.call_count == 2
    mock_updater.reingest.assert_called_with((inside,))


def _report(
    reparsed: tuple[str, ...] = (), deferred: tuple[str, ...] = ()
) -> ReingestReport:
    return ReingestReport(
        reparsed=reparsed,
        affected=(),
        removed=(),
        skipped=(),
        elapsed_ms=0.0,
        deferred=deferred,
    )


@pytest.fixture
def retrying_handler(mock_updater: MagicMock) -> Generator[CodeChangeEventHandler]:
    # No debounce, so a change runs at once, and timers that fire only when
    # the test says so: a retry is queued as a debounced change.
    ManualTimer.reset()
    yield CodeChangeEventHandler(
        mock_updater, debounce_seconds=0, timer_factory=ManualTimer
    )
    ManualTimer.reset()


class TestADeferredFileIsReingestedAgain:
    """A re-ingest that left a Go file as the graph held it, as the Rust
    engine read its package apart from the bytes the re-ingest took, reports
    it deferred (`ReingestReport.deferred`), and the watcher queues it again
    as a debounced change, each attempt after twice the wait of the one
    before (#3988 review)."""

    def test_once_it_reads_alike_the_edit_is_applied(
        self,
        retrying_handler: CodeChangeEventHandler,
        mock_updater: MagicMock,
        temp_repo: Path,
    ) -> None:
        # The re-ingest of svc/service.go deferred it and app/client.go,
        # which imports it. Each is queued again; the first retry's
        # re-ingest re-parses both, and the other retry is dropped.
        edited = temp_repo / "svc" / "service.go"
        mock_updater.reingest.side_effect = [
            _report(deferred=("app/client.go", "svc/service.go")),
            _report(reparsed=("app/client.go", "svc/service.go")),
        ]

        retrying_handler.dispatch(FileModifiedEvent(str(edited)))

        mock_updater.reingest.assert_called_once_with((edited,))
        assert [timer.interval for timer in ManualTimer.pending] == [
            WATCHER_DEFERRED_RETRY_SECONDS
        ] * 2

        assert ManualTimer.fire_all() == 1

        assert [call.args for call in mock_updater.reingest.call_args_list] == [
            ((edited,),),
            ((temp_repo / "app" / "client.go",),),
        ]
        assert ManualTimer.pending == []
        assert not retrying_handler.pending_events
        assert not retrying_handler.timers

    def test_a_read_alike_queues_nothing(
        self,
        retrying_handler: CodeChangeEventHandler,
        mock_updater: MagicMock,
        temp_repo: Path,
    ) -> None:
        edited = temp_repo / "svc" / "service.go"
        mock_updater.reingest.return_value = _report(reparsed=("svc/service.go",))

        retrying_handler.dispatch(FileModifiedEvent(str(edited)))

        mock_updater.reingest.assert_called_once_with((edited,))
        assert ManualTimer.pending == []
        assert not retrying_handler.pending_events

    def test_each_attempt_waits_longer_until_the_next_sync_takes_it(
        self,
        retrying_handler: CodeChangeEventHandler,
        mock_updater: MagicMock,
        temp_repo: Path,
    ) -> None:
        edited = temp_repo / "svc" / "service.go"
        mock_updater.reingest.return_value = _report(deferred=("svc/service.go",))
        waits: list[float] = []

        retrying_handler.dispatch(FileModifiedEvent(str(edited)))
        # One at a time: each retry queues the next as it runs.
        while ManualTimer.pending:
            retry = ManualTimer.pending.pop(0)
            waits.append(retry.interval)
            retry.function(*retry.args)

        assert waits == [
            min(WATCHER_DEFERRED_RETRY_SECONDS * 2**attempt, DEFAULT_MAX_WAIT_SECONDS)
            for attempt in range(WATCHER_DEFERRED_RETRIES)
        ]
        assert mock_updater.reingest.call_count == 1 + WATCHER_DEFERRED_RETRIES
        assert not retrying_handler.pending_events

    def test_a_change_meanwhile_takes_the_retrys_place(
        self,
        retrying_handler: CodeChangeEventHandler,
        mock_updater: MagicMock,
        temp_repo: Path,
    ) -> None:
        # With a debounce, a save while the retry waits re-ingests the file
        # once, at the end of its own window.
        edited = temp_repo / "svc" / "service.go"
        edited.parent.mkdir()
        edited.write_text("package svc\n", encoding="utf-8")
        handler = CodeChangeEventHandler(
            mock_updater, debounce_seconds=2, timer_factory=ManualTimer
        )
        mock_updater.reingest.side_effect = [
            _report(deferred=("svc/service.go",)),
            _report(reparsed=("svc/service.go",)),
        ]
        handler._process_change(FileModifiedEvent(str(edited)))
        (retry,) = ManualTimer.pending

        handler.dispatch(FileModifiedEvent(str(edited)))

        assert retry.cancelled
        assert ManualTimer.fire_all() == 1
        assert mock_updater.reingest.call_count == 2
        assert ManualTimer.pending == []

    def test_sibling_deferred_files_stop_at_limit_until_fresh_external_change(
        self,
        retrying_handler: CodeChangeEventHandler,
        mock_updater: MagicMock,
        temp_repo: Path,
    ) -> None:
        first = temp_repo / "svc" / "a.go"
        siblings = ("svc/a.go", "svc/b.go")
        mock_updater.reingest.return_value = _report(deferred=siblings)

        retrying_handler.dispatch(FileModifiedEvent(str(first)))
        fired = 0
        while ManualTimer.pending and fired < 20:
            retry = ManualTimer.pending.pop(0)
            if retry.cancelled:
                continue
            fired += 1
            retry.function(*retry.args)

        assert fired == WATCHER_DEFERRED_RETRIES
        assert mock_updater.reingest.call_count == 1 + WATCHER_DEFERRED_RETRIES
        assert not retrying_handler.pending_events
        assert not retrying_handler.timers

        # Even a stale retry callback already in flight cannot restart the budget.
        retrying_handler._process_change(FileModifiedEvent(str(first)), is_retry=True)
        assert not retrying_handler.pending_events
        assert all(timer.cancelled for timer in ManualTimer.pending)

        # A fresh external change resets the retry budget.
        ManualTimer.pending.clear()
        retrying_handler.dispatch(FileModifiedEvent(str(first)))
        assert len(ManualTimer.pending) == 2
        assert [timer.interval for timer in ManualTimer.pending] == [
            WATCHER_DEFERRED_RETRY_SECONDS
        ] * 2

        # Successful completion clears both retries and exhausted state.
        mock_updater.reingest.return_value = _report(reparsed=siblings)
        assert ManualTimer.fire_all() == 1
        assert not retrying_handler.pending_events
        assert not retrying_handler.timers
        assert not retrying_handler._deferred_attempts
