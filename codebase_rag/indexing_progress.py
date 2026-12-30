"""Structured indexing progress reporting for MCP clients and status polling.

Issue #4379: long-running ``index_repository`` / ``update_repository`` calls
must report live progress (phase, elapsed time, files processed / total where
known, and cumulative nodes / relationships created) without inventing an
overall percentage or ETA when totals are unknown.
"""

from __future__ import annotations

import asyncio
import contextlib
import threading
import time
from collections.abc import AsyncGenerator, Callable, Generator
from contextvars import ContextVar
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

from loguru import logger

from .types_defs import IndexingStatusResult

# Default cadence for progress notifications: phase transitions, first known
# totals, and terminal events are always emitted immediately; high-frequency
# per-file updates within a phase are throttled to this interval.
DEFAULT_PROGRESS_MIN_INTERVAL_S = 0.5
# Heartbeat cadence while a blocking phase (e.g. SQLite flush, delete_project,
# or an external frontend) runs without per-file callbacks.
DEFAULT_PROGRESS_HEARTBEAT_S = 2.0


class IndexingPhase(StrEnum):
    CLEARING = "clearing"
    PREPARING = "preparing"
    STRUCTURE = "structure"
    FRONTENDS = "frontends"
    PARSING_FILES = "parsing_files"
    RESOLVING_CALLS = "resolving_calls"
    FINALIZING = "finalizing"
    EMBEDDINGS = "embeddings"
    COMMITTING = "committing"
    COMPLETED = "completed"
    FAILED = "failed"


_TERMINAL_PHASES = frozenset({IndexingPhase.COMPLETED, IndexingPhase.FAILED})


@dataclass(frozen=True, slots=True)
class IndexingProgressEvent:
    """One point-in-time snapshot of an indexing or update run."""

    phase: IndexingPhase
    elapsed_seconds: float
    files_processed: int | None = None
    files_total: int | None = None
    items_processed: int | None = None
    items_total: int | None = None
    nodes_created: int = 0
    relationships_created: int = 0
    detail: str | None = None


IndexingProgressCallback = Callable[[IndexingProgressEvent], None]


def format_progress_message(event: IndexingProgressEvent) -> str:
    """Render an indexing progress event as a concise human-readable line.

    Unknown totals are marked explicitly; node and relationship counts alone
    never produce an overall percentage or ETA.
    """
    elapsed = max(0.0, event.elapsed_seconds)
    parts: list[str] = [f"phase={event.phase.value}", f"elapsed={elapsed:.1f}s"]
    if event.files_total is not None:
        done = event.files_processed if event.files_processed is not None else 0
        parts.append(f"files={done}/{event.files_total}")
    elif event.files_processed is not None:
        parts.append(f"files={event.files_processed}/unknown (total unknown)")
    else:
        parts.append("files=unknown (total unknown)")

    if event.items_total is not None:
        done_items = event.items_processed if event.items_processed is not None else 0
        parts.append(f"items={done_items}/{event.items_total}")
    elif event.items_processed is not None:
        parts.append(f"items={event.items_processed}/unknown (total unknown)")

    parts.append(f"nodes={event.nodes_created}")
    parts.append(f"relationships={event.relationships_created}")
    if event.phase not in _TERMINAL_PHASES:
        parts.append("overall_total=unknown")
    if event.detail:
        parts.append(event.detail)
    return " | ".join(parts)


class _ProgressSession(Protocol):
    async def report_progress(
        self,
        progress: float,
        total: float | None = None,
        message: str | None = None,
    ) -> None: ...


class IndexingStatusTracker:
    """Thread-safe status of the active or most recent MCP indexing run.

    Read by ``indexing_status`` without taking ``_ingestor_lock`` so clients
    that move long tool calls to the background or do not display MCP progress
    notifications can still inspect live phase, elapsed time, and work counts.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._state: str = "idle"
        self._operation: str | None = None
        self._project: str | None = None
        self._phase: IndexingPhase | None = None
        self._started_at: float | None = None
        self._elapsed_seconds: float = 0.0
        self._files_processed: int | None = None
        self._files_total: int | None = None
        self._items_processed: int | None = None
        self._items_total: int | None = None
        self._nodes_created: int = 0
        self._relationships_created: int = 0
        self._detail: str | None = None
        self._message: str = "No indexing run in progress."
        self._error: str | None = None
        self._updates_sent: int = 0
        self._live_counts: Callable[[], tuple[int, int]] | None = None

    def start(self, *, operation: str, project: str) -> float:
        now = time.monotonic()
        with self._lock:
            self._state = "running"
            self._operation = operation
            self._project = project
            self._phase = IndexingPhase.PREPARING
            self._started_at = now
            self._elapsed_seconds = 0.0
            self._files_processed = None
            self._files_total = None
            self._items_processed = None
            self._items_total = None
            self._nodes_created = 0
            self._relationships_created = 0
            self._detail = None
            self._error = None
            self._updates_sent = 0
            self._live_counts = None
            self._message = format_progress_message(
                IndexingProgressEvent(
                    phase=IndexingPhase.PREPARING,
                    elapsed_seconds=0.0,
                )
            )
        return now

    def set_live_counts(self, reader: Callable[[], tuple[int, int]] | None) -> None:
        with self._lock:
            self._live_counts = reader

    def record(self, event: IndexingProgressEvent) -> IndexingProgressEvent:
        """Store an event and return it normalised with elapsed time since run start."""
        with self._lock:
            elapsed = (
                max(0.0, time.monotonic() - self._started_at)
                if self._started_at is not None
                else max(0.0, event.elapsed_seconds)
            )
            nodes = event.nodes_created
            rels = event.relationships_created
            if self._live_counts is not None:
                live_nodes, live_rels = self._live_counts()
                nodes = max(nodes, live_nodes)
                rels = max(rels, live_rels)
            normalised = IndexingProgressEvent(
                phase=event.phase,
                elapsed_seconds=elapsed,
                files_processed=event.files_processed,
                files_total=event.files_total,
                items_processed=event.items_processed,
                items_total=event.items_total,
                nodes_created=nodes,
                relationships_created=rels,
                detail=event.detail,
            )
            self._phase = normalised.phase
            self._elapsed_seconds = elapsed
            self._files_processed = normalised.files_processed
            self._files_total = normalised.files_total
            self._items_processed = normalised.items_processed
            self._items_total = normalised.items_total
            self._nodes_created = nodes
            self._relationships_created = rels
            self._detail = normalised.detail
            self._message = format_progress_message(normalised)
            return normalised

    def heartbeat_event(self) -> IndexingProgressEvent | None:
        """Return a fresh event reflecting current elapsed time and live counts."""
        with self._lock:
            if self._state != "running" or self._phase is None:
                return None
            elapsed = (
                max(0.0, time.monotonic() - self._started_at)
                if self._started_at is not None
                else self._elapsed_seconds
            )
            nodes = self._nodes_created
            rels = self._relationships_created
            if self._live_counts is not None:
                live_nodes, live_rels = self._live_counts()
                nodes = max(nodes, live_nodes)
                rels = max(rels, live_rels)
            event = IndexingProgressEvent(
                phase=self._phase,
                elapsed_seconds=elapsed,
                files_processed=self._files_processed,
                files_total=self._files_total,
                items_processed=self._items_processed,
                items_total=self._items_total,
                nodes_created=nodes,
                relationships_created=rels,
                detail=self._detail,
            )
            self._elapsed_seconds = elapsed
            self._nodes_created = nodes
            self._relationships_created = rels
            self._message = format_progress_message(event)
            return event

    def note_notification_sent(self) -> None:
        with self._lock:
            self._updates_sent += 1

    def finish(self, *, error: str | None = None) -> IndexingProgressEvent:
        with self._lock:
            elapsed = (
                max(0.0, time.monotonic() - self._started_at)
                if self._started_at is not None
                else self._elapsed_seconds
            )
            nodes = self._nodes_created
            rels = self._relationships_created
            if self._live_counts is not None:
                live_nodes, live_rels = self._live_counts()
                nodes = max(nodes, live_nodes)
                rels = max(rels, live_rels)
            self._live_counts = None
            phase = (
                IndexingPhase.FAILED if error is not None else IndexingPhase.COMPLETED
            )
            detail = self._detail if error is None else f"error={error}"
            event = IndexingProgressEvent(
                phase=phase,
                elapsed_seconds=elapsed,
                files_processed=self._files_processed,
                files_total=self._files_total,
                items_processed=self._items_processed,
                items_total=self._items_total,
                nodes_created=nodes,
                relationships_created=rels,
                detail=detail,
            )
            self._state = "failed" if error is not None else "completed"
            self._phase = phase
            self._elapsed_seconds = elapsed
            self._nodes_created = nodes
            self._relationships_created = rels
            self._detail = detail
            self._error = error
            self._message = format_progress_message(event)
            return event

    def snapshot(self) -> IndexingStatusResult:
        with self._lock:
            elapsed = self._elapsed_seconds
            nodes = self._nodes_created
            rels = self._relationships_created
            message = self._message
            if self._state == "running" and self._started_at is not None:
                elapsed = max(0.0, time.monotonic() - self._started_at)
                if self._live_counts is not None:
                    live_nodes, live_rels = self._live_counts()
                    nodes = max(nodes, live_nodes)
                    rels = max(rels, live_rels)
                if self._phase is not None:
                    message = format_progress_message(
                        IndexingProgressEvent(
                            phase=self._phase,
                            elapsed_seconds=elapsed,
                            files_processed=self._files_processed,
                            files_total=self._files_total,
                            items_processed=self._items_processed,
                            items_total=self._items_total,
                            nodes_created=nodes,
                            relationships_created=rels,
                            detail=self._detail,
                        )
                    )
            return IndexingStatusResult(
                state=self._state,
                operation=self._operation,
                project=self._project,
                phase=self._phase.value if self._phase is not None else None,
                elapsed_seconds=round(elapsed, 2),
                files_processed=self._files_processed,
                files_total=self._files_total,
                files_total_known=self._files_total is not None,
                items_processed=self._items_processed,
                items_total=self._items_total,
                items_total_known=self._items_total is not None,
                nodes_created=nodes,
                relationships_created=rels,
                overall_progress_known=False,
                updates_sent=self._updates_sent,
                message=message,
                error=self._error,
            )


def _consume_exception(task: asyncio.Task[None]) -> None:
    """Read a background task's exception, or asyncio logs it as never read."""
    if not task.cancelled():
        task.exception()


class MCPProgressReporter:
    """Thread-safe bridge from worker-thread indexing callbacks to MCP progress.

    Sends ``notifications/progress`` through a single ordered asyncio queue so
    the monotonic ``progress`` counter can never arrive out of order. ``total``
    is always ``None`` because overall multi-phase work cannot be turned into a
    reliable percentage or ETA from node/relationship counts alone; known
    per-phase totals and explicit unknown-total markers are carried in
    ``message``.
    """

    def __init__(
        self,
        session: _ProgressSession,
        *,
        loop: asyncio.AbstractEventLoop | None = None,
        min_interval_seconds: float = DEFAULT_PROGRESS_MIN_INTERVAL_S,
        heartbeat_interval_seconds: float = DEFAULT_PROGRESS_HEARTBEAT_S,
    ) -> None:
        self._session = session
        self._loop = loop or asyncio.get_running_loop()
        self._min_interval_s = max(0.0, min_interval_seconds)
        self.heartbeat_interval_s = max(0.01, heartbeat_interval_seconds)
        self._lock = threading.Lock()
        self._closed = False
        self._sequence = 0
        self._last_sent_at: float | None = None
        self._last_phase: IndexingPhase | None = None
        self._last_files_total: int | None = None
        self._last_items_total: int | None = None
        self._on_sent: Callable[[], None] | None = None
        self._queue: asyncio.Queue[tuple[float, str] | None] = asyncio.Queue()
        self._sender_task: asyncio.Task[None] = self._loop.create_task(
            self._sender_loop()
        )
        self._sender_task.add_done_callback(_consume_exception)

    def attach_on_sent(self, callback: Callable[[], None] | None) -> None:
        with self._lock:
            self._on_sent = callback

    @property
    def last_sent_at(self) -> float | None:
        with self._lock:
            return self._last_sent_at

    def emit(self, event: IndexingProgressEvent, *, force: bool = False) -> bool:
        """Queue a progress notification if throttling allows. Thread-safe."""
        with self._lock:
            if self._closed:
                return False
            # Read under the lock, so it is never before `_last_sent_at`.
            now = time.monotonic()
            phase_changed = event.phase != self._last_phase
            total_became_known = (
                event.files_total is not None
                and event.files_total != self._last_files_total
            ) or (
                event.items_total is not None
                and event.items_total != self._last_items_total
            )
            is_terminal = event.phase in _TERMINAL_PHASES
            due = (
                self._last_sent_at is None
                or (now - self._last_sent_at) >= self._min_interval_s
            )
            if not (force or phase_changed or total_became_known or is_terminal or due):
                return False
            self._sequence += 1
            seq = float(self._sequence)
            self._last_sent_at = now
            self._last_phase = event.phase
            self._last_files_total = event.files_total
            self._last_items_total = event.items_total
            on_sent = self._on_sent
            message = format_progress_message(event)
            try:
                self._loop.call_soon_threadsafe(self._queue.put_nowait, (seq, message))
            except RuntimeError:
                return False

        logger.info("Indexing progress: {msg}", msg=message)
        if on_sent is not None:
            on_sent()
        return True

    async def _sender_loop(self) -> None:
        while True:
            item = await self._queue.get()
            if item is None:
                return
            seq, message = item
            try:
                await self._session.report_progress(
                    progress=seq,
                    total=None,
                    message=message,
                )
            except Exception as exc:
                logger.debug(
                    "Ignoring MCP progress notification failure: {err}", err=exc
                )

    async def drain(self) -> None:
        """Deliver all queued notifications before returning the tool result."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            # Schedule the sentinel through `call_soon_threadsafe` under the
            # same lock as `emit` so it is strictly ordered after every item
            # already queued on the loop's ready queue.
            self._loop.call_soon_threadsafe(self._queue.put_nowait, None)
        with contextlib.suppress(asyncio.CancelledError):
            await self._sender_task

    def close(self) -> None:
        """Stop emitting immediately without awaiting (safe on cancellation)."""
        with self._lock:
            self._closed = True
        if not self._sender_task.done():
            self._sender_task.cancel()


_PROGRESS_REPORTER: ContextVar[MCPProgressReporter | None] = ContextVar(
    "mcp_indexing_progress_reporter", default=None
)


def current_progress_reporter() -> MCPProgressReporter | None:
    return _PROGRESS_REPORTER.get()


@contextlib.contextmanager
def bind_progress_reporter(reporter: MCPProgressReporter | None) -> Generator[None]:
    token = _PROGRESS_REPORTER.set(reporter)
    try:
        yield
    finally:
        _PROGRESS_REPORTER.reset(token)


class RunProgress:
    """One run's reporting: the status every client can ask for, and the
    notifications of the client that called, when it reads them."""

    def __init__(
        self, tracker: IndexingStatusTracker, reporter: MCPProgressReporter | None
    ) -> None:
        self._tracker = tracker
        self._reporter = reporter
        self._ended = False

    def end(self) -> None:
        """Report nothing more. The run's updater is kept for `reingest`, and
        what it does there is not this run's progress."""
        self._ended = True
        self._reporter = None

    def emit(self, event: IndexingProgressEvent, *, force: bool = False) -> None:
        if not self._ended:
            self.notify(self._tracker.record(event), force=force)

    def notify(self, event: IndexingProgressEvent, *, force: bool = False) -> None:
        if self._reporter is not None:
            self._reporter.emit(event, force=force)

    def enter(
        self, phase: IndexingPhase, detail: str | None = None, *, force: bool = False
    ) -> None:
        """Report a phase that says nothing of files yet."""
        self.emit(
            IndexingProgressEvent(phase=phase, elapsed_seconds=0.0, detail=detail),
            force=force,
        )

    def committing(self, detail: str) -> None:
        """Report that what the run made is being written, with its counts."""
        snap = self._tracker.snapshot()
        self.emit(
            IndexingProgressEvent(
                phase=IndexingPhase.COMMITTING,
                elapsed_seconds=snap["elapsed_seconds"],
                files_processed=snap["files_processed"],
                files_total=snap["files_total"],
                items_processed=snap["items_processed"],
                items_total=snap["items_total"],
                nodes_created=snap["nodes_created"],
                relationships_created=snap["relationships_created"],
                detail=detail,
            )
        )


@contextlib.contextmanager
def reported_run(
    tracker: IndexingStatusTracker, *, operation: str, project: str
) -> Generator[RunProgress]:
    """Report the run made inside, and how it ended."""
    reporter = current_progress_reporter()
    tracker.start(operation=operation, project=project)
    if reporter is not None:
        reporter.attach_on_sent(tracker.note_notification_sent)
    run = RunProgress(tracker, reporter)
    try:
        yield run
        run.notify(tracker.finish(), force=True)
    except Exception as exc:
        run.notify(tracker.finish(error=str(exc)), force=True)
        raise
    finally:
        run.end()
        tracker.set_live_counts(None)
        if reporter is not None:
            reporter.attach_on_sent(None)


async def _send_heartbeats(
    reporter: MCPProgressReporter, tracker: IndexingStatusTracker
) -> None:
    interval = reporter.heartbeat_interval_s
    while True:
        await asyncio.sleep(interval)
        last = reporter.last_sent_at
        if last is not None and (time.monotonic() - last) < interval:
            continue
        event = tracker.heartbeat_event()
        if event is not None:
            reporter.emit(event, force=True)


@contextlib.asynccontextmanager
async def heartbeats(
    reporter: MCPProgressReporter | None, tracker: IndexingStatusTracker
) -> AsyncGenerator[None]:
    """Keep notifying while the run inside is in a phase that reports nothing
    (a flush, a frontend), for a client that reads notifications."""
    if reporter is None:
        yield
        return
    beating = asyncio.create_task(_send_heartbeats(reporter, tracker))
    beating.add_done_callback(_consume_exception)
    try:
        yield
    finally:
        beating.cancel()
