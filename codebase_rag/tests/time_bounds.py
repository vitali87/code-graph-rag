"""Shared time bounds sized for loaded coverage runs (issue #3674)."""

import gc
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager

# Thread hand-off allowance (`Event.wait`, `Lock.acquire`, `Future.result`):
# large enough to ride out scheduler stalls under a full `-n auto --cov` run
# while still failing a real deadlock.
HANDOFF_TIMEOUT_S = 30.0

_COVERAGE_CPU_MULTIPLIER = 3


def _coverage_active() -> bool:
    try:
        import coverage
    except ImportError:
        return False
    cls = getattr(coverage, "Coverage", None)
    current = getattr(cls, "current", None)
    return callable(current) and current() is not None


def cpu_ceiling(nominal_seconds: float) -> float:
    """Return a CPU-time ceiling, widened while a coverage session is active."""
    if _coverage_active():
        return nominal_seconds * _COVERAGE_CPU_MULTIPLIER
    return nominal_seconds


@contextmanager
def cpu_time() -> Generator[Callable[[], float]]:
    """Yield a clock of the processor time this thread spends inside.

    Late in a run a test process holds millions of objects, and threads that
    libraries started for earlier tests. Neither is the timed code's: the
    clock leaves other threads out, and the garbage collector is off inside,
    as one full collection of such a process takes seconds on a slow machine.
    """
    was_enabled = gc.isenabled()
    gc.disable()
    start = time.thread_time()
    try:
        yield lambda: time.thread_time() - start
    finally:
        if was_enabled:
            gc.enable()
