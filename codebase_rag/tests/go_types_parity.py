"""Hold the Rust engine's Go type checker driver to `frontend.py` on every
run of it the tests make (docs/reports/PHASE3_GO.md, section 10, step 5).

With `--go-types-parity`, each time `run_go_frontend` returns in a test, the
same repository is run again through the engine (`go_type_checker`), and
the two must give the same facts and the same warnings and errors, in
order; otherwise the test fails there, naming the difference. So every
repository the Go frontend's tests build, with Go installed, is a
comparison, without a test written for each.

A run is compared only while nothing it depends on is patched: a test that
fakes `subprocess.run`, `shutil.which`, the helper's build, its clock or one
of its constants checks Python's own handling of a fake, which the engine
cannot see (`test_engine_go_types.py` drives the engine through fakes of its
own). A test that moves the helper's cache (`one_go_helper_per_session`)
gives the engine that folder as its home, so each builds once per session.
The warnings about the build are left out of the comparison, since the two
may find the cache in different states; the facts are not.

Loaded with `-p codebase_rag.tests.go_types_parity` by the Go Frontend CI
job only. Without the option nothing is imported or wrapped.
"""

from __future__ import annotations

import functools
import os
import shutil
import subprocess
import tempfile
from collections.abc import Callable, Iterable
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING

import pytest
from loguru import logger

if TYPE_CHECKING:
    from xdist.workermanage import WorkerController

    from codebase_rag.parsers.go_frontend import GoSemanticFacts

OPTION = "--go-types-parity"
DEST = "go_types_parity"
# The levels compared: what a user sees.
_LEVELS = frozenset({"WARNING", "ERROR"})
# Where Python's run and its build lock log from.
_FRONTEND_LOGGER = (
    "codebase_rag.parsers.go_frontend",
    "codebase_rag.parsers.build_lock",
)
# The templates about the build and its lock, which the two may answer
# differently for a cache they find in different states.
_BUILD_TEMPLATES = (
    "GO_FRONTEND_BUILD_FAILED",
    "GO_FRONTEND_BUILD_FAILED_EARLIER",
    "GO_FRONTEND_TOOLCHAIN_TOO_OLD",
    "FRONTEND_BUILD_LOCK_UNUSABLE",
    "FRONTEND_BUILD_LOCK_TIMED_OUT",
)
_SHOWN = 10


# What a run reads that a test may patch, beside the driver's own modules:
# each function by its module and name.
_PATCHABLE = (
    (subprocess, ("run", "Popen")),
    (shutil, ("which", "copy2")),
    (tempfile, ("TemporaryDirectory",)),
    (os, ("scandir", "lstat", "stat", "readlink")),
)
# The names of `frontend.py` that may differ from the session's start: this
# wrap, and the cache's folder, which the engine is told of.
_MOVABLE = frozenset({"run_go_frontend", "_cache_dir"})
# A run of the helper replayed from a real run of it, for speed, which gives
# the real answer: `test_go_implicit_interfaces.py` keeps one per tree. The
# engine's own run is compared with it all the same.
_REPLAYED = "_run_tool_once"
_REPLAYER = "_one_real_go_run_per_tree."


class _Parity:
    """The originals a run is compared under, and the tally."""

    def __init__(self) -> None:
        from codebase_rag import constants as cs
        from codebase_rag.parsers import build_lock
        from codebase_rag.parsers.go import module_paths
        from codebase_rag.parsers.go_frontend import frontend
        from codebase_rag.utils import path_utils

        self.frontend = frontend
        self.original = frontend.run_go_frontend
        self.cache_dir = frontend._cache_dir
        self.modules: tuple[ModuleType, ...] = (
            frontend,
            build_lock,
            module_paths,
            path_utils,
        )
        self.snapshot = {
            module.__name__: {
                name: value
                for name, value in vars(module).items()
                if not name.startswith("__") and name not in _MOVABLE
            }
            for module in self.modules
        }
        self.functions = [
            (module, name, getattr(module, name))
            for module, names in _PATCHABLE
            for name in names
        ]
        self.constants = {
            name: getattr(cs, name)
            for name in dir(cs)
            if name.startswith("GO_") or name == "IGNORE_PATTERNS"
        }
        self.cs = cs
        self.compared = 0
        self.skipped = 0

    def unpatched(self) -> bool:
        """Whether everything a run reads is as the session started, its
        cache's folder apart."""
        for module in self.modules:
            now = vars(module)
            before = self.snapshot[module.__name__]
            if any(
                now.get(name) is not value and not self.replayed(module, name)
                for name, value in before.items()
            ):
                return False
        if any(
            getattr(module, name) is not value for module, name, value in self.functions
        ):
            return False
        return all(
            getattr(self.cs, name) is value for name, value in self.constants.items()
        )

    def replayed(self, module: ModuleType, name: str) -> bool:
        """Whether `module.name` is a replay of the helper's real runs."""
        found = getattr(module, name, None)
        return (
            module is self.frontend
            and name == _REPLAYED
            and getattr(found, "__qualname__", "").startswith(_REPLAYER)
        )

    def engine_home(self) -> Path | None:
        """The engine's `CGR_HOME`: the session's, or the folder a test moved
        Python's cache to."""
        if self.frontend._cache_dir is self.cache_dir:
            return None
        return self.frontend._cache_dir()


def _python_messages(
    run: Callable[[], GoSemanticFacts],
) -> tuple[GoSemanticFacts, list[tuple[str, str]]]:
    found: list[tuple[str, str]] = []
    handle = logger.add(
        lambda message: found.append(
            (message.record["level"].name, message.record["message"])
        ),
        level=0,
        format="{message}",
        filter=lambda record: (
            record["level"].name in _LEVELS
            and record["name"] is not None
            and record["name"].startswith(_FRONTEND_LOGGER)
        ),
    )
    try:
        facts = run()
    finally:
        logger.remove(handle)
    return facts, found


def _without_build(messages: Iterable[tuple[str, str]]) -> list[tuple[str, str]]:
    from codebase_rag import logs as ls

    prefixes = [getattr(ls, name).split("{", 1)[0] for name in _BUILD_TEMPLATES]
    return [
        (level, text)
        for level, text in messages
        if not any(text.startswith(prefix) for prefix in prefixes)
    ]


def _difference(python: GoSemanticFacts, rust: GoSemanticFacts) -> list[str]:
    lines = []
    for field in python._fields:
        mine, theirs = getattr(python, field), getattr(rust, field)
        if mine != theirs:
            lines.append(f"{field}: Python {mine!r:.400}, Rust {theirs!r:.400}")
    return lines[:_SHOWN]


def _wrap(parity: _Parity) -> Callable[..., GoSemanticFacts]:
    from codebase_rag import constants as cs
    from codebase_rag.go_type_checker import engine_go_run, go_type_event_text

    @functools.wraps(parity.original)
    def run_go_frontend(
        repo_path: Path, ignored_dirs: frozenset[str] = cs.IGNORE_PATTERNS
    ) -> GoSemanticFacts:
        if not parity.unpatched():
            parity.skipped += 1
            return parity.original(repo_path, ignored_dirs)
        python, python_messages = _python_messages(
            lambda: parity.original(repo_path, ignored_dirs)
        )
        rust, events = engine_go_run(
            repo_path, ignored_dirs, cgr_home=parity.engine_home()
        )
        rust_messages = [
            text for text in map(go_type_event_text, events) if text[0] in _LEVELS
        ]
        parity.compared += 1
        differing = _difference(python, rust)
        expected = _without_build(python_messages)
        actual = _without_build(rust_messages)
        if expected != actual:
            differing.append(f"messages: Python {expected!r}, Rust {actual!r}")
        if differing:
            pytest.fail(
                f"the Rust engine's Go type checker differs from frontend.py on "
                f"{repo_path}:\n" + "\n".join(differing)
            )
        return python

    return run_go_frontend


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        OPTION,
        action="store_true",
        dest=DEST,
        help="compare the Rust engine's Go type checker with frontend.py on "
        "every run of it",
    )


def pytest_configure(config: pytest.Config) -> None:
    if not config.getoption(DEST):
        return
    from codebase_rag.parsers import go_frontend
    from codebase_rag.parsers.frontends import go as go_adapter
    from codebase_rag.parsers.go_frontend import frontend

    parity = _Parity()
    wrapped = _wrap(parity)
    for module in (frontend, go_frontend, go_adapter):
        setattr(module, "run_go_frontend", wrapped)
    config.stash[_PARITY] = parity


_PARITY = pytest.StashKey[_Parity]()


def _tally(config: pytest.Config) -> tuple[int, int] | None:
    """The session's runs compared and left to Python, its xdist workers'
    included; None without the option."""
    parity = config.stash.get(_PARITY, None)
    if parity is None:
        return None
    compared, skipped = parity.compared, parity.skipped
    for worker_compared, worker_skipped in config.stash.get(_WORKER_TALLIES, []):
        compared += worker_compared
        skipped += worker_skipped
    return compared, skipped


_WORKER_TALLIES = pytest.StashKey[list[tuple[int, int]]]()


@pytest.hookimpl(optionalhook=True)
def pytest_testnodedown(node: WorkerController, error: str | None) -> None:
    """An xdist worker's tally, gathered by the controller."""
    output = getattr(node, "workeroutput", {})
    config = getattr(node, "config", None)
    if config is None or DEST not in output:
        return
    config.stash.setdefault(_WORKER_TALLIES, []).append(tuple(output[DEST]))


def pytest_terminal_summary(
    terminalreporter: pytest.TerminalReporter, config: pytest.Config
) -> None:
    tally = _tally(config)
    if tally is None:
        return
    terminalreporter.write_line(
        f"Go type checker parity: {tally[0]} run(s) compared, "
        f"{tally[1]} left to Python as patched"
    )


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    parity = session.config.stash.get(_PARITY, None)
    if parity is None:
        return
    workeroutput = getattr(session.config, "workeroutput", None)
    if workeroutput is not None:
        workeroutput[DEST] = (parity.compared, parity.skipped)
        return
    tally = _tally(session.config)
    # A session that compared nothing compared nothing: the wrap missed.
    if tally is not None and tally[0] == 0 and session.testscollected:
        session.exitstatus = pytest.ExitCode.TESTS_FAILED
