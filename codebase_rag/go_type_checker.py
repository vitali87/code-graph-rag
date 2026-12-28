"""The Go type checker, driven by the Rust engine (phase 3, step 5).

`Engine.go_type_facts` builds, runs and reads the Go helper exactly as
`parsers/go_frontend/frontend.py` does (docs/reports/PHASE3_GO.md, section
2): the same cache under `CGR_HOME`, the same build lock and marker of a
failed build, one run per module anchor with today's arguments, environment,
overlay and timeouts, and the same reading of each answer. Python hands it
what Python finds (the `go` on `PATH`, the module anchors, the helper's
sources), logs each event it returns with its `logs.py` template at its
level, and gives the facts back as `GoSemanticFacts`.

Nothing a user runs calls it yet: the tests reach it directly, and
`codebase_rag/tests/go_types_parity.py` holds it to `run_go_frontend` on
every repository the Go frontend's tests build. The engine's Go indexing
starts it from step 7, beside the extraction.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

from loguru import logger

from . import constants as cs
from . import engine_frame
from . import logs as ls
from .config import operator_cgr_home
from .engine_frame import RawGoTypeEvent, RawGoTypeFacts
from .parsers.go.module_paths import discover_go_module_paths
from .parsers.go_frontend import GoCallSite, GoImplements, GoSemanticFacts
from .utils.path_utils import program_on_path

# The helper's sources, which the engine copies into its cache and builds.
HELPER_SOURCES = Path(__file__).resolve().parent.joinpath(*cs.GO_HELPER_SOURCE_PARTS)


def go_type_event_text(event: RawGoTypeEvent) -> tuple[str, str]:
    """An event as `frontend.py` logs it: its level and its message."""
    template, level, fields = event
    return level, getattr(ls, template).format(**fields)


def log_go_type_events(events: Iterable[RawGoTypeEvent]) -> None:
    """Each event the driver returned, logged as `frontend.py` logs it."""
    for event in events:
        failed = getattr(ls, event[0]) in (
            ls.GO_FRONTEND_RUN_FAILED,
            ls.GO_FRONTEND_TOOLCHAIN_TOO_OLD,
        )
        logger.bind(go_types_failure=failed).log(*go_type_event_text(event))


def go_facts_from_engine(raw: RawGoTypeFacts) -> GoSemanticFacts:
    """The engine's facts as `run_go_frontend` returns them."""
    calls, externals, implements, degraded, analysed, checked, compared, refuted = raw
    return GoSemanticFacts(
        call_sites={
            (file, line, col, name): GoCallSite(name, tfile, tline, tcol)
            for file, line, col, name, tfile, tline, tcol in calls
        },
        external_sites=set(externals),
        implements=[GoImplements(*pair) for pair in implements],
        degraded_modules=tuple(degraded),
        analysed_modules=tuple(analysed),
        checked_files=frozenset(checked),
        compared_types=frozenset(compared),
        refuted=tuple(GoImplements(*pair) for pair in refuted),
    )


def _driver(engine: engine_frame.Engine | None) -> engine_frame.Engine:
    driver = engine if engine is not None else engine_frame.engine()
    if driver is None:
        raise RuntimeError(
            "The Rust extension has no engine to drive the Go type checker; rebuild cgr-graph-rs."
        )
    return driver


def engine_go_run(
    repo_path: Path,
    ignored_dirs: Iterable[str] = cs.IGNORE_PATTERNS,
    engine: engine_frame.Engine | None = None,
    limits: dict[str, float | int] | None = None,
    cgr_home: Path | None = None,
) -> tuple[GoSemanticFacts, list[RawGoTypeEvent]]:
    """`run_go_frontend(repo_path, ignored_dirs)` on the Rust engine: its
    facts, and the events it has Python log, not yet logged. Without `go`
    on `PATH` nothing runs, as in Python. `limits` overrides any of
    `Engine.GO_TYPES_LIMITS`, and `cgr_home` the cache's home."""
    go = program_on_path(cs.GO_TOOLCHAIN_COMMAND)
    if go is None:
        return GoSemanticFacts({}, set(), []), []
    home = cgr_home if cgr_home is not None else operator_cgr_home()
    raw, events = _driver(engine).go_type_facts(
        repo_path,
        discover_go_module_paths(repo_path),
        Path(go),
        HELPER_SOURCES,
        home,
        sorted(ignored_dirs),
        limits,
    )
    return go_facts_from_engine(raw), events


def engine_go_facts(
    repo_path: Path,
    ignored_dirs: Iterable[str] = cs.IGNORE_PATTERNS,
    engine: engine_frame.Engine | None = None,
    limits: dict[str, float | int] | None = None,
) -> GoSemanticFacts:
    """`run_go_frontend(repo_path, ignored_dirs)` on the Rust engine, its
    events logged."""
    facts, events = engine_go_run(repo_path, ignored_dirs, engine, limits)
    log_go_type_events(events)
    return facts


def engine_go_payload(
    stdout: bytes,
    stderr: bytes,
    in_repo_modules: dict[str, frozenset[Path]] | None = None,
    engine: engine_frame.Engine | None = None,
) -> tuple[GoSemanticFacts | None, list[RawGoTypeEvent]]:
    """`_parse_payload` on one run's raw output, on the Rust engine: the
    facts, or None where the answer is refused, and the events it has
    Python log, not yet logged."""
    modules: Sequence[tuple[str, Sequence[Path]]] = [
        (module, sorted(folders)) for module, folders in (in_repo_modules or {}).items()
    ]
    raw, events = _driver(engine).go_types_payload(stdout, stderr, modules)
    return (None if raw is None else go_facts_from_engine(raw)), events
