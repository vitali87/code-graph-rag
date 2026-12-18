"""Ingest a runtime call trace into the graph as provenance-tagged CALLS edges.

Records resolve to existing Function/Method/Module nodes; each resolved pair
becomes one CALLS edge write. MERGE semantics collapse onto an existing static
edge when there is one (the dynamic properties then decorate it), and create
the edge when static analysis missed the relationship, in which case it is
flagged ``static_missed``. Re-ingesting the same trace is idempotent: counts
are SET, not incremented.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from loguru import logger

from .. import constants as cs
from ..cypher_queries import (
    CYPHER_TRACE_CALLABLES,
    CYPHER_TRACE_EXISTING_CALLS,
    build_trace_confirm_calls_query,
)
from ..services import IngestorProtocol, QueryProtocol
from .dispatch_site import locate_dispatch_literal
from .records import read_trace_file
from .resolution import (
    CallableNode,
    DotnetFrameResolver,
    FrameResolver,
    JsFrameResolver,
    JvmFrameResolver,
    PathRebase,
    PhpFrameResolver,
    ResolutionStats,
    path_spellings,
)

if TYPE_CHECKING:
    from ..flow_verdict import QueryFn
    from ..types_defs import PropertyDict, PropertyValue, ResultRow
    from .records import FramePoint, TraceHeader
    from .resolution import ResolvedFrame


class FrameResolverProtocol(Protocol):
    """Language-specific mapping of runtime frames to graph nodes."""

    def resolve(
        self, frame: FramePoint, stats: ResolutionStats
    ) -> ResolvedFrame | None: ...


def _resolver_for(
    header: TraceHeader, repo_root: Path, nodes: list[CallableNode]
) -> FrameResolverProtocol:
    if header.language == cs.TRACE_LANGUAGE_JVM:
        return JvmFrameResolver(nodes)
    if header.language in (
        cs.TRACE_LANGUAGE_JS,
        cs.TRACE_LANGUAGE_LUA,
        cs.TRACE_LANGUAGE_DART,
        cs.TRACE_LANGUAGE_GO,
        cs.TRACE_LANGUAGE_CPP,
        cs.TRACE_LANGUAGE_RUST,
    ):
        # Lua-agent and Dart-collector frames share V8's shape: repo paths,
        # bare runtime names, 1-based definition lines, <module>/<anonymous>
        # markers. Rust pprof frames reduce to the same shape after demangling.
        return JsFrameResolver(repo_root, nodes)
    if header.language == cs.TRACE_LANGUAGE_DOTNET:
        return DotnetFrameResolver(nodes)
    if header.language == cs.TRACE_LANGUAGE_PHP:
        return PhpFrameResolver(repo_root, nodes)
    return FrameResolver(repo_root, nodes)


class TraceGraphProtocol(IngestorProtocol, QueryProtocol, Protocol):
    """A graph client that can both query nodes and write edges."""


@dataclass(slots=True)
class _EdgeStats:
    count: int = 0
    workloads: set[str] = field(default_factory=set)
    receiver_types: set[str] = field(default_factory=set)


@dataclass(slots=True)
class TraceIngestSummary:
    records: int = 0
    edges: int = 0
    confirmed_static: int = 0
    static_missed: int = 0
    resolution: ResolutionStats = field(default_factory=ResolutionStats)

    @property
    def unresolved(self) -> int:
        return self.resolution.total


def load_callables(
    fetch_all: QueryFn,
    project_prefix: str,
    *,
    excluded_projects: tuple[str, ...] = (),
    include_classes: bool = False,
) -> list[CallableNode]:
    """The Function/Method/Module nodes of one project, ready for resolution.

    Python trace ingestion also needs Class rows to identify the owners
    of calls made while executing a class body.

    Shared with the crash-correlation query layer, which resolves traceback
    frames against the same node shapes trace ingestion does. Pass
    ``excluded_projects`` to exclude nodes belonging to separately indexed
    projects whose names extend this project's prefix (e.g. ``svc.private``).
    """
    rows: list[ResultRow] = fetch_all(
        CYPHER_TRACE_CALLABLES, {cs.KEY_PREFIX: project_prefix}
    )
    excluded_set = frozenset(excluded_projects)
    excluded_prefixes = tuple(
        f"{other}{cs.SEPARATOR_DOT}" for other in excluded_projects
    )
    return [
        node
        for row in rows
        if (node := callable_node(row)) is not None
        and (include_classes or node.label != cs.NodeLabel.CLASS)
        and node.qualified_name not in excluded_set
        and not (
            excluded_prefixes and node.qualified_name.startswith(excluded_prefixes)
        )
    ]


def callable_node(row: ResultRow) -> CallableNode | None:
    """One CYPHER_TRACE_CALLABLES-shaped row as a node, or None when malformed."""
    label = row.get(cs.KEY_LABEL)
    qualified_name = row.get(cs.KEY_QUALIFIED_NAME)
    path = row.get(cs.KEY_PATH)
    start_line = row.get(cs.KEY_START_LINE)
    end_line = row.get(cs.KEY_END_LINE)
    if (
        not isinstance(label, str)
        or not isinstance(qualified_name, str)
        or not isinstance(path, str)
    ):
        return None
    return CallableNode(
        label=label,
        qualified_name=qualified_name,
        path=path,
        start_line=start_line if isinstance(start_line, int) else None,
        end_line=end_line if isinstance(end_line, int) else None,
    )


def _load_existing_calls(
    ingestor: TraceGraphProtocol, project_prefix: str
) -> set[tuple[str, str]]:
    rows = ingestor.fetch_all(
        CYPHER_TRACE_EXISTING_CALLS, {cs.KEY_PREFIX: project_prefix}
    )
    pairs: set[tuple[str, str]] = set()
    for row in rows:
        from_qn = row.get(cs.KEY_FROM_QN)
        to_qn = row.get(cs.KEY_TO_QN)
        if isinstance(from_qn, str) and isinstance(to_qn, str):
            pairs.add((from_qn, to_qn))
    return pairs


def _edge_properties(stats: _EdgeStats, sampled: bool) -> dict[str, PropertyValue]:
    workloads = sorted(stats.workloads)[: cs.TRACE_MAX_WORKLOADS_PER_EDGE]
    receivers = sorted(stats.receiver_types)[: cs.TRACE_MAX_RECEIVER_TYPES_PER_EDGE]
    return {
        cs.TRACE_PROP_DYNAMIC: True,
        cs.TRACE_PROP_CALL_COUNT: stats.count,
        cs.TRACE_PROP_WORKLOAD_COUNT: len(stats.workloads),
        cs.TRACE_PROP_WORKLOADS: workloads,
        cs.TRACE_PROP_RECEIVER_TYPES: receivers,
        cs.TRACE_PROP_SAMPLED: sampled,
        # Written, not omitted: the edge this merges onto may carry a True
        # from a sync that graded it after an edit (issue #2429), and a new
        # observation of the current code is what makes it current again.
        cs.TRACE_PROP_STALE: False,
    }


def ingest_trace(
    trace_path: Path,
    ingestor: TraceGraphProtocol,
    repo_path: Path,
    project_name: str,
) -> TraceIngestSummary:
    """Resolve ``trace_path`` against ``project_name``'s graph and write edges."""
    header, records = read_trace_file(trace_path)
    repo_root = repo_path.resolve() if repo_path else Path(header.repo_root)
    project_prefix = project_name + cs.SEPARATOR_DOT

    nodes = load_callables(
        ingestor.fetch_all,
        project_prefix,
        include_classes=header.language == cs.TRACE_LANGUAGE_PYTHON,
    )
    callables_by_qn = {node.qualified_name: node for node in nodes}
    existing = _load_existing_calls(ingestor, project_prefix)
    resolver = _resolver_for(header, repo_root, nodes)
    # A trace recorded in CI or a container names files under THAT machine's
    # checkout, which its header records; they are this checkout's files.
    rebase = PathRebase.from_recorded_root(
        repo_root, header.repo_root, path_spellings(node.path for node in nodes)
    )

    summary = TraceIngestSummary()
    resolved_frames: dict[tuple[ResolvedFrame, ResolvedFrame], _EdgeStats] = {}
    for record in records:
        summary.records += 1
        caller = resolver.resolve(rebase.apply(record.caller), summary.resolution)
        if caller is None:
            continue
        callee = resolver.resolve(rebase.apply(record.callee), summary.resolution)
        if callee is None:
            continue
        if callee.class_body or (callee.folded and callee == caller):
            # Entering a class body executes the definition, never a call.
            # A lambda body, anonymous function or closure folded into the very
            # node that runs it: the call happens inside that node, not from it
            # to itself (issue #2709). Genuine recursion names both frames.
            summary.resolution.record(cs.TraceUnresolvedReason.INTRA_NODE)
            continue
        edge = resolved_frames.setdefault((caller, callee), _EdgeStats())
        edge.count += record.count
        edge.workloads.update(record.workloads)
        edge.receiver_types.update(record.receiver_types)

    for (caller, callee), stats in resolved_frames.items():
        static_missed = (caller.qualified_name, callee.qualified_name) not in existing
        if static_missed:
            summary.static_missed += 1
        else:
            summary.confirmed_static += 1
        summary.edges += 1
        write_trace_edge(
            ingestor,
            caller,
            callee,
            _edge_properties(stats, header.sampled),
            static_missed,
            repo_root,
            callables_by_qn.get(caller.qualified_name),
        )
    ingestor.flush_all()
    logger.info(
        cs.TRACE_MSG_INGEST_SUMMARY.format(
            records=summary.records,
            edges=summary.edges,
            confirmed=summary.confirmed_static,
            missed=summary.static_missed,
            unresolved=summary.unresolved,
        )
    )
    return summary


def write_trace_edge(
    ingestor: TraceGraphProtocol,
    caller: ResolvedFrame,
    callee: ResolvedFrame,
    properties: PropertyDict,
    static_missed: bool,
    repo_root: Path,
    caller_node: CallableNode | None,
) -> None:
    """Write one observed pair as it lands against the current static graph.

    Shared with the re-parse carry (issue #2429), which re-applies a
    captured observation exactly as ingesting it now would: upgrading the
    pair's static edge(s) when the re-parse produced one, and otherwise a
    runtime-only edge whose dispatch literal is looked up in the caller's
    current body.
    """
    properties[cs.TRACE_PROP_STATIC_MISSED] = static_missed
    if not static_missed:
        _confirm_static(ingestor, caller, callee, properties)
        return
    _mark_dynamic(properties, repo_root, caller_node, callee)
    ingestor.ensure_relationship_batch(
        (caller.label, cs.KEY_QUALIFIED_NAME, caller.qualified_name),
        cs.RelationshipType.CALLS,
        (callee.label, cs.KEY_QUALIFIED_NAME, callee.qualified_name),
        properties=properties,
    )


def _mark_dynamic(
    properties: PropertyDict,
    repo_root: Path,
    caller_node: CallableNode | None,
    callee: ResolvedFrame,
) -> None:
    """A call only the runtime saw: record the literal it dispatched through,
    or say plainly that it cannot be located (issue #1526)."""
    properties[cs.KEY_RESOLUTION] = cs.EdgeResolution.DYNAMIC
    literal = None
    if (
        caller_node is not None
        and caller_node.start_line is not None
        and caller_node.end_line is not None
    ):
        literal = locate_dispatch_literal(
            repo_root,
            caller_node.path,
            caller_node.start_line,
            caller_node.end_line,
            callee.qualified_name.rsplit(cs.SEPARATOR_DOT, 1)[-1],
        )
    if literal is None:
        properties[cs.KEY_UNLOCATABLE] = True
    else:
        properties.update(literal)
        properties[cs.KEY_DISPATCH_LITERAL] = True


def _confirm_static(
    ingestor: TraceGraphProtocol,
    caller: ResolvedFrame,
    callee: ResolvedFrame,
    properties: PropertyDict,
) -> None:
    """Write the observation onto the pair's static edge(s) in place, on
    every site they have. It goes through no relationship row: one
    without a site lands on a site-less edge of its own beside the
    located ones, never on them (issue #2879). A key the observation
    lacks is passed as null and keeps the edge's value."""
    properties[cs.KEY_RESOLUTION] = cs.EdgeResolution.TRACE_CONFIRMED
    ingestor.execute_write(
        build_trace_confirm_calls_query(caller.label, callee.label),
        {
            cs.KEY_FROM_QN: caller.qualified_name,
            cs.KEY_TO_QN: callee.qualified_name,
            **{key: properties.get(key) for key in cs.TRACE_CONFIRMED_PROPS},
        },
    )
