# Three-verdict flow reachability (issue #1050). An empty flow result is
# ambiguous: "no flow exists" and "the flow sits outside what the analysis
# covers" look identical, and for assurance questions an absent path must
# never read as a PASS. Reachability runs CLIENT-side over two linear scans,
# the same discipline as dead_code.py: a *BFS expansion inside memgraph is
# what hit the 600s timeout there.
from collections import deque
from dataclasses import dataclass, field
from typing import NamedTuple, Protocol

from . import constants as cs
from .cypher_queries import CYPHER_LIST_PROJECTS
from .messaging.constants import TOPIC_PREFIX, MessageVia, message_via
from .types_defs import PropertyParams, ResultRow

FLOW_VERDICT_FOUND = "FOUND"
FLOW_VERDICT_NO_FLOW = "NO_FLOW"
FLOW_VERDICT_UNKNOWN = "UNKNOWN"

# Either endpoint may anchor a code edge to the project. A resource-to-
# resource flow (`ENV::K -> STDOUT`) has two `resource::` endpoints, so it is
# anchored by the `scope` it records instead: the project's function whose
# body produced it (issue #2747). That function is also linked to the sink
# its value reached, so a question asked from code (`notify -> STDOUT`, or a
# client function through its NETWORK resource into another service's
# handler) reaches the resource. The source side gets no such link: a
# function that reads two resources would join every source to every sink
# it writes.
# The prefix also matches a dotted sibling project (`p.` matches `p.v2.fn`),
# so the walk keeps only the resource links the project owns exactly: a
# resource-to-resource row by its scope, a function's link to a resource by
# the function (bot review on PR #2762). A code-to-code row is kept as main
# kept it: a function's qn names it wherever the row loads.
CYPHER_FLOW_EDGES = f"""MATCH (a)-[r:{cs.RelationshipType.FLOWS_TO.value}]->(b)
WHERE a.qualified_name STARTS WITH $project_prefix
   OR b.qualified_name STARTS WITH $project_prefix
   OR a.qualified_name = $project_name
   OR b.qualified_name = $project_name
RETURN a.qualified_name AS source, b.qualified_name AS target, NULL AS scope, r.kind AS kind, r.via AS via,
       r.{cs.KEY_HTTP_METHOD} AS method, r.{cs.KEY_SENDS_BODY} AS sends_body
UNION
MATCH (a:{cs.NodeLabel.RESOURCE.value})-[r:{cs.RelationshipType.FLOWS_TO.value}]->(b:{cs.NodeLabel.RESOURCE.value})
WHERE r.scope STARTS WITH $project_prefix OR r.scope = $project_name
RETURN a.qualified_name AS source, b.qualified_name AS target, r.scope AS scope, r.kind AS kind, r.via AS via,
       r.{cs.KEY_HTTP_METHOD} AS method, r.{cs.KEY_SENDS_BODY} AS sends_body
UNION
MATCH (:{cs.NodeLabel.RESOURCE.value})-[r:{cs.RelationshipType.FLOWS_TO.value}]->(b:{cs.NodeLabel.RESOURCE.value})
WHERE r.scope STARTS WITH $project_prefix OR r.scope = $project_name
RETURN r.scope AS source, b.qualified_name AS target, NULL AS scope, r.kind AS kind, r.via AS via,
       r.{cs.KEY_HTTP_METHOD} AS method, r.{cs.KEY_SENDS_BODY} AS sends_body
"""

# A function also reaches every resource its own body writes. A resource
# flow belongs to the function that read the value, so `send(v)` printing
# the `v` its caller read owns none, and a literal write (`print("hi")`)
# makes no flow at all; without these edges both answered NO_FLOW with no
# gaps (bot review on PR #2762). A write records no value, so which walks
# take them depends on the question (_FlowGraph.writes). Read apart from
# CYPHER_FLOW_EDGES, which explain_traceback reads too: a write is no
# FLOWS_TO evidence there, and a project with writes but no flows must keep
# reporting `flow_used` false.
CYPHER_FLOW_WRITE_EDGES = f"""MATCH (f)-[w:{cs.RelationshipType.WRITES_TO.value}]->(b:{cs.NodeLabel.RESOURCE.value})
WHERE f.qualified_name STARTS WITH $project_prefix
   OR f.qualified_name = $project_name
RETURN DISTINCT f.qualified_name AS source, b.qualified_name AS target,
       w.method AS method, w.sends_body AS sends_body
"""

_RESOURCE_QN_PREFIX = cs.RESOURCE_QN_FORMAT.partition("{")[0]
_NETWORK_QN_PREFIX = cs.RESOURCE_QN_FORMAT.format(kind="NETWORK", identity="")
_SLOTS = ("arg:", "kw:")
# The verb of a request whose flow names none: only a route that takes every
# verb is sure to take it.
_UNNAMED_VERB = "?"

# Inline `mod` blocks mint Module nodes with synthetic inline paths and no
# coverage property of their own; their coverage IS their file module's, so
# they are excluded rather than reported as spurious gaps.
# The bare project qn is a real module too (a repository-root __init__.py
# or root-level mod.rs maps to it), so equality joins the prefix filter.
CYPHER_FLOW_COVERAGE_GAPS = f"""MATCH (m:{cs.NodeLabel.MODULE.value})
WHERE (m.qualified_name STARTS WITH $project_prefix
   OR m.qualified_name = $project_name)
  AND coalesce(m.{cs.KEY_FLOW_COVERED}, false) = false
  AND NOT m.path STARTS WITH '{cs.INLINE_MODULE_PATH_PREFIX}'
RETURN m.qualified_name AS qn, m.path AS path
ORDER BY path
"""


# The remote hop (issue #1603): a client's NETWORK resource resolves to the
# ENDPOINT a handler exposes, and an RPC or dispatch resource is exposed by
# its handler directly, so a flow that reaches the resource continues into
# the handler -- in whatever project it lives. Graph-wide by design: the edge
# exists to cross projects. The handler's project is read off its qualified
# name (only ENDPOINT resources carry a `project` property; RPC and dispatch
# ones do not, local review), so its own FLOWS_TO edges can be loaded.
CYPHER_FLOW_REMOTE_EDGES = f"""MATCH (n:{cs.NodeLabel.RESOURCE.value} {{kind: 'NETWORK'}})-[:{cs.RelationshipType.RESOLVES_TO.value}]->(e:{cs.NodeLabel.RESOURCE.value})<-[:{cs.RelationshipType.EXPOSES.value}]-(h)
RETURN n.qualified_name AS source, h.qualified_name AS target, e.name AS endpoint
UNION
MATCH (e:{cs.NodeLabel.RESOURCE.value})<-[:{cs.RelationshipType.EXPOSES.value}]-(h)
WHERE e.kind IN ['RPC', 'DISPATCH']
RETURN e.qualified_name AS source, h.qualified_name AS target, NULL AS endpoint
"""


class _Step(NamedTuple):
    qn: str
    project: str
    # A request body and an arbitrary write to the same URL are distinct
    # visits. Only the former can continue through a handler parameter.
    in_body: bool = False
    # The verb the value is sent with, where the flow says. It enters only
    # the handlers of that verb.
    method: str = ""
    # The argument of a task the value is sent in (`arg:1`, `kw:name`), where
    # the flow says. It enters only the parameter that takes the argument.
    slot: str = ""
    # The function that took the value from a topic and passed it on to `qn`.
    handler: str = ""


class _Delivery(NamedTuple):
    """A message's way to a resource, as the function that takes it proves."""

    target: str
    via: MessageVia
    handler: str


@dataclass(slots=True)
class _FlowGraph:
    # Edges any walk may take: code flows, and the hops from a resource into
    # the handler exposing it.
    shared: dict[str, list[str]] = field(default_factory=dict)
    # Resource-to-resource flows, by the project whose code produced them.
    # Resource names carry no project (`resource::ENV::TOKEN` of one service
    # and of another are one node), so the walk takes such an edge only
    # inside the project it is in (bot review on PR #2762).
    owned: dict[tuple[str, str], list[_Step]] = field(default_factory=dict)
    # A function's links to the resources it wrote: its own writes, and the
    # sinks of the resource flows it produced. Neither records which value
    # was written. A question with a resource at either end takes them only
    # from its source: a handler that prints "ok" also writes STDOUT, and a
    # value sent to it reached that sink only by name (CodeRabbit review on
    # PR #2762). A question between two functions keeps main's walk, which
    # goes on from every function it reaches, through a NETWORK resource it
    # writes into the handler behind it (Greptile review on PR #2762).
    writes: dict[str, list[_Step]] = field(default_factory=dict)
    routes: dict[tuple[str, str], set[str]] = field(default_factory=dict)
    request_sinks: dict[str, list[_Step]] = field(default_factory=dict)
    # Where the messages of a topic go on to, in whatever project.
    deliveries: dict[str, list[_Delivery]] = field(default_factory=dict)


class QueryFn(Protocol):
    def __call__(
        self, query: str, params: PropertyParams | None = None
    ) -> list[ResultRow]: ...


class FlowVerdict(NamedTuple):
    """The answer to "can data flow from source to sink?".

    FOUND carries the qn path. UNKNOWN means no path was found but one
    cannot be ruled out, and `gaps` says where: the files outside flow-
    analysis coverage, and, for a question with a resource at either end,
    the functions past which the walk cannot follow the value (see
    _unfollowed). Treating it as NO_FLOW would read an analysis ceiling as
    a verified absence. The coverage read is deliberately project-wide
    rather than reachable-surface-only: without path sensitivity, a flow
    through an uncovered file cannot be ruled out from the covered part of
    the graph. The same holds for every project the walk entered through a
    service boundary (issue #1603): its gaps count too.
    """

    verdict: str
    path: tuple[str, ...]
    gaps: tuple[str, ...]
    # The (from, to) pairs on the path that cross a service boundary: a
    # resource in one project continuing into a handler, usually of another
    # (issue #1603). Empty for a path inside one service.
    remote_hops: tuple[tuple[str, str], ...] = ()

    @property
    def async_hops(self) -> tuple[tuple[str, str], ...]:
        return tuple(
            (source, target)
            for source, target in zip(self.path, self.path[1:], strict=False)
            if source.startswith(TOPIC_PREFIX) and not _is_resource(target)
        )


_DELIVERIES = """
MATCH (t:Resource {kind:'TOPIC'})-[flow:FLOWS_TO]->(d)
OPTIONAL MATCH (t)-[:RESOLVES_TO]->(p:Resource {kind:'TOPIC'})
RETURN t.qualified_name AS topic, p.qualified_name AS publisher,
       d.qualified_name AS target, flow.via AS via, flow.scope AS scope
ORDER BY topic, target, scope
"""


def _add_remote_edges(graph: _FlowGraph, rows: list[ResultRow]) -> dict[str, set[str]]:
    """The handlers each request resource reaches."""
    remote: dict[str, set[str]] = {}
    for row in rows:
        source, target = row.get("source"), row.get("target")
        if not isinstance(source, str) or not isinstance(target, str):
            continue
        if target not in remote.setdefault(source, set()):
            graph.shared.setdefault(source, []).append(target)
            remote[source].add(target)
        if isinstance(endpoint := row.get(cs.KEY_ENDPOINT), str):
            method = endpoint.partition(" ")[0]
            graph.routes.setdefault((source, target), set()).add(method)
    return remote


_COLUMN_WRITERS = """
MATCH (f)-[w:WRITES_COLUMN]->(c:Column {qualified_name:$column})
WHERE c.project = $project_name
RETURN f.qualified_name AS source,c.qualified_name AS target,w.bind_site AS bind_site
"""
_COLUMN_BINDINGS = """
MATCH (a:Resource)-[r:FLOWS_TO]->(:Resource {kind:'DATABASE'})
WHERE r.scope IN $writers AND r.via IS NOT NULL
RETURN a.qualified_name AS source,r.scope AS scope,r.via AS bind_site
"""


def _column_edges(fetch: QueryFn, project: str, column: str) -> list[ResultRow]:
    """A writer reaches the column. An origin needs a matching single-value bind.

    Matching just the writer's name or database would taint unrelated
    writes, even two literal INSERTs next to each other in one function.
    """
    rows = fetch(_COLUMN_WRITERS, {cs.KEY_PROJECT_NAME: project, "column": column})
    sites = {
        (row["source"], row["bind_site"])
        for row in rows
        if isinstance(row.get("source"), str) and isinstance(row.get("bind_site"), str)
    }
    if sites:
        writers = sorted({str(writer) for writer, _ in sites})
        for row in fetch(_COLUMN_BINDINGS, {"writers": writers}):
            if (row["scope"], row["bind_site"]) in sites:
                rows.append(
                    {"source": row["source"], "target": column, "scope": row["scope"]}
                )
    return rows


def _topics(row: ResultRow) -> list[str]:
    """The topic of a delivery, and the one it was linked to its queue from."""
    names = (row.get("topic"), row.get("publisher"))
    return [name for name in names if isinstance(name, str)]


def _add_deliveries(
    graph: _FlowGraph, remote: dict[str, set[str]], rows: list[ResultRow]
) -> None:
    """Lead each topic to its handlers, and on to what they pass its messages
    to.

    Message summaries are scoped to the consumer, whereas the walk reaches the
    topic in the publisher's project. Only a proven message-parameter sink is
    followed, never arbitrary writes made by that handler.
    """
    for row in rows:
        target, handler = row.get("target"), row.get("scope")
        if not isinstance(target, str):
            continue
        for source in _topics(row):
            if not _is_resource(target):
                if target not in remote.setdefault(source, set()):
                    remote[source].add(target)
                    graph.shared.setdefault(source, []).append(target)
            elif isinstance(handler, str):
                via = message_via(row.get(cs.KEY_VIA)) or MessageVia(
                    sends=_slot(row, target)
                )
                graph.deliveries.setdefault(source, []).append(
                    _Delivery(target, via, handler)
                )


class _Walk:
    """One question, and the part of the graph its walk has read."""

    def __init__(
        self, fetch_all: QueryFn, project_name: str, source_qn: str, sink_qn: str
    ) -> None:
        self.fetch_all = fetch_all
        self.project = project_name
        self.source = source_qn
        self.sink = sink_qn
        self.projects = _registered_projects(fetch_all, project_name)
        self.graph = _FlowGraph()
        self.loaded: set[str] = set()
        self._load(project_name)
        # Resource-to-handler hops join the graph up front (one read of edges
        # only); a handler project's own flow edges load when the walk reaches
        # a hop into it, and not before, so a local verdict never reads an
        # unrelated project (issue #1603; bot review on PR #1978).
        self.remote = _add_remote_edges(
            self.graph, fetch_all(CYPHER_FLOW_REMOTE_EDGES, None)
        )
        self.reached = self._explore()

    def _load(self, project: str) -> None:
        every_write = _between_functions(self.source, self.sink)
        _load_project(self.graph, self.fetch_all, project, self.projects, every_write)
        self.loaded.add(project)

    def _reachable(self) -> set[str]:
        return _reachable(
            self.graph, self.source, self.sink, self.project, self.projects
        )

    def _entered(self, reached: set[str]) -> set[str]:
        """The projects the walk is in once it has reached these nodes."""
        functions = {
            target for resource in reached for target in self.remote.get(resource, ())
        }
        functions.update(
            delivery.handler
            for resource in reached
            for delivery in self.graph.deliveries.get(resource, ())
        )
        return {_project_of(function, self.projects) for function in functions}

    def _explore(self) -> set[str]:
        connected = False
        while True:
            reached = self._reachable()
            if not connected and any(qn.startswith(TOPIC_PREFIX) for qn in reached):
                _add_deliveries(
                    self.graph, self.remote, self.fetch_all(_DELIVERIES, None)
                )
                connected = True
                continue
            entered = self._entered(reached) - self.loaded
            if not entered:
                return reached
            for other in sorted(entered):
                self._load(other)

    def _add_columns(self) -> None:
        # Columns are terminal. Attach them once we know which services the
        # walk entered, without expanding the scan for non-schema questions.
        every_write = _between_functions(self.source, self.sink)
        for project in sorted(self.loaded):
            rows = _column_edges(self.fetch_all, project, self.sink)
            _add_edges(self.graph, rows, project, self.projects, every_write)

    def path(self) -> list[_Step] | None:
        if self.sink.startswith(cs.TABLE_QN_PREFIX):
            self._add_columns()
        return _bfs_path(
            self.graph, self.source, self.sink, self.project, self.projects
        )

    def found(self, path: list[_Step]) -> FlowVerdict:
        """The answer a path gives.

        A hop is remote when the handler's project differs from the one the
        walk was in before the resource: an HTTP call a service makes to
        itself is not a service boundary. A message's way to a resource is one
        edge on disk: the path shows the handler that proved it, so that the
        answer names the actual asynchronous boundary.
        """
        names = [path[0].qn]
        hops: list[tuple[str, str]] = []
        for before, step in zip(path, path[1:], strict=False):
            entered = step.handler or (
                step.qn if step.qn in self.remote.get(before.qn, ()) else ""
            )
            if entered and step.project != before.project:
                hops.append((before.qn, entered))
            if step.handler:
                names.append(step.handler)
            names.append(step.qn)
        return FlowVerdict(FLOW_VERDICT_FOUND, tuple(names), (), tuple(hops))

    def gaps(self) -> set[str]:
        """What keeps an absent path from ruling a flow out."""
        # Coverage of every project the walk entered: an uncovered module on
        # the far side of a boundary can hold the continuation just as one on
        # this side can.
        gaps: set[str] = set()
        for project in sorted(self.loaded):
            rows = self.fetch_all(
                CYPHER_FLOW_COVERAGE_GAPS,
                {
                    cs.KEY_PROJECT_PREFIX: f"{project}{cs.SEPARATOR_DOT}",
                    cs.KEY_PROJECT_NAME: project,
                },
            )
            gaps.update(
                path for row in rows if isinstance(path := row.get(cs.KEY_PATH), str)
            )
        # Unresolved dynamic SQL, bulk binds and ORM summaries preclude
        # certifying the absence of a column flow.
        ends = (self.sink, self.source)
        columns = [qn for qn in ends if qn.startswith(cs.TABLE_QN_PREFIX)]
        gaps.update(columns[:1])
        return gaps | _unfollowed(
            self.graph,
            self.reached,
            self.remote,
            self.source,
            self.sink,
            self.projects,
        )


def flow_reachability_verdict(
    fetch_all: QueryFn,
    project_name: str,
    source_qn: str,
    sink_qn: str,
) -> FlowVerdict:
    walk = _Walk(fetch_all, project_name, source_qn, sink_qn)
    if path := walk.path():
        return walk.found(path)
    if gaps := walk.gaps():
        return FlowVerdict(FLOW_VERDICT_UNKNOWN, (), tuple(sorted(gaps)))
    return FlowVerdict(FLOW_VERDICT_NO_FLOW, (), ())


def _registered_projects(fetch_all: QueryFn, project_name: str) -> tuple[str, ...]:
    """Every project the graph holds, longest name first. Degrades to this
    project alone when the registry cannot be read."""
    names: set[str] = {project_name}
    try:
        rows = fetch_all(CYPHER_LIST_PROJECTS, None)
    except Exception:
        rows = []
    names.update(
        name for row in rows if isinstance(name := row.get(cs.KEY_NAME), str) and name
    )
    return tuple(sorted(names, key=len, reverse=True))


def _project_of(qn: str, projects: tuple[str, ...]) -> str:
    # The LONGEST registered name the qn sits under: project names may
    # contain dots, so the first segment of `svc.v2.api.items` is `svc`, a
    # different project (#1970). A qn no registered project owns falls back
    # to its first segment, as before (bot review).
    for name in projects:
        if qn == name or qn.startswith(f"{name}{cs.SEPARATOR_DOT}"):
            return name
    return qn.split(cs.SEPARATOR_DOT, 1)[0]


def _is_resource(qn: str) -> bool:
    return qn.startswith((_RESOURCE_QN_PREFIX, cs.TABLE_QN_PREFIX))


def _between_functions(source_qn: str, sink_qn: str) -> bool:
    # The question shape main answers. It keeps main's walk, which takes
    # every edge of every node it reaches.
    return not (_is_resource(source_qn) or _is_resource(sink_qn))


def _unfollowed(
    graph: _FlowGraph,
    reached: set[str],
    remote: dict[str, set[str]],
    source_qn: str,
    sink_qn: str,
    projects: tuple[str, ...],
) -> set[str]:
    """The functions past which a walk with no path cannot rule the value
    out (CodeRabbit review on PR #2762). A code-to-code question has none:
    it keeps the function-level walk it always had."""
    if _between_functions(source_qn, sink_qn):
        return set()
    # Only proven request-to-sink flows continue past handlers. A missing
    # proof is still a gap: the handler may bind or forward other inputs.
    unfollowed = {handler for qn in reached for handler in remote.get(qn, ())}
    if _is_resource(sink_qn):
        # A function other than the source may write the value or something
        # else, and no edge says which. It is named when what it writes can
        # go on to the sink: the sink itself, a resource whose own flows lead
        # there, or a handler (Greptile review on PR #2762).
        onward: dict[_Step, bool] = {}
        unfollowed |= {
            qn
            for qn in reached
            if qn != source_qn
            and any(
                _goes_on(
                    graph,
                    _Step(target.qn, target.project, slot=target.slot),
                    sink_qn,
                    projects,
                    onward,
                )
                for target in graph.writes.get(qn, ())
            )
        }
    else:
        # A resource asked about a function: no edge links a resource to the
        # code that reads it (a reader would join every source it reads to
        # every sink it writes), so its absence proves nothing.
        unfollowed.add(sink_qn)
    return unfollowed


def _goes_on(
    graph: _FlowGraph,
    start: _Step,
    sink_qn: str,
    projects: tuple[str, ...],
    memo: dict[_Step, bool],
) -> bool:
    # Whether a value written to a resource can reach the sink along
    # resource flows, or enter a handler that might forward the value.
    if start not in memo:
        memo[start] = _resource_walk_reaches(graph, start, sink_qn, projects)
    return memo[start]


def _resource_walk_reaches(
    graph: _FlowGraph,
    start: _Step,
    sink_qn: str,
    projects: tuple[str, ...],
) -> bool:
    if start.qn == sink_qn:
        return True
    seen = {start}
    queue = deque([start])
    while queue:
        for state in _resource_successors(graph, queue.popleft(), projects):
            if state.qn == sink_qn or not _is_resource(state.qn):
                return True
            if state not in seen:
                seen.add(state)
                queue.append(state)
    return False


def _resource_successors(
    graph: _FlowGraph, current: _Step, projects: tuple[str, ...]
) -> list[_Step]:
    out: list[_Step] = []
    for target in graph.shared.get(current.qn, ()):
        project = (
            current.project if _is_resource(target) else _project_of(target, projects)
        )
        method = current.method
        if method:
            routes = graph.routes.get((current.qn, target), ())
            if method not in routes and cs.ENDPOINT_METHOD_ANY not in routes:
                continue
        out.append(_Step(target, project, current.in_body, method))
    out.extend(graph.owned.get((current.project, current.qn), ()))
    out.extend(
        _Step(
            delivery.target,
            _project_of(delivery.handler, projects),
            slot=delivery.via.sends,
            handler=delivery.handler,
        )
        for delivery in graph.deliveries.get(current.qn, ())
        if not current.slot
        or not delivery.via.takes
        or current.slot in delivery.via.takes
    )
    return out


def _successors(
    graph: _FlowGraph,
    current: _Step,
    projects: tuple[str, ...],
    source_qn: str,
    sink_qn: str,
) -> list[_Step]:
    qn = current.qn
    if _is_resource(qn):
        return _resource_successors(graph, current, projects)
    # Only a body carried through a matching HTTP route can enter the
    # handler's request-parameter flows. Other writes may be unrelated.
    out: list[_Step] = []
    if current.in_body:
        out.extend(graph.request_sinks.get(qn, ()))
    if _is_resource(source_qn):
        return out
    out.extend(
        _Step(target, _project_of(target, projects))
        for target in graph.shared.get(qn, ())
    )
    if qn == source_qn or _between_functions(source_qn, sink_qn):
        out.extend(graph.writes.get(qn, ()))
    return out


def _reachable(
    graph: _FlowGraph,
    source_qn: str,
    sink_qn: str,
    project: str,
    projects: tuple[str, ...],
) -> set[str]:
    start = _Step(source_qn, project)
    seen = {start}
    queue = deque([start])
    while queue:
        current = queue.popleft()
        for state in _successors(graph, current, projects, source_qn, sink_qn):
            if state not in seen:
                seen.add(state)
                queue.append(state)
    return {step.qn for step in seen}


def _load_project(
    graph: _FlowGraph,
    fetch_all: QueryFn,
    project: str,
    projects: tuple[str, ...],
    every_write: bool,
) -> None:
    params = {
        cs.KEY_PROJECT_PREFIX: f"{project}{cs.SEPARATOR_DOT}",
        cs.KEY_PROJECT_NAME: project,
    }
    for query in (CYPHER_FLOW_EDGES, CYPHER_FLOW_WRITE_EDGES):
        _add_edges(graph, fetch_all(query, params), project, projects, every_write)


def _sent(row: ResultRow, target: str) -> tuple[bool, str]:
    """Whether the row's value is in a request body, and the request's verb."""
    # A function can post a literal. A resource value can continue only
    # when its own flow (not just the surrounding call) carries the body.
    method = row.get(cs.KEY_HTTP_METHOD)
    if row.get(cs.KEY_SENDS_BODY) is True and isinstance(method, str):
        return True, method
    via = row.get(cs.KEY_VIA)
    if isinstance(via, str) and via.startswith(cs.HTTP_BODY_VIA_PREFIX):
        return True, via.removeprefix(cs.HTTP_BODY_VIA_PREFIX)
    if row.get(cs.KEY_KIND) == cs.FLOW_KIND_REQUEST and target.startswith(
        _NETWORK_QN_PREFIX
    ):
        # A value sent on beside the body still goes with one verb.
        return False, method if isinstance(method, str) else _UNNAMED_VERB
    return False, ""


def _slot(row: ResultRow, target: str) -> str:
    """The argument of a task the row's value is sent in."""
    via = row.get(cs.KEY_VIA)
    if not isinstance(via, str) or not target.startswith(TOPIC_PREFIX):
        return ""
    if message := message_via(via):
        return message.sends
    return via if via.startswith(_SLOTS) else ""


def _add_write(graph: _FlowGraph, row: ResultRow, source: str, step: _Step) -> None:
    graph.writes.setdefault(source, []).append(step)
    if row.get(cs.KEY_KIND) == cs.FLOW_KIND_REQUEST:
        graph.request_sinks.setdefault(source, []).append(step)


def _add_edges(
    graph: _FlowGraph,
    rows: list[ResultRow],
    project: str,
    projects: tuple[str, ...],
    every_write: bool,
) -> None:
    # Only the resource links `project` owns exactly: a resource-to-resource
    # flow whose scope is in it, and, for a question with a resource end, a
    # write of a function in it. A function's link to a resource is a write,
    # whichever query read it. A question between two functions takes every
    # row the prefix read returns, code edge or write, as main took them.
    for row in rows:
        source, target = row.get("source"), row.get("target")
        if not isinstance(source, str) or not isinstance(target, str):
            continue
        scope = row.get("scope")
        sent = (*_sent(row, target), _slot(row, target))
        if isinstance(scope, str):
            # A message's way through its handler is one of the deliveries.
            if _project_of(scope, projects) == project and not (
                source.startswith(TOPIC_PREFIX) and message_via(row.get(cs.KEY_VIA))
            ):
                graph.owned.setdefault((project, source), []).append(
                    _Step(target, project, *sent)
                )
        elif not _is_resource(target) or _is_resource(source):
            graph.shared.setdefault(source, []).append(target)
        elif every_write or _project_of(source, projects) == project:
            _add_write(
                graph, row, source, _Step(target, _project_of(source, projects), *sent)
            )


def _bfs_path(
    graph: _FlowGraph,
    source_qn: str,
    sink_qn: str,
    project: str,
    projects: tuple[str, ...],
) -> list[_Step] | None:
    # The sink test precedes the seen check so a path is always at least one
    # real edge: equal source and sink report FOUND only through a genuine
    # cycle, never by name equality alone.
    start = _Step(source_qn, project)
    parent: dict[_Step, _Step] = {}
    queue = deque([start])
    seen = {start}
    while queue:
        current = queue.popleft()
        for state in _successors(graph, current, projects, source_qn, sink_qn):
            if state.qn == sink_qn:
                chain = [current]
                while chain[-1] != start:
                    chain.append(parent[chain[-1]])
                chain.reverse()
                return [*chain, state]
            if state in seen:
                continue
            parent[state] = current
            seen.add(state)
            queue.append(state)
    return None
