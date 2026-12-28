"""Count sites and follow only statically identified broker destinations."""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from collections.abc import Iterator
from typing import NamedTuple, TypedDict

from loguru import logger

from .. import constants as cs
from ..graph_query import QueryFn, capture_gap
from ..parsers.io_access.constants import DYNAMIC_TARGET
from .constants import ASYNC_HOP, TOPIC_PREFIX
from .facts import CONSUME, PUBLISH

_SITES = """
MATCH (f)-[s:PUBLISHES_TO|CONSUMES_FROM]->(r:Resource {kind:'TOPIC'})
RETURN r.name AS topic,type(s) AS role,s.project AS project,
       f.qualified_name AS caller,labels(f)[0] AS label,f.path AS file,
       s.path AS path,s.line AS line,s.col AS col
"""
_BINDINGS = """
MATCH (r:Resource {kind:'TOPIC'})-[:RESOLVES_TO]->(s:Resource {kind:'TOPIC'})
RETURN r.name AS receiver,s.name AS source
"""
_CALLS = """
MATCH (a)-[:CALLS]->(b)
WHERE a.qualified_name STARTS WITH $project_prefix AND b.qualified_name STARTS WITH $project_prefix
RETURN DISTINCT a.qualified_name AS caller,b.qualified_name AS callee
"""
# Each send of a topic meets each of its subscriptions, so a report grows with
# the product of the two.
MAX_DELIVERIES = 10_000
_TOO_MANY = "More than {limit} deliveries. The rest is left out of this report."
MATCHED = "matched"
DYNAMIC = "dynamic"
NO_PUBLISHERS = "no publishers indexed"
NO_CONSUMERS = "no consumers indexed"
_UNKNOWN = "No topic named {topic!r} for project {project!r}."
_AMBIGUOUS = "Multiple brokers use {topic!r}. Choose one of {names}."
_NO_CAPTURE = (
    "Project {project!r} lacks messaging capture. Re-index with --capture +io."
)


class TopicError(ValueError):
    pass


class Entry(NamedTuple):
    project: str
    caller: str
    topic: str
    path: str
    line: int
    col: int
    label: str
    file: str


class TopicRow(TypedDict):
    topic: str
    qualified_name: str
    broker: str
    name: str
    publishers: dict[str, int]
    consumers: dict[str, int]
    status: str


class SiteRow(TypedDict):
    project: str
    caller: str
    topic: str
    path: str
    line: int
    col: int


class Hop(TypedDict):
    via: str
    depth: int
    project: str
    publisher: str
    path: str
    line: int
    col: int
    topic: str
    subscription: str
    consumer: str
    consumer_project: str
    consumer_path: str
    consumer_line: int
    consumer_col: int


class Handler(NamedTuple):
    """A function that takes a topic's messages, once for each subscription
    or queue it takes them from."""

    caller: str
    project: str
    topic: str


def dynamic(identity: str) -> bool:
    return identity.partition("::")[2] == DYNAMIC_TARGET


class Topics:
    def __init__(self, fetch: QueryFn, allowed: frozenset[str] | None = None) -> None:
        self.fetch = fetch
        self.publishers: dict[str, set[Entry]] = defaultdict(set)
        self.consumers: dict[str, set[Entry]] = defaultdict(set)
        self.projects: dict[str, set[str]] = defaultdict(set)
        self.receivers: dict[str, set[str]] = defaultdict(set)
        self.sources: dict[str, set[str]] = defaultdict(set)
        self._sorted: dict[tuple[cs.RelationshipType, str], list[Entry]] = {}
        self._handlers: dict[str, list[Handler]] = {}
        self._totals: dict[tuple[cs.RelationshipType, str], Counter[str]] = {}
        self._load(allowed)

    def _load(self, allowed: frozenset[str] | None) -> None:
        for row in self.fetch(_SITES, None):
            project = str(row["project"])
            if allowed is not None and project not in allowed:
                continue
            name = str(row["topic"])
            entry = Entry(
                project,
                str(row["caller"]),
                name,
                str(row["path"]),
                int(str(row["line"])),
                int(str(row["col"])),
                str(row["label"]),
                str(row["file"] or ""),
            )
            group = self.publishers if row["role"] == PUBLISH else self.consumers
            group[name].add(entry)
            self.projects[project].add(name)
        if self.projects:
            for row in self.fetch(_BINDINGS, None):
                source, receiver = str(row["source"]), str(row["receiver"])
                if (
                    source in self.publishers
                    and receiver in self.consumers
                    and not dynamic(source)
                    and not dynamic(receiver)
                ):
                    self.receivers[source].add(receiver)
                    self.sources[receiver].add(source)

    def _counts(self, topic: str, role: cs.RelationshipType) -> dict[str, int]:
        """How many sites of the topic, or of one linked to it, each project
        has."""
        sites, linked = self._side(role)
        counts: Counter[str] = Counter()
        for name in (topic, *linked.get(topic, ())):
            counts.update(self._projects(name, sites))
        return dict(sorted(counts.items()))

    def related(self, project: str) -> set[str]:
        names = {project}
        for topic in self.projects.get(project, ()):
            if not dynamic(topic):
                names.update(self._counts(topic, CONSUME))
                names.update(self._counts(topic, PUBLISH))
        return names

    def require_capture(self, project: str) -> None:
        if capture_gap(self.fetch, project, frozenset((PUBLISH, CONSUME))):
            raise TopicError(_NO_CAPTURE.format(project=project))

    def identity(self, project: str, topic: str) -> str:
        key = topic.removeprefix(TOPIC_PREFIX)
        visible = self.projects.get(project, set())
        if key in visible:
            return key
        matches = sorted(name for name in visible if name.partition("::")[2] == key)
        if not matches:
            raise TopicError(_UNKNOWN.format(topic=topic, project=project))
        if len(matches) > 1:
            raise TopicError(_AMBIGUOUS.format(topic=topic, names=", ".join(matches)))
        return matches[0]

    def _side(
        self, role: cs.RelationshipType
    ) -> tuple[dict[str, set[Entry]], dict[str, set[str]]]:
        """The sites of one role by topic, and the topics linked to each."""
        if role == CONSUME:
            return self.consumers, self.receivers
        return self.publishers, self.sources

    def _projects(self, topic: str, sites: dict[str, set[Entry]]) -> Counter[str]:
        """The sites each project has at the topic itself."""
        key = CONSUME if sites is self.consumers else PUBLISH, topic
        if key not in self._totals:
            self._totals[key] = Counter(s.project for s in sites.get(topic, ()))
        return self._totals[key]

    def reads(self, topic: str) -> list[Entry]:
        return self._at(topic, CONSUME)

    def writes(self, topic: str) -> list[Entry]:
        return self._at(topic, PUBLISH)

    def _at(self, topic: str, role: cs.RelationshipType) -> list[Entry]:
        """The sites of a topic and of those linked to it, in order."""
        if (role, topic) not in self._sorted:
            sites, linked = self._side(role)
            names = (topic, *linked.get(topic, ()))
            self._sorted[role, topic] = sorted(
                site for name in names for site in sites.get(name, ())
            )
        return self._sorted[role, topic]

    def handlers(self, topic: str) -> list[Handler]:
        """The functions a message sent to the topic reaches."""
        if topic not in self._handlers:
            self._handlers[topic] = sorted(
                {
                    Handler(site.caller, site.project, site.topic)
                    for site in self.reads(topic)
                }
            )
        return self._handlers[topic]

    def sites(
        self, project: str, topic: str, role: cs.RelationshipType
    ) -> list[SiteRow]:
        identity = self.identity(project, topic)
        return [
            SiteRow(
                project=s.project,
                caller=s.caller,
                topic=s.topic,
                path=s.path,
                line=s.line,
                col=s.col,
            )
            for s in self._at(identity, role)
            if not dynamic(identity) or s.project == project
        ]

    def _status(self, project: str, topic: str) -> TopicRow:
        broker, _, name = topic.partition("::")
        writers = self._counts(topic, PUBLISH)
        readers = self._counts(topic, CONSUME)
        status = MATCHED
        if dynamic(topic):
            # Another project's unknown topic may be any other one.
            status = DYNAMIC
            readers = {project: readers[project]} if project in readers else {}
            writers = {project: writers[project]} if project in writers else {}
        elif not writers:
            status = NO_PUBLISHERS
        elif not readers:
            status = NO_CONSUMERS
        return TopicRow(
            topic=topic,
            qualified_name=TOPIC_PREFIX + topic,
            broker=broker,
            name=name,
            publishers=writers,
            consumers=readers,
            status=status,
        )

    def rows(self, project: str, *, dead: bool = False) -> list[TopicRow]:
        topics = sorted(self.projects.get(project, ()))
        rows = [self._status(project, topic) for topic in topics]
        if dead:
            return [
                row for row in rows if row["status"] in (NO_PUBLISHERS, NO_CONSUMERS)
            ]
        return rows

    def deliveries(self) -> Iterator[tuple[str, set[Entry], list[Entry]]]:
        """Each topic with the sites that send to it and those that take from
        it, for a caller that does not need every pair of them."""
        for topic, senders in self.publishers.items():
            if not dynamic(topic) and (readers := self.reads(topic)):
                yield topic, senders, readers

    def calls(self, project: str) -> dict[str, set[str]]:
        calls: dict[str, set[str]] = defaultdict(set)
        for edge in self.fetch(_CALLS, {cs.KEY_PROJECT_PREFIX: project + "."}):
            calls[str(edge["caller"])].add(str(edge["callee"]))
        return calls

    def roots(self, project: str) -> dict[str, bool]:
        result: dict[str, bool] = {}
        for topic in self.projects.get(project, ()):
            live = not dynamic(topic) and bool(self._counts(topic, PUBLISH))
            for entry in self.consumers.get(topic, ()):
                if entry.project == project:
                    result[entry.caller] = live or result.get(entry.caller, False)
        return result

    def impact(self, project: str, topic: str) -> list[Hop]:
        """Each delivery costs one hop. Local calls continue at the same depth."""
        initial = self.identity(project, topic)
        return [] if dynamic(initial) else _Impact(self).follow(initial)


def _hop(writer: Entry, reader: Entry, depth: int) -> Hop:
    return Hop(
        via=ASYNC_HOP,
        depth=depth,
        project=writer.project,
        publisher=writer.caller,
        path=writer.path,
        line=writer.line,
        col=writer.col,
        topic=writer.topic,
        subscription=reader.topic,
        consumer=reader.caller,
        consumer_project=reader.project,
        consumer_path=reader.path,
        consumer_line=reader.line,
        consumer_col=reader.col,
    )


class _Impact:
    """Follow a topic's messages through the handlers that send others on."""

    def __init__(self, topics: Topics) -> None:
        self.topics = topics
        self.published: dict[tuple[str, str], list[Entry]] = defaultdict(list)
        for name, sites in topics.publishers.items():
            if not dynamic(name):
                for site in sites:
                    self.published[site.project, site.caller].append(site)
        self.calls: dict[str, dict[str, set[str]]] = {}
        self.walked: set[tuple[str, str]] = set()
        self.queued: set[Entry] = set()
        self.pending: deque[tuple[Entry, int]] = deque()

    def _queue(self, sites: list[Entry], depth: int) -> None:
        for site in sites:
            if site not in self.queued:
                self.queued.add(site)
                self.pending.append((site, depth))

    def _walk(self, handler: Handler, depth: int) -> None:
        """Queue what the handler, or a function it calls, sends."""
        owner = handler.project
        if owner not in self.calls:
            self.calls[owner] = self.topics.calls(owner)
        local = [handler.caller]
        while local:
            current = local.pop()
            if (owner, current) not in self.walked:
                self.walked.add((owner, current))
                self._queue(sorted(self.published.get((owner, current), ())), depth)
                local.extend(sorted(self.calls[owner].get(current, ())))

    def follow(self, topic: str) -> list[Hop]:
        self._queue(self.topics.writes(topic), 1)
        result: list[Hop] = []
        entered: set[str] = set()
        while self.pending:
            writer, depth = self.pending.popleft()
            for reader in self.topics.reads(writer.topic):
                if len(result) == MAX_DELIVERIES:
                    logger.warning(_TOO_MANY.format(limit=MAX_DELIVERIES))
                    return result
                result.append(_hop(writer, reader, depth))
            if writer.topic not in entered:
                entered.add(writer.topic)
                for handler in self.topics.handlers(writer.topic):
                    self._walk(handler, depth + 1)
        return result
