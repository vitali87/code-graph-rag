"""Count sites and follow only statically identified broker destinations."""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from collections.abc import Iterable, Iterator
from typing import NamedTuple, TypedDict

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
    topic: str
    subscription: str
    consumer: str
    consumer_project: str


def dynamic(identity: str) -> bool:
    return identity.partition("::")[2] == DYNAMIC_TARGET


def _counts(group: Iterable[Entry]) -> dict[str, int]:
    return dict(sorted(Counter(site.project for site in group).items()))


class Topics:
    def __init__(self, fetch: QueryFn, allowed: frozenset[str] | None = None) -> None:
        self.fetch = fetch
        self.publishers: dict[str, set[Entry]] = defaultdict(set)
        self.consumers: dict[str, set[Entry]] = defaultdict(set)
        self.projects: dict[str, set[str]] = defaultdict(set)
        self.receivers: dict[str, set[str]] = defaultdict(set)
        self.sources: dict[str, set[str]] = defaultdict(set)
        for row in fetch(_SITES, None):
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
            for row in fetch(_BINDINGS, None):
                source, receiver = str(row["source"]), str(row["receiver"])
                if (
                    source in self.publishers
                    and receiver in self.consumers
                    and not dynamic(source)
                    and not dynamic(receiver)
                ):
                    self.receivers[source].add(receiver)
                    self.sources[receiver].add(source)

    def related(self, project: str) -> set[str]:
        names = {project}
        for topic in self.projects.get(project, ()):
            if not dynamic(topic):
                names.update(s.project for s in self.reads(topic))
                names.update(s.project for s in self.writes(topic))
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

    def reads(self, topic: str) -> Iterator[Entry]:
        yield from self.consumers.get(topic, ())
        for receiver in self.receivers.get(topic, ()):
            yield from self.consumers[receiver]

    def writes(self, topic: str) -> Iterator[Entry]:
        yield from self.publishers.get(topic, ())
        for source in self.sources.get(topic, ()):
            yield from self.publishers[source]

    def sites(
        self, project: str, topic: str, role: cs.RelationshipType
    ) -> list[SiteRow]:
        identity = self.identity(project, topic)
        sites = self.reads(identity) if role == CONSUME else self.writes(identity)
        return [
            SiteRow(
                project=s.project,
                caller=s.caller,
                topic=s.topic,
                path=s.path,
                line=s.line,
                col=s.col,
            )
            for s in sorted(sites)
            if not dynamic(identity) or s.project == project
        ]

    def rows(self, project: str, *, dead: bool = False) -> list[TopicRow]:
        result = []
        for topic in sorted(self.projects.get(project, ())):
            broker, _, name = topic.partition("::")
            writers = _counts(self.writes(topic))
            readers = _counts(self.reads(topic))
            if dynamic(topic):
                if dead:
                    continue
                readers = {project: readers[project]} if project in readers else {}
                writers = {project: writers[project]} if project in writers else {}
                status = "dynamic"
            elif not writers:
                status = NO_PUBLISHERS
            elif not readers:
                status = NO_CONSUMERS
            elif dead:
                continue
            else:
                status = "matched"
            result.append(
                TopicRow(
                    topic=topic,
                    qualified_name=TOPIC_PREFIX + topic,
                    broker=broker,
                    name=name,
                    publishers=writers,
                    consumers=readers,
                    status=status,
                )
            )
        return result

    def hops(self) -> Iterator[tuple[Entry, Entry]]:
        for topic, senders in self.publishers.items():
            if not dynamic(topic):
                for reader in self.reads(topic):
                    for writer in senders:
                        yield writer, reader

    def roots(self, project: str) -> dict[str, bool]:
        result: dict[str, bool] = {}
        for topic in self.projects.get(project, ()):
            live = not dynamic(topic) and any(self.writes(topic))
            for entry in self.consumers.get(topic, ()):
                if entry.project == project:
                    result[entry.caller] = live or result.get(entry.caller, False)
        return result

    def _calls(self, project: str) -> dict[str, set[str]]:
        calls: dict[str, set[str]] = defaultdict(set)
        for edge in self.fetch(_CALLS, {cs.KEY_PROJECT_PREFIX: project + "."}):
            calls[str(edge["caller"])].add(str(edge["callee"]))
        return calls

    def impact(self, project: str, topic: str) -> list[Hop]:
        """Each delivery costs one hop. Local calls continue at the same depth."""
        initial = self.identity(project, topic)
        if dynamic(initial):
            return []
        published: dict[tuple[str, str], set[Entry]] = defaultdict(set)
        for name, sites in self.publishers.items():
            if not dynamic(name):
                for site in sites:
                    published[site.project, site.caller].add(site)
        pending = deque((s, 1) for s in sorted(self.writes(initial)))
        seen: set[tuple[str, str]] = set()
        sent: set[tuple[str, str, str, str, str, str]] = set()
        calls: dict[str, dict[str, set[str]]] = {}
        result = []
        while pending:
            writer, depth = pending.popleft()
            for reader in sorted(self.reads(writer.topic)):
                pair = (
                    writer.project,
                    writer.caller,
                    writer.topic,
                    reader.topic,
                    reader.project,
                    reader.caller,
                )
                if pair in sent:
                    continue
                sent.add(pair)
                result.append(
                    Hop(
                        via=ASYNC_HOP,
                        depth=depth,
                        project=writer.project,
                        publisher=writer.caller,
                        topic=writer.topic,
                        subscription=reader.topic,
                        consumer=reader.caller,
                        consumer_project=reader.project,
                    )
                )
                owner = reader.project
                if owner not in calls:
                    calls[owner] = self._calls(owner)
                local = [reader.caller]
                while local:
                    current = local.pop()
                    if (owner, current) in seen:
                        continue
                    seen.add((owner, current))
                    for next_site in sorted(published.get((owner, current), ())):
                        pending.append((next_site, depth + 1))
                    local.extend(sorted(calls[owner].get(current, ())))
        return result
