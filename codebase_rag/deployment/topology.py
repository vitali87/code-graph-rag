"""Compare declared connectivity with resolved network calls."""

import json
from collections import defaultdict
from enum import StrEnum
from typing import NotRequired, TypedDict
from urllib.parse import urlparse

from ..messaging.constants import ASYNC_HOP
from ..messaging.queries import Topics
from ..utils.path_utils import _owning_project
from .facts import DYNAMIC, Source
from .reports import Reports, ServiceRow

_DECLARED = """
MATCH (a:Service)-[r:MAY_REACH]->(b:Service)
WHERE a.qualified_name IN $services AND b.qualified_name IN $services
RETURN a.qualified_name AS caller,b.qualified_name AS target,r.via AS via
"""
_OBSERVED = """
MATCH (f)-[:READS_FROM|WRITES_TO]->(n:Resource {kind:'NETWORK'})-[:RESOLVES_TO]->(e:Resource {kind:'ENDPOINT'})
RETURN DISTINCT f.qualified_name AS caller, f.path AS path,n.name AS url,e.project AS target
"""
type Pair = tuple[str, str]


class Status(StrEnum):
    BOTH = "both"
    OBSERVED = "observed_only"
    DECLARED = "declared_only"


class Connection(TypedDict):
    caller: str
    target: str
    status: Status
    via: str
    topics: NotRequired[list[str]]
    callers: list[str]


class Topology(TypedDict):
    services: list[ServiceRow]
    edges: list[Connection]
    dynamic_keys: int


class _Calls:
    """Which calls and messages in the code go from one service to another."""

    def __init__(self, report: Reports) -> None:
        self.index = report.index
        self.visible = report.neighbors
        self.projects: dict[str, list[str]] = defaultdict(list)
        for service, project in self.index.builds.items():
            if service in self.visible:
                self.projects[project].append(service)
        self.observed: dict[Pair, set[str]] = defaultdict(set)
        # Keep broker traffic separate. A shared topic can connect services
        # without a declared direct network path between them.
        self.topics: dict[Pair, set[str]] = defaultdict(set)
        self.writers: dict[Pair, set[str]] = defaultdict(set)

    def _sources(self, project: str, path: str) -> list[str]:
        return [
            qn for qn in self.projects.get(project, []) if self.index.contains(qn, path)
        ]

    def _reachable(self, source: str, target: str) -> bool:
        caller, other = self.visible[source], self.visible[target]
        return (
            target != source
            and caller.project == other.project
            and (
                caller.environment == other.environment
                or caller.source == other.source == Source.K8S
            )
        )

    def _target(self, source: str, host: str, targets: list[str]) -> str:
        """The one service a URL in `source` reaches, or nothing.

        A name without a dot is looked up in the caller's own namespace, so
        the `api` of another one is not a second candidate.
        """
        found = [qn for qn in targets if self._reachable(source, qn)]
        environment = self.visible[source].environment
        near = [qn for qn in found if self.visible[qn].environment == environment]
        if near and "." not in host:
            found = near
        return found[0] if len(found) == 1 else ""

    def add_requests(self) -> None:
        for row in self.index.fetch(_OBSERVED, None):
            caller = str(row["caller"])
            project = _owning_project(caller, self.index.roots)
            if not project:
                continue
            host = (urlparse(str(row["url"])).hostname or "").rstrip(".")
            targets = self.projects.get(str(row["target"]), [])
            named = [qn for qn in targets if host and host in self.visible[qn].hosts]
            for source in self._sources(project, str(row["path"] or "")):
                if target := self._target(source, host, named or targets):
                    self.observed[source, target].add(caller)

    def add_messages(self) -> None:
        for writer, reader in Topics(self.index.fetch, frozenset(self.projects)).hops():
            readers = self._sources(reader.project, reader.file)
            for source in self._sources(writer.project, writer.file):
                unit = self.visible[source]
                targets = [
                    qn
                    for qn in readers
                    if qn != source
                    and self.visible[qn].project == unit.project
                    and self.visible[qn].environment == unit.environment
                ]
                if len(targets) == 1:
                    self.topics[source, targets[0]].add(writer.topic)
                    self.writers[source, targets[0]].add(writer.caller)


def _status(pair: Pair, declared: dict[Pair, str], calls: _Calls) -> Status:
    if pair not in declared:
        return Status.OBSERVED
    return Status.BOTH if pair in calls.observed else Status.DECLARED


def topology(report: Reports) -> Topology:
    index = report.index
    declared: dict[Pair, str] = {}
    if report.neighbors:
        for row in index.fetch(_DECLARED, {"services": sorted(report.neighbors)}):
            declared[str(row["caller"]), str(row["target"])] = str(row["via"])
    calls = _Calls(report)
    calls.add_requests()
    calls.add_messages()
    edges = [
        Connection(
            caller=pair[0],
            target=pair[1],
            status=_status(pair, declared, calls),
            via=declared.get(pair, ""),
            callers=sorted(calls.observed.get(pair, set())),
        )
        for pair in sorted(declared.keys() | calls.observed.keys())
    ] + [
        Connection(
            caller=pair[0],
            target=pair[1],
            status=Status.OBSERVED,
            via=ASYNC_HOP,
            callers=sorted(calls.writers[pair]),
            topics=sorted(calls.topics[pair]),
        )
        for pair in sorted(calls.topics)
    ]
    edges = [e for e in edges if {e["caller"], e["target"]} & report.units.keys()]
    included = set(report.units)
    for edge in edges:
        included.update((edge["caller"], edge["target"]))
    return Topology(
        services=[report.service_row(qn) for qn in sorted(included)],
        edges=edges,
        dynamic_keys=sum(k.key == DYNAMIC for k in report.keys.values()),
    )


def dot(result: Topology) -> str:
    lines = ["digraph services {"]
    for node in result["services"]:
        title = f"{node['name']} ({node['environment']})"
        lines.append(
            f"  {json.dumps(node['qualified_name'])} [label={json.dumps(title)}];"
        )
    for edge in result["edges"]:
        source, target = json.dumps(edge["caller"]), json.dumps(edge["target"])
        label = (
            ASYNC_HOP + " " + ", ".join(edge["topics"])
            if "topics" in edge
            else edge["status"]
        )
        lines.append(f"  {source} -> {target} [label={json.dumps(label)}];")
    return "\n".join([*lines, "}"])
