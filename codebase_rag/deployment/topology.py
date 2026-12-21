"""Compare declared connectivity with resolved network calls."""

import json
from collections import defaultdict
from enum import StrEnum
from typing import NotRequired, TypedDict
from urllib.parse import urlparse

from ..messaging.constants import ASYNC_HOP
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


def topology(report: Reports) -> Topology:
    from ..messaging.queries import Topics

    index = report.index
    visible = report.neighbors
    projects: dict[str, list[str]] = defaultdict(list)
    for service, project in index.builds.items():
        if service in visible:
            projects[project].append(service)
    declared: dict[Pair, str] = {}
    if visible:
        for row in index.fetch(_DECLARED, {"services": sorted(visible)}):
            declared[str(row["caller"]), str(row["target"])] = str(row["via"])
    observed: dict[Pair, set[str]] = defaultdict(set)
    for row in index.fetch(_OBSERVED, None):
        caller = str(row["caller"])
        project = _owning_project(caller, index.roots)
        if not project:
            continue
        host = (urlparse(str(row["url"])).hostname or "").rstrip(".")
        targets = projects.get(str(row["target"]), [])
        named = [qn for qn in targets if host and host in visible[qn].hosts]
        for source in projects.get(project, []):
            unit = visible[source]
            if not index.contains(source, str(row["path"] or "")):
                continue
            compatible = [
                qn
                for qn in (named or targets)
                if qn != source
                and unit.project == visible[qn].project
                and (
                    unit.environment == visible[qn].environment
                    or (unit.source == Source.K8S and visible[qn].source == Source.K8S)
                )
            ]
            if len(compatible) == 1:
                observed[source, compatible[0]].add(caller)
    # Keep broker traffic separate. A shared topic can connect services
    # without a declared direct network path between them.
    async_links: dict[Pair, set[str]] = defaultdict(set)
    async_callers: dict[Pair, set[str]] = defaultdict(set)
    for writer, reader in Topics(index.fetch, frozenset(projects)).hops():
        for source in projects.get(writer.project, []):
            if not index.contains(source, writer.file):
                continue
            targets = [
                target
                for target in projects.get(reader.project, [])
                if target != source
                and index.contains(target, reader.file)
                and visible[target].project == visible[source].project
                and visible[target].environment == visible[source].environment
            ]
            if len(targets) == 1:
                pair = (source, targets[0])
                async_links[pair].add(writer.topic)
                async_callers[pair].add(writer.caller)
    included = set(report.units)
    edges: list[Connection] = []
    for pair in sorted(declared.keys() | observed.keys()):
        if not (set(pair) & report.units.keys()):
            continue
        included.update(pair)
        if pair not in declared:
            status = Status.OBSERVED
        elif pair not in observed:
            status = Status.DECLARED
        else:
            status = Status.BOTH
        edges.append(
            Connection(
                caller=pair[0],
                target=pair[1],
                status=status,
                via=declared.get(pair, ""),
                callers=sorted(observed.get(pair, set())),
            )
        )
    for pair in sorted(async_links):
        if not set(pair) & report.units.keys():
            continue
        included.update(pair)
        edges.append(
            Connection(
                caller=pair[0],
                target=pair[1],
                status=Status.OBSERVED,
                via=ASYNC_HOP,
                callers=sorted(async_callers[pair]),
                topics=sorted(async_links[pair]),
            )
        )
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
