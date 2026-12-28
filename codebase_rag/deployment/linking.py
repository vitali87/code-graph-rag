"""Resolve services after all nodes have reached the store, in either index order."""

from __future__ import annotations

import os
import posixpath
from collections import defaultdict
from itertools import combinations
from typing import NamedTuple

from .. import constants as cs
from .. import cypher_queries as cq
from ..capture import CaptureSelection
from ..graph_query import capture_gap
from ..parsers.endpoints import link_endpoints
from ..services import QueryingIngestorProtocol
from .facts import Source
from .hosts import refine
from .inventory import Inventory, Unit

_N = cs.NodeLabel
_R = cs.RelationshipType
_QN = cs.KEY_QUALIFIED_NAME
_BUILDS = """
MATCH (s:Service)-[e:BUILDS]->(p:Project)
RETURN s.qualified_name AS service,p.name AS project,e.via AS via
"""
_DELETE_BUILDS = """
MATCH (s:Service)-[e:BUILDS]->(p:Project)
WHERE p.name = $project AND s.qualified_name IN $qns DELETE e
"""
_DEFINES = """
MATCH (k:ConfigKey)-[e:DEFINES_ENV]->(r:Resource)
RETURN k.qualified_name AS key,r.qualified_name AS resource,e.project AS project
"""
_DELETE_DEFINES = """
MATCH (k:ConfigKey)-[e:DEFINES_ENV]->(:Resource)
WHERE e.project = $project AND k.qualified_name IN $qns DELETE e
"""
_DELETE_PEERS = """
MATCH (a:Table)-[e:SAME_TABLE]->(:Table)
WHERE e.via = 'deployment' AND a.qualified_name IN $qns DELETE e
"""
_TABLES = """
MATCH (t:Table) WHERE t.project IN $projects
RETURN t.project AS project,t.schema AS schema,t.name AS name,t.qualified_name AS qn
"""
_PEERS = """
MATCH (a:Table)-[e:SAME_TABLE]->(b:Table)
RETURN a.qualified_name AS a,b.qualified_name AS b,e.via AS via
"""
type Pair = tuple[str, str]


class Build(NamedTuple):
    service: str
    project: str
    via: str


class Defines(NamedTuple):
    key: str
    resource: str
    project: str


class Links(NamedTuple):
    """The links a refresh is about to replace, read before anything else.

    Another checkout's sync can publish services meanwhile. Only links that
    were there at this point are removed, so the ones it adds stay.
    """

    builds: set[Build]
    defines: set[Defines]
    peers: dict[Pair, str]


def _links(graph: QueryingIngestorProtocol) -> Links:
    return Links(
        {
            Build(str(r["service"]), str(r["project"]), str(r["via"]))
            for r in graph.fetch_all(_BUILDS)
        },
        {
            Defines(str(r["key"]), str(r["resource"]), str(r["project"]))
            for r in graph.fetch_all(_DEFINES)
        },
        {
            (str(r["a"]), str(r["b"])): str(r.get("via") or "")
            for r in graph.fetch_all(_PEERS)
        },
    )


class _Selection:
    """Which relationships each project's index holds. The one being synced
    says so itself, the others recorded it."""

    def __init__(
        self,
        graph: QueryingIngestorProtocol,
        project: str,
        capture: CaptureSelection | None,
    ) -> None:
        self.graph = graph
        self.found: dict[tuple[str, cs.RelationshipType], bool] = {}
        self.project = project
        self.capture = capture

    def allows(self, project: str, rel: cs.RelationshipType) -> bool:
        if self.capture is not None and project == self.project:
            return self.capture.rel_enabled(rel)
        key = project, rel
        if key not in self.found:
            gap = capture_gap(self.graph.fetch_all, project, frozenset({rel}))
            self.found[key] = gap is None
        return self.found[key]


def active(graph: QueryingIngestorProtocol) -> bool:
    return any(
        row.get(cs.KEY_QUALIFIED_NAME)
        for row in graph.fetch_all(cq.CYPHER_DEPLOYMENT_PRESENT)
    )


def _dockerfiles(inventory: Inventory) -> dict[str, str]:
    """The project whose Dockerfile lies in each folder, the first of several."""
    found: dict[str, str] = {}
    for (project, env), source in inventory.environments.items():
        if source == Source.DOCKERFILE and (root := inventory.roots.get(project)):
            directory = posixpath.dirname(env.partition(":")[2])
            found.setdefault(os.path.normpath(os.path.join(root, directory)), project)
    return found


def _target(
    inventory: Inventory, service: Unit, dockerfiles: dict[str, str]
) -> tuple[str, str] | None:
    """A build context is a path in the manifest's checkout, never opened."""
    owner = inventory.roots.get(service.project)
    context = ""
    if owner and service.context:
        context = os.path.normpath(os.path.join(owner, service.context))
        matches = [p for p, root in inventory.roots.items() if root == context]
        if len(matches) == 1:
            return matches[0], "context"
        if service.context == "." and service.project in matches:
            return service.project, "context"
    if project := inventory.image_project(service.image):
        return project, "image"
    if context and (project := dockerfiles.get(context)):
        return project, "dockerfile"
    if owner and context.startswith(owner + os.sep):
        return service.project, "context"
    return None


def _build_services(
    graph: QueryingIngestorProtocol,
    inventory: Inventory,
    selection: _Selection,
    present: set[Build],
) -> None:
    inventory.builds.clear()
    dockerfiles = _dockerfiles(inventory)
    wanted: set[Build] = set()
    for service in inventory.units.values():
        if target := _target(inventory, service, dockerfiles):
            project, via = target
            inventory.builds[service.qn] = project
            if selection.allows(service.project, _R.BUILDS):
                wanted.add(Build(service.qn, project, via))
    stale: dict[str, set[str]] = defaultdict(set)
    for service_qn, project, _ in present - wanted:
        stale[project].add(service_qn)
    for project, services in sorted(stale.items()):
        graph.execute_write(
            _DELETE_BUILDS, {cs.KEY_PROJECT: project, cs.KEY_QNS: sorted(services)}
        )
    for service_qn, project, via in sorted(wanted - present):
        graph.ensure_relationship_batch(
            (_N.SERVICE, _QN, service_qn),
            _R.BUILDS,
            (_N.PROJECT, cs.KEY_NAME, project),
            {"via": via},
        )


def _define(
    graph: QueryingIngestorProtocol,
    inventory: Inventory,
    selection: _Selection,
    present: set[Defines],
) -> dict[str, set[str]]:
    """Link each declaration to the variable it sets in the code that reads
    it, and return the projects each database address reaches."""
    databases: dict[str, set[str]] = defaultdict(set)
    wanted: set[Defines] = set()
    for binding in inventory.bindings():
        if binding.service in inventory.builds and binding.variable == "DATABASE_URL":
            databases[binding.key].add(binding.project)
        if not selection.allows(inventory.keys[binding.key].project, _R.DEFINES_ENV):
            continue
        # A variable is one resource, whoever reads it.
        reader = next(
            inventory.uses(binding.project, binding.variable, binding.service), None
        )
        if reader:
            wanted.add(Defines(binding.key, reader.resource, binding.project))
    stale: dict[str, set[str]] = defaultdict(set)
    for key, _, project in present - wanted:
        stale[project].add(key)
    for project, keys in sorted(stale.items()):
        graph.execute_write(
            _DELETE_DEFINES, {cs.KEY_PROJECT: project, cs.KEY_QNS: sorted(keys)}
        )
    for link in sorted(wanted):
        if link in present and link.key not in stale.get(link.project, ()):
            continue
        graph.ensure_relationship_batch(
            (_N.CONFIG_KEY, _QN, link.key),
            _R.DEFINES_ENV,
            (_N.RESOURCE, _QN, link.resource),
            {cs.KEY_PROJECT: link.project},
        )
    return databases


def _shared_tables(
    graph: QueryingIngestorProtocol, groups: list[set[str]]
) -> set[Pair]:
    tables: dict[str, dict[tuple[str, str], str]] = defaultdict(dict)
    projects = sorted({p for group in groups for p in group})
    if projects:
        for row in graph.fetch_all(_TABLES, {"projects": projects}):
            tables[str(row["project"])][str(row["schema"]), str(row["name"])] = str(
                row["qn"]
            )
    return {
        (min(tables[a][key], tables[b][key]), max(tables[a][key], tables[b][key]))
        for group in groups
        for a, b in combinations(sorted(group), 2)
        for key in tables[a].keys() & tables[b].keys()
    }


def _tables(
    graph: QueryingIngestorProtocol,
    groups: dict[str, set[str]],
    selection: _Selection,
    present: dict[Pair, str],
) -> None:
    allowed = [
        {p for p in group if selection.allows(p, _R.SAME_TABLE)}
        for group in groups.values()
    ]
    wanted = _shared_tables(graph, [group for group in allowed if len(group) > 1])
    held = {pair for pair, via in present.items() if via == "deployment"}
    stale = {left for left, _ in held - wanted}
    if stale:
        graph.execute_write(_DELETE_PEERS, {cs.KEY_QNS: sorted(stale)})
    for left, right in sorted(wanted):
        if (left, right) in present and not ((left, right) in held and left in stale):
            continue
        graph.ensure_relationship_batch(
            (_N.TABLE, _QN, left),
            _R.SAME_TABLE,
            (_N.TABLE, _QN, right),
            {"via": "deployment"},
        )


def refresh(
    graph: QueryingIngestorProtocol,
    project: str = "",
    capture: CaptureSelection | None = None,
) -> None:
    """Bring the links between projects up to date after `project` was synced
    with `capture`, or after one was deleted."""
    links = _links(graph)
    inventory = Inventory(graph.fetch_all)
    selection = _Selection(graph, project, capture)
    _build_services(graph, inventory, selection, links.builds)
    databases = _define(graph, inventory, selection, links.defines)
    _tables(graph, databases, selection, links.peers)
    graph.flush_all()
    if capture is None:
        link_endpoints(graph)
        graph.flush_all()
    elif not capture.rel_enabled(_R.RESOLVES_TO):
        return
    refine(graph, inventory)
