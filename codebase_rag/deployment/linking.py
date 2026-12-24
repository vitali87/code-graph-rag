"""Resolve services after all nodes have reached the store, in either index order."""

from __future__ import annotations

import os
import posixpath
from collections import defaultdict
from itertools import combinations

from .. import constants as cs
from .. import cypher_queries as cq
from ..parsers.endpoints import _project_stem, link_endpoints
from ..services import QueryingIngestorProtocol
from .facts import Source
from .hosts import refine
from .inventory import Inventory, Unit

_N = cs.NodeLabel
_R = cs.RelationshipType
_QN = cs.KEY_QUALIFIED_NAME
_DELETE_BUILDS = "MATCH (:Service)-[e:BUILDS]->(:Project) DELETE e"
_DELETE_ENV = "MATCH (:ConfigKey)-[e:DEFINES_ENV]->(:Resource) DELETE e"
_DELETE_DB = (
    "MATCH (:Table)-[e:SAME_TABLE]->(:Table) WHERE e.via = 'deployment' DELETE e"
)
_TABLES = """
MATCH (t:Table) WHERE t.project IN $projects
RETURN t.project AS project,t.schema AS schema,t.name AS name,t.qualified_name AS qn
"""
_PEERS = """
MATCH (a:Table)-[:SAME_TABLE]->(b:Table)
RETURN a.qualified_name AS a,b.qualified_name AS b
"""


def active(graph: QueryingIngestorProtocol) -> bool:
    return any(
        row.get(cs.KEY_QUALIFIED_NAME)
        for row in graph.fetch_all(cq.CYPHER_DEPLOYMENT_PRESENT)
    )


def _target(inventory: Inventory, service: Unit) -> tuple[str, str] | None:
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
    if service.image:
        image = posixpath.basename(service.image).partition("@")[0].partition(":")[0]
        candidates = [
            p for p in inventory.roots if _project_stem(p) == _project_stem(image)
        ]
        if len(candidates) == 1:
            return candidates[0], "image"
    if owner and context:
        for (project, env), source in inventory.environments.items():
            if source != Source.DOCKERFILE or not (
                root := inventory.roots.get(project)
            ):
                continue
            directory = posixpath.dirname(env.partition(":")[2])
            if os.path.normpath(os.path.join(root, directory)) == context:
                return project, "dockerfile"
        if context.startswith(owner + os.sep):
            return service.project, "context"
    return None


def _tables(graph: QueryingIngestorProtocol, groups: dict[str, set[str]]) -> None:
    graph.execute_write(_DELETE_DB)
    shared = [group for group in groups.values() if len(group) > 1]
    if not shared:
        return
    projects = sorted({p for group in shared for p in group})
    tables: dict[str, dict[tuple[str, str], str]] = defaultdict(dict)
    for row in graph.fetch_all(_TABLES, {"projects": projects}):
        tables[str(row["project"])][str(row["schema"]), str(row["name"])] = str(
            row["qn"]
        )
    existing = {(str(row["a"]), str(row["b"])) for row in graph.fetch_all(_PEERS)}
    for group in shared:
        for a, b in combinations(sorted(group), 2):
            for key in sorted(tables[a].keys() & tables[b].keys()):
                left, right = sorted((tables[a][key], tables[b][key]))
                if (left, right) not in existing:
                    graph.ensure_relationship_batch(
                        (_N.TABLE, _QN, left),
                        _R.SAME_TABLE,
                        (_N.TABLE, _QN, right),
                        {"via": "deployment"},
                    )
                    existing.add((left, right))


def refresh(graph: QueryingIngestorProtocol, *, endpoints_ready: bool = False) -> None:
    inventory = Inventory(graph.fetch_all)
    graph.execute_write(_DELETE_BUILDS)
    graph.execute_write(_DELETE_ENV)
    inventory.builds.clear()
    for service in inventory.units.values():
        if target := _target(inventory, service):
            project, via = target
            inventory.builds[service.qn] = project
            graph.ensure_relationship_batch(
                (_N.SERVICE, _QN, service.qn),
                _R.BUILDS,
                (_N.PROJECT, cs.KEY_NAME, project),
                {"via": via},
            )
    databases: dict[str, set[str]] = defaultdict(set)
    emitted: set[tuple[str, str, str]] = set()
    for binding in inventory.bindings():
        if binding.service in inventory.builds and binding.variable == "DATABASE_URL":
            databases[binding.key].add(binding.project)
        for reader in inventory.uses(
            binding.project, binding.variable, binding.service
        ):
            identity = (binding.key, reader.resource, binding.project)
            if identity in emitted:
                continue
            emitted.add(identity)
            graph.ensure_relationship_batch(
                (_N.CONFIG_KEY, _QN, binding.key),
                _R.DEFINES_ENV,
                (_N.RESOURCE, _QN, reader.resource),
                {cs.KEY_PROJECT: binding.project},
            )
    _tables(graph, databases)
    graph.flush_all()
    if not endpoints_ready:
        link_endpoints(graph)
        graph.flush_all()
    refine(graph, inventory)
