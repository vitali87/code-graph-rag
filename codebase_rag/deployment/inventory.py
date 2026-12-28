"""Read the same deployment records for linking, CLI reports and MCP."""

from __future__ import annotations

import posixpath
from collections import defaultdict
from collections.abc import Iterator
from typing import NamedTuple

from ..graph_query import QueryFn, indexed_projects
from ..parsers.endpoints import _project_stem
from ..types_defs import ResultValue
from ..utils.path_utils import _owning_project
from .facts import DYNAMIC, Kind

_UNITS = """
MATCH (s:Service)
RETURN s.qualified_name AS qn,s.name AS name,s.project AS project,
       s.environment AS env,s.source AS source,s.hostnames AS hosts,s.ports AS ports,
       s.build_context AS context,s.image AS image,s.path AS path,s.start_line AS line
ORDER BY qn
"""
_KEYS = """
MATCH (k:ConfigKey)
RETURN k.qualified_name AS qn,k.key AS key,k.project AS project,
       k.environment AS env,k.kind AS kind,k.origin AS origin,
       k.path AS path,k.start_line AS line,k.has_value AS present
ORDER BY qn
"""
_ENVIRONMENTS = """
MATCH (e:Environment) RETURN e.project AS project,e.name AS env,e.source AS source
ORDER BY project,env
"""
_INJECTIONS = """
MATCH (s:Service)-[i:INJECTS]->(k:ConfigKey)
RETURN s.qualified_name AS service, k.qualified_name AS qn, i.as_name AS variable,
       i.container AS container,i.image AS image
ORDER BY service,variable,qn
"""
_BUILDS = """
MATCH (s:Service)-[:BUILDS]->(p:Project)
RETURN s.qualified_name AS service,p.name AS project
"""
_READS = """
MATCH (f)-[:READS_FROM]->(r:Resource {kind:'ENV'})
RETURN DISTINCT r.qualified_name AS qn,r.name AS variable,f.qualified_name AS caller,
       f.path AS path ORDER BY caller,variable
"""


class Unit(NamedTuple):
    qn: str
    name: str
    project: str
    environment: str
    source: str
    hosts: tuple[str, ...]
    ports: tuple[str, ...]
    context: str
    image: str
    path: str
    line: int


class Definition(NamedTuple):
    qn: str
    key: str
    project: str
    environment: str
    kind: str
    origin: str
    path: str
    line: int
    present: bool


class Reader(NamedTuple):
    project: str
    variable: str
    resource: str
    caller: str
    path: str


class Injection(NamedTuple):
    """`container` names a pod's second or later container, whose code is its
    own `image`'s. It is empty for what the service's own image reads."""

    service: str
    variable: str
    key: str
    container: str
    image: str


class Binding(NamedTuple):
    service: str
    project: str
    variable: str
    key: str


def _strings(value: ResultValue) -> tuple[str, ...]:
    return (
        tuple(v for v in value if isinstance(v, str)) if isinstance(value, list) else ()
    )


def _line(value: ResultValue) -> int:
    return value if isinstance(value, int) else 1


class Inventory:
    def __init__(self, fetch: QueryFn) -> None:
        self.fetch = fetch
        self.roots = indexed_projects(fetch)
        self.units = {
            str(r["qn"]): Unit(
                str(r["qn"]),
                str(r["name"]),
                str(r["project"]),
                str(r["env"]),
                str(r["source"]),
                _strings(r["hosts"]),
                _strings(r["ports"]),
                str(r.get("context") or ""),
                str(r.get("image") or ""),
                str(r["path"]),
                _line(r["line"]),
            )
            for r in fetch(_UNITS, None)
        }
        self.keys = {
            str(r["qn"]): Definition(
                str(r["qn"]),
                str(r["key"]),
                str(r["project"]),
                str(r["env"]),
                str(r["kind"]),
                str(r.get("origin") or ""),
                str(r["path"]),
                _line(r["line"]),
                bool(r["present"]),
            )
            for r in fetch(_KEYS, None)
        }
        self.environments = {
            (str(r["project"]), str(r["env"])): str(r["source"])
            for r in fetch(_ENVIRONMENTS, None)
        }
        self.injections = [
            Injection(
                str(r["service"]),
                str(r["variable"]),
                str(r["qn"]),
                str(r.get("container") or ""),
                str(r.get("image") or ""),
            )
            for r in fetch(_INJECTIONS, None)
        ]
        self.builds = {
            str(r["service"]): str(r["project"]) for r in fetch(_BUILDS, None)
        }
        self.stems: dict[str, list[str]] = defaultdict(list)
        for project in self.roots:
            self.stems[_project_stem(project)].append(project)
        self.readers: dict[tuple[str, str], list[Reader]] = defaultdict(list)
        for row in fetch(_READS, None):
            caller = str(row["caller"])
            variable = str(row["variable"])
            project = _owning_project(caller, self.roots)
            if project and variable != DYNAMIC:
                self.readers[project, variable].append(
                    Reader(
                        project,
                        variable,
                        str(row["qn"]),
                        caller,
                        str(row.get("path") or ""),
                    )
                )

    def image_project(self, image: str) -> str:
        """The one project an image is named after, or nothing."""
        if not image:
            return ""
        stem = posixpath.basename(image).partition("@")[0].partition(":")[0]
        matches = self.stems.get(_project_stem(stem), [])
        return matches[0] if len(matches) == 1 else ""

    def contains(self, service: str, path: str) -> bool:
        """A build from a subdirectory of one project sees that subtree."""
        unit = self.units.get(service)
        if not unit or not path or self.builds.get(service) != unit.project:
            return True
        return (
            not unit.context
            or unit.context == "."
            or path.startswith(unit.context + "/")
        )

    def uses(self, project: str, variable: str, service: str = "") -> Iterator[Reader]:
        for reader in self.readers.get((project, variable), []):
            if self.contains(service, reader.path):
                yield reader

    def _placed(self) -> set[str]:
        """The services some container of which runs a known project's code."""
        return self.builds.keys() | {
            i.service for i in self.injections if self.image_project(i.image)
        }

    def _injected(self) -> Iterator[Binding]:
        owners: dict[str, list[str]] = defaultdict(list)
        for project, variable in self.readers:
            owners[variable].append(project)
        placed = self._placed()
        for service, variable, key, container, image in self.injections:
            if variable == DYNAMIC:
                continue
            project = (
                self.image_project(image) if container else self.builds.get(service)
            )
            if project:
                yield Binding(service, project, variable, key)
            elif service not in placed:
                # Nothing says whose code this service runs, so its variables
                # are those of every project that reads one of the name.
                for owner in owners.get(variable, []):
                    yield Binding(service, owner, variable, key)

    def bindings(self) -> Iterator[Binding]:
        """An ENV resource is global. Bind exact spellings to their consuming projects."""
        yield from self._injected()
        injected = {injection.key for injection in self.injections}
        for qn, definition in self.keys.items():
            if (
                qn in injected
                or definition.key == DYNAMIC
                or definition.origin == "ARG"
            ):
                continue
            if definition.kind in (
                Kind.DOCKERFILE,
                Kind.CI,
            ) or definition.environment.startswith("dotenv:"):
                yield Binding("", definition.project, definition.key, qn)
