"""Scoped configuration reports. Resolve each use in its own deployment."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator
from pathlib import PurePosixPath
from typing import NamedTuple, TypedDict

from .. import constants as cs
from ..graph_query import capture_gap
from ..language_spec import get_language_for_extension
from ..upstream import handlers
from .facts import DYNAMIC, Source
from .inventory import Inventory

_NO_SERVICE = "Unknown or ambiguous service {service!r}. Pass its full qualified name."
_NO_ENVIRONMENT = "Unknown environment {name!r} in the selected deployment."
_MISSING = (
    "Project {name!r} lacks {group} capture. Re-index with --capture +deployment,+io."
)


class DeploymentError(ValueError):
    """The selected graph cannot answer this deployment question."""


class Scope(NamedTuple):
    environment: str
    service: str
    project: str


class ServiceRow(TypedDict):
    qualified_name: str
    name: str
    project: str
    environment: str
    source: str
    path: str
    line: int
    builds: str | None
    hostnames: list[str]
    ports: list[str]
    image: str
    build_context: str


class Missing(TypedDict):
    environment: str
    service: str
    project: str
    key: str
    readers: list[str]


class KeyRow(TypedDict):
    key: str
    kind: str
    environment: str
    origin: str
    project: str
    path: str
    line: int
    has_value: bool
    services: list[str]
    as_names: list[str]


class Read(TypedDict):
    key: str
    project: str
    caller: str
    path: str
    language: str
    handlers: list[str]


class Impact(TypedDict):
    definitions: list[KeyRow]
    readers: list[Read]


def service_id(
    index: Inventory, service: str, allowed: frozenset[str] | None = None
) -> str:
    matches = [
        qn
        for qn, unit in index.units.items()
        if service in (qn, unit.name)
        and (
            allowed is None
            or (
                unit.project in allowed
                and index.builds.get(qn, unit.project) in allowed
            )
        )
    ]
    if len(matches) != 1:
        raise DeploymentError(_NO_SERVICE.format(service=service))
    return matches[0]


class Reports:
    def __init__(
        self,
        index: Inventory,
        project: str,
        *,
        service: str | None = None,
        allowed: frozenset[str] | None = None,
    ) -> None:
        self.index = index
        self.project = project
        self.service = service
        self.units = {
            qn: unit
            for qn, unit in index.units.items()
            if (not service or service == qn)
            and project in (unit.project, index.builds.get(qn))
            and (
                allowed is None
                or (
                    unit.project in allowed
                    and index.builds.get(qn, unit.project) in allowed
                )
            )
        }
        self.owners = {u.project for u in self.units.values()} or {project}
        self.neighbors = {
            qn: unit
            for qn, unit in index.units.items()
            if unit.project in self.owners
            and (allowed is None or index.builds.get(qn, unit.project) in allowed)
        }
        self.programs = {index.builds[qn] for qn in self.units if qn in index.builds}
        if not self.programs or any(p == project for p, _ in index.readers):
            self.programs.add(project)
        self.bindings = [
            b
            for b in index.bindings()
            if (allowed is None or b.project in allowed)
            and (
                b.service in self.units
                or (not service and not b.service and b.project == project)
            )
        ]
        self.assigned: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for unit, variable, key in index.injections:
            if unit in self.units:
                self.assigned[key].append((unit, variable))
        self.keys = {
            qn: k
            for qn, k in index.keys.items()
            if qn in self.assigned or (not service and k.project == project)
        }

    def require_capture(
        self, *, reads: bool = True, topology: bool = False
    ) -> set[str]:
        """Return every project whose state can affect the selected report."""
        programs = self.programs.copy()
        if reads and not topology:
            # Unmatched images can still have a reader for a specific
            # injection. Check that project without importing all its keys.
            programs.update(b.project for b in self.bindings)
        if topology:
            programs.update(
                self.index.builds[qn]
                for qn in self.neighbors
                if qn in self.index.builds
            )
        for owner in sorted(self.owners):
            if capture_gap(
                self.index.fetch,
                owner,
                cs.CAPTURE_GROUP_RELS[cs.CaptureGroup.DEPLOYMENT],
            ):
                raise DeploymentError(_MISSING.format(name=owner, group="deployment"))
        if reads:
            required = frozenset({cs.RelationshipType.READS_FROM})
            if topology:
                required = required | {
                    cs.RelationshipType.EXPOSES,
                    cs.RelationshipType.RESOLVES_TO,
                }
            for project in sorted(programs):
                if capture_gap(self.index.fetch, project, required):
                    raise DeploymentError(_MISSING.format(name=project, group="io"))
        return self.owners | programs

    def service_row(self, qn: str) -> ServiceRow:
        u = self.index.units[qn]
        return ServiceRow(
            qualified_name=qn,
            name=u.name,
            project=u.project,
            environment=u.environment,
            source=u.source,
            path=u.path,
            line=u.line,
            builds=self.index.builds.get(qn),
            hostnames=list(u.hosts),
            ports=list(u.ports),
            image=u.image,
            build_context=u.context,
        )

    def services(self) -> list[ServiceRow]:
        return [self.service_row(qn) for qn in self.units]

    def _scopes(self) -> Iterator[Scope]:
        attached = {self.index.keys[k].environment for k in self.assigned}
        seen: set[str] = set()
        inferred = {b.service for b in self.bindings if b.project == self.project}
        for qn, unit in self.units.items():
            target = self.index.builds.get(qn)
            if not target and qn in inferred:
                target = self.project
            if target:
                yield Scope(unit.environment, qn, target)
                seen.add(target)
        if not self.service:
            for (project, env), source in self.index.environments.items():
                if project != self.project or env in attached:
                    continue
                if source in (Source.DOTENV, Source.CI, Source.DOCKERFILE):
                    yield Scope(env, "", project)
                    seen.add(project)
        for project in self.programs - seen:
            yield Scope("", "", project)

    def unresolved(self, environment: str | None = None) -> list[Missing]:
        scopes = sorted(set(self._scopes()))
        if environment and not any(
            scope.environment == environment for scope in scopes
        ):
            raise DeploymentError(_NO_ENVIRONMENT.format(name=environment))
        supplied: dict[Scope, set[str]] = defaultdict(set)
        for binding in self.bindings:
            env = (
                self.index.units[binding.service].environment
                if binding.service
                else self.keys[binding.key].environment
            )
            supplied[Scope(env, binding.service, binding.project)].add(binding.variable)
        rows: list[Missing] = []
        for scope in scopes:
            if environment and scope.environment != environment:
                continue
            for project, variable in sorted(self.index.readers):
                if project != scope.project or variable in supplied[scope]:
                    continue
                callers = {
                    r.caller for r in self.index.uses(project, variable, scope.service)
                }
                if not callers:
                    continue
                rows.append(
                    Missing(
                        environment=scope.environment,
                        service=scope.service,
                        project=project,
                        key=variable,
                        readers=sorted(callers),
                    )
                )
        return rows

    def definitions(
        self, key: str | None = None, *, unused: bool = False, kind: str | None = None
    ) -> list[KeyRow]:
        used = {
            b.key
            for b in self.bindings
            if any(self.index.uses(b.project, b.variable, b.service))
        }
        rows: list[KeyRow] = []
        for qn, d in self.keys.items():
            assignments = self.assigned.get(qn, [])
            names = sorted({v for _, v in assignments})
            if (key and key != d.key and key not in names) or (kind and d.kind != kind):
                continue
            if unused and (qn in used or d.key == DYNAMIC):
                continue
            rows.append(
                KeyRow(
                    key=d.key,
                    kind=d.kind,
                    environment=d.environment,
                    origin=d.origin,
                    project=d.project,
                    path=d.path,
                    line=d.line,
                    has_value=d.present,
                    services=sorted({s for s, _ in assignments}),
                    as_names=names,
                )
            )
        return rows

    def readers(self, key: str) -> list[Read]:
        variables = {
            (b.project, b.variable)
            for b in self.bindings
            if key in (self.keys[b.key].key, b.variable)
        }
        variables.update((p, key) for p in self.programs)
        rows: list[Read] = []
        for project, variable in sorted(variables):
            for use in self.index.uses(project, variable, self.service or ""):
                language = get_language_for_extension(PurePosixPath(use.path).suffix)
                rows.append(
                    Read(
                        key=use.variable,
                        project=use.project,
                        caller=use.caller,
                        path=use.path,
                        language=str(language or ""),
                        handlers=handlers(self.index.fetch, use.project, use.caller),
                    )
                )
        return rows

    def impact(self, key: str) -> Impact:
        return Impact(definitions=self.definitions(key), readers=self.readers(key))
