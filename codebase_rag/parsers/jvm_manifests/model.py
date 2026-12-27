"""What the readers of JVM build files keep of a POM or a version catalog."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import NamedTuple


class Library(NamedTuple):
    name: str
    version: str


type Catalog = dict[str, list[Library]]


class ManagedKey(NamedTuple):
    """What Maven tells two managed dependencies apart by."""

    group: str
    artifact: str
    type: str
    classifier: str


class PomDependency(NamedTuple):
    key: ManagedKey
    version: str
    scope: str


@dataclass(slots=True)
class PomSection:
    """A project's own declarations, or one of its profiles'."""

    properties: dict[str, str] = field(default_factory=dict)
    dependencies: list[PomDependency] = field(default_factory=list)
    plugins: list[PomDependency] = field(default_factory=list)
    imports: list[PomDependency] = field(default_factory=list)
    managed: dict[ManagedKey, PomDependency] = field(default_factory=dict)
    # Managed under coordinates that name a property: which dependency each
    # one is depends on the POM that inherits it.
    templated: list[PomDependency] = field(default_factory=list)


@dataclass(slots=True)
class Pom:
    own: PomSection
    profiles: list[PomSection]
    coordinates: dict[str, str]
    parent: dict[str, str] | None
    parent_path: str
