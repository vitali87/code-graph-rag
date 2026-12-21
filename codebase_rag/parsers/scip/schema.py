"""Source positions shared by the wire reader and the graph projection."""

from dataclasses import dataclass
from typing import NamedTuple


class Point(NamedTuple):
    file: str
    line: int
    col: int


@dataclass(frozen=True)
class Declaration:
    name: str
    start: Point
    label: str


@dataclass(frozen=True)
class GeneratedItem:
    declaration: Declaration
    modules: tuple[str, ...] = ()
    owner: Point | None = None
    generator: str = ""
    exported: bool = False
