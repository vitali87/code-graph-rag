"""Source positions shared by structural readers. Columns and offsets are bytes."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import NamedTuple

from ..ast_grep_scope import Declaration, DeclKind

COBOL = "cobol"
FORTRAN = "fortran"
PLI = "pli"
RPG = "rpg"
NAMES = {COBOL: "COBOL", FORTRAN: "Fortran", PLI: "PL/I", RPG: "RPG"}


class Token(NamedTuple):
    text: str
    start: int
    line: int
    col: int

    @property
    def key(self) -> str:
        return self.text.casefold()

    @property
    def end(self) -> int:
        return self.start + len(self.text.encode())

    @property
    def name(self) -> str:
        return self.text.strip("'\"")


class Kind(StrEnum):
    INCLUDE = "include"
    USE = "use"
    LOCAL = "local"
    CALL = "call"
    EXTERNAL = "external"


class Reference(NamedTuple):
    kind: Kind
    site: Token
    # Fortran USE association: local spelling -> spelling in the provider.
    members: tuple[tuple[str, str], ...] = ()
    only: bool = False


@dataclass(slots=True)
class Unit:
    declarations: list[Declaration] = field(default_factory=list)
    refs: list[Reference] = field(default_factory=list)
    modules: set[int] = field(default_factory=set)
    programs: set[int] = field(default_factory=set)
    sections: set[int] = field(default_factory=set)
    parameters: dict[int, set[str]] = field(default_factory=dict)

    def define(
        self, name: Token, last: Token, kind: DeclKind = DeclKind.FUNCTION
    ) -> None:
        self.declarations.append(
            Declaration(
                kind,
                name.name,
                name.start,
                last.end,
                name.line,
                last.line,
                name.col,
            )
        )

    def refer(self, kind: Kind, token: Token) -> None:
        if token.name:
            self.refs.append(Reference(kind, token))
