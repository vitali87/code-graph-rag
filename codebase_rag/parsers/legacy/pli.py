"""PL/I procedures, level-one structures and literal include members."""

from __future__ import annotations

from itertools import pairwise

from ..ast_grep_scope import DeclKind
from .model import PLI, Kind, Token, Unit
from .tokens import identifier, statements

_PROCEDURES = frozenset({"proc", "procedure"})
_DECLARATIONS = frozenset({"declare", "dcl"})
_BLOCKS = frozenset({"begin", "do", "select"})
_INCLUDES = frozenset({"include", "xinclude"})


def _included(statement: list[Token]) -> Token | None:
    if len(statement) <= 2 or statement[1].key not in _INCLUDES:
        return None
    parenthesised = [token.text for token in statement[3::2]] == ["(", ")"]
    return statement[4] if parenthesised and len(statement) == 6 else statement[2]


def _opened_blocks(statement: list[Token]) -> int:
    """How many BEGIN, DO and SELECT groups an executable statement opens."""
    head = statement[0]
    return sum(
        not i
        or (head.key == "on" and token.key == "begin")
        or statement[i - 1].key in ("then", "else", "otherwise", ")")
        for i, token in enumerate(statement)
        if token.key in _BLOCKS
    )


def _close_block(unit: Unit, blocks: list[Token | None], last: Token) -> None:
    if blocks and (name := blocks.pop()):
        unit.define(name, last)


def read(source: str, *, require_declaration: bool) -> Unit | None:
    declared = False
    unit = Unit()
    blocks: list[Token | None] = []
    for written in statements(source, PLI):
        labelled = len(written) > 2 and written[1].text == ":"
        statement = written[2:] if labelled else written
        head = statement[0]
        if labelled and head.key in _PROCEDURES:
            blocks.append(written[0])
            continue
        if head.key == "end":
            _close_block(unit, blocks, statement[-1])
        elif head.key == "%" and (member := _included(statement)):
            unit.refer(Kind.INCLUDE, member)
        elif head.key in _DECLARATIONS:
            declared |= _declares(unit, statement)
        else:
            blocks.extend([None] * _opened_blocks(statement))
            _calls(unit, statement)
    if require_declaration and not declared and not unit.declarations:
        return None
    return unit


def _declares(unit: Unit, statement: list[Token]) -> bool:
    """Define a level-one structure. Whether the statement declares any name."""
    if len(statement) > 3 and statement[1].key in ("1", "01"):
        if identifier(statement[2]):
            unit.define(statement[2], statement[-1], DeclKind.TYPE)
    return len(statement) >= 3 and identifier(statement[1])


def _calls(unit: Unit, statement: list[Token]) -> None:
    for token, target in pairwise(statement):
        if token.key == "call" and identifier(target):
            unit.refer(Kind.CALL, target)
