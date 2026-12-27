"""PL/I procedures, level-one structures and literal include members."""

from __future__ import annotations

from ..ast_grep_scope import DeclKind
from .model import PLI, Kind, Token, Unit
from .tokens import identifier, statements

_PROCEDURES = frozenset({"proc", "procedure"})
_DECLARATIONS = frozenset({"declare", "dcl"})
_BLOCKS = frozenset({"begin", "do", "select"})
_INCLUDES = frozenset({"include", "xinclude"})


def read(source: str, *, require_declaration: bool) -> Unit | None:
    declared = False
    unit = Unit()
    blocks: list[Token | None] = []
    for statement in statements(source, PLI):
        head = statement[0]
        if len(statement) > 2 and statement[1].text == ":":
            if statement[2].key in _PROCEDURES:
                blocks.append(head)
                continue
            statement = statement[2:]
            head = statement[0]
        if head.key == "end":
            if blocks and (name := blocks.pop()):
                unit.define(name, statement[-1])
        elif head.key == "%" and len(statement) > 2 and statement[1].key in _INCLUDES:
            member = (
                statement[4]
                if len(statement) == 6
                and statement[3].text == "("
                and statement[5].text == ")"
                else statement[2]
            )
            unit.refer(Kind.INCLUDE, member)
        elif head.key in _DECLARATIONS:
            declared |= len(statement) >= 3 and identifier(statement[1])
            if (
                len(statement) > 3
                and statement[1].key in ("1", "01")
                and identifier(statement[2])
            ):
                unit.define(statement[2], statement[-1], DeclKind.TYPE)
        else:
            for i, token in enumerate(statement):
                if token.key in _BLOCKS and (
                    not i
                    or (head.key == "on" and token.key == "begin")
                    or statement[i - 1].key in ("then", "else", "otherwise", ")")
                ):
                    blocks.append(None)
                if (
                    token.key == "call"
                    and i + 1 < len(statement)
                    and identifier(statement[i + 1])
                ):
                    unit.refer(Kind.CALL, statement[i + 1])
    if require_declaration and not declared and not unit.declarations:
        return None
    return unit
