"""Free-form RPGLE and fixed RPG IV procedure and calculation specifications."""

from __future__ import annotations

from ..ast_grep_scope import DeclKind
from .model import RPG, Kind, Token, Unit
from .tokens import identifier, statements

_BEGIN = {"dcl-proc": "end-proc", "dcl-ds": "end-ds", "begsr": "endsr"}
_CALLS = {"callp": Kind.CALL, "exsr": Kind.LOCAL}
_INCLUDE = frozenset({"copy", "include"})
_LAYOUT = "dcl-ds"
_SPEC_END = "e"
_SPEC_BEGIN = "b"


def read(source: str) -> Unit:
    unit = Unit()
    stack: list[tuple[Token, str]] = []
    continued: Token | None = None
    for words in statements(source, RPG):
        head = words[0].key
        if head == "p":
            if len(words) == 2 and words[1].col < 21:
                continued = words[1]
                continue
            if words[-1].key == _SPEC_BEGIN:
                name = words[1] if len(words) == 3 else continued
                if name:
                    stack.append((name, _SPEC_END))
            elif words[-1].key == _SPEC_END and stack and stack[-1][1] == _SPEC_END:
                unit.define(stack.pop()[0], words[-1])
            continued = None
            continue
        if head == "d":
            if len(words) == 3 and words[2].key == "ds":
                unit.define(words[1], words[-1], DeclKind.TYPE)
            continue
        if head == "c":
            # Factor 1 names a subroutine. Factor 2 names a call target.
            if len(words) >= 3 and words[2].col == 25 and words[2].key == "begsr":
                stack.append((words[1], "endsr"))
                continue
            if len(words) < 2 or words[1].col != 25:
                continue
            words = words[1:]
            head = words[0].key
        if head == "/" and len(words) > 2 and words[1].key in _INCLUDE:
            unit.refer(
                Kind.INCLUDE,
                words[-1] if any(w.text == "," for w in words) else words[2],
            )
        elif stack and head == stack[-1][1]:
            kind = DeclKind.TYPE if head == _BEGIN[_LAYOUT] else DeclKind.FUNCTION
            unit.define(stack.pop()[0], words[-1], kind)
        elif len(words) > 1:
            target = words[1]
            if head in _BEGIN and identifier(target):
                stack.append((target, _BEGIN[head]))
            elif head in _CALLS and identifier(target):
                unit.refer(_CALLS[head], target)
            elif head == "call" and target.text.startswith(("'", '"')):
                unit.refer(Kind.EXTERNAL, target)
            elif target.text == "(" and identifier(words[0]):
                unit.refer(Kind.CALL, words[0])
    return unit
