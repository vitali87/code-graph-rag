"""Free-form RPGLE and fixed RPG IV procedure and calculation specifications."""

from __future__ import annotations

from dataclasses import dataclass, field

from ..ast_grep_scope import DeclKind
from .model import RPG, Kind, Token, Unit
from .tokens import identifier, statements

_BEGIN = {"dcl-proc": "end-proc", "dcl-ds": "end-ds", "begsr": "endsr"}
_CALLS = {"callp": Kind.CALL, "exsr": Kind.LOCAL}
_INCLUDE = frozenset({"copy", "include"})
_LAYOUT = "dcl-ds"
_SPEC_END = "e"
_SPEC_BEGIN = "b"


@dataclass(slots=True)
class _Reader:
    unit: Unit = field(default_factory=Unit)
    stack: list[tuple[Token, str]] = field(default_factory=list)
    continued: Token | None = None

    def procedure_spec(self, words: list[Token]) -> None:
        if len(words) == 2 and words[1].col < 21:
            self.continued = words[1]
            return
        last = words[-1]
        if last.key == _SPEC_BEGIN:
            name = words[1] if len(words) == 3 else self.continued
            if name:
                self.stack.append((name, _SPEC_END))
        elif last.key == _SPEC_END and self.stack and self.stack[-1][1] == _SPEC_END:
            self.unit.define(self.stack.pop()[0], last)
        self.continued = None

    def definition_spec(self, words: list[Token]) -> None:
        if len(words) == 3 and words[2].key == "ds":
            self.unit.define(words[1], words[-1], DeclKind.TYPE)

    def calculation_spec(self, words: list[Token]) -> None:
        # Factor 1 names a subroutine. Factor 2 names a call target.
        if len(words) >= 3 and words[2].col == 25 and words[2].key == "begsr":
            self.stack.append((words[1], "endsr"))
        elif len(words) >= 2 and words[1].col == 25:
            self.statement(words[1:])

    def statement(self, words: list[Token]) -> None:
        head = words[0].key
        if head == "/" and len(words) > 2 and words[1].key in _INCLUDE:
            in_library = any(word.text == "," for word in words)
            self.unit.refer(Kind.INCLUDE, words[-1] if in_library else words[2])
        elif self.stack and head == self.stack[-1][1]:
            kind = DeclKind.TYPE if head == _BEGIN[_LAYOUT] else DeclKind.FUNCTION
            self.unit.define(self.stack.pop()[0], words[-1], kind)
        elif len(words) > 1:
            self.operation(words[0], words[1])

    def operation(self, code: Token, target: Token) -> None:
        if code.key in _BEGIN and identifier(target):
            self.stack.append((target, _BEGIN[code.key]))
        elif code.key in _CALLS and identifier(target):
            self.unit.refer(_CALLS[code.key], target)
        elif code.key == "call" and target.text.startswith(("'", '"')):
            self.unit.refer(Kind.EXTERNAL, target)
        elif target.text == "(" and identifier(code):
            self.unit.refer(Kind.CALL, code)


def read(source: str) -> Unit:
    reader = _Reader()
    specs = {
        "p": reader.procedure_spec,
        "d": reader.definition_spec,
        "c": reader.calculation_spec,
    }
    for words in statements(source, RPG):
        specs.get(words[0].key, reader.statement)(words)
    return reader.unit
