"""COBOL compilation units, procedure labels, copybooks and record groups."""

from __future__ import annotations

from dataclasses import dataclass, field

from ..ast_grep_scope import DeclKind
from .model import COBOL, Kind, Token, Unit
from .tokens import identifier, lines

_NON_LABELS = frozenset(
    {
        "continue",
        "exit",
        "goback",
        "stop",
        "return",
        "declaratives",
        "else",
        "then",
        "end",
        "initialize",
        "commit",
        "rollback",
        "next",
        "close",
    }
)
_INLINE = frozenset({"until", "varying", "with", "test", "forever"})
_END = "end"
_PROGRAM = "program"
_SECTION = "section"
_PROCEDURE = "procedure"
_COPY = "copy"
_CALL = "call"
_PERFORM = "perform"
_ID = "program-id"
_FILLER = "filler"


@dataclass(slots=True)
class _Reader:
    unit: Unit = field(default_factory=Unit)
    program: Token | None = None
    enclosing: list[Token] = field(default_factory=list)
    section: Token | None = None
    paragraph: Token | None = None
    record: Token | None = None
    previous: Token | None = None
    procedure: bool = False
    awaiting_name: bool = False

    def finish_group(self) -> None:
        if self.record and self.previous:
            self.unit.define(self.record, self.previous, DeclKind.TYPE)
            self.record = None

    def finish_label(self, section: bool) -> None:
        if self.previous:
            if self.paragraph:
                self.unit.define(self.paragraph, self.previous)
                self.paragraph = None
            if section and self.section:
                self.unit.sections.add(self.section.start)
                self.unit.define(self.section, self.previous)
                self.section = None

    def finish_program(self, last: Token | None) -> None:
        self.finish_group()
        self.finish_label(section=True)
        if self.program and last:
            self.unit.programs.add(self.program.start)
            self.unit.define(self.program, last)
        self.program = self.enclosing.pop() if self.enclosing else None
        self.procedure = False

    def line(self, tokens: list[Token]) -> None:
        first = tokens[0]
        second = tokens[1].key if len(tokens) > 1 else None
        if first.key == _ID and second == ".":
            self.open_program(tokens)
        elif self.awaiting_name:
            self.program = first
            self.awaiting_name = False
        elif first.key == _END and second == _PROGRAM:
            self.finish_program(tokens[-1])
        elif first.key == _PROCEDURE and second == "division":
            self.finish_group()
            self.procedure = True
        elif self.procedure:
            self.label(tokens)
        elif first.key in ("01", "1", "77"):
            self.group(tokens)
        for i, token in enumerate(tokens[:-1]):
            self.reference(token, tokens[i + 1], tokens[i + 2 : i + 3])
        self.previous = tokens[-1]

    def open_program(self, tokens: list[Token]) -> None:
        # The next program can be contained in the current one. Its
        # END PROGRAM closes only that innermost program.
        self.finish_group()
        self.finish_label(section=True)
        if self.program:
            self.enclosing.append(self.program)
        self.program = None
        self.procedure = False
        self.awaiting_name = len(tokens) == 2
        if not self.awaiting_name:
            self.program = tokens[2]

    def group(self, tokens: list[Token]) -> None:
        self.finish_group()
        if (
            tokens[0].key != "77"
            and len(tokens) >= 3
            and tokens[1].key != _FILLER
            and identifier(tokens[1])
            and tokens[2].text == "."
        ):
            self.record = tokens[1]

    def label(self, tokens: list[Token]) -> None:
        first = tokens[0]
        starts_sentence = self.previous and self.previous.text == "."
        reserved = first.key in _NON_LABELS or first.key.startswith("end-")
        if not starts_sentence or reserved or not identifier(first):
            return
        following = [token.key for token in tokens[1:3]]
        if following == [_SECTION, "."]:
            self.finish_label(section=True)
            self.section = first
        elif following[:1] == ["."]:
            self.finish_label(section=False)
            self.paragraph = first

    def reference(self, token: Token, target: Token, after: list[Token]) -> None:
        quoted = target.text.startswith(("'", '"'))
        if token.key == _COPY and (quoted or identifier(target)):
            self.unit.refer(Kind.INCLUDE, target)
        elif not self.procedure:
            return
        elif token.key == _CALL and quoted:
            self.unit.refer(Kind.EXTERNAL, target)
        elif token.key == _PERFORM and identifier(target):
            # `PERFORM n TIMES` repeats the statements that follow.
            counted = bool(after) and after[0].key == "times"
            if not counted and target.key not in _INLINE:
                self.unit.refer(Kind.LOCAL, target)


def read(source: str) -> Unit:
    reader = _Reader()
    for tokens in lines(source, COBOL):
        reader.line(tokens)
    reader.finish_program(reader.previous)
    while reader.program:
        reader.finish_program(reader.previous)
    return reader.unit
