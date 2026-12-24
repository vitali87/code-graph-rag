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
        elif self.awaiting_name:
            self.program = first
            self.awaiting_name = False
        elif first.key == _END and second == _PROGRAM:
            self.finish_program(tokens[-1])
        elif first.key == _PROCEDURE and second == "division":
            self.finish_group()
            self.procedure = True
        elif not self.procedure and first.key in ("01", "1", "77"):
            self.finish_group()
            if (
                first.key != "77"
                and second != _FILLER
                and len(tokens) >= 3
                and identifier(tokens[1])
                and tokens[2].text == "."
            ):
                self.record = tokens[1]
        elif (
            self.procedure
            and self.previous
            and self.previous.text == "."
            and identifier(first)
            and first.key not in _NON_LABELS
            and not first.key.startswith("end-")
        ):
            if second == _SECTION and len(tokens) >= 3 and tokens[2].text == ".":
                self.finish_label(section=True)
                self.section = first
            elif second == ".":
                self.finish_label(section=False)
                self.paragraph = first
        for i, token in enumerate(tokens[:-1]):
            target = tokens[i + 1]
            if token.key == _COPY and (
                identifier(target) or target.text.startswith(("'", '"'))
            ):
                self.unit.refer(Kind.INCLUDE, target)
            elif (
                self.procedure
                and token.key == _CALL
                and target.text.startswith(("'", '"'))
            ):
                self.unit.refer(Kind.EXTERNAL, target)
            elif (
                self.procedure
                and token.key == _PERFORM
                and identifier(target)
                and target.key not in _INLINE
            ):
                if i + 2 >= len(tokens) or tokens[i + 2].key != "times":
                    self.unit.refer(Kind.LOCAL, target)
        self.previous = tokens[-1]


def read(source: str) -> Unit:
    reader = _Reader()
    for tokens in lines(source, COBOL):
        reader.line(tokens)
    reader.finish_program(reader.previous)
    while reader.program:
        reader.finish_program(reader.previous)
    return reader.unit
