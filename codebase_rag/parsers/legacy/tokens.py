"""Tokenize statement-oriented source without inspecting strings or comments."""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass

from .model import COBOL, PLI, RPG, Token

_TOKEN = re.compile(
    "|".join(
        (
            # A string doubles its own quote, and an unclosed one runs on.
            r"'(?:''|[^'])*(?:'|$)",
            r'"(?:""|[^"])*(?:"|$)',
            r"/\*|\*/|//|\*>",
            r"[\w@$#-]+|\S",
        )
    )
)
_NAME = re.compile(r"[\w@$#][\w@$#-]*")
_FIXED = re.compile(r"^[ \d]{6}[ */dD-]")
_FREE = re.compile(r">>\s*source\s+(?:format\s+)?(?:is\s+)?free\b", re.I)
_LINE_COMMENTS = {COBOL: "*>", RPG: "//"}
_SPECS = frozenset({"p", "c", "d"})
_UNREAD_SPECS = frozenset({"h", "f", "i", "o"})


def identifier(token: Token) -> bool:
    return _NAME.fullmatch(token.text) is not None


def _spec(text: str, offset: int, number: int) -> list[Token]:
    # A fixed RPG IV specification can put the name right against the
    # specification letter. Read these columns before tokenizing the text.
    spans = ((5, 6), (6, 21), (23, 25))
    if text[5].casefold() == "p" and text.rstrip().endswith("..."):
        spans = ((5, 6), (6, len(text)))
    if text[5].casefold() == "c":
        spans = ((5, 6), (11, 25), (25, 35), (35, 49))
    result: list[Token] = []
    for start, end in spans:
        if match := _TOKEN.search(text, start, end):
            col = len(text[: match.start()].encode())
            result.append(Token(match[0], offset + col, number, col))
    return result


@dataclass(slots=True)
class _Lexer:
    """What one line means depends on the format directives and comments above it."""

    language: str
    free: bool = False
    comment: bool = False

    def line(self, text: str, offset: int, number: int) -> list[Token]:
        start = 0
        if self.language == COBOL:
            if (written := self._cobol_area(text)) is None:
                return []
            start, text = written
        elif self.language == RPG:
            if text.strip().casefold() == "**free":
                self.free = True
                return []
            if not self.free and _is_fixed_rpg(text):
                if _is_unread(text):
                    return []
                if text[5].casefold() in _SPECS:
                    return _spec(text, offset, number)
                start = 6
        return self._words(text, start, offset, number)

    def _cobol_area(self, text: str) -> tuple[int, str] | None:
        start = 0
        if not self.free and _FIXED.match(text):
            if text[6] in "*/dD":
                return None
            start, text = 7, text[:72]
        if _FREE.match(text.lstrip()):
            self.free = True
            return None
        return start, text

    def _words(self, text: str, pos: int, offset: int, number: int) -> list[Token]:
        tokens: list[Token] = []
        previous = col = 0
        while pos < len(text):
            if self.comment:
                end = text.find("*/", pos)
                if end < 0:
                    break
                pos, self.comment = end + 2, False
            match = _TOKEN.search(text, pos)
            if not match or match[0] == _LINE_COMMENTS.get(self.language):
                break
            pos = match.end()
            if self.language == PLI and match[0] == "/*":
                self.comment = True
                continue
            col += len(text[previous : match.start()].encode())
            previous = match.start()
            tokens.append(Token(match[0], offset + col, number, col))
        return tokens


def _is_unread(text: str) -> bool:
    return text[6] == "*" or text[5].casefold() in _UNREAD_SPECS


def _is_fixed_rpg(text: str) -> bool:
    return len(text) >= 7 and not text[:5].strip(" 0123456789")


def lines(source: str, language: str) -> Iterator[list[Token]]:
    lexer = _Lexer(language)
    offset = 0
    for number, raw in enumerate(source.splitlines(keepends=True), 1):
        if tokens := lexer.line(raw.rstrip("\r\n"), offset, number):
            yield tokens
        offset += len(raw.encode())


def _is_complete(line: list[Token]) -> bool:
    """An RPG directive or fixed specification ends with its line."""
    first = line[0]
    return first.text == "/" or (first.col == 5 and first.key in _SPECS)


def statements(source: str, language: str) -> Iterator[list[Token]]:
    pending: list[Token] = []
    for line in lines(source, language):
        if language == RPG and _is_complete(line):
            yield line
            continue
        for token in line:
            if token.text != ";":
                pending.append(token)
            elif pending:
                yield pending
                pending = []
