"""Tokenize statement-oriented source without inspecting strings or comments."""

from __future__ import annotations

import re
from collections.abc import Iterator

from .model import COBOL, PLI, RPG, Token

_TOKEN = re.compile(
    r"""'(?:''|[^'])*(?:'|$)|"(?:""|[^"])*(?:"|$)|/\*|\*/|//|\*>|[\w@$#-]+|\S"""
)
_NAME = re.compile(r"[\w@$#][\w@$#-]*")
_FIXED = re.compile(r"^[ \d]{6}[ */dD-]")
_FREE = re.compile(r">>\s*source\s+(?:format\s+)?(?:is\s+)?free\b", re.I)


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


def lines(source: str, language: str) -> Iterator[list[Token]]:
    base = 0
    comment = free = False
    for number, raw in enumerate(source.splitlines(keepends=True), 1):
        offset = base
        base += len(raw.encode())
        text = raw.rstrip("\r\n")
        start = 0
        if language == COBOL:
            if not free and _FIXED.match(text):
                if text[6] in "*/dD":
                    continue
                start, text = 7, text[:72]
            if _FREE.match(text.lstrip()):
                free = True
                continue
        elif language == RPG:
            if text.strip().casefold() == "**free":
                free = True
                continue
            if not free and len(text) >= 7 and not text[:5].strip(" 0123456789"):
                if text[6] == "*":
                    continue
                if text[5].casefold() in ("p", "c", "d"):
                    yield _spec(text, offset, number)
                    continue
                if text[5].casefold() in ("h", "f", "i", "o"):
                    continue
                start = 6
        tokens: list[Token] = []
        previous = col = 0
        pos = start
        while pos < len(text):
            if comment:
                end = text.find("*/", pos)
                if end < 0:
                    break
                pos, comment = end + 2, False
            match = _TOKEN.search(text, pos)
            if not match:
                break
            word = match[0]
            pos = match.end()
            if language == PLI and word == "/*":
                comment = True
                continue
            if (language == RPG and word == "//") or (
                language == COBOL and word == "*>"
            ):
                break
            col += len(text[previous : match.start()].encode())
            previous = match.start()
            tokens.append(Token(word, offset + col, number, col))
        if tokens:
            yield tokens


def statements(source: str, language: str) -> Iterator[list[Token]]:
    pending: list[Token] = []
    for line in lines(source, language):
        if language == RPG and (
            line[0].text == "/" or (line[0].col == 5 and line[0].key in {"p", "c", "d"})
        ):
            yield line
            continue
        for token in line:
            if token.text == ";":
                if pending:
                    yield pending
                    pending = []
            else:
                pending.append(token)
