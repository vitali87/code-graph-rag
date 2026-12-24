"""Expose component code at its original byte and line offsets to the TSX grammar."""

from __future__ import annotations

from typing import NamedTuple

from .. import constants as cs
from ..constants import components as cm

type _Span = tuple[int, int]


class _Tag(NamedTuple):
    end: int
    attributes: dict[bytes, _Span]
    expressions: list[_Span]
    closed: bool


def _quoted_end(source: bytes, start: int) -> int:
    quote = source[start : start + 1]
    cursor = start + 1
    while cursor < len(source):
        if source.startswith(cm.ESCAPE, cursor):
            cursor += 2
        elif source.startswith(quote, cursor):
            return cursor + 1
        else:
            cursor += 1
    return len(source)


def _brace_end(source: bytes, start: int) -> int | None:
    """Match nested object literals without ending an expression inside a string."""
    cursor = start + 1
    depth = 1
    while match := cm.EXPRESSION_TOKEN.search(source, cursor):
        token = match[0]
        cursor = match.end()
        if token == cm.BRACE:
            depth += 1
        elif token == cm.END_BRACE:
            depth -= 1
            if not depth:
                return cursor
        elif token in (cm.LINE_COMMENT, cm.BLOCK_COMMENT):
            closing = b"\n" if token == cm.LINE_COMMENT else cm.BLOCK_END
            end = source.find(closing, cursor)
            if end < 0:
                return None
            cursor = end + len(closing)
        else:
            cursor = _quoted_end(source, match.start())
    return None


def _skip_space(source: bytes, start: int) -> int:
    match = cm.SPACE.match(source, start)
    return match.end() if match else start


def _tag(source: bytes, cursor: int, vue: bool) -> _Tag | None:
    attributes: dict[bytes, _Span] = {}
    expressions: list[_Span] = []
    while cursor < len(source):
        cursor = _skip_space(source, cursor)
        if source.startswith(cm.CLOSE, cursor):
            return _Tag(cursor + 1, attributes, expressions, False)
        if source.startswith(cm.SELF_CLOSE, cursor):
            return _Tag(cursor + 2, attributes, expressions, True)
        if source.startswith(cm.BRACE, cursor):
            if (end := _brace_end(source, cursor)) is None:
                return None
            if not vue:
                expressions.append((cursor + 1, end - 1))
            cursor = end
            continue
        if not (match := cm.ATTRIBUTE.match(source, cursor)):
            return None
        key = match[0].lower()
        cursor = _skip_space(source, match.end())
        if not source.startswith(cm.EQUALS, cursor):
            attributes[key] = (cursor, cursor)
            continue
        cursor = _skip_space(source, cursor + 1)
        if cursor >= len(source):
            return None
        if source[cursor] in cm.QUOTES:
            end = source.find(source[cursor : cursor + 1], cursor + 1)
            if end < 0:
                return None
            attributes[key] = (cursor + 1, end)
            if vue and key.startswith(cm.VUE_DIRECTIVE_PREFIXES):
                start = cursor + 1
                if key == cm.VUE_FOR and (
                    loop := cm.VUE_LOOP_SOURCE.search(source, start, end)
                ):
                    start = loop.end()
                expressions.append((start, end))
            cursor = end + 1
        elif source.startswith(cm.BRACE, cursor):
            continue
        elif value := cm.UNQUOTED_VALUE.match(source, cursor):
            attributes[key] = value.span()
            cursor = value.end()
        else:
            return None
    return None


def _script(source: bytes, tag: _Tag) -> bool:
    def value(key: bytes) -> bytes:
        start, end = tag.attributes.get(key, (0, 0))
        return source[start:end].lower()

    return (
        cm.SOURCE not in tag.attributes
        and value(cm.LANGUAGE) in cm.SCRIPT_LANGUAGES
        and value(cm.TYPE) in cm.SCRIPT_TYPES
    )


def component_source(source: bytes, suffix: str) -> bytes:
    """Blank markup and styles. Use delimiters as statement separators.

    The script and template use the same module bindings. No generated
    wrapper shifts a site or becomes a fictitious caller in the graph.
    """
    if suffix not in cs.COMPONENT_EXTENSIONS:
        return source
    view = bytearray(source.translate(cm.MASK))
    vue = suffix == cs.EXT_VUE
    depth = 0

    def keep(start: int, end: int) -> None:
        if start < end:
            if source[start - 1] not in cm.NEWLINES:
                view[start - 1] = cm.SEPARATOR
            view[start:end] = source[start:end]
            if source[end] not in cm.NEWLINES:
                view[end] = cm.SEPARATOR

    cursor = 0
    if suffix == cs.EXT_ASTRO:
        if opening := cm.FRONTMATTER_OPEN.match(source):
            if not (end := cm.FRONTMATTER.search(source, opening.end())):
                return bytes(view)
            view[opening.end() : end.start()] = source[opening.end() : end.start()]
            view[end.start()] = cm.SEPARATOR
            cursor = end.end()
    while marker := cm.MARKER.search(source, cursor):
        pos = marker.start()
        cursor = pos + 1
        if marker[0] == cm.BRACE:
            if vue and (not depth or not source.startswith(cm.VUE_OPEN, pos)):
                continue
            start = cursor + int(vue)
            if (end := _brace_end(source, start - 1)) is None:
                break
            cursor = end + int(vue)
            if vue and not source.startswith(cm.VUE_CLOSE, end - 1):
                continue
            if (
                suffix == cs.EXT_SVELTE
                and start < end
                and source[start] in cm.SVELTE_BLOCK_MARKERS
            ):
                if not (control := cm.SVELTE_CONTROL.match(source, start)):
                    continue
                start = control.end()
            keep(start, end - 1)
            continue
        if source.startswith(cm.COMMENT, pos):
            close = source.find(cm.COMMENT_END, cursor)
            if close < 0:
                break
            cursor = close + len(cm.COMMENT_END)
            continue
        if not (name := cm.TAG.match(source, pos)):
            continue
        tag = _tag(source, name.end(), vue)
        if tag is None:
            break
        cursor = tag.end
        key = name[2].lower()
        if name[1]:
            if vue and key == cm.TEMPLATE and depth:
                depth -= 1
            continue
        if key in cm.RAW_CLOSE:
            if tag.closed:
                continue
            if not (close_tag := cm.RAW_CLOSE[key].search(source, cursor)):
                break
            if key == cm.SCRIPT and not depth and _script(source, tag):
                keep(cursor, close_tag.start())
            cursor = close_tag.end()
            continue
        if vue and key == cm.TEMPLATE and not tag.closed:
            depth += 1
        if not vue or depth:
            if cm.COMPONENT_TAG.fullmatch(name[2]):
                keep(*name.span(2))
            for span in tag.expressions:
                keep(*span)
    return bytes(view)
