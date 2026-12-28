"""Expose component code at its original byte and line offsets to the TSX grammar."""

from __future__ import annotations

import re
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
    """After the string that starts here; after the quote alone when its line
    ends first, as an apostrophe in the text of nested markup does."""
    quote = source[start : start + 1]
    cursor = start + 1
    while cursor < len(source):
        if source.startswith(cm.ESCAPE, cursor):
            cursor += 2
        elif source.startswith(quote, cursor):
            return cursor + 1
        elif quote != cm.BACKTICK and source[cursor] in cm.NEWLINES:
            return start + 1
        else:
            cursor += 1
    return len(source) if quote == cm.BACKTICK else start + 1


def _slash_end(source: bytes, start: int, opened: int) -> int:
    """After the regular expression that starts here, or after the slash."""
    before = source[max(opened, start - cm.BEFORE_REGEX_BYTES) : start]
    if cm.BEFORE_REGEX.search(before) and (regex := cm.REGEX.match(source, start)):
        return regex.end()
    return start + 1


def _token_end(source: bytes, start: int, token: bytes, opened: int) -> int | None:
    """After a string, comment or regular expression; None in an open comment."""
    if token == cm.LINE_COMMENT:
        line_end = cm.LINE_END.search(source, start)
        return line_end.start() if line_end else None
    if token == cm.BLOCK_COMMENT:
        end = source.find(cm.BLOCK_END, start + len(token))
        return None if end < 0 else end + len(cm.BLOCK_END)
    if token == cm.SLASH:
        return _slash_end(source, start, opened)
    return _quoted_end(source, start)


def _brace_end(source: bytes, start: int) -> int | None:
    """Match nested object literals without ending an expression inside a string."""
    cursor: int | None = start + 1
    depth = 1
    while cursor is not None and (match := cm.EXPRESSION_TOKEN.search(source, cursor)):
        token = match[0]
        if token == cm.BRACE:
            depth += 1
        elif token == cm.END_BRACE:
            depth -= 1
            if not depth:
                return match.end()
        elif token not in cm.BRACKETS:
            cursor = _token_end(source, match.start(), token, start + 1)
            continue
        cursor = match.end()
    return None


def _top_level(source: bytes, start: int, end: int) -> bytes:
    """The expression with all inside its brackets, strings, comments and
    regular expressions blanked, so a keyword found in it is its own."""
    shown = bytearray(source[start:end].translate(cm.MASK))
    cursor: int | None = start
    depth = 0
    while cursor is not None and cursor < end:
        match = cm.EXPRESSION_TOKEN.search(source, cursor, end)
        if not depth:
            stop = match.start() if match else end
            shown[cursor - start : stop - start] = source[cursor:stop]
        if match is None:
            break
        token = match[0]
        if token not in cm.BRACKETS:
            cursor = _token_end(source, match.start(), token, start)
            continue
        depth += 1 if token in cm.OPENERS else -1
        if depth == int(token in cm.OPENERS):
            shown[match.start() - start] = token[0]
        cursor = match.end()
    return bytes(shown)


def _svelte_spans(source: bytes, start: int, end: int, block: bytes) -> list[_Span]:
    """The code of a Svelte block's head, without the names it binds."""
    shown = _top_level(source, start, end)
    if block == cm.SVELTE_AWAIT:
        binding = cm.SVELTE_AWAIT_BINDING.search(shown)
        return [(start, start + binding.start() if binding else end)]
    if block != cm.SVELTE_EACH:
        return [(start, end)]
    # A cast can come first: `items as Item[] as item`.
    bindings = list(cm.SVELTE_EACH_BINDING.finditer(shown))
    if not bindings:
        return [(start, end)]
    spans = [(start, start + bindings[-1].start())]
    if key := cm.SVELTE_EACH_KEY.search(shown, bindings[-1].end()):
        spans.append((start + key.start(1), start + key.end(1)))
    return spans


def _skip_space(source: bytes, start: int) -> int:
    match = cm.SPACE.match(source, start)
    return match.end() if match else start


def _vue_expression(key: bytes) -> bool:
    # A slot's value names what the slot hands over: a binding, no code.
    return key.startswith(cm.VUE_DIRECTIVE_PREFIXES) and not key.startswith(cm.VUE_SLOT)


def _tag(source: bytes, cursor: int, vue: bool, braces: bool) -> _Tag | None:
    """Read a tag's attributes from after its name; None if it never ends."""
    attributes: dict[bytes, _Span] = {}
    expressions: list[_Span] = []
    after: int | None = cursor
    while after is not None and after < len(source):
        cursor = _skip_space(source, after)
        if source.startswith(cm.CLOSE, cursor):
            return _Tag(cursor + 1, attributes, expressions, False)
        if source.startswith(cm.SELF_CLOSE, cursor):
            return _Tag(cursor + 2, attributes, expressions, True)
        if not source.startswith(cm.BRACE, cursor):
            after = _attribute(source, cursor, vue, attributes, expressions)
            continue
        after = _brace_end(source, cursor) if braces else None
        if after is not None and not vue:
            expressions.append((cursor + 1, after - 1))
    return None


def _attribute(
    source: bytes,
    cursor: int,
    vue: bool,
    attributes: dict[bytes, _Span],
    expressions: list[_Span],
) -> int | None:
    """Record the attribute at `cursor`; where to read on, a `{...}` value
    being left to the tag. None where there is no attribute."""
    if not (match := cm.ATTRIBUTE.match(source, cursor)):
        return None
    key = match[0].lower()
    cursor = _skip_space(source, match.end())
    if not source.startswith(cm.EQUALS, cursor):
        attributes[key] = (cursor, cursor)
        return cursor
    cursor = _skip_space(source, cursor + 1)
    if source.startswith(cm.BRACE, cursor):
        return cursor
    if quote := cm.QUOTE.match(source, cursor):
        start, end = quote.end(), source.find(quote[0], quote.end())
        if end < 0:
            return None
        attributes[key] = (start, end)
        if vue and _vue_expression(key):
            loop = cm.VUE_LOOP_SOURCE.search(source, start, end)
            expressions.append(
                (loop.end() if loop and key == cm.VUE_FOR else start, end)
            )
        return end + 1
    if not (value := cm.UNQUOTED_VALUE.match(source, cursor)):
        return None
    attributes[key] = value.span()
    return value.end()


def _script(source: bytes, tag: _Tag) -> bool:
    def value(key: bytes) -> bytes:
        start, end = tag.attributes.get(key, (0, 0))
        return source[start:end].lower()

    return (
        cm.SOURCE not in tag.attributes
        and value(cm.LANGUAGE) in cm.SCRIPT_LANGUAGES
        and value(cm.TYPE) in cm.SCRIPT_TYPES
    )


class _ComponentView:
    """The bytes of a component with its markup and styles blanked."""

    __slots__ = ("source", "suffix", "vue", "view", "templates", "braces")

    def __init__(self, source: bytes, suffix: str) -> None:
        self.source = source
        self.suffix = suffix
        self.vue = suffix == cs.EXT_VUE
        self.view = bytearray(source.translate(cm.MASK))
        # The Vue `<template>` elements around the cursor.
        self.templates = 0
        # Off once an expression never ends: the scripts after it still count,
        # and no later brace is searched to the end of the file again.
        self.braces = True

    def _keep(self, start: int, end: int, value: bool = False) -> None:
        """Show a span as statements of its own, or as the `value` it is."""
        if start >= end:
            return
        source, mark = self.source, start - 1
        if value and cm.STATEMENT_START.match(source, start, end):
            while source[mark] in cm.NEWLINES:
                mark -= 1
            self.view[mark] = cm.OPERATOR
        elif source[mark] not in cm.NEWLINES:
            self.view[mark] = cm.SEPARATOR
        self.view[start:end] = source[start:end]
        if source[end] not in cm.NEWLINES:
            self.view[end] = cm.SEPARATOR

    def read(self) -> bytes:
        cursor: int | None = 0
        if self.suffix == cs.EXT_ASTRO:
            cursor = self._frontmatter()
        while cursor is not None and (marker := cm.MARKER.search(self.source, cursor)):
            read = self._expression if marker[0] == cm.BRACE else self._markup
            cursor = read(marker.start())
        return bytes(self.view)

    def _frontmatter(self) -> int | None:
        source = self.source
        if not (opening := cm.FRONTMATTER_OPEN.match(source)):
            return 0
        if not (closing := cm.FRONTMATTER.search(source, opening.end())):
            return None
        start, end = opening.end(), closing.start()
        self.view[start:end] = source[start:end]
        self.view[end] = cm.SEPARATOR
        return closing.end()

    def _expression(self, pos: int) -> int:
        """Show the `{...}` or `{{...}}` at `pos`; where to read on."""
        source = self.source
        start = pos + 1
        if not self.braces or (
            self.vue and not (self.templates and source.startswith(cm.VUE_OPEN, pos))
        ):
            return start
        start += int(self.vue)
        if (end := _brace_end(source, start - 1)) is None:
            self.braces = False
            return start
        if self.vue:
            if source.startswith(cm.VUE_CLOSE, end - 1):
                self._keep(start, end - 1, value=True)
            return end + 1
        block = b""
        if self.suffix == cs.EXT_SVELTE and source[start] in cm.SVELTE_BLOCK_MARKERS:
            if not (control := cm.SVELTE_CONTROL.match(source, start)):
                return end
            start, block = control.end(), control[0].rstrip()
        for span in _svelte_spans(source, start, end - 1, block):
            self._keep(*span, value=True)
        return end

    def _markup(self, pos: int) -> int | None:
        """Read the comment or tag at `pos`; where to read on, None at the end."""
        source = self.source
        if source.startswith(cm.COMMENT, pos):
            close = source.find(cm.COMMENT_END, pos + 1)
            return None if close < 0 else close + len(cm.COMMENT_END)
        if not (name := cm.TAG.match(source, pos)):
            return pos + 1
        if (tag := _tag(source, name.end(), self.vue, self.braces)) is None:
            self.braces = False
            return name.end()
        key = name[2].lower()
        if name[1]:
            if self.vue and key == cm.TEMPLATE and self.templates:
                self.templates -= 1
        elif key in cm.RAW_CLOSE:
            return self._raw(key, tag)
        else:
            self._element(name, tag)
        return tag.end

    def _raw(self, key: bytes, tag: _Tag) -> int | None:
        if tag.closed:
            return tag.end
        if not (close := cm.RAW_CLOSE[key].search(self.source, tag.end)):
            return None
        if key == cm.SCRIPT and not self.templates and _script(self.source, tag):
            self._keep(tag.end, close.start())
        return close.end()

    def _element(self, name: re.Match[bytes], tag: _Tag) -> None:
        if self.vue and name[2].lower() == cm.TEMPLATE and not tag.closed:
            self.templates += 1
        if self.vue and not self.templates:
            return
        if cm.COMPONENT_TAG.fullmatch(name[2]):
            self._keep(*name.span(2))
        for span in tag.expressions:
            self._keep(*span, value=True)


def component_source(source: bytes, suffix: str) -> bytes:
    """Blank markup and styles. Use delimiters as statement separators.

    The script and template use the same module bindings. No generated
    wrapper shifts a site or becomes a fictitious caller in the graph.
    """
    if suffix not in cs.COMPONENT_EXTENSIONS:
        return source
    return _ComponentView(source, suffix).read()
