"""Parse a Lean file so one command the grammar cannot read costs only itself.

Lean's syntax is extensible, and tree-sitter-lean4 0.3.0 reads a subset of
it: no `termination_by`, no `mutual`, no attribute arguments such as
`grind =`, no subscripts in a name. A `.lean` file is one tree, and the
grammar's layout scanner stops closing blocks once the parser is recovering
from an error. The declaration that failed then runs on over the ones after
it, which are in the tree as its arguments and in no graph (issue #3838).

The scanner also measures a line that looks blank and holds spaces as an
indented line, with no error at all: the block above it runs on over the
next declaration's doc comment and attributes. So a file is always parsed
from a copy in which the white space of such lines stands at the end of the
line above them, where it means nothing.

A declaration is held by a tree when one starts at its keyword and ends
before the next command begins. The grammar reads a keyword as a name where
it needs one, so a bare `def` takes the `def after := 2` below it for its
name and binder, again with no error: a declaration read past its own
command has taken another for its own, and counts as lost.

When the whole-file tree loses a declaration, the file is parsed again from
a copy in which each top-level command stands alone. The copy has the same
length and keeps every newline, so lines and columns are unchanged, and it
never touches a comment. Each command is the first of these that, parsed on
its own before another command, declares what it should, ends where it
should, and leaves that other command whole, attribute and all:

- the command as written;
- its attribute arguments reduced to names (`@[simp, grind =]` keeps `simp`
  and `grind`), the modifiers the grammar lacks (`nonrec`) blanked, and its
  `termination_by` and `decreasing_by` clauses blanked;
- that, with each span the grammar reports as an error blanked;
- that, with a hole (`_`) where the declaration's last character was, when
  it was blanked: the body keeps what the grammar reads of it, and its span;
- its header with the body replaced by a hole (`:= _`), which keeps its
  name, parameters, type and span, and loses the calls its body made;
- its keyword and name alone;
- nothing: the command is blanked whole.

A command that declares nothing (`macro`, `syntax`, `#eval`, `example`)
must also parse without error, or it is blanked: it has nothing to index,
and an error in it is what hides the declarations after it. The parser's
recovery from an error is global, though, so commands that each stand alone
can still fail together. When a declaration is still lost with every
command made error-free, the commands between it and the last declaration
found that declare nothing and open no scope are blanked whole. The copy is
used only when it finds more declarations than the file as written.

Every form after the first must still run to the command's last written
character, so that what is blanked of a declaration never shortens it.

Commands are split by lexical rules, not by the tree: a line that starts in
the first column starts a command, unless it continues one (`termination_by`,
`where`, `|`), and so does an indented line that opens with a declaration
keyword (inside `mutual` or an indented `namespace`) or a scope command
(`end X`, `namespace X`, an `open` without `in`). A doc comment, an attribute
line and `open ... in` belong to the command after them; `#guard_msgs in def
f` on one line declares `f`. Nothing inside a syntax quotation starts a
command, and a header named by an antiquotation (`def $name`) declares
nothing: both are what a macro writes.

Lean's block comments nest and the grammar's do not, so the marks of a
comment nested in an ordinary block comment are blanked in every parse: code
commented out with its doc comments is not read as code.

A name is never cut. The characters of a name the grammar cannot lex (the
`₁` of `h₁`) stay in the copy as the small errors they are, and
`parsers.lean.utils` reads the name over them.
"""

from __future__ import annotations

import re
from typing import NamedTuple

from tree_sitter import Node, Parser, Tree

from ... import constants as cs

# What each byte of a file is, in the mask the splitter works from.
COMMENT = 0
CODE = 1
STRING = 2

_LINE_BREAKS = (0x0A, 0x0D)
_LINE_BREAK_BYTES = b"\r\n"
_SPACE_BYTES = b" \t"
_COMMENT_BYTE = bytes([COMMENT])
_CODE_BYTE = bytes([CODE])
_BLANK = 0x20
_HOLE = 0x5F  # _
_DEFINED_AS = b":="
_WHERE = b"where"
_HOLLOW_WHERE = b":= _"
_ENCODING_ERRORS = "surrogateescape"

_IDENT_REST = rb"[\w'!?\x80-\xff]"
_NOT_IN_NAME = rb"(?![\w'!?.\x80-\xff])"
_KEYWORD = (
    rb"(?:def|theorem|lemma|abbrev|instance|opaque|axiom|constant|structure"
    rb"|class[ \t]+inductive|class|inductive)"
)
_MODIFIER = (
    rb"(?:private|protected|public|noncomputable|partial|unsafe|scoped|local"
    rb"|meta|nonrec)"
)
_ATTRIBUTES = rb"(?:@\[[^\]\n]*\][ \t]*)"
# A declaration's opening: its attributes, its modifiers and its keyword.
# One named by an antiquotation (`def $name`) is a template in a syntax
# quotation, which the macro it is written in fills in: no declaration of
# the file, and no command of its own.
_HEADER = re.compile(
    rb"[ \t]*(?P<attributes>" + _ATTRIBUTES + rb"*)"
    rb"(?P<modifiers>(?:" + _MODIFIER + rb"[ \t]+)*)"
    rb"(?P<keyword>" + _KEYWORD + rb")" + _NOT_IN_NAME + rb"(?![ \t]*\$)"
)
# Modifiers Lean has and the grammar does not, which it cannot read past.
_MODIFIERS_THE_GRAMMAR_LACKS = re.compile(
    rb"(?<![\w'!?.\x80-\xff])nonrec" + _NOT_IN_NAME
)
# A line that is only attributes or only modifiers: the command is below it.
_PREFIX_LINE = re.compile(
    rb"[ \t]*(?:" + _ATTRIBUTES + rb"+|(?:" + _MODIFIER + rb"[ \t]*)+)[ \t\r]*$"
)
# `open Foo in`, `set_option x true in`: the command it applies to is next.
_ENDS_WITH_IN = re.compile(rb"(?<![\w'!?.\x80-\xff])in[ \t\r]*$")
# The same on one line: `#guard_msgs in def foo := 1`.
_IN_WORD = re.compile(rb"(?<![\w'!?.\x80-\xff])in[ \t]+")
# What a first-column line continues a command with, instead of starting one.
_CONTINUATION = re.compile(
    rb"(?:termination_by|decreasing_by|where|with|else|then|at"
    rb"|deriving(?![ \t]+instance))" + _NOT_IN_NAME + rb"|[|)\]}.,:<]"
    rb"|\xc2\xb7|\xe2\x9f\xa9"
)
_TRAILER = re.compile(rb"[ \t]*(?:termination_by|decreasing_by)" + _NOT_IN_NAME)
_SCOPE_COMMAND = re.compile(
    rb"(?:(?:public|private|noncomputable|meta)[ \t]+)*"
    rb"(?:namespace|section|end|open|import|export)" + _NOT_IN_NAME
)
_ATTRIBUTE_LIST = re.compile(rb"@\[([^\]\n]*)\]")
_DOTTED_NAME = re.compile(rf"[ \t]*({cs.LEAN_DOTTED_NAME_PATTERN})")
_NAME_CHARACTER = re.compile(f"[{cs.LEAN_ID_REST_CHARS}«»]")
_ATTRIBUTE_SEPARATORS = ", \t"
_NAME_WINDOW = 512
# A name as Lean reads one: a start character, then the rest. A subscript
# or a prime on its own (the `ₛ` of `=ₛ`) is no name.
_NAME_RUN = re.compile(f"[{cs.LEAN_ID_START_CHARS}][{cs.LEAN_ID_REST_CHARS}]*")
_GUILLEMET_OPEN = "\u00ab".encode()
_GUILLEMET_CLOSE = "\u00bb".encode()
_LEXICAL_START = re.compile(rb"--|/-|\"|'|r#*\"|" + _GUILLEMET_OPEN)
# A syntax quotation's opening: `(...)`, `(cat| ...)` or ``(...).
_QUOTATION_OPEN = re.compile(rb"`{1,2}\(")
# A line break, then lines that hold nothing, or white space alone.
_BLANK_LINES = re.compile(rb"\r?\n(?:[ \t]*\r?\n)+")
_WRITTEN = re.compile(rb"\S")
_NOT_COMMENT = re.compile(rb"[^" + re.escape(bytes([COMMENT])) + rb"]")
_COMMENT_EDGE = re.compile(rb"/-|-/")
_LINE_BREAK = re.compile(rb"[\r\n]")
_STRING_END = re.compile(rb"(?s:[^\"\\]|\\.)*\"")
_CHARACTER = re.compile(rb"'(?:\\[^\n][^'\n]*|[^'\\\n][\x80-\xbf]*)'")
_OPENERS = (b"(", b"[", b"{", b"\xe2\x9f\xa8")
_OPEN_PAREN = 0x28
_CLOSE_PAREN = 0x29
_CLOSERS = (b")", b"]", b"}", b"\xe2\x9f\xa9")
_PIPE = 0x7C

_DEFINITION_KEYWORDS = frozenset(
    {b"def", b"theorem", b"lemma", b"abbrev", b"instance", b"opaque", b"constant"}
)
_DECLARATION_TYPES = frozenset(
    {*cs.LEAN_FUNCTION_DEFINITION_TYPES, *cs.LEAN_TYPE_DEFINITION_TYPES}
)
_SCOPE_TYPES = frozenset(
    {
        cs.TS_LEAN_NAMESPACE,
        cs.TS_LEAN_SECTION,
        cs.TS_LEAN_END,
        cs.TS_LEAN_OPEN,
        cs.TS_LEAN_IMPORT,
        cs.TS_LEAN_EXPORT,
    }
)
# The commands a candidate is parsed before, to see whether they are left
# alone. The first opens with a modifier, which an operator left with
# nothing after it takes for its operand; the second with an attribute and a
# keyword, what a runaway body takes for its arguments.
_NEXT_COMMANDS = (
    b"\n\nprivate theorem cgrNextCommand : True := trivial\n"
    b"\n@[simp] theorem cgrLastCommand : True := trivial\n"
)
_NEXT_MODIFIER = _NEXT_COMMANDS.index(b"private")
_NEXT_KEYWORD = _NEXT_COMMANDS.index(b"theorem")
_LAST_ATTRIBUTE = _NEXT_COMMANDS.index(b"@")
_LAST_KEYWORD = _NEXT_COMMANDS.rindex(b"theorem")
_NEXT_COMMANDS_MASK = _CODE_BYTE * len(_NEXT_COMMANDS)
_ATTRIBUTED = frozenset({cs.TS_LEAN_DECLARATION})
_ERROR_ROUNDS = 4
_MUTUAL = cs.LEAN_KEYWORD_MUTUAL.encode()
_BARE_END = cs.TS_LEAN_END.encode()


class Command(NamedTuple):
    start: int
    end: int
    # Where the declaration's keyword is, counted from `start`; None for a
    # command that declares nothing.
    keyword: int | None


class LeanParse(NamedTuple):
    tree: Tree
    # The bytes the tree was parsed from: the file's own, or the copy of the
    # same length and lines in which each command stands alone.
    parsed: bytes


class _Check(NamedTuple):
    # What a command must still be when it stands alone: the declaration at
    # `keyword`, or the scope command at `scope`.
    keyword: int | None
    scope: int | None
    # Whether it must also parse without error.
    strict: bool
    # The byte the declaration must still run over, so that a form of it
    # keeps the span the command has as written; None for no such byte.
    reach: int | None = None


class _Opening(NamedTuple):
    # A declaration the source opens: which command it is, where its keyword
    # is, and where its command ends.
    command: int
    keyword: int
    end: int


def code_mask(source: bytes) -> bytearray:
    """One byte per byte of `source`: CODE, COMMENT, or STRING for a string
    or character literal. Block comments nest, as Lean's do."""
    mask = bytearray([CODE]) * len(source)
    position = 0
    while (found := _LEXICAL_START.search(source, position)) is not None:
        start = found.start()
        end, kind = _lexical_span(source, start, found.group())
        if kind != CODE:
            mask[start:end] = bytes([kind]) * (end - start)
        position = end
    return mask


def _lexical_span(source: bytes, start: int, opener: bytes) -> tuple[int, int]:
    # Where what `opener` starts at `start` ends, and what it is: CODE for
    # what only looks like a comment or a literal opening.
    size = len(source)
    if opener == _GUILLEMET_OPEN:
        # A quoted name may hold `/-`, `--` and quotes: it is code to its
        # closing guillemet, or to the end of an unclosed one.
        closer = source.find(_GUILLEMET_CLOSE, start)
        return (size if closer < 0 else closer + len(_GUILLEMET_CLOSE)), CODE
    if opener == b"--":
        end = source.find(b"\n", start)
        return (size if end < 0 else end), COMMENT
    if opener == b"/-":
        return _block_comment_end(source, start), COMMENT
    if opener == b'"':
        return _string_end(source, start + 1), STRING
    if _continues_name(source, start):
        # A prime (`x'`), or an `r` that ends a name before a string.
        return start + 1, CODE
    if opener == b"'":
        literal = _CHARACTER.match(source, start)
        return (start + 1, CODE) if literal is None else (literal.end(), STRING)
    return _raw_string_end(source, start, opener), STRING


def _continues_name(source: bytes, position: int) -> bool:
    return bool(position > 0 and re.match(_IDENT_REST, source[position - 1 : position]))


def _block_comment_end(source: bytes, start: int) -> int:
    depth, position = 1, start + 2
    while depth and (edge := _COMMENT_EDGE.search(source, position)) is not None:
        depth += 1 if edge.group() == b"/-" else -1
        position = edge.end()
    return position if not depth else len(source)


def _string_end(source: bytes, position: int) -> int:
    closed = _STRING_END.match(source, position)
    return len(source) if closed is None else closed.end()


def _raw_string_end(source: bytes, start: int, opener: bytes) -> int:
    closing = b'"' + b"#" * (len(opener) - 2)
    end = source.find(closing, start + len(opener))
    return len(source) if end < 0 else end + len(closing)


def _lines(source: bytes, start: int, end: int) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    position = start
    while position < end:
        newline = source.find(b"\n", position, end)
        line_end = end if newline < 0 else newline
        spans.append((position, line_end))
        position = line_end + 1
    return spans


def _code_of(source: bytes, mask: bytearray, start: int, end: int) -> bytes:
    # The line with everything that is not code blanked.
    return bytes(
        source[index] if mask[index] == CODE else _BLANK for index in range(start, end)
    )


def _first_code(source: bytes, mask: bytearray, start: int, end: int) -> int | None:
    index = mask.find(_CODE_BYTE, start, end)
    while index >= 0:
        if not source[index : index + 1].isspace():
            return index
        index = mask.find(_CODE_BYTE, index + 1, end)
    return None


def _in_written_string(text: bytes, mask: bytes | bytearray, position: int) -> bool:
    # Whether `position` is inside a string literal that is still there: one
    # that was blanked is spaces from its opening quote on.
    if mask[position] != STRING:
        return False
    opening = (
        max(
            mask.rfind(_CODE_BYTE, 0, position),
            mask.rfind(_COMMENT_BYTE, 0, position),
        )
        + 1
    )
    return text[opening] != _BLANK


def _unnested(text: bytes, mask: bytearray) -> bytes:
    """`text` with the marks of each comment nested in a block comment
    blanked. Lean's block comments nest, doc comments' too, and the
    grammar's end at the first `-/`: code commented out with its doc
    comments would be read as code, and so would an example written in a
    doc comment after a nested one, while the declaration the doc comment
    documents was lost after it. The docstring then reads the nested
    comment without its two marks. `text` itself is returned when there is
    nothing to blank."""
    work: bytearray | None = None
    for start in _block_comment_starts(text, mask):
        end = _block_comment_end(text, start)
        inner = [
            edge.start()
            for edge in _COMMENT_EDGE.finditer(text, start + 2, max(start + 2, end - 2))
        ]
        if not inner:
            continue
        if work is None:
            work = bytearray(text)
        for mark in inner:
            work[mark : mark + 2] = b"  "
    return text if work is None else bytes(work)


def _block_comment_starts(text: bytes, mask: bytearray) -> list[int]:
    # Where each outermost block comment opens. A run of comment in the mask
    # is comments one after another, each read as the lexer reads it.
    starts: list[int] = []
    position, size = 0, len(text)
    while (run := mask.find(_COMMENT_BYTE, position)) >= 0:
        run_end = _NOT_COMMENT.search(mask, run)
        limit = size if run_end is None else run_end.start()
        position = run
        while position < limit:
            if text.startswith(b"/-", position):
                starts.append(position)
                position = _block_comment_end(text, position)
            else:
                newline = text.find(b"\n", position, limit)
                position = limit if newline < 0 else newline + 1
        position = max(position, limit)
    return starts


def _settled(text: bytes, mask: bytes | bytearray) -> bytes:
    """`text` with the white space of each blank line moved to the end of
    the line above it: the same bytes at the same lines and columns, and no
    line that looks blank and is measured as indented. A comment and a
    string literal are left as written; `text` itself is returned when
    nothing moves."""
    work: bytearray | None = None
    for found in _BLANK_LINES.finditer(text):
        start, end = found.span()
        run = found.group()
        spaces = run.translate(None, _LINE_BREAK_BYTES)
        if (
            not spaces
            or mask.find(_COMMENT_BYTE, start, end) >= 0
            or _in_written_string(text, mask, start)
        ):
            continue
        if work is None:
            work = bytearray(text)
        work[start:end] = spaces + run.translate(None, _SPACE_BYTES)
    return text if work is None else bytes(work)


def _starts_command(source: bytes, mask: bytearray, start: int, end: int) -> bool:
    line = source[start:end]
    indent = len(line) - len(line.lstrip(b" \t"))
    if indent == len(line):
        return False
    if mask[start + indent] != CODE:
        # A doc comment opens the command it documents.
        return indent == 0 and line.startswith(b"/--")
    if indent == 0:
        return _CONTINUATION.match(line) is None
    header = _HEADER.match(line)
    if header is not None:
        return mask[start + header.start("keyword")] == CODE
    # `end X` and `namespace X` under an indented scope. `open ... in` is
    # also a term and a tactic, so only an `open` that applies to what
    # follows it on its own is one.
    return (
        _SCOPE_COMMAND.match(line, indent) is not None
        and _ENDS_WITH_IN.search(_code_of(source, mask, start, end)) is None
    )


def _is_prefix(code: bytes) -> bool:
    # Whether a command's opening line leaves the command itself for a line
    # below: a doc comment, attributes or modifiers alone, or `... in`.
    return bool(
        not code.strip() or _PREFIX_LINE.match(code) or _ENDS_WITH_IN.search(code)
    )


def _keyword_offset(source: bytes, mask: bytearray, start: int, end: int) -> int | None:
    for line_start, line_end in _lines(source, start, end):
        first = _first_code(source, mask, line_start, line_end)
        if first is None:
            continue
        header = _HEADER.match(source, line_start, line_end)
        if header is not None and header.start("keyword") >= first:
            return header.start("keyword") - start
        code = _code_of(source, mask, line_start, line_end)
        for found in _IN_WORD.finditer(code):
            after = _HEADER.match(source, line_start + found.end(), line_end)
            if after is not None and mask[after.start("keyword")] == CODE:
                return after.start("keyword") - start
        if not _is_prefix(code):
            return None
    return None


def quotations(source: bytes, mask: bytearray) -> list[tuple[int, int]]:
    """Where each outermost syntax quotation is: from its backtick to the
    parenthesis that closes it. What a macro writes inside one is code of the
    command it is written in, whatever it looks like."""
    spans: list[tuple[int, int]] = []
    position = 0
    while (found := _QUOTATION_OPEN.search(source, position)) is not None:
        start = found.start()
        if mask[start] != CODE or _continues_name(source, start):
            position = start + 1
            continue
        end = _closing_paren_end(source, mask, found.end() - 1)
        spans.append((start, end))
        position = end
    return spans


def _closing_paren_end(source: bytes, mask: bytearray, opening: int) -> int:
    # Just past the parenthesis of code that closes the one at `opening`, or
    # the end of the source when none does.
    depth = 0
    for index in range(opening, len(source)):
        if mask[index] != CODE:
            continue
        if source[index] == _OPEN_PAREN:
            depth += 1
        elif source[index] == _CLOSE_PAREN:
            depth -= 1
            if not depth:
                return index + 1
    return len(source)


def commands(source: bytes, mask: bytearray) -> list[Command]:
    """The file as its top-level commands, each from its first line to the
    next command's, so that together they are the whole file."""
    starts: list[int] = []
    prefixed = False
    quoted = quotations(source, mask)
    next_quote = 0
    for line_start, line_end in _lines(source, 0, len(source)):
        while next_quote < len(quoted) and quoted[next_quote][1] <= line_start:
            next_quote += 1
        if next_quote < len(quoted) and quoted[next_quote][0] < line_start:
            continue
        if not _starts_command(source, mask, line_start, line_end):
            continue
        if not prefixed:
            starts.append(line_start)
        prefixed = _is_prefix(_code_of(source, mask, line_start, line_end))
    if not starts or starts[0]:
        starts.insert(0, 0)
    ends = [*starts[1:], len(source)]
    return [
        Command(start, end, _keyword_offset(source, mask, start, end))
        for start, end in zip(starts, ends)
    ]


def _blank(buffer: bytearray, mask: bytearray, start: int, end: int) -> None:
    # Code and strings become spaces; line breaks and comments stay.
    for index in range(start, end):
        if buffer[index] not in _LINE_BREAKS and mask[index] != COMMENT:
            buffer[index] = _BLANK


def _starts_at(
    root: Node,
    offset: int,
    types: frozenset[str],
    limit: int | None = None,
    reach: int | None = None,
) -> bool:
    node = root.descendant_for_byte_range(offset, offset + 1)
    while node is not None and node.start_byte == offset:
        if node.is_named and node.type in types:
            return (limit is None or node.end_byte <= limit) and (
                reach is None or node.end_byte > reach
            )
        node = node.parent
    return False


def _keyword_at(root: Node, offset: int) -> bool:
    # Whether the word at `offset` is read as the keyword it is, not as a
    # name: the grammar reads a keyword as a name wherever it needs one.
    node = root.descendant_for_byte_range(offset, offset + 1)
    return node is not None and node.start_byte == offset and not node.is_named


def _declaration_at(
    root: Node, offset: int, limit: int | None = None, reach: int | None = None
) -> bool:
    """Whether a declaration starts at `offset` and, given a `limit`, ends
    by it; given a `reach`, past that byte."""
    return _starts_at(root, offset, _DECLARATION_TYPES, limit, reach)


def _openings(found: list[Command]) -> list[_Opening]:
    return [
        _Opening(index, command.start + command.keyword, command.end)
        for index, command in enumerate(found)
        if command.keyword is not None
    ]


def _next_written(text: bytes, mask: bytearray, start: int) -> int:
    # The first byte from `start` on that is neither white space nor a
    # comment; the text's end when there is none.
    position = start
    while (found := _WRITTEN.search(text, position)) is not None:
        position = found.start()
        if mask[position] != COMMENT:
            return position
        after = _NOT_COMMENT.search(mask, position)
        if after is None:
            break
        position = after.start()
    return len(text)


def _lost(
    root: Node, openings: list[_Opening], parsed: bytes, mask: bytearray
) -> list[int]:
    """The commands whose declaration `root`, a tree of `parsed`, does not
    hold: none starts at its keyword, or the one that does is read past
    where the next thing written after its command begins, and so has taken
    another command for its own."""
    return [
        opening.command
        for opening in openings
        if not _declaration_at(
            root, opening.keyword, _next_written(parsed, mask, opening.end)
        )
    ]


def _name_tails(text: bytes) -> bytearray:
    # One byte per byte of `text`: 1 where it is a character beyond ASCII in
    # a name, which the grammar may report as an error (the `₁` of `h₁`, all
    # of `ℕ`) and which is kept so that no name is cut. A symbol is no part
    # of a name: `←` and `∀` are errors like any other where they are one.
    tails = bytearray(len(text))
    if text.isascii():
        return tails
    decoded = text.decode(cs.ENCODING_UTF8, _ENCODING_ERRORS)
    offset = position = 0
    for found in _NAME_RUN.finditer(decoded):
        run = found.group()
        if run.isascii():
            continue
        offset += len(
            decoded[position : found.start()].encode(cs.ENCODING_UTF8, _ENCODING_ERRORS)
        )
        for character in run:
            width = len(character.encode(cs.ENCODING_UTF8, _ENCODING_ERRORS))
            if width > 1 or not character.isascii():
                tails[offset : offset + width] = b"\x01" * width
            offset += width
        position = found.end()
    return tails


def _error_spans(root: Node) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    stack = [root]
    while stack:
        node = stack.pop()
        if node.type == cs.TS_ERROR:
            spans.append((node.start_byte, node.end_byte))
        elif node.has_error:
            stack.extend(node.children)
    return spans


def _parses_cleanly(parser: Parser, text: bytes, mask: bytearray) -> bool:
    """Whether the command parses with no error but the characters of a name
    the grammar cannot lex."""
    root = parser.parse(_settled(text, mask)).root_node
    if not root.has_error:
        return True
    tails = _name_tails(text)
    stack = [root]
    while stack:
        node = stack.pop()
        if node.is_missing:
            return False
        if node.type == cs.TS_ERROR:
            # An error that is all name characters is a name the grammar cut.
            span = tails[node.start_byte : node.end_byte]
            if not span or 0 in span:
                return False
            continue
        if node.has_error:
            stack.extend(node.children)
    return True


def _stands_alone(parser: Parser, text: bytes, mask: bytearray, check: _Check) -> bool:
    """Whether the command keeps to itself: parsed before other commands, it
    is still what it should be, ends in its own lines, and those commands
    are still whole, from their first word on."""
    if check.strict and not _parses_cleanly(parser, text, mask):
        return False
    size = len(text)
    root = parser.parse(
        _settled(text + _NEXT_COMMANDS, bytes(mask) + _NEXT_COMMANDS_MASK)
    ).root_node
    if not (
        _keyword_at(root, size + _NEXT_MODIFIER)
        and _declaration_at(root, size + _NEXT_KEYWORD)
        and _starts_at(root, size + _LAST_ATTRIBUTE, _ATTRIBUTED)
        and _declaration_at(root, size + _LAST_KEYWORD)
    ):
        return False
    if check.keyword is not None and not _declaration_at(
        root, check.keyword, size + _NEXT_MODIFIER, check.reach
    ):
        return False
    return check.scope is None or _starts_at(root, check.scope, _SCOPE_TYPES)


def _without_errors(parser: Parser, text: bytes, mask: bytearray) -> bytes:
    """`text` with each span the grammar reports as an error blanked, parsed
    and blanked again while that finds more."""
    work = bytearray(text)
    for _ in range(_ERROR_ROUNDS):
        spans = _error_spans(parser.parse(_settled(bytes(work), mask)).root_node)
        if not spans:
            break
        before = bytes(work)
        tails = _name_tails(before)
        for start, end in spans:
            for index in range(start, end):
                if not tails[index]:
                    _blank(work, mask, index, index + 1)
        if work == before:
            break
    return bytes(work)


def _plain_attributes(text: bytes, mask: bytearray) -> bytes:
    """`text` with each attribute list reduced to what the grammar reads:
    names, strings and numbers. `@[simp, grind =]` keeps `simp` and `grind`."""
    work = bytearray(text)
    for found in _ATTRIBUTE_LIST.finditer(text):
        if mask[found.start()] != CODE:
            continue
        position = found.start(1)
        inner = found.group(1).decode(cs.ENCODING_UTF8, _ENCODING_ERRORS)
        for index, character in enumerate(inner):
            width = len(character.encode(cs.ENCODING_UTF8, _ENCODING_ERRORS))
            keep = (
                mask[position] == STRING
                or character in _ATTRIBUTE_SEPARATORS
                or _NAME_CHARACTER.match(character) is not None
                or (character == cs.SEPARATOR_DOT and _joins_names(inner, index))
            )
            if not keep:
                _blank(work, mask, position, position + width)
            position += width
    return bytes(work)


def _plain_modifiers(text: bytes, mask: bytearray, keyword: int) -> bytes:
    """`text` with the modifiers before `keyword` that the grammar has no
    rule for blanked: `nonrec theorem` is read as `theorem`."""
    work: bytearray | None = None
    for found in _MODIFIERS_THE_GRAMMAR_LACKS.finditer(text, 0, keyword):
        if mask[found.start()] != CODE:
            continue
        if work is None:
            work = bytearray(text)
        _blank(work, mask, found.start(), found.end())
    return text if work is None else bytes(work)


def _joins_names(text: str, index: int) -> bool:
    return (
        0 < index < len(text) - 1
        and _NAME_CHARACTER.match(text[index - 1]) is not None
        and _NAME_CHARACTER.match(text[index + 1]) is not None
    )


def _without_trailer(text: bytes, mask: bytearray, keyword: int) -> bytes:
    """`text` with its `termination_by` and `decreasing_by` clauses blanked:
    from the first line that opens with one, to the command's end."""
    for line_start, line_end in _lines(text, keyword, len(text)):
        if line_start <= keyword:
            continue
        first = _first_code(text, mask, line_start, line_end)
        if first is not None and _TRAILER.match(text, line_start, line_end):
            work = bytearray(text)
            _blank(work, mask, line_start, len(work))
            return bytes(work)
    return text


def _body_start(text: bytes, mask: bytearray, begin: int) -> tuple[int, bool] | None:
    """Where a declaration's body starts, after its header: at `:=`, at
    `where`, or at the first `|` that opens a line. With whether it is
    `where`, which has the room to be replaced by a body of its own."""
    depth = 0
    for position in range(begin, len(text)):
        if mask[position] != CODE:
            continue
        if text.startswith(_OPENERS, position):
            depth += 1
        elif text.startswith(_CLOSERS, position):
            depth = max(0, depth - 1)
        elif depth == 0 and (is_where := _body_opens_at(text, position)) is not None:
            return position, is_where
    return None


def _body_opens_at(text: bytes, position: int) -> bool | None:
    # Whether a body opens at `position`, outside any bracket: True for
    # `where`, False for `:=` or a `|` opening a line, None for neither.
    if text.startswith(_DEFINED_AS, position):
        return False
    if (
        text.startswith(_WHERE, position)
        and not _continues_name(text, position)
        and not re.match(_IDENT_REST, text[position + 5 : position + 6])
    ):
        return True
    if text[position] == _PIPE and _opens_line(text, position):
        return False
    return None


def _opens_line(text: bytes, position: int) -> bool:
    return not text[text.rfind(b"\n", 0, position) + 1 : position].strip()


def _last_written(text: bytes, mask: bytearray, begin: int) -> int:
    # The last byte from `begin` on that is neither a comment nor a space.
    for index in range(len(text) - 1, begin - 1, -1):
        if mask[index] != COMMENT and not text[index : index + 1].isspace():
            return index
    return -1


def _hollowed(
    text: bytes, mask: bytearray, keyword: int, is_definition: bool
) -> bytes | None:
    """The declaration with its body replaced by a hole, so that its header
    is all the grammar has to read. The hole stands where the body ended, so
    the declaration still spans its own lines."""
    found = _body_start(text, mask, keyword)
    if found is None:
        return None
    at, is_where = found
    last = _last_written(text, mask, at)
    hollow = bytearray(text)
    _blank(hollow, mask, at, len(hollow))
    if not is_definition:
        # A structure or an inductive type needs no body at all.
        return bytes(hollow)
    if last >= at + len(_DEFINED_AS) + 1:
        if any(byte in _LINE_BREAKS for byte in text[at : at + len(_DEFINED_AS)]):
            # A `|` alone on its line: `:=` would take the line break.
            return None
        hollow[at : at + len(_DEFINED_AS)] = _DEFINED_AS
        hollow[last] = _HOLE
        return bytes(hollow)
    if is_where:
        hollow[at : at + len(_HOLLOW_WHERE)] = _HOLLOW_WHERE
        return bytes(hollow)
    return None


def _name_end(text: bytes, begin: int) -> int | None:
    window = text[begin : begin + _NAME_WINDOW].decode(
        cs.ENCODING_UTF8, _ENCODING_ERRORS
    )
    found = _DOTTED_NAME.match(window)
    if found is None:
        return None
    return begin + len(found.group(0).encode(cs.ENCODING_UTF8, _ENCODING_ERRORS))


def _stubbed(
    text: bytes, mask: bytearray, keyword: int, is_definition: bool
) -> bytes | None:
    """The declaration as its modifiers, keyword and name alone, with a hole
    for a body where it needs one."""
    header = _HEADER.match(text, text.rfind(b"\n", 0, keyword) + 1)
    if header is None:
        return None
    name_end = _name_end(text, header.end())
    if name_end is None:
        return None
    last = _last_written(text, mask, name_end)
    stub = bytearray(text)
    _blank(stub, mask, 0, header.start("modifiers"))
    _blank(stub, mask, name_end, len(stub))
    if not is_definition:
        return bytes(stub)
    # ` := _`, with the hole as far along as the declaration ran.
    free = [
        index
        for index in range(name_end, len(text))
        if mask[index] != COMMENT and text[index] not in _LINE_BREAKS
    ]
    if len(free) < 5:
        return None
    stub[free[1]], stub[free[2]] = _DEFINED_AS
    stub[max(last, free[4])] = _HOLE
    return bytes(stub)


def _blanked(text: bytes, mask: bytearray) -> bytes:
    gone = bytearray(text)
    _blank(gone, mask, 0, len(gone))
    return bytes(gone)


class _Forms(NamedTuple):
    # A declaration's forms from the nearest to the source to the farthest,
    # and the last byte written of the nearest, which each must run over.
    forms: list[bytes]
    reach: int | None


def _weaker_forms(parser: Parser, text: bytes, mask: bytearray, keyword: int) -> _Forms:
    header = _HEADER.match(text, text.rfind(b"\n", 0, keyword) + 1)
    is_definition = (
        header is not None and header.group("keyword") in _DEFINITION_KEYWORDS
    )
    plain = _without_trailer(
        _plain_modifiers(_plain_attributes(text, mask), mask, keyword), mask, keyword
    )
    cleared = _without_errors(parser, plain, mask)
    last = _last_written(plain, mask, keyword)
    forms = [
        plain,
        cleared,
        # What clearing the errors left, ending where the declaration did:
        # the body keeps what the grammar can read of it, and its span.
        _ending_at(cleared, last),
        _hollowed(cleared, mask, keyword, is_definition),
        _hollowed(plain, mask, keyword, is_definition),
        _stubbed(plain, mask, keyword, is_definition),
    ]
    return _Forms(
        [form for form in forms if form is not None], last if last >= 0 else None
    )


def _ending_at(text: bytes, last: int) -> bytes | None:
    # `text` with a hole at `last`, where its declaration ran to before its
    # errors were blanked; None when nothing was blanked there.
    if last < 0 or text[last] != _BLANK:
        return None
    ended = bytearray(text)
    ended[last] = _HOLE
    return bytes(ended)


def _standing_alone(
    parser: Parser, text: bytes, mask: bytearray, command: Command, strict: bool
) -> bytes:
    """The command as written, or the nearest form of it that stands alone."""
    scope = None
    first = _first_code(text, mask, 0, len(text))
    if command.keyword is None and first is not None:
        scope = first if _SCOPE_COMMAND.match(text, first) else None
    # A command that declares nothing has nothing to lose by being blanked,
    # and an error left in it is what hides the declarations after it.
    check = _Check(command.keyword, scope, strict or command.keyword is None)
    if _stands_alone(parser, text, mask, check):
        return text
    if command.keyword is None:
        # What declares nothing as written must declare nothing still:
        # blanking the `$` of `def $name` would leave a declaration.
        forms = [
            form
            for form in (_without_errors(parser, text, mask),)
            if not _declares(parser, form, mask)
        ]
    else:
        forms, reach = _weaker_forms(parser, text, mask, command.keyword)
        check = check._replace(reach=reach)
    tried = {text}
    breaks = _line_breaks(text)
    for form in forms:
        if form in tried or _line_breaks(form) != breaks:
            # A form that moves a line break would put what follows it on
            # another line.
            continue
        tried.add(form)
        if _stands_alone(parser, form, mask, check):
            return form
    return _blanked(text, mask)


def _declares(parser: Parser, text: bytes, mask: bytearray) -> bool:
    # Whether `text`, parsed on its own, holds a declaration.
    stack = [parser.parse(_settled(text, mask)).root_node]
    while stack:
        node = stack.pop()
        if node.is_named and node.type in _DECLARATION_TYPES:
            return True
        stack.extend(node.children)
    return False


def _without_orphan_ends(
    parts: list[bytes], texts: list[bytes], masks: list[bytearray], codes: list[bytes]
) -> list[bytes]:
    """`parts` with the bare `end` that closes a blanked `mutual` blanked too.
    The grammar has no rule for `mutual`, which does not parse alone, so its
    line is blanked; the `end` left would close the section around the block,
    and take its `open`s with it."""
    effective = list(parts)
    blanked_mutual = False
    for index, code in enumerate(codes):
        if code == _MUTUAL:
            blanked_mutual = effective[index] != texts[index]
        elif blanked_mutual and code == _BARE_END:
            effective[index] = _blanked(texts[index], masks[index])
            blanked_mutual = False
    return effective


def _opens_scope(text: bytes, mask: bytearray) -> bool:
    # Whether a command is `namespace`, `section`, `end`, `open` and the
    # like, which the names of the declarations after it depend on.
    first = _first_code(text, mask, 0, len(text))
    return first is not None and _SCOPE_COMMAND.match(text, first) is not None


def _line_breaks(text: bytes) -> list[int]:
    return [found.start() for found in _LINE_BREAK.finditer(text)]


def _suspects(found: list[Command], lost: list[int]) -> set[int]:
    # The commands a loss can come from: the lost one, and those before it
    # back to the last declaration that was found.
    lost_set = set(lost)
    suspects: set[int] = set()
    for index in lost:
        suspects.add(index)
        before = index - 1
        while before >= 0 and (before in lost_set or found[before].keyword is None):
            suspects.add(before)
            before -= 1
        if before >= 0:
            suspects.add(before)
    return suspects


def _loses_less(lost: list[int], best_lost: list[int], unreadable: set[int]) -> bool:
    # Fewer declarations lost; or as many, but only ones no form of which
    # reads alone, where the other loses one that does. A file parsed whole
    # can read a fragment of an unreadable command as a declaration (the
    # `structure _root_` of `structure _root_.A.B`) and lose the readable one
    # after it: the same count, but the wrong one lost.
    if len(lost) != len(best_lost):
        return len(lost) < len(best_lost)
    return set(lost) <= unreadable and not set(best_lost) <= unreadable


def recover_lean(parser: Parser, source: bytes) -> LeanParse:
    """The file's tree, and the bytes it was parsed from: the file's own, but
    for the white space of its blank lines, unless a copy in which each
    command stands alone declares more."""
    mask = code_mask(source)
    settled = _settled(_unnested(source, mask), mask)
    tree = parser.parse(settled)
    found = commands(settled, mask)
    openings = _openings(found)
    best_lost = _lost(tree.root_node, openings, settled, mask)
    if not best_lost:
        return LeanParse(tree, settled)
    copy = _Copy(parser, mask, found, openings, LeanParse(tree, settled), best_lost)
    lost = copy.make_strict(copy.attempt())
    if lost:
        copy.isolate(lost)
    return copy.best


class _Copy:
    """The copy of a file in which each command stands alone, as it is
    changed, and the parse that loses the fewest declarations so far."""

    __slots__ = (
        "_parser",
        "_mask",
        "_found",
        "_openings",
        "_texts",
        "_masks",
        "_codes",
        "_parts",
        "best",
        "_best_lost",
    )

    def __init__(
        self,
        parser: Parser,
        mask: bytearray,
        found: list[Command],
        openings: list[_Opening],
        whole: LeanParse,
        whole_lost: list[int],
    ) -> None:
        # `whole` is the file parsed as it is, and what it loses.
        settled = whole.parsed
        self._parser = parser
        self._mask = mask
        self._found = found
        self._openings = openings
        self._texts = [settled[c.start : c.end] for c in found]
        self._masks = [mask[c.start : c.end] for c in found]
        self._codes = [
            _code_of(text, self._masks[index], 0, len(text)).strip()
            for index, text in enumerate(self._texts)
        ]
        self._parts = [
            _standing_alone(parser, self._texts[index], self._masks[index], c, False)
            for index, c in enumerate(found)
        ]
        self.best = whole
        self._best_lost = whole_lost

    def _keep_if_better(self, candidate: LeanParse, lost: list[int]) -> None:
        unreadable = {
            index
            for index, part in enumerate(self._parts)
            if part == _blanked(self._texts[index], self._masks[index])
        }
        if _loses_less(lost, self._best_lost, unreadable):
            self.best, self._best_lost = candidate, lost

    def attempt(self) -> list[int]:
        """Parse the copy as it now stands, keep it if it loses the fewest,
        and say what it loses."""
        parts = _without_orphan_ends(self._parts, self._texts, self._masks, self._codes)
        parsed = _settled(b"".join(parts), self._mask)
        candidate = self._parser.parse(parsed)
        lost = _lost(candidate.root_node, self._openings, parsed, self._mask)
        self._keep_if_better(LeanParse(candidate, parsed), lost)
        return lost

    def make_strict(self, lost: list[int]) -> list[int]:
        """Commands that stand alone can still fail together: the parser's
        recovery from an error is global. Make the ones around each loss
        parse without error, then every one."""
        strict: set[int] = set()
        for every in (False, True):
            if not lost:
                return lost
            around = (
                set(range(len(self._found))) if every else _suspects(self._found, lost)
            )
            suspects = around - strict
            if suspects:
                for index in suspects:
                    self._parts[index] = _standing_alone(
                        self._parser,
                        self._texts[index],
                        self._masks[index],
                        self._found[index],
                        True,
                    )
                strict |= suspects
                lost = self.attempt()
        return lost

    def isolate(self, lost: list[int]) -> None:
        """Then what stands between a loss and the declaration found before
        it, and declares nothing, has nothing to lose by going."""
        isolating = [
            index
            for index in _suspects(self._found, lost)
            if self._found[index].keyword is None
            and not _opens_scope(self._texts[index], self._masks[index])
        ]
        if isolating:
            for index in isolating:
                self._parts[index] = _blanked(self._texts[index], self._masks[index])
            self.attempt()


def parse_lean(parser: Parser, source: bytes) -> Tree:
    """The file's tree, re-parsed command by command only when that finds
    declarations the whole-file parse lost."""
    return recover_lean(parser, source).tree


def lost_lean_declarations(source: bytes, root: Node) -> int:
    """How many declarations the source opens that `root` does not hold."""
    mask = code_mask(source)
    found = commands(_settled(source, mask), mask)
    # What the tree was parsed from, which is not `source` where a command
    # was blanked. Outside the root there is nothing written.
    parsed = b"".join(
        (
            b" " * root.start_byte,
            root.text or b"",
            b" " * (len(source) - root.end_byte),
        )
    )
    if len(parsed) != len(source):
        parsed = source
    return len(_lost(root, _openings(found), parsed, mask))
