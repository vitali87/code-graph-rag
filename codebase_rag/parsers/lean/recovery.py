"""Parse a Lean file so one command the grammar cannot read costs only itself.

Lean's syntax is extensible, and tree-sitter-lean4 0.3.0 reads a subset of
it: no `termination_by`, no `mutual`, no attribute arguments such as
`grind =`, no subscripts in a name. A `.lean` file is one tree, and the
grammar's layout scanner stops closing blocks once the parser is recovering
from an error. The declaration that failed then runs on over the ones after
it, which are in the tree as its arguments and in no graph (issue #3838).

When the whole-file tree loses a declaration, the file is parsed again from
a copy in which each top-level command stands alone. The copy has the same
length and keeps every newline, so lines and columns are unchanged, and it
never touches a comment. Each command is the first of these that, parsed on
its own before another command, declares what it should and leaves that
other command alone:

- the command as written;
- its attribute arguments reduced to names (`@[simp, grind =]` keeps `simp`
  and `grind`), and its `termination_by` and `decreasing_by` clauses blanked;
- that, with each span the grammar reports as an error blanked;
- its header with the body replaced by a hole (`:= _`), which keeps its
  name, parameters, type and span, and loses the calls its body made;
- its keyword and name alone;
- nothing: the command is blanked whole.

A command that declares nothing (`macro`, `syntax`, `#eval`) must also
parse without error, or it is blanked: it has nothing to index, and an error
in it is what hides the declarations after it. The copy is used only when it
finds more declarations than the file as written.

Commands are split by lexical rules, not by the tree: a line that starts in
the first column starts a command, unless it continues one (`termination_by`,
`where`, `|`), and so does an indented line that opens with a declaration
keyword (inside `mutual` or an indented `namespace`). A doc comment, an
attribute line and `open ... in` belong to the command after them.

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

_NEWLINE = 0x0A
_LINE_BREAKS = (0x0A, 0x0D)
_BLANK = 0x20
_HOLE = 0x5F  # _
_DEFINED_AS = b":="
_WHERE = b"where"
_HOLLOW_WHERE = b":= _"
_ENCODING_ERRORS = "surrogateescape"

_IDENT_REST = rb"[\w'!?\x80-\xff]"
_NOT_IN_NAME = rb"(?![\w'!?.\x80-\xff])"
_KEYWORD = (
    rb"(?:def|theorem|lemma|abbrev|instance|opaque|axiom|structure"
    rb"|class[ \t]+inductive|class|inductive)"
)
_MODIFIER = (
    rb"(?:private|protected|public|noncomputable|partial|unsafe|scoped|local"
    rb"|meta|nonrec)"
)
_ATTRIBUTES = rb"(?:@\[[^\]\n]*\][ \t]*)"
# A declaration's opening: its attributes, its modifiers and its keyword.
_HEADER = re.compile(
    rb"[ \t]*(?P<attributes>" + _ATTRIBUTES + rb"*)"
    rb"(?P<modifiers>(?:" + _MODIFIER + rb"[ \t]+)*)"
    rb"(?P<keyword>" + _KEYWORD + rb")" + _NOT_IN_NAME
)
# A line that is only attributes or only modifiers: the command is below it.
_PREFIX_LINE = re.compile(
    rb"[ \t]*(?:" + _ATTRIBUTES + rb"+|(?:" + _MODIFIER + rb"[ \t]*)+)[ \t\r]*$"
)
# `open Foo in`, `set_option x true in`: the command it applies to is next.
_ENDS_WITH_IN = re.compile(rb"(?<![\w'!?.\x80-\xff])in[ \t\r]*$")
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
# Bytes of a name the grammar may not lex: what follows, or is followed by,
# an identifier character without a space between.
_NAME_TAIL = re.compile(
    rb"(?<=" + _IDENT_REST + rb")[\x80-\xff]+|[\x80-\xff]+(?=" + _IDENT_REST + rb")"
)
_LEXICAL_START = re.compile(rb"--|/-|\"|'|r#*\"")
_COMMENT_EDGE = re.compile(rb"/-|-/")
_STRING_END = re.compile(rb"(?s:[^\"\\]|\\.)*\"")
_CHARACTER = re.compile(rb"'(?:\\[^\n][^'\n]*|[^'\\\n][\x80-\xbf]*)'")
_OPENERS = (b"(", b"[", b"{", b"\xe2\x9f\xa8")
_CLOSERS = (b")", b"]", b"}", b"\xe2\x9f\xa9")
_PIPE = 0x7C

_DEFINITION_KEYWORDS = frozenset(
    {b"def", b"theorem", b"lemma", b"abbrev", b"instance", b"opaque"}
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
# The command a candidate is parsed before, to see whether it is left alone:
# an attribute and a keyword, what a runaway body takes for its arguments.
_NEXT_COMMAND = b"\n\n@[simp] theorem cgrNextCommand : True := trivial\n"
_NEXT_COMMAND_KEYWORD = _NEXT_COMMAND.index(b"theorem")
_ERROR_ROUNDS = 4
# The whole file is parsed at most this many times: as written, with each
# command standing alone, with the commands around a loss made error-free,
# and with every command made error-free.
_FILE_ROUNDS = 3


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


def code_mask(source: bytes) -> bytearray:
    """One byte per byte of `source`: CODE, COMMENT, or STRING for a string
    or character literal. Block comments nest, as Lean's do."""
    mask = bytearray([CODE]) * len(source)
    position, size = 0, len(source)
    while (found := _LEXICAL_START.search(source, position)) is not None:
        start = found.start()
        opener = found.group()
        kind = STRING
        if opener == b"--":
            end = source.find(b"\n", start)
            end = size if end < 0 else end
            kind = COMMENT
        elif opener == b"/-":
            end = _block_comment_end(source, start)
            kind = COMMENT
        elif opener == b'"':
            end = _string_end(source, start + 1)
        elif _continues_name(source, start):
            # A prime (`x'`), or an `r` that ends a name before a string.
            position = start + 1
            continue
        elif opener == b"'":
            literal = _CHARACTER.match(source, start)
            if literal is None:
                position = start + 1
                continue
            end = literal.end()
        else:
            end = _raw_string_end(source, start, opener)
        mask[start:end] = bytes([kind]) * (end - start)
        position = end
    return mask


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
    for index in range(start, end):
        if mask[index] == CODE and not source[index : index + 1].isspace():
            return index
    return None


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
    return header is not None and mask[start + header.start("keyword")] == CODE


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
        if not _is_prefix(_code_of(source, mask, line_start, line_end)):
            return None
    return None


def commands(source: bytes, mask: bytearray) -> list[Command]:
    """The file as its top-level commands, each from its first line to the
    next command's, so that together they are the whole file."""
    starts: list[int] = []
    prefixed = False
    for line_start, line_end in _lines(source, 0, len(source)):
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


def _starts_at(root: Node, offset: int, types: frozenset[str]) -> bool:
    node = root.descendant_for_byte_range(offset, offset + 1)
    while node is not None and node.start_byte == offset:
        if node.is_named and node.type in types:
            return True
        node = node.parent
    return False


def _declaration_at(root: Node, offset: int) -> bool:
    return _starts_at(root, offset, _DECLARATION_TYPES)


def _name_tails(text: bytes) -> bytearray:
    # One byte per byte of `text`: 1 where it is part of a name the grammar
    # may report as an error, which is kept so that no name is cut.
    tails = bytearray(len(text))
    for found in _NAME_TAIL.finditer(text):
        tails[found.start() : found.end()] = b"\x01" * (found.end() - found.start())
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


def _parses_cleanly(parser: Parser, text: bytes) -> bool:
    """Whether the command parses with no error but the characters of a name
    the grammar cannot lex."""
    root = parser.parse(text).root_node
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


def _stands_alone(parser: Parser, text: bytes, check: _Check) -> bool:
    """Whether the command keeps to itself: parsed before another command, it
    is still what it should be and that command is still found."""
    if check.strict and not _parses_cleanly(parser, text):
        return False
    root = parser.parse(text + _NEXT_COMMAND).root_node
    if not _declaration_at(root, len(text) + _NEXT_COMMAND_KEYWORD):
        return False
    if check.keyword is not None and not _declaration_at(root, check.keyword):
        return False
    return check.scope is None or _starts_at(root, check.scope, _SCOPE_TYPES)


def _without_errors(parser: Parser, text: bytes, mask: bytearray) -> bytes:
    """`text` with each span the grammar reports as an error blanked, parsed
    and blanked again while that finds more."""
    work = bytearray(text)
    for _ in range(_ERROR_ROUNDS):
        spans = _error_spans(parser.parse(bytes(work)).root_node)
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
    position, size = begin, len(text)
    while position < size:
        if mask[position] != CODE:
            position += 1
            continue
        if text.startswith(_OPENERS, position):
            depth += 1
        elif text.startswith(_CLOSERS, position):
            depth = max(0, depth - 1)
        elif depth == 0:
            if text.startswith(_DEFINED_AS, position):
                return position, False
            if (
                text.startswith(_WHERE, position)
                and not _continues_name(text, position)
                and not re.match(_IDENT_REST, text[position + 5 : position + 6])
            ):
                return position, True
            if text[position] == _PIPE and _opens_line(text, position):
                return position, False
        position += 1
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


def _weaker_forms(
    parser: Parser, text: bytes, mask: bytearray, keyword: int
) -> list[bytes]:
    # A declaration's forms from the nearest to the source to the farthest.
    header = _HEADER.match(text, text.rfind(b"\n", 0, keyword) + 1)
    is_definition = (
        header is not None and header.group("keyword") in _DEFINITION_KEYWORDS
    )
    plain = _without_trailer(_plain_attributes(text, mask), mask, keyword)
    cleared = _without_errors(parser, plain, mask)
    forms = [
        plain,
        cleared,
        _hollowed(cleared, mask, keyword, is_definition),
        _hollowed(plain, mask, keyword, is_definition),
        _stubbed(plain, mask, keyword, is_definition),
    ]
    return [form for form in forms if form is not None]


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
    if _stands_alone(parser, text, check):
        return text
    if command.keyword is None:
        forms = [_without_errors(parser, text, mask)]
    else:
        forms = _weaker_forms(parser, text, mask, command.keyword)
    tried = {text}
    for form in forms:
        if form in tried:
            continue
        tried.add(form)
        if _stands_alone(parser, form, check):
            return form
    return _blanked(text, mask)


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


def recover_lean(parser: Parser, source: bytes) -> LeanParse:
    """The file's tree, and the bytes it was parsed from: the file's own
    unless a copy in which each command stands alone declares more."""
    tree = parser.parse(source)
    if not tree.root_node.has_error:
        return LeanParse(tree, source)
    mask = code_mask(source)
    found = commands(source, mask)
    declaring = [index for index, c in enumerate(found) if c.keyword is not None]

    def lost_in(root: Node) -> list[int]:
        return [
            index
            for index in declaring
            if not _declaration_at(
                root, found[index].start + (found[index].keyword or 0)
            )
        ]

    best = LeanParse(tree, source)
    fewest_lost = len(lost_in(tree.root_node))
    if not fewest_lost:
        return best
    texts = [source[c.start : c.end] for c in found]
    masks = [mask[c.start : c.end] for c in found]
    parts = [
        _standing_alone(parser, texts[index], masks[index], command, False)
        for index, command in enumerate(found)
    ]
    strict: set[int] = set()
    for round_number in range(_FILE_ROUNDS):
        parsed = b"".join(parts)
        candidate = parser.parse(parsed)
        lost = lost_in(candidate.root_node)
        if len(lost) < fewest_lost:
            best, fewest_lost = LeanParse(candidate, parsed), len(lost)
        if not lost:
            break
        # Commands that stand alone can still fail together. Make the ones
        # around each loss parse without error, then every one.
        suspects = (
            _suspects(found, lost) if round_number == 0 else set(range(len(found)))
        ) - strict
        if not suspects:
            break
        for index in suspects:
            parts[index] = _standing_alone(
                parser, texts[index], masks[index], found[index], True
            )
        strict |= suspects
    return best


def parse_lean(parser: Parser, source: bytes) -> Tree:
    """The file's tree, re-parsed command by command only when that finds
    declarations the whole-file parse lost."""
    return recover_lean(parser, source).tree


def lost_lean_declarations(source: bytes, root: Node) -> int:
    """How many declarations the source opens that `root` does not hold."""
    mask = code_mask(source)
    return sum(
        not _declaration_at(root, command.start + command.keyword)
        for command in commands(source, mask)
        if command.keyword is not None
    )
