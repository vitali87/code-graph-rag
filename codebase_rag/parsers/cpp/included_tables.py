"""Read quoted table fragments as data in their including unit (#3112)."""

import os
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from tree_sitter import Node, Parser

from ... import constants as cs
from ...tools.regex_worker import open_confined_regular_fd
from ..utils import safe_decode_text

_INCLUDE = b"#include"
_CONCATENATED_STRING = "concatenated_string"
_CONDITIONAL = re.compile(cs.CPP_PREPROC_CONDITIONAL_PATTERN)
_MAX_TABLE_BYTES = 8 * 1024 * 1024
_TABLE_DECL = b" _table[] = {\n"
_TABLE_END = b"\n};"
_COMMA = ","
_CONTINUATION = "\\\n"
_NAME = re.compile(r"\w+")
_BRACES = " {}\t\n,"
_NESTED = frozenset("(){}[]")
type MacroSlots = dict[str, tuple[tuple[int, int], ...]]


def include_literal(node: Node) -> Node | None:
    if node.type == cs.TS_PREPROC_INCLUDE:
        return next(
            (c for c in node.named_children if c.type == cs.TS_STRING_LITERAL), None
        )
    # Inside an initializer the C and C++ grammars recover '#include'
    # as an error followed by the literal, rather than preproc_include.
    if (
        node.type == cs.TS_ERROR
        and (literal := node.next_named_sibling)
        and (text := node.text)
        and b"".join(text.split()) == _INCLUDE
    ):
        # Consecutive directives can be recovered as concatenated strings.
        if literal.type == _CONCATENATED_STRING:
            literal = next(iter(literal.named_children), None)
        if literal and literal.type == cs.TS_STRING_LITERAL:
            return literal
    return None


def initializer_declaration(node: Node) -> Node | None:
    parent = node.parent
    while parent is not None and (
        parent.type in cs.CPP_PREPROC_CONDITIONAL_TYPES
        or parent.type
        in (cs.TS_ERROR, cs.TS_CPP_INITIALIZER_LIST, _CONCATENATED_STRING)
    ):
        parent = parent.parent
    if parent and parent.type == cs.CppNodeType.INIT_DECLARATOR:
        return parent
    return None


def define_macro(node: Node, macros: MacroSlots, aliases: dict[str, str]) -> None:
    """Map flat X-macro initializer fields to the arguments they reuse.

    A row can discard or reorder parameters. Expressions, token pasting
    and nested expansions are outside this small positional mapping.
    """
    name = safe_decode_text(node.child_by_field_name(cs.FIELD_NAME))
    value = safe_decode_text(node.child_by_field_name(cs.FIELD_VALUE))
    if not name or not value:
        return
    # A preprocessor body can include the carriage return on CRLF files.
    value = value.replace("\r\n", "\n").rstrip("\r")
    params = node.child_by_field_name(cs.FIELD_PARAMETERS)
    if params is None:
        if value.isidentifier() and name != value:
            aliases[name] = value
        return
    positions = {
        safe_decode_text(param): index
        for index, param in enumerate(params.named_children)
    }
    body = value.replace(_CONTINUATION, "").strip(_BRACES)
    if not _NESTED.isdisjoint(body):
        macros.pop(name, None)
        return
    macros[name] = tuple(
        (index, positions[token])
        for index, part in enumerate(body.split(_COMMA))
        if (token := part.strip()) in positions
    )


def dropped_parameters(define: Node) -> frozenset[int]:
    """The arguments a function-like macro takes and leaves out of its text."""
    params = define.child_by_field_name(cs.FIELD_PARAMETERS)
    value = safe_decode_text(define.child_by_field_name(cs.FIELD_VALUE)) or ""
    names = set(_NAME.findall(value))
    return frozenset(
        index
        for index, param in enumerate(params.named_children if params else ())
        if safe_decode_text(param) not in names
    )


@dataclass(slots=True)
class TableReader:
    root: Path
    source: Path
    parser: Parser
    ignored: Callable[[Path], bool]
    remaining: int = _MAX_TABLE_BYTES

    def key(self, literal: Node) -> str | None:
        name = (safe_decode_text(literal) or "")[1:-1]
        if not name or name.endswith(cs.C_EXTENSIONS + cs.CPP_EXTENSIONS):
            return None
        if Path(name).anchor or "\x00" in name:
            return None
        path = Path(os.path.normpath(self.source.parent / name))
        if not path.is_relative_to(self.root) or self.ignored(path):
            return None
        return path.relative_to(self.root).as_posix()

    def parse(self, key: str, owner: str | None) -> Node | None:
        fd = open_confined_regular_fd(self.root, key, self.remaining)
        if fd is None:
            return None
        try:
            with os.fdopen(fd, "rb") as stream:
                source = stream.read(self.remaining + 1)
        except OSError:
            return None
        if len(source) > self.remaining or b"\x00" in source:
            return None
        self.remaining -= len(source)
        if owner:
            # The grammars accept guards around a declaration, but guards
            # inside a brace list break the surrounding initializer.
            source = b"".join(
                line
                for line in source.splitlines(keepends=True)
                if not _CONDITIONAL.match(line)
            )
            source = owner.encode(cs.ENCODING_UTF8) + _TABLE_DECL + source + _TABLE_END
        return self.parser.parse(source).root_node
