"""Preprocessor macros that change how many arguments a call passes."""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator, Mapping

from tree_sitter import Node

from ... import constants as cs
from ..utils import safe_decode_text

_CONTINUED_LINE = re.compile(r"\\\r?\n")
_DEFINE = re.compile(
    r"^[ \t]*#[ \t]*define[ \t]+(\w+)(?:\([^)\n]*\))?[ \t]*([^\r\n]*)", re.MULTILINE
)
_COMMENT = re.compile(r"/\*.*?\*/|//.*")
_NAME = re.compile(r"[A-Za-z_]\w*")
_VARIADIC = "__VA_ARGS__"
# Listed among the names a macro is replaced with when its text can stand for
# no argument or for several.
_MANY = ","

# The names each macro of a file is replaced with.
MacroNames = Mapping[str, frozenset[str]]


def _stands_for_many(text: str) -> bool:
    if not text or _VARIADIC in text:
        return True
    depth = 0
    for char in text:
        depth += (char == cs.CHAR_PAREN_OPEN) - (char == cs.CHAR_PAREN_CLOSE)
        if char == _MANY and not depth:
            return True
    return False


def macro_names(source: str) -> MacroNames:
    """The macros a file defines, with the names each may expand to."""
    found: dict[str, frozenset[str]] = {}
    for name, body in _DEFINE.findall(_CONTINUED_LINE.sub(" ", source)):
        text = _COMMENT.sub(" ", body).strip()
        names = frozenset(_NAME.findall(text))
        if _stands_for_many(text):
            names |= {_MANY}
        if names:
            # Each branch of an `#ifdef` may define it its own way.
            found[name] = found.get(name, frozenset()) | names
    return found


def count_changing(files: Iterable[MacroNames]) -> frozenset[str]:
    """The macros of `files` that may stand for no argument or for several."""
    users: dict[str, set[str]] = {}
    for macros in files:
        for name, names in macros.items():
            for used in names:
                users.setdefault(used, set()).add(name)
    found: set[str] = set()
    pending = [_MANY]
    while pending:
        fresh = users.get(pending.pop(), set()) - found
        found |= fresh
        pending.extend(fresh)
    return frozenset(found)


def argument_names(call: Node) -> Iterator[str]:
    """The names a call's arguments are made of when each may be a macro."""
    pending = [call]
    while pending:
        args = pending.pop().child_by_field_name(cs.FIELD_ARGUMENTS)
        for arg in args.named_children if args is not None else ():
            name: Node | None = arg
            if arg.type == cs.TS_CPP_CALL_EXPRESSION:
                pending.append(arg)
                name = arg.child_by_field_name(cs.FIELD_FUNCTION)
            if name is not None and name.type == cs.TS_CPP_IDENTIFIER:
                yield safe_decode_text(name) or ""
