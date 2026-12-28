"""What a Python module's names hold once it has run (issue #3931).

`handler = real_handler` at module level makes `handler()` a call of
`real_handler`, and `app = App()` makes `app()` one of `App.__call__`, as long
as nothing else binds the name. One walk of the module reads every binding,
so a call that names no variable costs a lookup.
"""

from __future__ import annotations

from collections.abc import Iterator
from enum import Enum, auto
from typing import NamedTuple

from tree_sitter import Node

from ... import constants as cs
from ..utils import safe_decode_text
from .ast_analyzer import binding_targets
from .utils import pattern_names


class Holds(Enum):
    ALIAS = auto()
    """What another name holds: `X = f`, `X = mod.f`."""
    INSTANCE = auto()
    """What a call returns: `X = App()`."""
    DEFINITION = auto()
    """The `def` or `class` of that name."""
    IMPORT = auto()
    UNKNOWN = auto()
    """Any other value, or one of several."""


class ModuleName(NamedTuple):
    holds: Holds
    # The name an alias copies or the callee an instance is made by.
    source: str = ""


_UNKNOWN = ModuleName(Holds.UNKNOWN)
_DEFINITIONS = frozenset({cs.TS_PY_FUNCTION_DEFINITION, cs.TS_PY_CLASS_DEFINITION})
# `import a.b` binds `a`, the same package however often it is imported.
_PACKAGE = ModuleName(Holds.IMPORT, cs.TS_PY_IMPORT_STATEMENT)
_INNER_SCOPES = cs.PY_COMPREHENSION_TYPES | {cs.TS_PY_LAMBDA}
# Statements hold the module's bindings. An expression binds only through a
# walrus, so without one a table of thousands of entries is not read.
_VALUES = frozenset(
    {
        cs.TS_PY_LIST,
        cs.TS_PY_TUPLE,
        cs.TS_PY_SET,
        cs.TS_PY_DICTIONARY,
        cs.TS_PY_STRING,
        cs.TS_PY_CALL,
    }
)


def module_names(root: Node) -> dict[str, ModuleName]:
    """Each name the module's own statements bind and what it holds, wherever
    in the module's control flow they stand. A name bound twice, declared
    `global` by a function or exposed to a later `import *` holds what cannot
    be told."""
    source = root.text or b""
    unread = _INNER_SCOPES
    if cs.PY_WALRUS_BYTES not in source:
        unread |= _VALUES
    names: dict[str, ModuleName] = {}
    bound_at: dict[str, int] = {}
    last_star = -1
    stack = [root]
    while stack:
        node = stack.pop()
        if held := _held_by(node):
            for name, whole in _bound(node):
                names[name] = _joined(names.get(name), held if whole else _UNKNOWN)
                bound_at[name] = node.start_byte
        last_star = max(last_star, _star_import_at(node))
        if node.type not in _DEFINITIONS:
            stack.extend(c for c in node.named_children if c.type not in unread)
    names.update(
        (name, _UNKNOWN) for name, start in bound_at.items() if start < last_star
    )
    if cs.PY_GLOBAL_BYTES in source:
        names.update(dict.fromkeys(_declared_global(root), _UNKNOWN))
    return names


def _joined(before: ModuleName | None, found: ModuleName) -> ModuleName:
    """What a name holds once another statement binds it too."""
    if before is None or before == found == _PACKAGE:
        return found
    return _UNKNOWN


def _star_import_at(node: Node) -> int:
    """Where an `import *` starts; -1 for any other node."""
    is_star = node.type == cs.TS_PY_IMPORT_FROM_STATEMENT and any(
        child.type == cs.TS_WILDCARD_IMPORT for child in node.named_children
    )
    return node.start_byte if is_star else -1


def _bound(statement: Node) -> Iterator[tuple[str, bool]]:
    """The names a statement binds, each with whether it takes the whole
    value rather than a part of it, as an unpacked one does."""
    for target in binding_targets(statement):
        for identifier in pattern_names(target):
            if name := safe_decode_text(identifier):
                yield name, target.type == cs.TS_PY_IDENTIFIER


def _held_by(node: Node) -> ModuleName | None:
    """What a statement leaves in the one name it binds; None when it binds
    nothing, as an annotation without a value does."""
    if node.type in _DEFINITIONS:
        return ModuleName(Holds.DEFINITION)
    if node.type == cs.TS_PY_IMPORT_STATEMENT and not any(
        child.type == cs.TS_PY_ALIASED_IMPORT for child in node.named_children
    ):
        return _PACKAGE
    if node.type in cs.PY_IMPORT_TYPES:
        return ModuleName(Holds.IMPORT)
    if node.type != cs.TS_PY_ASSIGNMENT:
        return _UNKNOWN
    value = node.child_by_field_name(cs.TS_FIELD_RIGHT)
    if value is None:
        return None
    # `A = B = f` leaves `f` in both.
    while value.type == cs.TS_PY_ASSIGNMENT:
        following = value.child_by_field_name(cs.TS_FIELD_RIGHT)
        if following is None:
            return _UNKNOWN
        value = following
    holds = Holds.ALIAS
    if value.type == cs.TS_PY_CALL:
        callee = value.child_by_field_name(cs.TS_FIELD_FUNCTION)
        if callee is None:
            return _UNKNOWN
        holds, value = Holds.INSTANCE, callee
    if value.type not in (cs.TS_PY_IDENTIFIER, cs.TS_PY_ATTRIBUTE):
        return _UNKNOWN
    return ModuleName(holds, safe_decode_text(value) or "")


def _declared_global(root: Node) -> set[str]:
    names: set[str] = set()
    stack = [root]
    while stack:
        node = stack.pop()
        if node.type == cs.TS_PY_GLOBAL_STATEMENT:
            names.update(
                name for c in node.named_children if (name := safe_decode_text(c))
            )
        else:
            stack.extend(node.named_children)
    return names
