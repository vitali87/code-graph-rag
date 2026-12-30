"""What the graph says of Python's standard library.

Read from `py_stdlib.txt`, which `scripts/generate_python_stdlib.py` writes
from the CPython releases cgr supports, and never from the interpreter cgr
runs in: the same repository gives the same graph on Python 3.12 and 3.14, on
Linux and on Windows, and the Rust engine, which has no interpreter, can read
the same table.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path
from typing import NamedTuple

from .. import constants as cs


class _ClassLine(NamedTuple):
    bases: tuple[str, ...]
    names: frozenset[str]


class StdlibTable(NamedTuple):
    releases: tuple[str, ...]
    # Every module by its dotted path, those of each other platform included.
    modules: frozenset[str]
    # The modules whose name their package binds to something else:
    # `unittest.main` is a class to whoever imports it from `unittest`.
    bound: frozenset[str]
    classes: dict[str, _ClassLine]
    # The other paths a class is imported by.
    aliases: dict[str, str]


@cache
def stdlib_table() -> StdlibTable:
    releases: tuple[str, ...] = ()
    modules: set[str] = set()
    bound: set[str] = set()
    classes: dict[str, _ClassLine] = {}
    aliases: dict[str, str] = {}
    text = (Path(__file__).parent / cs.PY_STDLIB_TABLE_FILE).read_text(
        encoding=cs.ENCODING_UTF8
    )
    for line in text.splitlines():
        kind, *fields = line.split(cs.PY_STDLIB_FIELD_SEPARATOR)
        match kind:
            case cs.PyStdlibLine.RELEASES:
                releases = tuple(fields[0].split())
            case cs.PyStdlibLine.MODULES:
                modules.update(_dotted(*fields))
            case cs.PyStdlibLine.BOUND:
                bound.update(_dotted(*fields))
            case cs.PyStdlibLine.CLASS:
                name, bases, names = fields
                classes[name] = _ClassLine(
                    tuple(bases.split()), frozenset(names.split())
                )
            case cs.PyStdlibLine.ALIAS:
                path, name = fields
                aliases[path] = name
    return StdlibTable(releases, frozenset(modules), frozenset(bound), classes, aliases)


def _dotted(package: str, names: str) -> list[str]:
    prefix = f"{package}{cs.SEPARATOR_DOT}" if package else ""
    return [f"{prefix}{name}" for name in names.split()]


def is_stdlib_path(dotted: str) -> bool:
    """Whether a dotted path starts in the standard library."""
    return dotted.partition(cs.SEPARATOR_DOT)[0] in stdlib_table().modules


def names_stdlib_module(dotted: str) -> bool:
    """Whether what a path in the standard library names is a module, to
    whoever imports its last name from the rest."""
    table = stdlib_table()
    return dotted in table.modules and dotted not in table.bound


@cache
def stdlib_class_members(path: str) -> frozenset[str] | None:
    """Every name a standard-library or builtin class has, its bases' too, by
    a path it is imported by (`unittest.TestCase`, `dict`). None for any other
    class, whose members nobody knows."""
    table = stdlib_table()
    path = path.removeprefix(cs.PY_BUILTINS_PREFIX)
    name = table.aliases.get(path, path)
    if name not in table.classes:
        return None
    members: set[str] = set()
    pending, seen = [name], {name}
    while pending:
        bases, names = table.classes[pending.pop()]
        members |= names
        pending += [base for base in bases if base not in seen]
        seen.update(bases)
    return frozenset(members)
