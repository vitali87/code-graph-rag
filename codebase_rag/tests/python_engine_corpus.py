"""The Python engine's corpus: every Python source the tests write
(`written_snippets`, `written_import_snippets`), and sources built from the
pieces each definition's name and node properties are read from
(`generated_definition_sources`), from those a module's `__all__` and import
statements are (`generated_import_sources`), and whole projects whose files
import each other (`generated_project`).

`test_python_engine_definition_props.py` writes these sources to files and
holds what the Rust engine extracts from each (docs/reports/PHASE4_PYTHON.md,
step 4a) to what Python's pass 2 writes for it. The pieces aim at the
corners of the rules the engine ports: the string a docstring is and the ones
that are not, `__all__` in each form that decides `is_exported`, decorators
and the modifiers the highlights query reads, every parameter shape,
annotations, `typing.overload` stubs and the implementation that folds them,
the second names a class body binds its methods to, definitions in every
statement that can hold one, and names declared twice.
"""

from __future__ import annotations

import ast
import json
import random
from functools import cache
from pathlib import Path

from codebase_rag.parsers.python_layout import read_python_layout
from codebase_rag.python_engine import PythonProject

TESTS = Path(__file__).parent
# What a string literal of a test holds when it is a Python source that
# defines something: more than one line, and a word that starts a definition.
SNIPPET_MARKERS = ("def ", "class ")
# What one holds that imports something or lists what it exports.
IMPORT_MARKERS = ("import", "__all__")

NAMES = ("run", "helper", "Box", "make", "été", "_x", "__init__", "size", "__all__")
TYPES = ("int", "str", "'Box'", "list[int]", "A | None", "dict[str, Box]", "T")
DOCS = (
    "",
    '"""Does it."""\n',
    '"""\n    Spans\n\n      two lines.\n    """\n',
    "'single'\n",
    "r'''Raw \\d.'''\n",
    "b'bytes, no docstring'\n",
    "f'no docstring {x}'\n",
    "'joined' ' together'\n",
    "u'\\x41 \\u00e9 \\N{BULLET} \\101'\n",
    "'''\\\n  first line'''\n",
    "# a comment\n'after a comment'\n",
    "x = 1\n'not first'\n",
    "('in parentheses')\n",
    "'text'.strip()\n",
    "''\n",
    '"""tab\tand  \n\ttab"""\n',
)
PARAMETERS = (
    "",
    "a",
    "a, b",
    "a: int",
    "a=1",
    "a: int = 1",
    "*args",
    "**kwargs",
    "*args: int, **kwargs: str",
    "a, /, b",
    "a, *, b",
    "a, /, b: int = 2, *args, c, **kw",
    "a, # why\n    b",
    "(a, b)",
    "a: 'Box' = Box(1, b=[2]),",
)
RETURNS = ("", " -> int", " -> 'Box'", " -> list[int]", "  ->  A | None")
DECORATORS = (
    "@staticmethod\n",
    "@classmethod\n",
    "@property\n",
    "@size.setter\n",
    "@functools.cached_property\n",
    "@overload\n",
    "@typing.overload\n",
    "@app.route('/x', methods=['GET'])\n",
    "@dec  # noqa\n",
    "@ dec(1)(2)\n",
    "@abstractmethod\n",
    "@dataclass(frozen=True)\n",
)
IMPORTS = (
    "from typing import overload\n",
    "import typing\n",
    "import typing as t\n",
    "from typing import overload as o\n",
    "from typing_extensions import overload\n",
    "try:\n    from typing import overload\nexcept ImportError:\n    overload = None\n",
    "import functools\n",
    "from .box import *\n",
)
EXPORTS = (
    "__all__ = ['run', 'Box']\n",
    "__all__ = ('helper',)\n",
    "__all__ = ['run'] + ['make']\n",
    "__all__ = [name for name in names]\n",
    "__all__: list[str] = ['size']\n",
    "__all__ += ['été']\n",
    "__all__.append('run')\n",
    "__all__.extend(['_x', 'Box'])\n",
    "__all__.extend(other.__all__)\n",
    "__all__ = []\n",
    "__all__ = [*base, 'run']\n",
    "__all__ = other = ['make']\n",
    "del __all__\n",
    "if x:\n    __all__ = ['run']\n",
    "def __all__(): pass\n",
)
HOLDERS = (
    "if x:\n",
    "if TYPE_CHECKING:\n",
    "if x:\n    pass\nelif y:\n",
    "if x:\n    pass\nelse:\n",
    "for i in x:\n",
    "while x:\n",
    "try:\n    pass\nexcept E:\n",
    "try:\n    pass\nfinally:\n",
    "with x as y:\n",
    "async with x:\n",
    "match x:\n    case 1:\n        pass\n    case _:\n        pass\nif 1:\n",
)
STATEMENTS = (
    "pass\n",
    "x = 1\n",
    "return 1\n",
    "alias = run\n",
    "alias = other = run\n",
    "Box.make = run\n",
    "run = property(run)\n",
    "size = property(run, make)\n",
    "helper = staticmethod(helper)\n",
    "run = 1\n",
    "make: int = 2\n",
    "f = lambda a: a\n",
    "del run\n",
    "yield 1\n",
    "print('x')\n",
    "global Box\n",
    "import run\n",
    "run, make = 1, 2\n",
    "for run in x: pass\n",
    "exec('x')\n",
    "type Alias = int\n",
)
BASES = ("", "()", "(Box)", "(a.B, metaclass=M)", "(Generic[T])", "[T](Box)")
# What a source broken on purpose has in it.
DAMAGE = (
    "def (a): pass\n",
    "class : pass\n",
    "def run(:\n    pass\n",
    "class Box(\n",
    "x = = 1\n",
    "'''open\n",
    "  stray\n",
    "def run(a)\n    return\n",
    "@\ndef run(): pass\n",
    "else:\n    def helper(): pass\n",
)


# The names an `__all__` statement may speak of: the list, other names of it,
# and the builtins whose call is harmless until the module rebinds them.
LISTS = ("__all__", "__all__", "__all__", "_names", "_more", "list", "len")
SPELLED_LISTS = (
    "[]",
    "['a', 'b']",
    '["a", "été", # one\n "c"]',
    "('a',)",
    "(['a'])",
)
LIST_VALUES = (
    *SPELLED_LISTS,
    "[*__all__, 'x']",
    "['a' 'b']",
    "['a.b']",
    "['a\u093e']",
    "[u'a']",
    "list(_names)",
    "_names + ['a']",
    "__all__",
    "(_names)",
    "_names",
    "[n for n in __all__]",
    "{'a'}",
    "lambda: __all__",
    "lambda x=__all__.append('L'): x",
    "other.__all__",
    "(_more := __all__)",
    "sorted(__all__)",
)
# `{n}` and `{m}` are names of `LISTS`, `{v}` a value.
LIST_USES = (
    "{n} = {v}\n",
    "{n} = {v}\n",
    "{n} = {m} = {v}\n",
    "{n}: list[str] = {v}\n",
    "{n}: list[str]\n",
    "{n}, {m} = {v}, {v}\n",
    "{n} += {v}\n",
    "{n} += {v}\n",
    "{n} *= 2\n",
    "{n}.append('p')\n",
    "{n}.append('p')\n",
    "{n}.append(name)\n",
    "{n}.extend({v})\n",
    "{n}.extend({v})\n",
    "{n}.extend(['q'], # why\n)\n",
    "{n}.remove('a')\n",
    "{n}[0] = 'z'\n",
    "{n}[0].x = {m}\n",
    "ns.{n} = {v}\n",
    "del {n}\n",
    "del {n}, {m}\n",
    "del {n}[0]\n",
    "print({n})\n",
    "len({n})\n",
    "sorted({n}, key={m})\n",
    "size = len({n})\n",
    "other = {n}\n",
    "other = {n} or []\n",
    "other = ({n} + ['a'])\n",
    "other = {n} * -1\n",
    "assert {n}, {m}\n",
    "assert 'a' in {n}\n",
    "assert {n} == ['a', -1, (None, {m})]\n",
    "assert {n} < {m} <= [1] != {{'a': 1, **{n}}}\n",
    "assert {n} in [[], {{1: 2}}] and not {n}\n",
    "global {n}\n",
    "nonlocal {n}\n",
    "import {n}\n",
    "import a.b as {n}\n",
    "from m import {n}\n",
    "from m import x as {n}\n",
    "[{n}.append(x) for x in {m}]\n",
    "[({n} := [x]) for x in {m}]\n",
    "({n} := {v})\n",
    "'%s' % {n}\n",
    "f'{{{n}}}'\n",
    "call(*{n}, **{m})\n",
    "call({n}={m})\n",
    "{n}()\n",
)
_IN_FUNCTION = "def f():\n"
_IN_CLASS = "class C:\n"
LIST_HOLDERS = (
    "if x:\n",
    "if False:\n",
    "if 0:\n",
    "if {n}:\n",
    "while {n}:\n",
    "for x in {n}:\n",
    "for {n} in x:\n",
    "for {n}[0] in x:\n",
    "with f({n}) as {m}:\n",
    _IN_FUNCTION,
    _IN_FUNCTION,
    "def f({n}):\n",
    "def f(x={n}.append('d')):\n",
    "def f(x=(({n}.extend(['d'])))):\n",
    "@{n}.append\ndef f(x={n}.append('d')):\n",
    "def {n}():\n",
    "async def g(x=lambda y={n}: y):\n",
    _IN_CLASS,
    _IN_CLASS,
    "class C({n}):\n",
    "class {n}:\n",
    "class C:\n    {n} = {v}\n    def m(self):\n    ",
    "match x:\n  case {n}:\n",
    "match {n}:\n  case [{m}, *rest] if {n}:\n",
)
MODULES = ("a", "a.b.c", "typing", "typing_extensions", "typing.x", "été", "os . path")
FROM = ("a", "a.b", ".", "..", "...p.q", ". . r", ".a", "typing", "typing_extensions")
IMPORTED = (
    "x",
    "x as y",
    "x, y as z",
    "(x, # one\n y as z,)",
    "*",
    "TYPE_CHECKING",
    "TYPE_CHECKING as TC",
    "(TYPE_CHECKING)",
)
FLAGS = ("TYPE_CHECKING", "TYPE_CHECKING", "TC", "typing", "t", "settings")
# `{f}` is a name of `FLAGS`.
FLAG_USES = (
    "{f} = False\n",
    "{f} = True\n",
    "({f}) = {f} = False\n",
    "{f}, x = False, 1\n",
    "[{f}, x] = y\n",
    "{f}: bool = False\n",
    "{f}: bool\n",
    "{f} += 1\n",
    "del {f}\n",
    "del ({f})\n",
    "def {f}(): pass\n",
    "@d\nclass {f}: pass\n",
    "import typing as {f}\n",
    "import typing, {f}\n",
    "from typing import TYPE_CHECKING as {f}\n",
    "from settings import {f}\n",
)
GUARDS = (
    "if {f}:\n",
    "if (({f})):\n",
    "if not {f}:\n",
    "if {f}.TYPE_CHECKING:\n",
    "if ({f}).TYPE_CHECKING:\n",
    "if not (not {f}):\n",
    "if {f} and x:\n",
    "if x:\n    pass\nelif {f}:\n",
    "if {f}:\n    pass\nelse:\n",
    "if not {f}:\n    pass\nelif x:\n",
    "if not {f}.TYPE_CHECKING:\n    pass\nelse:\n",
    "try:\n",
    "try:\n    pass\nexcept E:\n",
    "for x in y:\n",
    _IN_FUNCTION,
    _IN_CLASS,
    "with a as b:\n",
)


@cache
def _written(markers: tuple[str, ...]) -> tuple[str, ...]:
    """Every string literal of the tests that holds one of `markers` and that
    Python parses."""
    found: dict[str, None] = {}
    for path in sorted(TESTS.glob("test_*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and any(marker in node.value for marker in markers)
                and _is_python(node.value)
            ):
                found.setdefault(node.value, None)
    return tuple(found)


def written_snippets() -> tuple[str, ...]:
    """Every Python source the tests write, as their string literals hold
    them: each literal of more than one line that Python parses and that
    defines something."""
    return tuple(text for text in _written(SNIPPET_MARKERS) if "\n" in text)


def written_import_snippets() -> tuple[str, ...]:
    """The same of each that imports something or writes `__all__`, one line
    or more."""
    return _written(IMPORT_MARKERS)


def _is_python(text: str) -> bool:
    try:
        ast.parse(text)
    except (SyntaxError, ValueError):
        return False
    return True


def _pick[T](rng: random.Random, items: tuple[T, ...]) -> T:
    return items[rng.randrange(len(items))]


def _indented(text: str) -> str:
    return "".join(f"    {line}" for line in text.splitlines(keepends=True))


def _body(rng: random.Random, depth: int) -> str:
    pieces = [_pick(rng, DOCS)]
    for _ in range(rng.randrange(4) if depth < 3 else 1):
        pieces.append(_statement(rng, depth + 1))
    pieces.append(_pick(rng, STATEMENTS))
    return _indented("".join(pieces))


def _decorated(rng: random.Random) -> str:
    return "".join(_pick(rng, DECORATORS) for _ in range(rng.choice((0, 0, 1, 1, 2))))


def _function(rng: random.Random, depth: int) -> str:
    asynchronous = "async " if rng.random() < 0.15 else ""
    generic = "[T]" if rng.random() < 0.05 else ""
    head = (
        f"{_decorated(rng)}{asynchronous}def {_pick(rng, NAMES)}{generic}"
        f"({_pick(rng, PARAMETERS)}){_pick(rng, RETURNS)}:"
    )
    if rng.random() < 0.2:
        return f"{head} ...\n"
    return f"{head}\n{_body(rng, depth)}"


def _class(rng: random.Random, depth: int) -> str:
    head = f"{_decorated(rng)}class {_pick(rng, NAMES)}{_pick(rng, BASES)}:"
    return f"{head}\n{_body(rng, depth)}"


def _statement(rng: random.Random, depth: int) -> str:
    drawn = rng.random()
    if drawn < 0.45:
        return _function(rng, depth)
    if drawn < 0.65:
        return _class(rng, depth)
    if drawn < 0.75:
        return f"{_pick(rng, HOLDERS)}{_indented(_statement(rng, depth + 1))}"
    if drawn < 0.8:
        return _pick(rng, EXPORTS)
    return _pick(rng, STATEMENTS)


def generated_definition_sources(rng: random.Random, count: int) -> list[str]:
    """`count` whole files built from the pieces, about one in five with
    damage in it."""
    sources: list[str] = []
    for _ in range(count):
        pieces = [_pick(rng, DOCS)]
        pieces += [_pick(rng, IMPORTS) for _ in range(rng.randrange(3))]
        if rng.random() < 0.5:
            pieces.append(_pick(rng, EXPORTS))
        pieces += [_statement(rng, 0) for _ in range(rng.randrange(1, 7))]
        if rng.random() < 0.2:
            pieces.insert(rng.randrange(len(pieces) + 1), _pick(rng, DAMAGE))
        sources.append("".join(pieces))
    return sources


# What a definition holds besides its node: the names annotations mention,
# with type parameters among them, the targets and values of the assignments
# a class or a module declares something by, and the bases an enum has.
_TYPE_LISTS = ("", "", "[T]", "[T: int, *Ts, **P]", "[T = int, U: 'T']", "[été]")
_ANNOTATIONS = (
    "T",
    "'T'",
    "list[T]",
    "a.T",
    "'a.T | U'",
    "dict[T, 'U']",
    "Callable[[T], P]",
    "Final",
    "Final[T]",
    "t.Final[ 'U' ]",
    "Literal['T', ' T .x']",
    "été",
    "'été | T'",
    "*Ts",
    "(T)",
    "x.Final | T",
)
_ASSIGNED = (
    "x",
    "MAX",
    "_A1",
    "__slots__",
    "_ignore_",
    "_order_",
    "__p",
    "a, b",
    "(c, X)",
    "[d, E]",
    "self.x",
    "self.y, self.z",
    "cls.w",
    "this.v",
    "other.u",
    "x[0]",
    "f, *g",
    "é",
)
_VALUES = (
    "1",
    "'x'",
    "('x', 'y')",
    "['x', z, 'a b']",
    "'x, MAX y'",
    "1, 2",
    "[1, 2]",
    "property(run)",
    "nonmember(1)",
    "en.nonmember(1)",
    "cp(run)",
    "functools.cached_property(run)",
    "lambda: 1",
    "auto()",
    "MIN = 2",
    "{\n    1: 2,\n}",
    "'" + "x" * 198 + "'",
    "'" + "x" * 199 + "'",
    "",
)
_ENUM_HEADS = (
    "class C:\n",
    "class C(Enum):\n",
    "class C(en.Flag):\n",
    "class C(int, F):\n",
    "class C(TextChoices):\n",
    "class C(Base[int]):\n",
)
_FACT_HEADER = (
    "import enum as en\nimport functools\nfrom enum import Enum, IntFlag as F, nonmember\n"
    "from functools import cached_property as cp\n"
    "from django.db.models import TextChoices\n"
)


def _assignment(rng: random.Random) -> str:
    target, value = _pick(rng, _ASSIGNED), _pick(rng, _VALUES)
    annotation = f": {_pick(rng, _ANNOTATIONS)}" if rng.random() < 0.4 else ""
    return f"{target}{annotation} = {value}\n" if value else f"{target}{annotation}\n"


def _annotated_function(rng: random.Random, depth: int) -> str:
    receiver = _pick(rng, ("", "self", "self, ", "cls, ", "this, ", "*self, "))
    parameters = ", ".join(
        f"{name}: {_pick(rng, _ANNOTATIONS)}{_pick(rng, ('', ' = 1'))}"
        for name in ("p", "q", "*r")[: rng.randrange(4)]
    )
    returned = f" -> {_pick(rng, _ANNOTATIONS)}" if rng.random() < 0.5 else ""
    decorator = _pick(rng, ("", "", "@staticmethod\n", "@abc.staticmethod()\n", "@x\n"))
    body = "".join(
        _member(rng, depth - 1, rng.random() < 0.3)
        if depth
        else f"{_pick(rng, ('', 'if x: '))}{_assignment(rng)}"
        for _ in range(rng.randrange(1, 4))
    )
    head = f"{decorator}def {_pick(rng, NAMES)}{_pick(rng, _TYPE_LISTS)}"
    return f"{head}({receiver}{parameters}){returned}:\n{_indented(body)}"


def _member(rng: random.Random, depth: int, nested: bool) -> str:
    if not nested or depth < 1:
        return _assignment(rng)
    if rng.random() < 0.5:
        return _annotated_function(rng, depth)
    body = "".join(
        _member(rng, depth - 1, rng.random() < 0.3) for _ in range(rng.randrange(1, 6))
    )
    return _pick(rng, _ENUM_HEADS) + _indented(body)


def generated_fact_sources(rng: random.Random, count: int) -> list[str]:
    """Modules of annotated functions, classes, enums and constants, one in
    eight damaged."""
    sources = []
    for _ in range(count):
        text = _FACT_HEADER + "".join(
            _member(rng, 4, rng.random() < 0.7) for _ in range(rng.randrange(2, 8))
        )
        if rng.random() < 0.125:
            start = rng.randrange(len(text))
            text = text[:start] + text[start + rng.randrange(1, 20) :]
        sources.append(text)
    return sources


def _filled(rng: random.Random, piece: str) -> str:
    return piece.format(
        n=_pick(rng, LISTS),
        m=_pick(rng, LISTS),
        v=_pick(rng, LIST_VALUES),
        f=_pick(rng, FLAGS),
    )


def _import(rng: random.Random) -> str:
    if rng.random() < 0.4:
        names = [_pick(rng, MODULES) for _ in range(rng.choice((1, 1, 2)))]
        aliased = (
            f"{name} as {_pick(rng, FLAGS)}" if rng.random() < 0.3 else name
            for name in names
        )
        return f"import {', '.join(aliased)}\n"
    return f"from {_pick(rng, FROM)} import {_pick(rng, IMPORTED)}\n"


def _listing(rng: random.Random, depth: int) -> str:
    if depth < 3 and rng.random() < 0.3:
        held = (_listing(rng, depth + 1) for _ in range(rng.choice((1, 1, 2))))
        holder = _filled(rng, _pick(rng, LIST_HOLDERS))
        return f"{holder}{_indented(''.join(held))}"
    return _filled(rng, _pick(rng, LIST_USES))


def _guarded(rng: random.Random, depth: int) -> str:
    drawn = rng.random()
    if depth < 3 and drawn < 0.4:
        held = (_guarded(rng, depth + 1) for _ in range(rng.choice((1, 1, 2))))
        return f"{_filled(rng, _pick(rng, GUARDS))}{_indented(''.join(held))}"
    if drawn < 0.7:
        return _import(rng)
    return _filled(rng, _pick(rng, FLAG_USES))


def generated_import_sources(rng: random.Random, count: int) -> list[str]:
    """`count` whole files of statements that build `__all__` or import, or
    decide whether an import runs, about one in ten with damage in it."""
    sources: list[str] = []
    for _ in range(count):
        statement = _pick(rng, (_listing, _guarded))
        # Most statements end what the source spells of `__all__`.
        pieces = [statement(rng, 0) for _ in range(rng.choice((1, 1, 2, 3, 6)))]
        if statement is _listing and rng.random() < 0.7:
            pieces.insert(0, f"__all__ = {_pick(rng, SPELLED_LISTS)}\n")
        if rng.random() < 0.1:
            pieces.insert(rng.randrange(len(pieces) + 1), _pick(rng, DAMAGE))
        sources.append("".join(pieces))
    return sources


def python_project(repo: Path, name: str = "demo") -> PythonProject:
    """The project `repo` holds under `name`, as a run hands it over."""
    return PythonProject(name, read_python_layout(repo, name))


# What a generated project may hold: packages at the root and in source
# folders, several under one name, stubs, a folder of the project's own name,
# and folders that are no packages.
PROJECT_FILES = (
    "__init__.py",
    "top.py",
    "top.pyi",
    "core.py",
    "acme/__init__.py",
    "acme/work.py",
    "acme/work/__init__.py",
    "acme/sub/deep.py",
    "acme/sub/__init__.pyi",
    "demo/__init__.py",
    "demo/core.py",
    "demo/demo/core.py",
    "python/demo/__init__.py",
    "python/demo/core.py",
    "python/demo/work.py",
    "src/acme/__init__.py",
    "src/acme/work.py",
    "src/lone.py",
    "src/space/inner.py",
    "src/space/core/__init__.py",
    "libs/a/src/acme/__init__.py",
    "libs/a/src/acme/extra.py",
    "libs/b/src/acme/__init__.py",
    "libs/b/src/acme/work.py",
    "lib/widgets/__init__.py",
    "lib/widgets/button.py",
    "lib/single.py",
    "stub/__init__.pyi",
    "stub/more.pyi",
    "docs/conf.py",
    "src/a.b.py",
)
PACKAGE_DIRS = (
    '"" = "lib"',
    '"" = "src"',
    '"acme.widgets" = "lib/widgets"',
    'widgets = "lib/widgets"',
    'demo = "python/demo"',
    'here = "."',
    'gone = "nowhere"',
)
IMPORT_PARTS = (
    "acme",
    "acme",
    "work",
    "sub",
    "deep",
    "extra",
    "demo",
    "demo",
    "core",
    "lone",
    "space",
    "inner",
    "widgets",
    "button",
    "single",
    "stub",
    "more",
    "top",
    "here",
    "gone",
    "src",
    "libs",
    "os",
    "typing",
)
BOUND = ("a", "b", "acme", "core", "work", "os")
IMPORT_HOLDERS = (
    "try:\n{s}except ImportError:\n{t}",
    "if x:\n{s}else:\n{t}",
    "if TYPE_CHECKING:\n{s}",
    "def f():\n{s}",
    "class C:\n{s}",
)


def _dotted(rng: random.Random) -> str:
    return ".".join(
        _pick(rng, IMPORT_PARTS) for _ in range(rng.choice((1, 1, 2, 2, 3)))
    )


def _named(rng: random.Random, name: str) -> str:
    return f"{name} as {_pick(rng, BOUND)}" if rng.random() < 0.4 else name


def _project_import(rng: random.Random, depth: int) -> str:
    drawn = rng.random()
    if depth < 2 and drawn < 0.25:
        held = (_indented(_project_import(rng, depth + 1)) for _ in range(2))
        first, second = held
        return _pick(rng, IMPORT_HOLDERS).format(s=first, t=second)
    if drawn < 0.55:
        names = (_named(rng, _dotted(rng)) for _ in range(rng.choice((1, 1, 2, 3))))
        return f"import {', '.join(names)}\n"
    dots = "." * rng.choice((0, 0, 1, 1, 2, 3, 5))
    module = _dotted(rng) if not dots or rng.random() < 0.7 else ""
    if rng.random() < 0.2:
        return f"from {dots}{module} import *\n"
    drawn_names = (_pick(rng, IMPORT_PARTS) for _ in range(rng.choice((1, 1, 2, 3))))
    names = ", ".join(_named(rng, name) for name in drawn_names)
    return f"from {dots}{module} import {names}\n"


def notebook(*sources: str) -> str:
    """A Jupyter notebook whose code cells hold `sources`, written as Jupyter
    writes one: a string on its own line for each line of code."""
    cells = [
        {"cell_type": "code", "outputs": [], "source": source.splitlines(keepends=True)}
        for source in sources
    ]
    document = {
        "cells": cells,
        "metadata": {"language_info": {"name": "python"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    return json.dumps(document, indent=1)


def generated_project(rng: random.Random) -> dict[str, str]:
    """A repository of Python files that import each other and what is not
    there, by their paths, with the manifests that move a package."""
    paths = rng.sample(PROJECT_FILES, rng.randrange(4, len(PROJECT_FILES)))
    files = {
        path: "".join(_project_import(rng, 0) for _ in range(rng.randrange(1, 9)))
        for path in paths
    }
    for folder in ("", "libs/a/"):
        if rng.random() < 0.4:
            entries = "\n".join(rng.sample(PACKAGE_DIRS, rng.randrange(1, 4)))
            manifest = f"[tool.setuptools.package-dir]\n{entries}\n"
            files[f"{folder}pyproject.toml"] = manifest
    return files
