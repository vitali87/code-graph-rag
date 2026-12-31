"""The Python engine's corpus: every Python source the tests write
(`written_snippets`), and sources built from the pieces each definition's
name and node properties are read from (`generated_definition_sources`).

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
import random
from functools import cache
from pathlib import Path

TESTS = Path(__file__).parent
# What a string literal of a test holds when it is a Python source that
# defines something: more than one line, and a word that starts a definition.
SNIPPET_MARKERS = ("def ", "class ")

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


@cache
def written_snippets() -> tuple[str, ...]:
    """Every Python source the tests write, as their string literals hold
    them: each literal of more than one line that Python parses and that
    defines something."""
    found: dict[str, None] = {}
    for path in sorted(TESTS.glob("test_*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and "\n" in node.value
                and any(marker in node.value for marker in SNIPPET_MARKERS)
                and _is_python(node.value)
            ):
                found.setdefault(node.value, None)
    return tuple(found)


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
