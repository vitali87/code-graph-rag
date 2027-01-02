"""Sources in which one name means different things in different places, for
`test_python_engine_imports.py`: a library whose modules define, import and
re-export the same few names (`IMPORTS_LIBRARY`), and files of functions,
classes and blocks that import, bind, drop and call those names
(`generated_importing_sources`).

The pieces aim at the corners of the rules the engine ports: an import in a
module, a function, a class body, a branch, a loop, a `try`, a `with` and a
`match`; the same name imported twice, bound between two calls, deleted,
declared `global` or `nonlocal`, or taken by a parameter, a lambda, a
comprehension, a walrus, an `except` and a capture of a pattern; imports that
run only when a function is called, and functions called before them; star
imports with and without `__all__`, of a module that is not there and in a
circle; and modules that re-export a name from two places.
"""

from __future__ import annotations

import random
from typing import NamedTuple

_ONE = """\
def run(): ...


def stop(): ...


class Job:
    def run(self): ...

    @classmethod
    def stop(cls): ...


def start(): ...
"""

_TWO = """\
from .one import start

__all__ = ["run", "Job"]


def run(): ...


def stop(): ...


class Job:
    def run(self): ...


class Job:
    def stop(self): ...
"""

_EITHER = """\
import sys

from .one import start

if sys.platform:
    from .one import Job, run
else:
    from .two import Job, run

try:
    from .gone import stop
except ImportError:
    from .two import stop


def swap():
    global start
    from .two import run as start


class Kept:
    from .one import run

    job = Job
"""

_PACKAGE = """\
from .either import Job, run
from .one import stop
from .two import *
from . import one as start


def reload():
    global stop
    from .two import stop
"""

_RING = """\
from .{other} import *
from .one import {name}
"""

_LAZY = """\
from .one import *

__all__ = [name for name in dir() if name != "stop"]


def __getattr__(name):
    return run
"""

_HIDDEN = """\
from .one import run as _run
from .two import Job as __job
from .one import run, stop

run = stop
del stop
"""

IMPORTS_LIBRARY: dict[str, str] = {
    "lib/__init__.py": _PACKAGE,
    "lib/one.py": _ONE,
    "lib/two.py": _TWO,
    "lib/either.py": _EITHER,
    "lib/left.py": _RING.format(other="right", name="run"),
    "lib/right.py": _RING.format(other="left", name="Job"),
    "lib/lazy.py": _LAZY,
    "lib/hidden.py": _HIDDEN,
}

# The letters a piece is made of: V and W stand for a name, M for a module of
# the library, E for an expression, and B for a block of its own, a level
# deeper. An I at a line's start stands for the indentation of its block.
_NAMES = ("run", "run", "run", "stop", "stop", "Job", "Job", "start", "lib", "kept")
_MODULES = (
    *("lib.one", "lib.two", "lib.one", "lib.two", "lib", "lib.either"),
    *("lib.left", "lib.lazy", "lib.hidden", "lib.gone", "m000", "m001", "os"),
)
_IMPORTS = (
    *("from M import V",) * 5,
    *("from M import V as W",) * 3,
    "from M import V, W",
    "from M import (V as W, W as V)",
    "import M as V",
    "import M as V, M as W",
    "import M",
    "import lib.one, lib.two",
    "from lib import one as V",
    "from . import lib as V",
)
_STARS = ("from M import *",)
_EXPRESSIONS = (
    *("V()",) * 6,
    "V.run()",
    "V.stop",
    "V.one.run()",
    "lib.one.V()",
    "V",
    "V(W())",
    "V().run()",
    "(lambda V: V())(E)",
    "(lambda: V())",
    "(lambda x=V(): W())",
    "[V() for V in W()]",
    "[V() for x in W() if (V := x)]",
    "{V(): W() for W in V()}",
    "(V() for x in W())",
    "(V := E)",
    "(E if V else E)",
    "(E, E)",
    "(E and E)",
    "f'{V()}'",
    "None",
    "exec('run = 1')",
    "globals()['V']",
)
_STATEMENTS = (
    *("E",) * 8,
    "V = E",
    "V = W = E",
    "V, W = E",
    "V: int = E",
    "V: int",
    "V += E",
    "V.late = E",
    "V[E] = E",
    "del V",
    "global V",
    "global V, W",
    "nonlocal V",
    "return E",
    "raise E",
    "assert E",
    "pass",
    "break",
    "__all__ = ['V', 'W']",
    "__all__ += ['V']",
    "globals()['V'] = E",
    "type V = W",
    "E; E",
    "from M import V; E",
)
_BLOCKS = (
    *("def V(W):\nB", "def V():\nB", "def kept(x=E):\nB", "def go():\nB") * 2,
    "async def V(*W, x=E):\nB",
    "@E\ndef V():\nB",
    "@V\nclass W(V):\nB",
    "class V:\nB",
    "class Kept(V, key=E):\nB",
    *("if E:\nB", "if E:\nBelse:\nB") * 2,
    "if TYPE_CHECKING:\nB",
    "if E:\nBelif E:\nBelse:\nB",
    "for V in E:\nB",
    "for x in E:\nBelse:\nB",
    "while E:\nB",
    "while True:\nB    break\n",
    "with E as V:\nB",
    "with E, E as (V, W):\nB",
    "try:\nBexcept ImportError:\nB",
    "try:\nBexcept E as V:\nBelse:\nBfinally:\nB",
    "try:\nBfinally:\nB",
    "match E:\n    case V:\nI    case [V, *W]:\nI    case _:\nI",
    "match E:\n    case {'k': V, **W} if E:\nI    case Job(run=V) | V():\nI",
)
# The letters that stand for a name or a module, each where it is a word.
_DEEPEST_EXPRESSION = 2
_DEEPEST_BLOCK = 4
_INDENT = "    "


class Pieces(NamedTuple):
    """What generated code is put together from."""

    names: tuple[str, ...]
    modules: tuple[str, ...]
    imports: tuple[str, ...]
    stars: tuple[str, ...]
    expressions: tuple[str, ...]
    statements: tuple[str, ...]
    blocks: tuple[str, ...]


_IMPORTING = Pieces(
    _NAMES, _MODULES, _IMPORTS, _STARS, _EXPRESSIONS, _STATEMENTS, _BLOCKS
)


class _Writer:
    def __init__(self, rng: random.Random, pieces: Pieces) -> None:
        self._rng = rng
        self._pieces = pieces

    def _filled(self, piece: str, depth: int) -> str:
        """`piece` with each letter that is a word of its own filled in."""
        written: list[str] = []
        for at, letter in enumerate(piece):
            beside = piece[at - 1 : at] + piece[at + 1 : at + 2]
            if letter not in "VWME" or any(
                near.isalnum() or near == "_" for near in beside
            ):
                written.append(letter)
            elif letter == "M":
                written.append(self._rng.choice(self._pieces.modules))
            elif letter == "E":
                written.append(self.expression(depth + 1))
            else:
                written.append(self._rng.choice(self._pieces.names))
        return "".join(written)

    def expression(self, depth: int = 0) -> str:
        whole = self._pieces.expressions
        pieces = whole if depth < _DEEPEST_EXPRESSION else ("V()", "V", "1")
        return self._filled(self._rng.choice(pieces), depth)

    def _simple(self, level: int) -> str:
        draw = self._rng.random()
        if draw < 0.35:
            return self._filled(self._rng.choice(self._pieces.imports), 0)
        if level == 0 and draw < 0.4:
            return self._filled(self._rng.choice(self._pieces.stars), 0)
        return self._filled(self._rng.choice(self._pieces.statements), 0)

    def block(self, level: int, lines: int) -> str:
        """`lines` statements, each at the indentation of `level`."""
        pad = _INDENT * level
        written: list[str] = []
        for _ in range(lines):
            if level < _DEEPEST_BLOCK and self._rng.random() < 0.4:
                written.append(self._compound(level))
            else:
                written.append(f"{pad}{self._simple(level)}\n")
        return "".join(written)

    def _compound(self, level: int) -> str:
        pad = _INDENT * level
        written: list[str] = []
        for line in self._rng.choice(self._pieces.blocks).splitlines():
            # A block, and after it on the same line what comes next.
            inner = line[:1]
            if inner in ("B", "I"):
                deeper = level + 1 if inner == "B" else level + 2
                written.append(self.block(deeper, self._rng.randint(1, 3)))
                line = line[1:]
            if line:
                written.append(f"{pad}{self._filled(line, 0)}\n")
        return "".join(written)


def generated_sources(rng: random.Random, count: int, pieces: Pieces) -> dict[str, str]:
    """`count` files of code put together from `pieces`."""
    writer = _Writer(rng, pieces)
    return {
        f"m{index:03d}.py": writer.block(0, rng.randint(5, 14))
        for index in range(count)
    }


def generated_importing_sources(rng: random.Random, count: int) -> dict[str, str]:
    """`count` files of code that means different things by the same names."""
    return generated_sources(rng, count, _IMPORTING)
