"""Sources whose variables the Python call pass types, for
`test_python_engine_types.py`: a library of classes and the callables that
hand them back (`TYPES_LIBRARY`), and files of functions, methods and pytest
tests that bind, unpack, narrow and read variables of them
(`generated_typed_sources`).

The pieces aim at the corners of the rules the engine ports: annotations in
each spelling, quoted, optional, in a container or behind an alias, a
`TypeVar` or a `NewType`; factories with and without a return type, that call
each other in a circle, that hand back a closure, a tuple or a generator;
properties, class and static methods, operators and subscripts; attributes
set in the constructor, in another method, in the class body or on an
instance from outside; `with`, `for`, comprehensions, `match`, `isinstance`,
`except` and the walrus; names bound again in a branch, in a nested function
or by `global`; names reached through a package that re-exports them, a
module's alias and a star import; and fixtures, found in a class, a module
and the `conftest.py` files above it.
"""

from __future__ import annotations

import random

_SHAPES = """\
from __future__ import annotations

import enum
from dataclasses import dataclass, field
from functools import cached_property
from typing import Callable, Generic, Iterator, NewType, Optional, Protocol, Self, TypeVar, Union

T = TypeVar("T", bound="Base")
U = TypeVar("U")


class Base:
    parent: "Box | None" = None

    def me(self) -> Self:
        return self

    def clone(self):
        return self

    @classmethod
    def create(cls):
        return cls()

    @classmethod
    def named(cls, name: str) -> Self:
        made = cls()
        made.name = name
        return made

    @staticmethod
    def spare() -> "Lid":
        return Lid()


class Kind(enum.Enum):
    SMALL = 1
    LARGE = 2

    def lid(self):
        return Lid()


class Lid(Base):
    def seal(self) -> None: ...

    def box(self) -> "Box":
        return Box()

    def __and__(self, other) -> "Crate":
        return Crate()


class Box(Base):
    kind = Kind.SMALL
    shared: "Box"
    top = Lid()

    def __init__(self, lid: Optional[Lid] = None, crate=None):
        self.lid = lid or Lid()
        self.crate = crate
        self.lids: dict[str, Lid] = {}
        self.inner = [Box() for _ in range(2)]
        self._made = None
        self.either, self.other = Lid(), Crate()

    @property
    def cover(self) -> Lid:
        return self.lid

    @cached_property
    def crates(self) -> list["Crate"]:
        return []

    @property
    def quiet(self):
        made = Crate()
        return made

    def made(self):
        if self._made is None:
            self._made = Crate()
        return self._made

    def fill(self):
        self.late = Crate()
        return self

    def pick(self, k):
        if k:
            return Lid()
        return Box()

    def maybe(self, k) -> Lid | None:
        return Lid() if k else None

    async def later(self) -> "Crate":
        return Crate()

    def each(self) -> Iterator["Box"]:
        yield self

    def __enter__(self):
        return self.lid

    def __exit__(self, *args): ...

    def __iter__(self) -> Iterator[Lid]:
        return iter(self.lids.values())

    def __getitem__(self, key) -> Lid:
        return self.lids[key]

    def __add__(self, other: "Box") -> "Box":
        return Box()

    def __or__(self, other):
        return Crate()

    class Inner:
        def outer(self) -> "Box":
            return Box()


@dataclass
class Shelf:
    box: Box
    lids: list[Lid] = field(default_factory=list)
    crate: "Crate | None" = None
    pair: tuple[Box, Lid] = None

    def take(self):
        return self.box.made()


class Crate(Base):
    def pack(self):
        return Box().cover

    def split(self) -> tuple[Box, Lid]:
        return Box(), Lid()

    def loop(self):
        return self.pool()

    def pool(self):
        return self.loop() or Box()


class Holder(Generic[U]):
    def __init__(self, held: U):
        self.held = held

    def get(self) -> U:
        return self.held


class Opener(Protocol):
    def open(self) -> Lid: ...


class Été(Base):
    taille: "Lid" = None

    def élargir(self) -> Box: ...


class Ring(Hoop):
    def turn(self):
        return self.hoop


class Hoop(Ring):
    hoop: "(Box | None)" = None

    def roll(self):
        return self.turn()


class Bin(Box):
    either: (Box | None)
    far: "shapes.Crate"

    def __init__(self, make: "Callable[[], Lid]", kind: type[Crate]):
        self.slot: Box | None = None
        self.many: Optional[list[Lid]] = None
        self.size = 1.5
        self.put = make()
        self.kept = kind()

    def __sub__(self, other) -> "Union[(Box), None]": ...

    def grown[V: Lid](self, by: V) -> V:
        return by


Boxes = list[Box]
Either = Union[Box, Lid]
Named = NewType("Named", Box)
Cover = Lid
shared = Box()
"""

_MAKERS = """\
import contextlib
from contextlib import contextmanager
from typing import Callable, Generator, Iterable, overload

from . import shapes
from .shapes import Box, Crate, Lid, Shelf, T
from .shapes import Box as Chest


def make_box() -> Box:
    return Box()


def boxed():
    return Chest()


def quoted() -> "shapes.Box":
    return shapes.Box()


def through():
    made = boxed()
    return made


def either(k):
    return Box() if k else Lid()


def same(value: T) -> T:
    return value


def given(box: Box):
    return box


def first(k):
    if k:
        return second(k)
    return Lid()


def second(k):
    made = first(k)
    return made


def pair() -> tuple[Box, Lid]:
    return Box(), Lid()


def spelled():
    return Box(), Lid()


def all_boxes() -> list[Box]:
    return [Box()]


def by_name() -> dict[str, Crate]:
    return {"a": Crate()}


def many(k) -> Iterable[Lid]:
    yield Lid()


def maker() -> Callable[[], Box]:
    def inner():
        return Box()

    return inner


@contextmanager
def opened(k=None) -> Generator[Box, None, None]:
    yield Box()


@contextlib.contextmanager
def quietly():
    made = Crate()
    yield made


async def load() -> Box:
    return Box()


def shelf(box=None):
    return Shelf(box or Box())


default = Lid()
"""

_PACKAGE = """\
from . import makers, shapes
from .makers import boxed as made_box
from .makers import default, make_box, opened, shelf
from .shapes import *

__all__ = ["Box", "Lid", "Crate", "made_box", "make_box", "makers", "shapes"]
"""

_CONFTEST = """\
import pytest

from lib import Box, Crate, Lid
from lib.makers import shelf as make_shelf


@pytest.fixture
def box():
    return Box()


@pytest.fixture()
def lid(box) -> Lid:
    return box.cover


@pytest.fixture(name="crate")
def _crate(box):
    made = box.made()
    yield made


@pytest.fixture
def held(request, shelf_):
    return shelf_.box


@pytest.fixture
def shelf_():
    return make_shelf()
"""

_NEARER = """\
import pytest

from lib.shapes import Crate, Shelf


@pytest.fixture
def box(box):
    return box.made()


@pytest.fixture(params=[1, 2])
def shelf_(request, box) -> Shelf:
    return Shelf(box)
"""

TYPES_LIBRARY = {
    "lib/__init__.py": _PACKAGE,
    "lib/shapes.py": _SHAPES,
    "lib/makers.py": _MAKERS,
    "conftest.py": _CONFTEST,
    "near/conftest.py": _NEARER,
    "near/__init__.py": "",
    # What a loop over a repository's items holds, by the names of both.
    "models/base.py": (
        "class BaseModel: ...\n\n\nclass Repository:\n    def create(self): ...\n"
    ),
    # Classes of another language, one of a name the library has too.
    "web/tin.ts": "export class Tin { cover() {} }\nexport class Crate {}\n",
}

_HEADERS = (
    "from lib.shapes import Base, Box, Crate, Holder, Kind, Lid, Shelf\n"
    "from lib.makers import *\n",
    "from lib import Box, Crate, Lid, made_box as boxed, make_box, makers, shapes\n"
    "from lib.makers import either, first, many, pair, same, spelled\n",
    "import lib\nimport lib.makers as makers\nfrom lib import shapes\n"
    "from lib.shapes import *\nfrom lib.makers import boxed, make_box, opened, pair\n",
    "from __future__ import annotations\nimport typing as t\nimport asyncio\n"
    "from typing import TYPE_CHECKING, Optional, Union\n"
    "from lib.shapes import Boxes, Cover, Either, Named, Opener, Box, Lid\n"
    "from lib.makers import given, opened, quietly, shelf\n"
    "if TYPE_CHECKING:\n    from lib import Crate\n",
    "from typing import *\nfrom collections.abc import Callable as Made\n"
    "from lib.shapes import *\nfrom lib.shapes import Bin, Ring, Hoop, Été\n"
    "from models.base import Repository\n"
    "M = TypeVar('M', bound='Own')\nT = TypeVar('T', bound=Box)\n",
    "import typing as t, lib.shapes as shapes\nfrom lib.shapes import Box as Lid, Lid as Box\n"
    "M = t.TypeVar('M', bound=Box)\ndel Box\n",
)
_NAMES = ("a", "b", "c", "box", "lid", "crate", "item", "held", "shelf", "été", "make")
_TYPES = (
    "Box",
    "Lid",
    '"Crate"',
    "Optional[Box]",
    "Box | None",
    "Box | Lid",
    "list[Box]",
    "dict[str, Lid]",
    "tuple[Box, Lid]",
    "tuple[Lid, ...]",
    "shapes.Box",
    "Boxes",
    "Either",
    "Named",
    "Opener",
    "Cover",
    "type[Box]",
    "Holder[Lid]",
    "t.Iterable[Box]",
    'list["Box"]',
    "Shelf",
    "Kind",
    "T",
    "M",
    "int",
    "(Box | None)",
    "'(Box)'",
    "None | Lid",
    "Union[(Box), None]",
    "Union[Box, Lid, None]",
    "Optional['Lid']",
    "'Optional[\"Box\"]'",
    "list[Box] | None",
    "dict[str, list[Box]]",
    "Annotated[Box, 1]",
    "Literal['Box']",
    "Callable[[], Box]",
    "Type[Lid]",
    "t.Callable[[int], 'Lid']",
    "Made[..., Crate]",
    "Callable",
    "Self",
    "Été",
    "Bin",
    "Ring",
    "Tin",
    "Repository",
)
# `V` is a name, `E` a value, `T` a type, `P` a pattern.
_MADE = "Box()"
_VALUES = (
    _MADE,
    _MADE,
    "Lid()",
    "Crate()",
    "shapes.Box()",
    "lib.shapes.Crate()",
    "Box.create()",
    "Lid.named('x')",
    "Box.spare()",
    "make_box()",
    "boxed()",
    "makers.boxed()",
    "makers.quoted()",
    "through()",
    "either(1)",
    "same(E)",
    "given(E)",
    "first(1)",
    "pair()",
    "pair()[0]",
    "spelled()",
    "all_boxes()",
    "all_boxes()[0]",
    "by_name()['a']",
    "by_name().get('a')",
    "maker()()",
    "shelf()",
    "shelf().box",
    "Shelf(E)",
    "Holder(E)",
    "Holder(E).get()",
    "Kind.SMALL",
    "Kind.SMALL.lid()",
    "Kind(1)",
    "shapes.shared",
    "default",
    "V",
    "V",
    "V",
    "V()",
    "Été()",
    "Été().élargir()",
    "Bin(E, E).slot",
    "Bin(E, E).put",
    "Bin(E, E).kept",
    "Bin(E, E).grown(E)",
    "Bin(E, E) - V",
    "Ring().turn()",
    "Hoop().roll()",
    "Tin()",
    "Crate().pack().box()",
    "(lambda V: V.cover)(E)",
    "(lambda Box: Box())(E)",
    "[Box() for Box in V]",
    "[V for V in W if (W := V.cover)]",
    "{Lid: Lid() for Lid in V}",
    "{V for V in (W for W in E)}",
    "V.slot",
    "V.many",
    "V.either",
    "V.far",
    "V.taille",
    "1.5",
    "2j",
    "V - W",
    "V.lid",
    "V.cover",
    "V.cover.box()",
    "V.crate",
    "V.crates",
    "V.quiet",
    "V.kind",
    "V.top",
    "V.late",
    "V.parent",
    "V.box",
    "V.held",
    "V.made()",
    "V.fill()",
    "V.fill().late",
    "V.me()",
    "V.clone()",
    "V.create()",
    "V.pick(1)",
    "V.maybe(1)",
    "V.split()",
    "V.loop()",
    "V.pack()",
    "V.take()",
    "V['k']",
    "V[0]",
    "V[1:]",
    "V.lids['k']",
    "V.Inner().outer()",
    "V + W",
    "V | W",
    "V & W",
    "V or E",
    "V and E",
    "E if V else E",
    "(V := E)",
    "await V.later()",
    "await load()",
    "(E, E)",
    "[E, E]",
    "{'k': E}",
    "[V.lid for V in W]",
    "[x for x in V if x]",
    "{V: V.cover for V in all_boxes()}",
    "lambda V: V",
    "super().clone()",
    "self",
    "self.V",
    "self.make()",
    "type(V)",
    "cast(Box, V)",
    "t.cast('Lid', V)",
    "None",
    "1",
    "'text'",
)
_TARGETS = ("V", "V", "V", "V", "V, W", "(V, W)", "[V, *W]", "self.V", "V.late", "V[0]")
_PATTERNS = (
    _MADE,
    "Box() as V",
    "Lid(V)",
    "shapes.Crate() as V",
    "Box() | Lid() as V",
    "[V, W]",
    "(Box() as V, *W)",
    "{'k': V}",
    "V",
    "_",
    "Shelf(box=V)",
    "Kind.SMALL",
)
_STATEMENTS = (
    *("S = E",) * 4,
    "V = W = E",
    "V: T = E",
    "V: T",
    "V += E",
    "V |= W",
    "V.x()",
    "V.x(W.x())",
    "del V",
    "global V",
    "nonlocal V",
    "import lib.shapes, lib.makers as V",
    "(V) = E",
    "type V = T",
    "return E",
    "yield E",
    "E",
    "assert isinstance(V, Box)",
    "assert isinstance(V, (Box, Lid)), 'no'",
    "import lib as V",
    "from lib.shapes import Box as V",
)
_BLOCKS = (
    "if V:\nB",
    "if V:\nBelse:\nB",
    "if isinstance(V, Lid):\nBelif isinstance(V, Crate):\nB",
    "if not isinstance(V, Box):\n    return\n",
    "if V is None:\n    V = E\n",
    "while (V := W.pop()):\nB",
    "for V in W:\nB",
    "for V in E:\nB",
    "for V in V.lids.values():\nB",
    "for V in V.get_all():\nB",
    "for V in repository.list_items():\nB",
    "for V in get_all_items():\nB",
    "for V, *W in V.split():\nB",
    "for V.late in E:\nB",
    "for V, W in by_name().items():\nB",
    "for V, W in zip(all_boxes(), many(1)):\nB",
    "for V, W in enumerate(all_boxes()):\nB",
    "for V in (Box(), Box()):\nBelse:\nB",
    "with opened() as V:\nB",
    "with makers.quietly() as V, Box() as W:\nB",
    "with E as V:\nB",
    "with (opened() as V):\nB",
    "async with V as W:\nB",
    "try:\nBexcept (ValueError, KeyError) as V:\nBfinally:\nB",
    "try:\nBexcept Problem as V:\nB",
    "match V:\n    case P:\nI    case P:\nI",
    "def V(W):\nB",
    "def inner(V: T, W=E) -> T:\nB",
    "class V(Box):\n    W = E\n",
)
_PARAMETERS = (
    "V",
    "V",
    "V: T",
    "V: T",
    "V: T = None",
    "V=E",
    "*V",
    "*V: T",
    "**W: T",
    "*, V: T",
    "V, /, W",
)
_RETURNS = ("", "", "", " -> T")
_TYPE_PARAMETERS = (
    *("",) * 6,
    "[T: Box]",
    "[T, M: 'Lid']",
    "[M: (Box, Lid), *V, **W]",
    "[T = Box]",
)
_FIXTURES = (
    *("@pytest.fixture\n",) * 3,
    "@pytest.fixture(name='V')\n",
    "@pytest.fixture(params=[1], autouse=True)\n",
    "@pt.fixture\n",
    "@fixture()\n",
    "@yield_fixture\n",
)
_MARKS = (
    *("",) * 4,
    "@pytest.mark.parametrize('V', [1])\n",
    "@pytest.mark.parametrize('V, W', [(1, 2)], indirect=True)\n",
    "@pytest.mark.parametrize(['V', 'W'], [(1, 2)], indirect=['V'])\n",
    "@pytest.mark.usefixtures('V', 'W')\n",
)
_PYTEST = (
    "import pytest\n",
    "import pytest\n",
    "import pytest as pt\nfrom pytest import fixture\n",
    "from pytest import *\n",
    "import pytest\nfrom near.conftest import box as crate, shelf_\n",
    "import pytest\npytestmark = pytest.mark.usefixtures('V')\n",
)
_BASES = ("", "", "(Box)", "(Base)", "(shapes.Lid)", "(Box, Crate)", "(Holder[Box])")
_DECORATORS = ("", "", "", "@property\n", "@classmethod\n", "@staticmethod\n")
_LAST_VALUE = (_MADE, "Lid()", "V")
_MOST_DEEP = 3


def _indented(text: str) -> str:
    return "".join(f"    {line}\n" for line in text.splitlines())


class _Writer:
    """Fills the pieces in, each letter that stands for something by one of
    what it stands for."""

    def __init__(self, rng: random.Random) -> None:
        self.rng = rng

    def name(self) -> str:
        return self.rng.choice(_NAMES)

    def filled(self, piece: str, depth: int) -> str:
        # Not in a word: `Box` holds no value.
        parts = []
        for at, letter in enumerate(piece):
            around = piece[at - 1 : at] + piece[at + 1 : at + 2]
            alone = not any(other.isalnum() for other in around)
            parts.append(self._one(letter, depth) if alone else letter)
        return "".join(parts)

    def _one(self, letter: str, depth: int) -> str:
        match letter:
            case "V" | "W":
                return self.name()
            case "E":
                pieces = _LAST_VALUE if depth >= _MOST_DEEP else _VALUES
                return self.filled(self.rng.choice(pieces), depth + 1)
            case "S":
                return self.filled(self.rng.choice(_TARGETS), depth)
            case "T":
                return self.rng.choice(_TYPES)
            case "P":
                return self.filled(self.rng.choice(_PATTERNS), depth)
            case _:
                return letter

    def block(self, depth: int) -> str:
        """A compound statement: `B` stands for a body, `I` for one a level
        further in, each on a line of its own."""
        parts = []
        for line in self.rng.choice(_BLOCKS).splitlines(keepends=True):
            while line[:1] in ("B", "I"):
                body = _indented(self.body(depth + 1))
                parts.append(_indented(body) if line[0] == "I" else body)
                line = line[1:]
            parts.append(self.filled(line, 1))
        return "".join(parts)

    def body(self, depth: int) -> str:
        parts = []
        for _ in range(self.rng.randrange(1, 7 - 2 * depth)):
            if depth < 2 and self.rng.random() < 0.3:
                parts.append(self.block(depth))
            else:
                parts.append(self.filled(self.rng.choice(_STATEMENTS), 0) + "\n")
        return "".join(parts)

    def function(self, name: str, receiver: str = "") -> str:
        choice = self.rng.choice
        count = self.rng.randrange(3)
        parameters = [self.filled(choice(_PARAMETERS), 2) for _ in range(count)]
        inside = ", ".join([receiver, *parameters] if receiver else parameters)
        start = "async def" if self.rng.random() < 0.15 else "def"
        returned = self.filled(choice(_RETURNS), 0)
        types = self.filled(choice(_TYPE_PARAMETERS), 0)
        head = f"{start} {name}{types}({inside}){returned}:\n"
        return head + _indented(self.body(0))

    def class_(self, name: str) -> str:
        rng = self.rng
        members = [self.filled("V: T\n", 0), self.filled("V = E\n", 1)]
        members = rng.sample(members, rng.randrange(3))
        set_up = "def __init__(self, V: T, W=None):\n    self.V = V\n    self.W = E\n"
        members.append(self.filled(set_up, 1))
        for method in ("make", *rng.sample(_NAMES, 2)):
            decorator = rng.choice(_DECORATORS)
            receiver = {"@classmethod\n": "cls", "@staticmethod\n": ""}
            members.append(
                decorator + self.function(method, receiver.get(decorator, "self"))
            )
        types = self.filled(rng.choice(_TYPE_PARAMETERS), 0)
        head = f"class {name}{types}{rng.choice(_BASES)}:\n"
        return head + _indented("".join(members))

    def tests(self) -> str:
        """Functions pytest hands fixtures, in a module and in a class that
        declare one of their own."""
        filled, choice = self.filled, self.rng.choice
        fixture = filled(choice(_FIXTURES), 0) + self.function(self.name(), "box")
        parts = [filled(choice(_PYTEST), 0)]
        if self.rng.random() < 0.6:
            parts.append(fixture)
        uses = ", ".join(self.rng.sample((*_NAMES, "shelf_"), 3))
        test = f"def test_it({uses}):\n" + _indented(self.body(0))
        uses = ", ".join(("self", *self.rng.sample(_NAMES, 2)))
        method = f"def test_it({uses}):\n" + _indented(self.body(0))
        own = fixture.replace("(box", "(self, box", 1)
        inside = _indented(own) + filled(choice(_MARKS), 0) + method
        marked = filled(choice(_MARKS), 0) + test
        return "".join([*parts, marked, "class TestIt:\n", _indented(inside)])


def generated_typed_sources(rng: random.Random, count: int) -> dict[str, str]:
    """`count` files by their paths, one in four of them pytest's, in the root
    or beside the nearer `conftest.py`."""
    written = _Writer(rng)
    files = {}
    for index in range(count):
        parts = [rng.choice(_HEADERS)]
        if index % 4 == 3:
            parts.append(written.tests())
            folder = rng.choice(("", "near/"))
            files[f"{folder}test_g{index:04d}.py"] = "".join(parts)
            continue
        if rng.random() < 0.5:
            parts.append(written.filled("V = E\n", 1))
        parts.append(written.class_(rng.choice(("Own", "Box"))))
        parts += [written.function(f"f{place}") for place in range(3)]
        files[f"g{index:04d}.py"] = "".join(parts)
    return files
