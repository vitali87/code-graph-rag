"""The methods a Python caller's expressions run without a call, on the Rust
engine against Python's call pass.

docs/reports/PHASE4_PYTHON.md, step 7, part 5: an operator, a subscript, a
comparison, a loop, `len()` and a test of a value run the method of the
operand's class that Python names for them
(`CallProcessor._ingest_operator_dispatch_calls`), and an attribute that is a
property runs its getter, its setter or its deleter, by what its place does to
it (`CallProcessor._ingest_property_accesses`).

`test_python_engine_edges.py` holds both to Python on many sources, among those
of each caller's other edges. These tests have a corner for each rule, with the
edges written out.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import pytest

from codebase_rag.tests.python_edges_harness import Corner, assert_corner

_LIB = """\
from typing import Iterator, Protocol
class Money:
    def __add__(self, other): ...
    def __radd__(self, other): ...
    def __iadd__(self, other): ...
    def __mul__(self, other): ...
    def __neg__(self): ...
    def __lt__(self, other): ...
    def __gt__(self, other): ...
    def __eq__(self, other): ...
    def __bool__(self): ...
class Rate:
    def __rmul__(self, other): ...
    def __radd__(self, other): ...
    def __eq__(self, other): ...
class Coins(Money): ...
class Shelf:
    def __getitem__(self, at): ...
    def __setitem__(self, at, what): ...
    def __contains__(self, what): ...
    def __len__(self): ...
    def __iter__(self) -> "Walk": ...
class Walk:
    def __iter__(self):
        return self
    def __next__(self): ...
    async def __aiter__(self):
        return self
    async def __anext__(self): ...
class Sized(Protocol):
    def size(self): ...
    def __len__(self): ...
class Box:
    def size(self): ...
    def __len__(self): ...
class Act:
    def run(self): ...
    def __call__(self): ...
def act() -> Act: ...
"""


def _corner(text: str, writes: Mapping[str, str]) -> Corner:
    return Corner({"one.py": _LIB, "a.py": text}, writes)


CORNERS: dict[str, Corner] = {
    # The right operand is asked only where it may be of another type.
    "an_operator_between_two": _corner(
        """\
from one import Coins, Money, Rate
def go(money: Money, rate: Rate, coins: Coins, given):
    money + money  # same
    money + rate  # two
    money * rate  # reflected
    given + rate  # unknown
    coins + 1  # inherited
    money - rate  # neither
    (money + 1) * rate  # nested
""",
        {
            "same": "one.Money.__add__",
            "two": "one.Money.__add__ one.Rate.__radd__",
            "reflected": "one.Money.__mul__ one.Rate.__rmul__",
            "unknown": "one.Rate.__radd__",
            "inherited": "one.Money.__add__",
            "neither": "",
            "nested": "one.Money.__add__ one.Rate.__rmul__",
        },
    ),
    "an_operator_that_writes": _corner(
        """\
from one import Coins, Money, Rate, Shelf
def go(money: Money, rate: Rate, shelf: Shelf):
    money += rate  # both
    rate *= money  # neither
    shelf[0] += 1  # item
""",
        {
            "both": "one.Money.__add__ one.Money.__iadd__ one.Rate.__radd__",
            "neither": "",
            "item": "one.Shelf.__getitem__",
        },
    ),
    "an_operator_before_one": _corner(
        """\
from one import Money
def go(money: Money):
    -money  # minus
    ~money  # lacking
    not money  # truth
""",
        {
            "minus": "one.Money.__neg__",
            "lacking": "",
            "truth": "one.Money.__bool__",
        },
    ),
    # Each pair of a chain is another comparison.
    "a_comparison": _corner(
        """\
from one import Coins, Money, Rate, Shelf
def go(money: Money, rate: Rate, shelf: Shelf):
    money < rate  # less
    1 < money  # greater
    money == rate  # equal
    money == money  # same
    money in shelf  # contained
    money not in shelf  # absent
    1 < money < 2  # chain
    money is rate  # identity
""",
        {
            "less": "one.Money.__lt__",
            "greater": "one.Money.__gt__",
            "equal": "one.Money.__eq__ one.Rate.__eq__",
            "same": "one.Money.__eq__",
            "contained": "one.Shelf.__contains__",
            "absent": "one.Shelf.__contains__",
            "chain": "one.Money.__gt__ one.Money.__lt__",
            "identity": "",
        },
    ),
    "a_subscript": _corner(
        """\
from one import Shelf
def go(shelf: Shelf):
    shelf[0]  # read
    shelf[0] = 1  # written
    shelf[0][1] = 1  # inner
    one = shelf[0]  # value
    del shelf[0]  # deleted
""",
        {
            "read": "one.Shelf.__getitem__",
            "written": "one.Shelf.__setitem__",
            "inner": "one.Shelf.__getitem__",
            "value": "one.Shelf.__getitem__",
            "deleted": "one.Shelf.__getitem__",
        },
    ),
    # What takes the items is the iterator's, not the iterable's.
    "a_loop": _corner(
        """\
from one import Shelf, Walk
def go(shelf: Shelf, walk: Walk):
    for one in shelf:  # other
        ...
    for one in walk:  # itself
        ...
    [one for one in walk]  # comprehension
async def wait(walk: Walk):
    async for one in walk:  # waited
        ...
    [one async for one in walk]  # clause
""",
        {
            "other": "one.Shelf.__iter__ one.Walk.__next__",
            "itself": "one.Walk.__iter__ one.Walk.__next__",
            "comprehension": "one.Walk.__iter__ one.Walk.__next__",
            "waited": "one.Walk.__aiter__ one.Walk.__anext__",
            "clause": "one.Walk.__aiter__ one.Walk.__anext__",
        },
    ),
    # A class without `__bool__` is asked for its `__len__`.
    "a_value_that_is_tested": _corner(
        """\
from one import Money, Rate, Shelf
def go(money: Money, shelf: Shelf, rate: Rate):
    if money:  # condition
        ...
    elif shelf:  # length
        ...
    while money:  # loop
        ...
    money and shelf  # both
    if rate:  # neither
        ...
    len(shelf)  # measured
    len(shelf, 1)  # wrong
""",
        {
            "condition": "one.Money.__bool__",
            "length": "one.Shelf.__len__",
            "loop": "one.Money.__bool__",
            "both": "one.Money.__bool__ one.Shelf.__len__",
            "neither": "",
            "measured": "one.Shelf.__len__",
            "wrong": "",
        },
    ),
    "a_class_that_a_protocol_asks_for": _corner(
        """\
from one import Sized
def go(sized: Sized):
    len(sized)  # measured
""",
        {
            "measured": "one.Box.__len__",
        },
    ),
    "an_instance_that_is_called": _corner(
        """\
from one import Act, act
class Own:
    def __init__(self, act: Act):
        self.act = act
    def go(self):
        self.act()  # attribute
def go(one: Act):
    one()  # variable
    act()()  # result
    Act()()  # made
""",
        {
            "attribute": "one.Act.__call__",
            "variable": "one.Act.__call__",
            "result": "one.Act.__call__ one.act",
            "made": "new one.Act one.Act.__call__",
        },
    ),
    # The value that reaches the operator says more than the variable's type.
    "a_variable_given_several_values": _corner(
        """\
from one import Money, Rate, Shelf
def go(flag):
    one = Money()
    one == 1  # first
    one = Rate()
    one == 1  # second
    if flag:
        one = Money()
    one == 1  # either
    if one:  # tested
        ...
""",
        {
            "first": "one.Money.__eq__",
            "second": "one.Rate.__eq__",
            "either": "one.Money.__eq__ one.Rate.__eq__",
            "tested": "one.Money.__bool__",
        },
    ),
    "a_property_of_an_instance": _corner(
        """\
class Own:
    @property
    def size(self): ...
    @size.setter
    def size(self, size): ...
    @size.deleter
    def size(self): ...
    @property
    def name(self): ...
    def plain(self): ...
    def go(self, other: "Own"):
        self.size  # read
        self.size = 1  # written
        self.size += 1  # both
        del self.size  # deleted
        self.size: int  # annotated
        self.size, one = 1, 2  # unpacked
        for self.size in one:  # loop
            ...
        with one as self.size:  # target
            ...
        self.name = 1  # no_setter
        self.plain  # method
        self.size()  # called
        other.size  # parameter
        (other).size.name  # chain
class Below(Own):
    def go(self):
        self.size  # inherited
""",
        {
            "read": "a.Own.size",
            "written": "a.Own.size@5",
            "both": "a.Own.size a.Own.size@5",
            "deleted": "a.Own.size@7",
            "annotated": "",
            "unpacked": "a.Own.size@5",
            "loop": "a.Own.size@5",
            "target": "a.Own.size@5",
            "no_setter": "",
            "method": "",
            "called": "a.Own.size a.Own.size+ a.Own.size@5 a.Own.size@5+ a.Own.size@7 a.Own.size@7+",
            "parameter": "a.Own.size",
            "chain": "a.Own.size",
            "inherited": "a.Own.size",
        },
    ),
    # On the class itself a property is an object, which runs nothing.
    "a_property_of_a_class": _corner(
        """\
from elsewhere import classproperty
class Own:
    @property
    def size(self): ...
    @classproperty
    def name(cls): ...
    @classmethod
    def go(cls):
        cls.size  # by_class
        cls.name  # of_class
def go(kind: type[Own], own: Own):
    Own.size  # named
    Own.name  # named_of_class
    kind.size  # parameter
    own.name  # instance
    [Own().size for one in own]  # made
    (lambda own: own.size)(1)  # argument
""",
        {
            "by_class": "",
            "of_class": "a.Own.name",
            "named": "",
            "named_of_class": "a.Own.name",
            "parameter": "",
            "instance": "a.Own.name",
            "made": "a.Own.size new a.Own",
            "argument": "a.Own.size",
        },
    ),
    "a_property_by_what_it_stands_in": _corner(
        """\
class Own:
    @property
    def size(self): ...
    @property
    def again(self):
        return self.again  # itself
    def go(self, given):
        (lambda self: self.size)(1)  # argument
        (lambda: self.size)()  # free
        given.size  # unknown
        def inner():
            return self.size  # inside
def go(flag):
    class Near:
        @property
        def size(self): ...
    one = Near()
    one.size  # local
    one = Own()
    one.size  # again
""",
        {
            "itself": "",
            "argument": "",
            "free": "a.Own.size",
            "unknown": "",
            "inside": "a.Own.size",
            "local": "a.go.Near.size",
            "again": "a.Own.size",
        },
    ),
}


class TestTheEngineWritesAsPython:
    @pytest.mark.parametrize("name", sorted(CORNERS))
    def test_on_a_corner(self, name: str, tmp_path: Path) -> None:
        assert_corner(CORNERS[name], tmp_path)
