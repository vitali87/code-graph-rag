"""What a Python caller hands on without calling it, on the Rust engine against
Python's call pass.

docs/reports/PHASE4_PYTHON.md, step 7, part 5: a caller refers to a function or
a class that an assignment stores, a parameter defaults to, a `return` gives
back, a list or a dictionary holds, or a call is given
(`CallProcessor._emit_callback_edge`). Without these edges a handler that only
a table names would read as dead.

`test_python_engine_edges.py` holds them to Python on many sources, among each
caller's other edges. These tests have a corner for each rule, with the edges
written out.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import pytest

from codebase_rag.tests.python_edges_harness import Corner, assert_corner

_LIB = """\
import typing
def act(): ...
def other(): ...
class Base:
    def run(self): ...
class Made(Base):
    def __init__(self): ...
    def stop(self): ...
    def enter(self, one) -> "Made": ...
    def __enter__(self): ...
    @property
    def size(self): ...
class Plain: ...
if typing.TYPE_CHECKING:
    def either(): ...
else:
    def either(): ...
if typing.TYPE_CHECKING:
    class Twice:
        def __init__(self): ...
else:
    def Twice(): ...
def give() -> Made: ...
def take(one=None, two=None): ...
"""


def _corner(text: str, writes: Mapping[str, str]) -> Corner:
    return Corner({"one.py": _LIB, "a.py": text}, writes)


CORNERS: dict[str, Corner] = {
    "what_an_assignment_stores": _corner(
        """\
from one import Made, act, other
def go(self, given, flag):
    given.run = act  # attribute
    one = (act)  # wrapped
    one, two = act, (other)  # several
    one = act if flag else other  # either
    one = act if flag else (other)  # in_parentheses
    one = flag and act or other  # nested
    one = given or act  # both
    one = [act]  # held
    one = act()  # called
    one: act = other  # annotated
    one += act  # augmented
    one = lambda: act  # lambda
    one = two = act  # chained
    def inner(): ...
    one = inner  # inner
    one = inner = act  # rebound
""",
        {
            "attribute": "ref one.act",
            "wrapped": "ref one.act",
            "several": "ref one.act ref one.other",
            "either": "ref one.act ref one.other",
            "in_parentheses": "ref one.act ref one.other",
            "nested": "ref one.other",
            "both": "ref one.act",
            "held": "ref one.act",
            "called": "one.act",
            "annotated": "ref one.other",
            "augmented": "",
            "lambda": "",
            "chained": "ref one.act",
            "inner": "ref a.go.inner",
            "rebound": "ref one.act",
        },
    ),
    "what_a_parameter_defaults_to": _corner(
        """\
from one import Made, act, other
def go(
    plain=act,  # plain
    typed: int = other,  # typed
    wrapped=(act),  # wrapped
    held=[act],  # held
    chosen=act or other,  # chosen
    made=Made,  # made
):
    def inner(one=act):  # of_another
        ...
""",
        {
            "plain": "ref one.act",
            "typed": "ref one.other",
            "wrapped": "ref one.act",
            "held": "ref one.act",
            "chosen": "",
            "made": "ref one.Made.__init__",
            "of_another": "ref one.act",
        },
    ),
    "what_is_returned": _corner(
        """\
from one import Made, act, other
def go(flag, made: Made):
    if flag:
        return act  # plain
    if flag:
        return act, other  # two
    if flag:
        return [act], {"one": other}, (act, [other])  # collections
    if flag:
        return act if flag else other  # either
    if flag:
        return flag and (act or other)  # one_of
    if flag:
        return made.stop  # method
    if flag:
        return made.size  # property
    if flag:
        return act()  # called
    return lambda: act  # lambda
def again():
    class Inner:
        held = [act]  # of_a_class
        def run(self):
            return [act]  # of_a_method
    yield act  # given_out
""",
        {
            "plain": "ref one.act",
            "two": "ref one.act ref one.other",
            "collections": "ref one.act ref one.act ref one.other ref one.other",
            "either": "ref one.act ref one.other",
            "one_of": "ref one.act ref one.other",
            "method": "ref one.Made.stop",
            "property": "one.Made.size",
            "called": "one.act",
            "lambda": "",
            "of_a_class": "",
            "of_a_method": "ref one.act",
            "given_out": "",
        },
    ),
    "what_collections_hold": _corner(
        """\
from one import Made, act, other
def go(flag, made: Made):
    one = [act, other]  # list
    one = {"a": act, "b": [other, (act,)], **one}  # nested
    one = {act, flag}  # set
    one = [act if flag else other]  # either
    one = [act() for _ in [other]]  # of_a_comprehension
    one = {"a": {"b": made.stop}}  # method
    one = {act: 1}  # key
    one = [*[act]]  # splat
    one = [{"a": act}["a"]]  # inside_a_subscript
    one = made.stop(key={"a": act}, more=[other])  # given
""",
        {
            "list": "ref one.act ref one.other",
            "nested": "ref one.act ref one.act ref one.other",
            "set": "ref one.act",
            "either": "ref one.act ref one.other",
            "of_a_comprehension": "one.act ref one.other",
            "method": "ref one.Made.stop",
            "key": "",
            "splat": "ref one.act",
            "inside_a_subscript": "ref one.act",
            "given": "one.Made.stop ref one.act ref one.other",
        },
    ),
    "what_a_call_is_given": _corner(
        """\
from one import Made, act, other, take
def go(flag, made: Made, given):
    take(act)  # by_position
    take(two=act)  # by_name
    take(act, two=other)  # both
    take(one=act, one=other)  # twice
    take(act if flag else other)  # either
    take((act))  # wrapped
    take([act], {"a": other})  # collections
    take(*[act], **{"a": other})  # splats
    take(made.stop)  # method
    take(made.size)  # property
    take(made.run)  # inherited
    take(made.nothing)  # unknown
    take(given.stop)  # guessed
    given(act)  # by_nobody
    given[0](act)  # unnamed
    take(take(act))  # nested
    take(lambda: act)  # lambda
    len(act for _ in given)  # generator
    with made.enter(act):  # of_a_manager
        ...
""",
        {
            "by_position": "one.take ref one.act",
            "by_name": "one.take ref one.act",
            "both": "one.take ref one.act ref one.other",
            "twice": "one.take ref one.other",
            "either": "one.take ref one.act ref one.other",
            "wrapped": "one.take ref one.act",
            "collections": "one.take ref one.act ref one.other",
            "splats": "one.take ref one.act ref one.other",
            "method": "one.take ref one.Made.stop",
            "property": "one.Made.size one.take",
            "inherited": "one.take ref one.Base.run",
            "unknown": "one.take",
            "guessed": "one.take",
            "by_nobody": "ref one.act",
            "unnamed": "ref one.act",
            "nested": "one.take one.take ref one.act",
            "lambda": "one.take",
            "generator": "ref one.act",
            "of_a_manager": "one.Made.__enter__ one.Made.enter ref one.act ref one.act",
        },
    ),
    "a_class_as_a_value": _corner(
        """\
import builtins
import contextlib
import pytest
import typing
from one import Made, Plain, Twice, take
class Case:
    def go(self, made):
        take(Made)  # made
        take(Plain)  # without_init
        take(Twice)  # a_function_too
        isinstance(made, Made)  # looked_at
        isinstance(made, (Made, Plain))  # in_a_tuple
        builtins.isinstance(made, Made)  # of_builtins
        typing.cast(Made, made)  # cast
        contextlib.suppress(Made)  # suppressed
        pytest.raises(Made)  # raised
        pytest.raises(made, Made)  # raised_second
        pytest.raises((Plain, Made))  # raised_either
        self.assertRaises(Made)  # asserted
        self.assertIsInstance(made, Made)  # asserted_instance
        one = Made  # stored
        one = [Plain, Made]  # held
def near(isinstance, made):
    isinstance(made, Made)  # shadowed
def after(made):
    pytest.raises(  # a_comment
        Made  # after_a_comment
    )
    return Made  # returned
""",
        {
            "made": "one.take ref one.Made.__init__",
            "without_init": "one.take",
            "a_function_too": "one.take ref one.Twice.__init__+ ref one.Twice@22+",
            "looked_at": "ref one.Made",
            "in_a_tuple": "ref one.Made ref one.Plain",
            "of_builtins": "ref one.Made",
            "cast": "ref one.Made",
            "suppressed": "ref one.Made",
            "raised": "ref one.Made",
            "raised_second": "ref one.Made.__init__",
            "raised_either": "ref one.Made ref one.Plain",
            "asserted": "ref one.Made",
            "asserted_instance": "ref one.Made",
            "stored": "ref one.Made.__init__",
            "held": "ref one.Made.__init__",
            "shadowed": "ref one.Made.__init__",
            "a_comment": "",
            "after_a_comment": "ref one.Made",
            "returned": "ref one.Made.__init__",
        },
    ),
    "one_of_several": _corner(
        """\
from one import either, take
def go(flag, either_way):
    take(either)  # argument
    return either  # returned
""",
        {
            "argument": "one.take ref one.either+ ref one.either@17+",
            "returned": "ref one.either+ ref one.either@17+",
        },
    ),
    "a_variable_of_the_module": _corner(
        """\
import one
from one import Made, give, take
from one import Plain as Renamed
class Own:
    def run(self): ...
early = Late()
class Late:
    def run(self): ...
made = Made()
own = Own()
given = give()
renamed = Renamed()
dotted = one.Made()
twice = Own()
twice = Own()
if made:
    maybe = Own()
def go():
    take(made.stop)  # imported
    take(own.run)  # of_the_module
    take(early.run)  # before_its_class
    take(given.stop)  # of_a_function
    take(renamed.run)  # renamed
    take(dotted.stop)  # dotted
    take(twice.run)  # twice
    take(maybe.run)  # perhaps
    take([own.run for _ in ()])  # in_a_comprehension
    take([own.run for own in ()])  # bound_around
    take((own.run))  # wrapped
    return own.run  # returned
def near(made):
    take(made.stop)  # of_a_parameter
def local():
    own = 1
    take(own.run)  # of_a_local
class Around:
    take(own.run)  # in_a_class
    def go(self):
        take(own.run)  # in_a_method
""",
        {
            "imported": "one.take ref one.Made.stop",
            "of_the_module": "one.take ref a.Own.run",
            "before_its_class": "one.take",
            "of_a_function": "one.take",
            "renamed": "one.take",
            "dotted": "one.take",
            "twice": "one.take",
            "perhaps": "one.take",
            "in_a_comprehension": "one.take",
            "bound_around": "one.take",
            "wrapped": "one.take ref a.Own.run",
            "returned": "ref a.Own.run",
            "of_a_parameter": "one.take",
            "of_a_local": "one.take",
            "in_a_class": "one.take ref a.Own.run",
            "in_a_method": "one.take ref a.Own.run",
        },
    ),
    "an_object_of_several_types": _corner(
        """\
from one import Base, Made, take
class Own:
    def stop(self): ...
def go(flag):
    one = Made()
    take(one.stop)  # first
    one = Own()
    take(one.stop)  # second
    if flag:
        one = Made()
    take(one.stop)  # either
    held = [one.stop]  # held
    stored = one.stop  # stored
    return one.stop  # returned
""",
        {
            "first": "one.take ref one.Made.stop",
            "second": "one.take ref a.Own.stop",
            "either": "one.take ref a.Own.stop ref one.Made.stop",
            "held": "ref a.Own.stop ref one.Made.stop",
            "stored": "ref one.Made.stop",
            "returned": "ref one.Made.stop",
        },
    ),
    "a_nested_definition": _corner(
        """\
from one import act, other, take
def go(self):
    def inner():
        take(other)  # of_the_inner
        return act  # returned_inside
    @inner
    def decorated():
        held = [act]  # of_the_decorated
    class Own:
        held = {"a": act}  # of_the_class
        stored = act  # stored_in_the_class
        def run(self):
            return self.run  # itself
        again = run  # alias
    take(inner)  # inner
    take(Own.run)  # through_the_class
    return decorated  # decorated
""",
        {
            "of_the_inner": "one.take ref one.other",
            "returned_inside": "ref one.act",
            "of_the_decorated": "ref one.act",
            "of_the_class": "",
            "stored_in_the_class": "",
            "itself": "ref a.go.Own.run",
            "alias": "",
            "inner": "one.take ref a.go.inner",
            "through_the_class": "one.take",
            "decorated": "ref a.go.decorated",
        },
    ),
    "the_module": _corner(
        """\
from one import act, other, take
take(act)  # argument
take([act])  # held
if take:
    take(other)  # in_a_test
""",
        {
            "argument": "one.take ref one.act",
            "held": "one.take",
            "in_a_test": "one.take ref one.other",
        },
    ),
}


class TestTheEngineRefersAsPython:
    @pytest.mark.parametrize("name", sorted(CORNERS))
    def test_on_a_corner(self, name: str, tmp_path: Path) -> None:
        assert_corner(CORNERS[name], tmp_path)
