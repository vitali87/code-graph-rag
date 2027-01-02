"""What follows from the functions that one Python file hands to another, on the
Rust engine against Python's call pass.

docs/reports/PHASE4_PYTHON.md, step 7, part 7: once every file is walked, the
call pass follows each function that a call hands on
(`CallProcessor.finalize_callable_param_flow`). A function that calls its
parameter calls what any file's calls give it, also through the functions that
only hand it on. A function that returns another is followed to what a call of
its result runs. A class that keeps what its constructor is given calls it
where one of its objects is asked to. The engine follows the same from its own
walks (`python_engine.python_file_edges`).

These tests hold what the engine writes to Python's on corners of each rule
(`CORNERS`, each with the edges written out) and on generated files, whole and
damaged, whose functions reach one another as values
(`python_callbacks_corpus.py`). `test_python_engine_files.py` does so on every
Python source the tests write.
"""

from __future__ import annotations

import random
from collections.abc import Mapping
from pathlib import Path

import pytest

from codebase_rag.tests.js_ts_calls_harness import damaged, written_repo
from codebase_rag.tests.python_callbacks_corpus import (
    CALLBACKS_LIBRARY,
    generated_callback_sources,
)
from codebase_rag.tests.python_edges_harness import Corner
from codebase_rag.tests.python_files_harness import (
    FOLLOWED,
    WrittenFiles,
    assert_same_files,
    engine_files,
    followed_by_label,
)

_SEEDS = (11401, 11402, 11403)
_GENERATED = 60

_ACTS = """\
def act(): ...
def other(): ...
class Act:
    def __call__(self): ...
    def run(self): ...
    def stop(self): ...
    @property
    def shown(self): ...
one = Act()
if one:
    def either(): ...
else:
    def either(): ...
"""
_CALL = """\
def call(fn):
    fn()  # called
"""
_HOLDER = """\
class Holder:
    def __init__(self, fn, then=None):
        self.held = fn
        self.then = then
    def run(self):
        self.held()  # held
        self.then()  # then
"""


def _corner(text: str, writes: Mapping[str, str], **others: str) -> Corner:
    files = {f"{module}.py": source for module, source in others.items()}
    return Corner({"acts.py": _ACTS, **files, "a.py": text}, writes)


CORNERS: dict[str, Corner] = {
    "handed_by_place_and_by_name": _corner(
        """\
from acts import act, other
from calls import call
call(act)
call(fn=other)
""",
        {
            "called": "calls.call> acts.act by fn, calls.call> acts.other by fn",
        },
        calls=_CALL,
    ),
    "what_a_star_hands_is_not_known": _corner(
        """\
from acts import act, other
from calls import call
call(*[act])
call(**{"fn": other})
""",
        {
            "called": "",
        },
        calls=_CALL,
    ),
    "a_place_after_a_star": _corner(
        """\
from acts import act, other
def second(one, two):
    one()  # one
    two()  # two
second(*[other], act)
""",
        {
            "one": "",
            "two": "a.second> acts.act by two",
        },
    ),
    "a_parameter_no_one_calls": _corner(
        "from acts import act\ndef keep(fn):\n    return fn  # kept\nkeep(act)\n",
        {
            "kept": "",
        },
    ),
    "each_place_it_is_called": _corner(
        """\
from acts import act
def often(fn, *, last):
    fn()  # once
    [fn() for _ in range(3)]  # in_a_list
    def inner():
        last()  # within
    return lambda: last()  # in_a_lambda
often(act, last=act)
""",
        {
            "once": "a.often> acts.act by fn",
            "in_a_list": "a.often> acts.act by fn",
            "within": "a.often> acts.act by last",
            "in_a_lambda": "a.often> acts.act by last",
        },
    ),
    "handed_on": _corner(
        """\
from acts import act, other
from calls import call
def relay(skipped, fn):
    call(fn)
def farther(fn):
    relay(1, fn=fn)
farther(act)
relay(other, None)
""",
        {
            "called": "calls.call> acts.act by fn",
        },
        calls=_CALL,
    ),
    "handed_on_to_itself": _corner(
        """\
from acts import act
def again(fn, left):
    fn()  # again
    again(fn, left - 1)
again(act, 3)
""",
        {
            "again": "a.again> acts.act by fn",
        },
    ),
    "a_parameter_given_again": _corner(
        """\
from acts import act, other
from calls import call
def always(fn):
    fn = other
    call(fn)
def sometimes(fn):
    if not fn:
        fn = other
    call(fn)
always(act)
sometimes(act)
""",
        {
            "called": "calls.call> acts.act by fn, calls.call> acts.other by fn",
        },
        calls=_CALL,
    ),
    "one_of_two_values": _corner(
        """\
from acts import act, other
from calls import call
def pick(flag):
    chosen = act if flag else other
    call(chosen)
""",
        {
            "called": "",
        },
        calls=_CALL,
    ),
    "what_is_handed": _corner(
        """\
from acts import Act, act, either, one
from calls import call
call(one.run)
call(Act.stop)
call(Act)
call(one)
call(either)
call(one.shown)
call(lambda: act())
call(act())
""",
        {
            "called": "calls.call> acts.Act.__call__ by fn, calls.call> acts.Act.stop by fn, calls.call> acts.either by fn, calls.call> acts.either+ by fn, calls.call> acts.either@13 by fn, calls.call> acts.either@13+ by fn, calls.call> new acts.Act by fn",
        },
        calls=_CALL,
    ),
    "a_function_that_returns_another": _corner(
        """\
from acts import act, other
def later(fn):
    def inner(then):
        fn()  # fn
        then()  # then
    return inner
later(act)(other)
""",
        {
            "fn": "a.later> acts.act by fn",
            "then": "a.later.inner> acts.other by then",
            "": "a> a.later.inner",
        },
    ),
    "through_a_variable": _corner(
        """\
from acts import act, other
from calls import call
def make():
    return call
made = make()
made(act)
def go():
    mine = make()
    mine(fn=other)
""",
        {
            "called": "calls.call> acts.act by fn, calls.call> acts.other by fn",
            "": "a.go> calls.call, a> calls.call",
        },
        calls=_CALL,
    ),
    "what_another_call_returns": _corner(
        """\
from acts import act
from calls import call
def make():
    return call
def maker():
    return make()
def twice():
    return make
maker()(act)
twice()()(act)
""",
        {
            "called": "calls.call> acts.act by fn",
            "": "a> a.make, a> calls.call",
        },
        calls=_CALL,
    ),
    "a_method_that_is_returned": _corner(
        """\
from acts import act, other
class Runner:
    def each(self, fn):
        fn()  # each
    def pick(self):
        return self.each
def go(runner: Runner):
    runner.pick()(act)
    picked = runner.pick()
    picked(other)
""",
        {
            "each": "a.Runner.each> acts.act by fn, a.Runner.each> acts.other by fn",
            "": "a.go> a.Runner.each",
        },
    ),
    "a_decorator": _corner(
        """\
from acts import act
from calls import call
@call
def decorated(): ...
def deco(fn):
    def inner():
        fn()  # wrapped
    return inner
@deco
def done(): ...
""",
        {
            "wrapped": "",
            "called": "",
        },
        calls=_CALL,
    ),
    "a_constructor": _corner(
        """\
from acts import act, other
from holders import Holder
Holder(act)
Holder(act, then=other)
""",
        {
            "held": "holders.Holder.run> acts.act",
            "then": "holders.Holder.run> acts.other",
        },
        holders=_HOLDER,
    ),
    "a_constructor_s_receivers": _corner(
        """\
from acts import act, other
from holders import Holder
class Second:
    def __init__(self, then):
        self.then = then
Holder(other, act)
Second(other)
def typed(holder: Holder):
    holder.then()  # typed
def unknown(one):
    one.then()  # unknown
def either(one: Holder | Second):
    one.then()  # either
""",
        {
            "typed": "a.typed> acts.act",
            "unknown": "",
            "either": "a.either> acts.act+, a.either> acts.other+",
            "held": "holders.Holder.run> acts.other",
            "then": "holders.Holder.run> acts.act",
        },
        holders=_HOLDER,
    ),
    "a_receiver_only_one_class_fits": _corner(
        """\
from acts import act
from holders import Holder
Holder(act)
def unknown(one):
    one.held()  # unknown
""",
        {
            "unknown": "a.unknown> acts.act?",
            "held": "holders.Holder.run> acts.act",
            "then": "",
        },
        holders=_HOLDER,
    ),
    "an_inherited_constructor": _corner(
        """\
from acts import act, other
from holders import Holder
class Child(Holder):
    def go(self):
        self.held()  # from_the_child
class Own(Holder):
    def __init__(self, made):
        super().__init__(made)
        self.made = made
    def go(self):
        self.made()  # its_own
Child(act)
Own(other)
""",
        {
            "from_the_child": "a.Child.go> acts.act",
            "its_own": "a.Own.go> acts.other",
            "held": "holders.Holder.run> acts.act",
            "then": "",
        },
        holders=_HOLDER,
    ),
    "fields_without_a_constructor": _corner(
        """\
from dataclasses import dataclass
from typing import Callable, NamedTuple
from acts import act, other
@dataclass
class Kept:
    hook: Callable
    name: str = ""
    def fire(self):
        self.hook()  # hook
class Pair(NamedTuple):
    left: Callable
    right: Callable
    def both(self):
        self.left()  # left
        self.right()  # right
Kept(act)
Pair(act, right=other)
""",
        {
            "hook": "a.Kept.fire> acts.act",
            "left": "a.Pair.both> acts.act",
            "right": "a.Pair.both> acts.other",
        },
    ),
    "handed_on_to_a_constructor": _corner(
        """\
from acts import act
from holders import Holder
def build(fn):
    return Holder(fn)
build(act)
""",
        {
            "held": "holders.Holder.run> acts.act",
            "then": "",
        },
        holders=_HOLDER,
    ),
    "a_class_named_like_its_base": _corner(
        """\
from acts import act, other
from holders import Holder as First, Holder
class Holder(Holder):
    def __init__(self, name):
        self.name = name
    def go(self):
        self.name()  # name
First(act)
Holder(other)
""",
        {
            "name": "a.Holder.go> acts.other",
            "held": "holders.Holder.run> acts.act",
            "then": "",
        },
        holders=_HOLDER,
    ),
    "a_method_that_calls_its_parameter": _corner(
        """\
from acts import act
class Runner:
    def each(self, fn):
        fn()  # method
    @staticmethod
    def still(fn):
        fn()  # static
    @classmethod
    def made(cls, fn):
        fn()  # class
Runner().each(act)
Runner.still(act)
Runner.made(act)
Runner.each(Runner(), act)
""",
        {
            "method": "a.Runner.each> acts.act by fn",
            "static": "a.Runner.still> acts.act by fn",
            "class": "a.Runner.made> acts.act by fn",
        },
    ),
    "a_function_defined_twice": _corner(
        """\
from acts import act, one
if one:
    def call(fn):
        fn()  # first
else:
    def call(fn):
        fn()  # second
call(act)
""",
        {
            "first": "a.call> acts.act by fn",
            "second": "",
        },
    ),
    "called_by_a_with": _corner(
        """\
from acts import act, other
from calls import call
with call(act) as one, call(fn=other):
    pass
""",
        {
            "called": "calls.call> acts.act by fn, calls.call> acts.other by fn",
        },
        calls=_CALL,
    ),
    "a_library_between": _corner(
        """\
from functools import partial
from threading import Thread
from acts import act, other
from calls import call
partial(call, act)()
Thread(target=other).start()
""",
        {
            "called": "",
        },
        calls=_CALL,
    ),
}


class TestTheEngineFollowsAsPython:
    @pytest.mark.parametrize("name", CORNERS)
    def test_on_a_corner(self, name: str, tmp_path: Path) -> None:
        corner = CORNERS[name]
        read = WrittenFiles(written_repo(tmp_path / "repo", corner.files), tmp_path)

        assert_same_files(read)

        assert followed_by_label(read) == dict(corner.writes)

    @pytest.mark.parametrize("seed", _SEEDS)
    def test_on_generated_files(self, seed: int, tmp_path: Path) -> None:
        files = CALLBACKS_LIBRARY | generated_callback_sources(
            random.Random(seed), _GENERATED
        )
        read = WrittenFiles(written_repo(tmp_path / "repo", files), tmp_path)

        assert_same_files(read)

        assert sum(map(len, read.followed.values())) > 150

    def test_on_damaged_files(self, tmp_path: Path) -> None:
        rng = random.Random(_SEEDS[0])
        sources = generated_callback_sources(rng, _GENERATED * 2)
        files = {path: damaged(rng, text) for path, text in sources.items()}
        repo = written_repo(tmp_path / "repo", CALLBACKS_LIBRARY | files)
        read = WrittenFiles(repo, tmp_path)

        assert_same_files(read)

        assert sum(map(len, read.followed.values())) > 150


_RUNS = "from acts import act, other\nfrom calls import call\ncall(act)\n"


class TestTheNextRun:
    """A run that reads some of the files takes what the others handed on from
    the run before."""

    def test_keeps_what_the_files_it_leaves_out_hand_on(self, tmp_path: Path) -> None:
        files = {
            "acts.py": _ACTS,
            "calls.py": _CALL,
            "a.py": _RUNS,
            "b.py": "from acts import other\nfrom calls import call\ncall(other)\n",
        }
        read = WrittenFiles(written_repo(tmp_path / "repo", files), tmp_path)
        whole = read.engine()

        for left_out in read.written:
            asked = {name: {} for name in read.written if name != left_out}
            again = engine_files(read.linked, {}, asked, whole.flows)

            assert again.followed == whole.followed
            assert left_out not in again.files

    def test_without_it_follows_only_the_files_it_reads(self, tmp_path: Path) -> None:
        files = {"acts.py": _ACTS, "calls.py": _CALL, "a.py": _RUNS}
        read = WrittenFiles(written_repo(tmp_path / "repo", files), tmp_path)

        found = engine_files(read.linked, {}, {"demo.calls": {}, "demo.acts": {}})

        assert read.engine().followed
        assert not found.followed
