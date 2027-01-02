"""Sources whose functions reach one another as values, for
`test_python_engine_callbacks.py`: a library that calls what it is handed
(`CALLBACKS_LIBRARY`), and files that hand it functions
(`generated_callback_sources`).

The pieces aim at the corners of the rules: a parameter that is called, handed
on by position, by name or behind a star, or given again; a function that
returns another, or what another returns, called at once, through a variable or
twice over; a class whose constructor keeps what it is given under its own name
or another, a dataclass, a named tuple and a class that extends one, called
through `self`, a typed variable and a receiver nobody knows; and values that
are functions, methods, classes, instances that can be called, lambdas,
properties, one of several definitions, and names of other files.
"""

from __future__ import annotations

import random

from codebase_rag.tests.python_imports_corpus import Pieces, generated_sources

_RUN = """\
from dataclasses import dataclass
from functools import partial, wraps
from typing import Callable, NamedTuple


def call(fn):
    return fn()


def twice(first, then=None, *, last=None):
    first(1)
    if then:
        then(first())
    last and last()


def relay(fn, *rest, **named):
    call(fn)
    twice(fn, last=fn)


def later(fn):
    def inner(other):
        other()
        return fn()

    return inner


def maker():
    return later


def made():
    return maker()


def own():
    return call


class Holder:
    def __init__(self, fn, then=None):
        self.fn = fn
        self.after = then
        self.both = fn or then

    def run(self):
        self.fn()
        self.after(1)
        self.both()

    def set(self, fn):
        self.fn = fn
        return fn(self)


class Child(Holder):
    def go(self, fn):
        self.fn()
        super().set(fn)


@dataclass
class Kept:
    hook: Callable
    name: str = ""
    other: Callable | None = None

    def fire(self):
        self.hook(self.name)
        self.other()


class Pair(NamedTuple):
    left: Callable
    right: Callable

    def both(self):
        return self.left(), self.right()


def fire(kept: Kept, pair: "Pair", any_one):
    kept.hook()
    pair.right()
    any_one.hook()
    any_one.fn()
"""

_ACTS = """\
def act(): ...


def other(one=None):
    return act


def act_later(fn):
    return fn


class Act:
    def __call__(self): ...

    def run(self): ...

    @property
    def shown(self): ...

    @staticmethod
    def still(): ...

    @classmethod
    def made(cls): ...


class Plain: ...


one = Act()
if one:

    def either(): ...

else:

    def either(): ...
"""

CALLBACKS_LIBRARY: dict[str, str] = {
    "lib/__init__.py": "from .acts import *\nfrom .run import Holder, call as do\n",
    "lib/acts.py": _ACTS,
    "lib/run.py": _RUN,
}

# See `python_imports_corpus` for what the letters stand for.
_HANDING = Pieces(
    names=(
        *("act", "act", "other", "call", "twice", "relay", "Holder", "fn", "fn"),
        *("one", "either", "Act", "Kept", "later", "job", "then"),
    ),
    modules=("lib.acts", "lib.acts", "lib.run", "lib.run", "lib", "m000", "m001"),
    imports=(
        *("from lib.run import call, twice, relay, later, made, own, maker",) * 4,
        *("from lib.run import Holder, Child, Kept, Pair, fire",) * 4,
        *("from lib.acts import act, other, either, one, Act, Plain",) * 4,
        *("from M import V", "from M import V as W", "import lib.run as run"),
    ),
    stars=("from M import *",),
    expressions=(
        *("call(E)", "twice(E, E)", "twice(E, last=E)", "relay(E)", "V(W)", "V(fn=E)"),
        *("call(V)", "twice(V, W)", "relay(fn=V)", "relay(V, W)", "V(W, then=fn)"),
        *("later(V)(W)", "later(V)(other=W)", "made()(V)", "made()(V)(W)"),
        *("maker()(V)(W)", "own()(V)", "V()(W)", "V()()(W)", "V()", "V(W)()"),
        *("Holder(V)", "Holder(V, W)", "Holder(fn=V, then=W)", "Child(V, W)"),
        *("Kept(V)", "Kept(hook=V, other=W)", "Pair(V, W)", "Pair(left=E, right=V)"),
        *("fire(Kept(V), Pair(V, W), Holder(V))", "self.V()", "self.V(W)", "V.fn()"),
        *("V.after()", "V.W()", "V.run()", "V.set(W)", "self.fn()", "self.hook(E)"),
        *("act", "act", "other", "either", "one", "Act", "Plain", "one.run", "Act.run"),
        *("one.shown", "Act.still", "one.made", "lambda: V()", "lambda fn: fn(V)"),
        *("fn", "fn", "self.V", "self.fn", "(V)", "V or W", "V if E else W", "*V"),
        *("partial(call, V)", "partial(V)", "lib.acts.act", "lib.run.call(V)"),
    ),
    statements=(
        *("E",) * 8,
        *("V = E", "fn = E", "V = W", "V = later(W)", "V = made()", "V = own()"),
        *("job = Holder(V)", "job = Child(V, W)", "job = Kept(V)", "job.fn()"),
        *("self.V = W", "self.fn = fn", "self.fn = E", "self.hook: Callable = V"),
        *("return V", "return E", "return fn", "return inner", "V = partial(call, W)"),
        *("for V in [E, W]: V()", "V, W = W, V", "del V", "hook: Callable", "pass"),
    ),
    blocks=(
        *("def V(fn):\nB", "def V(fn, then):\nB", "def V(fn, *V, then=E):\nB") * 2,
        *("def V(fn):\n    def inner(W):\nI    return inner",),
        *("def V(self, fn=None):\nB", "def V():\nB", "def V(job: Holder):\nB"),
        *("def __init__(self, fn, then):\nB", "def __init__(self, V, *, W):\nB"),
        *(
            "@V\ndef W():\nB",
            "@later(V)\ndef W(fn):\nB",
            "@staticmethod\ndef V(fn):\nB",
        ),
        *("class V:\nB", "class V(Holder):\nB", "class Holder(Holder):\nB"),
        *("@dataclass\nclass V:\nB", "class V(NamedTuple):\nB", "class V(Kept, W):\nB"),
        *("if E:\nB", "if E:\nBelse:\nB", "with E as V:\nB", "for V in E:\nB"),
    ),
)


def generated_callback_sources(rng: random.Random, count: int) -> dict[str, str]:
    """`count` files of code that hands functions to the library and its own."""
    return generated_sources(rng, count, _HANDING)
