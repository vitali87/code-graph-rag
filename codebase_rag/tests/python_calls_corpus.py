"""Sources whose calls reach what they call in every way the engine's rules
tell apart, for `test_python_engine_callees.py`: a library of classes,
functions and names bound to them (`CALLS_LIBRARY`), and files that call them
(`generated_calling_sources`).

The pieces aim at the corners of the rules: a method of the caller's own class,
of one it extends, of one that extends it and of one outside the project; a
method under a second name, an abstract one, a private one, and a name an
attribute takes from a method; `super` with and without arguments, above a
class two others extend; a nested class; a member of a typed variable, of an
attribute, of what a call, an operator or a literal gives; a variable that
holds an instance, a class, a function or another module's variable; an
instance that is called; a module outside the project; and a name that only
one definition, several or none have.
"""

from __future__ import annotations

import random

from codebase_rag.tests.python_imports_corpus import Pieces, generated_sources

_ONE = """\
from abc import ABC, abstractmethod
from threading import Thread
from typing import Protocol


def run(): ...


def make() -> "Job":
    return Job()


class Base(ABC):
    kind = "base"

    def run(self) -> "Base":
        return self

    @abstractmethod
    def stop(self): ...

    def __hidden(self): ...

    def start(self):
        self.__hidden()
        self.stop()
        return self.run()


class Left(Base):
    def stop(self):
        return super().run()

    again = stop


class Right(Base):
    def run(self) -> "Right":
        super(Right, self).run()
        return self

    def stop(self): ...


class Job(Left, Right):
    class Part:
        def run(self): ...

    part = Part()

    def __init__(self, left: Left, right=None):
        self.left = left
        self.right = right or Right()
        self.run = make

    def __call__(self): ...

    def __truediv__(self, other) -> "Left":
        return self.left

    @classmethod
    def open(cls) -> "Job":
        return cls(Left())

    @staticmethod
    def close(): ...


class Worker(Thread):
    def stop(self):
        self.start()
        self.join()


class RunProtocol(Protocol):
    def run(self): ...

    def lone(self): ...


class Run(RunProtocol):
    def run(self): ...

    def lone(self): ...
"""

_TWO = """\
import os

from . import one
from .one import Job as Work, make, run as go

job = Work(None)
handler = go
factory = Work
again = handler
part = Work.Part
late = None


def install():
    global late
    late = Work.open()


class Job(Work):
    def only_here(self): ...


class Queue:
    def __init__(self):
        self.jobs: list[Job] = []
        self.job = Job(None)

    def run(self):
        self.job.run()
        os.path.join("a", "b")
        for job in self.jobs:
            job.only_here()
        return job()
"""

_PACKAGE = """\
from .one import Base, Job, make, run
from .two import *
from .two import handler as start
"""

CALLS_LIBRARY: dict[str, str] = {
    "lib/__init__.py": _PACKAGE,
    "lib/one.py": _ONE,
    "lib/two.py": _TWO,
}

# See `python_imports_corpus` for what the letters stand for.
_CALLING = Pieces(
    names=(
        *("run", "run", "stop", "start", "Job", "Job", "job", "make"),
        *("Base", "Left", "part", "handler", "only_here", "self", "lone"),
    ),
    modules=(
        *("lib.one", "lib.one", "lib.two", "lib.two", "lib", "lib.gone"),
        *("m000", "m001", "os", "threading"),
    ),
    imports=(
        *("from M import V",) * 5,
        *("from M import V as W",) * 2,
        *("import M as V", "import M", "import lib.one, lib.two"),
        *("from lib import one as V", "from lib.two import job, handler"),
        *("from lib.one import Job", "from lib.one import Base, Left, make"),
    ),
    stars=("from M import *",),
    expressions=(
        *("V()",) * 4,
        *("V.W()",) * 5,
        *("self.V()",) * 4,
        *("cls.V()", "self.V.W()", "self.job.V()", "this.V()"),
        *("super().V()", "super(Job, self).V()", "super(V, self).W()"),
        *("super(Base, W).V()", "super(V).W()", "super.V()", "super()"),
        *("V().W()", "V().W().V()", "V.W().V()", "make().V().W()"),
        *("lib.one.V()", "lib.two.job.V()", "lib.one.Job.Part().V()"),
        *("lib.Job(E).V()", "Job.Part().V()", "Job.Part.run(E)", "V.Part.W()"),
        *("(job / 2).V()", "(E or E).V()", "(V, E).W()", "(V).W()"),
        *("'a'.join(E)", "[E].append(E)", "{}.V()", "'a'.V().W()", "f'{E}'.V()"),
        *("V[0].W()", "V[0]()", "V(W)", "V(W())", "V(left=W)", "(lambda V: V.W())(E)"),
        *("[V.W() for V in E]", "[x.V() for x in self.jobs]", "(V := Job(E)).W()"),
        *(
            "os.path.join(E)",
            "os.V()",
            "threading.Thread(target=V)",
            "getattr(V, 'W')()",
        ),
        *(
            "V if E else W",
            "V",
            "self",
            "self.V",
            "Job(E)",
            "await V()",
            "self._Job__hidden()",
        ),
        *("self.__hidden()", "V.__hidden()", "V.__init__(self)", "self.__class__.V()"),
    ),
    statements=(
        *("E",) * 10,
        *("V = E", "V = Job(E)", "V = W", "V = job", "V = make()", "V = W.V"),
        *(
            "self.V = E",
            "self.job = Job(E)",
            "self.V = W",
            "V: Job = E",
            "V: 'Left | None' = E",
        ),
        *("self.jobs: list[Job] = E", "V, W = E, E", "for V in [Job(E)]: V.W()"),
        *(
            "return E",
            "return self",
            "return Job(E)",
            "del V",
            "global V",
            "nonlocal V",
        ),
        *("V += E", "assert isinstance(V, Job); V.W()", "raise E", "pass"),
    ),
    blocks=(
        *("def V(self):\nB", "def V(self, W):\nB", "def V(W: Job):\nB") * 2,
        *("def V(self, job: 'Left') -> Job:\nB", "def V(W=Job(E)):\nB", "def V():\nB"),
        *("def V(job, *W, x: type[Job]):\nB", "async def V(self, W: list[Job]):\nB"),
        *("@classmethod\ndef V(cls):\nB", "@staticmethod\ndef V(W):\nB"),
        *("@property\ndef V(self) -> Job:\nB", "@abstractmethod\ndef V(self):\nB"),
        *("class V:\nB", "class V(Job):\nB", "class V(W):\nB", "class Job(Base):\nB")
        * 2,
        *("class V(Left, lib.one.Right):\nB", "class V(threading.Thread):\nB"),
        *("class V(W, Protocol):\nB", "class RunProtocol:\nB"),
        *("if E:\nB", "if E:\nBelse:\nB", "if isinstance(V, Job):\nB", "while E:\nB"),
        *("for V in E:\nB", "with E as V:\nB", "with Job(E) as job:\nB"),
        *(
            "try:\nBexcept E as V:\nB",
            "match E:\n    case Job(run=V):\nI    case _:\nI",
        ),
    ),
)


def generated_calling_sources(rng: random.Random, count: int) -> dict[str, str]:
    """`count` files of code that calls the library's definitions and its own."""
    return generated_sources(rng, count, _CALLING)
