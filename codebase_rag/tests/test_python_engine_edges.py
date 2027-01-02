"""The edges a Python caller writes, on the Rust engine against Python's call
pass.

docs/reports/PHASE4_PYTHON.md, step 7, part 5: once the definitions a call can
reach are known (part 4), the call pass writes the edges from its caller
(`CallProcessor._ingest_resolved_call`): a CALLS to each definition of the name,
an INSTANTIATES to a class and a CALLS to what makes its instance, what
`self.run()` runs in the classes below, and what runs for a `Protocol`'s method.
A `with` statement runs its manager's two methods. The caller's operators and
properties (`test_python_engine_operators.py`) and what it hands on without a
call (`test_python_engine_references.py`) write edges too. The engine writes the
same of its own trees (`python_engine.python_edges`).

These tests index a repository on Python with the engine's fold of the same
files beside it, and hold the edges of every caller to Python's, with all of
their properties. They do so on corners of each rule (`CORNERS`, each with the
edges written out, so a corner both sides lost fails), on every Python source
the tests write, whole and damaged, and on generated files that call a library's
definitions in every way the rules tell apart (`python_calls_corpus.py`).
What a callback writes where it is called, which is another step's, is left out
on both sides.
"""

from __future__ import annotations

import random
import re
from collections.abc import Mapping
from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag import engine_frame, python_engine
from codebase_rag import exceptions as ex
from codebase_rag.python_engine import PythonEdge, PythonPlacedCall, PythonPlacedCalls
from codebase_rag.tests.js_ts_calls_harness import damaged, written_repo
from codebase_rag.tests.python_calls_corpus import (
    CALLS_LIBRARY,
    generated_calling_sources,
)
from codebase_rag.tests.python_calls_harness import PROJECT
from codebase_rag.tests.python_edges_harness import (
    Corner,
    Files,
    Written,
    assert_corner,
    assert_same,
    edges_by_label,
)
from codebase_rag.tests.python_engine_corpus import written_snippets

_SEEDS = (9301, 9302, 9303)
_GENERATED = 80
_DAMAGED = 260

_LIB: Files = {
    "one.py": """\
from typing import Protocol
def run(): ...
class Job:
    def __init__(self, name=None): ...
    def run(self): ...
    def stop(self): ...
class Night(Job):
    def __init__(self): ...
    def run(self): ...
class Late(Night):
    def stop(self): ...
class Plain:
    def run(self): ...
class Runs(Protocol):
    def run(self): ...
    def stop(self): ...
class Opens(Protocol):
    def open(self): ...
class Door:
    def open(self): ...
""",
    "two.py": "def run(): ...\ndef lonely(): ...\n",
}
_THREE = "class Three:\n    def only(self): ...\n"


def _corner(text: str, writes: Mapping[str, str], **others: str) -> Corner:
    files = {f"{module}.py": source for module, source in others.items()}
    return Corner({**_LIB, **files, "a.py": text}, writes)


CORNERS: dict[str, Corner] = {
    # What makes an instance is the class's own `__init__`, not one it inherits.
    "a_class_is_called": _corner(
        """\
from one import Job, Late, Plain
def go():
    Job()  # own
    Late()  # inherited
    Plain()  # none
""",
        {
            "own": "new one.Job one.Job.__init__",
            "inherited": "new one.Late",
            "none": "new one.Plain",
        },
    ),
    # A class that two ways through the file define is made on either of them.
    "a_class_defined_twice": _corner(
        """\
import sys
if sys.platform == "win32":
    class Pipe:
        def __init__(self): ...
        def read(self): ...
elif sys.platform:
    class Pipe:
        def read(self): ...
else:
    def Pipe(): ...
def go(pipe: Pipe):
    Pipe()  # made
    pipe.read()  # read
""",
        {
            "made": "a.Pipe.__init__ a.Pipe@10+ new a.Pipe+ new a.Pipe@7+",
            "read": "a.Pipe.read",
        },
    ),
    "a_function_that_a_class_replaces": _corner(
        """\
import sys
if sys.platform:
    def Pipe(): ...
else:
    class Pipe:
        def __init__(self): ...
def go():
    Pipe()  # made
""",
        {
            "made": "a.Pipe+ a.Pipe@5.__init__+ new a.Pipe@5+",
        },
    ),
    # The instance is of the class or of any below it that has the method.
    "a_method_called_on_self": _corner(
        """\
from one import Job, Plain
class Own:
    def go(self):
        self.run()  # by_name
        self.stop()  # only_below
    def typed(self: Plain):
        self.run()  # of_another
    def rebound(self):
        self = Plain()
        self.run()  # rebound
    def same(self: "Own"):
        self.run()  # annotated
    @classmethod
    def made(cls):
        cls.run(cls())  # by_class
    def run(self): ...
class Below(Own):
    def __init__(self): ...
    def run(self): ...
class Lowest(Below):
    def __init__(self): ...
    def stop(self): ...
""",
        {
            "by_name": "a.Below.run a.Own.run a.Own.run",
            "only_below": "a.Lowest.stop a.Lowest.stop",
            "of_another": "one.Plain.run",
            "rebound": "one.Plain.run",
            "annotated": "a.Below.run a.Own.run a.Own.run",
            "by_class": "a.Below.__init__+ a.Below.run a.Lowest.__init__+ a.Own.run a.Own.run new a.Own",
        },
    ),
    "the_class_a_method_is_given": _corner(
        """\
class Own:
    def __init__(self): ...
    @classmethod
    def open(cls):
        return cls()  # own
class Below(Own):
    def __init__(self): ...
    @classmethod
    def other(cls):
        return cls()  # below
""",
        {
            "own": "a.Below.__init__+ a.Own.__init__+ new a.Own",
            "below": "a.Below.__init__ new a.Below",
        },
    ),
    # A protocol's method is run by the classes that have all it asks for.
    "a_method_of_a_protocol": _corner(
        """\
from one import Opens, Runs
class Empty(Runs): ...
def go(runs: Runs, opens: Opens, empty: Empty):
    runs.run()  # several
    opens.open()  # one
    empty.run()  # inherited
""",
        {
            "several": "one.Job.run+ one.Night.run+",
            "one": "one.Door.open",
            "inherited": "one.Job.run+ one.Night.run+",
        },
    ),
    "another_name_of_a_method": _corner(
        """\
class Own:
    def slow(self): ...
    def fast(self): ...
    run = slow
    if open:
        run = fast
    only = slow
    def go(self):
        self.run()  # either
        self.only()  # only
def go(own: Own):
    own.run()  # variable
""",
        {
            "either": "a.Own.fast+ a.Own.slow a.Own.slow+",
            "only": "a.Own.slow a.Own.slow",
            "variable": "a.Own.fast+ a.Own.slow+",
        },
    ),
    # Where the import fails, the module's own function runs.
    "an_import_that_may_fail": _corner(
        """\
try:
    from one import run
except ImportError:
    def run(): ...
def go():
    run()  # either
""",
        {
            "either": "a.run? a.run? one.run?",
        },
    ),
    "a_with_statement": _corner(
        """\
from contextlib import contextmanager
import one
class Lock:
    def __enter__(self) -> "Lock": ...
    def __exit__(self, *given): ...
    async def __aenter__(self): ...
    async def __aexit__(self, *given): ...
class Child(Lock):
    def __enter__(self): ...
@contextmanager
def opened(): ...
def go(lock: Lock, child: Child):
    with lock:  # variable
        ...
    with child as held:  # inherited
        ...
    with Lock() as held:  # made
        ...
    with (lock, child):  # both
        ...
    with opened():  # function
        ...
    with one.Plain():  # lacking
        ...
def again(lock: Lock, flag):
    with lock:  # before
        ...
    lock = Child()
    with lock:  # replaced
        ...
    if flag:
        lock = Lock()
    with lock:  # either
        ...
async def wait(lock: Lock):
    async with lock:  # waited
        ...
""",
        {
            "variable": "a.Lock.__enter__ a.Lock.__exit__",
            "inherited": "a.Child.__enter__ a.Lock.__exit__",
            "made": "a.Lock.__enter__ a.Lock.__exit__ new a.Lock",
            "both": "a.Child.__enter__ a.Lock.__enter__ a.Lock.__exit__ a.Lock.__exit__",
            "function": "a.opened",
            "lacking": "new one.Plain",
            "before": "a.Lock.__enter__ a.Lock.__exit__",
            "replaced": "a.Child.__enter__ a.Lock.__exit__",
            "either": "a.Child.__enter__ a.Lock.__enter__ a.Lock.__exit__ a.Lock.__exit__",
            "waited": "a.Lock.__aenter__ a.Lock.__aexit__",
        },
    ),
    # What nothing but the name leads to is a guess.
    "a_member_found_by_its_name": _corner(
        """\
def go(jobs, given):
    (lambda door: door.open())(1)  # several
    (lambda job: job.stop())(1)  # more
    (lambda pipe: pipe.only())(1)  # one
    print(given)  # builtin
    given.append(1)  # library
""",
        {
            "several": "",
            "more": "",
            "one": "three.Three.only?",
            "builtin": "",
            "library": "",
        },
        three=_THREE,
    ),
}


class TestTheEngineWritesAsPython:
    @pytest.mark.parametrize("name", sorted(CORNERS))
    def test_on_a_corner(self, name: str, tmp_path: Path) -> None:
        assert_corner(CORNERS[name], tmp_path)

    def test_an_edge_says_where_its_call_stands_and_what_it_passes(
        self, tmp_path: Path
    ) -> None:
        """The member's name is where a call of one starts."""
        text = (
            "from one import Plain, run\n"
            "def go(plain: Plain, more, pipe):\n"
            "    run(1, name=more, *more, **more)  # plain\n"
            "    plain.run()  # member\n"
            "    (lambda pipe: pipe.only())(1)  # guess\n"
        )
        files = {**_LIB, "a.py": text, "three.py": _THREE}
        read = Written(written_repo(tmp_path / "repo", files), tmp_path)

        assert_same(read)

        properties = {
            label: edge.properties for label, (edge,) in edges_by_label(read).items()
        }
        assert properties == {
            "plain": {
                **{"line": 3, "col": 4, "end_line": 3, "end_col": 36},
                **{"arg_count": 2, "kwarg_names": ["name"]},
                **{"star_args": True, "star_kwargs": True},
                "resolution": "exact",
            },
            "member": {
                **{"line": 4, "col": 10, "end_line": 4, "end_col": 15},
                **{"arg_count": 0, "kwarg_names": []},
                "resolution": "exact",
            },
            "guess": {
                **{"line": 5, "col": 23, "end_line": 5, "end_col": 29},
                **{"arg_count": 0, "kwarg_names": []},
                **{"resolution": "heuristic", "heuristic_kind": "unique_name"},
                "candidates": 1,
            },
        }

    def test_on_every_python_source_the_tests_write(self, tmp_path: Path) -> None:
        files = {
            f"s{index:04d}/s.py": text for index, text in enumerate(written_snippets())
        }

        size = assert_same(Written(written_repo(tmp_path / "repo", files), tmp_path))

        # The corpus must not shrink unnoticed: 2,560 edges, 525 of them to a class
        # that is made, 301 to what is only referred to, 231 a guess and 178 to one
        # of several definitions, when this was written.
        assert size.edges > 2300
        assert size.instances > 450
        assert size.references > 260
        assert size.guesses > 200
        assert size.several > 150

    @pytest.mark.parametrize("seed", _SEEDS)
    def test_on_generated_files(self, seed: int, tmp_path: Path) -> None:
        rng = random.Random(seed)
        files = CALLS_LIBRARY | generated_calling_sources(rng, _GENERATED)

        size = assert_same(Written(written_repo(tmp_path / "repo", files), tmp_path))

        # 856 edges or more for each seed, 302 of them to a class that is made, 207
        # to what is only referred to, 203 a guess and 136 to one of several
        # definitions.
        assert size.edges > 750
        assert size.instances > 260
        assert size.references > 180
        assert size.guesses > 170
        assert size.several > 110

    def test_on_damaged_sources(self, tmp_path: Path) -> None:
        rng = random.Random(_SEEDS[0])
        sources = {
            f"d{index:04d}/s.py": text
            for index, text in enumerate(rng.sample(written_snippets(), _DAMAGED))
        }
        sources |= generated_calling_sources(rng, _DAMAGED // 4)
        files = {path: damaged(rng, text) for path, text in sources.items()}
        repo = written_repo(tmp_path / "repo", CALLS_LIBRARY | files)

        size = assert_same(Written(repo, tmp_path))

        # 700 edges, 252 of them to a class that is made, 153 to what is only
        # referred to, 209 a guess and 121 to one of several definitions.
        assert size.edges > 600
        assert size.instances > 220
        assert size.references > 130
        assert size.guesses > 180
        assert size.several > 100


@pytest.fixture(scope="module")
def generated(tmp_path_factory: pytest.TempPathFactory) -> Written:
    """One generated repository, for the tests that ask the engine again."""
    root = tmp_path_factory.mktemp("edges")
    files = CALLS_LIBRARY | generated_calling_sources(random.Random(3), 40)
    return Written(written_repo(root / "repo", files), root)


class TestTheEngineIsAsked:
    def test_on_one_thread_two_and_every_core(self, generated: Written) -> None:
        def on(threads: int) -> dict[str, list[list[PythonEdge] | None]]:
            made = engine_frame.new_engine(threads)
            assert made is not None, "the extension lacks the engine; rebuild it"
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(engine_frame, "engine", lambda: made)
                return generated.engine()

        one = on(1)

        assert one == generated.engine()
        assert on(2) == one

    def test_in_another_order_of_the_modules(self, generated: Written) -> None:
        """What is known of a protocol or a class answers the next module's
        calls, so an answer that leaned on who asked first would show."""
        before, asked = generated.engine(), generated.asked

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(generated, "asked", dict(reversed(asked.items())))
            assert generated.engine() == before

    def test_what_its_file_does_not_hold_is_not_written(
        self, generated: Written
    ) -> None:
        """Neither a caller that is not there, nor a call."""
        module_qn = f"{PROJECT}.lib.one"
        source = generated.paths[module_qn].read_bytes()
        module = (0, len(source), cs.TS_PY_MODULE)
        nowhere = PythonPlacedCall(1, 2)
        gone = PythonPlacedCalls(module_qn, None, (1, 2, cs.TS_PY_CALL), {}, [nowhere])
        held = gone._replace(node=module)

        found = python_engine.python_edges(
            generated.linked,
            {},
            {module_qn: [gone, held], f"{PROJECT}.gone": [held]},
        )

        assert found == {module_qn: [None, []], f"{PROJECT}.gone": [None]}

    def test_an_extension_without_it_is_named(
        self, generated: Written, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(engine_frame, "engine", object)

        with pytest.raises(RuntimeError, match=re.escape(ex.PYTHON_ENGINE_MISSING)):
            python_engine.python_edges(generated.linked, {}, {})
