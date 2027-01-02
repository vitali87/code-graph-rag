"""Which definitions a Python call can reach, on the Rust engine against
Python's call pass.

docs/reports/PHASE4_PYTHON.md, step 7, part 4: before the call pass writes an
edge it decides which definitions a call can reach, and how sure that is
(`CallProcessor._ingest_named_call`). It reads the type of the receiver where
the call stands, what the caller's own variables hold there, and then what the
call's name leads to (part 3). The engine decides the same of its own trees
(`python_engine.python_reached`).

These tests index a repository on Python with the engine's fold of the same
files beside it and hold the engine's decision to Python's for every call. They
do so on corners of each rule (`CORNERS`, each with the answers written out, so
a corner both sides lost fails), on every Python source the tests write, whole
and damaged, and on generated files that call a library's definitions in every
way the rules tell apart (`python_calls_corpus.py`).
"""

from __future__ import annotations

import random
import re
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

import pytest
from tree_sitter import Node

from codebase_rag import constants as cs
from codebase_rag import engine_frame, python_engine
from codebase_rag import exceptions as ex
from codebase_rag.parsers.call_processor import CallProcessor, _CallScanContext
from codebase_rag.python_engine import (
    PythonCallee,
    PythonPlacedCall,
    PythonPlacedCalls,
    PythonReach,
)
from codebase_rag.tests.js_ts_calls_harness import damaged, written_repo
from codebase_rag.tests.python_calls_corpus import (
    CALLS_LIBRARY,
    generated_calling_sources,
)
from codebase_rag.tests.python_calls_harness import (
    PROJECT,
    IndexedCalls,
    MarkedLines,
    callee_of,
    spelled,
)
from codebase_rag.tests.python_engine_corpus import written_snippets

_SHOWN = 10
_SEEDS = (9201, 9202, 9203)
_GENERATED = 80
_DAMAGED = 260

type Files = Mapping[str, str]
type Views = Sequence[dict[str, str] | None]


class Corner(NamedTuple):
    """Files, and what the longest call on each marked line of `a.py` reaches:
    definitions, each with `?` after it for a guess and `+` for one of several,
    `-` and the type of a receiver that lacks the member, and `=` and the
    function whose result is called."""

    files: Files
    reaches: Mapping[str, str]


class _Decided:
    """What the call pass decides of one call."""

    def __init__(self, node: Node, name: str | None) -> None:
        self.node = node
        self.name = name
        self.callees: list[PythonCallee] = []
        self.missed: tuple[list[str | None], bool] | None = None
        self.factory: tuple[str, bool] | None = None

    def reach(self) -> PythonReach | None:
        if not self.name:
            return None
        return PythonReach(self.name, self.callees, self.missed, self.factory)


class _Asking(NamedTuple):
    calls: PythonPlacedCalls
    decided: list[_Decided]


class Reached(IndexedCalls):
    """An indexed repository, with what the call pass decided of each call."""

    def __init__(self, repo: Path, scratch: Path) -> None:
        self.asked: dict[str, list[_Asking]] = {}
        self._now: _Decided | None = None
        super().__init__(repo, scratch, self._record)

    def _note(self, ctx: _CallScanContext, node: Node, name: str | None) -> _Decided:
        caller = self.asked[ctx.module_qn][-1]
        assert caller.calls.caller_qn == ctx.caller_qn
        if not caller.calls.calls:
            # Its first call says which class it is in and its variables' types.
            calls = caller.calls._replace(
                class_context=ctx.class_context,
                local_types=dict(ctx.local_var_types or {}),
            )
            caller = _Asking(calls, caller.decided)
            self.asked[ctx.module_qn][-1] = caller
        caller.calls.calls.append(PythonPlacedCall(node.start_byte, node.end_byte))
        caller.decided.append(_Decided(node, name))
        return caller.decided[-1]

    def _record(self, patch: pytest.MonkeyPatch) -> None:
        enter = CallProcessor._record_python_shadowed_imports
        name = CallProcessor._ingest_named_call
        unnamed = CallProcessor._ingest_unnamed_callee
        resolve = CallProcessor._ingest_resolved_call
        miss = CallProcessor._record_field_call
        make = CallProcessor._record_factory_call

        def entered(
            processor: CallProcessor, caller_node: Node, caller_qn: str, module_qn: str
        ) -> None:
            enter(processor, caller_node, caller_qn, module_qn)
            spot = (caller_node.start_byte, caller_node.end_byte, caller_node.type)
            calls = PythonPlacedCalls(caller_qn, None, spot, {}, [])
            self.asked.setdefault(module_qn, []).append(_Asking(calls, []))

        def named(
            processor: CallProcessor, ctx: _CallScanContext, node: Node, called: str
        ) -> None:
            self._now = self._note(ctx, node, called) if ctx.is_python else None
            name(processor, ctx, node, called)
            self._now = None

        def nameless(
            processor: CallProcessor, ctx: _CallScanContext, node: Node
        ) -> None:
            if ctx.is_python and node.type == cs.TS_PY_CALL:
                self._note(ctx, node, None)
            unnamed(processor, ctx, node)

        def resolved(
            processor: CallProcessor,
            ctx: _CallScanContext,
            node: Node,
            called: str,
            callee: tuple[str, str],
        ) -> None:
            if self._now is not None:
                found = callee_of(callee, processor._resolver)
                self._now.callees.append(found)
            resolve(processor, ctx, node, called, callee)

        def missed(
            processor: CallProcessor,
            ctx: _CallScanContext,
            node: Node,
            called: str,
            views: Views,
            incomplete: bool = False,
        ) -> None:
            receiver, dot, _ = called.rpartition(cs.SEPARATOR_DOT)
            if self._now is not None and dot:
                receivers = [(view or {}).get(receiver) for view in views]
                self._now.missed = (receivers, incomplete)
            miss(processor, ctx, node, called, views, incomplete)

        def made(
            processor: CallProcessor,
            node: Node,
            scope_qn: str,
            factory_qn: str,
            module_qn: str,
            local_var_types: dict[str, str] | None,
            class_context: str | None,
            language: cs.SupportedLanguage,
            depth: int = 1,
            callbacks_only: bool = False,
        ) -> None:
            if self._now is not None and node == self._now.node:
                self._now.factory = (factory_qn, not callbacks_only)
            make(
                processor,
                node,
                scope_qn,
                factory_qn,
                module_qn,
                local_var_types,
                class_context,
                language,
                depth,
                callbacks_only,
            )

        patch.setattr(CallProcessor, "_record_python_shadowed_imports", entered)
        patch.setattr(CallProcessor, "_ingest_named_call", named)
        patch.setattr(CallProcessor, "_ingest_unnamed_callee", nameless)
        patch.setattr(CallProcessor, "_ingest_resolved_call", resolved)
        patch.setattr(CallProcessor, "_record_field_call", missed)
        patch.setattr(CallProcessor, "_record_factory_call", made)

    def engine(self) -> dict[str, list[list[PythonReach | None] | None]]:
        return python_engine.python_reached(
            self.linked,
            self.foreign_bases,
            {
                module_qn: [asking.calls for asking in callers]
                for module_qn, callers in self.asked.items()
            },
        )

    def compared(
        self,
    ) -> Iterator[tuple[str, _Decided, PythonReach | None]]:
        """Each call with its module, and the engine's answer."""
        found = self.engine()
        for module_qn, callers in self.asked.items():
            for asking, answers in zip(callers, found[module_qn], strict=True):
                assert answers is not None, (module_qn, asking.calls)
                for decided, engine in zip(asking.decided, answers, strict=True):
                    yield module_qn, decided, engine


class Size(NamedTuple):
    """How many calls were compared, how many of them reach a definition, how
    many reach several, and how many lack the member in one view."""

    calls: int
    reaching: int
    several: int
    missed: int


def _assert_same(read: Reached) -> Size:
    calls = reaching = several = missing = 0
    differences: list[str] = []
    for module_qn, decided, engine in read.compared():
        python = decided.reach()
        calls += 1
        reaching += bool(decided.callees)
        several += len(decided.callees) > 1
        missing += decided.missed is not None
        if python != engine:
            row = decided.node.start_point[0] + 1
            differences.append(
                f"{decided.name} in {module_qn}:{row}:\n"
                f"  Python {python}\n  engine {engine}"
            )
    assert not differences, (
        f"{len(differences)} calls reach something else on the engine; "
        f"the first {_SHOWN}:\n" + "\n".join(differences[:_SHOWN])
    )
    return Size(calls, reaching, several, missing)


def _written(reach: PythonReach | None) -> str:
    """A decision as `Corner` writes it."""
    if reach is None:
        return "nameless"
    parts = [spelled(callee) or "" for callee in reach.callees]
    if reach.missed is not None:
        receivers, incomplete = reach.missed
        types = [f"-{receiver or ''}" for receiver in receivers]
        parts += [*types, *(["..."] if incomplete else [])]
    if reach.factory is not None:
        factory_qn, exact = reach.factory
        name = factory_qn.removeprefix(f"{PROJECT}.")
        parts.append(f"={name}{'' if exact else '?'}")
    return " ".join(parts)


def _reached(read: Reached) -> dict[str, str]:
    """What the longest call on each marked line of `a.py` reaches."""
    lines = MarkedLines((read.repo / "a.py").read_text(encoding="utf-8"))
    longest: dict[str, tuple[int, str]] = {}
    for module_qn, decided, engine in read.compared():
        if module_qn != f"{PROJECT}.a":
            continue
        label = lines.label_at(decided.node.start_byte)
        length = len(decided.name or "")
        if label is not None and longest.get(label, (-1, ""))[0] < length:
            longest[label] = (length, _written(engine))
    return {label: reached for label, (_, reached) in longest.items()}


_LIB: Files = {
    "one.py": """\
from enum import Enum
from typing import Generic, TypeVar
T = TypeVar("T")
def run(): ...
def stop(): ...
def make() -> "Job":
    return Job()
def maker():
    def made(): ...
    return made
class Base:
    def run(self): ...
    def stop(self): ...
class Job(Base):
    def run(self) -> "Job":
        return self
    def start(self): ...
class Kit:
    def run(self): ...
    def pack(self): ...
class Box(Generic[T]):
    def get(self) -> T: ...
    def put(self, item: T): ...
class Color(Enum):
    RED = 1
    class Shade:
        def mix(self): ...
    def name_it(self): ...
""",
    "two.py": "def run(): ...\ndef lonely(): ...\n",
}


def _corner(text: str, reaches: Mapping[str, str], **others: str) -> Corner:
    files = {f"{module}.py": source for module, source in others.items()}
    return Corner({**_LIB, **files, "a.py": text}, reaches)


CORNERS: dict[str, Corner] = {
    # What a comprehension and a lambda bind is another variable than the
    # caller's of that name.
    "a_name_bound_around_the_call": _corner(
        """\
from one import Job, Kit
def go(job: Kit, jobs: list[Job]):
    [job.run() for job in jobs]  # comprehension
    (lambda job: job.pack())(1)  # argument
    (lambda job=job: job.pack())()  # default
    job.run()  # outside
""",
        {
            "comprehension": "one.Job.run",
            "argument": "one.Kit.pack?",
            "default": "one.Kit.pack",
            "outside": "one.Kit.run",
        },
    ),
    # `self` is the instance until it is given another value.
    "self_given_another_value": _corner(
        """\
from one import Kit
class Own:
    def pack(self): ...
    def go(self):
        self.pack()  # before
        self = Kit()
        self.pack()  # after
    def typed(self: Kit):
        self.pack()  # annotated
""",
        {
            "before": "a.Own.pack?",
            "after": "one.Kit.pack",
            "annotated": "one.Kit.pack",
        },
    ),
    # What a test, a cast, an item and a mapping's view say a receiver is.
    "a_receiver_typed_where_it_is_read": _corner(
        """\
from typing import cast
import one
from one import Base, Job, Kit
def go(given, jobs: list[Job], by_name: dict[str, Kit]):
    if isinstance(given, Kit):
        given.run()  # tested
    given.run()  # untested
    cast(Kit, given).run()  # cast
    jobs[0].start()  # item
    jobs[0].gone()  # lacking
    for name, kit in by_name.items():
        kit.pack()  # value
    for at, job in enumerate(jobs):
        job.start()  # counted
    one.Kit().pack()  # made
""",
        {
            "tested": "one.Kit.run",
            "untested": "-",
            "cast": "one.Kit.run",
            "item": "one.Job.start",
            "lacking": "-demo.one.Job",
            "value": "one.Kit.pack",
            "counted": "one.Job.start",
            "made": "one.Kit.pack",
        },
    ),
    # A generic's method hands back what its parameter stands for.
    "an_instance_of_a_generic": _corner(
        """\
from one import Box, Job, Kit
class Jobs(Box[Job]): ...
def go(box: Box[Kit], jobs: Jobs):
    box.get().run()  # annotated
    jobs.get().run()  # inherited
    mine = Box[Kit]()  # applied
    mine.get().pack()  # called
    kit = mine.get()
    kit.pack()  # held
    mine.put(kit)  # own
""",
        {
            "annotated": "one.Kit.run",
            "inherited": "one.Job.run",
            "applied": "one.Box",
            "called": "one.Kit.pack",
            "held": "one.Kit.pack",
            "own": "one.Box.put",
        },
    ),
    # What a variable holds where it is called, by the values that reach it.
    "a_variable_given_several_values": _corner(
        """\
from one import Base, Job, Kit, run, stop
def go(flag, kit: Kit):
    job = Job()
    job.start()  # first
    job = Kit()
    job.pack()  # second
    if flag:
        job = Base()
    job.run()  # either
    job.pack()  # one_lacks_it
    act = run
    act()  # function
    if flag:
        act = stop
    act()  # functions
    if flag:
        kit = Job()
    kit.run()  # parameter
    if flag:
        kit = flag
    kit.run()  # unknown
""",
        {
            "first": "one.Job.start",
            "second": "one.Kit.pack",
            "either": "one.Kit.run+ one.Base.run+",
            "one_lacks_it": "one.Kit.pack+ -Base ...",
            "function": "one.run",
            "functions": "one.run one.stop",
            "parameter": "one.Kit.run+ one.Job.run+",
            "unknown": "one.Kit.run+ one.Job.run+",
        },
    ),
    # Each member of a union is another receiver.
    "a_union": _corner(
        """\
from one import Base, Job, Kit
class Own:
    def __init__(self, held: "Job | Kit"):
        self.held = held
    def go(self):
        self.held.run()  # attribute
def go(given: Job | Kit, may: "Kit | None"):
    given.run()  # both
    given.start()  # one
    given.gone()  # neither
    may.pack()  # optional
""",
        {
            "attribute": "one.Job.run+ one.Kit.run+",
            "both": "one.Job.run+ one.Kit.run+",
            "one": "one.Job.start+ -Kit ...",
            "neither": "-Job -Kit",
            "optional": "one.Kit.pack",
        },
    ),
    # Either of two imports may have run.
    "an_import_on_one_of_two_ways": _corner(
        """\
try:
    from one import run
except ImportError:
    from two import run
def go():
    run()  # either
""",
        {"either": "one.run? two.run?"},
    ),
    # A method of the class around the caller does not hide the import: no name
    # of a class is seen by the functions in it.
    "an_import_beside_a_method_of_its_name": _corner(
        """\
if open:
    from one import run
else:
    from two import run
class Own:
    def run(self): ...
    def go(self):
        run()  # either
    def keep(self):
        def run(): ...
        run()  # own
""",
        {"either": "one.run? two.run?", "own": "a.Own.keep.run"},
    ),
    # `cls()` makes an instance of the class, until `cls` holds another value.
    "the_class_a_method_is_given": _corner(
        """\
from one import Kit
class Own:
    @classmethod
    def open(cls):
        cls()  # own
    @classmethod
    def other(cls):
        cls = Kit
        cls()  # rebound
    @classmethod
    def named(kind):
        kind()  # by_another_name
    def method(cls):
        cls()  # instance
""",
        {
            "own": "a.Own",
            "rebound": "one.Kit",
            "by_another_name": "a.Own",
            "instance": "",
        },
    ),
    # A class's body runs the methods it has defined by then.
    "a_method_called_by_the_class_body": _corner(
        """\
from one import stop
class Own:
    early = stop()  # before
    def stop(): ...
    late = stop()  # after
    del stop
    gone = stop()  # deleted
""",
        {"before": "one.stop", "after": "a.Own.stop", "deleted": "a.Own.stop?"},
    ),
    "a_member_of_an_enum": _corner(
        """\
from one import Color
def go():
    Color.RED.name_it()  # member
    Color["RED"].name_it()  # by_name
    Color.RED.gone()  # lacking
    Color.Shade.mix()  # nested
    Color.BLUE.name_it()  # no_member
""",
        {
            "member": "one.Color.name_it",
            "by_name": "one.Color.name_it",
            "lacking": "-",
            "nested": "one.Color.Shade.mix",
            "no_member": "-",
        },
    ),
    # A second name for a function, and one for what a function makes.
    "a_variable_that_stands_for_a_function": _corner(
        """\
from one import Kit, maker
NAME = "pack"
def go(kit: Kit, flag):
    act = kit.run
    act()  # alias
    other = getattr(kit, "pack")
    other()  # asked
    third = getattr(kit, NAME)
    third()  # by_constant
    fourth = kit.run if flag else kit.pack
    fourth()  # conditional
    made = maker()
    made()  # factory
""",
        {
            "alias": "one.Kit.run",
            "asked": "one.Kit.pack",
            "by_constant": "one.Kit.pack",
            "conditional": "one.Kit.run",
            "factory": "=one.maker",
        },
    ),
    # An element's method is not one of whatever holds the elements.
    "an_element_of_a_container": _corner(
        """\
from one import Job, Kit
class Own:
    def __init__(self):
        self.kits: list[Kit] = []
    def go(self):
        self.kits[0].pack()  # attribute
        self.kits[1:].lonely()  # slice
def go(kits: list[Kit], more: list[Job], flag):
    kits[0].pack()  # parameter
    kits[0].start()  # lacking
    if flag:
        kits = more
    kits[0].start()  # replaced
""",
        {
            "attribute": "one.Kit.pack",
            "slice": "-",
            "parameter": "one.Kit.pack",
            "lacking": "-demo.one.Kit",
            "replaced": "-",
        },
    ),
    "a_call_of_no_name": _corner(
        """\
from one import maker
def go(table):
    table["run"]()  # item
    maker()()  # result
""",
        {"item": "nameless", "result": "one.maker"},
    ),
}


class TestTheEngineDecidesAsPython:
    @pytest.mark.parametrize("name", sorted(CORNERS))
    def test_on_a_corner(self, name: str, tmp_path: Path) -> None:
        files, reaches = CORNERS[name]
        read = Reached(written_repo(tmp_path / "repo", files), tmp_path)

        _assert_same(read)

        reached = _reached(read)
        assert {label: reached[label] for label in reaches} == dict(reaches)

    def test_on_every_python_source_the_tests_write(self, tmp_path: Path) -> None:
        files = {
            f"s{index:04d}/s.py": text for index, text in enumerate(written_snippets())
        }

        size = _assert_same(Reached(written_repo(tmp_path / "repo", files), tmp_path))

        # The corpus must not shrink unnoticed: of 5,997 calls 1,783 reached a
        # definition, 12 of them several, and 2,035 lacked a member when this was
        # written.
        assert size.calls > 5300
        assert size.reaching > 1550
        assert size.several > 8
        assert size.missed > 1800

    @pytest.mark.parametrize("seed", _SEEDS)
    def test_on_generated_files(self, seed: int, tmp_path: Path) -> None:
        rng = random.Random(seed)
        files = CALLS_LIBRARY | generated_calling_sources(rng, _GENERATED)

        size = _assert_same(Reached(written_repo(tmp_path / "repo", files), tmp_path))

        # 1,620 calls or more for each seed, 387 of them reaching a definition, 12
        # several, and 800 lacking a member.
        assert size.calls > 1400
        assert size.reaching > 340
        assert size.several > 8
        assert size.missed > 700

    def test_on_damaged_sources(self, tmp_path: Path) -> None:
        rng = random.Random(_SEEDS[0])
        sources = {
            f"d{index:04d}/s.py": text
            for index, text in enumerate(rng.sample(written_snippets(), _DAMAGED))
        }
        sources |= generated_calling_sources(rng, _DAMAGED // 4)
        files = {path: damaged(rng, text) for path, text in sources.items()}
        repo = written_repo(tmp_path / "repo", CALLS_LIBRARY | files)

        size = _assert_same(Reached(repo, tmp_path))

        # 1,848 calls, 470 of them reaching a definition, 19 several, and 802 lacking
        # a member.
        assert size.calls > 1600
        assert size.reaching > 410
        assert size.several > 12
        assert size.missed > 700


@pytest.fixture(scope="module")
def generated(tmp_path_factory: pytest.TempPathFactory) -> Reached:
    """One generated repository, for the tests that ask the engine again."""
    root = tmp_path_factory.mktemp("reached")
    files = CALLS_LIBRARY | generated_calling_sources(random.Random(2), 40)
    return Reached(written_repo(root / "repo", files), root)


class TestTheEngineIsAsked:
    def test_on_one_thread_two_and_every_core(self, generated: Reached) -> None:
        def on(threads: int) -> dict[str, list[list[PythonReach | None] | None]]:
            made = engine_frame.new_engine(threads)
            assert made is not None, "the extension lacks the engine; rebuild it"
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(engine_frame, "engine", lambda: made)
                return generated.engine()

        one = on(1)

        assert one == generated.engine()
        assert on(2) == one

    def test_in_another_order_of_the_modules(self, generated: Reached) -> None:
        """What is known of a class or a name answers the next module's calls,
        so an answer that leaned on who asked first would show."""
        before, asked = generated.engine(), generated.asked

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(generated, "asked", dict(reversed(asked.items())))
            assert generated.engine() == before

    def test_what_its_file_does_not_hold_is_not_answered(
        self, generated: Reached
    ) -> None:
        """Neither a caller that is not there, nor a call."""
        module_qn = f"{PROJECT}.lib.one"
        source = generated.paths[module_qn].read_bytes()
        module = (0, len(source), cs.TS_PY_MODULE)
        nowhere = PythonPlacedCall(1, 2)
        gone = PythonPlacedCalls(module_qn, None, (1, 2, cs.TS_PY_CALL), {}, [nowhere])
        held = gone._replace(node=module)

        found = python_engine.python_reached(
            generated.linked,
            {},
            {module_qn: [gone, held], f"{PROJECT}.gone": [held]},
        )

        assert found == {module_qn: [None, [None]], f"{PROJECT}.gone": [None]}

    def test_an_extension_without_it_is_named(
        self, generated: Reached, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(engine_frame, "engine", object)

        with pytest.raises(RuntimeError, match=re.escape(ex.PYTHON_ENGINE_MISSING)):
            python_engine.python_reached(generated.linked, {}, {})
