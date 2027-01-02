"""What the name of a Python call leads to, on the Rust engine against Python's
call pass.

docs/reports/PHASE4_PYTHON.md, step 7, part 3: `CallResolver` answers each call
by rules that go from what is sure to what is a guess. What the caller itself
binds comes first, then a member of what a call gives, of a typed variable and
of an import, what a module's variable holds, and last any definition of the
name. The engine answers the same of its own index and trees
(`python_engine.python_callees`), and says as Python does how sure it is.

These tests index a repository on Python with the engine's fold of the same
files beside it and hold the engine's answer to Python's for every call the
call pass asked about, in the order it asked. They do so on corners of each
rule (`CORNERS`, each with the answers written out, so a corner both sides lost
fails), on every Python source the tests write, whole and damaged, and on
generated files that call a library's definitions in every way the rules tell
apart (`python_calls_corpus.py`).
"""

from __future__ import annotations

import random
import re
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import NamedTuple

import pytest
from tree_sitter import Node

from codebase_rag import constants as cs
from codebase_rag import engine_frame, python_engine
from codebase_rag import exceptions as ex
from codebase_rag.engine_frame import PythonLinkedHandle
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.call_processor import CallProcessor
from codebase_rag.parsers.call_resolver import CallResolver, NameMatch
from codebase_rag.python_engine import PythonCall, PythonCallee, PythonCalls
from codebase_rag.tests.js_ts_calls_harness import damaged, written_repo
from codebase_rag.tests.python_calls_corpus import (
    CALLS_LIBRARY,
    generated_calling_sources,
)
from codebase_rag.tests.python_engine_beside import fold_beside_pass_2
from codebase_rag.tests.python_engine_corpus import written_snippets
from evals.cgr_graph import _StatefulIngestor

PROJECT = "demo"
_SHOWN = 10
_SEEDS = (9101, 9102, 9103)
_GENERATED = 80
_DAMAGED = 260

type Files = Mapping[str, str]
# A caller's node as the engine finds it again: start byte, end byte, kind.
type Spot = tuple[int, int, str]


class Corner(NamedTuple):
    """Files, and what the longest call on each marked line of `a.py` leads to:
    a definition, with `?` after it where that is a guess, or None."""

    files: Files
    leads: Mapping[str, str | None]


class _Asking(NamedTuple):
    """One caller's calls as the call pass makes them, with its answers."""

    calls: PythonCalls
    answers: list[PythonCallee]


class Called:
    """An indexed repository, with each call the call pass resolved."""

    def __init__(self, repo: Path, scratch: Path) -> None:
        self.repo = repo
        self.asked: dict[str, list[_Asking]] = {}
        # The caller entered last, until its first call says its class.
        self._entered: tuple[str, str, Spot] | None = None
        self._depth = 0
        parsers, queries = load_parsers()
        updater = GraphUpdater(
            ingestor=_StatefulIngestor(),
            repo_path=repo,
            parsers=parsers,
            queries=queries,
            project_name=PROJECT,
            skip_embeddings=True,
            state_dir=scratch / "state",
        )
        with pytest.MonkeyPatch.context() as patch:
            fold_beside_pass_2(patch)
            self._record(patch)
            updater.run(force=True)
        self._leave()
        index = updater.python_engine_index
        assert index is not None, "the run did not reach stage 6"
        self.linked: PythonLinkedHandle = index.linked
        self.resolver = updater.factory.call_processor._resolver
        self.paths = updater.factory.definition_processor.module_qn_to_file_path
        self.foreign_bases = {
            class_qn: bases
            for class_qn, bases in self.resolver.class_inheritance.items()
            if self.resolver._module_language(class_qn) != cs.SupportedLanguage.PYTHON
        }

    def _leave(self) -> None:
        """Note the caller entered last, when it made no call."""
        if self._entered is not None:
            module_qn, caller_qn, _spot = self._entered
            self._group(module_qn, caller_qn, None, {})

    def _group(
        self,
        module_qn: str,
        caller_qn: str | None,
        class_context: str | None,
        local_types: dict[str, str],
    ) -> _Asking:
        """The calls of `caller_qn` a next one belongs to: a caller entered
        since, and one whose class or types are others, begins anew."""
        entered = self._entered
        if entered is not None and entered[:2] != (module_qn, caller_qn):
            self._leave()
            entered = None
        self._entered = None
        groups = self.asked.setdefault(module_qn, [])
        last = groups[-1].calls if groups else None
        if entered is None and last is not None:
            same = (last.caller_qn, last.class_context, last.local_types)
            if same == (caller_qn, class_context, local_types):
                return groups[-1]
        node = None if entered is None else entered[2]
        calls = PythonCalls(caller_qn, class_context, node, dict(local_types), [])
        groups.append(_Asking(calls, []))
        return groups[-1]

    def _record(self, patch: pytest.MonkeyPatch) -> None:
        resolve = CallResolver.resolve_function_call
        read = CallProcessor._record_python_shadowed_imports

        def entered(
            processor: CallProcessor, caller_node: Node, caller_qn: str, module_qn: str
        ) -> None:
            read(processor, caller_node, caller_qn, module_qn)
            self._leave()
            spot = (caller_node.start_byte, caller_node.end_byte, caller_node.type)
            self._entered = (module_qn, caller_qn, spot)

        def resolved(
            resolver: CallResolver,
            call_name: str,
            module_qn: str,
            local_var_types: dict[str, str] | None = None,
            class_context: str | None = None,
            caller_qn: str | None = None,
            language: cs.SupportedLanguage | None = None,
            call_point: int | None = None,
            constructing: bool = False,
            receiver: cs.CallReceiver = cs.CallReceiver.OTHER,
            call_node: Node | None = None,
            *,
            require_bound_receiver: bool = False,
        ) -> tuple[str, str] | None:
            self._depth += 1
            try:
                found = resolve(
                    resolver,
                    call_name,
                    module_qn,
                    local_var_types,
                    class_context,
                    caller_qn,
                    language,
                    call_point,
                    constructing,
                    receiver,
                    call_node,
                    require_bound_receiver=require_bound_receiver,
                )
            finally:
                self._depth -= 1
            # A chain asks for its first call itself.
            if not self._depth and language == cs.SupportedLanguage.PYTHON:
                group = self._group(
                    module_qn, caller_qn, class_context, local_var_types or {}
                )
                group.calls.calls.append(
                    PythonCall(
                        call_name,
                        call_point,
                        constructing,
                        receiver,
                        require_bound_receiver,
                    )
                )
                group.answers.append(_callee(found, resolver))
            return found

        patch.setattr(CallResolver, "resolve_function_call", resolved)
        patch.setattr(CallProcessor, "_record_python_shadowed_imports", entered)

    def engine(self) -> dict[str, list[list[PythonCallee] | None]]:
        return python_engine.python_callees(
            self.linked,
            self.foreign_bases,
            {
                module_qn: [asking.calls for asking in callers]
                for module_qn, callers in self.asked.items()
            },
        )

    def compared(
        self,
    ) -> Iterator[tuple[str, PythonCalls, PythonCall, PythonCallee, PythonCallee]]:
        """Each call with its module and caller, and both answers."""
        found = self.engine()
        for module_qn, callers in self.asked.items():
            for asking, answers in zip(callers, found[module_qn], strict=True):
                assert answers is not None, (module_qn, asking.calls)
                for call, python, engine in zip(
                    asking.calls.calls, asking.answers, answers, strict=True
                ):
                    yield module_qn, asking.calls, call, python, engine


def _callee(found: tuple[str, str] | None, resolver: CallResolver) -> PythonCallee:
    verdict = resolver.last_verdict
    callee = None if found is None else (str(found[0]), found[1])
    if isinstance(verdict, NameMatch):
        return PythonCallee(
            callee, cs.EdgeResolution.HEURISTIC, (verdict.target, verdict.candidates)
        )
    return PythonCallee(callee, verdict, None)


class Size(NamedTuple):
    """How many calls were compared, how many of them lead to a definition for
    sure, and how many to one that is a guess."""

    calls: int
    sure: int
    guessed: int


def _assert_same(read: Called) -> Size:
    calls = sure = guessed = 0
    differences: list[str] = []
    for module_qn, caller, call, python, engine in read.compared():
        calls += 1
        is_sure = python.resolution == cs.EdgeResolution.EXACT
        sure += is_sure and python.callee is not None
        guessed += not is_sure and python.callee is not None
        if python != engine:
            differences.append(
                f"{call} in {caller.caller_qn or module_qn}:\n"
                f"  Python {python}\n  engine {engine}"
            )
    assert not differences, (
        f"{len(differences)} calls lead elsewhere on the engine; "
        f"the first {_SHOWN}:\n" + "\n".join(differences[:_SHOWN])
    )
    return Size(calls, sure, guessed)


_MARKED = re.compile(r"#\s*(?P<label>\w+)$", re.MULTILINE)


def _led(read: Called) -> dict[str, str | None]:
    """What the longest call on each marked line of `a.py` leads to."""
    source = (read.repo / "a.py").read_text(encoding="utf-8")
    lines = source.encode().splitlines(keepends=True)
    ends = [sum(map(len, lines[: at + 1])) for at in range(len(lines))]
    labels = {
        source.count("\n", 0, mark.start()): mark["label"]
        for mark in _MARKED.finditer(source)
    }
    longest: dict[str, tuple[int, str | None]] = {}
    for module_qn, _caller, call, _python, engine in read.compared():
        if module_qn != f"{PROJECT}.a" or call.call_point is None:
            continue
        line = next(at for at, end in enumerate(ends) if call.call_point < end)
        label = labels.get(line)
        if label is None or longest.get(label, (0, None))[0] >= len(call.name):
            continue
        longest[label] = (len(call.name), _spelled(engine))
    return {label: led for label, (_, led) in longest.items()}


def _spelled(answer: PythonCallee) -> str | None:
    if answer.callee is None:
        return None
    sure = answer.resolution == cs.EdgeResolution.EXACT
    return answer.callee[1].removeprefix(f"{PROJECT}.") + ("" if sure else "?")


_LIB: Files = {
    "one.py": """\
def run(): ...
def make() -> "Job":
    return Job()
class Base:
    def run(self): ...
    def stop(self): ...
class Job(Base):
    def run(self) -> "Job":
        return self
    def start(self): ...
    @property
    def left(self) -> "Base": ...
    def __call__(self): ...
    def __truediv__(self, other) -> "Base": ...
    class Part:
        def run(self): ...
job = Job()
go = run
""",
    "two.py": "def run(): ...\ndef lonely(): ...\nclass Job:\n    def stop(self): ...\n",
}


def _corner(text: str, leads: Mapping[str, str | None], **others: str) -> Corner:
    files = {f"{module}.py": source for module, source in others.items()}
    return Corner({**_LIB, **files, "a.py": text}, leads)


CORNERS: dict[str, Corner] = {
    # A definition in the caller, then one of the module, then an import's.
    "a_bare_name": _corner(
        """\
from one import run
def stop(): ...
def go():
    def stop(): ...
    stop()  # inner
    run()  # imported
def back():
    stop()  # own
    lonely()  # unbound
""",
        {
            "inner": "a.go.stop",
            "imported": "one.run",
            "own": "a.stop",
            "unbound": None,
        },
    ),
    # A parameter, and a name the caller binds, is no definition.
    "a_name_the_caller_binds": _corner(
        """\
def run(): ...
def go(run):
    run()  # parameter
def back(given):
    run = given
    run()  # bound
""",
        {"parameter": None, "bound": None},
    ),
    # The class's own method, one it inherits, one only a class below has, and
    # a second name of a method.
    "a_method_of_the_caller_s_own_class": _corner(
        """\
from one import Base
class Kept(Base):
    def start(self):
        self.start()  # own
        self.stop()  # inherited
        self.again()  # alias
        self.below()  # below
        self.__hidden()  # private
    def __hidden(self): ...
    again = start
    @classmethod
    def open(cls):
        cls.start()  # by_class
    @staticmethod
    def close(self):
        self.start()  # static
class Below(Kept):
    def below(self): ...
""",
        {
            "own": "a.Kept.start",
            "inherited": "one.Base.stop",
            "alias": "a.Kept.start",
            "below": "a.Below.below",
            "private": "a.Kept.__hidden",
            "by_class": "a.Kept.start",
        },
    ),
    # `super` starts above the class, and above the one it is given.
    "super": _corner(
        """\
from one import Base, Job
class Kept(Job):
    def run(self):
        super().run()  # above
        super(Kept, self).stop()  # given
        super(Job, self).run()  # from_its_base
        super().__init__()  # nowhere
""",
        {
            "above": "one.Job.run",
            "given": "one.Base.stop",
            "from_its_base": "one.Base.run",
            "nowhere": None,
        },
    ),
    # What a call, an operator and a literal give.
    "a_member_of_a_value": _corner(
        """\
import one
from one import Job, make
def go(job: Job):
    Job().run()  # made
    make().start()  # returned
    Job().run().start()  # chained
    (job / 2).stop()  # operator
    "a".run()  # literal
    [job].run()  # listed
    one.Job().left  # of_its_module
    one.Job().left.stop()  # of_its_member
""",
        {
            "made": "one.Job.run",
            "returned": "one.Job.start",
            "chained": "one.Job.start",
            "operator": "one.Base.stop",
            "literal": None,
            "listed": None,
            "of_its_module": "one.Job.left",
            "of_its_member": None,
        },
    ),
    # A variable by its type: of a parameter, an assignment and an attribute.
    "a_typed_variable": _corner(
        """\
import one
from one import Job
class Kept:
    def __init__(self):
        self.job = Job()
    def go(self, given: "Job | None"):
        self.job.start()  # attribute
        given.stop()  # parameter
        made = one.Job()
        made.start()  # variable
        made.gone()  # lacking
        made()  # called
""",
        {
            "attribute": "one.Job.start",
            "parameter": "one.Base.stop",
            "variable": "one.Job.start",
            "lacking": None,
        },
    ),
    # A module's variable holds a function, a class or an instance.
    "a_variable_of_a_module": _corner(
        """\
from one import Job, go, job
import one
handler = go
factory = Job
made = Job()
def back():
    handler()  # function
    factory()  # constructor
    made()  # instance
    go()  # imported
    job()  # imported_instance
    one.job()  # through_its_module
""",
        {
            "function": "one.run",
            "constructor": "one.Job",
            "instance": "one.Job.__call__",
            "imported": "one.run",
            "imported_instance": "one.Job.__call__",
            "through_its_module": "one.Job.__call__",
        },
    ),
    # By the module's own name, by another, and by a package's.
    "a_member_of_a_module": _corner(
        """\
import one
import two as other
import pkg.deep
import os
one.run()  # module
other.run()  # renamed
pkg.deep.run()  # dotted
one.Job.Part.run(None)  # nested
os.run()  # foreign
""",
        {
            "module": "one.run",
            "renamed": "two.run",
            "dotted": "pkg.deep.run",
            "nested": "one.Job.Part.run",
            "foreign": None,
        },
        **{"pkg/__init__": "", "pkg/deep": "def run(): ...\n"},
    ),
    # The one definition of a name is a guess; of several none is taken where
    # nothing says what the receiver is.
    "a_guess_by_the_name": _corner(
        """\
def go(given, job):
    given.start()  # only_one
    given.run()  # several
    job.run()  # by_the_parameter_s_name
""",
        {"only_one": "one.Job.start?", "several": None},
    ),
    "a_star_import": _corner(
        """\
from two import *
lonely()  # starred
""",
        {"starred": "two.lonely?"},
    ),
}


class TestTheEngineAnswersAsPython:
    @pytest.mark.parametrize("name", sorted(CORNERS))
    def test_on_a_corner(self, name: str, tmp_path: Path) -> None:
        files, leads = CORNERS[name]
        read = Called(written_repo(tmp_path / "repo", files), tmp_path)

        _assert_same(read)

        led = _led(read)
        assert {label: led[label] for label in leads} == dict(leads)

    def test_on_every_python_source_the_tests_write(self, tmp_path: Path) -> None:
        files = {
            f"s{index:04d}/s.py": text for index, text in enumerate(written_snippets())
        }

        size = _assert_same(Called(written_repo(tmp_path / "repo", files), tmp_path))

        # The corpus must not shrink unnoticed: of 11,517 calls 2,522 led to a
        # definition for sure and 448 to one that is a guess when this was
        # written.
        assert size.calls > 10000
        assert size.sure > 2200
        assert size.guessed > 380

    @pytest.mark.parametrize("seed", _SEEDS)
    def test_on_generated_files(self, seed: int, tmp_path: Path) -> None:
        rng = random.Random(seed)
        files = CALLS_LIBRARY | generated_calling_sources(rng, _GENERATED)

        size = _assert_same(Called(written_repo(tmp_path / "repo", files), tmp_path))

        # 2,143 calls or more for each seed, 450 of them sure and 172 a guess.
        assert size.calls > 1900
        assert size.sure > 400
        assert size.guessed > 150

    def test_on_damaged_sources(self, tmp_path: Path) -> None:
        rng = random.Random(_SEEDS[0])
        sources = {
            f"d{index:04d}/s.py": text
            for index, text in enumerate(rng.sample(written_snippets(), _DAMAGED))
        }
        sources |= generated_calling_sources(rng, _DAMAGED // 4)
        files = {path: damaged(rng, text) for path, text in sources.items()}
        repo = written_repo(tmp_path / "repo", CALLS_LIBRARY | files)

        size = _assert_same(Called(repo, tmp_path))

        # 2,610 calls, 403 of them sure and 142 a guess. Which sources are
        # drawn changes with every test that writes one.
        assert size.calls > 2200
        assert size.sure > 330
        assert size.guessed > 110


@pytest.fixture(scope="module")
def generated(tmp_path_factory: pytest.TempPathFactory) -> Called:
    """One generated repository, for the tests that ask the engine again."""
    root = tmp_path_factory.mktemp("called")
    files = CALLS_LIBRARY | generated_calling_sources(random.Random(1), 40)
    return Called(written_repo(root / "repo", files), root)


class TestTheEngineIsAsked:
    def test_on_one_thread_two_and_every_core(self, generated: Called) -> None:
        def on(threads: int) -> dict[str, list[list[PythonCallee] | None]]:
            made = engine_frame.new_engine(threads)
            assert made is not None, "the extension lacks the engine; rebuild it"
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(engine_frame, "engine", lambda: made)
                return generated.engine()

        one = on(1)

        assert one == generated.engine()
        assert on(2) == one

    def test_in_another_order_of_the_modules(self, generated: Called) -> None:
        """What is known of a class or a name answers the next module's calls,
        so an answer that leaned on who asked first would show."""
        before, asked = generated.engine(), generated.asked

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(generated, "asked", dict(reversed(asked.items())))
            assert generated.engine() == before

    def test_what_its_file_does_not_hold_is_not_answered(
        self, generated: Called, tmp_path: Path
    ) -> None:
        call = PythonCall("run", 0)
        gone = PythonCalls(None, None, (1, 2, cs.TS_PY_MODULE), {}, [call])
        held = gone._replace(node=None)
        module_qn = f"{PROJECT}.lib.one"

        found = python_engine.python_callees(
            generated.linked,
            {},
            {module_qn: [gone, held], f"{PROJECT}.gone": [held]},
        )

        run = PythonCallee(("Function", f"{module_qn}.run"), "exact", None)
        assert found == {module_qn: [None, [run]], f"{PROJECT}.gone": [None]}

    def test_an_extension_without_it_is_named(
        self, generated: Called, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(engine_frame, "engine", object)

        with pytest.raises(RuntimeError, match=re.escape(ex.PYTHON_ENGINE_MISSING)):
            python_engine.python_callees(generated.linked, {}, {})
