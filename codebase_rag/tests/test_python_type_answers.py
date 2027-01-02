"""What a function returns or a class holds is one answer, whichever is asked
first and through however many others it goes (issue #3629)."""

from __future__ import annotations

import inspect
import itertools
import random
from collections.abc import Iterable
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.parsers.py import answers
from codebase_rag.parsers.py.answers import Answers
from codebase_rag.tests.conftest import get_relationships, run_updater

# A function's returns, each a class or the function whose answer it hands on.
Program = dict[str, list[str]]


def _frames() -> int:
    frame, count = inspect.currentframe(), 0
    while frame is not None:
        frame, count = frame.f_back, count + 1
    return count


class _Reader:
    """Asks a program's questions as the inference asks a repository's."""

    def __init__(self, program: Program) -> None:
        self.program = program
        self.answers = Answers()
        self.read: list[str] = []
        self.deepest = 0

    def __call__(self, name: str) -> str | None:
        return self.answers.type_of(("function", name), lambda: self._returns(name))

    def _returns(self, name: str) -> str | None:
        self.read.append(name)
        self.deepest = max(self.deepest, _frames())
        for returned in self.program[name]:
            if returned not in self.program:
                return returned
            if (found := self(returned)) is not None:
                return found
        return None


def _in_order(program: Program, order: Iterable[str]) -> dict[str, str | None]:
    reader = _Reader(program)
    found = {name: reader(name) for name in order}
    return {name: found[name] for name in sorted(found)}


@pytest.mark.parametrize(
    ("program", "expected"),
    [
        ({"a": ["b"], "b": ["C"]}, {"a": "C", "b": "C"}),
        # Round in a circle, where one of them knows better.
        ({"a": ["b", "C"], "b": ["a"]}, {"a": "C", "b": "C"}),
        ({"a": ["a", "C"]}, {"a": "C"}),
        ({"a": ["b"], "b": ["a"]}, {"a": None, "b": None}),
        # Each has an answer of its own: neither takes the other's.
        ({"a": ["b", "C"], "b": ["a", "D"]}, {"a": "C", "b": "D"}),
        # Two circles through one function, and one beside them.
        (
            {"a": ["b"], "b": ["a", "c"], "c": ["b", "d"], "d": ["d", "D"]},
            {"a": "D", "b": "D", "c": "D", "d": "D"},
        ),
    ],
)
def test_the_order_of_the_questions_is_not_in_the_answers(
    program: Program, expected: dict[str, str | None]
) -> None:
    for order in itertools.permutations(program):
        assert _in_order(program, order) == expected, order


@pytest.mark.parametrize("seed", range(40))
def test_generated_circles_have_one_answer_in_any_order(seed: int) -> None:
    rng = random.Random(seed)
    names = [f"f{index}" for index in range(rng.randrange(2, 40))]
    program = {
        name: [
            rng.choice(names) if rng.random() < 0.8 else rng.choice("ABCD")
            for _ in range(rng.randrange(1, 4))
        ]
        for name in names
    }
    orders = [rng.sample(names, len(names)) for _ in range(6)]
    first, *others = [_in_order(program, order) for order in orders]
    assert all(other == first for other in others)


@pytest.mark.parametrize("last", [["C"], ["f0", "C"]])
def test_a_chain_of_any_length_is_answered(last: list[str]) -> None:
    length = 5_000
    program = {f"f{index}": [f"f{index + 1}"] for index in range(length - 1)}
    program[f"f{length - 1}"] = last

    reader = _Reader(program)
    before = _frames()

    assert reader("f0") == "C"
    # On the interpreter's stack at no time more than a few of them, and each
    # read a few times: once more after what it waited for, and in a circle
    # in the first round and when it hears of an answer.
    assert reader.deepest - before < 10 * answers._MAX_NESTED
    assert len(reader.read) <= 5 * length


def test_an_answer_is_read_once() -> None:
    reader = _Reader({"a": ["b", "c"], "b": ["c"], "c": ["C"]})
    assert [reader(name) for name in "abcabc"] == ["C"] * 6
    assert sorted(reader.read) == ["a", "b", "c"]


def test_a_question_that_fails_leaves_the_others_answerable() -> None:
    program: Program = {"a": ["b", "C"], "b": ["broken", "a"], "broken": ["A"]}

    class Failing(_Reader):
        fails = True

        def _returns(self, name: str) -> str | None:
            if name == "broken" and self.fails:
                raise ValueError(name)
            return super()._returns(name)

    reader = Failing(program)
    with pytest.raises(ValueError, match="broken"):
        reader("a")
    reader.fails = False
    assert [reader(name) for name in program] == ["A", "A", "A"]


def test_a_failure_below_put_off_questions_leaves_none_of_them_open() -> None:
    depth = 2 * answers._MAX_NESTED
    program: Program = {f"f{i}": [f"f{i + 1}"] for i in range(depth)}
    program |= {f"f{depth}": ["A"], "other": ["B"]}

    class Failing(_Reader):
        fails = True

        def _returns(self, name: str) -> str | None:
            if name == f"f{depth}" and self.fails:
                raise ValueError(name)
            return super()._returns(name)

    reader = Failing(program)
    with pytest.raises(ValueError, match=f"f{depth}"):
        reader("f0")
    assert reader("other") == "B"
    reader.fails = False
    assert reader("f0") == "A"


def test_types_by_name_are_learnt_one_by_one() -> None:
    """A member known in one round stays, one that is not yet may still be."""
    held = Answers()

    def members() -> dict[str, str]:
        return {"known": "K", "made": made() or "", "several": ""}

    def ask_members() -> dict[str, str]:
        return held.types_of(("members", "Box"), members)

    def made() -> str | None:
        return held.type_of(("method", "Box.make"), lambda: ask_members().get("known"))

    assert ask_members() == {"known": "K", "made": "K", "several": ""}
    assert made() == "K"


# --- in a graph ---------------------------------------------------------------

_CLASSES = """\
class C:
    def m(self):
        return 1


class D:
    def m(self):
        return 2


"""


def _method_calls(root: Path, name: str, source: str) -> set[tuple[str, str]]:
    repo = root / name / "project"
    repo.mkdir(parents=True)
    (repo / "app.py").write_text(_CLASSES + source, encoding="utf-8")
    graph = MagicMock()
    run_updater(repo, graph)
    return {
        (caller.removeprefix("project.app."), callee.removeprefix("project.app."))
        for call in get_relationships(graph, cs.RelationshipType.CALLS)
        for caller, callee in [(call.args[0][2], call.args[2][2])]
        if callee.endswith(".m")
    }


@pytest.mark.parametrize(
    "hop",
    [
        "def f{here}():\n    return f{next}()\n\n\n",
        "def f{here}():\n    made = f{next}()\n    return made\n\n\n",
        "def f{here}():\n    return Box{here}().take()\n\n\n"
        "class Box{here}:\n    def __init__(self):\n        self.held = f{next}()\n\n"
        "    def take(self):\n        held = self.held\n        return held\n\n\n",
    ],
    ids=["returned", "through-a-local", "through-an-attribute"],
)
def test_a_call_through_a_long_chain_keeps_its_edge(tmp_path: Path, hop: str) -> None:
    # 300 of them once overflowed the interpreter's stack, and the caller lost
    # the type of every local it has.
    chain = "".join(hop.format(here=index, next=index + 1) for index in range(300))
    end = "def f300():\n    return C()\n\n\n"
    caller = "def go():\n    made = f0()\n    made.m()\n"

    calls = _method_calls(tmp_path, "chain", chain + end + caller)

    assert ("go", "C.m") in calls


def _callers(order: Iterable[str]) -> str:
    return "".join(
        f"def go_{name}(x):\n    made = {name}(x)\n    made.m()\n\n\n" for name in order
    )


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (
            "def a(x):\n    if x:\n        return b(x)\n    return C()\n\n\n"
            "def b(x):\n    if x:\n        return a(x)\n    return D()\n\n\n",
            {("go_a", "C.m"), ("go_b", "D.m")},
        ),
        (
            "class Tree:\n"
            "    def __init__(self):\n        self.top = b(self)\n\n"
            "    def a(self):\n        top = self.top\n        return top\n\n\n"
            "def a(x):\n    return Tree().a()\n\n\n"
            "def b(x):\n    if x:\n        return Tree().a()\n    return C()\n\n\n",
            {("go_a", "C.m"), ("go_b", "C.m")},
        ),
    ],
    ids=["functions", "a-method-and-an-attribute"],
)
def test_a_circle_gives_one_graph_whichever_is_called_first(
    tmp_path: Path,
    source: str,
    expected: set[tuple[str, str]],
) -> None:
    for order in ("ab", "ba"):
        assert _method_calls(tmp_path, order, source + _callers(order)) == expected


def test_one_text_in_two_functions_is_not_a_circle(tmp_path: Path) -> None:
    # `held.take()` is read for `outer` while `Box.take`'s own `held.take()`,
    # on another class, waits for an answer.
    source = (
        "class Inner:\n    def take(self):\n        return C()\n\n\n"
        "class Box:\n    def take(self):\n        held = Inner()\n"
        "        made = held.take()\n        return made\n\n\n"
        "def outer():\n    held = Box()\n    made = held.take()\n    return made\n\n\n"
        "def go():\n    made = outer()\n    made.m()\n"
    )
    assert _method_calls(tmp_path, "texts", source) == {("go", "C.m")}
