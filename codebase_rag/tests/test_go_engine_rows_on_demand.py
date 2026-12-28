"""The engine's Go rows become Python's as they are read, not all at once.

An answer holds every row of the repository. Handing them all over as Python
objects took several times the memory the engine holds them in, on top of it,
and little of that went back to the system: 30% of the peak on 4,000 files of
Kubernetes.
"""

from __future__ import annotations

import gc
import tracemalloc
from collections.abc import Callable, Sequence
from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag import engine_frame, go_engine
from codebase_rag.types_defs import GoCallParts, GoDefinitionRows

_FILES = 10
_CALLS = 200
_PROJECT = "demo"
# A row as Python objects is about a thousand bytes: a tuple, two qualified
# names and the pairs of its site. This leaves room for what a file takes.
_BYTES_PER_ROW = 100
# The rows of one file, and then some.
_BYTES_WHILE_READING = 150_000


class _Answers:
    """The engine's answers for one repository, asked again at each call."""

    def __init__(self, repo: Path, files: dict[str, str]) -> None:
        for rel, text in files.items():
            path = repo / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding=cs.ENCODING_UTF8)
        self.paths = sorted(files)
        claims = [
            engine_frame.ModuleClaim(index, rel, cs.SupportedLanguage.GO)
            for index, rel in enumerate(self.paths)
        ]
        parts, self.held = go_engine.go_index(
            repo,
            _PROJECT,
            {rel: repo / rel for rel in self.paths},
            claims,
            [],
            None,
            None,
            definition_props=True,
            parameters=True,
        )
        go_engine.go_link(
            self.held, parts.imports, (), go_engine.GoFacts((), (), (), ())
        )

    def calls(self) -> GoCallParts:
        return go_engine.go_calls(
            self.held, self.paths, go_engine.GoCallFacts({}, (), ())
        )

    def definitions(self) -> list[GoDefinitionRows]:
        return go_engine.go_definition_rows(self.held, self.paths, [(".", None)], ())


def _package(number: int) -> str:
    functions = "".join(f"func F{at}() {{}}\n" for at in range(_CALLS))
    calls = "".join(f"\tF{at}()\n" for at in range(_CALLS))
    return f"package p{number}\n{functions}func Run(first, last int) {{\n{calls}}}\n"


@pytest.fixture(scope="module")
def answers(tmp_path_factory: pytest.TempPathFactory) -> _Answers:
    files = {f"p{number}/m.go": _package(number) for number in range(_FILES)}
    return _Answers(tmp_path_factory.mktemp("rows_on_demand"), files)


def _call_rows(answers: _Answers) -> list[Sequence[tuple]]:
    return [file.rows for file in answers.calls().files]


def _node_rows(answers: _Answers) -> list[Sequence[tuple]]:
    return [file.nodes for file in answers.definitions()]


def _links(answers: _Answers) -> list[Sequence[tuple]]:
    return [file.relationships for file in answers.definitions()]


_EVERY_KIND = pytest.mark.parametrize("ask", [_call_rows, _node_rows, _links])
type _Ask = Callable[[_Answers], list[Sequence[tuple]]]


@_EVERY_KIND
def test_an_answer_holds_no_row_as_python_objects(answers: _Answers, ask: _Ask) -> None:
    ask(answers)
    gc.collect()
    tracemalloc.start()
    try:
        found = ask(answers)
        gc.collect()
        held, _peak = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        read = sum(1 for rows in found for _row in rows)
        _held, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert read >= _FILES * _CALLS
    assert held / read < _BYTES_PER_ROW
    assert peak - held < _BYTES_WHILE_READING


@_EVERY_KIND
def test_rows_read_again_are_the_same(answers: _Answers, ask: _Ask) -> None:
    found = ask(answers)

    first = [list(rows) for rows in found]

    assert [list(rows) for rows in found] == first
    assert [len(rows) for rows in found] == [len(rows) for rows in first]
    assert [rows[0] for rows in found] == [rows[0] for rows in first]
    assert [rows[-1] for rows in found] == [rows[-1] for rows in first]


def test_a_file_s_parameters_are_counted_after_its_definitions(
    answers: _Answers,
) -> None:
    nodes = answers.definitions()[0].nodes

    assert len(nodes) == len(list(nodes))
    assert [node.label for node in nodes[-3:]] == [
        cs.NodeLabel.FUNCTION,
        cs.NodeLabel.PARAMETER,
        cs.NodeLabel.PARAMETER,
    ]
    assert nodes[-2] != nodes[-1]


@pytest.mark.parametrize("ask", [_node_rows, _links])
def test_part_of_the_rows_is_those_rows(answers: _Answers, ask: _Ask) -> None:
    rows = ask(answers)[0]

    assert rows[1:4] == list(rows)[1:4]
    assert rows[-2:] == list(rows)[-2:]
    assert rows[len(rows) :] == []


@_EVERY_KIND
def test_two_answers_are_equal_only_with_the_same_rows(
    answers: _Answers, ask: _Ask
) -> None:
    one, other = ask(answers), ask(answers)

    assert one == other
    assert one[0] != one[1]
    assert one[0] != list(one[0])[:-1]


@_EVERY_KIND
def test_rows_stop_at_their_end_and_cannot_be_replaced(
    answers: _Answers, ask: _Ask
) -> None:
    rows = ask(answers)[0]

    with pytest.raises(IndexError):
        rows[len(rows)]
    with pytest.raises(IndexError):
        rows[-len(rows) - 1]
    with pytest.raises(TypeError):
        rows[0] = rows[1]
