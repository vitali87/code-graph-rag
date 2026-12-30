"""What a C# call's types are is worked out once, not for every call.

Ranking the overloads of a call compares the types its arguments and the
parameters name, as text, and a repository names the same few types over and
over. Which type parameters are in scope is the same for every call of a
method, yet each call climbed the whole file for them, three times.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from functools import partial
from pathlib import Path
from types import FrameType
from unittest.mock import MagicMock

import pytest

from codebase_rag.parsers.csharp import overloads, type_inference, utils
from codebase_rag.tests.conftest import create_and_run_updater, get_relationships

SKIP = "c_sharp"
_SCOPE_READERS = {
    "_type_parameter_bounds_at",
    "_type_parameter_tokens_at",
    "_parameters_in_scope_at",
    "_parameters_within",
    "lifts_in_scope",
}


def _run_lines(work: Callable[[], object], counted: Callable[[FrameType], bool]) -> int:
    run = 0

    def count(frame: FrameType, event: str, _arg: str | None) -> Callable | None:
        nonlocal run
        if not counted(frame):
            return None
        if event == "line":
            run += 1
        return count

    before = sys.gettrace()
    sys.settrace(count)
    try:
        work()
    finally:
        sys.settrace(before)
    return run


def _in_csharp(frame: FrameType) -> bool:
    return frame.f_code.co_filename in {overloads.__file__, utils.__file__}


def _reads_scope(frame: FrameType) -> bool:
    return frame.f_code.co_name in _SCOPE_READERS and frame.f_code.co_filename in {
        type_inference.__file__,
        utils.__file__,
    }


def _index(project: Path, ingestor: MagicMock, files: dict[str, str]) -> None:
    project.mkdir(exist_ok=True)
    for name, source in files.items():
        # Bytes, so the line ends are the same on Windows.
        (project / name).write_bytes(source.encode())
    create_and_run_updater(project, ingestor, skip_if_missing=SKIP)


def _calls(ingestor: MagicMock) -> set[tuple[str, str]]:
    return {
        (call.args[0][2].rpartition(".C.")[2], call.args[2][2].rpartition(".Sink.")[2])
        for call in get_relationships(ingestor, "CALLS")
        if ".Sink." in call.args[2][2]
    }


@pytest.mark.parametrize(
    "ask",
    [
        partial(overloads.same_type, "Map<Once.A, List<int>>[]", "Map<A, List<int>>[]"),
        partial(overloads.type_shape, "Once.Map<A, List<int>>[,]?"),
        partial(overloads.type_arguments, "Once.Map<A, List<(int, B)>>"),
        partial(utils.strip_generic_arguments, "Once.Map<A, List<int>>.Entry<B>"),
    ],
    ids=["same_type", "type_shape", "type_arguments", "strip_generic_arguments"],
)
def test_a_type_name_is_read_once(ask: Callable[[], object]) -> None:
    first = _run_lines(ask, _in_csharp)
    again = _run_lines(ask, _in_csharp)

    assert first > 0, "fixture guard: the name was read before"
    assert again == 0


def test_the_names_kept_are_limited() -> None:
    for number in range(20_000):
        overloads.type_shape(f"Limited{number}[]")

    assert overloads.type_shape.cache_info().currsize < 20_000


def _nested(depth: int, calls: int) -> str:
    opened = "".join(f"namespace N{i} {{\n" for i in range(depth))
    body = "\n".join("    sink.Take(1);" for _ in range(calls))
    return (
        f"{opened}public class Sink {{\n"
        "  public void Take(int a) { }\n  public void Take(string a) { }\n}\n"
        f"public class C {{\n  public void Run(Sink sink) {{\n{body}\n  }}\n}}\n"
        + "}\n"
        * depth
    )


def _scope_lines_of_forty_calls(root: Path, ingestor: MagicMock, depth: int) -> int:
    lines = []
    for calls in (10, 50):
        project = root / f"p{depth}_{calls}"
        files = {"Main.cs": _nested(depth, calls)}
        work = partial(_index, project, ingestor, files)
        lines.append(_run_lines(work, _reads_scope))
    return lines[1] - lines[0]


def test_a_call_does_not_climb_past_its_method_for_the_type_parameters(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    shallow = _scope_lines_of_forty_calls(temp_repo, mock_ingestor, 1)
    deep = _scope_lines_of_forty_calls(temp_repo, mock_ingestor, 20)

    assert shallow > 0, "fixture guard: no call read its scope"
    assert deep == shallow, (
        f"40 calls run {shallow} lines in one namespace and {deep} in twenty"
    )


_SINK = """public class A { }
public class B { }
public class Sink {
  public void Take(A a) { }
  public void Take(B b) { }
}
"""


def test_methods_that_name_a_type_parameter_alike_keep_their_own(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    main = """public class C {
  public void First<T>(Sink sink, T x) where T : A { sink.Take(x); }
  public void Second<T>(Sink sink, T x) where T : B { sink.Take(x); }
}
"""
    _index(temp_repo / "alike", mock_ingestor, {"Sink.cs": _SINK, "Main.cs": main})

    assert _calls(mock_ingestor) == {
        ("First(Sink, T)", "Take(A)"),
        ("Second(Sink, T)", "Take(B)"),
    }


def test_a_local_function_shadows_its_methods_type_parameter(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    main = """public class C {
  public void Outer<T>(Sink sink, T x) where T : A {
    sink.Take(x);
    void Inner<T>(Sink own, T y) where T : B { own.Take(y); }
  }
}
"""
    _index(temp_repo / "shadow", mock_ingestor, {"Sink.cs": _SINK, "Main.cs": main})

    taken = {
        (caller.count("Inner"), callee) for caller, callee in _calls(mock_ingestor)
    }
    assert taken == {(0, "Take(A)"), (1, "Take(B)")}


def test_files_of_one_layout_keep_their_own_type_parameters(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    files = {
        f"{name}.cs": f"namespace In{name};\npublic class C {{\n"
        f"  public void Run{name}<T>(Sink sink, T x) where T : {name} "
        "{ sink.Take(x); }\n}\n"
        for name in ("A", "B")
    }
    _index(temp_repo / "layout", mock_ingestor, {"Sink.cs": _SINK, **files})

    assert _calls(mock_ingestor) == {
        ("RunA(Sink, T)", "Take(A)"),
        ("RunB(Sink, T)", "Take(B)"),
    }
