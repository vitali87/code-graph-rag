"""`FlowSettler` against `settled_flow_names` (issue #3781).

The callable-flow closure settles the flow names of the files it has read
once a round, over a set that only grows. The settler resumes from the
answer before and reads a function again only when what it reads grows;
whatever files it is handed, in whatever rounds, its answer must be the one
a settle from nothing gives over the same files.
"""

from __future__ import annotations

import random

import pytest

from codebase_rag import constants as cs
from codebase_rag.parsers import callable_flow_scope
from codebase_rag.parsers.callable_flow_scope import (
    FileCalls,
    FileFlowFunctions,
    FlowNames,
    FlowSettler,
    _Forward,
    _Function,
    settled_flow_names,
)

_NO_CALLS = FileCalls(frozenset(), (), frozenset())


def _fn(
    name: str,
    parameters: tuple[str, ...] = ("cb",),
    invoked: frozenset[int] = frozenset(),
    forwards: tuple[_Forward, ...] = (),
    returned: frozenset[str] = frozenset(),
    called: frozenset[str] = frozenset(),
) -> _Function:
    return _Function(name, parameters, invoked, forwards, returned, called)


def _file(*functions: _Function) -> FileFlowFunctions:
    return FileFlowFunctions.read(functions, (), cs.SupportedLanguage.PYTHON, _NO_CALLS)


def _same(left: FlowNames, right: FlowNames) -> bool:
    return (
        dict(left.positions) == dict(right.positions)
        and dict(left.keywords) == dict(right.keywords)
        and left.producers == right.producers
    )


def _settles_as_from_nothing(rounds: list[list[FileFlowFunctions]]) -> None:
    settler = FlowSettler()
    for files in rounds:
        assert _same(settler.settle(files), settled_flow_names(files))


# run invokes its parameter; wrap forwards into run and outer into wrap, each
# file read a round after the one it forwards into, and the other way round.
_RUN = _file(_fn("run", ("fn",), invoked=frozenset({0})))
_WRAP = _file(_fn("wrap", forwards=(_Forward("run", 0, None, 0),)))
_OUTER = _file(_fn("outer", ("x", "cb"), forwards=(_Forward("wrap", 0, None, 1),)))
# By keyword: `run(fn=cb)`.
_KEYWORD = _file(_fn("kw", forwards=(_Forward("run", None, "fn", 0),)))
# factory returns run, meta returns factory's call.
_FACTORY = _file(_fn("factory", (), returned=frozenset({"run"})))
_META = _file(_fn("meta", (), called=frozenset({"factory"})))
# Forwarding into a slot that invokes nothing.
_ASIDE = _file(_fn("aside", forwards=(_Forward("run", 1, None, 0),)))


@pytest.mark.parametrize(
    "rounds",
    [
        [[_RUN], [_RUN, _WRAP], [_RUN, _WRAP, _OUTER]],
        [[_OUTER], [_OUTER, _WRAP], [_OUTER, _WRAP, _RUN]],
        [[_KEYWORD], [_KEYWORD, _RUN]],
        [[_META, _FACTORY], [_META, _FACTORY, _RUN]],
        [[_ASIDE, _WRAP], [_ASIDE, _WRAP, _RUN, _META]],
        [[_RUN, _WRAP, _FACTORY], [_RUN, _WRAP, _FACTORY]],
    ],
    ids=["forwards", "forwards-first", "keyword", "producers", "aside", "again"],
)
def test_each_round_settles_as_a_settle_from_nothing(
    rounds: list[list[FileFlowFunctions]],
) -> None:
    _settles_as_from_nothing(rounds)


def test_a_wrapper_forwarding_on_many_calls_is_read_once_when_its_callee_grows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # CodeRabbit on PR #3986: a generated wrapper hands its parameters to
    # `run` in a thousand calls. Once `run` gains a slot the wrapper is read
    # again once, not once per call, and every one of its forwards, by
    # position and by keyword, still counts.
    calls = 1000
    gen = _file(
        _fn(
            "gen",
            ("a", "b"),
            forwards=tuple(
                _Forward("run", 0, None, 0)
                if index % 2
                else _Forward("run", None, "fn", 1)
                for index in range(calls)
            ),
        )
    )
    reads: list[str] = []
    real = callable_flow_scope._reached

    def counted(fn: _Function, flow: FlowNames) -> set[int]:
        reads.append(fn.name)
        return real(fn, flow)

    monkeypatch.setattr(callable_flow_scope, "_reached", counted)
    settler = FlowSettler()
    settler.settle([gen])
    reads.clear()

    settled = settler.settle([gen, _RUN])

    assert reads.count("gen") == 1
    assert _same(settled, settled_flow_names([gen, _RUN]))
    assert settled.positions["gen"] == {0, 1}


def test_a_set_that_drops_a_file_settles_from_nothing() -> None:
    settler = FlowSettler()
    settler.settle([_RUN, _WRAP, _OUTER])

    settled = settler.settle([_WRAP, _OUTER])

    assert _same(settled, settled_flow_names([_WRAP, _OUTER]))
    assert dict(settled.positions) == {}


def _random_files(rng: random.Random, count: int) -> list[FileFlowFunctions]:
    names = [f"f{index}" for index in range(12)]
    files = []
    for _ in range(count):
        functions = []
        for _ in range(rng.randint(1, 3)):
            parameters = tuple(f"p{index}" for index in range(rng.randint(0, 3)))
            slots = range(len(parameters))
            functions.append(
                _fn(
                    rng.choice(names),
                    parameters,
                    invoked=frozenset(s for s in slots if rng.random() < 0.2),
                    forwards=tuple(
                        _Forward(
                            rng.choice(names),
                            rng.randint(0, 2) if rng.random() < 0.8 else None,
                            None,
                            parameter,
                        )
                        for parameter in slots
                        if rng.random() < 0.5
                    ),
                    returned=frozenset(
                        rng.sample(names, rng.randint(0, 1))
                        if rng.random() < 0.3
                        else ()
                    ),
                    called=frozenset(
                        rng.sample(names, rng.randint(0, 1))
                        if rng.random() < 0.2
                        else ()
                    ),
                )
            )
        files.append(_file(*functions))
    return files


@pytest.mark.parametrize("seed", range(40))
def test_random_rounds_settle_as_a_settle_from_nothing(seed: int) -> None:
    rng = random.Random(seed)
    files = _random_files(rng, 10)
    rounds = []
    held: list[FileFlowFunctions] = []
    for file in files:
        held = [*held, file]
        if rng.random() < 0.5:
            rounds.append(held)
    rounds.append(files)

    _settles_as_from_nothing(rounds)
