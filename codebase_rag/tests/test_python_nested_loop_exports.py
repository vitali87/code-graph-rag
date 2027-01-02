"""Loops inside loops at module level. Each round of a loop ran those in its
body for two rounds or more of their own, so the time to read a file doubled
with every level: 486 bytes of 20 `for`s in each other took half a minute, and
25 took a quarter of an hour."""

from __future__ import annotations

import random
from collections.abc import Sequence
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers import python_runtime_exports as exports
from codebase_rag.parsers.import_processor import ImportProcessor
from codebase_rag.parsers.python_runtime_exports import (
    PythonRuntimeExports,
    RuntimeBindingValue,
)
from codebase_rag.tests.python_runtime_corpus import generated_runtime_sources

PYTHON = cs.SupportedLanguage.PYTHON
_PROJECT = "demo"
_SEED = 4446
_GENERATED = 1_500
_FEW = 8
_DEEP = 60
# Past what Python's stack takes, as each alias holds the one before it.
_CHAINED = 2_000

type _Written = list[tuple[tuple[str, RuntimeBindingValue], ...]] | None


def _held(repo: Path, sources: Sequence[str]) -> list[_Written]:
    """What the names of each module hold on each path, in order."""
    parsers, queries = load_parsers()
    processor = ImportProcessor(
        repo_path=repo, project_name=_PROJECT, ingestor=MagicMock()
    )
    held: list[PythonRuntimeExports | None] = []
    for number, source in enumerate(sources):
        module_qn = f"{_PROJECT}.m{number}"
        root = parsers[PYTHON].parse(source.encode(cs.ENCODING_UTF8)).root_node
        processor.parse_imports(root, module_qn, PYTHON, queries)
        held.append(processor.python_runtime_export_states.get(module_qn))
    return [
        None if runtime is None else [tuple(path.items()) for path in runtime.paths]
        for runtime in held
    ]


def _follow_every_round(monkeypatch: pytest.MonkeyPatch) -> None:
    for kind in (cs.TS_PY_FOR_STATEMENT, cs.TS_PY_WHILE_STATEMENT):
        monkeypatch.setitem(exports._FLOW_STMT_HANDLERS, kind, exports._follow_loop)


def _nested(levels: int, head: str, *, inside_try: bool) -> str:
    """`levels` of loops around a write, the whole in a `try` or not."""
    first = 1 if inside_try else 0
    lines = [f"{' ' * (first + level)}{head}" for level in range(levels)]
    lines.append(f"{' ' * (first + levels)}f = g")
    if inside_try:
        lines = ["try:", *lines, "except E:", " h = f"]
    return "\n".join(["from m import f, g", *lines, ""])


NESTS = {
    "for": ("for a in b:", False),
    "while": ("while a:", False),
    "walrus": ("while (a := f):", False),
    "for in a try": ("for a in b:", True),
    "while in a try": ("while a:", True),
}


@pytest.mark.parametrize("nest", NESTS)
def test_loops_in_loops_hold_what_following_every_round_says(
    nest: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    head, inside_try = NESTS[nest]
    sources = [
        _nested(levels, head, inside_try=inside_try) for levels in range(1, _FEW)
    ]
    held = _held(tmp_path, sources)
    _follow_every_round(monkeypatch)
    assert held == _held(tmp_path, sources)


def test_generated_modules_hold_what_following_every_round_says(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sources = generated_runtime_sources(random.Random(_SEED), _GENERATED)
    held = _held(tmp_path, sources)
    _follow_every_round(monkeypatch)
    apart = [
        source
        for source, ours, theirs in zip(
            sources, held, _held(tmp_path, sources), strict=True
        )
        if ours != theirs
    ]
    assert not apart, f"{len(apart)} differ\n{apart[0]}"


@pytest.mark.parametrize("nest", NESTS)
def test_a_loop_is_followed_a_few_times_however_deep_it_is(
    nest: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    followed: list[int] = []
    follow = exports._follow_loop

    def counted(
        stmt: exports.Node,
        paths: list[exports.RuntimePath],
        ctx: exports._EvalCtx,
        flow: exports._FlowCollectors,
    ) -> list[exports.RuntimePath]:
        followed.append(stmt.id)
        # Doubling with every level, the count would never end.
        assert len(followed) <= _DEEP * 3
        return follow(stmt, paths, ctx, flow)

    monkeypatch.setattr(exports, "_follow_loop", counted)
    head, inside_try = NESTS[nest]
    source = _nested(_DEEP, head, inside_try=inside_try)
    (held,) = _held(tmp_path, [source])
    assert held is not None
    (path,) = held
    assert dict(path)["g"] == "m.g"
    assert dict(path)["f"] == ""
    assert len(set(followed)) == _DEEP


def test_a_loop_that_a_path_may_only_leave_by_an_exception_is_followed_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both paths reach the `for` with the same names. The one that had
    `suppress` from the star import may stop anywhere in it, so `f` is unknown
    there, and the one that had lost `suppress` may not."""
    source = """\
from m import f, g
while x:
    if y:
        suppress = 1
        from contextlib import *
    else:
        from contextlib import *
        suppress = 1
    f = g
    with suppress(E) as suppress:
        for h in z:
            f = 1
            f = g
"""
    held = _held(tmp_path, [source])
    assert held[0] is not None
    assert [dict(path)["f"] == "" for path in held[0]] == [False, True, False]
    _follow_every_round(monkeypatch)
    assert held == _held(tmp_path, [source])


def test_a_long_chain_of_aliases_below_a_wildcard_reaches_a_loop_in_a_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    chain = "from m import *\nf = f\n" * _CHAINED
    sources = [
        f"{chain}for a in b:\n    for c in d:\n        {body}\nf = 1\n"
        for body in ("pass", "g = f")
    ]
    held = _held(tmp_path, sources)
    assert None not in held
    _follow_every_round(monkeypatch)
    assert held == _held(tmp_path, sources)


def test_a_finally_left_in_two_ways_tells_the_aliases_of_each_round_apart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The `while` is reached with another alias of `f` in `g` each round, which
    must not pass for the one of the round before (CodeRabbit, PR #4447)."""
    source = """\
i = 1
from a import f
from m import *
g = f
from a import f
for i in xs:
    try:
        from m import *
        g = f
        f = 1
    finally:
        while ys:
            pass
"""
    held = _held(tmp_path, [source])
    assert held[0] is not None
    _follow_every_round(monkeypatch)
    assert held == _held(tmp_path, [source])


def test_equal_aliases_below_a_wildcard_have_one_number() -> None:
    def chained(target: str) -> exports.DeferredRuntimeBinding:
        first = exports.DeferredRuntimeBinding((("*m", target),), "f")
        return exports.DeferredRuntimeBinding((("*m", "m"), ("f", first)), "f", "x")

    numbers = exports._DeferredNumbers()
    numbered = [
        numbers.of_path({"f": chained(target), "g": target}) for target in "mmn"
    ]

    assert numbered[0] == numbered[1]
    assert numbered[0] != numbered[2]
