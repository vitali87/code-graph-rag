"""Sources that decide what a Python module's names hold once it has run:
branches, loops, `try`s, `with`s and `match`es that bind names, import, alias
what a star import may have taken, delete, leave early and nest."""

from __future__ import annotations

import random

# The fewer the names, the more often two statements are about one.
NAMES = ("a", "b", "c", "suppress", "contextlib", "été")
# `{n}`, `{m}` and `{k}` are names.
SIMPLE = (
    "from m import {n}\n",
    "from m import x as {n}, y as {m}\n",
    "from .p import ({n}, {m} as {k})\n",
    "import {n}\n",
    "import {n}.b.c, pkg.d as {m}\n",
    "from s1 import *\n",
    "from s2 import *\n",
    "from .s3 import *\n",
    "from contextlib import *\n",
    "from contextlib import suppress\n",
    "import contextlib\n",
    "{n} = {m}\n",
    "{n} = {m}\n",
    "{n} = {m}.attr\n",
    "{n} = ({m}).attr\n",
    "{n} = {m}.attr.more\n",
    "({n}) = (({m}))\n",
    "{n} = {m} = {k}\n",
    "{n}, {m} = {m}, {n}\n",
    "({n}, [{m}]) = {k}, x.y\n",
    "{n}, *{m} = {k}, {n}\n",
    "[{n}, {m}] = [{m}.a, ({k})]\n",
    "{n}, {m} = {k}\n",
    "{n}, {m} = {k} = {m}, {n}\n",
    "{n}: T = {m}\n",
    "{n}: T\n",
    "{n} += ({m} := 1)\n",
    "{n}.a = {m}\n",
    "{n}[({m} := 0)] = {k}\n",
    "del {n}\n",
    "del ({n}, [{m}])\n",
    "del {n}.a, {m}[0]\n",
    "def {n}(x=({m} := 1)): {k} = 1\n",
    "async def {n}(): pass\n",
    "class {n}({m}): {k} = 1\n",
    "@d({m} := 1)\n@{k}\ndef {n}(): pass\n",
    "type {n} = {m}\n",
    "print({n} := {m}, ({k} := 1))\n",
    "assert ({n} := {m})\n",
    "{n} = ({m} := {k})\n",
    "lambda: ({n} := 1)\n",
    "[{n} := x for {m} in y]\n",
    "global {n}\n",
    "pass\n",
    "# a note\n",
    "raise\n",
)
_ELSE = "else:\n"
# Some are written only where a loop holds them, as Python asks.
LOOP_EXITS = ("break\n", "continue\n")
TESTS = (
    "x",
    "x",
    "({n} := f())",
    "TYPE_CHECKING",
    "not TYPE_CHECKING",
    "contextlib and ({n} := {m})",
)
HANDLERS = (
    "except:\n",
    "except E:\n",
    "except E as {n}:\n",
    "except (E, F) as {n}:\n",
    "except* E as {n}:\n",
)
ITEMS = (
    "suppress(E)",
    "suppress()",
    "contextlib.suppress(E, F)",
    "({n}.suppress)(E)",
    "{n}(E) as {m}",
    "suppress(E) as suppress",
    "f({n} := 1) as ({m}, x.y)",
    "(suppress(E)) as {n}",
    "open(x), suppress(E) as [{n}, {m}]",
    "(a as {n}, b)",
)
CASES = (
    "_",
    "{n}",
    "{n} if x",
    "{n}.b",
    "[{n}, *{m}]",
    "[*_, ({n} as {m})]",
    "{{'a': {n}, **{m}}}",
    "A(x={n}, y=[{m}])",
    "A({n}) as {m}",
    "(1 | 2) as {n}",
    "1 | {n}",
    "1 | _",
    "_ as {n}",
    "'x'",
)


def _pick[T](rng: random.Random, items: tuple[T, ...]) -> T:
    return items[rng.randrange(len(items))]


def _filled(rng: random.Random, piece: str) -> str:
    n, m, k = (_pick(rng, NAMES) for _ in range(3))
    return piece.format(n=n, m=m, k=k)


def _block(rng: random.Random, depth: int, *, in_loop: bool) -> str:
    """A body, each line one level in."""
    body = "".join(
        _statement(rng, depth + 1, in_loop=in_loop)
        for _ in range(rng.choice((1, 1, 2, 3)))
    )
    # A body of comments alone is none.
    return "".join(f"    {line}\n" for line in f"{body}pass".split("\n"))


def _branches(rng: random.Random, depth: int, in_loop: bool) -> str:
    heads = [f"if {_filled(rng, _pick(rng, TESTS))}:\n"]
    for _ in range(rng.choice((0, 0, 1, 2))):
        heads.append(f"elif {_filled(rng, _pick(rng, TESTS))}:\n")
    if rng.random() < 0.5:
        heads.append(_ELSE)
    return "".join(head + _block(rng, depth, in_loop=in_loop) for head in heads)


def _attempt(rng: random.Random, depth: int, in_loop: bool) -> str:
    heads = ["try:\n"]
    handlers = rng.choice((0, 1, 1, 2, 3))
    heads.extend(_filled(rng, _pick(rng, HANDLERS)) for _ in range(handlers))
    if handlers and rng.random() < 0.4:
        heads.append(_ELSE)
    if not handlers or rng.random() < 0.4:
        heads.append("finally:\n")
    return "".join(head + _block(rng, depth, in_loop=in_loop) for head in heads)


def _with(rng: random.Random, depth: int, in_loop: bool) -> str:
    items = _filled(rng, _pick(rng, ITEMS))
    return f"with {items}:\n{_block(rng, depth, in_loop=in_loop)}"


def _loop(rng: random.Random, depth: int, in_loop: bool) -> str:
    heads = (
        "for {n} in ({m} := x):\n",
        "for {n}, [{m}, *{k}] in x:\n",
        "for {n}.a in x:\n",
        "while ({n} := f()):\n",
        "while x:\n",
    )
    loop = _filled(rng, _pick(rng, heads)) + _block(rng, depth, in_loop=True)
    if rng.random() < 0.3:
        loop += _ELSE + _block(rng, depth, in_loop=in_loop)
    return loop


def _match(rng: random.Random, depth: int, in_loop: bool) -> str:
    arms = "".join(
        f"case {_filled(rng, _pick(rng, CASES))}:\n{_block(rng, depth, in_loop=in_loop)}"
        for _ in range(rng.choice((1, 2, 3)))
    )
    inside = "".join(f"  {line}\n" for line in arms.splitlines())
    return f"match {_filled(rng, '({n} := x)')}:\n{inside}"


def _statement(rng: random.Random, depth: int, *, in_loop: bool) -> str:
    if in_loop and rng.random() < 0.12:
        return _pick(rng, LOOP_EXITS)
    if depth > 3 or rng.random() < 0.55:
        return _filled(rng, _pick(rng, SIMPLE))
    compound = _pick(rng, (_branches, _attempt, _with, _loop, _match))
    return compound(rng, depth, in_loop)


def generated_runtime_sources(rng: random.Random, count: int) -> list[str]:
    """`count` whole files. Most open with an import, as a name that holds
    nothing known is the same on every way."""
    sources: list[str] = []
    for _ in range(count):
        opening = [_filled(rng, piece) for piece in rng.sample(SIMPLE[:11], 3)]
        pieces = [
            _statement(rng, 0, in_loop=False) for _ in range(rng.choice((1, 2, 4, 8)))
        ]
        sources.append("".join([*opening, *pieces]))
    return sources
