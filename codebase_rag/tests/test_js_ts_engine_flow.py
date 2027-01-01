"""The functions JS/TS code hands on, on the Rust engine against Python.

docs/reports/PHASE4_JSTS.md, step 7, part 4b: a function that calls its own
parameter runs what it is given, and only the calls of it say what that is.
`CallProcessor` records what each caller hands over, follows it through the
parameters that pass it on and out of the factories that return it, and once
every file is walked writes an edge to each function a parameter may hold,
from where it is called (`finalize_callable_param_flow`).

`Read` in `test_js_ts_engine_files.py` holds the engine's rows to Python's,
those among them. The files here are written so that most of them matter.
"""

from __future__ import annotations

import random
import re
from collections.abc import Mapping
from pathlib import Path
from typing import NamedTuple

import pytest

from codebase_rag import constants as cs
from codebase_rag.tests.js_ts_calls_harness import PROJECT, damaged, written_repo
from codebase_rag.tests.js_ts_flow_corpus import (
    FLOW_LIBRARY,
    generated_flow_sources,
)
from codebase_rag.tests.test_js_ts_engine_files import (
    Read,
    _assert_same,
    _shown,
    _site,
)

_SEEDS = (4701, 4702, 4703)
_GENERATED = 120


class Corner(NamedTuple):
    """Files, and the functions each caller runs through a parameter or a
    factory: `written call: what it runs`, or what alone where no call in the
    caller is known to run it."""

    files: Mapping[str, str]
    followed: Mapping[str, tuple[str, ...]]


_KIT = """\
export function show() {}
export const hide = () => {};
export class Panel { open() {} get size() { return show; } }
export function apply(fn) { fn(); }
"""
_IMPORTS = "import { show, hide, apply, Panel } from './kit';\n"
CORNERS: dict[str, Corner] = {
    "a_parameter_that_is_called": Corner(
        {
            "kit.js": _KIT,
            "a.js": (
                _IMPORTS + "apply(show);\n"
                "function go() { apply(hide.bind(null)); apply(show, hide); apply(/* it */ show); apply(); }\n"
            ),
        },
        {
            "kit.apply": (
                "fn(): kit.hide",
                "fn(): kit.show",
            ),
        },
    ),
    "a_parameter_that_is_passed_on": Corner(
        {
            "kit.js": _KIT,
            "a.js": (
                _IMPORTS + "function relay(first, next) { apply(next); }\n"
                "function outer(cb) { relay(1, cb); back(cb); }\n"
                "function back(cb) { if (cb) outer(cb); }\n"
                "outer(show);\n"
                "back(hide);\n"
            ),
        },
        {
            "kit.apply": (
                "fn(): kit.hide",
                "fn(): kit.show",
            ),
        },
    ),
    "a_parameter_used_by_a_function_within": Corner(
        {
            "kit.js": _KIT,
            "a.js": (
                _IMPORTS + "function later(cb) { setTimeout(() => apply(cb)); }\n"
                "function named(cb) { function run() { cb(); [1].map(() => cb()); } run(); }\n"
                "function method(cb) { return { on() { cb(); } }; }\n"
                "later(show);\n"
                "named(hide);\n"
                "method(show);\n"
            ),
        },
        {
            "a.method.on": ("cb(): kit.show",),
            "a.named.run": ("cb(): kit.hide",),
            "kit.apply": ("fn(): kit.show",),
        },
    ),
    "a_parameter_another_name_hides": Corner(
        {
            "kit.js": _KIT,
            "a.js": (
                _IMPORTS + "function own(cb) { const run = (cb) => apply(cb); }\n"
                "function block(cb) { { let cb = 1; apply(cb); } }\n"
                "function loop(cb) { for (const cb of []) apply(cb); }\n"
                "function caught(cb) { try {} catch (cb) { apply(cb); } }\n"
                "function seen(cb) { { let cb = 1; } apply(cb); }\n"
                "own(show);\n"
                "block(show);\n"
                "loop(show);\n"
                "caught(show);\n"
                "seen(hide);\n"
            ),
        },
        {
            "kit.apply": ("fn(): kit.hide",),
        },
    ),
    "a_parameter_that_is_written_again": Corner(
        {
            "kit.js": _KIT,
            "a.js": (
                _IMPORTS + "function here(cb) { cb = 1; apply(cb); }\n"
                "function within(cb) { const f = () => { cb = 1; }; apply(cb); }\n"
                "function apart(cb) { const f = (cb) => { cb = 1; }; apply(cb); }\n"
                "here(show);\n"
                "within(show);\n"
                "apart(hide);\n"
            ),
        },
        {
            "kit.apply": ("fn(): kit.hide",),
        },
    ),
    "the_place_of_a_parameter": Corner(
        {
            "kit.ts": _KIT,
            "a.ts": (
                _IMPORTS
                + "function f({ fn }, next?: () => void, ...rest) { next(); rest(); fn(); }\n"
                "function g(this: any, fn) { fn(); }\n"
                "function h(fn = show, to) { fn(); to(); }\n"
                "f(hide, show, hide);\n"
                "g(show);\n"
                "h(hide, show);\n"
            ),
        },
        {
            "a.f": ("next(): kit.hide",),
            "a.g": ("fn(): kit.show",),
            "a.h": (
                "fn(): kit.hide",
                "to(): kit.show",
            ),
        },
    ),
    "a_class_is_run_by_building_it": Corner(
        {
            "kit.js": _KIT,
            "a.js": (
                _IMPORTS + "function build(kind) { kind(); }\n"
                "function maker(kind) { return new kind(); }\n"
                "build(Panel);\n"
                "apply(Panel);\n"
                "maker(Panel);\n"
                "function go() { { class Held {} apply(Held); } }\n"
                "class Own { on() { { class Kept {} apply(Kept); } } }\n"
            ),
        },
        {
            "a.build": ("kind(): new kit.Panel",),
            "kit.apply": (
                "fn(): new a.Own.on.Kept",
                "fn(): new a.go.Held",
                "fn(): new kit.Panel",
            ),
        },
    ),
    "a_member_that_is_handed_over": Corner(
        {
            "kit.js": _KIT,
            "a.js": (
                _IMPORTS + "import * as kit from './kit';\n"
                "class Own { open() {} get held() { return 1; } go() { apply(this.open); apply(this.held); } }\n"
                "function f(o) { apply(kit.hide); apply(o.open); apply(gone); }\n"
            ),
        },
        {
            "kit.apply": (
                "fn(): a.Own.open",
                "fn(): kit.hide",
            ),
        },
    ),
    "what_a_factory_returns": Corner(
        {
            "kit.js": _KIT,
            "a.js": (
                _IMPORTS
                + "function make() { function built(fn) { fn(); } return built; }\n"
                "function go() { const run = make(); run(show); }\n"
                "const run = make();\n"
                "run(hide);\n"
                "function other() { run(show); }\n"
            ),
        },
        {
            "a.go": ("a.make.built",),
            "a.make.built": (
                "fn(): kit.hide",
                "fn(): kit.show",
            ),
        },
    ),
    "a_factory_with_a_choice": Corner(
        {
            "kit.ts": _KIT,
            "a.ts": (
                _IMPORTS
                + "function make(ok) { if (ok) return show; const f = () => { return Panel; }; return hide as any; }\n"
                "function go() { const run = make(true) as any; run(); }\n"
            ),
        },
        {
            "a.go": (
                "kit.hide",
                "kit.show",
            ),
        },
    ),
    "the_last_factory_a_name_holds": Corner(
        {
            "kit.js": _KIT,
            "a.js": (
                _IMPORTS + "function one() { return show; }\n"
                "function two() { return hide; }\n"
                "function go() { var run = one(); var run = two(); run(); }\n"
            ),
        },
        {
            "a.go": ("kit.hide",),
        },
    ),
    "each_function_of_a_name": Corner(
        {
            "kit.ts": _KIT,
            "a.ts": (
                _IMPORTS + "export function many(fn: string): void;\n"
                "export function many(fn: () => void): void;\n"
                "export function many(fn) { fn(); }\n"
                "if (1) { function two() {} } else { function two() {} }\n"
                "many(two);\n"
                "many(show);\n"
            ),
        },
        {
            "a.many": (
                "fn(): a.two",
                "fn(): a.two +",
                "fn(): a.two@5",
                "fn(): a.two@5 +",
                "fn(): kit.show",
            ),
        },
    ),
    "a_declaration_within_hides_a_parameter": Corner(
        {
            "kit.js": _KIT,
            "a.js": (
                _IMPORTS + "function one(cb) { { function cb() {} apply(cb); } }\n"
                "function two(cb) { go(function cb() { apply(cb); }); }\n"
                "function three(cb) { { class cb {} apply(cb); } }\n"
                "function four(cb) { go(class cb { on() { apply(cb); } }); }\n"
                "one(show);\n"
                "two(show);\n"
                "three(show);\n"
                "four(show);\n"
                "[1].forEach((hide) => apply(hide));\n"
            ),
        },
        {
            "kit.apply": (
                "fn(): a.one.cb",
                "fn(): a.two.cb",
            ),
        },
    ),
    "a_variable_within_is_written_not_the_parameter": Corner(
        {
            "kit.js": _KIT,
            "a.js": (
                _IMPORTS + "export function drop() {}\n"
                "function one(cb) { const f = () => { if (ok) { var cb; } cb = 1; }; apply(cb); }\n"
                "function two(cb) { const f = () => { for (var cb of []) {} cb = 1; }; apply(cb); }\n"
                "function three(cb) { const f = () => { const g = () => { var cb; }; cb = 1; }; apply(cb); }\n"
                "one(show);\n"
                "two(hide);\n"
                "three(drop);\n"
            ),
        },
        {
            "kit.apply": (
                "fn(): kit.hide",
                "fn(): kit.show",
            ),
        },
    ),
    "a_call_within_a_class_or_of_a_function_s_own_parameter": Corner(
        {
            "kit.js": _KIT,
            "a.js": (
                _IMPORTS
                + "function one(cb, to) { const f = (cb) => { cb(); to(); }; cb(); }\n"
                "function two(cb) { cb(); class In { on() { cb(); } } }\n"
                "function three(cb) { return class { on() { cb(); } }; }\n"
                "one(show, hide);\n"
                "two(show);\n"
                "three(hide);\n"
            ),
        },
        {
            "a.one": ("cb(): kit.show",),
            "a.one.f": ("to(): kit.hide",),
            "a.three.anonymous_3_28.on": ("cb(): kit.hide",),
            "a.two": ("cb(): kit.show",),
        },
    ),
    "what_a_factory_does_not_return": Corner(
        {
            "kit.ts": _KIT,
            "a.ts": (
                _IMPORTS + "import * as kit from './kit';\n"
                "enum Side { Left }\n"
                "function member() { return kit.show; }\n"
                "function side() { return Side; }\n"
                "function maker() { const f = () => { return show; }; }\n"
                "function go() { const one = member(); one(); const two = side(); two(); const three = maker(); three(); }\n"
            ),
        },
        {},
    ),
    "a_factory_s_own_function_before_a_variable": Corner(
        {
            "kit.js": _KIT,
            "a.js": (
                _IMPORTS
                + "function make() { function built() {} { const built = 1; return built; } }\n"
                "function go() { const run = make(); run(); }\n"
            ),
        },
        {
            "a.go": ("a.make.built",),
        },
    ),
    "what_a_factory_s_function_is_handed": Corner(
        {
            "kit.js": _KIT,
            "a.js": (
                _IMPORTS + "import * as kit from './kit';\n"
                "function made() { function built(fn, to) { fn(); to(); } return built; }\n"
                "function go() { const run = made(); run(kit.hide, show); const f = () => { const late = made(); }; late(hide); }\n"
            ),
        },
        {
            "a.go": ("a.made.built",),
            "a.made.built": ("to(): kit.show",),
        },
    ),
    "a_name_that_is_a_guess": Corner(
        {
            "kit.js": _KIT,
            "a.js": (
                _IMPORTS + "import { only, build } from './gone';\n"
                "apply(only);\n"
                "function go() { const run = build(); run(); }\n"
                "function to() { const run = build(); run(show); }\n"
            ),
            "b.js": (
                "import { hide } from './kit';\n"
                "export function only() {}\n"
                "export function build() { return hide; }\n"
            ),
        },
        {
            "a.to": ("kit.hide",),
            "kit.apply": (
                "fn(): b.only",
                "fn(): b.only ~",
            ),
        },
    ),
    "a_field_leaves_its_constructor_s_parameters": Corner(
        {
            "kit.js": _KIT,
            "a.js": (
                _IMPORTS + "class Own {\n"
                "  size = show();\n"
                "  constructor(fn) { apply(fn); }\n"
                "  go(cb) { this.constructor(cb); }\n"
                "  run() { this.go(hide); }\n"
                "}\n"
            ),
        },
        {
            "kit.apply": ("fn(): kit.hide",),
        },
    ),
    "a_method_runs_what_it_is_given": Corner(
        {
            "kit.js": _KIT,
            "a.js": (
                _IMPORTS
                + "class Held { on(fn) { fn(); return this; } static each(fn) { fn(); } go() { this.on(show); Held.each(hide); } }\n"
                "const table = { at(fn) { fn(); }, to: (fn) => { fn(); } };\n"
                "table.at(show);\n"
                "table.to(hide);\n"
            ),
        },
        {
            "a.Held.each": ("fn(): kit.hide",),
            "a.Held.on": ("fn(): kit.show",),
            "a.at": ("fn(): kit.show",),
        },
    ),
    "a_file_hands_it_to_another": Corner(
        {
            "kit.js": _KIT,
            "a.js": (_IMPORTS + "import { relay } from './b';\nrelay(show);\n"),
            "b.js": (
                "import { apply } from './kit';\n"
                "export function relay(cb) { apply(cb); }\n"
                "export default relay;\n"
            ),
            "c.js": (
                "import pass from './b';\n"
                "import { hide } from './kit';\n"
                "export const go = () => pass(hide);\n"
            ),
        },
        {
            "kit.apply": (
                "fn(): kit.hide",
                "fn(): kit.show",
            ),
        },
    ),
}


def _followed(read: Read) -> dict[str, tuple[str, ...]]:
    """What Python wrote once every file was walked, as the corners spell
    it, each once and sorted: it goes through sets."""
    found: dict[str, set[str]] = {}
    for row in read.python.followed.rows:
        properties = dict(row[5])
        ran = _shown(row)
        if cs.KEY_LINE in properties:
            lines = read.source(row[1]).decode("utf-8").splitlines()
            ran = f"{_site(lines, properties)}: {ran}"
        found.setdefault(row[1].removeprefix(f"{PROJECT}."), set()).add(ran)
    return {caller: tuple(sorted(ran)) for caller, ran in found.items()}


def _generated(seed: int, count: int) -> dict[str, str]:
    sources = generated_flow_sources(random.Random(seed), count)
    return FLOW_LIBRARY | {
        f"g{index:04d}{extension}": text
        for index, (extension, text) in enumerate(sources)
    }


class TestWhatIsFollowedIsPythons:
    @pytest.mark.parametrize("corner", CORNERS)
    def test_on_each_corner(self, corner: str, tmp_path: Path) -> None:
        files, followed = CORNERS[corner]
        read = Read(written_repo(tmp_path / "repo", files), tmp_path)

        assert _followed(read) == followed
        assert _assert_same(read)

    @pytest.mark.parametrize("seed", _SEEDS)
    def test_on_generated_files(self, seed: int, tmp_path: Path) -> None:
        files = _generated(seed, _GENERATED)
        read = Read(written_repo(tmp_path / "repo", files), tmp_path)

        assert _assert_same(read) > 3_000
        assert len(read.python.followed.rows) > 200

    def test_on_damaged_files(self, tmp_path: Path) -> None:
        rng = random.Random(_SEEDS[0])
        files = {
            f"d{index:04d}{extension}": damaged(rng, text)
            for index, (extension, text) in enumerate(
                generated_flow_sources(rng, _GENERATED)
            )
        }
        read = Read(written_repo(tmp_path / "repo", FLOW_LIBRARY | files), tmp_path)

        assert _assert_same(read) > 2_000
        assert len(read.python.followed.rows) > 100


# Two dispatchers a repository's own `.cgr.toml` names, whose string argument
# is what they call.
DISPATCHED = {
    ".cgr.toml": (
        '[[string_calls]]\ncallee = "emit"\n'
        '[[string_calls]]\ncallee = "send"\narg_index = 1\n'
    ),
    "a.js": (
        "import { emit } from 'outside';\n"
        "function go() { emit('show'); emit(`gone`); emit(name); }\n"
        "class Own { run() { bus.send(1, \"open\"); other.send(1, 'show'); } }\n"
        "emit('Panel'); emit('b.show'); emit();\n"
    ),
    "b.ts": "export function show() {}\nexport class Panel { open() {} }\n",
    "c.py": "def show(): pass\n",
}
_DISPATCHERS = ("apply", "on", "relay", "forEach", "own")


def generated_dispatches(seed: int, count: int) -> dict[str, str]:
    """Files of the corpus with some of its names written as strings, and a
    config that says which of its functions call what a string names."""
    rng = random.Random(seed)
    files = {
        path: "".join(
            f"'{word}'"
            if word in ("fn", "show", "next") and rng.random() < 0.3
            else word
            for word in re.findall(r"\w+|\W+", text)
        )
        for path, text in _generated(seed, count).items()
    }
    return files | {
        ".cgr.toml": "".join(
            f'[[string_calls]]\ncallee = "{callee}"\narg_index = {index % 2}\n'
            for index, callee in enumerate(_DISPATCHERS)
        )
    }


class TestAStringThatNamesWhatIsCalled:
    def test_is_a_call_of_each_function_of_the_name(self, tmp_path: Path) -> None:
        read = Read(written_repo(tmp_path / "repo", DISPATCHED), tmp_path)

        assert read.of("a.js") == {
            "a.go": ("emit('show'): b.show, c.show",),
            "a.Own.run": (
                'send(1, "open"): b.Panel.open',
                "send(1, 'show'): b.show, c.show",
            ),
            "a": ("emit('b.show'): b.show",),
        }
        assert _assert_same(read)

    @pytest.mark.parametrize("seed", _SEEDS[:1])
    def test_on_generated_files(self, seed: int, tmp_path: Path) -> None:
        files = generated_dispatches(seed, _GENERATED)
        read = Read(written_repo(tmp_path / "repo", files), tmp_path)

        assert _assert_same(read) > 2_000
