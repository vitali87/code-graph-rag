"""The repositories of single rules by which a function of JavaScript and
TypeScript handed to a parameter or made by a factory is followed to its
call, one for each corner; and those whose strings name what is called.

`js_ts_recorded.py` indexes each and holds the graph to the answer recorded
from Python's code for them.
"""

from __future__ import annotations

import random
import re
from collections.abc import Mapping

from codebase_rag.tests.js_ts_flow_corpus import FLOW_LIBRARY, generated_flow_sources

_KIT = """\
export function show() {}
export const hide = () => {};
export class Panel { open() {} get size() { return show; } }
export function apply(fn) { fn(); }
"""
_IMPORTS = "import { show, hide, apply, Panel } from './kit';\n"

CORNERS: dict[str, Mapping[str, str | bytes]] = {
    "a_parameter_that_is_called": {
        "kit.js": _KIT,
        "a.js": (
            _IMPORTS + "apply(show);\n"
            "function go() { apply(hide.bind(null)); apply(show, hide); apply(/* it */ show); apply(); }\n"
        ),
    },
    "a_parameter_that_is_passed_on": {
        "kit.js": _KIT,
        "a.js": (
            _IMPORTS + "function relay(first, next) { apply(next); }\n"
            "function outer(cb) { relay(1, cb); back(cb); }\n"
            "function back(cb) { if (cb) outer(cb); }\n"
            "outer(show);\n"
            "back(hide);\n"
        ),
    },
    "a_parameter_used_by_a_function_within": {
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
    "a_parameter_another_name_hides": {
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
    "a_parameter_that_is_written_again": {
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
    "the_place_of_a_parameter": {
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
    "a_class_is_run_by_building_it": {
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
    "a_member_that_is_handed_over": {
        "kit.js": _KIT,
        "a.js": (
            _IMPORTS + "import * as kit from './kit';\n"
            "class Own { open() {} get held() { return 1; } go() { apply(this.open); apply(this.held); } }\n"
            "function f(o) { apply(kit.hide); apply(o.open); apply(gone); }\n"
        ),
    },
    "what_a_factory_returns": {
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
    "a_factory_with_a_choice": {
        "kit.ts": _KIT,
        "a.ts": (
            _IMPORTS
            + "function make(ok) { if (ok) return show; const f = () => { return Panel; }; return hide as any; }\n"
            "function go() { const run = make(true) as any; run(); }\n"
        ),
    },
    "the_last_factory_a_name_holds": {
        "kit.js": _KIT,
        "a.js": (
            _IMPORTS + "function one() { return show; }\n"
            "function two() { return hide; }\n"
            "function go() { var run = one(); var run = two(); run(); }\n"
        ),
    },
    "each_function_of_a_name": {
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
    "a_declaration_within_hides_a_parameter": {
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
    "a_variable_within_is_written_not_the_parameter": {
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
    "a_call_within_a_class_or_of_a_function_s_own_parameter": {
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
    "what_a_factory_does_not_return": {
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
    "a_factory_s_own_function_before_a_variable": {
        "kit.js": _KIT,
        "a.js": (
            _IMPORTS
            + "function make() { function built() {} { const built = 1; return built; } }\n"
            "function go() { const run = make(); run(); }\n"
        ),
    },
    "what_a_factory_s_function_is_handed": {
        "kit.js": _KIT,
        "a.js": (
            _IMPORTS + "import * as kit from './kit';\n"
            "function made() { function built(fn, to) { fn(); to(); } return built; }\n"
            "function go() { const run = made(); run(kit.hide, show); const f = () => { const late = made(); }; late(hide); }\n"
        ),
    },
    "a_name_that_is_a_guess": {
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
    "a_field_leaves_its_constructor_s_parameters": {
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
    "a_method_runs_what_it_is_given": {
        "kit.js": _KIT,
        "a.js": (
            _IMPORTS
            + "class Held { on(fn) { fn(); return this; } static each(fn) { fn(); } go() { this.on(show); Held.each(hide); } }\n"
            "const table = { at(fn) { fn(); }, to: (fn) => { fn(); } };\n"
            "table.at(show);\n"
            "table.to(hide);\n"
        ),
    },
    "a_file_hands_it_to_another": {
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
}


def generated_files(seed: int, count: int) -> dict[str, str]:
    sources = generated_flow_sources(random.Random(seed), count)
    return FLOW_LIBRARY | {
        f"g{index:04d}{extension}": text
        for index, (extension, text) in enumerate(sources)
    }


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
        for path, text in generated_files(seed, count).items()
    }
    return files | {
        ".cgr.toml": "".join(
            f'[[string_calls]]\ncallee = "{callee}"\narg_index = {index % 2}\n'
            for index, callee in enumerate(_DISPATCHERS)
        )
    }
