"""The repositories of single rules by which a call of JavaScript and TypeScript
writes its edges, one for each corner; and what a compiler may say of calls.

`js_ts_recorded.py` indexes each and holds the graph to the answer recorded
from Python's code for them.
"""

from __future__ import annotations

import random
from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from typing import NamedTuple

from tree_sitter import Node

from codebase_rag import constants as cs
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.frontends.protocol import CallSiteKey, SemanticFacts
from codebase_rag.parsers.ts_frontend.bindings import _token
from codebase_rag.tests.js_ts_calls_harness import Compiled
from codebase_rag.tests.test_js_ts_engine_compiler_links import (
    _at,
    _declared,
    _nodes,
    _Point,
)

_KIT = """\
export class Widget { render() {} drop() {} }
export class Gadget extends Widget { render() {} }
export class Box<T> {
  held: T[];
  get(): T { return this.held[0]; }
  name(): string { return ""; }
}
"""

CORNERS: dict[str, Mapping[str, str | bytes]] = {
    # Each class of one name is built by its own constructor; a class without one
    # is only built.
    "a_construction_builds_the_class_and_runs_its_constructor": {
        "a.js": (
            "class Plain {}\n"
            "class Base { constructor() {} }\n"
            "class Below extends Base { constructor() { super(); } }\n"
            "if (x) { class Twin { constructor() {} } } else { class Twin { constructor() {} } }\n"
            "function f() { new Plain(); new Base(); new Below(); new Twin(); new Gone(); }\n"
        ),
    },
    # `this.run()` runs what the class has or inherits, and each override below
    # it, on the side the call stands on. An abstract member never runs, and a
    # function in the method has a `this` of its own.
    "this_runs_the_class_s_member_or_an_override": {
        "a.ts": (
            "abstract class Shape {\n"
            "  abstract area(): number;\n"
            "  draw() { this.area(); this.name(); }\n"
            "  name() { return () => this.draw(); }\n"
            "  static make() { this.name(); }\n"
            "  static name() {}\n"
            "}\n"
            "class Square extends Shape { area() { return 1; } static name() {} }\n"
            "class Round extends Square { area() { return 2; } name() { function f() { this.area(); } return f; } }\n"
            "class Other { area() { this.gone(); this.area.call(this); } }\n"
        ),
    },
    # Nor does a member that an interface or an object type declares: it is what
    # the call names, written once, and only an override below it runs.
    "an_interface_s_member_never_runs_itself": {
        "a.ts": (
            "interface Shape { area(): number; name(): string }\n"
            "type Tag = { text(): string };\n"
            "class Square extends Shape { draw() { this.area(); this.name(); } }\n"
            "class Round extends Square { name() { return ''; } }\n"
            "class Label extends Tag { draw() { this.text(); } }\n"
        ),
    },
    # Where one class alone implements the interface, its member runs too; of two,
    # neither is known.
    "an_interface_s_member_runs_its_one_class_s": {
        "a.ts": (
            "interface Lone { run(): void; stop(): void }\n"
            "interface Many { run(): void }\n"
            "class Only implements Lone { run() {} }\n"
            "class One implements Many { run() {} }\n"
            "class Two implements Many { run() {} }\n"
            "function f(a: Lone, b: Many) { a.run(); a.stop(); b.run(); }\n"
        ),
    },
    # A function expression with a name of its own on a prototype is the class's
    # member and that name's function.
    "a_function_registered_twice_is_reached_by_both_names": {
        "old.js": (
            "function View() {}\n"
            "View.prototype.lookup = function lookup() {};\n"
            "View.prototype.render = function draw() { this.lookup(); };\n"
            "function f() { new View().lookup(); new View().render(); }\n"
        ),
    },
    # A CALLS goes to each the name can mean: every overload written, but the side
    # the receiver is on, and in a named function expression that expression
    # alone.
    "one_name_has_several_definitions": {
        "a.ts": (
            "function run() {}\n"
            "function run() {}\n"
            "class Kit { static make() {} make() {} }\n"
            "const go = function run() { run(); };\n"
            "function f(kit: Kit, any: any) { run(); Kit.make(); kit.make(); (any as Kit).make(); (Kit as any).make(); new Kit().make(); }\n"
            "function g(Kit) { Kit.make(); }\n"
            "function h() { const Kit = class { static make() {} }; Kit.make(); }\n"
        ),
        "m.js": (
            "function run() {}\n"
            "module.exports = { run() {} };\n"
            "function f() { run(); }\n"
        ),
        "n.js": (
            'const { run } = require("./m"), m = require("./m");\n'
            "function f() { run(); m.run(); }\n"
        ),
        "two.js": (
            "module.exports = { run() {} };\n"
            "module.exports = { run() {} };\n"
            "run();\n"
            "function work() {}\n"
            "list.push(function work() { work(); });\n"
        ),
    },
    # One in parentheses, the last of a sequence, or a branch, which may not be
    # the one that runs. The plain unnamed one is found by its place, as any name
    # is.
    "a_function_is_called_where_it_is_written": {
        "a.js": (
            "function plain() {}\n"
            "function f() {\n"
            "  (function named() {})();\n"
            "  (0, function last() {})();\n"
            "  (function () {})();\n"
            "  (function bare() {}).call(this);\n"
            "  (x ? function one() {} : plain)();\n"
            "  (x || (() => 1))();\n"
            "  (/* why */ function noted() {})();\n"
            "  ((function () {}))();\n"
            "  (x + function sum() {})();\n"
            "  (0, function () {})();\n"
            "  (x ? (0, function last2() {}) : plain)();\n"
            "}\n"
        ),
        "b.ts": (
            "function f() { (function cast() {} as any)(); (function sure() {})!(); }\n"
        ),
    },
    # `run.call(this)` runs the function `run` is where the call stands, when it
    # can be no other; `bind` runs nothing.
    "a_function_is_called_through_its_own_method": {
        "a.js": (
            "function run() {}\n"
            "const go = () => 1;\n"
            "let many = () => 1;\n"
            "many = 2;\n"
            "function f() { run.call(this); run.apply(this, []); go.call(1); many.call(1); run.bind(this)(); (run).call(1); }\n"
            "function g(run) { run.call(1); }\n"
            "function h() { const two = () => 1; if (x) { const two = () => 2; two.call(1); } }\n"
        ),
    },
    # Its own name means it in its body alone, unless a parameter or a variable
    # there takes the name.
    "a_function_expression_calls_itself": {
        "a.js": (
            "const first = function work() { work(); (work)(); [1].map(() => work()); };\n"
            "const second = function work(work) { work(); };\n"
            "const third = function work() { const work = 1; work(); };\n"
            "work();\n"
            "function f() { let four = function own() {}; four = null; four(); }\n"
        ),
    },
    # `const run = build()` holds what every return of `build` names in its own
    # body; a known factory whose result is unknown reaches nothing, whatever
    # shares the name.
    "a_factory_s_result_is_the_function_it_returns": {
        "mk.js": (
            "export function build() { function inner() {} return inner; }\n"
            "export function either() { function a() {} function b() {} if (x) return a; return b; }\n"
            "export function changed() { let made = () => 1; return made; }\n"
            "export async function slow() { function inner() {} return inner; }\n"
            "export function deep() { { const inner = () => 1; return inner; } }\n"
            "export function swapped() { function inner() {} return inner; }\n"
            "swapped = null;\n"
            "export const run = build();\n"
        ),
        "whole.js": (
            "module.exports = function build() { function inner() {} return inner; };\n"
        ),
        "a.js": (
            'import { run, build, either, changed, slow, deep, swapped } from "./mk";\n'
            "const own = build(), split = either(), late = changed();\n"
            "const soon = slow(), under = deep(), other = swapped(), tool = gone();\n"
            'const kit = { build() { function inner() {} return inner; } }, whole = require("./whole");\n'
            "const held = kit.build(), all = whole();\n"
            "let loose = build();\n"
            "function f() { run(); own(); split(); late(); soon(); under(); other(); tool(); loose(); held(); all(); }\n"
            "function g(own) { own(); }\n"
            "function hold() { function split() {} function late() {} function soon() {} function under() {} function other() {} function tool() {} }\n"
        ),
    },
    # `box.get()` of a `Box<Widget>` is a `Widget`, by the annotation, by the one
    # generic a class extends, and by what a variable was last given.
    "a_generic_s_method_hands_back_its_argument": {
        "kit.ts": _KIT
        + (
            "export class Holder extends Box<Gadget> { other: Box<Widget>; }\n"
            "export class Pair<A, B> { left(): A {} pick(): A; pick(at: number): B; }\n"
            "export class Reader<T> extends Protocol<T> { read(): T {} }\n"
            "export class Odd extends mixed(null as Box<Widget>) {}\n"
            "function hold() { class Box<A, B> { get(): B {} } }\n"
        ),
        "a.ts": (
            'import { Box, Holder, Odd, Reader, Pair, Widget, Gadget } from "./kit";\n'
            "function f<T>(a: Box<Widget>, b: Holder, c: Box<T>, d: Box<string>) {\n"
            "  a.get().drop(); b.get().render(); c.get().drop(); d.get().drop(); a.name().drop();\n"
            "  let item = a.get(); item.drop();\n"
            "  if (x) { item = b.get(); item.render(); }\n"
            "  item.render(); a.get().gone();\n"
            "}\n"
            "function g<Widget>(a: Box<Widget>, b: Pair<Gadget>, c: Pair<Gadget, string>, d: Odd) {\n"
            "  a.get().drop(); b.left().render(); c.left().render(); c.pick().render(); d.get().drop();\n"
            "}\n"
            "function h(a: Box<Widget>) {\n"
            "  let item = a.get(); function other() { item = null; } item += 1; item.drop();\n"
            "  { let item = a.other; let own; own = a.get(); own.drop(); } item.drop(); own.drop();\n"
            "  [1].map(item => item.drop()); [1].map((item) => item.drop());\n"
            "  this.kept = a.get(); this.kept.drop();\n"
            "  let box: Box<Widget> = a; box.get().drop(); if (x) { box = null; } box.get().drop();\n"
            "  if (x) { var late: Box<Widget> = a; late.get().drop(); } late.get().drop();\n"
            "  let typed: Gadget = a.get(); typed.render();\n"
            "}\n"
            "function k(a: Reader<string>, b: Reader<Widget>) { a.read().drop(); b.read().drop(); }\n"
        ),
    },
    # `items[0].render()` is the element's method, by the annotation of a
    # parameter or a field, or by the literal a variable holds. A string index
    # names a property.
    "an_element_is_of_the_type_its_array_holds": {
        "kit.ts": _KIT,
        "a.ts": (
            'import { Widget, Gadget } from "./kit";\n'
            "class Rack {\n"
            "  held: Gadget[];\n"
            "  more: Array<Widget>;\n"
            "  some: Set<Widget>;\n"
            "  both: Widget[];\n"
            "  both: Gadget[];\n"
            "  shape: { held: Widget[] };\n"
            "  render(own: Widget[], other: Widget | Gadget[]) {\n"
            '    this.held[0].render(); this.more[0].drop(); own[0].render(); own["0"].render(); this.gone[0].render();\n'
            "    [1].map((own) => own[0].drop());\n"
            "    const list = [new Gadget()]; list[0].render();\n"
            "    [1].map((list) => list[0].render()); const none = []; none[0].drop();\n"
            "    this.some[0].drop(); this.both[0].drop(); other.held[0].drop();\n"
            "    own = [new Gadget()]; own[0].render();\n"
            "  }\n"
            "}\n"
            "function f<Widget>(own: Widget[], more: Array<Gadget>) { own[0].drop(); more[0].render(); }\n"
        ),
        "b.ts": (
            "class Lone { sole(own) { own[0].sole(); } other(own) { own[0].sole(); } }\n"
        ),
    },
    # A name of an awaited `import()`, of its pattern or of a `then` callback is
    # that module's export, never a namesake of the project.
    "a_module_is_loaded_where_it_is_called": {
        "m.ts": (
            "export function run() {}\n"
            "export class Chart { draw() {} }\n"
            'export { run as go } from "./n";\n'
        ),
        "n.ts": ("export function run() {}\nexport function lone() {}\n"),
        "a.ts": (
            "async function f() {\n"
            '  const m = await import("./m"); m.run(); m.go(); m.lone(); new m.Chart().draw();\n'
            '  const { run: go } = await import("./m"); go();\n'
            '  import("./m").then((it) => it.run()); import("./m").then(({ Chart }) => new Chart());\n'
            '  const p = await import("pkg"); p.lone();\n'
            "  new m.Chart().gone(); later(() => m.run());\n"
            '  import("./m").then(null, (it) => it.run()); import("./m").catch((it) => it.run());\n'
            "}\n"
            "async function h() {\n"
            '  const { Chart } = await import("./m"); Chart.draw();\n'
            '  const load = await loaded("./m"); load.lone(); const held = (import("./m")); held.lone();\n'
            '  const own = await import("./m").then(() => own.lone());\n'
            "}\n"
            "async function g() {\n"
            '  let m = await import("./m"); m = await import("./n"); m.run();\n'
            '  if (x) { m = await import("./m"); }\n'
            "  m.run();\n"
            "}\n"
            "async function k() {\n"
            '  let m = await import("./m"); m = await import("./n"); while (x) { m.run(); }\n'
            '  let n = await import("./m"); [n] = [await import("./n")]; n.run();\n'
            "}\n"
        ),
    },
    # The one class installed under the key is what the call runs; of several each
    # is a candidate, and without an installation every method of the name is.
    "a_member_is_kept_under_a_symbol": {
        "keys.js": (
            'const kOne = Symbol("one"), kOld = Symbol("old"), kMany = Symbol.for("many"), kNone = Symbol(), plain = 1;\n'
            "class Heads { set() {} }\n"
            "class Tails { set() {} }\n"
            "function set() {}\n"
            "const held = { [kOne]: new Heads(), [kMany]: new Heads(), [plain]: new Heads(), [kOld]: new Old() };\n"
            "function Old() { function helper() {} }\n"
            "Old.prototype.run = function () {};\n"
            "module.exports = { kOne, kOld, kMany, kNone, plain, Tails };\n"
        ),
        "a.js": (
            'const { kOne, kOld, kMany, kNone, plain, Tails } = require("./keys");\n'
            "class Reply { [kMany] = new Tails(); }\n"
            "function f(reply) { reply[kOne].set(); reply[kMany].set(); reply[kNone].set(); reply[kOne].gone(); reply[plain].set(); reply[kOld].run(); reply[kOld].helper(); }\n"
        ),
    },
    # A call of one writes no edge, unless the project declares the name.
    "the_language_s_own_functions_are_no_definition": {
        "a.js": (
            "function parseInt() {}\n"
            'function f() { parseInt("1"); parseFloat("1"); JSON.parse("{}"); setTimeout(f); gone.bind(this); gone(); }\n'
        ),
    },
}

_GRAMMARS = {
    ".ts": cs.SupportedLanguage.TS,
    ".tsx": cs.SupportedLanguage.TSX,
    ".js": cs.SupportedLanguage.JS,
    ".jsx": cs.SupportedLanguage.JS,
    ".mjs": cs.SupportedLanguage.JS,
}

_DECLARING = frozenset(
    {
        "arrow_function",
        "class",
        "class_declaration",
        "abstract_class_declaration",
        "interface_declaration",
        "function_declaration",
        "function_expression",
        "function_signature",
        "method_definition",
        "method_signature",
    }
)

_CALLING = frozenset({"call_expression", "new_expression"})

_RENDERING = frozenset({"jsx_opening_element", "jsx_self_closing_element"})

_EXPRESSIONS = _CALLING | {"identifier", "member_expression", "this"}

_STORE = {
    "store.ts": (
        "export interface Store { set(at: number): void; get(): void }\n"
        "export class Memory { set(at: number) {} }\n"
        "export class Page { open() {} solo() {} }\n"
        "export function put() {}\n"
        "export function keep() {}\n"
        "export function keep() {}\n"
        "export function made(): Store { return new Memory(); }\n"
    ),
    "a.ts": (
        'import { made, Page, Store } from "./store";\n'
        "function open() {}\n"
        "function f(store: Store, other: any, gone) {\n"
        "  store.set(1);\n"
        "  other.set(2);\n"
        "  const page = other.find();\n"
        "  page.open();\n"
        "  other.gone();\n"
        "  open();\n"
        "  store.get();\n"
        "  const own = made();\n"
        "  own.set(3);\n"
        "  gone.solo();\n"
        "}\n"
    ),
}


def _call(text: str) -> CallSiteKey:
    """Where the compiler answers for the call `text` starts with."""
    name = text.partition("(")[0]
    return (*_at(_STORE, "a.ts", text, name), name)


def _told(text: str, name: str) -> _Point:
    return _at(_STORE, "store.ts", text, name)


_STORE_SET = _declared(_told("set(at: number): void", "set"))

_MEMORY_SET = _declared(_told("set(at: number) {}", "set"))

_PUT = _declared(_told("function put", "function"))

_KEEP = _declared(_told("function keep() {}\nexport function made", "function"))

_PAGE = _declared(_told("class Page", "class"))

_NOWHERE = _declared(_Point("store.ts", 40, 2))

# What a compiler says of `_STORE`, true or not.
SAID: dict[str, SemanticFacts] = {
    "the_function_a_call_reaches": SemanticFacts(
        resolved_call_sites={
            _call("gone()"): _PUT,
            _call("set(2)"): _KEEP,
            _call("open();\n  store"): _NOWHERE,
            _call("set(3)"): _PUT,
        }
    ),
    "an_interface_s_member_and_that_of_the_class_built": SemanticFacts(
        resolved_call_sites={
            _call("set(3)"): _STORE_SET,
            _call("set(1)"): _STORE_SET,
        }
    ),
    "a_call_out_of_the_project_or_of_two_exports": SemanticFacts(
        external_sites={_call("open();\n  store")},
        ambiguous_sites={_call("set(1)")},
    ),
    "the_functions_a_declared_member_holds": SemanticFacts(
        member_sites={
            _call("set(1)"): (_PUT, _MEMORY_SET, _PUT),
            _call("gone()"): (_KEEP, _MEMORY_SET, _NOWHERE),
            _call("solo()"): (_PUT,),
            _call("get();"): (_NOWHERE,),
        }
    ),
    "the_class_an_expression_is_of": SemanticFacts(
        expression_types={tuple(_at(_STORE, "a.ts", "other.find()", "other")): _PAGE}
    ),
}


def say(name: str) -> Compiled:
    """`_STORE` with what the compiler says of it in `SAID`."""
    facts = SAID[name]

    def fresh() -> SemanticFacts:
        # Each run takes its facts into its own state.
        own = deepcopy(facts)
        own.checked_files = frozenset(_STORE)
        return own

    return Compiled(_STORE, fresh)


class _Places(NamedTuple):
    """Where files declare something, call something, and hold an expression."""

    declared: list[_Point]
    calls: list[CallSiteKey]
    expressions: list[_Point]


def _asked(node: Node) -> Node | None:
    """The name a call goes by, or the one an element renders: the compiler is
    asked about both alike."""
    if node.type in _CALLING:
        return _token(node)
    tag = node.child_by_field_name("name") if node.type in _RENDERING else None
    return None if tag is None else _token(tag)


def _places(files: Mapping[str, str]) -> _Places:
    parsers, _queries = load_parsers()
    found = _Places([], [], [])
    grammars = {path: _GRAMMARS.get(Path(path).suffix) for path in files}
    for path, grammar in grammars.items():
        if grammar is None:
            continue
        for node, _ in _nodes(parsers[grammar].parse(files[path].encode()).root_node):
            point = _point(path, node)
            if node.type in _DECLARING:
                found.declared.append(point)
            if (name := _asked(node)) is not None:
                key = (*_point(path, name), (name.text or b"").decode())
                found.calls.append(key)
            if node.type in _EXPRESSIONS:
                found.expressions.append(point)
    return found


def invented_calls(files: Mapping[str, str], seed: int) -> SemanticFacts:
    """Answers a compiler could give of `files`: for each call the function or
    class it reaches, one of the project's or a place that declares nothing,
    nothing of the project's, or the functions its member holds; for each
    expression a class."""
    rng = random.Random(seed)
    declared, calls, expressions = _places(files)
    facts = SemanticFacts(checked_files=frozenset(files))
    targets = [*map(_declared, declared), _declared(_Point("gone.ts", 1, 0))]
    for call in calls:
        match rng.randrange(8):
            case 0 | 1:
                facts.resolved_call_sites[call] = rng.choice(targets)
            case 2:
                rng.choice((facts.external_sites, facts.ambiguous_sites)).add(call)
            case 3:
                held = rng.choices(targets, k=1 + rng.randrange(3))
                facts.member_sites[call] = tuple(held)
    for point in expressions:
        if rng.random() < 0.3:
            facts.expression_types[tuple(point)] = rng.choice(targets)
    return facts


def _point(path: str, node: Node) -> _Point:
    return _Point(path, node.start_point.row + 1, node.start_point.column)


_LINKS = cs.MAX_RECEIVER_CHAIN_HOPS + 9

CALLS_WRITTEN = {
    "arguments_of_each_kind": {
        "a.js": (
            "class Kit { constructor(a, b) {} go() {} }\n"
            "function f(at) {\n"
            "  const kit = new Kit(at,\n"
            "    'b');\n"
            "  kit.go(...at); at.go`a${at}`;\n"
            "}\n"
        )
    },
    "a_chain_past_the_bound": {
        "a.js": (
            "class Kit { go() { return this; } }\n"
            f"function f(kit) {{ new Kit(){'.go()' * _LINKS}; }}\n"
        )
    },
}
