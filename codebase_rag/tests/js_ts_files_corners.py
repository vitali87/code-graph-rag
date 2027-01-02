"""The repositories of single rules by which a file of JavaScript and TypeScript
passes functions on as values and renders elements, one for each corner.

`js_ts_recorded.py` indexes each and holds the graph to the answer recorded
from Python's code for them.
"""

from __future__ import annotations

import random
from collections.abc import Mapping

from codebase_rag.parsers.frontends.protocol import SemanticFacts
from codebase_rag.tests.js_ts_calls_harness import Compiled
from codebase_rag.tests.js_ts_files_corpus import FILES_LIBRARY, generated_file_sources
from codebase_rag.tests.test_js_ts_engine_compiler_links import (
    _declared,
    _Point,
)

_KIT = """\
export class Panel {
  get size() { return 1; }
  open() {}
  close() {}
}
export class Bare { __init__() {} }
export function show() {}
export const hide = () => {};
export default function main() {}
"""

CORNERS: dict[str, Mapping[str, str | bytes]] = {
    "a_function_is_stored_under_another_name": {
        "a.js": (
            "import { show, hide as away } from './kit';\n"
            "function run() {}\n"
            "const own = () => {};\n"
            "const kept = run;\n"
            "let later; later = show; later ||= away;\n"
            "exports.go = function () {};\n"
            "own.again = () => {};\n"
            "function f(at) { at.run = run; const { x } = run; at = () => {}; }\n"
        ),
        "kit.ts": _KIT,
    },
    "only_what_an_operator_can_evaluate_to_is_stored": {
        "a.js": (
            "function run() {} function go() {}\n"
            "function f(x) {\n"
            "  const a = x || run, b = x && run, c = run && x, d = run ?? go;\n"
            "  const e = x ? run : (go), g = x + run, h = run === go;\n"
            "  const i = (x || run) && (() => {}), j = (() => {}) && x;\n"
            "}\n"
        ),
    },
    "a_cast_and_a_bind_hand_on_the_function": {
        "a.ts": (
            "function run() {}\n"
            "function f(x: any) {\n"
            "  const a = run.bind(x), b = (run as any)!, c = run.bind(x).bind(1);\n"
            "  const d = run.call(x), e = <any>run;\n"
            "  x(run.bind(x), run as any);\n"
            "}\n"
        ),
    },
    "a_table_holds_its_functions": {
        "a.js": (
            "import { show, hide } from './kit';\n"
            "function run() {}\n"
            "const table = {\n"
            "  run, go: run, show, lost, gone: lost,\n"
            "  stop() {}, 'left': () => {}, up: function () {}, down: x ? run : hide,\n"
            "  inner: { deep: () => {}, more: [run, [hide]] },\n"
            "};\n"
            "function f(run, hide) { return [run, { hide, show }]; }\n"
            "function g() { const { go } = require('./kit'); return { go, own() {} }; }\n"
        ),
        "kit.ts": _KIT,
        "b.js": "function lost() {}\n",
    },
    "a_returned_function_is_referred_to": {
        "a.js": (
            "function run() {}\n"
            "function f(x) { if (x) return run; return x ? run : () => {}; }\n"
            "const g = () => run;\n"
            "const h = (run) => run;\n"
            "const i = ({ run }) => run;\n"
            "const j = () => () => run;\n"
            "function k() { return [1].map(() => run); }\n"
            "function l() { function own() {} return own; }\n"
        ),
    },
    "a_default_is_referred_to": {
        "a.ts": (
            "function run() {}\n"
            "function f(a = run, b: any = () => {}, { c = run } = {}, d = run()) {}\n"
        ),
        "b.js": "function run() {}\nconst f = (a = (run), b = run.x) => {};\n",
    },
    "markup_renders_components_and_hands_them_functions": {
        "a.jsx": (
            "import Card, { Row, Cell } from './ui';\n"
            "import * as ui from './ui';\n"
            "import * as Prim from 'primitives';\n"
            "import Tile from './Tile.vue';\n"
            "function open() {}\n"
            "function View({ close, items }) {\n"
            "  return <Card onOpen={open} onClose={close} at={items || open}>\n"
            "    {items.map((item) => <Row key={item} />)}\n"
            "    <ui.Cell go={items ? open : null} /><Prim.Item /><Tile /><div />\n"
            "    <Lost /><this.Own />{open}\n"
            "  </Card>;\n"
            "}\n"
            "export default <View />;\n"
        ),
        "ui.jsx": (
            "export class Cell {}\nexport function Row() {}\n"
            "export default function Card() {}\n"
        ),
        "Tile.vue": "<script setup>\nconst at = 1;\n</script>\n<template><b/></template>\n",
    },
    "a_component_s_template_renders_and_handles": {
        "App.vue": (
            "<script setup>\n"
            "import Tile from './Tile.vue';\n"
            "import { open } from './kit';\n"
            "function save() {}\n"
            "</script>\n"
            '<template><Tile @click="ok ? save : open" :at="lost" /><Gone /></template>\n'
        ),
        "Tile.vue": "<script setup>\nconst at = 1;\n</script>\n<template><b/></template>\n",
        "kit.js": "export function open() {}\nexport function lost() {}\n",
    },
    "a_class_or_its_constructor_sets_its_fields_up": {
        "a.ts": (
            "import { Panel } from './kit';\n"
            "function run() { return 1; }\n"
            "class Bare { held = run(); at = () => run(); static all = run(); go = run; }\n"
            "class Built {\n"
            "  held = run();\n"
            "  size = this.held.size;\n"
            "  static own: Panel = new Panel();\n"
            "  constructor(readonly panel: Panel) { run(); }\n"
            "  wide = (this.panel as Panel).size;\n"
            "}\n"
        ),
        "kit.ts": _KIT,
    },
    "a_member_is_passed_on": {
        "a.ts": (
            "import { Panel, Bare } from './kit';\n"
            "function later(what: any) {}\n"
            "class Own extends Panel {\n"
            "  f(panel: Panel, any: any) {\n"
            "    later(this.open); later(panel.close); later(this.size); later(any.close);\n"
            "    later(Panel); later(Bare); later(super.open); any(this.open, () => {});\n"
            "    return panel.open;\n"
            "  }\n"
            "}\n"
        ),
        "kit.ts": _KIT,
    },
    "a_function_with_a_name_owns_its_calls": {
        "a.js": (
            "function run() {}\n"
            "function f() {\n"
            "  run();\n"
            "  [1].map(() => { run(1); });\n"
            "  const own = () => { run(2); };\n"
            "  const table = { go: function () { run(3); }, up: () => { run(4); } };\n"
            "  function inner(at = run(5)) { return function () { run(6); }; }\n"
            "}\n"
            "exports.out = function () { run(7); };\n"
            "run(8);\n"
            "(function () { run(9); })();\n"
        ),
    },
    "a_class_owns_what_its_members_do": {
        "a.js": (
            "function run() {}\n"
            "class A {\n"
            "  m() { run(1); function own() { run(2); } class B { n() { run(3); } } }\n"
            "  static { run(4); }\n"
            "  [run()]() { run(5); }\n"
            "}\n"
            "const C = class { m() { run(6); this.m(); } };\n"
            "run(class { m() { run(7); const own = () => { run(8); }; } });\n"
            "const mixin = (Base) => class extends Base { m() { run(9); } };\n"
        ),
    },
    "a_name_still_to_be_typed_owns_nothing": {
        "a.js": (
            "function run() {}\n"
            "class A { (at) { run(1); } m() { run(2); } }\n"
            "const table = { run, { open() { run(3); } };\n"
        ),
    },
    "an_accessor_of_a_table_is_referred_to": {
        "a.js": (
            "function f() {\n"
            "  function run() {}\n"
            "  function size() {}\n  function go() {}\n"
            "  Object.defineProperty(f, 'go', { get run() { return 1; }, set go(x) {} });\n"
            "  return { get run() { return 1; }, inner: { get size() { return 1; } } };\n"
            "}\n"
            "f.go = function () {};\n"
        )
    },
    "what_is_no_bind_hands_on_nothing": {
        "a.js": (
            "function run() {}\n"
            "function go() {}\n"
            "function f(x) {\n"
            "  const a = run.wrap(x), b = new run.bind(x), c = run ? x : go;\n"
            "  x([() => {}, x ? go : function () {}], { [run]: go, 'run': go });\n"
            "}\n"
            "function g(x) { return go ? x; }\n"
        )
    },
    "a_function_is_stored_in_a_local_of_its_name": {
        "a.js": (
            "function f(at) {\n"
            "  function go() {}\n"
            "  const run = function work() { later(work); };\n"
            "  const own = () => { later(own); };\n"
            "  go ||= () => {};\n"
            "  let last = () => {}; last = () => {};\n"
            "  at.go = function go() { return go; };\n"
            "}\n"
            "const { a = () => {} } = f;\n"
            "class Held {}\n"
            "exports.Held = function () {};\n"
        )
    },
    "a_template_s_name_is_the_file_s_own": {
        "Page.vue": (
            '<template><Lost /><Card /><b @click="lost" @open="open" @x="a.lost"/></template>\n'
            "<script>\n"
            "import Card from './Card.vue';\n"
            "function open() {}\n"
            "</script>\n"
        ),
        "Card.vue": "<script>\nexport default {};\n</script>\n",
        "b.js": "export function Lost() {}\nexport function lost() {}\n",
    },
    "a_tag_renders_a_component_alone": {
        "a.tsx": (
            "import * as Prim from 'primitives';\n"
            "import { Shape, Color, Panel, Row } from './kit';\n"
            "const f = () => <Shape><Color /><Panel /><Prim.Item /><Row /></Shape>;\n"
            "function g(x: any) { x(Shape, Color, Panel, Row, [Color, Row]); }\n"
        ),
        "kit.ts": (
            "export interface Shape {}\nexport enum Color { Red }\n"
            "export class Panel {}\nexport function Row() {}\n"
            "export class Item { static Item() {} }\nexport function Item() {}\n"
        ),
    },
    "a_name_with_twins_is_passed_on": {
        "a.js": (
            "if (x) { function run() {} x(run); } else { function run() {} }\n"
            "function Twin() {}\n"
            "class Twin { open() {} }\n"
            "class Own { __init__() {} }\n"
            "function Own() {}\n"
            "function f(x) { x(run, Twin, Own, <Twin />, <Own />); }\n"
            "function run() { x(run, () => run, [run], <View />); }\n"
            "class View {}\nclass View {}\n"
            "x(() => { function own() {} x(own, <Row />); class Row {} });\n"
            "x(() => { function own() {} function Row() {} x(own, <Row />); });\n"
        ),
        "b.js": (
            "import { run, Twin, Own } from './a';\n"
            "function f(x) { x(run, Twin, Own); }\n"
        ),
    },
    "a_setting_is_no_function_of_its_name": {
        "a.js": (
            "import { hide } from './kit';\n"
            "function f(x, show) {\n"
            "  const hide = 1, { main } = x;\n"
            "  x([show, hide, main, lost], { show, hide, main, lost });\n"
            "}\n"
            "function g(x) { x([hide], { hide }); }\n"
            "function h(x) { const { hide } = x; return () => [hide]; }\n"
            "const { go } = require('./b');\n"
            "function i() { const { hide } = lost; x([hide, go], { go, hide }); }\n"
            "{ function hide() {} x([hide]); }\n"
            "exports.last = () => {};\n"
            "exports.held = () => {};\n"
            "const held = 1;\n"
            "function j(x) { x([last], { held }, held); }\n"
        ),
        "kit.ts": _KIT,
        "b.js": "export function lost() {}\nexport function go() {}\n",
    },
    "a_member_of_this_is_passed_on": {
        "a.ts": (
            "import { Panel } from './kit';\n"
            "import { Far } from 'far';\n"
            "function f(x: any) { x(this.close, this.size); }\n"
            "const t = {\n"
            "  run: function (x: any) { x(this.close); },\n"
            "  go(x: any) { x(this.close); },\n"
            "  own: (x: any) => { x(this.close); },\n"
            "};\n"
            "class Side { get run() { return 1; } }\n"
            "function make(): Panel { return new Panel(); }\n"
            "function h() { class In { at = (x: any) => { x(this.close); }; } }\n"
            "class Own { a = (x: any) => { x(this.close); }; b(x: any) { x(this.b, this.a, this.close); } }\n"
            "function g(x: any, p: Panel, q: Far, r: { at: Panel }) {\n"
            "  x(p.open, p.size, q.open, q.size, r.at.open, r.at.size, x.size, x.open);\n"
            "  x(make().open, make().size, new Panel().open, new Panel().size);\n"
            "  x((x as Panel).open, (x as Panel)?.close, (x as Panel).size, (x as Far).open);\n"
            "}\n"
        ),
        "kit.ts": _KIT,
        "b.js": (
            "class Box { static get run() { return 1; } run() {} }\n"
            "function f() { return this.run; }\n"
        ),
    },
    "an_overload_s_signature_writes_under_the_name": {
        "a.ts": (
            "function run() {}\n"
            "function pad(x = run): string;\n"
            "function pad(x: any) { return x; }\n"
            "function outer() {\n"
            "  function pad(x = run): string;\n"
            "  function pad(x: any) { return x; }\n"
            "}\n"
            "class Own {\n"
            "  at(x = run): void;\n"
            "  at(x: any) {\n"
            "    function pad(y = run): string;\n"
            "    function pad(y: any) { return y; }\n"
            "  }\n"
            "}\n"
            "run(class { at(x = run): void; at(x: any) { run(run); } });\n"
            "function f() { class In { at() { function pad(y = run): void; function pad(y: any) {} } } }\n"
        ),
        "b.ts": (
            "import { run } from './a';\n"
            "export default class { at(x = run): void; at(x: any) { run(run); } }\n"
        ),
    },
    # `=>` is followed by a call and then by the body, as the parser reads it.
    "a_call_beside_a_functions_body_in_broken_code_is_the_functions_alone": {
        "a.js": "function run() {}\nconst go = { open: () => run() at = 1 };\n"
    },
    # The parser reads the call into the return type, whose `)` it misses.
    "a_call_in_a_return_type_in_broken_code_is_the_functions_alone": {
        "a.ts": "function run(cb) {}\nfunction go(): ((id)run(i => 1): y {}\n"
    },
    # Found on Nuxt, whose `InlineLinkComponent` has `__inlineLink` alone.
    "a_member_of_an_object_type_is_called_whatever_its_name_starts_with": {
        "a.ts": (
            "type Inline = Base & { __inline?: (n: number) => void };\n"
            "export function go(c: Inline) { return c.__inline?.(1); }\n"
        )
    },
    "a_class_without_a_name_owns_what_its_members_do": {
        "a.js": (
            "function run() {}\n"
            "class First { open() { run(); } }\n"
            "run(class { close() { run(); } at = run(); });\n"
            "const Second = class { open() { run(); } };\n"
            "const Third = class Inner { open() { run(); } };\n"
            "function f() { return class Fourth { open() { run(); } close = run(); }; }\n"
            "class Fifth { at = run; to = this.at; inner = { go() { run(); } }; static on = run; static up = run(); }\n"
        )
    },
}


def generated_files(seed: int, count: int) -> dict[str, str]:
    sources = generated_file_sources(random.Random(seed), count)
    return FILES_LIBRARY | {
        f"g{index:04d}{extension}": text
        for index, (extension, text) in enumerate(sources)
    }


def _of_the_elements() -> SemanticFacts:
    row = _declared(_Point("ui.tsx", 2, 7))
    return SemanticFacts(
        checked_files=frozenset({"a.tsx", "ui.tsx"}),
        resolved_call_sites={
            ("a.tsx", 2, 17, "Lost"): row,
            ("a.tsx", 2, 42, "Row"): row,
        },
        external_sites={("a.tsx", 2, 23, "Card")},
    )


ELEMENTS = Compiled(
    {
        "a.tsx": (
            "import { Card } from './ui';\n"
            "const f = () => <Lost><Card /><Card /><ui.Row /></Lost>;\n"
        ),
        "ui.tsx": "export function Card() {}\nexport function Row() {}\n",
    },
    _of_the_elements,
)
