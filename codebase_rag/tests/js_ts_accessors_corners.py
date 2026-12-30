"""The repositories of single rules by which a member access of JavaScript and
TypeScript runs a getter or a setter, one for each corner.

`js_ts_recorded.py` indexes each and holds the graph to the answer recorded
from Python's code for them. `TOLD` is typed by what the compiler says.
"""

from __future__ import annotations

from collections.abc import Mapping

from codebase_rag.parsers.frontends.protocol import SemanticFacts
from codebase_rag.tests.js_ts_calls_harness import Compiled
from codebase_rag.tests.test_js_ts_engine_compiler_links import (
    _declared,
    _Point,
)

_CLASSES = """\
class Lid { get size() { return 1; } set last(k) {} seal() {} }
class Box {
  get size() { return 1; }
  set size(k) {}
  get last() { return 1; }
  lid() { return new Lid(); }
}
"""
_SHOP = """\
export class Shop {
  static all(): Box[] { return []; }
  static lids = () => [new Lid()];
}
"""
_SIDES = """\
class High {
  get last() { return 1; } set last(k) {}
  static get first() { return 1; } static get top() { return 1; }
}
class Mid extends High { get size() { return 1; } get first() { return 1; } }
class Low extends Mid { static get size() { return 1; } set size(k) {} }
"""


def _in_one_file(source: str, name: str = "a.ts") -> Mapping[str, str | bytes]:
    return {name: _CLASSES + source}


CORNERS: dict[str, Mapping[str, str | bytes]] = {
    # What a declaration gives a variable: a construction's class, else its
    # annotation's, else that of the variable it copies.
    "a_receiver": _in_one_file(
        "function f(a: Box, b: Lid | null, { c }: { c: Box }, d) {\n"
        "  const e = new Box(), g: Lid = d(), h = e, i: Box = new Lid(), { j } = e;\n"
        "  a.size; b.size; c.size; d.size; e.size; g.size; h.size; i.size; j.size;\n"
        "  (d as Lid).size; (e!).last; (h satisfies Box).last; e['size']; e?.last;\n"
        "  new Lid().size; e.lid().size; e.seal; e.lid;\n}\n"
    ),
    "a_read_and_a_write": _in_one_file(
        "function f(a: Box, b: Lid, k) {\n"
        "  a.size = 1; b.last = a.last; (a.size) += 1; a.size++; --a.size;\n"
        "  [a.size, b.last] = k; ({ x: a.size, y: b.last = b.size } = k);\n"
        "  [...a.size] = k; (a!.size as any) = 1; delete a.size; delete b.last;\n"
        "  for (b.last of k) { k(b!.last); }\n"
        "  b.size.other = 1; k[b.size] = 1;\n}\n"
    ),
    # An accessor stands on the class or on its instances, its own or the
    # nearest inherited.
    "a_side": {
        "a.ts": _SIDES + "function f(a: Low, b: Mid) {\n"
        "  a.size; a.size = 1; a.last; a.first; b.size; b.last = 1;\n"
        "  Low.size; Mid.first; Low.top; Low.last; const Mid = a; Mid.first;\n}\n"
    },
    "a_this": {
        "a.ts": _SIDES + "class Own extends Mid {\n"
        "  held = this.size; top = () => this.last;\n"
        "  static held = this.top; static { this.top; }\n"
        "  run(k) {\n"
        "    this.size; super.size; super.last = 1; (this as Mid).last;\n"
        "    k(() => this.last); k(function () { this.size; });\n"
        "    k({ go() { this.size; } });\n  }\n"
        "  static go(k) { this.top; super.size; k(() => super.top); }\n"
        "  get size() { return this.size + super.size; }\n}\n"
        "function f() { this.size; }\n"
    },
    "a_block": _in_one_file(
        "function f(k, a: Box) {\n"
        "  { const a = new Lid(); a.size; { a.size; } }\n  a.size;\n"
        "  let b = new Box();\n  { b.size; b = new Lid(); }\n  b.size;\n"
        "  { let b; { b = new Box(); } b.size; }\n  b.size;\n"
        "  { var c = new Lid(); }\n  c.size;\n"
        "  { function a() {} a.size; } { class a {} a.size; }\n"
        "  let d = new Lid(); d = k; d.size; d = b; d.size; [d] = k; d.size;\n"
        "  try { k(); } catch (b) { b.size; }\n  b.size;\n}\n"
    ),
    "a_write_that_may_be_skipped": _in_one_file(
        "function f(k) {\n"
        "  let a = new Box();\n  if (k) { a = new Lid(); a.size; } else a.size;\n  a.size;\n"
        "  let b = new Box();\n  k && (b = new Lid(), b.size);\n  b.size;\n"
        "  let c = new Box();\n  k ? (c = new Lid()) : c.size;\n  c.size;\n"
        "  let d = new Box();\n  while (d.size) { d.size; d = new Lid(); d.size; }\n  d.size;\n"
        "  let e = new Box();\n  k(() => { e.size; });\n  e.size;\n  e = new Lid();\n  e.size;\n"
        "  let g = new Box();\n  switch (g.size) { case 1: g = new Lid(); g.size; }\n  g.size;\n"
        "  let h = new Box();\n  try { h.size; h = new Lid(); } finally { k(); }\n  h.size;\n"
        "  if (h = new Box()) { h.size; }\n}\n"
    ),
    "a_var_in_a_block": _in_one_file(
        "function f(k) {\n"
        "  var a = new Box(); { var a; a = new Lid(); a.size; } a.size;\n"
        "  let b = new Box(); { let b; b = new Lid(); b.size; } b.size;\n"
        "  var c = new Box(); { { var c; c = new Lid(); } c.size; } c.size;\n"
        "  { var d; d = new Lid(); } d.size;\n"
        "  { { var e; } e = new Box(); } e.size;\n}\n"
    ),
    # A part that may not run takes away what it writes, but not where the
    # name written is one it declares itself.
    "a_write_of_a_name_declared_there": _in_one_file(
        "function f(a: Box, b: Box, c: Box, d: Box, e: Box, g: Box, h: Box, i: Box, k) {\n"
        "  if (k) { for (let a = k; k; ) { a = k; } } a.size;\n"
        "  if (k) { for (let b of k) { b = k; } } b.size;\n"
        "  if (k) { { let c; c = k; } } c.size;\n"
        "  if (k) { try { k(); } catch (d) { d = k; } } d.size;\n"
        "  if (k) { for (e = k; k; ) {} } e.size;\n"
        "  if (k) { for (g of k) {} } g.size;\n"
        "  if (k) { h++; } h.size;\n"
        "  if (k) { for (var i = k; k; ) {} } i.size;\n}\n"
    ),
    "a_loop": {
        "lib.ts": f"{_CLASSES.replace('class', 'export class')}{_SHOP}",
        "a.ts": (
            "import { Box, Shop } from './lib';\n"
            "import { Lid } from './lib';\n"
            "function made(): Lid[] { return []; }\n"
            "const none = () => [new Box(), new Lid()];\n"
            "function f(k, boxes: Box[]) {\n"
            "  const lids: Array<Lid> = k(), one = () => [new Box()];\n"
            "  for (const a of [new Box(), new Box()]) { a.size; }\n"
            "  for (const a of [new Box(), new Lid()]) { a.size; }\n"
            "  for (const a of boxes) { a.size; }\n"
            "  for (const a of lids) { a.size; a = k; a.size; }\n"
            "  for (const a of made()) { a.size; }\n"
            "  for (const a of none()) { a.size; }\n"
            "  for (const a of one()) { a.last; }\n"
            "  for (const a of Shop.all()) { a.size; }\n"
            "  for (const a of Shop.lids()) { a.size; }\n"
            "  for (const a in made()) { a.size; }\n"
            "  for (const [a] of made()) { a.size; }\n"
            "  for (var b of [new Lid()]) { b.size; }\n  b.size;\n"
            "  for (let c = new Box(), d = c; d.size; c.size) { d.last; c = k; }\n"
            "}\n"
        ),
    },
    "a_loop_over_what_a_hidden_name_makes": _in_one_file(
        "function f(k) {\n"
        "  { const Box = k; const a = () => [new Box()]; for (const x of a()) x.size; }\n"
        "  { var Lid = k; const a = () => [new Lid()]; for (const x of a()) x.size; }\n"
        "  for (const Box of k) { const a = () => [new Box()]; for (const x of a()) x.size; }\n"
        "  for (let Box = k; k; ) { const a = () => [new Box()]; for (const x of a()) x.size; }\n"
        "  try { k(); } catch (Box) { const a = () => [new Box()]; for (const x of a()) x.size; }\n"
        "  const b = (Box) => [new Box()]; for (const x of b()) x.size;\n"
        "  const c = () => [new Box()]; for (const x of c()) x.size;\n}\n"
    ),
    "a_loop_over_a_function_written_again": _in_one_file(
        "function one(): Box[] { return []; }\nfunction two(): Box[] { return []; }\n"
        "function three(): Lid[] { return []; }\nfunction four(): Lid[] { return []; }\n"
        "namespace N { one = k; function g() { two = k; } }\n"
        "abstract class A { held = (three = k); }\nclass B { held = (four = k); }\n"
        "function f() {\n"
        "  for (const a of one()) a.size;\n  for (const b of two()) b.size;\n"
        "  for (const c of three()) c.size;\n  for (const d of four()) d.size;\n}\n"
    ),
    # A variable captured from around a caller holds what the whole of its
    # scope leaves it, one written again nothing.
    "a_captured_name": _in_one_file(
        "const shared = new Lid();\nlet again = new Box();\nagain = new Lid();\n"
        "function g(a: Box, k) {\n"
        "  const b = new Lid();\n  let c = new Box();\n  c.size;\n  k = c;\n"
        "  if (k) { c = new Lid(); }\n"
        "  function f(b) {\n"
        "    shared.size; again.size; a.size; b.size; c.size; d.size;\n"
        "    return () => { d.last; };\n  }\n"
        "  const d = new Box();\n"
        "  for (const e of [new Lid()]) { k(function named() { e.size; }); }\n}\n"
    ),
    "a_hidden_name": _in_one_file(
        "function f<Lid>(a: Lid, k) {\n"
        "  { interface Box { size: number } const b: Box = k; b.size; }\n"
        "  { class Box {} const c = new Box(); c.size; Box.size; }\n"
        "  { const Box = k; const d = new Box(); d.size; (k as Box).size; }\n"
        "  a.size; (k as Lid).size; (k as Box).size;\n"
        "  k(<Box,>(e: Box) => e.size);\n}\n"
    ),
    # A union is one class where all the rest of it says there may be none.
    "a_union": _in_one_file(
        "class None {}\nfunction f(k) {\n"
        "  const a: Lid | None = k; a.size; (k as Lid | None).size;\n"
        "  const b: Lid | Box = k; b.size; (k as Lid | Box | None).size;\n"
        "  const c: Lid | null | undefined = k; c.size; (k as null | Box).size;\n}\n"
    ),
    "another_file": {
        "lib.ts": (
            f"{_CLASSES.replace('class', 'export class')}"
            "export default class Shelf extends Box { static get top() { return 1; } }\n"
        ),
        "barrel.ts": (
            "export * from './lib';\nexport { Lid as Cap } from './lib';\n"
            "export { default as Rack } from './lib';\n"
        ),
        "a.ts": (
            "import Shelf, * as ns from './lib';\n"
            "import { Box, Cap, Rack } from './barrel';\nimport { Far } from './far';\n"
            "class Own extends Shelf { run() { this.size; super.last; } }\n"
            "function f(a: Box, b: Cap, c: Rack, d: Far) {\n"
            "  a.size; b.size; c.last; d.size; new Own(); const e = new Own();\n"
            "  e.size = 1; Shelf.top; Rack.top; Own.top;\n}\n"
        ),
    },
    # A function without a name is read where it is written; one with a name
    # is a caller itself.
    "an_unnamed_function": _in_one_file(
        "function f(k) {\n  let a = new Box(), b = new Box();\n"
        "  k(() => { a.size; b.size; a = k; });\n  b = k;\n"
        "  k(function (a: Lid) { a.size; });\n  (() => { const a = new Lid(); a.size; })();\n"
        "  const g = () => { a.last; };\n  k(function h() { a.last; });\n"
        "  class In { m() { a.last; } }\n}\n"
    ),
    "a_module": {
        "a.ts": _CLASSES + "const a = new Box();\na.size;\nexport const b = a.last;\n"
        "class Own { held = a.size; static on = new Lid().size + a.last; }\n"
        "const Lid2 = class { get size() { return 1; } };\nLid2.size;\n"
        "for (const c of [new Lid()]) c.size;\n"
    },
    "a_component": {
        "Card.vue": (
            '<template><p>a.size</p></template>\n<script setup lang="ts">\n'
            f"{_CLASSES}function f() {{ const a = new Box(); a.size; }}\n</script>\n"
        ),
        "Page.svelte": (
            f"<script>\n{_CLASSES}function f() {{ const b = new Lid(); b.size; }}\n"
            "</script>\n<p/>\n"
        ),
    },
    "a_file_of_no_plain_text": {
        "bom.js": b"\xef\xbb\xbf"
        + f"{_CLASSES}function f() {{ const a = new Box(); a.size; }}\n".encode(),
        "latin.js": (
            f"{_CLASSES}function f() {{ const \u00e9 = new Box(); \u00e9.size; }}\n"
        ).encode("latin-1"),
        "wide.js": (
            f"{_CLASSES}function f() {{ const a = new Lid(); a.size; }}\n"
        ).encode("utf-16"),
        "lines.js": f"{_CLASSES}function f() {{\n  const a = new Box();\n  a.size;\n}}\n".replace(
            "\n", "\r\n"
        ).encode(),
    },
}

# The source alone tells nothing of what `k()` hands back; the compiler does.
TOLD = Compiled(
    {"a.ts": f"{_CLASSES}function f(k) {{\n  const a = k();\n  a.last;\n}}\n"},
    lambda: SemanticFacts(
        checked_files=frozenset({"a.ts"}),
        expression_types={("a.ts", 9, 12): _declared(_Point("a.ts", 2, 0))},
    ),
)

NO_ACCESSOR = {"a.js": "class Box { size() {} }\nfunction f() { new Box().size; }\n"}
