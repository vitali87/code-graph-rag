"""The repositories of single rules by which JavaScript's and TypeScript's calls
type a receiver, one for each corner: a declaration's class, a narrowing, a
write that may be skipped, a class a nearer name hides.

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

_CLASSES = "class Lid { seal() {} }\nclass Box { lid() { return new Lid(); } }\n"
_FACTORIES = """\
export class Lid {}
export class Box {
  static it: Box;
  self() { return this; }
  static create(): Box { return new Box(); }
  static cached() { if (!Box.it) { Box.it = new Box(); } return Box.it; }
  static make() { const made = new Box(); return made; }
  either(k: number) { if (k) { return new Lid(); } return new Box(); }
  static called() { return (() => { return new Lid(); })(); }
}
export default class Shelf {}
export function boxed(): Box { return new Box(); }
export const lidded = () => new Lid();
"""


def _in_one_file(source: str, name: str = "a.ts") -> Mapping[str, str | bytes]:
    return {name: _CLASSES + source}


CORNERS: dict[str, Mapping[str, str | bytes]] = {
    # A declared interface types a parameter; a declared class only a variable.
    "an_annotation": _in_one_file(
        "interface Opener { open(): Lid }\n"
        "function f(a: Opener, b: Opener | null, c: Lid) {\n"
        "  let g: Lid; const h: Array<Box> = [], i: Map<string, Lid> = new Map();\n"
        "  a.x(); b.x(); c.x(); g.x(); i.x();\n"
        "  for (const j of h) j.x();\n}\n"
    ),
    # A call of a plain name is held as that name, whose callable the call
    # pass follows; of a class's static method, as the class it hands back.
    "a_factory_of_another_file": {
        "lib.ts": _FACTORIES,
        "a.ts": (
            "import Shelf, { Box, boxed, lidded, Lid } from './lib';\n"
            "function f(k: number) {\n"
            "  const a = boxed(), b = lidded(), c = new Shelf();\n"
            "  const d = Box.create(), e = Box.cached(), g = Box.make();\n"
            "  a.x(); b.x(); c.x(); d.x(); e.x(); g.x();\n"
            "  let h = new Lid();\n  h = boxed();\n  h.x();\n"
            "  let i = new Lid();\n  const j = new Box();\n  i = j.self();\n  i.x();\n"
            "  i = j.either(k);\n  i.y();\n  const l = Box.called();\n  l.x();\n}\n"
        ),
    },
    "a_name_bound_through_other_modules": {
        "lib.ts": _FACTORIES,
        "barrel.ts": (
            "export * from './lib';\nexport { boxed as made } from './lib';\n"
            "export { default as Rack } from './lib';\n"
        ),
        "common.js": "class Tin {}\nmodule.exports = { Tin };\n",
        "a.ts": (
            "import { Box as Crate, made, Rack } from './barrel';\n"
            "import * as ns from './lib';\n"
            "const { Tin } = require('./common');\n"
            "function f() {\n"
            "  const a = new Crate(), b = new Rack(), c = new ns.Box();\n"
            "  const d = new Tin(), e = made();\n"
            "  a.x(); b.x(); c.x(); d.x(); e.x();\n}\n"
        ),
    },
    "a_block": _in_one_file(
        "function f(k) {\n"
        "  switch (k) {\n"
        "    case 1: { const a = new Box(); a.one(); break; }\n"
        "    case 2: { const a = new Lid(); a.two(); }\n  }\n"
        "  if (k) { var b = new Box(); b.one(); }\n  b.two();\n"
        "  let c = new Box();\n  { let c = new Lid(); c.one(); }\n  c.two();\n"
        "  for (let d = new Box(); k; k--) { const d = new Lid(); d.one(); }\n}\n"
    ),
    "a_write_that_may_be_skipped": _in_one_file(
        "function f(k: number) {\n"
        "  let a = new Box();\n  a.one();\n"
        "  if (k) { a = new Lid(); a.two(); }\n  a.three();\n"
        "  let b = new Box();\n  b = new Lid();\n  b.one();\n"
        "  let c = new Box();\n  k && (c = new Lid());\n  c.one();\n"
        "  let d = new Box();\n"
        "  switch (k) { case 1: d = new Lid(); d.one(); break; case 2: d.two(); }\n"
        "  let e = new Box();\n"
        "  try { e = new Lid(); } catch { e = new Box(); }\n  e.one();\n"
        "  let g = new Box();\n  while (k) { g.one(); g = new Lid(); g.two(); }\n"
        "  let h = new Box();\n  h = unknown();\n  h.one();\n}\n"
    ),
    "a_loop": _in_one_file(
        "function f(held) {\n"
        "  const boxes = [new Box()], lids = new Set([new Lid()]);\n"
        "  for (const a of boxes) { a.one(); }\n"
        "  for (const a of lids) { a.two(); }\n"
        "  for (const [b] of boxes) { b.one(); }\n"
        "  for (const c in boxes) { c.one(); }\n"
        "  for (const d of held) { d.one(); }\n"
        "  for (const e of [new Lid()]) { e.one(); }\n}\n"
    ),
    "a_test_that_narrows": _in_one_file(
        "function f(a, b, c, d, e) {\n"
        "  if (a instanceof Box) { a.one(); } else { a.two(); }\n  a.three();\n"
        "  if (!(b instanceof Box)) { b.one(); return; }\n  b.two();\n"
        "  c instanceof Lid && c.one();\n"
        "  const g = d instanceof Lid ? d.one() : d.two();\n"
        "  if (e instanceof Box) { e = new Lid(); e.one(); }\n}\n"
    ),
    "a_name_read_from_around": {
        "a.js": _CLASSES
        + (
            "function outer(k) {\n"
            "  const a = new Box(), b = new Box(), c = new Lid();\n"
            "  let d = new Box();\n  d = new Lid();\n"
            "  if (k) { const e = new Box(); }\n"
            "  function inner(b) {\n"
            "    a.x(); b.x(); d.x(); e.x();\n"
            "    return () => { c.x(); };\n  }\n"
            "  class Tin { static { var a = k; } m() { a.z(); c.z(); } }\n}\n"
        )
    },
    "a_destructured_or_caught_name": _in_one_file(
        "function f(k) {\n"
        "  let a = new Box();\n  a = new Lid();\n"
        "  { const { a } = k; a.one(); }\n"
        "  { const [a] = k; a.two(); }\n"
        "  try { k(); } catch (a) { a.three(); }\n  a.four();\n}\n"
    ),
    "a_callable_a_variable_holds": _in_one_file(
        "function f(k) {\n"
        "  const make = () => new Box();\n  const a = make();\n  a.one();\n"
        "  let other = function () { return new Box(); };\n  let b;\n  b = other();\n"
        "  b.one();\n  other = () => new Lid();\n  b = other();\n  b.two();\n"
        "  function made() { return new Lid(); }\n  let c;\n  c = made();\n"
        "  c.one();\n  c = k();\n  c.two();\n}\n",
        "a.js",
    ),
    "a_class_two_files_hold": {
        "foo.ts": "export class bar { baz() { return new bar(); } }\n",
        "foo/bar.ts": (
            "export class baz { m() { return this; } }\n"
            "export function f() {\n  let a = new baz();\n  a.x();\n"
            "}\n"
        ),
    },
    "a_file_of_no_plain_text": {
        "bom.js": b"\xef\xbb\xbf"
        + (_CLASSES + "function f() { const a = new Box(); a.x(); }\n").encode(),
        "wide.js": (_CLASSES + "function f() { const a = new Lid(); a.x(); }\n").encode(
            "utf-16"
        ),
        "latin.js": (
            _CLASSES + "function f() { const \u00e9 = new Box(); /* \u00e9 */ }\n"
        ).encode("latin-1"),
        "lines.js": (_CLASSES + "function f() {\n  const a = new Box();\n  a.x();\n}\n")
        .replace("\n", "\r\n")
        .encode(),
    },
    "a_component": {
        "Card.vue": (
            '<template><p>a.x</p></template>\n<script setup lang="ts">\n'
            + _CLASSES
            + "function f() { const a = new Box(); a.lid(); }\n</script>\n"
        ),
        "Page.svelte": (
            "<script>\n"
            + _CLASSES
            + "function f() { const b = new Lid(); b.seal(); }\n</script>\n<p/>\n"
        ),
    },
    "an_import_of_no_file": {
        "lib.ts": "export { Gone } from './gone';\nexport class Lid {}\n",
        "a.ts": (
            "import { Gone, Lid } from './lib';\nimport { Far } from './far';\n"
            "function f() {\n  const a = new Gone(), b = new Far(), c = new Lid();\n"
            "  a.x(); b.x(); c.x();\n}\n"
        ),
    },
}

# The source alone tells nothing of what `k()` hands back; the compiler does.
TOLD = Compiled(
    {"a.ts": _CLASSES + "function f(k) {\n  const a = k();\n  a.x();\n}\n"},
    lambda: SemanticFacts(
        checked_files=frozenset({"a.ts"}),
        expression_types={("a.ts", 4, 12): _declared(_Point("a.ts", 1, 0))},
    ),
)
