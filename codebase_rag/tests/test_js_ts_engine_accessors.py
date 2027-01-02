"""The getters and setters a JS/TS caller runs on the Rust engine against
Python's call pass.

docs/reports/PHASE4_JSTS.md, step 7, part 2: `box.size` is no call, but runs
the getter `size` of `Box`, so the call pass references the accessors each
member access of a caller runs (`CallProcessor._ingest_js_ts_getter_reads`),
by the class its receiver is of where it is read. The engine answers the same
of its own index and trees (`js_ts_engine.js_ts_accessor_uses`).

As `test_js_ts_engine_types.py` does for the variables' types, these tests
record what Python referenced for every caller of every JS/TS file, then ask
the engine for the same callers and hold its answers to Python's: the same
accesses in the same order, each with the same accessors. They do so on
corners of each rule (`CORNERS`, each with some of the answers written out,
so a corner both sides lost fails), on every JS/TS source the JS/TS tests
write, whole and damaged, and on generated files of nested functions that
read and write members of a small library's classes
(`js_ts_accessors_corpus.py`).
"""

from __future__ import annotations

import random
import re
from collections.abc import Mapping
from pathlib import Path
from typing import NamedTuple

import pytest
from tree_sitter import Node

from codebase_rag import constants as cs
from codebase_rag import engine_frame, js_ts_engine
from codebase_rag import exceptions as ex
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.models import LanguageSpec
from codebase_rag.parsers.call_processor import CallProcessor
from codebase_rag.parsers.frontends.protocol import SemanticFacts
from codebase_rag.tests.js_ts_accessors_corpus import (
    ACCESSORS_LIBRARY,
    generated_accessor_sources,
)
from codebase_rag.tests.js_ts_calls_harness import (
    PROJECT,
    Compiled,
    Indexed,
    Recorder,
    damaged,
    written_repo,
)
from codebase_rag.tests.js_ts_engine_corpus import written_snippets
from codebase_rag.tests.test_js_ts_engine_compiler_links import (
    _answering,
    _declared,
    _Point,
)
from codebase_rag.types_defs import JsTsAccessorCaller, JsTsAccessorUse

_SHOWN = 10
_SEEDS = (4201, 4202, 4203)
_GENERATED = 90
_DAMAGED = 260


class Corner(NamedTuple):
    """Files, and all the accessors some callers of theirs run, in order: by
    the caller's name after the project's, each access as its source writes
    it, a colon and the name of the accessor it runs."""

    files: Mapping[str, str | bytes]
    uses: Mapping[str, tuple[str, ...]]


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


def _corner(source: str, uses: tuple[str, ...], caller: str = "a.f") -> Corner:
    """A corner of one file and one caller, `f` where not said."""
    return Corner({"a.ts": _CLASSES + source}, {caller: uses})


CORNERS: dict[str, Corner] = {
    # What a declaration gives a variable: a construction's class, else its
    # annotation's, else that of the variable it copies.
    "a_receiver": _corner(
        "function f(a: Box, b: Lid | null, { c }: { c: Box }, d) {\n"
        "  const e = new Box(), g: Lid = d(), h = e, i: Box = new Lid(), { j } = e;\n"
        "  a.size; b.size; c.size; d.size; e.size; g.size; h.size; i.size; j.size;\n"
        "  (d as Lid).size; (e!).last; (h satisfies Box).last; e['size']; e?.last;\n"
        "  new Lid().size; e.lid().size; e.seal; e.lid;\n}\n",
        (
            "a.size: a.Box.size",
            "b.size: a.Lid.size",
            "e.size: a.Box.size",
            "g.size: a.Lid.size",
            "h.size: a.Box.size",
            "i.size: a.Lid.size",
            "(d as Lid).size: a.Lid.size",
            "(e!).last: a.Box.last",
            "(h satisfies Box).last: a.Box.last",
            "e?.last: a.Box.last",
        ),
    ),
    "a_read_and_a_write": _corner(
        "function f(a: Box, b: Lid, k) {\n"
        "  a.size = 1; b.last = a.last; (a.size) += 1; a.size++; --a.size;\n"
        "  [a.size, b.last] = k; ({ x: a.size, y: b.last = b.size } = k);\n"
        "  [...a.size] = k; (a!.size as any) = 1; delete a.size; delete b.last;\n"
        "  for (b.last of k) { k(b!.last); }\n"
        "  b.size.other = 1; k[b.size] = 1;\n}\n",
        (
            "a.size: a.Box.size@4",
            "b.last: a.Lid.last",
            "a.last: a.Box.last",
            "a.size: a.Box.size",
            "a.size: a.Box.size@4",
            "a.size: a.Box.size",
            "a.size: a.Box.size@4",
            "a.size: a.Box.size",
            "a.size: a.Box.size@4",
            "a.size: a.Box.size@4",
            "b.last: a.Lid.last",
            "a.size: a.Box.size@4",
            "b.last: a.Lid.last",
            "b.size: a.Lid.size",
            "a.size: a.Box.size@4",
            "a!.size: a.Box.size@4",
            "a.size: a.Box.size",
            "b.last: a.Lid.last",
            "b.size: a.Lid.size",
            "b.size: a.Lid.size",
        ),
    ),
    # An accessor stands on the class or on its instances, its own or the
    # nearest inherited.
    "a_side": Corner(
        {
            "a.ts": _SIDES + "function f(a: Low, b: Mid) {\n"
            "  a.size; a.size = 1; a.last; a.first; b.size; b.last = 1;\n"
            "  Low.size; Mid.first; Low.top; Low.last; const Mid = a; Mid.first;\n}\n"
        },
        {
            "a.f": (
                "a.size: a.Low.size@6",
                "a.last: a.High.last",
                "a.first: a.Mid.first",
                "b.size: a.Mid.size",
                "b.last: a.High.last@2",
                "Low.size: a.Low.size",
                "Mid.first: a.High.first",
                "Low.top: a.High.top",
                "Mid.first: a.Mid.first",
            )
        },
    ),
    "a_this": Corner(
        {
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
        {
            "a": ("this.top: a.High.top",),
            "a.Own": ("this.size: a.Own.size",),
            "a.Own.run": (
                "this.size: a.Own.size",
                "super.size: a.Mid.size",
                "super.last: a.High.last@2",
                "(this as Mid).last: a.High.last",
                "this.last: a.High.last",
            ),
            "a.Own.go": (
                "this.top: a.High.top",
                "super.top: a.High.top",
            ),
            "a.Own.size": ("super.size: a.Mid.size",),
            "a.Own.top": ("this.last: a.High.last",),
            "a.f": (),
        },
    ),
    "a_block": _corner(
        "function f(k, a: Box) {\n"
        "  { const a = new Lid(); a.size; { a.size; } }\n  a.size;\n"
        "  let b = new Box();\n  { b.size; b = new Lid(); }\n  b.size;\n"
        "  { let b; { b = new Box(); } b.size; }\n  b.size;\n"
        "  { var c = new Lid(); }\n  c.size;\n"
        "  { function a() {} a.size; } { class a {} a.size; }\n"
        "  let d = new Lid(); d = k; d.size; d = b; d.size; [d] = k; d.size;\n"
        "  try { k(); } catch (b) { b.size; }\n  b.size;\n}\n",
        (
            "a.size: a.Lid.size",
            "a.size: a.Lid.size",
            "a.size: a.Box.size",
            "b.size: a.Box.size",
            "b.size: a.Lid.size",
            "b.size: a.Box.size",
            "b.size: a.Lid.size",
            "c.size: a.Lid.size",
            "d.size: a.Lid.size",
            "b.size: a.Lid.size",
        ),
    ),
    "a_write_that_may_be_skipped": _corner(
        "function f(k) {\n"
        "  let a = new Box();\n  if (k) { a = new Lid(); a.size; } else a.size;\n  a.size;\n"
        "  let b = new Box();\n  k && (b = new Lid(), b.size);\n  b.size;\n"
        "  let c = new Box();\n  k ? (c = new Lid()) : c.size;\n  c.size;\n"
        "  let d = new Box();\n  while (d.size) { d.size; d = new Lid(); d.size; }\n  d.size;\n"
        "  let e = new Box();\n  k(() => { e.size; });\n  e.size;\n  e = new Lid();\n  e.size;\n"
        "  let g = new Box();\n  switch (g.size) { case 1: g = new Lid(); g.size; }\n  g.size;\n"
        "  let h = new Box();\n  try { h.size; h = new Lid(); } finally { k(); }\n  h.size;\n"
        "  if (h = new Box()) { h.size; }\n}\n",
        (
            "a.size: a.Lid.size",
            "a.size: a.Box.size",
            "b.size: a.Lid.size",
            "c.size: a.Box.size",
            "d.size: a.Lid.size",
            "e.size: a.Box.size",
            "e.size: a.Lid.size",
            "g.size: a.Box.size",
            "g.size: a.Lid.size",
            "h.size: a.Box.size",
            "h.size: a.Box.size",
        ),
    ),
    "a_var_in_a_block": _corner(
        "function f(k) {\n"
        "  var a = new Box(); { var a; a = new Lid(); a.size; } a.size;\n"
        "  let b = new Box(); { let b; b = new Lid(); b.size; } b.size;\n"
        "  var c = new Box(); { { var c; c = new Lid(); } c.size; } c.size;\n"
        "  { var d; d = new Lid(); } d.size;\n"
        "  { { var e; } e = new Box(); } e.size;\n}\n",
        (
            "a.size: a.Lid.size",
            "a.size: a.Lid.size",
            "b.size: a.Lid.size",
            "b.size: a.Box.size",
            "c.size: a.Lid.size",
            "c.size: a.Lid.size",
            "d.size: a.Lid.size",
            "e.size: a.Box.size",
        ),
    ),
    # A part that may not run takes away what it writes, but not where the
    # name written is one it declares itself.
    "a_write_of_a_name_declared_there": _corner(
        "function f(a: Box, b: Box, c: Box, d: Box, e: Box, g: Box, h: Box, i: Box, k) {\n"
        "  if (k) { for (let a = k; k; ) { a = k; } } a.size;\n"
        "  if (k) { for (let b of k) { b = k; } } b.size;\n"
        "  if (k) { { let c; c = k; } } c.size;\n"
        "  if (k) { try { k(); } catch (d) { d = k; } } d.size;\n"
        "  if (k) { for (e = k; k; ) {} } e.size;\n"
        "  if (k) { for (g of k) {} } g.size;\n"
        "  if (k) { h++; } h.size;\n"
        "  if (k) { for (var i = k; k; ) {} } i.size;\n}\n",
        (
            "a.size: a.Box.size",
            "b.size: a.Box.size",
            "c.size: a.Box.size",
            "d.size: a.Box.size",
        ),
    ),
    "a_loop": Corner(
        {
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
        {
            "a.f": (
                "a.size: lib.Box.size",
                "a.size: lib.Lid.size",
                "a.last: lib.Box.last",
                "a.size: lib.Box.size",
                "b.size: lib.Lid.size",
                "b.size: lib.Lid.size",
                "d.size: lib.Box.size",
                "d.last: lib.Box.last",
            )
        },
    ),
    "a_loop_over_what_a_hidden_name_makes": _corner(
        "function f(k) {\n"
        "  { const Box = k; const a = () => [new Box()]; for (const x of a()) x.size; }\n"
        "  { var Lid = k; const a = () => [new Lid()]; for (const x of a()) x.size; }\n"
        "  for (const Box of k) { const a = () => [new Box()]; for (const x of a()) x.size; }\n"
        "  for (let Box = k; k; ) { const a = () => [new Box()]; for (const x of a()) x.size; }\n"
        "  try { k(); } catch (Box) { const a = () => [new Box()]; for (const x of a()) x.size; }\n"
        "  const b = (Box) => [new Box()]; for (const x of b()) x.size;\n"
        "  const c = () => [new Box()]; for (const x of c()) x.size;\n}\n",
        ("x.size: a.Box.size",),
    ),
    "a_loop_over_a_function_written_again": _corner(
        "function one(): Box[] { return []; }\nfunction two(): Box[] { return []; }\n"
        "function three(): Lid[] { return []; }\nfunction four(): Lid[] { return []; }\n"
        "namespace N { one = k; function g() { two = k; } }\n"
        "abstract class A { held = (three = k); }\nclass B { held = (four = k); }\n"
        "function f() {\n"
        "  for (const a of one()) a.size;\n  for (const b of two()) b.size;\n"
        "  for (const c of three()) c.size;\n  for (const d of four()) d.size;\n}\n",
        ("b.size: a.Box.size", "d.size: a.Lid.size"),
    ),
    # A variable captured from around a caller holds what the whole of its
    # scope leaves it, one written again nothing.
    "a_captured_name": _corner(
        "const shared = new Lid();\nlet again = new Box();\nagain = new Lid();\n"
        "function g(a: Box, k) {\n"
        "  const b = new Lid();\n  let c = new Box();\n  c.size;\n  k = c;\n"
        "  if (k) { c = new Lid(); }\n"
        "  function f(b) {\n"
        "    shared.size; again.size; a.size; b.size; c.size; d.size;\n"
        "    return () => { d.last; };\n  }\n"
        "  const d = new Box();\n"
        "  for (const e of [new Lid()]) { k(function named() { e.size; }); }\n}\n",
        (
            "shared.size: a.Lid.size",
            "a.size: a.Box.size",
            "d.size: a.Box.size",
            "d.last: a.Box.last",
        ),
        caller="a.g.f",
    ),
    "a_hidden_name": _corner(
        "function f<Lid>(a: Lid, k) {\n"
        "  { interface Box { size: number } const b: Box = k; b.size; }\n"
        "  { class Box {} const c = new Box(); c.size; Box.size; }\n"
        "  { const Box = k; const d = new Box(); d.size; (k as Box).size; }\n"
        "  a.size; (k as Lid).size; (k as Box).size;\n"
        "  k(<Box,>(e: Box) => e.size);\n}\n",
        (
            "(k as Box).size: a.Box.size",
            "(k as Box).size: a.Box.size",
        ),
    ),
    # A union is one class where all the rest of it says there may be none.
    "a_union": _corner(
        "class None {}\nfunction f(k) {\n"
        "  const a: Lid | None = k; a.size; (k as Lid | None).size;\n"
        "  const b: Lid | Box = k; b.size; (k as Lid | Box | None).size;\n"
        "  const c: Lid | null | undefined = k; c.size; (k as null | Box).size;\n}\n",
        ("a.size: a.Lid.size", "(k as Lid | None).size: a.Lid.size"),
    ),
    "another_file": Corner(
        {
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
        {
            "a.f": (
                "a.size: lib.Box.size",
                "b.size: lib.Lid.size",
                "c.last: lib.Box.last",
                "e.size: lib.Box.size@4",
                "Shelf.top: lib.Shelf.top",
                "Rack.top: lib.Shelf.top",
                "Own.top: lib.Shelf.top",
            ),
            "a.Own.run": (
                "this.size: lib.Box.size",
                "super.last: lib.Box.last",
            ),
        },
    ),
    # A function without a name is read where it is written; one with a name
    # is a caller itself.
    "an_unnamed_function": _corner(
        "function f(k) {\n  let a = new Box(), b = new Box();\n"
        "  k(() => { a.size; b.size; a = k; });\n  b = k;\n"
        "  k(function (a: Lid) { a.size; });\n  (() => { const a = new Lid(); a.size; })();\n"
        "  const g = () => { a.last; };\n  k(function h() { a.last; });\n"
        "  class In { m() { a.last; } }\n}\n",
        (
            "a.size: a.Lid.size",
            "a.size: a.Lid.size",
        ),
    ),
    "a_module": Corner(
        {
            "a.ts": _CLASSES
            + "const a = new Box();\na.size;\nexport const b = a.last;\n"
            "class Own { held = a.size; static on = new Lid().size + a.last; }\n"
            "const Lid2 = class { get size() { return 1; } };\nLid2.size;\n"
            "for (const c of [new Lid()]) c.size;\n"
        },
        {
            "a": (
                "a.last: a.Box.last",
                "a.size: a.Box.size",
                "a.last: a.Box.last",
                "c.size: a.Lid.size",
            ),
            "a.Own": ("a.size: a.Box.size",),
        },
    ),
    "a_component": Corner(
        {
            "Card.vue": (
                '<template><p>a.size</p></template>\n<script setup lang="ts">\n'
                f"{_CLASSES}function f() {{ const a = new Box(); a.size; }}\n</script>\n"
            ),
            "Page.svelte": (
                f"<script>\n{_CLASSES}function f() {{ const b = new Lid(); b.size; }}\n"
                "</script>\n<p/>\n"
            ),
        },
        {
            "Card.vue.f": ("a.size: Card.vue.Box.size",),
            "Page.svelte.f": ("b.size: Page.svelte.Lid.size",),
        },
    ),
    "a_file_of_no_plain_text": Corner(
        {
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
        {"bom.f": ("a.size: bom.Box.size",), "lines.f": ("a.size: lines.Box.size",)},
    ),
}


class _Recorder(Recorder):
    """The accessors a run's call pass referenced for each JS/TS caller, by
    module."""

    def __init__(self, updater: GraphUpdater) -> None:
        super().__init__(updater)
        self.callers: dict[str, list[JsTsAccessorCaller]] = {}
        self.answers: dict[str, list[list[JsTsAccessorUse]]] = {}

    def patch(self, patch: pytest.MonkeyPatch) -> None:
        super().patch(patch)
        read = CallProcessor._ingest_js_ts_getter_reads
        emit = CallProcessor._emit_js_ts_accessor_targets
        reading: list[list[JsTsAccessorUse]] = []

        def recorded(
            processor: CallProcessor,
            caller_node: Node,
            caller_spec: tuple[str, str, str],
            module_qn: str,
            local_var_types: dict[str, str] | None,
            class_context: str | None,
            lang_config: LanguageSpec,
            *,
            include_root: bool = False,
        ) -> None:
            reading.append([])
            read(
                processor,
                caller_node,
                caller_spec,
                module_qn,
                local_var_types,
                class_context,
                lang_config,
                include_root=include_root,
            )
            found = reading.pop()
            if processor is not self.updater.factory.call_processor:
                return
            caller = JsTsAccessorCaller(
                caller_node.start_byte,
                caller_node.end_byte,
                caller_node.type,
                caller_spec[2],
                class_context,
                include_root,
                local_var_types is not None,
            )
            self.callers.setdefault(module_qn, []).append(caller)
            self.answers.setdefault(module_qn, []).append(found)

        def emitted(
            processor: CallProcessor,
            caller_spec: tuple[str, str, str],
            caller_qn: str | None,
            label: str,
            targets: list[str],
        ) -> None:
            site = processor._site_node
            assert site is not None
            reading[-1].extend(
                JsTsAccessorUse(
                    site.start_byte,
                    site.end_byte,
                    str(label),
                    target,
                    len(targets) > 1,
                )
                for target in targets
                if target != caller_qn
            )
            emit(processor, caller_spec, caller_qn, label, targets)

        patch.setattr(CallProcessor, "_ingest_js_ts_getter_reads", recorded)
        patch.setattr(CallProcessor, "_emit_js_ts_accessor_targets", emitted)


class Read(Indexed[_Recorder]):
    """An indexed repository with the accessors each JS/TS caller runs,
    Python's and the engine's."""

    def __init__(self, repo: Path, scratch: Path) -> None:
        super().__init__(repo, scratch, _Recorder)

    def engine(self) -> dict[str, list[list[JsTsAccessorUse] | None]]:
        return js_ts_engine.js_ts_accessor_uses(
            self.linked, self.python.callers, self.python.expression_types
        )

    def of(self, caller: str) -> tuple[str, ...]:
        """What the accesses of the callers of a name after the project's run,
        as `Corner.uses` writes them."""
        caller_qn = f"{PROJECT}.{caller}"
        source = self.source(caller_qn)
        return tuple(
            f"{source[use.start : use.end].decode()}: "
            f"{use.qualified_name.removeprefix(f'{PROJECT}.')}"
            for module_qn, callers in self.python.callers.items()
            for asked, uses in zip(callers, self.python.answers[module_qn], strict=True)
            if asked.qualified_name == caller_qn
            for use in uses
        )


class Size(NamedTuple):
    """How many callers were compared, how many run an accessor, and how many
    accessors they run."""

    callers: int
    running: int
    uses: int


def _assert_same(read: Read) -> Size:
    engine = read.engine()
    differences: list[str] = []
    running = total = 0
    for module_qn, callers in read.python.callers.items():
        for caller, python, found in zip(
            callers, read.python.answers[module_qn], engine[module_qn], strict=True
        ):
            running += bool(python)
            total += len(python)
            if found != python:
                differences.append(
                    f"{read.paths.get(module_qn)} {caller}\n  - {python!r}\n  + {found!r}"
                )
    assert not differences, (
        f"{len(differences)} callers run other accessors, Python's as - and the "
        f"engine's as +; the first {_SHOWN}:\n" + "\n".join(differences[:_SHOWN])
    )
    return Size(sum(map(len, read.python.callers.values())), running, total)


class TestTheAccessorsArePythons:
    @pytest.mark.parametrize("corner", sorted(CORNERS))
    def test_on_each_corner(self, corner: str, tmp_path: Path) -> None:
        files, uses = CORNERS[corner]
        read = Read(written_repo(tmp_path / "repo", files), tmp_path)

        assert {caller: read.of(caller) for caller in uses} == uses
        assert _assert_same(read).uses

    def test_on_every_js_ts_source_the_tests_write(self, tmp_path: Path) -> None:
        files = {
            f"s{index:04d}/s{extension}": text
            for index, (extension, text) in enumerate(written_snippets())
        }

        size = _assert_same(Read(written_repo(tmp_path / "repo", files), tmp_path))
        # The corpus must not shrink unnoticed: it held 6,312 callers when this
        # was written, 49 of them running 85 accessors.
        assert size.callers > 5300
        assert size.running > 34
        assert size.uses > 55

    @pytest.mark.parametrize("seed", _SEEDS)
    def test_on_generated_functions(self, seed: int, tmp_path: Path) -> None:
        sources = generated_accessor_sources(random.Random(seed), _GENERATED)
        files = {
            f"g{index:04d}{extension}": text
            for index, (extension, text) in enumerate(sources)
        }

        size = _assert_same(
            Read(written_repo(tmp_path / "repo", ACCESSORS_LIBRARY | files), tmp_path)
        )
        # 808 callers or more for each seed, 202 of them running 315 accessors.
        assert size.callers > 700
        assert size.running > 175
        assert size.uses > 270

    def test_on_damaged_sources(self, tmp_path: Path) -> None:
        rng = random.Random(_SEEDS[0])
        sources = rng.sample(written_snippets(), _DAMAGED)
        sources += generated_accessor_sources(rng, _DAMAGED // 4)
        files = {
            f"d{index:04d}{extension}": damaged(rng, text)
            for index, (extension, text) in enumerate(sources)
        }

        size = _assert_same(
            Read(written_repo(tmp_path / "repo", ACCESSORS_LIBRARY | files), tmp_path)
        )
        # 148 callers run 217 accessors. Which files are drawn, and so how
        # many, changes with every source a test adds.
        assert size.running > 100
        assert size.uses > 150


@pytest.fixture(scope="module")
def generated(tmp_path_factory: pytest.TempPathFactory) -> Read:
    """One generated repository, for the tests that ask the engine again."""
    root = tmp_path_factory.mktemp("read")
    sources = generated_accessor_sources(random.Random(_SEEDS[0]), 40)
    files = {
        f"g{index:04d}{extension}": text
        for index, (extension, text) in enumerate(sources)
    }
    return Read(written_repo(root / "repo", ACCESSORS_LIBRARY | files), root)


# The source alone tells nothing of what `k()` hands back; the compiler does.
TOLD = Compiled(
    {"a.ts": f"{_CLASSES}function f(k) {{\n  const a = k();\n  a.last;\n}}\n"},
    lambda: SemanticFacts(
        checked_files=frozenset({"a.ts"}),
        expression_types={("a.ts", 9, 12): _declared(_Point("a.ts", 2, 0))},
    ),
)
NO_ACCESSOR = {"a.js": "class Box { size() {} }\nfunction f() { new Box().size; }\n"}


class TestTheEngineIsAsked:
    def test_on_one_thread_two_and_every_core(self, generated: Read) -> None:
        def on(threads: int) -> dict[str, list[list[JsTsAccessorUse] | None]]:
            made = engine_frame.new_engine(threads)
            assert made is not None, "the extension lacks the engine; rebuild it"
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(engine_frame, "engine", lambda: made)
                return generated.engine()

        one = on(1)

        assert one == generated.engine()
        assert on(2) == one

    def test_a_caller_its_file_does_not_hold_has_no_answer(
        self, generated: Read
    ) -> None:
        module_qn, callers = next(
            (module_qn, callers)
            for module_qn, callers in generated.python.callers.items()
            if any(generated.python.answers[module_qn])
        )
        beside = callers[0]._replace(end=callers[0].end + 1)

        found = js_ts_engine.js_ts_accessor_uses(
            generated.linked,
            {module_qn: [beside, *callers], f"{PROJECT}.gone": [callers[0]]},
        )

        assert found[module_qn] == [None, *generated.python.answers[module_qn]]
        assert found[f"{PROJECT}.gone"] == [None]

    def test_a_file_gone_since_the_fold_has_no_answer(self, tmp_path: Path) -> None:
        files = {"a.js": f"{_CLASSES}function f() {{}}\n"}
        read = Read(written_repo(tmp_path / "repo", files), tmp_path)
        assert read.engine()[f"{PROJECT}.a"]
        read.linked = read.linked_to_the_disk()
        assert read.engine()[f"{PROJECT}.a"][0] is not None
        (read.repo / "a.js").unlink()

        assert not any(answer is not None for answer in read.engine()[f"{PROJECT}.a"])

    def test_the_compilers_class_of_an_expression_types_a_variable(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        files, facts = TOLD
        _answering(monkeypatch, facts())

        read = Read(written_repo(tmp_path / "repo", files), tmp_path)

        assert read.of("a.f") == ("a.last: a.Box.last",)
        assert _assert_same(read).uses == 1
        read.python.expression_types.clear()
        assert not any(read.engine()[f"{PROJECT}.a"])

    def test_a_project_without_an_accessor_has_none_to_run(
        self, tmp_path: Path
    ) -> None:
        read = Read(written_repo(tmp_path / "repo", NO_ACCESSOR), tmp_path)
        end = len(NO_ACCESSOR["a.js"].encode())
        whole = JsTsAccessorCaller(0, end, cs.TS_PROGRAM, f"{PROJECT}.a")

        found = js_ts_engine.js_ts_accessor_uses(read.linked, {f"{PROJECT}.a": [whole]})

        assert not read.python.callers
        assert found == {f"{PROJECT}.a": [[]]}

    def test_an_extension_without_it_is_named(
        self, generated: Read, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(engine_frame, "engine", object)

        with pytest.raises(RuntimeError, match=re.escape(ex.JS_TS_ENGINE_MISSING)):
            js_ts_engine.js_ts_accessor_uses(generated.linked, {})
