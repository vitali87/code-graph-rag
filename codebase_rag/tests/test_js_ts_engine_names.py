"""What the name of a JS/TS call resolves to on the Rust engine against
Python's resolver.

docs/reports/PHASE4_JSTS.md, step 7, part 3a: `box.open()` is written by a
name, `box.open`, and `CallResolver.resolve_function_call` says which
definition it reaches: by the declarations around the call, the file's
imports, the class of the variable it is made on, what the calls before it
hand back, or the name alone; and how sure that is. The engine answers the
same of its own index and trees (`js_ts_engine.js_ts_resolved_names`).

As `test_js_ts_engine_accessors.py` does for the accessors, these tests
record what Python answered for every call of every JS/TS file, then ask the
engine for the same names in the same order and hold its answers to Python's:
the same definition, found the same way. They do so on corners of each rule
(`CORNERS`, each with some of the answers written out, so a corner both sides
lost fails), on every JS/TS source the JS/TS tests write, whole and damaged,
and on generated files that call the members of a small library in every way
(`js_ts_names_corpus.py`).
"""

from __future__ import annotations

import random
import re
from collections import Counter
from collections.abc import Mapping
from itertools import groupby
from pathlib import Path
from typing import NamedTuple

import pytest
from tree_sitter import Node

from codebase_rag import constants as cs
from codebase_rag import engine_frame, js_ts_engine
from codebase_rag import exceptions as ex
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parsers.call_processor import CallProcessor
from codebase_rag.parsers.call_resolver import (
    CallResolver,
    NameMatch,
    resolution_label,
)
from codebase_rag.parsers.frontends.protocol import SemanticFacts
from codebase_rag.tests.js_ts_calls_harness import (
    PROJECT,
    Compiled,
    Indexed,
    Recorder,
    damaged,
    written_repo,
)
from codebase_rag.tests.js_ts_engine_corpus import written_snippets
from codebase_rag.tests.js_ts_names_corpus import (
    NAMES_LIBRARY,
    generated_name_sources,
)
from codebase_rag.tests.test_js_ts_engine_compiler_links import (
    _answering,
    _declared,
    _Point,
)
from codebase_rag.types_defs import JsTsNameQuery, JsTsResolvedName

_SHOWN = 10
_SEEDS = (4301, 4302, 4303)
_GENERATED = 90
_DAMAGED = 260
_RESOLVED_BY = {
    cs.EdgeResolution.EXACT: "",
    cs.EdgeResolution.HEURISTIC: " ~",
    cs.HeuristicKind.MODULE_MEMBER: " ~module",
    cs.HeuristicKind.WILDCARD_IMPORT: " ~wildcard",
}


class Corner(NamedTuple):
    """Files, and what the names of the calls some callers of theirs make
    resolve to, in order: by the caller's name after the project's, each name
    as Python writes it, a colon and the definition it reaches or `-`, with a
    `~` and how it was guessed when it was (the number of definitions a pick
    was made among)."""

    files: Mapping[str, str | bytes]
    names: Mapping[str, tuple[str, ...]]


_KIT = """\
export class Lid { seal() { return this; } static make() { return new Lid(); } }
export class Box {
  open(): Lid { return new Lid(); }
  close() {}
  static create(): Box { return new Box(); }
  static open() { return 1; }
}
export function pack(): Box { return new Box(); }
export const tools = { wrap() {}, tape: () => {} };
export default class Shelf extends Box { stack() { return super.open(); } }
"""

CORNERS: dict[str, Corner] = {
    # A parameter hides a function of the file; a class lends its members to no
    # bare name; a function expression's own name is its body's alone.
    "a_bare_name": Corner(
        {
            "a.js": (
                "function go() {}\n"
                "function hidden() {}\n"
                "const run = () => {};\n"
                "function f(hidden, { deep }) {\n"
                "  function inner() {}\n"
                "  go(); run(); inner(); hidden(); deep(); gone();\n"
                "  [1].map(() => { function step() {} step(); });\n"
                "  [2].map(() => { const step = () => {}; step(); });\n"
                "  { function own() {} own(); }\n"
                "  own();\n"
                "}\n"
                "class Kit { go2() {} m() { go2(); go(); } }\n"
                "const g = function self() { [3].map(() => self()); go.self(); };\n"
                "self();\n"
            ),
        },
        {
            "a.f": (
                "go: a.go",
                "run: a.run",
                "inner: a.f.inner",
                "hidden: -",
                "deep: -",
                "gone: -",
                "[1].map: - ~",
                "step: a.f.step",
                "[2].map: - ~",
                "step: a.f.step@8",
                "own: a.f.own",
            ),
            "a.g": (
                "[3].map: - ~",
                "go.self: - ~",
            ),
            "a.Kit.m": (
                "go2: -",
                "go: a.go",
            ),
            "a": ("self: -",),
        },
    ),
    # The declaration around the call decides, not the file's or an import's.
    "a_name_bound_twice": Corner(
        {
            "a.ts": (
                "import { pack } from './kit';\n"
                "function go() {}\n"
                "function f(k) {\n"
                "  pack(); go();\n"
                "  k(() => { const pack = () => 1; pack(); });\n"
                "  k(() => { function go() {} go(); });\n"
                "  if (k) { var late = function () {}; }\n"
                "  late();\n"
                "}\n"
            ),
            "kit.ts": _KIT,
        },
        {
            "a.f": (
                "pack: kit.pack",
                "go: a.go",
                "k: -",
                "pack: a.f.pack",
                "k: -",
                "go: a.f.go",
                "late: a.f.late",
            ),
        },
    ),
    # The brace too many ends `f` before the call of what it binds.
    "a_scope_a_syntax_error_cuts": Corner(
        {
            "a.js": (
                "function f(k) {\n"
                "  const step = () => {};\n"
                "  if (k) { } }\n"
                "  step();\n"
                "}\n"
                "function g() { step(); }\n"
            ),
        },
        {
            "a": ("step: a.f.step ~",),
            "a.g": ("step: a.f.step ~",),
        },
    ),
    # `this` is an instance or the class, by the member the call is in; what one
    # side alone has, the other does not reach.
    "a_member_of_this": Corner(
        {
            "a.ts": (
                "class Base { up() {} static up() {} both() {} static low() {} }\n"
                "class Kit extends Base {\n"
                "  go() {} static go() {} static only() {} held = () => 1; get read() { return () => 1; }\n"
                "  m() { this.go(); this.up(); this.only(); this.low(); this.held(); this.read(); this.gone(); k(() => this.go()); }\n"
                "  static s() { this.go(); this.up(); this.only(); this.both(); this.low(); this.held(); }\n"
                "  n() { return function () { this.go(); }; }\n"
                "  static { this.go(); this.only(); }\n"
                "}\n"
                "class Low extends Kit { m2() { this.both(); this.only(); this.held(); super.up(); super.gone(); } constructor() { super(); this.up(); } }\n"
            ),
        },
        {
            "a.Kit.m": (
                "this.go: a.Kit.go",
                "this.up: a.Base.up",
                "this.only: -",
                "this.low: -",
                "this.held: a.Kit.held",
                "this.read: a.Kit.read",
                "this.gone: - ~",
                "k: -",
                "this.go: a.Kit.go",
            ),
            "a.Kit.s": (
                "this.go: a.Kit.go@3",
                "this.up: a.Base.up@1",
                "this.only: a.Kit.only",
                "this.both: -",
                "this.low: a.Base.low",
                "this.held: -",
            ),
            "a.Kit.n": ("this.go: a.Kit.go",),
            "a.Low.m2": (
                "this.both: a.Base.both",
                "this.only: -",
                "this.held: a.Kit.held",
                "super.up: a.Base.up",
                "super.gone: -",
            ),
            "a.Low.constructor": ("this.up: a.Base.up",),
        },
    ),
    # `this` of a function assigned to a prototype reaches its other members,
    # and those of the one it inherits from.
    "a_member_of_a_prototype": Corner(
        {
            "a.js": (
                "function Old() {}\n"
                "Old.prototype.go = function () { this.stop(); this.base(); this.gone(); };\n"
                "Old.prototype.stop = function () { k(() => this.go()); };\n"
                "function Root() {}\n"
                "Root.prototype.base = function () {};\n"
                "Old.prototype.__proto__ = Root.prototype;\n"
                "Object.setPrototypeOf(Old.prototype, Root.prototype);\n"
                "function Late() {}\n"
                "Late.prototype = { one() { this.two(); }, two: function () { this.one(); }, three: () => { this.one(); } };\n"
                "class Kit { up() {} }\n"
                "function Child() { Kit.call(this); }\n"
                "Child.prototype = Object.create(Kit.prototype);\n"
                "Child.prototype.go = function () { this.up(); };\n"
                "const util = { one() { this.two(); }, two() {} };\n"
            ),
        },
        {
            "a.Old.go": (
                "this.stop: a.Old.stop",
                "this.base: a.Root.base",
                "this.gone: - ~",
            ),
            "a.Old.stop": (
                "k: -",
                "this.go: a.Old.go",
            ),
            "a.Late.one": ("this.two: a.Late.two",),
            "a.Late.two": ("this.one: a.Late.one",),
            "a.Late.three": ("this.one: a.one",),
            "a.Child.go": ("this.up: a.Kit.up",),
            "a.one": ("this.two: a.two",),
        },
    ),
    # A literal is what its name is bound to, unless the name holds two of them
    # or a parameter hides it.
    "a_member_of_an_object": Corner(
        {
            "a.ts": (
                "import { tools } from './kit';\n"
                "import * as kit from './kit';\n"
                "import only from './only';\n"
                "const api = { run() {}, stop: () => {}, deep: { low() {} } };\n"
                "const frozen = Object.freeze({ run() {} });\n"
                "function f(k, frozen) {\n"
                "  api.run(); api.stop(); api.deep.low(); api.gone(); tools.wrap(); tools.tape(); kit.tools.wrap(); only.run();\n"
                "  frozen.run();\n"
                "  const near = { run() {} };\n"
                "  near.run();\n"
                "  k(() => { const api = { run() {} }; api.run(); near.run(); });\n"
                "  k((api) => { api.run(); });\n"
                "}\n"
                "function g(k) { let two = { run() {} }; two = { stop() {} }; two.run(); two.stop(); if (k) { const two = { run() {} }; two.run(); } }\n"
                "function h() { frozen.run(); }\n"
            ),
            "kit.ts": _KIT,
            "only.ts": ("export default { run() {} };\n"),
        },
        {
            "a.f": (
                "api.run: a.run",
                "api.stop: a.stop",
                "api.deep.low: - ~",
                "api.gone: - ~",
                "tools.wrap: kit.wrap",
                "tools.tape: kit.tape",
                "kit.tools.wrap: kit.wrap",
                "only.run: only.run",
                "frozen.run: - ~",
                "near.run: a.f.run",
                "k: -",
                "api.run: - ~",
                "near.run: a.f.run",
                "k: -",
                "api.run: - ~",
            ),
            "a.g": (
                "two.run: - ~",
                "two.stop: a.g.stop ~1",
                "two.run: a.g.run@14",
            ),
            "a.h": ("frozen.run: - ~",),
        },
    ),
    # By its own name or another, off a namespace, through barrels, as the
    # default export and as the whole module.
    "an_import": Corner(
        {
            "a.ts": (
                "import Shelf, { pack, Box as Crate, tools } from './kit';\n"
                "import * as kit from './kit';\n"
                "import { far, again, gone, Lid } from './barrel';\n"
                "import whole = require('./whole');\n"
                "import def from './barrel';\n"
                "function f() {\n"
                "  pack(); Crate.create(); Crate.close(); Shelf.create(); Shelf.open(); Shelf.stack(); kit.pack(); kit.Box.create(); kit.gone();\n"
                "  far(); again(); gone(); Lid.make(); whole(); whole.part(); def(); kit.default.create();\n"
                "}\n"
            ),
            "kit.ts": _KIT,
            "barrel.ts": (
                "export * from './kit';\n"
                "export { pack as again } from './kit';\n"
                "import { far } from './deep/far';\n"
                "export { far };\n"
                "export { default } from './deep/far';\n"
            ),
            "deep/far.ts": (
                "export function far() {}\nexport default function near() {}\n"
            ),
            "whole.ts": (
                "function whole() {}\n"
                "namespace whole { export function part() {} }\n"
                "export = whole;\n"
            ),
        },
        {
            "a.f": (
                "pack: kit.pack",
                "Crate.create: kit.Box.create",
                "Crate.close: kit.Box.close",
                "Shelf.create: kit.Box.create",
                "Shelf.open: kit.Box.open@6",
                "Shelf.stack: kit.Shelf.stack ~1",
                "kit.pack: kit.pack",
                "kit.Box.create: kit.Box.create",
                "kit.gone: - ~",
                "far: deep.far.far",
                "again: kit.pack",
                "gone: -",
                "Lid.make: kit.Lid.make ~1",
                "whole: whole.whole",
                "whole.part: - ~",
                "def: deep.far.near",
                "kit.default.create: kit.Box.create ~1",
            ),
        },
    ),
    "a_required_module": Corner(
        {
            "a.js": (
                "const kit = require('./kit');\n"
                "const { pack, Box: Crate } = require('./kit');\n"
                "const one = require('./one');\n"
                "const pass = require('./pass');\n"
                "const named = require('./kit').pack;\n"
                "function f() {\n"
                "  kit.pack(); kit.Box.create(); kit.Box(); pack(); Crate.create(); one(); one.part(); pass(); named(); kit.late(); exports.own(); module.own(); this.own();\n"
                "}\n"
                "function own() {}\n"
                "exports.own = own;\n"
            ),
            "kit.js": (
                "class Box { static create() {} }\n"
                "function pack() {}\n"
                "module.exports = { pack, Box, late: function () {} };\n"
            ),
            "one.js": (
                "module.exports = function one() {};\nmodule.exports.part = () => {};\n"
            ),
            "pass.js": ("module.exports = require('./one');\n"),
        },
        {
            "a.f": (
                "kit.pack: kit.pack",
                "kit.Box.create: kit.Box.create",
                "kit.Box: kit.Box",
                "pack: kit.pack",
                "Crate.create: kit.Box.create",
                "one: one.one",
                "one.part: one.part",
                "pass: -",
                "named: kit.pack",
                "kit.late: kit.late",
                "exports.own: a.own ~module",
                "module.own: a.own ~module",
                "this.own: a.own",
            ),
        },
    ),
    "an_alias_of_an_import": Corner(
        {
            "a.ts": (
                "import * as dom from './dom';\n"
                "import { log as raw } from './dom';\n"
                "const $ = dom.$, write = raw;\n"
                "const loose = dom.gone;\n"
                "let moved = dom.$;\n"
                "function f() { $(); write(); loose(); moved(); }\n"
            ),
            "dom.ts": ("export function $() {}\nexport function log() {}\n"),
        },
        {
            "a.f": (
                "$: dom.$",
                "write: dom.log",
                "loose: -",
                "moved: -",
            ),
        },
    ),
    # The file's first call has them worked out, and is no guess for it.
    "an_alias_of_a_guess": Corner(
        {
            "a.ts": (
                "import { make } from './gone';\n"
                "export * from './dom';\n"
                "const shared = make;\n"
                "function own() {}\n"
                "function f() { own(); shared(); make(); }\n"
            ),
            "dom.ts": "export function make() {}\n",
        },
        {
            "a.f": (
                "own: a.own",
                "shared: dom.make",
                "make: dom.make ~wildcard",
            ),
        },
    ),
    # A parameter or a local of the name is no class.
    "a_default_import_hidden": Corner(
        {
            "a.ts": (
                "import Shelf from './kit';\n"
                "function f(Shelf) { Shelf.create(); }\n"
                "function g() { const Shelf = k(); Shelf.create(); Shelf.make(); }\n"
                "function h() { Shelf.create(); Shelf.gone(); }\n"
            ),
            "kit.ts": _KIT,
        },
        {
            "a.f": ("Shelf.create: - ~",),
            "a.g": (
                "k: -",
                "Shelf.create: -",
                "Shelf.make: -",
            ),
            "a.h": (
                "Shelf.create: kit.Box.create",
                "Shelf.gone: - ~",
            ),
        },
    ),
    "a_typed_receiver": Corner(
        {
            "a.ts": (
                "import { Box, Lid } from './kit';\n"
                "import Shelf from './kit';\n"
                "import { Out } from 'out';\n"
                "const shared = new Box();\n"
                "export const other = new Lid();\n"
                "function f(a: Box, b: Lid | null, c: string[], d: Array<number>, e: Out, g: Map<string, Box>) {\n"
                "  a.open(); a.close(); a.create(); b.seal(); b.make(); c.push(1); d.push(1); e.open(); g.get('x'); shared.open();\n"
                "  const s = new Shelf(); s.stack(); s.open(); s.create(); s.seal();\n"
                "  a.lid.seal();\n"
                "}\n"
                "function h(shared) { shared.open(); }\n"
            ),
            "b.ts": (
                "import { other } from './a';\n"
                "function f() { other.seal(); other.open(); }\n"
            ),
            "kit.ts": _KIT,
        },
        {
            "a.f": (
                "a.open: kit.Box.open ~1",
                "a.close: kit.Box.close ~1",
                "a.create: kit.Box.create ~1",
                "b.seal: kit.Lid.seal ~1",
                "b.make: kit.Lid.make ~1",
                "c.push: - ~",
                "d.push: - ~",
                "e.open: kit.Box.open ~1",
                "g.get: - ~",
                "shared.open: kit.Box.open",
                "Shelf: kit.Shelf",
                "s.stack: kit.Shelf.stack",
                "s.open: kit.Box.open",
                "s.create: kit.Box.create ~1",
                "s.seal: kit.Lid.seal ~1",
                "a.lid.seal: kit.Lid.seal ~1",
            ),
            "a.h": ("shared.open: kit.Box.open ~1",),
            "b.f": (
                "other.seal: kit.Lid.seal",
                "other.open: - ~",
            ),
        },
    ),
    # Of a folder without an index: a definition of a module right under it.
    "a_member_of_a_package": Corner(
        {
            "a.ts": (
                "import * as lib from './lib';\n"
                "import * as kit from 'kit';\n"
                "function f() { lib.one(); lib.two(); lib.three(); kit.one(); }\n"
            ),
            "lib/one.ts": ("export function one() {}\n"),
            "lib/x.ts": ("export function two() {}\n"),
            "lib/y.ts": ("export function two() {}\n"),
            "lib/in/z.ts": ("export function three() {}\n"),
        },
        {
            "a.f": (
                "lib.one: lib.one.one",
                "lib.two: lib.x.two ~2",
                "lib.three: - ~",
                "kit.one: - ~",
            ),
        },
    ),
    # A member that is a class is reached through a class or a module alone.
    "a_class_read_off_a_value": Corner(
        {
            "a.ts": (
                "import * as kit from './kit';\n"
                "class Outer { static Inner = class { go() {} }; m(k) { this.Inner(); new this.Inner(); k.Inner(); k.Box(); new kit.Box(); new Outer.Inner(); k.a.Box(); } }\n"
                "namespace ns { export class Deep { go() {} } }\n"
                "function f(k: Outer) { new k.Inner(); new ns.Deep(); new k.Deep(); k().Deep(); }\n"
            ),
            "kit.ts": _KIT,
        },
        {
            "a.Outer.m": (
                "this.Inner: -",
                "k.Inner: - ~1",
                "k.Box: - ~",
                "kit.Box: kit.Box",
                "Outer.Inner: a.Outer.Inner",
                "k.a.Box: - ~",
            ),
            "a.f": (
                "k.Inner: - ~1",
                "ns.Deep: a.ns.Deep",
                "k.Deep: - ~1",
                "k: -",
                "k().Deep: -",
            ),
        },
    ),
    "an_invoked_function": Corner(
        {
            "a.js": (
                "(function () { go(); })();\n"
                "(() => { go(); })();\n"
                "(function named() { named(); }).call(this);\n"
                "(async () => { await go(); })();\n"
                "function go() {}\n"
                "!function () { go(); }();\n"
            ),
        },
        {
            "a": (
                "iife_func_0_1: a.iife_func_0_1",
                "go: a.go",
                "iife_arrow_1_1: a.iife_arrow_1_1",
                "go: a.go",
                "(function named() { named(); }).call: -",
                "iife_arrow_3_1: a.iife_arrow_3_1",
                "go: a.go",
                "iife_direct_5_1: a.iife_direct_5_1",
                "go: a.go",
            ),
        },
    ),
    # Each call types what the next is made on, unless it is itself a guess.
    "a_chain": Corner(
        {
            "a.ts": (
                "import { Box, pack, Lid } from './kit';\n"
                "import * as kit from './kit';\n"
                "class Kit {\n"
                "  held = new Box(); go() { return this; } box() { return new Box(); } static of() { return new Kit(); } static self() { return this; }\n"
                "  m() { this.go().box().open().seal(); this.box().open(); this.gone().open(); super.go().box(); k(() => this.box().close()); }\n"
                "  static s() { this.of().box(); this.self().of(); this.box().open(); }\n"
                "}\n"
                "function make(): Box { return new Box(); }\n"
                "function f(a: Box, k, Hidden) {\n"
                "  make().open().seal(); new Box().open(); new Box().open().seal().gone(); a.open().seal(); a.close().open();\n"
                "  pack().open(); kit.pack().open(); Box.create().open(); Kit.of().go().box(); Kit.self().of(); Kit.go().box(); kit.Box.create().open();\n"
                "  new kit.Box().open(); (a as Lid).seal(); make()['open']().seal(); make().rows[0].open(); k().open(); k.open().seal();\n"
                "  Hidden.of().box(); [a].map((x) => x).pop().open(); make<Box>().open(); (make()).open(); Lid.make().seal().seal();\n"
                "}\n"
            ),
            "kit.ts": _KIT,
        },
        {
            "a.f": (
                "a: -",
                "make: a.make",
                "make().open: kit.Box.open",
                "make().open().seal: kit.Lid.seal",
                "Box: kit.Box",
                "new Box().open: kit.Box.open",
                "Box: kit.Box",
                "new Box().open: kit.Box.open",
                "new Box().open().seal: kit.Lid.seal",
                "new Box().open().seal().gone: -",
                "a.open: kit.Box.open ~1",
                "a.open().seal: -",
                "a.close: kit.Box.close ~1",
                "a.close().open: -",
                "pack: kit.pack",
                "pack().open: kit.Box.open",
                "kit.pack: kit.pack",
                "kit.pack().open: kit.Box.open",
                "Box.create: kit.Box.create",
                "Box.create().open: kit.Box.open",
                "Kit.of: a.Kit.of",
                "Kit.of().go: a.Kit.go",
                "Kit.of().go().box: a.Kit.box",
                "Kit.self: a.Kit.self",
                "Kit.self().of: a.Kit.of",
                "Kit.go: a.Kit.go",
                "Kit.go().box: -",
                "kit.Box.create: kit.Box.create",
                "kit.Box.create().open: -",
                "kit.Box: kit.Box",
                "new kit.Box().open: kit.Box.open",
                "Lid.seal: kit.Lid.seal",
                "make: a.make",
                "make()['open']().seal: -",
                "make: a.make",
                "make().rows[0].open: -",
                "k: -",
                "k().open: -",
                "k.open: kit.Box.open ~1",
                "k.open().seal: -",
                "Hidden.of: a.Kit.of ~1",
                "Hidden.of().box: -",
                "[a].map: - ~",
                "[a].map((x) => x).pop: -",
                "[a].map((x) => x).pop().open: -",
                "make: a.make",
                "make<Box>().open: kit.Box.open",
                "make().open: kit.Box.open",
                "make: a.make",
                "Lid.make: kit.Lid.make",
                "Lid.make().seal: kit.Lid.seal",
                "Lid.make().seal().seal: kit.Lid.seal",
            ),
            "a.Kit.m": (
                "this.go: a.Kit.go",
                "this.go().box: a.Kit.box",
                "this.go().box().open: kit.Box.open",
                "this.go().box().open().seal: kit.Lid.seal",
                "this.box: a.Kit.box",
                "this.box().open: kit.Box.open",
                "this.gone: - ~",
                "this.gone().open: -",
                "super.go: -",
                "super.go().box: -",
                "k: -",
                "this.box: a.Kit.box",
                "this.box().close: kit.Box.close",
            ),
            "a.Kit.s": (
                "this.of: a.Kit.of",
                "this.of().box: a.Kit.box",
                "this.self: a.Kit.self",
                "this.self().of: a.Kit.of",
                "this.box: -",
                "this.box().open: -",
            ),
        },
    ),
    # What another package names is no namesake of the project's, a path the
    # project lacks may be.
    "a_name_of_another_package": Corner(
        {
            "a.ts": (
                "import { read, write as put } from 'fs';\n"
                "import path from 'path';\n"
                "import { gone } from './gone';\n"
                "import { late } from '@/late';\n"
                "import * as out from '../out';\n"
                "function read2() {}\n"
                "class Kit { read() {} join() {} }\n"
                "function f() { read(); put(); path.join(); gone(); late(); out.join(); out.gone(); }\n"
            ),
            "b.ts": (
                "export function gone() {}\n"
                "export function late() {}\n"
                "export class Net { join() {} }\n"
            ),
        },
        {
            "a.f": (
                "read: -",
                "put: -",
                "path.join: a.Kit.join ~1",
                "gone: b.gone ~1",
                "late: -",
                "out.join: a.Kit.join ~1",
                "out.gone: - ~",
            ),
        },
    ),
    # On a receiver nothing types: the one member of the name the file sees,
    # one with a body before a signature.
    "the_only_member_of_its_name": Corner(
        {
            "a.ts": (
                "import { Box } from './kit';\n"
                "interface Held { lone(): void; twin(): void; }\n"
                "abstract class Kit { alone() {} twin() {} two() {} abstract bare(): void; }\n"
                "class Other { two() {} bare() {} }\n"
                "function f(k) { k.alone(); k.two(); k.lone(); k.twin(); k.bare(); k.close(); k.open(); k.far(); k.a.b.alone(); k[0].alone(); }\n"
            ),
            "kit.ts": _KIT,
            "far.ts": ("export class Far { far() {} }\n"),
        },
        {
            "a.f": (
                "k.alone: a.Kit.alone ~1",
                "k.two: - ~",
                "k.lone: - ~",
                "k.twin: a.Kit.twin ~1",
                "k.bare: a.Other.bare ~1",
                "k.close: kit.Box.close ~1",
                "k.open: kit.Box.open ~1",
                "k.far: - ~",
                "k.a.b.alone: a.Kit.alone ~1",
                "k[0].alone: a.Kit.alone ~1",
            ),
        },
    ),
    # What the classes that join a mixin agree on.
    "a_member_of_self": Corner(
        {
            "a.js": (
                "class One { m() { self.two(); self.three(); self.gone(); } }\n"
                "class Two { two() {} three() {} }\n"
                "class Joined extends One { two() {} }\n"
                "class Three extends Joined { three() {} }\n"
                "class Four extends Joined { three() {} }\n"
            ),
        },
        {
            "a.One.m": (
                "self.two: a.Joined.two",
                "self.three: - ~",
                "self.gone: - ~",
            ),
        },
    ),
    "a_component": Corner(
        {
            "Card.vue": (
                '<template><p @click="go()">x</p></template>\n'
                '<script setup lang="ts">\n'
                "import { pack } from './kit';\n"
                "function go() { pack().open(); near.run(); }\n"
                "const near = { run() { go(); } };\n"
                "</script>\n"
            ),
            "Page.svelte": (
                "<script>\n"
                "import { pack } from './kit';\n"
                "function f() { pack().close(); }\n"
                "</script>\n"
                "<p on:click={f}/>\n"
            ),
            "kit.ts": _KIT,
        },
        {
            "Card.vue.go": (
                "pack: kit.pack",
                "pack().open: kit.Box.open",
                "near.run: Card.vue.run",
            ),
            "Card.vue.run": ("go: Card.vue.go",),
            "Page.svelte.f": (
                "pack: kit.pack",
                "pack().close: kit.Box.close",
            ),
        },
    ),
    "a_file_of_no_plain_text": Corner(
        {
            "bom.js": b"\xef\xbb\xbfclass Box { open() {} }\nfunction f() { const a = new Box(); a.open(); go(); }\nfunction go() {}\n",
            "latin.js": b"class Box { open() {} }\nfunction f() { const \xe9 = new Box(); \xe9.open(); go(); }\nfunction go() {}\n",
            "wide.js": b"\xff\xfec\x00l\x00a\x00s\x00s\x00 \x00B\x00o\x00x\x00 \x00{\x00 \x00o\x00p\x00e\x00n\x00(\x00)\x00 \x00{\x00}\x00 \x00}\x00\n\x00f\x00u\x00n\x00c\x00t\x00i\x00o\x00n\x00 \x00f\x00(\x00)\x00 \x00{\x00 \x00n\x00e\x00w\x00 \x00B\x00o\x00x\x00(\x00)\x00.\x00o\x00p\x00e\x00n\x00(\x00)\x00;\x00 \x00}\x00\n\x00",
            "lines.js": b"class Box { open() {} }\r\nfunction f() {\r\n  new Box().open();\r\n  go();\r\n}\r\nfunction go() {}\r\n",
        },
        {
            "bom.f": (
                "Box: bom.Box",
                "a.open: bom.Box.open",
                "go: bom.go",
            ),
            "latin.f": (
                "Box: latin.Box",
                "open: -",
                "go: latin.go",
            ),
            "lines.f": (
                "Box: lines.Box",
                "new Box().open: lines.Box.open",
                "go: lines.go",
            ),
        },
    ),
    # `export *` binds nothing in the file itself, so its names are a guess.
    "a_module_passed_on_whole": Corner(
        {
            "a.ts": (
                "export * from './kit';\n"
                "export * from './gone';\n"
                "function f() { pack(); Box.create(); gone(); Lid.gone(); }\n"
            ),
            "kit.ts": _KIT,
        },
        {
            "a.f": (
                "pack: kit.pack ~wildcard",
                "Box.create: kit.Box.create ~wildcard",
                "gone: -",
                "Lid.gone: - ~",
            ),
        },
    ),
    # The nearest definition, a module's own before a function's.
    "a_name_of_several": Corner(
        {
            "p/a.ts": (
                "import { go, stop, held } from './gone';\n"
                "import { Late } from './late';\n"
                "function f() { go(); stop(); held(); Late.run(); }\n"
                "class Kit { go() {} }\n"
            ),
            "p/near.ts": (
                "export function go() {}\n"
                "export abstract class Late { abstract run(): void; }\n"
            ),
            "q/far.ts": (
                "export function go() {}\n"
                "function f() { function stop() {} }\n"
                "export const o = { held() {} };\n"
            ),
            "p/r/deep.ts": (
                "export function go() {}\n"
                "export function f() { function stop() {} stop(); }\n"
            ),
        },
        {
            "p.a.f": (
                "go: p.near.go ~3",
                "stop: p.r.deep.f.stop ~2",
                "held: -",
                "Late.run: - ~",
            ),
        },
    ),
    # Nothing calls a class: only a construction hands an instance on.
    "a_class_called_without_new": Corner(
        {
            "a.ts": (
                "import { Box } from './kit';\n"
                "import * as named from './named';\n"
                "import * as kit from './kit';\n"
                "class Kit { go() {} }\n"
                "function f(k) { Box(k).open(); Kit().go(); new named.Box().open(); new named.Crate().open(); new kit.Hidden().go(); new kit.Lid().seal(); }\n"
            ),
            "kit.ts": _KIT
            + ("class Hidden { go() {} }\nexport { Hidden as Shown };\n"),
            "named.ts": (
                "export { Hidden } from './kit';\n"
                "export { Box as Crate } from './kit';\n"
                "export { Gone as Box } from './kit';\n"
            ),
        },
        {
            "a.f": (
                "Box: kit.Box",
                "k: -",
                "Box(k).open: -",
                "Kit: a.Kit",
                "Kit().go: -",
                "named.Box: - ~",
                "new named.Box().open: - ~",
                "named.Crate: -",
                "new named.Crate().open: kit.Box.open",
                "kit.Hidden: kit.Hidden",
                "new kit.Hidden().go: - ~",
                "kit.Lid: kit.Lid",
                "new kit.Lid().seal: kit.Lid.seal",
            ),
        },
    ),
    # A chain's first name: `this`, `super`, a class, a namespace, a variable, or
    # what hides one.
    "a_chain_from_a_name": Corner(
        {
            "a.ts": (
                "import { Box } from './kit';\n"
                "import * as kit from './kit';\n"
                "import Shelf from './kit';\n"
                "const shared = new Box();\n"
                "class Kit {\n"
                "  static of(): Kit { return new Kit(); } of() { return new Box(); } get() { return () => 1; } loose() { return k(); }\n"
                "  static { this.of().of(); }\n"
                "  held = this.of().open();\n"
                "  m(Kit) { Kit.of().of(); this.of().open(); this.loose().open(); this.get().open(); super.of().open(); }\n"
                "}\n"
                "function f(kit, x: Box) {\n"
                "  const Kit = k(); Kit.of().of(); kit.pack().open(); x.open().seal().seal(); x.gone().seal(); x.open.seal(); x.open().held.seal();\n"
                "}\n"
                'function g() { kit.pack().open(); kit.Shelf.create().open(); Shelf.create().open().seal(); shared.open().seal(); Kit.of().of().open(); kit.gone().open(); Kit.gone().of(); k(Kit.of()).of(); "a.b".trim().open(); }\n'
            ),
            "kit.ts": _KIT,
        },
        {
            "a.f": (
                "k: -",
                "Kit.of: a.Kit.of",
                "Kit.of().of: -",
                "kit.pack: - ~",
                "kit.pack().open: - ~",
                "x.open: kit.Box.open ~1",
                "x.open().seal: -",
                "x.open().seal().seal: -",
                "x.gone: - ~",
                "x.gone().seal: -",
                "x.open.seal: kit.Lid.seal ~1",
                "x.open: kit.Box.open ~1",
                "x.open().held.seal: -",
            ),
            "a.g": (
                "kit.pack: kit.pack",
                "kit.pack().open: kit.Box.open",
                "kit.Shelf.create: kit.Box.create ~1",
                "kit.Shelf.create().open: -",
                "Shelf.create: kit.Box.create",
                "Shelf.create().open: kit.Box.open",
                "Shelf.create().open().seal: kit.Lid.seal",
                "shared.open: kit.Box.open",
                "shared.open().seal: kit.Lid.seal",
                "Kit.of: a.Kit.of",
                "Kit.of().of: a.Kit.of@6",
                "Kit.of().of().open: kit.Box.open",
                "kit.gone: - ~",
                "kit.gone().open: -",
                "Kit.gone: - ~",
                "Kit.gone().of: -",
                "k: -",
                "k(Kit.of()).of: -",
                "Kit.of: a.Kit.of",
                '"a.b".trim: - ~',
                '"a.b".trim().open: -',
            ),
            "a.Kit.m": (
                "Kit.of: a.Kit.of",
                "Kit.of().of: -",
                "this.of: a.Kit.of@6",
                "this.of().open: kit.Box.open",
                "this.loose: a.Kit.loose",
                "this.loose().open: -",
                "this.get: a.Kit.get",
                "this.get().open: -",
                "super.of: -",
                "super.of().open: -",
            ),
            "a.Kit": (
                "this.of: a.Kit.of@6",
                "this.of().open: kit.Box.open",
            ),
            "a": (
                "Box: kit.Box",
                "this.of: a.Kit.of ~1",
                "this.of().of: -",
            ),
        },
    ),
    "a_member_two_classes_up": Corner(
        {
            "a.ts": (
                "import { Mid } from './barrel';\n"
                "class Low extends Mid { go() { this.top(); super.top(); this.side(); super.mid().top(); } static go() { this.side(); super.side(); } }\n"
                "function f(k: Low) { k.top(); k.mid(); k.side(); Low.side(); Low.top(); new Low().mid().top(); }\n"
            ),
            "barrel.ts": ("export * from './mid';\n"),
            "mid.ts": (
                "import Top from './top';\n"
                "export class Mid extends Top { mid(): Top { return this; } }\n"
            ),
            "top.ts": (
                "export default class { top() {} static side() {} }\n"
                "export class Top { top() {} }\n"
            ),
        },
        {
            "a.f": (
                "k.top: - ~",
                "k.mid: - ~",
                "k.side: - ~",
                "Low.side: - ~",
                "Low.top: - ~",
                "Low: a.Low",
                "new Low().mid: mid.Mid.mid",
                "new Low().mid().top: top.default.top",
            ),
            "a.Low.go": (
                "this.top: top.default.top",
                "super.top: top.default.top",
                "this.side: -",
                "super.mid: mid.Mid.mid",
                "super.mid().top: top.default.top",
            ),
        },
    ),
    # Recovered declarations and imports with no name: Python's lookup of star
    # imports read the first letter of each, and lost the file's calls.
    "a_name_the_parser_lost": Corner(
        {
            "a.ts": (
                "import { pack, Box as } from './kit';\n"
                "import * as kit from './kit';\n"
                "class Old { self() {} }\n"
                "function f() { pack(); const = new Old(); (kit as ).self(1); gone(); }\n"
            ),
            "b.js": ("class Old { ;([step]) { this.run(); } }\n"),
            "kit.ts": _KIT,
        },
        {
            "a.f": (
                "pack: kit.pack",
                "Old: a.Old",
                ".self: a.Old.self ~1",
                "gone: -",
            ),
        },
    ),
    # `pack` is an imported function, so nothing is constructed off it.
    "a_namesake_nested_in_another": Corner(
        {
            "a.ts": (
                "import { pack } from './kit';\n"
                "class Kit { static both() { return () => { class pack { go() {} } }; } static run() { pack.pack(); new pack.pack(); } }\n"
            ),
            "kit.ts": _KIT,
        },
        {
            "a.Kit.run": ("pack.pack: - ~1",),
        },
    ),
    # A protocol's method never runs: the class named after it does.
    "a_class_behind_a_protocol": Corner(
        {
            "a.ts": (
                "class Protocol {}\n"
                "class StoreProtocol extends Protocol { save() {} drop() {} }\n"
                "class Store { save() {} }\n"
                "function f(s: StoreProtocol) { s.save(); s.drop(); new StoreProtocol().save(); new StoreProtocol().drop(); }\n"
            ),
        },
        {
            "a.f": (
                "s.save: - ~",
                "s.drop: a.StoreProtocol.drop ~1",
                "StoreProtocol: a.StoreProtocol",
                "new StoreProtocol().save: a.Store.save",
                "StoreProtocol: a.StoreProtocol",
                "new StoreProtocol().drop: a.StoreProtocol.drop",
            ),
        },
    ),
    # An instance's class is constructed off it, the class's own is not.
    "a_class_in_a_field": Corner(
        {
            "a.ts": (
                "class Outer { Inner = class { go() {} }; m() { this.Inner(); new this.Inner(); } static s() { this.Inner(); } }\n"
                "function f() { const o = new Outer(); new o.Inner(); o.Inner(); }\n"
            ),
        },
        {
            "a.Outer.m": ("this.Inner: a.Outer.Inner",),
            "a.Outer.s": ("this.Inner: -",),
            "a.f": (
                "Outer: a.Outer",
                "o.Inner: -",
            ),
        },
    ),
    # One name in two mixins: the answer for the first is not the second's.
    "a_mixin_in_two_classes": Corner(
        {
            "a.js": (
                "class One { m() { self.go(); } }\n"
                "class Low extends One { go() {} }\n"
                "class Two { m() { self.go(); } }\n"
                "class Lower extends Two { go() {} }\n"
            ),
        },
        {
            "a.One.m": ("self.go: a.Low.go",),
            "a.Two.m": ("self.go: a.Lower.go",),
        },
    ),
    # A signature of the name is no second candidate.
    "a_mixin_with_a_promise": Corner(
        {
            "a.ts": (
                "interface Runs { run(): void }\n"
                "abstract class Base { abstract go(): void }\n"
                "class Mix extends Base { m() { self.run(); self.go(); } }\n"
                "class Both extends Mix implements Runs { }\n"
                "class Other extends Mix { run() {} go() {} }\n"
            ),
        },
        {
            "a.Mix.m": (
                "self.run: a.Other.run",
                "self.go: a.Other.go",
            ),
        },
    ),
    "an_import_of_what_is_not_exported": Corner(
        {
            "a.ts": (
                "import { held, shared } from './kit2';\n"
                "function f() { held.open(); shared.open(); }\n"
            ),
            "kit2.ts": (
                "class Box { open() {} }\n"
                "class Lid { open() {} }\n"
                "const held = new Box();\n"
                "export const shared = new Box();\n"
            ),
        },
        {
            "a.f": (
                "held.open: - ~",
                "shared.open: kit2.Box.open",
            ),
        },
    ),
    # A local of the name somewhere in the file makes its bindings count; the
    # module's own two definitions leave none to choose.
    "a_name_the_module_gives_twice": Corner(
        {
            "a.js": (
                "go = function () {};\n"
                "go = function () { return 1; };\n"
                "function h() { const go = () => 1; go(); }\n"
                "function g() { go(); }\n"
            ),
            "b.js": (
                "exports.go = function () {};\n"
                "exports.go = function () { return 1; };\n"
                "function h() { const go = () => 1; go(); }\n"
                "function g() { go(); }\n"
            ),
            "c.js": (
                "class K { go() {} }\n"
                "module.exports = { go() {}, stop() {} };\n"
                "stop = () => 1;\n"
                "function h() { const go = () => 1; const stop = () => 2; go(); }\n"
                "function g() { go(); stop(); }\n"
            ),
        },
        {
            "a.g": ("go: -",),
            "a.h": ("go: a.h.go",),
            "b.g": ("go: -",),
            "b.h": ("go: b.h.go",),
            "c.g": (
                "go: -",
                "stop: -",
            ),
        },
    ),
    # The first of two declarations that start at one place.
    "a_variable_declared_twice": Corner(
        {
            "a.js": (
                "function f(k) { var x = { go() {} }; var x = k; x.go(); }\n"
                "function g(k) { var y = k; var y = { stop() {} }; y.stop(); }\n"
            ),
        },
        {
            "a.f": (
                "k: -",
                "x.go: a.f.go ~1",
            ),
            "a.g": (
                "k: -",
                "y.stop: a.g.stop",
            ),
        },
    ),
    # A typed local of a namespace's name is no namespace.
    "a_local_over_a_namespace": Corner(
        {
            "a.ts": (
                "import * as ns from './barrel';\n"
                "import * as kit from './kit';\n"
                "function f() { const ns = new Kit(); ns.open(); ns.pack(); }\n"
                "function g() { const kit = new Kit(); kit.Lid().seal(); kit.pack(); }\n"
                "class Kit { open() {} pack() {} Lid() { return new Kit(); } seal() {} }\n"
            ),
            "barrel.ts": ("export { pack, open } from './kit';\n"),
            "kit.ts": _KIT + ("export function open() {}\n"),
        },
        {
            "a.f": (
                "Kit: a.Kit",
                "ns.open: a.Kit.open",
                "ns.pack: a.Kit.pack",
            ),
            "a.g": (
                "Kit: a.Kit",
                "kit.Lid: a.Kit.Lid",
                "kit.Lid().seal: a.Kit.seal",
                "kit.pack: a.Kit.pack",
            ),
        },
    ),
    "a_default_import_of_anything": Corner(
        {
            "a.js": (
                "import one from './one';\n"
                "import two from './two';\n"
                "import three from './three';\n"
                "import four from './four';\n"
                "import five from './five';\n"
                "const six = require('./one').default;\n"
                "import { default as seven } from './one';\n"
                "function f() { one(); two(); three(); four(); five(); six(); seven(); four.go(); }\n"
            ),
            "one.js": ("export default function () {}\n"),
            "two.js": ("export default () => {};\n"),
            "three.js": ("module.exports = function () {};\n"),
            "four.js": ("export default class { go() {} }\n"),
            "five.js": ("export default function named() {}\n"),
        },
        {
            "a.f": (
                "one: one.anonymous_0_15",
                "two: two.anonymous_0_15",
                "three: -",
                "four: four.default",
                "five: five.named",
                "six: one.anonymous_0_15",
                "seven: one.anonymous_0_15",
                "four.go: four.default.go",
            ),
        },
    ),
    # Python's `self.store.run()` reads an attribute; no JS/TS variable has a
    # dot in its name.
    "a_namespace_called_self": Corner(
        {
            "a.ts": (
                "import * as self from './kit';\n"
                "function f() { self.Box.create(); self.pack(); }\n"
            ),
            "kit.ts": _KIT,
        },
        {
            "a.f": (
                "self.Box.create: kit.Box.create ~1",
                "self.pack: kit.pack",
            ),
        },
    ),
    # The parts of the name may spell the module's own path.
    "a_module_named_again": Corner(
        {
            "a.js": (
                "import * as lib from './lib/kit';\n"
                "function f() { lib.kit.pack(); lib.kit.Box.create(); lib.pack(); }\n"
            ),
            "lib/kit.ts": _KIT,
        },
        {
            "a.f": (
                "lib.kit.pack: lib.kit.pack",
                "lib.kit.Box.create: lib.kit.Box.create",
                "lib.pack: lib.kit.pack",
            ),
        },
    ),
    "a_module_named_as_its_class": Corner(
        {
            "a.js": ("const Lid = require('./Lid');\nfunction f() { Lid.seal(); }\n"),
            "Lid.js": (
                "class Lid { static seal() {} }\n"
                "class Other { static seal() {} }\n"
                "exports.seal = 1;\n"
            ),
        },
        {
            "a.f": ("Lid.seal: Lid.Lid.seal",),
        },
    ),
    # By a path or a package's name, or left as it is written.
    "an_import_that_leaves_the_project": Corner(
        {
            "a.ts": (
                "import { go } from 'src/kit';\n"
                "import { stop } from 'p/near';\n"
                "import { run } from 'bare';\n"
                "import * as far from 'far/lib';\n"
                "import * as gone from '../../gone/lib';\n"
                "import { late } from '~/late';\n"
                "import { ext } from 'ext:alias/x.ts';\n"
                "import { hash } from '#hash';\n"
                "function f() { go(); stop(); run(); far.only(); gone.only(); late(); ext(); hash(); far.go(); }\n"
                "class K { only() {} }\n"
            ),
            "p/near.ts": ("export function stop() {}\nexport function late() {}\n"),
            "q.ts": (
                "export function go() {}\n"
                "export function run() {}\n"
                "export function ext() {}\n"
                "export function hash() {}\n"
            ),
            "bare.ts": ("export function run() {}\n"),
        },
        {
            "a.f": (
                "go: -",
                "stop: p.near.stop ~1",
                "run: bare.run ~2",
                "far.only: a.K.only ~1",
                "gone.only: a.K.only ~1",
                "late: -",
                "ext: q.ext ~1",
                "hash: -",
                "far.go: - ~",
            ),
        },
    ),
    "a_barrel_of_other_packages": Corner(
        {
            "a.ts": (
                "import * as gone from '~/gone';\n"
                "import { ext, read } from './barrel';\n"
                "import { hash } from 'node:hash';\n"
                "function f() { gone.only(); ext(); read(); hash(); }\n"
                "class K { only() {} }\n"
            ),
            "barrel.ts": (
                "export { ext } from 'ext:alias/x.ts';\nexport { read } from 'fs';\n"
            ),
            "q.ts": (
                "export function ext() {}\n"
                "export function read() {}\n"
                "export function hash() {}\n"
            ),
        },
        {
            "a.f": (
                "gone.only: a.K.only ~1",
                "ext: q.ext ~1",
                "read: -",
                "hash: -",
            ),
        },
    ),
    # One below the caller's package is the nearer by one.
    "a_tie_between_far_definitions": Corner(
        {
            "p/a.ts": ("import { go } from './gone';\nfunction f() { go(); }\n"),
            "p/r/deep.ts": ("export function go() {}\n"),
            "z.ts": ("export function go() {}\n"),
        },
        {
            "p.a.f": ("go: p.r.deep.go ~2",),
        },
    ),
    # The first body decides, and an accessor or a plain value is none to call.
    "a_static_declared_twice": Corner(
        {
            "a.ts": (
                "class Box { open() {} static get made() { return pack; } static twice() {} static twice() {} static held = () => 1; static held() {} static first() {} static first = 5; static over(): void; static over(k?) {} }\n"
                "class Low extends Box { declare open: () => void; static twice() {} }\n"
                "function pack() {}\n"
                "function f() { new Low().open(); Box.made(); Box.twice(); Box.held(); Box.first(); Box.over(); Low.twice(); const l = new Low(); l.open(); }\n"
                "class Up extends Box { static m() { this.made(); this.twice(); this.held(); this.first(); this.over(); } }\n"
            ),
        },
        {
            "a.f": (
                "Low: a.Low",
                "new Low().open: a.Box.open",
                "Box.made: a.Box.made",
                "Box.twice: a.Box.twice",
                "Box.held: a.Box.held",
                "Box.first: a.Box.first",
                "Box.over: a.Box.over",
                "Low.twice: a.Low.twice",
                "Low: a.Low",
                "l.open: a.Box.open",
            ),
            "a.Up.m": (
                "this.made: -",
                "this.twice: a.Box.twice@1",
                "this.held: a.Box.held@1",
                "this.first: a.Box.first",
                "this.over: a.Box.over",
            ),
        },
    ),
    # A field hides the inherited method, one only declared does not.
    "a_field_over_a_method": Corner(
        {
            "a.ts": (
                "class Box { open() {} seal() {} }\n"
                "class Low extends Box { declare open: () => void; seal: () => void; m() { this.open(); this.seal(); } }\n"
            ),
        },
        {
            "a.Low.m": (
                "this.open: a.Box.open",
                "this.seal: -",
            ),
        },
    ),
    "a_static_block_in_a_member": Corner(
        {
            "a.js": (
                "class Outer { static run() {} go() {} m() { class In { static { this.run(); this.go(); } } } static s() { class In { static { this.run(); this.go(); } } } }\n"
            ),
        },
        {
            "a.Outer.m": (
                "this.run: a.Outer.run",
                "this.go: -",
            ),
            "a.Outer.s": (
                "this.run: a.Outer.run",
                "this.go: -",
            ),
        },
    ),
    # What a static member returns, and types a chain does not go through.
    "a_chain_of_no_class": Corner(
        {
            "a.ts": (
                "class Base { static make() { return new Base(); } open() {} }\n"
                "class Low extends Base { static own() { return 1; } }\n"
                "function kind(): Kind { return null; }\n"
                "enum Kind { A }\n"
                "interface Held { go(): Held; }\n"
                "function held(): Held { return null; }\n"
                "function f() { Low.make().open(); Low.own().open(); held().go(); held().go().go(); kind().go(); }\n"
            ),
        },
        {
            "a.f": (
                "Low.make: a.Base.make ~1",
                "Low.make().open: a.Base.open",
                "Low.own: a.Low.own",
                "Low.own().open: -",
                "held: a.held",
                "held().go: -",
                "held: a.held",
                "held().go: -",
                "held().go().go: -",
                "kind: a.kind",
                "kind().go: -",
            ),
        },
    ),
    "a_field_that_hides_a_hop": Corner(
        {
            "a.js": (
                "class Base { of() { return new Box(); } }\n"
                "class Kit extends Base { of; m() { this.of().open(); this.of(); } }\n"
                "class Box { open() {} }\n"
                "class Lid { open() {} }\n"
            ),
        },
        {
            "a.Kit.m": (
                "this.of: -",
                "this.of().open: a.Box.open",
                "this.of: -",
            ),
        },
    ),
    # Any name in it may be the object's, so the file's bindings say nothing.
    "a_with_block": Corner(
        {
            "a.js": (
                "function go() {}\n"
                "function f(k) { with (k) { go(); } const go = () => 1; go(); }\n"
                "function g() { go(); }\n"
            ),
        },
        {
            "a.f": ("go: a.f.go",),
            "a.g": ("go: a.go",),
        },
    ),
    # A second introduction of its name makes the class the block's alone.
    "a_class_of_a_block": Corner(
        {
            "a.js": (
                "function f(k) { { class Box {} Box = k; } new Box(); }\n"
                "function g(k) { { class Lid {} } k(function Lid() {}); new Lid(); }\n"
                "function h(k) { { class Tin {} } new Tin(); }\n"
            ),
        },
        {
            "a.f": (
                "k: -",
                "Box: -",
            ),
            "a.g": (
                "k: -",
                "Lid: -",
            ),
            "a.h": ("Tin: a.h.Tin",),
        },
    ),
    # Declared, or overloaded, in one block of a namespace and called in another.
    "an_ambient_function": Corner(
        {
            "a.ts": (
                "function go() {}\n"
                "function run() {}\n"
                "declare namespace ns { function go(): void; }\n"
                "namespace ns { export function f() { go(); } }\n"
                "namespace two { export function run(): void; export function run(k?) {} export function f() { run(); } }\n"
                "namespace two { export function g() { run(); } export const held = () => 1; }\n"
                "namespace two { export function h() { held(); } }\n"
                "function held() {}\n"
            ),
        },
        {
            "a.ns@4.f": ("go: -",),
            "a.two.f": ("run: a.two.run",),
            "a.two@6.g": ("run: a.two.run",),
            "a.two@7.h": ("held: a.two@6.held",),
        },
    ),
    "a_signature_after_its_body": Corner(
        {
            "a.ts": (
                "namespace two { export function run(k?) {} export function run(): void; export function f() { run(); } }\n"
                "function run() {}\n"
            ),
        },
        {
            "a.two.f": ("run: a.two.run",),
        },
    ),
    # A function's name, a loop's variable, a caught error and a callback's
    # parameter, each where it holds.
    "what_hides_an_object_around": Corner(
        {
            "a.js": (
                "const tools = { go() {} };\n"
                "function outer(k) { function tools() {} function f() { tools.go(); } }\n"
                "function outer2(k) { for (const tools of k) { const f2 = () => { tools.go(); }; } tools.go(); }\n"
                "function outer3() { try {} catch (tools) { tools.go(); } tools.go(); }\n"
                "function outer4(k) { k((tools) => { tools.go(); }); tools.go(); }\n"
                "function outer5(k) { k(function (a) { const tools = a; tools.go(); }); tools.go(); }\n"
                "function outer6(k) { k(function tools() { }); tools.go(); }\n"
                "function outer7(k) { for (const tools of k) { tools.go(); } tools.go(); }\n"
                "function outer8(k) { const h = () => { k((tools) => 1); }; tools.go(); }\n"
                "function outer9(k) { k((tools) => 1); function f9() { tools.go(); } }\n"
            ),
        },
        {
            "a.outer.f": ("tools.go: - ~",),
            "a.outer2.f2": ("tools.go: - ~",),
            "a.outer2": ("tools.go: a.go",),
            "a.outer3": (
                "tools.go: - ~",
                "tools.go: a.go",
            ),
            "a.outer4": (
                "k: -",
                "tools.go: - ~",
                "tools.go: a.go",
            ),
            "a.outer5": (
                "a: -",
                "k: -",
                "tools.go: - ~",
                "tools.go: a.go",
            ),
            "a.outer6": (
                "k: -",
                "tools.go: a.go",
            ),
            "a.outer7": (
                "tools.go: - ~",
                "tools.go: a.go",
            ),
            "a.outer8": ("tools.go: a.go",),
            "a.outer9.f9": ("tools.go: a.go",),
        },
    ),
    "a_function_expression_hides_nothing": Corner(
        {
            "a.js": (
                "const tools = { go() {} };\n"
                "function f(k) { k(function tools() {}, tools.go()); }\n"
                "function g(k) { k(function* tools() {}, () => tools.go()); }\n"
            ),
        },
        {
            "a.f": (
                "k: -",
                "tools.go: a.go",
            ),
            "a.g": (
                "k: -",
                "tools.go: a.go",
            ),
        },
    ),
}


class _Recorder(Recorder):
    """What the resolver answered each call of a run's JS/TS files, by
    module, in the order asked."""

    def __init__(self, updater: GraphUpdater) -> None:
        super().__init__(updater)
        self.asked: dict[str, list[JsTsNameQuery]] = {}
        self.answers: dict[str, list[JsTsResolvedName]] = {}
        # A caller's node as the resolver knows it: the last one the call
        # pass recorded its parameters and locals of.
        self.nodes: dict[str, tuple[int, int, str]] = {}

    def patch(self, patch: pytest.MonkeyPatch) -> None:
        super().patch(patch)
        resolver = self.updater.factory.call_processor._resolver
        resolve = CallResolver.resolve_function_call
        record = CallProcessor._record_js_parameter_names
        resolving: list[str] = []

        def noted(processor: CallProcessor, node: Node, caller_qn: str) -> None:
            self.nodes[caller_qn] = (node.start_byte, node.end_byte, node.type)
            record(processor, node, caller_qn)

        def recorded(
            asked: CallResolver,
            call_name: str,
            module_qn: str,
            local_var_types: dict[str, str] | None = None,
            class_context: str | None = None,
            caller_qn: str | None = None,
            language: cs.SupportedLanguage | None = None,
            call_point: int | None = None,
            constructing: bool = False,
            receiver: cs.CallReceiver = cs.CallReceiver.OTHER,
        ) -> tuple[str, str] | None:
            def answered() -> tuple[str, str] | None:
                return resolve(
                    asked,
                    call_name,
                    module_qn,
                    local_var_types,
                    class_context,
                    caller_qn,
                    language,
                    call_point,
                    constructing,
                    receiver,
                )

            # A JSX tag is asked for as no language's name, by the file read.
            is_read = asked.js_bare_bindings[0] == module_qn
            is_tag = language is None and is_read
            is_asked = is_tag or language in cs.JS_TS_LANGUAGES
            if asked is not resolver or resolving or not is_asked:
                return answered()
            assert not constructing, "a JS/TS call says it constructs"
            query = JsTsNameQuery(
                call_name,
                dict(local_var_types or {}),
                class_context,
                caller_qn,
                self.nodes.get(caller_qn or ""),
                call_point,
                receiver,
                is_read,
                is_tag,
            )
            resolving.append(call_name)
            found = answered()
            resolving.pop()
            self.asked.setdefault(module_qn, []).append(query)
            self.answers.setdefault(module_qn, []).append(_answer(asked, found))
            return found

        patch.setattr(CallProcessor, "_record_js_parameter_names", noted)
        patch.setattr(CallResolver, "resolve_function_call", recorded)


def _answer(resolver: CallResolver, found: tuple[str, str] | None) -> JsTsResolvedName:
    """What `resolver` has just answered, as the engine hands it back."""
    callee = None if found is None else (str(found[0]), found[1])
    verdict = resolver.last_verdict
    winner = None
    if isinstance(verdict, NameMatch):
        winner, verdict = (
            (verdict.target, verdict.candidates),
            resolution_label(verdict),
        )
    return JsTsResolvedName(callee, str(verdict), winner, resolver.last_bound_member)


class Read(Indexed[_Recorder]):
    """An indexed repository with what each JS/TS call's name resolves to,
    Python's answers and the engine's."""

    def __init__(self, repo: Path, scratch: Path) -> None:
        super().__init__(repo, scratch, _Recorder)

    def engine(self) -> dict[str, list[JsTsResolvedName | None]]:
        return js_ts_engine.js_ts_resolved_names(
            self.linked, self.python.asked, self.python.expression_types
        )

    def of(self, caller: str) -> tuple[str, ...]:
        """What the names the callers of a name after the project's call
        resolve to, as `Corner.names` writes them, each once in a row."""
        caller_qn = f"{PROJECT}.{caller}"
        shown = [
            f"{query.name}: {_shown(answer)}"
            for module_qn, asked in self.python.asked.items()
            for query, answer in zip(asked, self.python.answers[module_qn], strict=True)
            if query.caller_qn == caller_qn
        ]
        return tuple(name for name, _ in groupby(shown))


def _shown(answer: JsTsResolvedName) -> str:
    name = answer.callee[1].removeprefix(f"{PROJECT}.") if answer.callee else "-"
    if answer.winner is not None:
        return f"{name} ~{answer.winner[1]}"
    return f"{name}{_RESOLVED_BY[answer.verdict]}"


class Size(NamedTuple):
    """How many names were compared, how many reach a definition, and how
    many of those exactly."""

    names: int
    found: int
    exact: int


def _assert_same(read: Read) -> Size:
    engine = read.engine()
    differences: list[str] = []
    seen: Counter[bool] = Counter()
    for module_qn, asked in read.python.asked.items():
        for query, python, found in zip(
            asked, read.python.answers[module_qn], engine[module_qn], strict=True
        ):
            if python.callee is not None:
                seen[python.verdict == cs.EdgeResolution.EXACT] += 1
            if found != python:
                differences.append(
                    f"{read.paths.get(module_qn)} {query}\n  - {python}\n  + {found}"
                )
    assert not differences, (
        f"{len(differences)} names resolve to another definition, Python's as - "
        f"and the engine's as +; the first {_SHOWN}:\n"
        + "\n".join(differences[:_SHOWN])
    )
    return Size(sum(map(len, read.python.asked.values())), seen.total(), seen[True])


class TestTheNamesArePythons:
    @pytest.mark.parametrize("corner", sorted(CORNERS))
    def test_on_each_corner(self, corner: str, tmp_path: Path) -> None:
        files, names = CORNERS[corner]
        read = Read(written_repo(tmp_path / "repo", files), tmp_path)

        assert {caller: read.of(caller) for caller in names} == names
        assert _assert_same(read).names

    def test_on_every_js_ts_source_the_tests_write(self, tmp_path: Path) -> None:
        files = {
            f"s{index:04d}/s{extension}": text
            for index, (extension, text) in enumerate(written_snippets())
        }

        size = _assert_same(Read(written_repo(tmp_path / "repo", files), tmp_path))
        # The corpus must not shrink unnoticed.
        assert size.names > 9_800
        assert size.found > 2_700
        assert size.exact > 2_200

    @pytest.mark.parametrize("seed", _SEEDS)
    def test_on_generated_calls(self, seed: int, tmp_path: Path) -> None:
        sources = generated_name_sources(random.Random(seed), _GENERATED)
        files = {
            f"g{index:04d}{extension}": text
            for index, (extension, text) in enumerate(sources)
        }

        size = _assert_same(
            Read(written_repo(tmp_path / "repo", NAMES_LIBRARY | files), tmp_path)
        )
        assert size.names > 3_100
        assert size.found > 890
        assert size.exact > 640

    def test_on_damaged_sources(self, tmp_path: Path) -> None:
        rng = random.Random(_SEEDS[0])
        sources = rng.sample(written_snippets(), _DAMAGED)
        sources += generated_name_sources(rng, _DAMAGED // 4)
        files = {
            f"d{index:04d}{extension}": damaged(rng, text)
            for index, (extension, text) in enumerate(sources)
        }

        size = _assert_same(
            Read(written_repo(tmp_path / "repo", NAMES_LIBRARY | files), tmp_path)
        )
        assert size.found > 950
        assert size.exact > 700


@pytest.fixture(scope="module")
def generated(tmp_path_factory: pytest.TempPathFactory) -> Read:
    """One generated repository, for the tests that ask the engine again."""
    root = tmp_path_factory.mktemp("read")
    sources = generated_name_sources(random.Random(_SEEDS[0]), 40)
    files = {
        f"g{index:04d}{extension}": text
        for index, (extension, text) in enumerate(sources)
    }
    return Read(written_repo(root / "repo", NAMES_LIBRARY | files), root)


# The source alone tells nothing of what `k.Thing` constructs; the compiler does.
TOLD = Compiled(
    {
        "a.ts": (
            "class Kit { go() {} }\nclass Lid { go() {} }\n"
            "function f(k) { new k.Thing().go(); }\n"
        )
    },
    lambda: SemanticFacts(
        checked_files=frozenset({"a.ts"}),
        expression_types={("a.ts", 3, 16): _declared(_Point("a.ts", 1, 0))},
    ),
)


class TestTheEngineIsAsked:
    def test_on_one_thread_two_and_every_core(self, generated: Read) -> None:
        def on(threads: int) -> dict[str, list[JsTsResolvedName | None]]:
            made = engine_frame.new_engine(threads)
            assert made is not None, "the extension lacks the engine; rebuild it"
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(engine_frame, "engine", lambda: made)
                return generated.engine()

        one = on(1)

        assert one == generated.engine()
        assert on(2) == one

    def test_a_caller_its_file_does_not_hold_has_no_answer(
        self, tmp_path: Path
    ) -> None:
        source = "function go() {}\nfunction f() { go(); }\n"
        read = Read(written_repo(tmp_path / "repo", {"a.js": source}), tmp_path)
        (query,) = read.python.asked[f"{PROJECT}.a"]
        assert query.caller is not None
        start, end, kind = query.caller
        beside = query._replace(caller=(start, end - 1, kind))

        found = js_ts_engine.js_ts_resolved_names(
            read.linked,
            {f"{PROJECT}.a": [beside, query], f"{PROJECT}.gone": [query]},
        )

        assert found == {
            f"{PROJECT}.a": [None, *read.python.answers[f"{PROJECT}.a"]],
            f"{PROJECT}.gone": [None],
        }

    def test_a_file_gone_since_the_fold_has_no_answer(self, tmp_path: Path) -> None:
        source = "function go() {}\nfunction f() { go(); }\n"
        read = Read(written_repo(tmp_path / "repo", {"a.js": source}), tmp_path)
        assert _assert_same(read).exact == 1
        answered = read.engine()
        disk = read.linked_to_the_disk()
        assert js_ts_engine.js_ts_resolved_names(disk, read.python.asked) == answered
        (read.repo / "a.js").unlink()

        gone = js_ts_engine.js_ts_resolved_names(disk, read.python.asked)
        assert gone == {f"{PROJECT}.a": [None]}
        # One whose bytes the run holds is read from them.
        assert read.engine() == answered

    def test_a_chain_longer_than_the_bound_is_untyped(self, tmp_path: Path) -> None:
        source = (
            "class Kit { go() { return this; } }\nclass Lid { go() {} }\n"
            "function f() { new Kit().go(); }\n"
        )
        read = Read(written_repo(tmp_path / "repo", {"a.js": source}), tmp_path)
        module_qn = f"{PROJECT}.a"
        query = read.python.asked[module_qn][-1]

        def chained(hops: int) -> JsTsNameQuery:
            return query._replace(name=f"new Kit(){'.go()' * (hops - 1)}.go")

        most = cs.MAX_RECEIVER_CHAIN_HOPS
        held, dropped = js_ts_engine.js_ts_resolved_names(
            read.linked, {module_qn: [chained(most), chained(most + 1)]}
        )[module_qn]

        assert held == read.python.answers[module_qn][-1]
        assert held is not None
        assert held.verdict == cs.EdgeResolution.EXACT
        assert dropped is not None
        assert dropped.callee is None

    def test_the_compilers_class_of_an_expression_types_a_chain(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        files, facts = TOLD
        _answering(monkeypatch, facts())

        read = Read(written_repo(tmp_path / "repo", files), tmp_path)

        assert read.of("a.f")[-1] == "new k.Thing().go: a.Kit.go"
        _assert_same(read)
        read.python.expression_types.clear()
        assert read.engine() != read.python.answers

    def test_an_extension_without_it_is_named(
        self, generated: Read, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(engine_frame, "engine", object)

        with pytest.raises(RuntimeError, match=re.escape(ex.JS_TS_ENGINE_MISSING)):
            js_ts_engine.js_ts_resolved_names(generated.linked, {})
