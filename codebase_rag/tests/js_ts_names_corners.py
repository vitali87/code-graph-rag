"""The repositories of single rules by which a call's name of JavaScript and
TypeScript resolves to a definition, one for each corner.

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

CORNERS: dict[str, Mapping[str, str | bytes]] = {
    # A parameter hides a function of the file; a class lends its members to no
    # bare name; a function expression's own name is its body's alone.
    "a_bare_name": {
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
    # The declaration around the call decides, not the file's or an import's.
    "a_name_bound_twice": {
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
    # The brace too many ends `f` before the call of what it binds.
    "a_scope_a_syntax_error_cuts": {
        "a.js": (
            "function f(k) {\n"
            "  const step = () => {};\n"
            "  if (k) { } }\n"
            "  step();\n"
            "}\n"
            "function g() { step(); }\n"
        ),
    },
    # `this` is an instance or the class, by the member the call is in; what one
    # side alone has, the other does not reach.
    "a_member_of_this": {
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
    # `this` of a function assigned to a prototype reaches its other members,
    # and those of the one it inherits from.
    "a_member_of_a_prototype": {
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
    # A literal is what its name is bound to, unless the name holds two of them
    # or a parameter hides it.
    "a_member_of_an_object": {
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
    # By its own name or another, off a namespace, through barrels, as the
    # default export and as the whole module.
    "an_import": {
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
    "a_required_module": {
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
    "an_alias_of_an_import": {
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
    # The file's first call has them worked out, and is no guess for it.
    "an_alias_of_a_guess": {
        "a.ts": (
            "import { make } from './gone';\n"
            "export * from './dom';\n"
            "const shared = make;\n"
            "function own() {}\n"
            "function f() { own(); shared(); make(); }\n"
        ),
        "dom.ts": "export function make() {}\n",
    },
    # A parameter or a local of the name is no class.
    "a_default_import_hidden": {
        "a.ts": (
            "import Shelf from './kit';\n"
            "function f(Shelf) { Shelf.create(); }\n"
            "function g() { const Shelf = k(); Shelf.create(); Shelf.make(); }\n"
            "function h() { Shelf.create(); Shelf.gone(); }\n"
        ),
        "kit.ts": _KIT,
    },
    "a_typed_receiver": {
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
    # Of a folder without an index: a definition of a module right under it.
    "a_member_of_a_package": {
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
    # A member that is a class is reached through a class or a module alone.
    "a_class_read_off_a_value": {
        "a.ts": (
            "import * as kit from './kit';\n"
            "class Outer { static Inner = class { go() {} }; m(k) { this.Inner(); new this.Inner(); k.Inner(); k.Box(); new kit.Box(); new Outer.Inner(); k.a.Box(); } }\n"
            "namespace ns { export class Deep { go() {} } }\n"
            "function f(k: Outer) { new k.Inner(); new ns.Deep(); new k.Deep(); k().Deep(); }\n"
        ),
        "kit.ts": _KIT,
    },
    "an_invoked_function": {
        "a.js": (
            "(function () { go(); })();\n"
            "(() => { go(); })();\n"
            "(function named() { named(); }).call(this);\n"
            "(async () => { await go(); })();\n"
            "function go() {}\n"
            "!function () { go(); }();\n"
        ),
    },
    # Each call types what the next is made on, unless it is itself a guess.
    "a_chain": {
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
    # What another package names is no namesake of the project's, a path the
    # project lacks may be.
    "a_name_of_another_package": {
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
    # On a receiver nothing types: the one member of the name the file sees,
    # one with a body before a signature.
    "the_only_member_of_its_name": {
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
    # What the classes that join a mixin agree on.
    "a_member_of_self": {
        "a.js": (
            "class One { m() { self.two(); self.three(); self.gone(); } }\n"
            "class Two { two() {} three() {} }\n"
            "class Joined extends One { two() {} }\n"
            "class Three extends Joined { three() {} }\n"
            "class Four extends Joined { three() {} }\n"
        ),
    },
    "a_component": {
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
    "a_file_of_no_plain_text": {
        "bom.js": b"\xef\xbb\xbfclass Box { open() {} }\nfunction f() { const a = new Box(); a.open(); go(); }\nfunction go() {}\n",
        "latin.js": b"class Box { open() {} }\nfunction f() { const \xe9 = new Box(); \xe9.open(); go(); }\nfunction go() {}\n",
        "wide.js": b"\xff\xfec\x00l\x00a\x00s\x00s\x00 \x00B\x00o\x00x\x00 \x00{\x00 \x00o\x00p\x00e\x00n\x00(\x00)\x00 \x00{\x00}\x00 \x00}\x00\n\x00f\x00u\x00n\x00c\x00t\x00i\x00o\x00n\x00 \x00f\x00(\x00)\x00 \x00{\x00 \x00n\x00e\x00w\x00 \x00B\x00o\x00x\x00(\x00)\x00.\x00o\x00p\x00e\x00n\x00(\x00)\x00;\x00 \x00}\x00\n\x00",
        "lines.js": b"class Box { open() {} }\r\nfunction f() {\r\n  new Box().open();\r\n  go();\r\n}\r\nfunction go() {}\r\n",
    },
    # `export *` binds nothing in the file itself, so its names are a guess.
    "a_module_passed_on_whole": {
        "a.ts": (
            "export * from './kit';\n"
            "export * from './gone';\n"
            "function f() { pack(); Box.create(); gone(); Lid.gone(); }\n"
        ),
        "kit.ts": _KIT,
    },
    # The nearest definition, a module's own before a function's.
    "a_name_of_several": {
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
    # Nothing calls a class: only a construction hands an instance on.
    "a_class_called_without_new": {
        "a.ts": (
            "import { Box } from './kit';\n"
            "import * as named from './named';\n"
            "import * as kit from './kit';\n"
            "class Kit { go() {} }\n"
            "function f(k) { Box(k).open(); Kit().go(); new named.Box().open(); new named.Crate().open(); new kit.Hidden().go(); new kit.Lid().seal(); }\n"
        ),
        "kit.ts": _KIT + ("class Hidden { go() {} }\nexport { Hidden as Shown };\n"),
        "named.ts": (
            "export { Hidden } from './kit';\n"
            "export { Box as Crate } from './kit';\n"
            "export { Gone as Box } from './kit';\n"
        ),
    },
    # A chain's first name: `this`, `super`, a class, a namespace, a variable, or
    # what hides one.
    "a_chain_from_a_name": {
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
    "a_member_two_classes_up": {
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
    # Recovered declarations and imports with no name: Python's lookup of star
    # imports read the first letter of each, and lost the file's calls.
    "a_name_the_parser_lost": {
        "a.ts": (
            "import { pack, Box as } from './kit';\n"
            "import * as kit from './kit';\n"
            "class Old { self() {} }\n"
            "function f() { pack(); const = new Old(); (kit as ).self(1); gone(); }\n"
        ),
        "b.js": ("class Old { ;([step]) { this.run(); } }\n"),
        "kit.ts": _KIT,
    },
    # `pack` is an imported function, so nothing is constructed off it.
    "a_namesake_nested_in_another": {
        "a.ts": (
            "import { pack } from './kit';\n"
            "class Kit { static both() { return () => { class pack { go() {} } }; } static run() { pack.pack(); new pack.pack(); } }\n"
        ),
        "kit.ts": _KIT,
    },
    # A protocol's method never runs: the class named after it does.
    "a_class_behind_a_protocol": {
        "a.ts": (
            "class Protocol {}\n"
            "class StoreProtocol extends Protocol { save() {} drop() {} }\n"
            "class Store { save() {} }\n"
            "function f(s: StoreProtocol) { s.save(); s.drop(); new StoreProtocol().save(); new StoreProtocol().drop(); }\n"
        ),
    },
    # An instance's class is constructed off it, the class's own is not.
    "a_class_in_a_field": {
        "a.ts": (
            "class Outer { Inner = class { go() {} }; m() { this.Inner(); new this.Inner(); } static s() { this.Inner(); } }\n"
            "function f() { const o = new Outer(); new o.Inner(); o.Inner(); }\n"
        ),
    },
    # One name in two mixins: the answer for the first is not the second's.
    "a_mixin_in_two_classes": {
        "a.js": (
            "class One { m() { self.go(); } }\n"
            "class Low extends One { go() {} }\n"
            "class Two { m() { self.go(); } }\n"
            "class Lower extends Two { go() {} }\n"
        ),
    },
    # A signature of the name is no second candidate.
    "a_mixin_with_a_promise": {
        "a.ts": (
            "interface Runs { run(): void }\n"
            "abstract class Base { abstract go(): void }\n"
            "class Mix extends Base { m() { self.run(); self.go(); } }\n"
            "class Both extends Mix implements Runs { }\n"
            "class Other extends Mix { run() {} go() {} }\n"
        ),
    },
    "an_import_of_what_is_not_exported": {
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
    # A local of the name somewhere in the file makes its bindings count; the
    # module's own two definitions leave none to choose.
    "a_name_the_module_gives_twice": {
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
    # The first of two declarations that start at one place.
    "a_variable_declared_twice": {
        "a.js": (
            "function f(k) { var x = { go() {} }; var x = k; x.go(); }\n"
            "function g(k) { var y = k; var y = { stop() {} }; y.stop(); }\n"
        ),
    },
    # A typed local of a namespace's name is no namespace.
    "a_local_over_a_namespace": {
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
    "a_default_import_of_anything": {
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
    # Python's `self.store.run()` reads an attribute; no JS/TS variable has a
    # dot in its name.
    "a_namespace_called_self": {
        "a.ts": (
            "import * as self from './kit';\n"
            "function f() { self.Box.create(); self.pack(); }\n"
        ),
        "kit.ts": _KIT,
    },
    # The parts of the name may spell the module's own path.
    "a_module_named_again": {
        "a.js": (
            "import * as lib from './lib/kit';\n"
            "function f() { lib.kit.pack(); lib.kit.Box.create(); lib.pack(); }\n"
        ),
        "lib/kit.ts": _KIT,
    },
    "a_module_named_as_its_class": {
        "a.js": ("const Lid = require('./Lid');\nfunction f() { Lid.seal(); }\n"),
        "Lid.js": (
            "class Lid { static seal() {} }\n"
            "class Other { static seal() {} }\n"
            "exports.seal = 1;\n"
        ),
    },
    # By a path or a package's name, or left as it is written.
    "an_import_that_leaves_the_project": {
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
    "a_barrel_of_other_packages": {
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
    # One below the caller's package is the nearer by one.
    "a_tie_between_far_definitions": {
        "p/a.ts": ("import { go } from './gone';\nfunction f() { go(); }\n"),
        "p/r/deep.ts": ("export function go() {}\n"),
        "z.ts": ("export function go() {}\n"),
    },
    # The first body decides, and an accessor or a plain value is none to call.
    "a_static_declared_twice": {
        "a.ts": (
            "class Box { open() {} static get made() { return pack; } static twice() {} static twice() {} static held = () => 1; static held() {} static first() {} static first = 5; static over(): void; static over(k?) {} }\n"
            "class Low extends Box { declare open: () => void; static twice() {} }\n"
            "function pack() {}\n"
            "function f() { new Low().open(); Box.made(); Box.twice(); Box.held(); Box.first(); Box.over(); Low.twice(); const l = new Low(); l.open(); }\n"
            "class Up extends Box { static m() { this.made(); this.twice(); this.held(); this.first(); this.over(); } }\n"
        ),
    },
    # A field hides the inherited method, one only declared does not.
    "a_field_over_a_method": {
        "a.ts": (
            "class Box { open() {} seal() {} }\n"
            "class Low extends Box { declare open: () => void; seal: () => void; m() { this.open(); this.seal(); } }\n"
        ),
    },
    "a_static_block_in_a_member": {
        "a.js": (
            "class Outer { static run() {} go() {} m() { class In { static { this.run(); this.go(); } } } static s() { class In { static { this.run(); this.go(); } } } }\n"
        ),
    },
    # What a static member returns, and types a chain does not go through.
    "a_chain_of_no_class": {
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
    "a_field_that_hides_a_hop": {
        "a.js": (
            "class Base { of() { return new Box(); } }\n"
            "class Kit extends Base { of; m() { this.of().open(); this.of(); } }\n"
            "class Box { open() {} }\n"
            "class Lid { open() {} }\n"
        ),
    },
    # Any name in it may be the object's, so the file's bindings say nothing.
    "a_with_block": {
        "a.js": (
            "function go() {}\n"
            "function f(k) { with (k) { go(); } const go = () => 1; go(); }\n"
            "function g() { go(); }\n"
        ),
    },
    # A second introduction of its name makes the class the block's alone.
    "a_class_of_a_block": {
        "a.js": (
            "function f(k) { { class Box {} Box = k; } new Box(); }\n"
            "function g(k) { { class Lid {} } k(function Lid() {}); new Lid(); }\n"
            "function h(k) { { class Tin {} } new Tin(); }\n"
        ),
    },
    # Declared, or overloaded, in one block of a namespace and called in another.
    "an_ambient_function": {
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
    "a_signature_after_its_body": {
        "a.ts": (
            "namespace two { export function run(k?) {} export function run(): void; export function f() { run(); } }\n"
            "function run() {}\n"
        ),
    },
    # A function's name, a loop's variable, a caught error and a callback's
    # parameter, each where it holds.
    "what_hides_an_object_around": {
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
    "a_function_expression_hides_nothing": {
        "a.js": (
            "const tools = { go() {} };\n"
            "function f(k) { k(function tools() {}, tools.go()); }\n"
            "function g(k) { k(function* tools() {}, () => tools.go()); }\n"
        ),
    },
}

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
