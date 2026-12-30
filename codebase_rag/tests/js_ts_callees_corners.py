"""The repositories of single rules by which a call of JavaScript and TypeScript
finds what it calls beside its name's own resolution, one for each corner.

`js_ts_recorded.py` indexes each and holds the graph to the answer recorded
from Python's code for them.
"""

from __future__ import annotations

from collections.abc import Mapping

_KIT = """\
export class Lid { seal() { return this; } open() {} static open() {} }
export class Box {
  open() {}
  close() {}
  static create(): Box { return new Box(); }
}
export class Crate extends Box { close() {} }
export class Bin { open() {} empty() {} }
export interface Holder { hold(): void }
"""

CORNERS: dict[str, Mapping[str, str | bytes]] = {
    # A guess names one visible class; the annotation proves it, or names
    # another's member. A union with null is its one member; one of two classes
    # says nothing.
    "an_annotation_names_the_class": {
        "kit.ts": _KIT,
        "a.ts": (
            'import { Box, Lid, Bin, Holder } from "./kit";\n'
            "function f(box: Box, lid?: Lid, bin: Bin | null | undefined, any, either: Box | Bin) {\n"
            "  box.open(); lid.open(); bin.open(); any.open(); any.empty(); either.open(); either.empty();\n"
            "  box.gone(); box.empty(); lid.seal();\n"
            "}\n"
            "const g = (box: Box): void => { [1].map(() => box.close()); };\n"
            "function h(box: Holder, lid: (Lid), bin: readonly Bin) { box.hold(); lid.open(); bin.open(); box.empty(); }\n"
            "function k() { const bin: Bin = make(); let lid: Lid; bin.open(); lid.open(); bin.empty(); const held: Map<string, Bin> = make(); held.empty(); const either: string | number = make(); either.empty(); }\n"
            "function l() { const either: Bin | Box = Box.create(); either.empty(); const held: Map<string, Box> = Box.create(); held.empty(); }\n"
        ),
    },
    # A primitive, an array, a type of the platform or of a package proves that no
    # class here is meant; a type parameter or a type nothing declares proves
    # nothing.
    "a_type_of_no_class_of_the_project": {
        "kit.ts": _KIT,
        "a.ts": (
            'import { Box } from "./kit";\n'
            'import { Bin } from "bins";\n'
            'import type * as shelf from "shelf";\n'
            "class Tub { empty() {} }\n"
            "function f<T>(a: string, b: Box[], c: Map<string, Box>, d: [Box], e: any) {\n"
            "  a.empty(); b.empty(); c.empty(); d.empty(); e.empty();\n"
            "}\n"
            "function g<T>(a: Bin, b: T, c: Gone, d: shelf.Bin, e: string | number, i: string | Gone, j: { empty(): void }) {\n"
            "  a.empty(); b.empty(); c.empty(); d.empty(); e.empty(); i.empty(); j.empty();\n"
            "}\n"
            "function h(a: Request, b: ReadonlyArray<Box>, c: Buffer, d: Error, e: Boolean) {\n"
            "  a.empty(); b.empty(); c.empty(); d.empty(); e.empty();\n"
            "}\n"
        ),
        "b.ts": (
            "class Tub { empty() {} }\n"
            "class Request { open() {} }\n"
            "function f(a: Request, b) { a.empty(); a.open(); b.empty(); }\n"
        ),
        "c.ts": (
            'import { Bin } from "./kit";\n'
            "function f(a: string, b, c: Map<string, Bin>) { a.empty(); b.empty(); c.empty(); }\n"
        ),
    },
    # The nearest declaration of the type's name decides: the module's own proves
    # a guess, a function's or a namespace's names no definition that can be
    # compared.
    "a_type_declared_around_the_call": {
        "kit.ts": _KIT,
        "a.ts": (
            'import { Box as Case, Bin } from "./kit";\n'
            "export class Tub { empty() {} fill() {} }\n"
            "enum Kind { One }\n"
            "export abstract class Urn { abstract pour(): void; fill() {} }\n"
            "function f(a: Tub, b: Case, c: Urn, d: Kind) { a.empty(); b.open(); c.pour(); c.fill(); d.fill(); }\n"
            "function g() { class Tub { fill() {} } return (a: Tub, b: Bin) => { a.fill(); b.fill(); }; }\n"
            "function h<Tub>(a: Tub) { a.fill(); a.empty(); }\n"
            "class Shelf<Bin> { m(a: Bin) { a.empty(); } }\n"
            "namespace inner { export class Bin { open() {} } function k(a: Bin) { a.open(); a.empty(); } }\n"
        ),
    },
    # Read where it is declared, its parameters bound to the arguments, no deeper
    # than a bound: aliases of each other name nothing.
    "an_alias_stands_for_its_type": {
        "kit.ts": _KIT
        + (
            "export type Case = Box;\n"
            "export type Maybe<T> = T | null;\n"
            "export type Deep = Maybe<Case>;\n"
            "export type Text = string;\n"
            "export type Pair<A, B> = B;\n"
            "export type Turn<T> = Pair<Text, T>;\n"
            "type Loop = Pool; type Pool = Loop;\n"
            "export type Round = Loop | Pool;\n"
        ),
        "a.ts": (
            'import { Case, Maybe, Deep, Text, Pair, Turn, Round } from "./kit";\n'
            'import * as kit from "./kit";\n'
            "type Local = kit.Bin;\n"
            "export type Shown = Local;\n"
            "function f(a: Case, b: Maybe<Case>, c: Deep, d: Text, e: Round, g: Pair<Text, Case>) {\n"
            "  a.open(); b.open(); c.open(); d.open(); e.open(); g.open();\n"
            "}\n"
            "function h(a: kit.Box, b: Local, c: Shown, d: Turn<kit.Bin>, e: kit.Case, g: Pair<Case, Text>, i: kit.Text, j: kit.Maybe<Local>) {\n"
            "  a.open(); b.open(); c.open(); d.open(); e.open(); g.open(); i.open(); j.open(); j.empty();\n"
            "}\n"
        ),
        "chain.ts": (
            'import { Bin } from "./kit";\n'
            "type A0 = A1;\n"
            "type A1 = A2;\n"
            "type A2 = A3;\n"
            "type A3 = A4;\n"
            "type A4 = A5;\n"
            "type A5 = A6;\n"
            "type A6 = A7;\n"
            "type A7 = A8;\n"
            "type A8 = A9;\n"
            "type A9 = Bin;\n"
            "function f(a: A1, b: A0, c: A2) { a.open(); b.open(); c.open(); }\n"
        ),
    },
    # `Readonly` and its like are read through, in an annotation and in a cast,
    # unless the project declares the name; `Pick` may have lost any member.
    "a_utility_type_keeps_its_members": {
        "kit.ts": _KIT,
        "a.ts": (
            'import { Box, Bin } from "./kit";\n'
            'function f(a: Readonly<Box>, b: Partial<Readonly<Bin>>, c: Pick<Box, "open">, d: Record<string, Bin>, e: Promise<Box>, g: NonNullable<Bin>, h: Readonly) {\n'
            "  a.open(); b.open(); c.open(); d.open(); e.open(); g.open(); h.open(); d.empty(); e.empty();\n"
            "}\n"
            "function g(a) {\n"
            "  (a as Readonly<Box>).open(); (a as Required<Partial<Bin>>).open(); (a as Readonly).open();\n"
            '  (a as Required<Gone<Bin>>).open(); (a as Pick<Box, "open">).open(); (a as Readonly<string[]>).open(); (a as Readonly<unknown>).empty();\n'
            "}\n"
        ),
        "b.ts": (
            'import { Bin } from "./kit";\n'
            "class Readonly<T> { open() {} }\n"
            "type Partial<T> = Bin;\n"
            "function h(a: Gone<Bin>, b) { a.open(); (b as Required<Gone<Bin>>).open(); }\n"
            "function f(a: Readonly<Bin>, b) { a.open(); (b as Readonly<Bin>).open(); (b as Partial<string>).open(); }\n"
            "function g(b) { type Required<T> = T; (b as Required<Bin>).open(); (b as Required<Bin>).empty(); }\n"
        ),
    },
    # In place of the receiver: an instance of it, so no static member, whatever a
    # variable of the name holds.
    "a_cast_names_the_type": {
        "kit.ts": _KIT,
        "a.ts": (
            'import { Box, Lid, Bin } from "./kit";\n'
            'import * as kit from "./kit";\n'
            'import * as far from "far";\n'
            "function f(a, Lid) {\n"
            "  (a as Box).open(); (<Lid>a).open(); (a as Box<number>)!.close(); (a as kit.Lid).open(); (a as kit.Gone).open();\n"
            "  (a as any).empty(); (a as Box | Bin).empty(); (a as far.Bin).empty(); ((a as Lid)).seal(); (a satisfies Bin).empty();\n"
            "  (a as kit.Box).create(); (a as Box).inner.open(); (a as Bin).open.call(a);\n"
            "}\n"
            "function g<T>(a) { class Box { open() {} } (a as Box).open(); (a as T).empty(); (a as kit.Crate).open(); }\n"
            "function h(Box: { open(): void }) { (Box as Box).open(); Box.open(); }\n"
        ),
    },
    # A plain name, perhaps marked, of `@param` or `@type`; not a `@template`
    # name, a union or a function type.
    "jsdoc_types_a_javascript_receiver": {
        "kit.js": (
            "export class Lid { seal() {} open() {} }\n"
            "export class Box { open() {} }\n"
            "export class Bin { open() {} empty() {} }\n"
        ),
        "a.js": (
            'import { Box, Lid, Bin } from "./kit";\n'
            'import * as kit from "./kit";\n'
            'import { far } from "bins";\n'
            "const Tub = class { open() {} };\n"
            "/**\n"
            " * @template T, U\n"
            " * @template {Bin} V\n"
            " * @param {Box} a\n"
            " * @param {?Lid} b the lid\n"
            " * @param {!Bin=} [c]\n"
            " * @param {*} d\n"
            " * @param {T} e\n"
            " * @param {kit.Bin} g\n"
            " */\n"
            "function f(a, b, c, d, e, g) { a.open(); b.open(); c.open(); d.open(); d.empty(); e.empty(); g.open(); }\n"
            "/**\n"
            " * @template Lid\n"
            " * @param {Lid} a\n"
            " * @param {Tub} b\n"
            " * @param {far.Bin[]} c\n"
            " */\n"
            "function h(a, b, c) { a.open(); b.open(); c.empty(); }\n"
            "/** @param {Box|Bin} a @param {function(Bin)} b @param {V} c @param {string} d @param {Array<Bin>} e\n"
            " * @template U , V */\n"
            "const g = (a, b, c, d, e) => { a.empty(); b.empty(); c.empty(); d.empty(); e.empty(); };\n"
            "class Shelf {\n"
            "  /** @type {Bin} */\n"
            "  bin = make();\n"
            "  /** @type {Lid | null} */\n"
            "  lid;\n"
            "  constructor() {\n"
            "    /** @type {Box} */\n"
            "    this.box = make();\n"
            "    /** @type {Gone} */\n"
            "    this.gone = make();\n"
            "  }\n"
            "  m() { this.bin.open(); this.lid.open(); this.box.open(); this.gone.open(); this.bin.gone(); }\n"
            "}\n"
        ),
        "b.ts": (
            'import { Bin } from "./kit";\n'
            "/** @param {Bin} a */\n"
            "function f(a) { a.open(); }\n"
            "class Shelf { /** @type {Bin} */ bin = make(); m() { this.bin.open(); } }\n"
        ),
    },
    # By the class it constructs or a factory hands back, when no other write can
    # have come before the read.
    "a_value_types_its_variable": {
        "kit.js": (
            "export class Lid { open() {} }\n"
            "export class Box { open() {} empty() {} }\n"
            "export class Bin { open() {} empty() {} }\n"
            "export function pack() { return new Box(); }\n"
            "export function open() { const lid = new Lid(); return { lid, box: new Box(), bin: other }; }\n"
            "export const either = (x) => x ? new Box() : new Bin();\n"
            "export function many(x) { if (x) { return new Box(); } return new Bin(); }\n"
            "export function maybe(x) { if (x) { return null; } return new Bin(); }\n"
            "export function* walk() { return new Bin(); }\n"
        ),
        "a.js": (
            'import { Box, Lid, Bin, pack, open, either, many, maybe, walk } from "./kit";\n'
            "const top = new Box();\n"
            "const outer = (0, make)();\n"
            "function f(x) {\n"
            "  const a = pack(); a.open(); const { lid, box: b, bin } = open(); lid.open(); bin.open();\n"
            "  const c = many(); c.open(); const d = maybe(); d.open(); const e = walk(); e.open(); top.open(); outer.open();\n"
            "}\n"
            "function g() { let a = new Box(); a = other(); a.open(); let b = new Box(); b.open(); b = other(); }\n"
            "function h() { let a = new Box(); for (;;) { a.open(); a = other(); } }\n"
            "function k() { let a = new Box(); const later = () => { a = other(); }; a.open(); return () => a.open(); }\n"
            "function m() { for (let a = new Box(); a.open(); a = other()) { a.open(); } }\n"
            "function n(pack, x) { const a = pack(); a.open(); const b = x; b.open(); const [c] = pack(); c.open(); }\n"
            "function p() { while (x) { const a = pack(); a.open(); } a.open(); try { q(); } catch (a) { a.open(); } }\n"
            "let late = new Box(); function r() { late.open(); } late = other();\n"
            "let soon = new Box(); function s() { soon.open(); soon = other(); }\n"
        ),
    },
    # A generator, an async function, a name the call or the `new` reads from
    # nearer, returns that differ: each leaves the variable without a class.
    "a_factory_that_cannot_be_read": {
        "kit.js": (
            "export class Lid { open() {} }\n"
            "export class Box { open() {} }\n"
            "export class Bin { open() {} }\n"
            "export const hide = (Box) => new Box();\n"
            "export function via() { const made = new Box(); return made; }\n"
            "Box.build = function () { return new Bin(); };\n"
            "export function inner() { class Box { open() {} } return new Box(); }\n"
            "export function mixed(x) { if (x) { return new Bin(); } return x; }\n"
            "export async function later() { return new Bin(); }\n"
            "export function* walk() { return new Bin(); }\n"
            'export function open() { const other = { lid: new Bin() }; return { lid: new Lid(), "box": new Box() }; }\n'
            "export function pair(x) { if (x) { return { lid: new Lid(), box: new Box() }; } return { lid: new Bin(), box: new Box() }; }\n"
        ),
        "index.js": ('export { open, pair, inner } from "./kit";\n'),
        "b.js": (
            'import { Box, hide, inner, mixed, later, walk, via } from "./kit";\n'
            "class A { constructor() { this.x = hide(); this.y = inner(); this.z = mixed(); } m() { this.x.open(); this.y.open(); this.z.open(); } }\n"
            "class B { constructor() { this.x = later(); this.y = walk(); this.z = via(); } m() { this.x.open(); this.y.open(); this.z.open(); } }\n"
            'import * as kit from "./kit";\n'
            "function own() { return new Box(); }\n"
            "class D { constructor(own, kit) { this.x = own(); this.y = kit.via(); } m() { this.x.open(); this.y.open(); } }\n"
            "class E { constructor() { this.x = own(); this.y = kit.via(); } m() { this.x.open(); this.y.open(); } }\n"
            "class C { constructor(via, Bin) { this.x = via(); this.y = new Bin(); this.z = Box.build(); } m() { this.x.open(); this.y.open(); this.z.open(); } }\n"
        ),
        "a.js": (
            'import { Box, hide, mixed, later, walk } from "./kit";\n'
            'import { open, pair, inner } from "./index";\n'
            "function f() {\n"
            "  const a = hide(); a.open(); const b = inner(); b.open(); const c = mixed(); c.open();\n"
            "  const d = later(); d.open(); const e = walk(); e.open();\n"
            "  const { lid, box } = open(); lid.open(); box.open();\n"
            "}\n"
            "function g() { const { lid, box } = pair(); lid.open(); box.open(); }\n"
            "function h(open, Box) { const { lid } = open(); lid.open(); const a = new Box(); a.open(); }\n"
        ),
    },
    # It may still run first in a loop the read is in, unless each round declares
    # the variable again.
    "a_write_after_the_read": {
        "a.js": (
            "class Pen { log() {} }\n"
            "class Cup { only() {} static make() { return new Cup(); } }\n"
            "Cup.named = tip;\n"
            "function tip() { return new Cup(); }\n"
            "function plain() { let a = Cup.named(); a.only(); a = other(); }\n"
            "function loop() { let a = Cup.named(); for (;;) { a.only(); a = other(); } }\n"
            "function inner() { for (;;) { let a = Cup.named(); a.only(); a = other(); } }\n"
            "function head() { for (let a = Cup.named(); a.only(); a = other()) {} }\n"
            "function own() { let Date = Cup.named(); Date = other(); Date.log(); }\n"
            "function ends() { let Date = make(); function in1() { Date.log(); } Date = new Pen(); return in1; }\n"
            "function holds() { let Date = Cup.named(); function in2() { Date.log(); Date.only(); } return in2; }\n"
            "function lost() { let Date = make(); function in3() { Date.log(); } Date = make(); return in3; }\n"
        ),
    },
    # A static factory, one assigned to the class, and a chain through an
    # instance.
    "a_member_of_what_a_call_hands_back": {
        "kit.js": (
            "export class Lid { open() {} }\n"
            "export class Box { static make() { return new Box(); } turn() { return new Bin(); } self() { return this; } open() {} }\n"
            "export class Bin { open() {} empty() {} }\n"
            "Box.build = function () { return new Bin(); };\n"
            "Box.named = helper;\n"
            "Box.extra ||= helper;\n"
            "Box.inner = function (x) { if (x) { class Lid { open() {} } return new Lid(); } };\n"
            "Box.hide = (Lid) => new Lid();\n"
            "function helper() { return new Lid(); }\n"
        ),
        "a.js": (
            'import { Box, Bin, Lid } from "./kit";\n'
            'import * as kit from "./kit";\n'
            "function f() {\n"
            "  const a = Box.make(); a.open(); const b = new Box().turn(); b.open(); const c = Box.build(); c.open();\n"
            "  const d = Box.named(); d.open(); const e = new Box().self().turn(); e.open(); const g = kit.helper(); g.open();\n"
            "  const h = new Box().gone(); h.open(); const i = Box.make().self(); i.open();\n"
            "  const j = Box.extra(); j.open(); const k = Box.inner(); k.open(); const l = Box.hide(); l.open();\n"
            "}\n"
        ),
    },
    # By its annotation, its getter's return, or the one class of every value the
    # class writes to it; the nearest class that has the field decides.
    "a_field_types_what_is_read_through_it": {
        "kit.ts": _KIT,
        "a.ts": (
            'import { Box, Lid, Bin, Crate } from "./kit";\n'
            "class Rack { bin: Bin; low = new Box(); static top = new Lid(); hidden: Bin; get lit(): Lid { return make(); } }\n"
            "class Shelf extends Rack {\n"
            "  box = new Box(); lid; made; either; key; hidden; count = 0; private crate: Crate;\n"
            "  constructor(private bag: Bin, plain: Lid) { super(); this.lid = new Lid(); this.either = new Box(); }\n"
            "  set made(x) { this.either = new Bin(); }\n"
            "  get got(): Bin { return make(); }\n"
            "  get loose() { return new Bin(); }\n"
            "  m() {\n"
            "    this.box.open(); this.lid.open(); this.either.open(); this.bin.open(); this.low.open(); this.top.open();\n"
            "    this.hidden.open(); this.bag.open(); this.plain.open(); this.got.open(); this.loose.open(); this.lit.open();\n"
            "    this.crate.open(); this.crate.close(); this.count.open(); this.gone.open(); this.made.open();\n"
            "  }\n"
            "  static s() { this.box.open(); this.lid.open(); }\n"
            "  static { this.box.open(); }\n"
            "  n = () => { this.box.open(); };\n"
            "  o() { const self = this; return function () { this.box.open(); self.box.open(); }; }\n"
            "}\n"
            "class Case { static get spot(): Lid { return make(); } constructor() { this.spot = new Box(); } m() { this.spot.open(); } }\n"
            "function f(shelf: Shelf, rack: Rack) { shelf.box.open(); shelf.bin.open(); shelf.lit.open(); rack.low.open(); shelf.gone.open(); }\n"
            'class Room { shelf: Shelf; m() { this.shelf.bin.open(); this.shelf!.lit.open(); this.shelf.gone.bin.open(); this["shelf"].bin.open(); } }\n'
            "export default class { bin: Bin; m() { this.bin.open(); } }\n"
        ),
    },
    # A computed key, a pattern or an operator may write any value; a string key
    # and another object's field are read for what they are.
    "a_write_that_hides_its_value": {
        "kit.js": ("export class Box { open() {} }\nexport class Bin { open() {} }\n"),
        "a.js": (
            'import { Box, Bin } from "./kit";\n'
            "class A { constructor() { this.x = new Box(); this[key] = 1; } m() { this.x.open(); } }\n"
            "class B { constructor() { this.x = new Box(); [this.x] = make(); } m() { this.x.open(); } }\n"
            "class C { constructor() { this.x = new Box(); this.x ||= new Box(); } m() { this.x.open(); } }\n"
            'class D { constructor() { this["x"] = new Box(); this["y"] = 1; } m() { this.x.open(); } }\n'
            "class E { constructor() { this.x = new Box(); other.x = new Bin(); [this.y] = make(); } m() { this.x.open(); } }\n"
            "class F { constructor() { this.x = new Box(); this.x++; } m() { this.x.open(); } }\n"
            "class G { constructor() { this.x = new Box(); class In { m() { this.x = new Bin(); } } } static s() { this.x = new Bin(); } m() { this.x.open(); } }\n"
            "class H { constructor() { this.x = new Box(); this.x = new Bin(); } m() { this.x.open(); } }\n"
            "class I { constructor() { this.x = new Box(); this[`x`] = 1; } m() { this.x.open(); } }\n"
            "class J { constructor() { this.x = new Box(); } m() { this.x.open(); const o = { x() { this.x = new Bin(); } }; } }\n"
        ),
    },
    # Of the module's function, a class's static method or a namespace's; a nearer
    # binding of the name is read instead, and one that may be written over is
    # not.
    "an_awaited_call_is_its_result": {
        "kit.ts": (
            "export class Box { open() {} static async load(): Promise<Box> { return new Box(); } }\n"
            "export class Bin { open() {} static open() {} }\n"
            "export async function pack() { return new Box(); }\n"
            "export function far(): Promise<Bin> { return gone(); }\n"
            'export async function text(): Promise<string> { return ""; }\n'
        ),
        "a.ts": (
            'import { Box, Bin, pack, far, text } from "./kit";\n'
            'import * as kit from "./kit";\n'
            "async function own() { return new Bin(); }\n"
            "async function f() {\n"
            "  (await pack()).open(); (await far()).open(); (await own()).open(); (await Box.load()).open(); (await kit.pack()).open();\n"
            "  (await text()).open(); (await gone()).open(); (await kit.gone()).open(); (await pack).open(); (await kit.Box.load()).open();\n"
            "  const a = await pack(); a.open(); const b = await (own()); b.open(); const c = await gone(); c.open();\n"
            "}\n"
            "async function g(far) {\n"
            "  async function pack() { return new Bin(); }\n"
            "  const own = async () => new Box();\n"
            "  let late = async () => new Box(); late = other;\n"
            "  (await pack()).open(); (await own()).open(); (await far()).open(); (await late()).open(); (await own.x()).open();\n"
            "}\n"
        ),
    },
    # `Box.open()` where a parameter or a local is called `Box` is a guess, until
    # its declaration says what it is.
    "a_class_a_nearer_value_hides": {
        "kit.ts": _KIT + ("export default Box;\n"),
        "a.ts": (
            'import { Box, Lid, Bin } from "./kit";\n'
            'import Case from "./kit";\n'
            "class Tub { static fill() {} fill() {} }\n"
            "function f(Box, Lid: Lid, Bin: Box) { Box.create(); Lid.open(); Bin.open(); Lid.seal(); Box.gone(); }\n"
            "function g() { const Tub = new Bin(); Tub.fill(); Tub.open(); { const Bin = make(); Bin.open(); } Bin.open(); }\n"
            "function h(Tub) { Tub.fill(); Tub?.fill(); return () => Tub.fill(); }\n"
            "const Own = class Own { static make() {} m() { Own.make(); } };\n"
            "export const Shown = class Shown { static make() {} m() { Shown.make(); } };\n"
            "function k() { const Tub = class Tub { static fill() {} m() { Tub.fill(); } }; Tub.fill(); }\n"
            "Tub.fill();\n"
        ),
    },
    # The class an import names has it, though the barrel exports the class alone;
    # no local of the name, no namespace.
    "a_static_member_through_a_barrel": {
        "kit.ts": _KIT,
        "index.ts": (
            'export { Box, Lid as Cap } from "./kit";\nexport * as all from "./kit";\n'
        ),
        "a.ts": (
            'import { Box, Cap, all } from "./index";\n'
            'import * as whole from "./index";\n'
            "function f() { Box.create(); Cap.open(); Box.gone(); all.Box.create(); whole.Cap.open(); all.create(); Cap.seal(); }\n"
            "function g(Cap) { Cap.open(); { const Box = make(); Box.create(); } }\n"
        ),
    },
    # `console.log()` where nothing binds the name; one the module declares, or a
    # property the project adds to `globalThis`, is its own.
    "a_global_value_is_not_the_projects": {
        "a.js": (
            "class Pen { log() {} now() {} mark() {} }\n"
            "function f(console) { console.log(); Date.now(); }\n"
            "function g() { console.log(); Date.now(); globalThis.console.log(); globalThis.pen.mark(); gone.mark(); globalThis.Date.now(); Math.console.log(); }\n"
            "function h(globalThis) { globalThis.console.log(); }\n"
            "const k = function Date() { Date.log(); return () => Date.log(); };\n"
        ),
        "b.js": (
            "class Pen { log() {} }\n"
            "const console = new Pen();\n"
            "function f() { console.log(); Math.log(); }\n"
        ),
        "e.ts": ("function f(a: Request) { a.console.log(); }\n"),
        "c.js": (
            'import { Pen as Date } from "./d";\n'
            'import { cap as Math, gone as JSON } from "./d";\n'
            "function f() { Date.now(); Math.mark(); JSON.only(); }\n"
        ),
        "d.js": (
            "export class Pen { static now() {} }\n"
            "export class Cap { now() {} mark() {} only() {} }\n"
            "export const cap = new Cap();\n"
        ),
    },
    # The nearest class that declares it: a base's is hidden by a field, an
    # accessor or an abstract signature, never by a static member, which no
    # instance reaches.
    "the_member_an_instance_runs": {
        "kit.ts": (
            "export class Base { size() {} open() {} fill() {} pour() {} stay() {} }\n"
            "export class Box extends Base { size() {} static open() {} fill = 1; get pour() { return 1; } }\n"
            "export abstract class Tub extends Base { abstract size(): void; stay(): void; }\n"
            "export interface Cup extends Base { stay(): void }\n"
            "export class Both { static turn() {} turn() {} static only() {} static slot = 1; slot() {} }\n"
            "export class Key extends Base { ['size']() {} 'open'() {} }\n"
            "export function Fn() { function help() {} }\n"
            "Fn.prototype.run = function () {};\n"
        ),
        "a.ts": (
            'import { Base, Box, Tub, Cup, Both, Key, Fn } from "./kit";\n'
            "function g(a: Key) { a.size(); a.open(); a.pour(); }\n"
            "function f(a: Box, b: Tub, c: Cup, d: Both, e: Fn) {\n"
            "  a.size(); a.open(); a.fill(); a.pour(); a.stay(); b.size(); b.stay(); b.open(); c.stay(); c.open();\n"
            "  d.turn(); d.only(); d.slot(); e.run(); e.help();\n"
            "}\n"
        ),
    },
    # By the annotation of the array it is read from; a string index names a
    # property.
    "an_element_of_an_array": {
        "kit.ts": _KIT + ("export type Boxes = Box[];\n"),
        "a.ts": (
            'import { Box, Bin, Lid, Boxes } from "./kit";\n'
            "function f(a: Box[], b: Array<Bin>, c: readonly Lid[], d: Boxes, e: ReadonlyArray<Bin>, g: Bin, h, i: Map<number, Bin>) {\n"
            "  a[0].open(); b[1].open(); c[i].open(); d[0].open(); e[0].open(); g[0].open(); h[0].open(); i[0].open();\n"
            '  a["x"].open(); a[`x`].open(); a.b[0].open(); a[0][1].open();\n'
            "  const j: (Bin)[] = make(); j[0].open(); const [k]: Bin[] = make(); k[0].open();\n"
            "}\n"
        ),
        "b.ts": (
            'import { Bin, Lid } from "./kit";\n'
            "type Array<T> = Lid[];\n"
            "type Loop = Pool; type Pool = Loop;\n"
            "function f(a: Array<Bin>, b: ReadonlyArray, c: Loop) { a[0].open(); b[0].open(); c[0].open(); }\n"
        ),
        "c.ts": (
            'import { ReadonlyArray } from "arrays";\n'
            'import { Bin } from "./kit";\n'
            "function f(a: ReadonlyArray<Bin>) { a[0].open(); }\n"
        ),
    },
    # An invoked function's place, the function a `bind` wraps, the callee under
    # an operator the grammar puts around it, the class a `new` constructs.
    "the_name_a_call_is_written_by": {
        "kit.ts": _KIT,
        "a.ts": (
            'import { Box } from "./kit";\n'
            'import * as kit from "./kit";\n'
            "function go() {}\n"
            "function f(box: Box) {\n"
            "  (function () {})(); (function named() {})(); (() => {})(); (go)(); go.bind(null)(); go.call(null); go!.bind(1).bind(2)(); kit.Box.create.bind(null)(); (go as any).call(1);\n"
            "  new Box(); new (Box)(); new kit.Bin(); new (class {})(); new (make())(); box?.open(); box!.open(); (box).open();\n"
            '  make()(); go<number>(); box["open"](); `${go()}`; import("./kit"); super.x(); (0, go)(); (box.open)();\n'
            "}\n"
            "async function g(box: Box) { await box.open<number>(1); !go<string>(1); !await box.close<string>(2); await go(); (await go)(); }\n"
            "const h = function () {}();\n"
            "const k = function named() {}();\n"
        ),
    },
    # A constructor function's instance runs what its prototype is given, and none
    # of its helpers.
    "a_prototype_gives_its_members": {
        "kit.js": (
            "export function Pen() { this.cap = new Cap(); function help() {} }\n"
            "Pen.prototype.draw = function () { this.cap.shut(); };\n"
            "function Cap() {}\n"
            "Cap.prototype = { shut() {} };\n"
            "export class Other { draw() {} shut() {} help() {} }\n"
            "Other.pen = function () { return new Pen(); };\n"
        ),
        "a.js": (
            'import { Pen, Other } from "./kit";\n'
            'import { Pen as Quill } from "./index";\n'
            "function make() { return new Pen(); }\n"
            "async function made() { return new Pen(); }\n"
            "async function g() { (await made()).draw(); (await made()).help(); const a = new Quill(); a.draw(); }\n"
            "class Desk { constructor() { this.pen = new Quill(); } m() { this.pen.draw(); } }\n"
            "/** @param {Pen} p */\n"
            "function f(p) { p.draw(); p.help(); const a = new Pen(); a.draw(); const b = make(); b.draw(); const c = Other.pen(); c.draw(); c.help(); }\n"
        ),
        "index.js": ('export { Pen } from "./kit";\n'),
    },
}
