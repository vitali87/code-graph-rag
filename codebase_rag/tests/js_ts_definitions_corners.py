"""The repositories of single rules by which JavaScript and TypeScript name and
describe definitions, one for each corner.

`CORNERS` are those of one file's definitions: JSDoc and the comments that are
not, the export forms, modifiers, decorators, parameter shapes, overloads,
bindings, members, namespaces, TypeScript's two declaration spaces, recovered
parses, text that is not UTF-8. `FOLD_CORNERS` are those of a project's names,
and `FACTS_CORNERS` those of what a definition declares. `js_ts_recorded.py`
indexes each and holds the graph to the answer recorded from Python's code for
them.
"""

from __future__ import annotations

import codecs
import random
from collections.abc import Iterator

from codebase_rag import constants as cs
from codebase_rag.capture import resolve_capture
from codebase_rag.tests.js_ts_engine_corpus import (
    generated_definition_sources,
    written_snippets,
)
from codebase_rag.tests.test_handoff_js_sections import JS_SECTION_FIXTURES

_GENERATED = 400
# Every member group on, as `--capture
# +parameters,+fields,+enum_variants,+constants` sets them, so the engine's
# members are held to Python's too (steps 4c and 4d).
MEMBERS = resolve_capture(["+parameters", "+fields", "+enum_variants", "+constants"])

# The corners of each rule, each a repository of its own.
CORNERS: dict[str, dict[str, str | bytes]] = {
    "declarations": {
        "a.ts": (
            "/** Module doc. */\n\n/** F doc */\n"
            "export function f(a: number, b?: string, ...rest: any[]): number "
            "{ return 1; }\nconst g = (x) => x * 2;\n"
            "export const h = async function named(y: string): Promise<void> {};\n"
            "function* gen() { yield 1; }\n"
            "class A extends B implements I {\n  /** m doc */\n"
            '  static async m(p: T): string { return ""; }\n'
            "  private x = () => 1;\n  get y() { return 1; }\n"
            "  constructor(public a: number) { super(); function inner() {} }\n}\n"
            "export default class { run() {} }\n"
            "interface I { foo(a: number): void; bar: string; }\n"
            "enum E { A, B }\ntype T = { a: number };\n"
            "namespace NS { export function nf() {} export class NC { mm() {} } }\n"
            'declare module "mod" { function df(): void; }\n'
            "const obj = { meth() {}, arrow: () => 1, fe: function() {} };\n"
            "abstract class Abs { abstract am(): void; concrete() {} }\n"
            "function overload(a: string): void;\n"
            "function overload(a: number): void;\nfunction overload(a: any) {}\n"
            "@dec class Decorated { @dec2 meth() {} }\n"
        ),
    },
    "nesting": {
        "b.js": (
            "function outer() {\n  class Inner { m() { const z = () => 1; } }\n"
            "  const arrow = () => { function deep() {} };\n"
            "  return function () {};\n}\n"
            "const X = class { k() {} };\nconst Y = class Named { k2() {} };\n"
            "let o = { a: function () {}, b() { function nb() {} } };\n"
            "module.exports = { outer };\nexports.q = function qq() {};\n"
            "setTimeout(function cb() {}, 1);\n(function iife() {})();\n"
        ),
    },
    "members_and_spaces": {
        "a.ts": (
            "#!/usr/bin/env node\n/** The module. */\n\n/** Touching. */\n"
            'export class Box { [Symbol.iterator]() {} "quoted"() {} 42() {} '
            "#priv() {} private hide = () => 1; static get s() { return 1; } "
            "static set s(v) {} *gen() {} }\n"
            "interface Box { extra(): void }\nenum Color { Red }\n"
            "namespace Color { export function parse() {} }\n"
            "type Fn = () => void;\nfunction Fn() {}\n"
            "namespace A.B { export function deep() {} export const arrow = () => 1; "
            "namespace C { class D { m() {} } } }\n"
            "class Over {\n  /** first signature doc */\n  m(a: string): void;\n"
            "  m(a: number): void;\n  m(a: any) {}\n  @dec\n  @other()\n"
            "  decorated() {}\n}\n"
            "function withThis(this: Window, a: number, b?: string, ...c: number[]) {}\n"
            "const a = () => 1, b = () => 2; function a() {}\n"
            "function dup() {} function dup() {}\nexport = Box;\n"
        ),
        "i.ts": (
            "function f() {} function f() {}\nfunction f() {}\n"
            "class C {} interface C {}\n"
            "const v = 1; type v = number; interface v {}\n"
            "namespace N {} namespace N { function inN() {} }\n"
        ),
    },
    "scripts_and_objects": {
        "b.js": (
            "function globalScript() {}\nclass GlobalClass { m() {} }\n"
            "var obj = { meth() {}, ...spread, meth2() {} };\n"
            "let re = { r() {} }; re = null;\nconst fixed = { f() {}, f() {} };\n"
            "const comp = { [k]() {}, c() {} };\n"
            "(function () { function insideIife() {} })();\n"
            "foo(class { method() {} });\nexport default class { run() {} }\n"
        ),
        "s.js": "function onPage() {}\nvar api = { call() {} };\n",
    },
    "exports": {
        "g.ts": (
            "export { helper as h, other };\nfunction helper() {}\n"
            "function other() {}\nfunction notExported() {}\n"
            "export default notExported2;\nfunction notExported2() {}\n"
            "const x = class { m() {} };\n"
            "module.exports = class Cjs { k() {} };\n"
            "declare function amb(a: string): void;\n"
            "declare function amb(a: number): void;\n"
            "export declare class Decl { d(): void; }\n"
            "abstract class Abs { abstract a(): void; abstract a(x: number): void; "
            "protected abstract b(): string; }\n"
        ),
        "h.js": (
            "/**\n * Not the module's: touches the function.\n */\n"
            "function first() {}\nexports.named = function named() {};\n"
            "const viaVar = function inner() {};\n"
            "const same = function same() {};\n"
            "const nested = () => { const deeper = () => { function deepest() {} }; };\n"
            "class Outer { static Proxy = class { pm() { const cb = () => 1; } }; "
            "field = function () {}; arrow = () => { function inArrow() {} }; }\n"
        ),
    },
    "typescript_heads": {
        "j.ts": (
            "export abstract class Base<T> implements I<T> {\n"
            "  protected constructor(private readonly x: T) {}\n"
            "  public async override run?(): Promise<void>;\n"
            "  static readonly k = 1;\n  declare d: string;\n}\n"
            "export async function* agen<T extends object>(a: T, { b, c }: "
            "{ b: number; c: string } = defaults): AsyncGenerator<T> {}\n"
            "let lazy = async x => x;\nconst typed = <T,>(v: T): T => v;\n"
        ),
        "f.tsx": (
            "/** A component. */\n"
            "export const App = ({ items }: Props) => {\n"
            "  const render = () => <div onClick={() => go()}>"
            "{items.map((i) => <Item key={i} />)}</div>;\n  return render();\n};\n"
            "export default function Page() { return <App items={[]} />; }\n"
            "class Widget extends React.Component { render() { return <span />; } }\n"
        ),
    },
    # Every `const` at a module's own level, whatever wraps it, and the ones
    # that are none; a name bound twice is one node, as it was bound last.
    "constants": {
        "a.ts": (
            "/** The cap. */\nexport const MAX: Limit = 3, MIN = 1;\n"
            "let no = 1;\nvar never = 2;\nif (no) { const inner = 1; }\n"
            "function f() { const local = 1; }\n"
            "namespace N { export const hidden = 1; }\n"
            "declare const API: string;\n"
            "export declare const KEY: Box<string>;\n"
            "declare namespace D { const deep: number; }\n"
            "const { a, b: [c = 1, ...d], ...e }: Whole = load();\n"
            "const add = (x: number) => x;\nexport default MAX;\n"
            "/** Again. */\nconst MIN: Limit = 2;\n"
            "export const enum Color { Red }\n// not a doc\nconst z: () => void = f;\n"
            f"const LONG = '{'x' * cs.CONSTANT_VALUE_MAX_CHARS}';\n"
            f"const FULL = '{'é' * (cs.CONSTANT_VALUE_MAX_CHARS - 2)}';\n"
            "const multi = `a\n  b` as const;\nconst;\nconst x: T\n"
        ),
        "b.js": (
            "#!/usr/bin/env node\n/** Both. */\nconst [p, , q = 2] = pair, r = 1;\n"
            "module.exports = { p };\nexport const { s } = q;\nusing u = v;\n"
            "for (const i of q) {}\nconst broken = ;\n"
        ),
        "c.tsx": "export const View = () => <b>{MAX}</b>;\nconst n = <T,>(v: T) => v;\n",
        "d.vue": (
            '<script setup lang="ts">\n/** Shown. */\nconst open: Ref<boolean> = ref(false);\n'
            "</script>\n<template><b>{{ open }}</b></template>\n"
        ),
    },
    # `Object.create`'s second argument holds property descriptors: each
    # argument matches the query, and the child is captured once.
    "prototype_descriptors": {
        "p.js": (
            "function Base() {}\nfunction Other() {}\nfunction Child() {}\n"
            "Child.prototype = Object.create(Base.prototype, Other.prototype);\n"
            "function A() {}\nfunction B() {}\n"
            "A.prototype = Object.create(Base.prototype, Other.prototype, "
            "Child.prototype);\nB.prototype = Object.create(A.prototype);\n"
        ),
    },
    "object_methods": {
        "o.js": (
            "const api = { list() {}, get: function () {}, put: () => 1 };\n"
            "function make() { return { build() {}, run: function named() {} }; }\n"
            "class Shop { open() { return { serve() {}, keep: function () {} }; } }\n"
            "export default { start() {} };\n"
        ),
    },
    "exported_strings": {
        "x.js": 'export default "./absent";\nfunction kept() {}\n',
        "y.ts": 'export = "./absent";\nfunction kept() {}\n',
        "z.ts": (
            'export * from "./absent";\nexport { a } from "./x";\n'
            'export default "./x";\nfunction kept() {}\n'
        ),
    },
    "mixins": {
        "m.ts": (
            "class Base {}\nfunction Mix(B) { return class extends B {}; }\n"
            "class One extends Mix(Base) {}\n"
            "class Two extends Mix(Mix(Base))<T> implements I {}\n"
            "class Three extends Mix(Base, ns.Other) {}\nclass Four extends Mix() {}\n"
        ),
        "m.js": (
            "class Base {}\nfunction Mix(B) { return class extends B {}; }\n"
            "class One extends Mix(Base) {}\n"
        ),
    },
    "recovered": {
        "c.ts": (
            "function broken( {\n  const x = ;\n}\nclass { m() {} }\n"
            "function ok() {}\nconst = () => 1;\nclass K extends { q() {} }\n"
            "class F { a = 1;  = () => 1;  = function () {}; b = () => 2; }\n"
        ),
        "d.js": (
            b"// caf\xc3\xa9\n/** Doc \xff\xfe. */\nfunction f\xc3\xa9() {}\n"
            b'const s = "\xff";\nfunction g(a\xff) {}\n'
        ),
        "e.ts": codecs.BOM_UTF16_LE
        + (
            "/** Wide. */\nexport function w\u00e9(a: number) {}\nclass Q { m() {} }\n"
        ).encode("utf-16-le"),
        "w.ts": (
            "/** Carriage\r\n * returns. */\r\nexport function cr(a: number) {}\r\n"
            "class R {\r\n  m() {}\r\n}\r\n"
        ),
    },
}


# The fold's corners, each a repository of its own: clashes across files,
# TypeScript's twins across files, names and bases another language holds,
# bases followed through barrels, and the project index hand-off's fixtures
# (a barrel with `export *`, a CommonJS module, a workspace import, a
# tsconfig alias), with TypeScript's overloads.
FOLD_CORNERS: dict[str, dict[str, str | bytes]] = {
    "clash_across_files": {
        "foo.ts": "export class bar { baz() {} }\nexport function f() {}\n",
        "foo/bar.ts": "export function baz() {}\nexport const f = () => 1;\n",
        "x.ts": "export class y { z() {} }\n",
        "x/y.ts": (
            "export const z = () => 1;\nexport default z;\nexport function w() {}\n"
        ),
    },
    "twins_across_files": {
        "foo.ts": (
            "export namespace bar { export function X() {} export class Y {} }\n"
        ),
        "foo/bar.ts": (
            "export interface X { a: number }\nexport interface Y extends Z {}\n"
            "export class X2 {}\nclass Y {}\n"
        ),
        "zz.ts": "export interface Z {}\n",
    },
    "held_by_python": {
        "util.py": "class x:\n    def f(self):\n        pass\n    class I:\n        pass\n",
        "util/x.ts": (
            "export function f() {}\nexport interface I {}\nexport class C extends I {}\n"
        ),
    },
    "held_by_csharp": {
        "Core.cs": (
            "namespace Util {\n    public class Helper {\n        public void Run() {}\n"
            "    }\n}\n"
        ),
        "Core/Util.ts": (
            "export function Helper() {}\nexport interface Helper2 {}\n"
            "class K extends Helper {}\n"
        ),
    },
    # Issue #4322: the base a name means is the one of the subclass's own
    # language, whichever language's file took the plain name.
    "base_named_as_another_languages_class": {
        "util.py": (
            "class x:\n    class Greeter:\n        pass\n    class Only:\n"
            "        pass\n    def Base(self):\n        pass\n"
        ),
        "util/x.ts": (
            "export class Greeter {}\nexport class Greeter {}\n"
            "export class Loud extends Greeter {}\n"
            "export class Quiet extends Only {}\n"
        ),
        "app.ts": (
            "import { Greeter, Only } from './util/x';\nimport * as x from './util/x';\n"
            "class A extends Greeter {}\nclass B extends Only {}\n"
            "class C extends x.Greeter implements x.Only {}\n"
        ),
    },
    "constructor_named_as_another_languages_method": {
        "util.py": "class x:\n    def Base(self):\n        pass\n",
        "util/x.js": (
            "function Base() {}\nclass Loud extends Base {}\nmodule.exports = { Base };\n"
        ),
        "app.js": "const { Base } = require('./util/x');\nclass A extends Base {}\n",
    },
    # Of two on one line, the first to register took the plain `@line`.
    "bases_on_one_line_beside_another_languages_class": {
        "util.py": "class x:\n    class Base:\n        pass\n",
        "util/x.js": (
            "let Base = class Base {}; Base = function Base() {}; "
            "class Child extends Base {}\n"
        ),
    },
    # Issue #4324: an import reaches a file JavaScript can load, or nothing.
    "own_language_only_python": {
        "util/x.py": "class Greeter:\n    pass\n",
        "app.ts": (
            "import { Greeter } from './util/x';\nimport * as x from './util/x';\n"
            "export { Greeter as Again } from './util/x';\n"
            "export class Loud extends Greeter {}\nexport class Soft extends x.Greeter {}\n"
        ),
        "more.ts": "import { Again } from './app';\nclass M extends Again {}\n",
    },
    "own_language_shared_stem": {
        "util.py": "class Greeter:\n    pass\n",
        "util.d.ts": "export declare class Greeter {}\n",
        "util.js": "class Greeter {}\nmodule.exports = { Greeter };\n",
        "app.js": (
            "const { Greeter } = require('./util');\nconst util = require('./util');\n"
            "class A extends Greeter {}\nclass B extends util.Greeter {}\n"
        ),
        "app.ts": "import { Greeter } from './util';\nexport class C extends Greeter {}\n",
    },
    "own_language_folder_index": {
        "pkg.py": "class Greeter:\n    pass\n",
        "pkg/index.js": "class Greeter {}\nmodule.exports = { Greeter };\n",
        "lib.py": "class Greeter:\n    pass\n",
        "lib/init.js": "class Greeter {}\nmodule.exports = { Greeter };\n",
        "util.js": "exports.helper = class {};\n",
        "util/helper.py": "y = 1\n",
        "util/helper/index.js": "module.exports = class Helper {};\n",
        "app.js": (
            "const { Greeter } = require('./pkg');\nconst lib = require('./lib');\n"
            "const { helper } = require('./util');\nconst whole = require('./util/helper');\n"
            "class A extends Greeter {}\nclass B extends lib.Greeter {}\n"
            "class C extends helper {}\nclass D extends whole {}\n"
        ),
    },
    "own_language_missing_file": {
        "fmt.py": "def pad():\n    pass\n",
        "fmt/index.js": "exports.pad = class {};\n",
        "app.js": (
            "const { pad } = require('./fmt.js');\nconst gone = require('./gone.js');\n"
            "class A extends pad {}\nclass B extends gone.Base {}\n"
        ),
    },
    "bases_in_other_languages": {
        "base.py": "class Base:\n    pass\n\nclass Shape:\n    pass\n",
        "app.ts": "class A extends Base {}\nclass B extends Shape implements Base {}\n",
        "zapp.ts": (
            "class Z extends Base {}\nclass W extends Missing {}\nclass E extends Error {}\n"
        ),
    },
    # A Python class holds a name under `util/x.ts` and a C# one under
    # `core/x.ts`, each around its `y.ts`: a base there is JS/TS's or none.
    "bases_enclosed_by_other_languages": {
        "util.py": "class x:\n    class Base:\n        pass\n",
        "core.cs": "namespace x {\n    public class Shape {}\n}\n",
        "util/x.ts": "export function f() {}\n",
        "util/x/y.ts": "class A extends Base {}\n",
        "core/x.ts": "export function f() {}\n",
        "core/x/y.ts": "class B extends Shape {}\n",
        "zlib/shape.ts": "export class Shape {}\n",
    },
    # An import whose path the project spells under another folder, once in
    # Python alone and once beside a TypeScript file.
    "imported_bases_in_other_languages": {
        "lib/gone/a.py": "class Base:\n    pass\n",
        "lib/gone/b.py": "class Shape:\n    pass\n",
        "zlib/gone/b.ts": "export class Shape {}\n",
        "app.ts": (
            "import { Base } from './gone/a';\nimport { Shape } from './gone/b';\n"
            "class A extends Base {}\nclass B extends Shape {}\n"
        ),
    },
    "bases_through_barrels": {
        "lib/index.ts": (
            "export * from './a';\nexport { Animal as AnimalBase } from './b';\n"
            "export * as ns from './b';\n"
        ),
        "lib/a.ts": "export class Thing {}\nclass Private {}\n",
        "lib/b.ts": "export class Animal {}\n",
        "app.ts": (
            "import { Thing, AnimalBase, ns } from './lib';\n"
            "import * as lib from './lib';\nclass A extends Thing {}\n"
            "class B extends AnimalBase {}\nclass C extends ns.Animal {}\n"
            "class D extends lib.Thing {}\nclass E extends lib.Private {}\n"
        ),
    },
    # What `export = ...` assigns, read whole by an import assignment and a
    # default import, and the property of it named `default`, read by a
    # destructured `require` and through a CommonJS barrel passing it on.
    "bases_through_export_assignments": {
        "box.ts": "class Box {}\nexport = Box;\n",
        "obj.ts": (
            "class Named {}\nclass Add {}\n"
            "export = { /* the default */ default: Named, Add };\n"
        ),
        "passing.js": (
            "const { default: Picked, Add } = require('./obj');\n"
            "module.exports = { Picked, Add };\n"
        ),
        "app.ts": (
            "import Whole = require('./box');\nimport Box from './box';\n"
            "import ops = require('./obj');\nimport Obj from './obj';\n"
            "import { Picked } from './passing';\n"
            "class A extends Whole {}\nclass B extends Box {}\n"
            "class C extends ops.Add {}\nclass D extends Obj {}\n"
            "class E extends Picked {}\n"
        ),
        "main.js": (
            "const { default: Named } = require('./obj');\n"
            "const obj = require('./obj');\nconst { Add } = obj;\n"
            "class F extends Named {}\nclass G extends obj.default {}\n"
            "class H extends Add {}\nclass I extends obj.Add {}\n"
        ),
        "mixins.ts": (
            "const { default: Named } = require('./obj');\n"
            "import Other from './obj';\n"
            "function mix(...bases: unknown[]) { return class {}; }\n"
            "class J extends mix(Named, mix(Other)) {}\n"
        ),
    },
    # The function a direct `module.exports = function f` exports is no ES
    # name of its module: `export *` passes the other module's `f` on alone.
    "direct_export_behind_a_barrel": {
        "barrel.ts": "export * from './cjs';\nexport * from './other';\n",
        "cjs.js": "module.exports = function f() {};\n",
        "other.ts": "export class f {}\n",
        "app.ts": "import { f } from './barrel';\nclass A extends f {}\n",
    },
    # Two of them: the first function is no ES name of its module either,
    # and the last is the module's whole export.
    "direct_exports_twice_behind_a_barrel": {
        "barrel.ts": "export * from './cjs';\nexport * from './other';\n",
        "cjs.js": (
            "module.exports = function Base() {};\n"
            "module.exports = function Current() {};\n"
        ),
        "other.ts": "export class Base {}\nexport class Current {}\n",
        "app.ts": (
            "import { Base, Current } from './barrel';\n"
            "import * as cjs from './cjs';\n"
            "class A extends Base {}\nclass B extends Current {}\n"
            "class C extends cjs.Base {}\n"
        ),
    },
    # A re-export passes on its source's export and binds no local name: one
    # whose source names no module exports nothing, not the barrel's own
    # import of the name, a consumer's or a class's base included (#4006).
    "reexport_from_no_module": {
        "lib/a.ts": "export class B {}\nexport function C() {}\n",
        "barrel.ts": (
            "import { B as A, C } from './lib/a';\n"
            "export { A } from '..';\nexport { C as D, A as E } from '';\n"
            "export { A as F } from './lib/a';\nexport function own() {}\n"
        ),
        "app.ts": (
            "import { A, D, F } from './barrel';\nimport * as b from './barrel';\n"
            "class X extends A {}\nclass Y extends b.E {}\nclass Z extends F {}\n"
        ),
    },
    "symbols": {
        "k.ts": (
            "export const kA = Symbol('a');\nconst table = { kB: Symbol.for('b') };\n"
            "class C {\n  static kC = Symbol('c');\n  [kA]() {}\n}\n"
            "function f() {\n  const local = Symbol('x');\n}\n"
        ),
        "k.js": "class D {\n  kD = Symbol('d');\n}\nlet kE = Symbol, kF = Symbol();\n",
    },
    "overloads": {
        "a.ts": (
            "export function f(a: string): void;\nexport function f(a: number): void;\n"
            "export function f(a: any) {}\nclass C {\n  m(): void;\n  m(a?: number) {}\n}\n"
            "declare function g(): void;\n"
        ),
        "b.js": "function f() {}\nfunction f() {}\nexport { f };\n",
    },
    # A named function is known by the local, member or key it is stored
    # under, and what it declares by that name (#2979).
    "named_function_expressions": {
        "n.js": (
            "const outer = function given() { function deep() {} };\n"
            "const plain = function () { function under() {} };\n"
            "let late; late = function other() {};\n"
            "const o = { key: function given() {}, 'quoted': function q() {},"
            " deep: { own: function given() {} } };\n"
            "o.member = function given() {};\n"
            "class C {\n  field = function given() {};\n  static s = function t() {};\n"
            "  m() { const inner = function given() {}; return inner; }\n}\n"
            "module.exports = function whole() {};\n"
            "exports.part = function given() {};\n"
            "use(function passed() {});\n"
            "const wrapped = (function given() {});\n"
        ),
        "n.ts": (
            "export const outer = function given(a: number): void {};\n"
            "const cast = (function given() {}) as () => void;\n"
            "class C { field: () => void = function given() {}; }\n"
            "function f() { const same = function same() {}; return same; }\n"
        ),
    },
    # A prototype literal's methods belong to its constructor, and a
    # prototype set or created from another inherits it, under whichever
    # name the module binds the constructor and the base by (#3095).
    "prototype_literals_and_links": {
        "base.js": (
            "function Base() {}\n"
            "Base.prototype.describe = function () {};\n"
            "function Local() {}\n"
            "Local.prototype = Object.create(Base.prototype);\n"
            "Local.prototype.who = function () {};\n"
            "module.exports = { Base, Local };\n"
        ),
        "kinds.js": (
            "const u = require('util');\nconst B = require('./base').Base;\n"
            "const all = require('./base');\n"
            "function Created() {}\nCreated.prototype = Object.create(B.prototype);\n"
            "function Child() {}\nu.inherits(Child, B);\n"
            "function Whole() {}\nu.inherits(Whole, all.Base);\n"
            "function Literal() {}\n"
            "Literal.prototype = { hello: function () { function in_it() {} },"
            " hi() {}, arrow: () => 1, named: function given() {} };\n"
            "function Assigned() {}\n"
            "Object.assign(Assigned.prototype, { bye() {} });\n"
            "Unknown.prototype = { lost() {} };\n"
            "function f(Shadow) { Shadow.prototype = { own() {} }; }\n"
            "function g() { function In() {} In.prototype = { own() {} };"
            " u.inherits(In, B); }\n"
            "module.exports = { Created, Child, Literal, Assigned };\n"
        ),
        "fake.js": (
            "const u = { inherits() {} };\nfunction A() {}\nfunction B() {}\n"
            "u.inherits(A, B);\nutil.inherits(B, A);\n"
        ),
    },
    # What a whole-module export publishes is what a `require` binds, the
    # last one written, through directories and barrels, and a private class
    # is no other module's base (#2894).
    "whole_module_exports": {
        "shape.js": "class Shape {}\nmodule.exports = exports = Shape;\n",
        "other.js": "class Other {}\nmodule.exports = { Other };\n",
        "last.js": "class Old {}\nclass Last {}\nmodule.exports = Old;\nmodule.exports = Last;\n",
        "object.js": "class Private {}\nmodule.exports = Private;\nmodule.exports = { Private };\n",
        "written.js": "class First {}\nmodule.exports = First;\nmodule.exports = function New() {};\n",
        "hidden.js": "class Hidden {}\nclass Real {}\nmodule.exports = { Public: Real };\n",
        "error/index.js": "const E = require('./error');\nmodule.exports = exports = E;\n",
        "error/error.js": "class BaseError {}\nmodule.exports = BaseError;\n",
        "loop_a.js": "const B = require('./loop_b');\nmodule.exports = B;\n",
        "loop_b.js": "const A = require('./loop_a');\nmodule.exports = A;\n",
        "base.ts": "class Base {}\nexport default Base;\n",
        "use.js": (
            "const Shape = require('./shape');\nconst Other = require('./other').Other;\n"
            "const Last = require('./last');\nconst P = require('./object');\n"
            "const New = require('./written');\nconst H = require('./hidden').Hidden;\n"
            "const R = require('./hidden').Public;\nconst E = require('./error');\n"
            "const L = require('./loop_a');\n"
            "class A extends Shape {}\nclass B extends Other {}\nclass C extends Last {}\n"
            "class D extends P {}\nclass F extends New {}\nclass G extends H {}\n"
            "class I extends R {}\nclass J extends E {}\nclass K extends L {}\n"
        ),
        "kid.ts": (
            "import Parent from './base';\nexport class Kid extends Parent {}\n"
            "export function scope() {\n  class Near {}\n  class Kid2 extends Near {}\n"
            "  function Fn() {}\n  class Kid3 extends Fn {}\n  return Kid2;\n}\n"
        ),
    },
    **{name: dict(files) for name, files in JS_SECTION_FIXTURES.items()},
}
# The corners of what pass 2 hands on of a file for after stage 6 (step 4c),
# each a repository of its own: what an annotation's masking blanks, the
# slots parameters take, the fields and enum members each form declares,
# the IMPORTS entries of each import form, and the names twins, overloads and
# clashes across files give the members.
FACTS_CORNERS: dict[str, dict[str, str | bytes]] = {
    "masked_annotations": {
        "a.ts": (
            "function g<T, K extends keyof T>(x: T, o: { a: Item; [k: string]: T;"
            ' "q": T }, f: (y: Item, ...z: T[]) => T, m: { [P in K as `get${P}`]:'
            " T[P] }, c: T extends Array<infer U> ? U : never, n: N.T,"
            " q: typeof T.x): asserts x is T {}\n"
        ),
        "b.ts": (
            "export class Box<T> {\n"
            "  map<U>(f: <V>(v: V, t: T) => U, g: new (t: T) => Box<T>): Box<U>"
            " { return null as any; }\n"
            "  pick(o: { (a: T): U; new (b: T): T; m<W>(w: W): T }): T"
            " extends string ? 'yes' : \"no\" { return null as any; }\n"
            "  keyed(k: { readonly [key in keyof T]?: T[key] }, i: { [i: number]: T })"
            ": [first: T, rest?: string] { return null as any; }\n"
            "}\n"
            "export interface Api<R> {\n  call<A>(a: A, r: R): Promise<R | A>;\n"
            "  readonly name: `api-${string}`;\n}\n"
            "export type Fn = (a: number) => string;\n"
            "export function pred(x: unknown): x is Box<number> { return true; }\n"
            "export function multi(\n  a:\n    | string\n    | number,\n): Map<\n"
            "  string,\n  number\n> { return new Map(); }\n"
        ),
    },
    "parameter_slots": {
        "p.ts": (
            "function f(this: Window, a, b = 1, {c}, [d], ...e, g: string = 'x',"
            " h?: number, /* c */ i: T) {}\n"
            "const k = x => x;\n"
            "const l = async (u: number, {v}: {v: string} = {v: ''}) => u;\n"
            "function n(...[o]: number[]) {}\n"
            "class C { m(this: C, p?: string) {} static s(q = 2, ...r: any[]) {} }\n"
        ),
        "p.js": (
            "function f(a, b = 1, {c}, [d], ...e) {}\n"
            "const g = x => x;\n"
            "const h = async function (u, ...[v]) {};\n"
            "export default function (w = () => 1) {}\n"
        ),
    },
    "fields": {
        "f.ts": (
            "/** Shape. */\nexport interface Shape {\n  /** The area. */\n"
            "  area: number;\n  name?: string;\n  readonly id: string;\n"
            "  method(): void;\n}\n"
            "abstract class Box<T> implements Shape {\n  /** Doc of area. */\n"
            "  area = 1;\n  static count: number = 0;\n"
            "  private readonly secret: T;\n  declare label: string;\n"
            "  protected abstract size: number;\n  override name = 'b';\n"
            "  #hidden = 2;\n  ['computed'] = 3;\n  'quoted': string;\n"
            "  id: string; id = 'again';\n  /** The constructor. */\n"
            "  constructor(public w: number, private h = 2, readonly q?: string,"
            " plain: number, override o: T) { super(); }\n"
            "  constructor(private second: number) {}\n  method(): void {}\n}\n"
            "const Expr = class { x: number = 1; };\n"
        ),
        "f.js": (
            "class A {\n  /** Doc. */\n  x = 1;\n  static y;\n  #z = 3;\n"
            "  ['w'] = 4;\n  static #s;\n  m() {}\n}\n"
            "const B = class { f = () => 1; };\n"
        ),
    },
    "enum_variants": {
        "e.ts": (
            "enum Color {\n  /** Red doc. */\n  Red,\n  Green = 3,\n"
            '  "Blue-ish" = "b",\n'
            "  'a\\u0062\\x63\\u{1F600}\\uD83D\\uDE00\\uD83D\\n\\q\\\nz' = 4,\n"
            "  Computed = Green * 2,\n  ['x'] = 5,\n  // not a doc\n  Last\n}\n"
            "const enum E { A = /* c */ 1, }\ndeclare enum F {}\n"
            "export enum G { 'a' = 'a', b = 'b', 'a' = 'c' }\n"
        ),
        "e.tsx": "export enum T { A = 'a', B }\nexport const t = <div />;\n",
    },
    "imports": {
        "a.js": "export const x = 1;\nexport default function d() {}\n",
        "b.ts": (
            "import d, { x as y } from './a';\nimport * as ns from './a';\n"
            "import './a';\nexport { x } from './a';\nexport * from './a';\n"
            "export * as all from './a';\nconst { x: z } = require('./a');\n"
            "require('./a');\nimport('./a');\nimport { q as w } from 'pkg';\n"
            "import missing from './gone';\n"
        ),
        "c.js": (
            "const { a, b: bb } = require('./a');\nimport { a } from './b';\n"
            "const lib = require('./a');\nconst { x } = lib;\n"
        ),
        # An `import()` is read wherever it stands, by its own place.
        "d.js": (
            "const later = import('./a');\nimport(/* c */ './b').then((m) => m.x);\n"
            "async function f(n) {\n  const { x } = await import('./a');\n"
            "  void import('./c');\n  import(n);\n  import(`./a`);\n  return x;\n}\n"
            "require('./a');\nexport const g = () => import('pkg');\n"
        ),
    },
    "twins_overloads_and_clashes": {
        "t.ts": (
            "export interface Foo { a: string }\n"
            "export class Foo { b = 1; constructor(public c: number) {} }\n"
            "export enum Bar { X }\nexport namespace Bar { export const y = 1; }\n"
            "function twice(a: number): void;\nfunction twice(a: string): void;\n"
            "function twice(a: any) {}\n"
            "function again(x: number) {}\nfunction again(y: string) {}\n"
        ),
        "foo.ts": "export class bar { baz(p: number) {} }\n",
        "foo/bar.ts": "export function baz(q: string): number { return 1; }\n",
    },
}


def corpus_files(rng: random.Random) -> Iterator[tuple[str, str]]:
    for index, (extension, text) in enumerate(written_snippets()):
        yield f"s{index:04d}/s{extension}", text
    for index, (extension, text) in enumerate(
        generated_definition_sources(rng, _GENERATED)
    ):
        yield f"g{index:04d}/g{extension}", text
