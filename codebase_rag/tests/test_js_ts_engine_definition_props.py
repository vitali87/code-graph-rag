"""JS/TS definitions on the Rust engine against Python's pass 2.

docs/reports/PHASE4_JSTS.md, step 4a: the engine reads every JS/TS file of a
run and extracts what pass 2 registers from it up to its module extras: the
Module, every function the function pass names, and every class, interface,
enum, type alias and namespace with its members, each under the name the
file's registrations give it and with the properties pass 2 writes on its
node (`js_ts_engine.js_ts_read`). These tests index the same repository on
Python, record what the Module node pass, the function pass and the class
pass wrote, and hold the engine's rows to them node for node and key by key,
absent keys included: the corners of each rule (JSDoc and the comments that
are not, the export forms, modifiers from the highlights query, decorators,
parameter shapes, overloads, bindings, members, namespaces, TypeScript's
two declaration spaces, recovered parses, text that is not UTF-8 or is
UTF-16), every JS/TS source the JS/TS tests write, and files generated from
all those pieces. The rows are the same on one thread, two and every core.

The module extras pass 2 runs after the class pass are held the same way:
the object literals' methods, the CommonJS and ES exports, the assigned
arrows and functions, the prototype methods, the functions with no name no
pass claimed, and the direct `module.exports = function f () {}`, which
marks the function it exports `is_exported`; with them the tables they fill
(the direct and the default export, what an invoked direct export calls at
load, the prototype links) and each class's parents as the class pass read
them. No later pass writes again on a node the engine reads
(`test_later_passes_rewrite_only_what_the_next_slice_moves`).

The imports pass is held too: the engine reads each import statement, each
`require`, each `export ... from`, each side-effect `require` or `import()`
and each CommonJS destructuring, resolves their specifiers by its own module
resolution (`engine::js_ts::resolve`, held to Python's resolver answer for
answer by `test_js_ts_engine_resolution.py`), and builds the module's tables
from the answers; each is compared with what `parse_imports` and
`_ingest_missing_import_patterns` left. Each class's bases are held to what
the class pass named them.

The repository is indexed under the preview, so the engine reads every file
through its fold (`js_ts_engine.js_ts_index`), beside pass 2: the module
names are the frame's claims', each file's definitions are registered in the
project's registry in walk order, and the bases the imports do not bind are
named against that registry as the walk stood. The fold's names and tables
are held to Python's registries key for key, and the project index
hand-off's JS/TS sections it writes to the `index.txt` Python's run wrote,
byte for byte (`_fold_differences`, `_index_differences`): every definition
with its label, every simple name, every class's parents once stage 6 named
its bases again, every import map, export table, Symbol constant, workspace
package import and folded overload. Repositories beside other languages'
files (`FOLD_CORNERS`) hold names other languages take under a JS/TS
module's name, bases declared in another language, and clashes across
files that make the fold read a file again over the project's registry.

Step 4c's facts are held the same way: the repository is indexed with the
`parameters`, `fields` and `enum_variants` capture groups on, and for each
JS/TS file what its pass 2 queued for the passes after stage 6 (each
function's and method's type facts with their masked spans, each
parameter's and field's declared type, each IMPORTS entry with its site),
which the run's gate takes out of its lists, and the Parameter, Field and
EnumVariant rows it wrote, which the run's sink holds back, are held to what
the engine read of the file, entry for entry in Python's order and key for
key (`_facts_differences`). So are, for step 4d, the Constant rows of the
`constants` group and the declared types queued for them.
"""

from __future__ import annotations

import ast
import codecs
import hashlib
import inspect
import json
import random
from collections.abc import (
    Callable,
    Collection,
    Generator,
    Iterator,
    Mapping,
    Sequence,
)
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from types import ModuleType
from typing import NamedTuple

import pytest
from tree_sitter import Language, Node

from codebase_rag import constants as cs
from codebase_rag import (
    engine_frame,
    go_engine,
    handoff,
    index_engine,
    js_ts_engine,
    parser_loader,
)
from codebase_rag.canonical_graph import canonical_json
from codebase_rag.capture import resolve_capture
from codebase_rag.constants import ast_js
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.handoff import module_language
from codebase_rag.index_engine import parse_index_engine
from codebase_rag.language_spec import LANGUAGE_SPECS
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers import import_processor
from codebase_rag.parsers.class_ingest import parent_extraction, relationships
from codebase_rag.parsers.class_ingest.base_targets import base_target_kinds
from codebase_rag.parsers.constant_nodes import PendingConstantType
from codebase_rag.parsers.definition_processor import DefinitionProcessor
from codebase_rag.parsers.import_processor import ImportProcessor
from codebase_rag.parsers.js_ts import ingest, module_system
from codebase_rag.parsers.js_ts.reexports import (
    JsExport,
    JsMemberExport,
    JsNamespaceExport,
)
from codebase_rag.services import IngestorProtocol
from codebase_rag.tests.js_ts_calls_harness import on_pythons_call_pass
from codebase_rag.tests.js_ts_engine_corpus import (
    generated_definition_sources,
    written_snippets,
)
from codebase_rag.tests.test_handoff_js_sections import JS_SECTION_FIXTURES
from codebase_rag.types_defs import (
    GoFileProps,
    JsTsClaim,
    JsTsClassParents,
    JsTsDefinitionFile,
    JsTsDefinitionRows,
    JsTsImports,
    JsTsIndexParts,
    JsTsParentRef,
    LanguageQueries,
    PropertyDict,
    PropertyValue,
)
from codebase_rag.utils.path_utils import cached_relative_path
from evals.cgr_graph import _StatefulIngestor

L = cs.SupportedLanguage
_PROJECT = "demo"
_SHOWN = 20
_INDEX = "index.txt"
# Every language of the family on Rust, which the preview allows.
_SELECTION = ",".join(f"{language}=rust" for language in sorted(cs.JS_TS_LANGUAGES))
_SEED = 4074
_GENERATED = 400
# What a key Python leaves off reads as, so a missing key differs from None.
_ABSENT = "<absent>"
# The labels the engine's rows carry.
_LABELS = frozenset(
    {
        cs.NodeLabel.MODULE,
        cs.NodeLabel.FUNCTION,
        cs.NodeLabel.METHOD,
        cs.NodeLabel.CLASS,
        cs.NodeLabel.INTERFACE,
        cs.NodeLabel.ENUM,
        cs.NodeLabel.TYPE,
    }
)
# The passes of pass 2 the engine extracts: the Module node, the functions,
# the classes with their members, and the module extras.
_COVERED_PASSES = (
    "_ingest_module_node",
    "_ingest_all_functions",
    "_ingest_classes_and_methods",
    "_ingest_js_ts_module_extras",
)
# The relationships the covered passes write that the engine's tables hold:
# what an invoked direct export calls at load, and the prototype links.
_COVERED_RELATIONSHIPS = frozenset(
    {cs.RelationshipType.CALLS, cs.RelationshipType.INHERITS}
)
# The keys the engine leaves to Python, as they are the file's or the run's:
# its paths, and a Module's flow and generator marks.
_RUN_KEYS = frozenset(
    {
        cs.KEY_PATH,
        cs.KEY_ABSOLUTE_PATH,
        cs.KEY_FLOW_COVERED,
        cs.KEY_GENERATED,
        cs.KEY_GENERATOR,
    }
)
_JS_TS_SUFFIXES = cs.JS_TS_ALL_EXTENSIONS
# Every member group on, as `--capture
# +parameters,+fields,+enum_variants,+constants` sets them, so the engine's
# members are held to Python's too (steps 4c and 4d).
MEMBERS = resolve_capture(["+parameters", "+fields", "+enum_variants", "+constants"])
_MEMBER_LABELS = cs.JS_TS_ENGINE_MEMBER_LABELS
_MEMBER_RELATIONSHIPS = cs.JS_TS_ENGINE_MEMBER_RELATIONSHIPS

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


def _typed(value: PropertyValue) -> tuple[str, PropertyValue]:
    # `True == 1` in Python: the type is part of what the row writes.
    return type(value).__name__, value


type _Relationship = tuple[str, str, str, str, str, tuple[tuple[str, int], ...]]


class _CoveredStore(_StatefulIngestor):
    """The graph store, which also keeps, for each node the covered passes
    write, what they wrote, merged as the store merges it, and the load
    calls and prototype links they write. Each is kept as the passes hand it
    to the run's sink (`_covering`): under the preview the sink holds a
    JS/TS file's rows back, and the engine's take their place at stage 6
    (js_ts_engine.py, step 4b)."""

    def __init__(self) -> None:
        super().__init__()
        self.covering = False
        self.covered: dict[tuple[str, str], PropertyDict] = {}
        self.relationships: list[_Relationship] = []

    def cover_node(self, label: str, properties: PropertyDict) -> None:
        if self.covering and label in _LABELS:
            node = (str(label), str(properties[cs.KEY_QUALIFIED_NAME]))
            self.covered.setdefault(node, {}).update(properties)

    def cover_relationship(
        self,
        from_spec: tuple[str, str, PropertyValue],
        rel_type: str,
        to_spec: tuple[str, str, PropertyValue],
        properties: PropertyDict | None = None,
    ) -> None:
        if self.covering and rel_type in _COVERED_RELATIONSHIPS:
            self.relationships.append(
                (
                    str(from_spec[0]),
                    str(from_spec[2]),
                    str(rel_type),
                    str(to_spec[0]),
                    str(to_spec[2]),
                    tuple(
                        sorted(
                            (key, value)
                            for key, value in (properties or {}).items()
                            if isinstance(value, int)
                        )
                    ),
                )
            )


def _recording_at_the_sink(patch: pytest.MonkeyPatch, store: _CoveredStore) -> None:
    """Have `store` keep each row the covered passes hand the run's sink,
    which then writes it on as it would."""
    real_node = js_ts_engine.JsTsRowsGate.ensure_node_batch
    real_relationship = js_ts_engine.JsTsRowsGate.ensure_relationship_batch

    def node(
        gate: js_ts_engine.JsTsRowsGate, label: str, properties: PropertyDict
    ) -> None:
        store.cover_node(label, properties)
        real_node(gate, label, properties)

    def relationship(
        gate: js_ts_engine.JsTsRowsGate,
        from_spec: tuple[str, str, PropertyValue],
        rel_type: str,
        to_spec: tuple[str, str, PropertyValue],
        *args: PropertyDict | None,
        **kwargs: PropertyDict | None,
    ) -> None:
        properties = args[0] if args else kwargs.get("properties")
        store.cover_relationship(from_spec, rel_type, to_spec, properties)
        real_relationship(gate, from_spec, rel_type, to_spec, *args, **kwargs)

    patch.setattr(js_ts_engine.JsTsRowsGate, "ensure_node_batch", node)
    patch.setattr(js_ts_engine.JsTsRowsGate, "ensure_relationship_batch", relationship)


class _ClassRecord(NamedTuple):
    """What the class pass read of one class's parents: its label, whether
    they append to a twin's, each parent's name and site, and each parent
    class's name as written, as its resolver was handed it."""

    label: str
    append: bool
    extends: list[tuple[str, tuple[int, int, int, int] | None]]
    implements: list[tuple[str, tuple[int, int, int, int] | None]]
    extends_written: list[str]


type _Sited = list[tuple[str, tuple[int, int, int, int] | None]]


class _ParentRecorder:
    """Each JS/TS class's parents as `create_class_relationships` read them
    for `updater`, by class, in the order the class pass reads them. Its own
    alone: the `both` engine mode indexes a compared repository twice more
    inside its `run`, into registries of its own."""

    def __init__(self, updater: GraphUpdater) -> None:
        self.updater = updater
        self.classes: dict[str, list[_ClassRecord]] = {}
        self._read: dict[str, _Sited] = {}
        self._heard: list[str] = []
        self._written: dict[str, list[str]] = {}

    def hearing(
        self,
        original: Callable[[str, str, ImportProcessor, Callable[[str, str], str]], str],
    ) -> Callable[[str, str, ImportProcessor, Callable[[str, str], str]], str]:
        """`resolve_js_ts_parent_class`, noting each name it is handed."""

        def run(
            parent_name: str,
            module_qn: str,
            import_processor: ImportProcessor,
            resolve_to_qn: Callable[[str, str], str],
        ) -> str:
            self._heard.append(parent_name)
            return original(parent_name, module_qn, import_processor, resolve_to_qn)

        return run

    def keep(self, kind: str) -> Callable[[_Sited], None]:
        def keeping(found: _Sited) -> None:
            self._read[kind] = found
            self._written[kind], self._heard = self._heard, []

        return keeping

    def recording[**P](self, original: Callable[P, None]) -> Callable[P, None]:
        """`create_class_relationships`, recording what it read of a JS/TS
        class and whether the class's parents append to its twin's."""
        signature = inspect.signature(original)

        def run(*args: P.args, **kwargs: P.kwargs) -> None:
            bound = signature.bind(*args, **kwargs).arguments
            class_qn = bound["class_qn"]
            registry = bound["function_registry"]
            append = registry.type_kind(class_qn) != registry.get(class_qn)
            self._read = {}
            self._heard, self._written = [], {}
            original(*args, **kwargs)
            if (
                registry is self.updater.function_registry
                and bound["language"] in cs.JS_TS_LANGUAGES
            ):
                self.classes.setdefault(class_qn, []).append(
                    _ClassRecord(
                        str(bound["node_type"]),
                        append,
                        self._read.get(_EXTENDS, []),
                        self._read.get(_IMPLEMENTS, []),
                        self._written.get(_EXTENDS, []),
                    )
                )

        return run

    def patch(self, patch: pytest.MonkeyPatch) -> None:
        for name, kind in (
            ("extract_parent_classes_with_sites", _EXTENDS),
            ("extract_implemented_interfaces_with_sites", _IMPLEMENTS),
        ):
            patch.setattr(
                parent_extraction,
                name,
                _keeping(getattr(parent_extraction, name), self.keep(kind)),
            )
        patch.setattr(
            parent_extraction,
            "resolve_js_ts_parent_class",
            self.hearing(parent_extraction.resolve_js_ts_parent_class),
        )
        patch.setattr(
            relationships,
            "create_class_relationships",
            self.recording(relationships.create_class_relationships),
        )


_EXTENDS = "extends"
_IMPLEMENTS = "implements"


def _keeping[**P, R](
    original: Callable[P, R], keep: Callable[[R], None]
) -> Callable[P, R]:
    """`original`, handing what it returns to `keep`."""

    def run(*args: P.args, **kwargs: P.kwargs) -> R:
        found = original(*args, **kwargs)
        keep(found)
        return found

    return run


def _marking[**P, R](store: _CoveredStore, original: Callable[P, R]) -> Callable[P, R]:
    """`original`, marking what it writes as the covered passes'."""

    def run(*args: P.args, **kwargs: P.kwargs) -> R:
        store.covering = True
        try:
            return original(*args, **kwargs)
        finally:
            store.covering = False

    return run


class _ImportRecorder:
    """Each JS/TS module's import tables as `parse_imports` left them for
    `updater`, and the IMPORTS edges the missing patterns deferred after it:
    its own processors' alone, as `_ParentRecorder` keeps its registry's."""

    def __init__(self, updater: GraphUpdater) -> None:
        self.updater = updater
        self.tables: dict[str, JsTsImports] = {}
        self.missing: dict[str, list[str]] = {}

    def patch(self, patch: pytest.MonkeyPatch) -> None:
        parse = ImportProcessor.parse_imports
        missing = DefinitionProcessor._ingest_missing_import_patterns

        def parse_imports(
            processor: ImportProcessor,
            root_node: Node,
            module_qn: str,
            language: cs.SupportedLanguage,
            queries: Mapping[cs.SupportedLanguage, LanguageQueries],
            pre_captures: dict[str, list[Node]] | None = None,
            *,
            defer_edges: bool = True,
        ) -> None:
            parse(
                processor,
                root_node,
                module_qn,
                language,
                queries,
                pre_captures,
                defer_edges=defer_edges,
            )
            if (
                processor is self.updater.factory.import_processor
                and language in cs.JS_TS_LANGUAGES
            ):
                self.tables[module_qn] = _tables_of(processor, module_qn)

        def ingest_missing(
            processor: DefinitionProcessor,
            root_node: Node,
            module_qn: str,
            language: cs.SupportedLanguage,
            queries: Mapping[cs.SupportedLanguage, LanguageQueries],
        ) -> None:
            edges = processor.import_processor.deferred_import_edges
            before = len(edges)
            missing(processor, root_node, module_qn, language, queries)
            if processor is self.updater.factory.definition_processor:
                self.missing[module_qn] = [edge.full_name for edge in edges[before:]]

        patch.setattr(ImportProcessor, "parse_imports", parse_imports)
        patch.setattr(
            DefinitionProcessor, "_ingest_missing_import_patterns", ingest_missing
        )


def _tables_of(processor: ImportProcessor, module_qn: str) -> JsTsImports:
    return JsTsImports(
        dict(processor.import_mapping.get(module_qn, {})),
        {
            local: dict(site)
            for local, site in processor._import_sites.get(module_qn, {}).items()
        },
        frozenset(processor.js_ts_bare_imports.get(module_qn, ())),
        frozenset(processor.js_ts_package_imports.get(module_qn, ())),
        frozenset(processor.js_member_imports.get(module_qn, ())),
        [
            (target, dict(site))
            for target, site in processor._js_unbound_imports.get(module_qn, [])
        ],
        sorted(processor.unresolved_specifiers.get(module_qn, ())),
        [],
    )


class _FoldRecorder:
    """`updater`'s call of the engine's fold, kept to make again: on another
    engine, the index must be the same. Its own alone, the one handed its
    import processor, as `_ImportRecorder` keeps that processor's."""

    def __init__(self, updater: GraphUpdater) -> None:
        self.updater = updater
        self.again: Callable[[], JsTsIndexParts] | None = None

    def patch(self, patch: pytest.MonkeyPatch) -> None:
        patch.setattr(
            js_ts_engine, "js_ts_index", self.recording(js_ts_engine.js_ts_index)
        )

    def recording[**P](
        self, original: Callable[P, JsTsIndexParts]
    ) -> Callable[P, JsTsIndexParts]:
        signature = inspect.signature(original)

        def run(*args: P.args, **kwargs: P.kwargs) -> JsTsIndexParts:
            imports = signature.bind(*args, **kwargs).arguments["imports"]
            if imports is self.updater.factory.import_processor:
                self.again = partial(original, *args, **kwargs)
            return original(*args, **kwargs)

        return run


# A member's edge as pass 2 or the engine hands it the sink: `(start label,
# start qn, rel_type, end label, end qn, properties)`.
type _MemberEdge = tuple[str, str, str, str, str, tuple[tuple[str, PropertyValue], ...]]


class _FactsRecorder:
    """What `updater`'s pass 2 queued of each JS/TS file for the passes after
    stage 6, which the run's gate took out of its lists
    (`go_engine.GoFactsGate`), and the constants' types it left in theirs;
    the Constant, Parameter, Field and EnumVariant rows it wrote, which the run's sink held back (`js_ts_engine.JsTsRowsGate`); and
    the engine's rows of the same file, with what it read of it for after
    stage 6. Its own gates' and sink's alone, as `_ParentRecorder` keeps its
    registry's."""

    def __init__(self, updater: GraphUpdater) -> None:
        self.updater = updater
        self.queued: dict[str, go_engine.GoPendingFacts] = {}
        self.constant_types: list[PendingConstantType] = []
        self.nodes: dict[str, dict[tuple[str, str], PropertyDict]] = {}
        self.edges: dict[str, list[_MemberEdge]] = {}
        self.engine: dict[str, JsTsDefinitionRows] = {}

    def patch(self, patch: pytest.MonkeyPatch) -> None:
        holding = go_engine.GoFactsGate.holding
        release = js_ts_engine.JsTsRowsGate.release
        write = js_ts_engine.write_definition_rows

        @contextmanager
        def held(
            gate: go_engine.GoFactsGate,
            lists: Callable[[], go_engine.GoPendingFacts],
            path: str | None,
            active: bool = True,
        ) -> Generator[go_engine.HeldGoFacts]:
            with holding(gate, lists, path, active) as batch:
                yield batch
            if gate is self.updater._go_facts and active and path is not None:
                if path.endswith(_JS_TS_SUFFIXES):
                    self.queued[path] = batch.queued

        def released(
            gate: js_ts_engine.JsTsRowsGate,
            files: Collection[str] = frozenset(),
            written: Collection[tuple[str, str]] = frozenset(),
            members: bool = False,
            *,
            retain_replaced_relationships: bool = False,
        ) -> None:
            if gate is self.updater._js_ts_rows:
                self.keep(gate)
            release(
                gate,
                files,
                written,
                members,
                retain_replaced_relationships=retain_replaced_relationships,
            )

        def wrote(
            found: Sequence[JsTsDefinitionRows],
            file_props: Mapping[str, GoFileProps],
            sink: IngestorProtocol,
            then: Callable[[frozenset[tuple[str, str]]], None] | None = None,
            after_file_relationships: Callable[[str], None] | None = None,
        ) -> frozenset[tuple[str, str]]:
            if sink is self.updater._sink:
                self.engine.update((rows.path, rows) for rows in found)
                processor = self.updater.factory.definition_processor
                self.constant_types += processor.pending_constant_types
            return write(
                found,
                file_props,
                sink,
                then,
                after_file_relationships=after_file_relationships,
            )

        patch.setattr(go_engine.GoFactsGate, "holding", held)
        patch.setattr(js_ts_engine.JsTsRowsGate, "release", released)
        patch.setattr(js_ts_engine, "write_definition_rows", wrote)

    def keep(self, gate: js_ts_engine.JsTsRowsGate) -> None:
        """The members each file's held rows write, merged as the store
        merges a node written twice."""
        for batch in gate._batches:
            if batch.path is None:
                continue
            nodes = self.nodes.setdefault(batch.path, {})
            edges = self.edges.setdefault(batch.path, [])
            for row in batch.rows:
                if isinstance(row, go_engine._HeldNode):
                    if row.label in _MEMBER_LABELS:
                        node = (
                            str(row.label),
                            str(row.properties[cs.KEY_QUALIFIED_NAME]),
                        )
                        nodes.setdefault(node, {}).update(row.properties)
                elif row.rel_type in _MEMBER_RELATIONSHIPS:
                    properties = row.kwargs.get("properties") or (
                        row.args[0] if row.args else None
                    )
                    edges.append(
                        _member_edge(row.start, row.rel_type, row.end, properties)
                    )


def _member_edge(
    start: tuple[str, str, PropertyValue],
    rel_type: str,
    end: tuple[str, str, PropertyValue],
    properties: PropertyDict | None,
) -> _MemberEdge:
    return (
        str(start[0]),
        str(start[2]),
        str(rel_type),
        str(end[0]),
        str(end[2]),
        tuple(sorted((properties or {}).items())),
    )


@contextmanager
def _covering(
    store: _CoveredStore,
    parents: _ParentRecorder,
    imports: _ImportRecorder,
    fold: _FoldRecorder,
    facts: _FactsRecorder,
) -> Generator[None]:
    """Mark what the covered passes write, and record what the class pass
    reads of each class's parents, what the imports pass leaves, how the run
    called the fold and what pass 2 and the engine hand on of each file for
    after stage 6, while the block runs."""
    with pytest.MonkeyPatch.context() as patch:
        for name in _COVERED_PASSES:
            patch.setattr(
                DefinitionProcessor,
                name,
                _marking(store, getattr(DefinitionProcessor, name)),
            )
        _recording_at_the_sink(patch, store)
        parents.patch(patch)
        imports.patch(patch)
        fold.patch(patch)
        facts.patch(patch)
        yield


def _keeping_pythons_exports(patch: pytest.MonkeyPatch, updater: GraphUpdater) -> None:
    """Leave `updater`'s export tables as pass 2 recorded them, its own
    alone: these tests hold the engine's fold to them, and the hand-back
    (step 6) would put the fold's own in their place, which
    `test_js_ts_engine_exports.py` holds to Python's run instead."""
    hand_back = js_ts_engine.hand_back_exports

    def kept(parts: JsTsIndexParts, imports: ImportProcessor) -> int:
        if imports is updater.factory.import_processor:
            return 0
        return hand_back(parts, imports)

    patch.setattr(js_ts_engine, "hand_back_exports", kept)


def _is_js_ts(props: Mapping[str, PropertyValue]) -> bool:
    return str(props.get(cs.KEY_PATH, "")).endswith(_JS_TS_SUFFIXES)


class Read:
    """A repository Python indexed, with JS/TS on Python and the engine's
    fold beside it, under the preview and with every member group on, its
    export tables kept as pass 2 recorded them: what its covered passes
    wrote on each JS/TS node, what the whole run left there, the registries
    and tables it left, the `index.txt` it wrote, what
    its pass 2 queued and wrote of each file for after stage 6, and the
    engine's index of the same files, each in walk order under the module
    name the fold gave it."""

    def __init__(self, repo: Path, scratch: Path) -> None:
        store = _CoveredStore()
        with pytest.MonkeyPatch.context() as previewed:
            previewed.setattr(index_engine, "PREVIEW", cs.JS_TS_LANGUAGES)
            parsers, queries = load_parsers()
            if not cs.JS_TS_LANGUAGES <= set(parsers):
                pytest.skip("the JS/TS parsers are not available")
            updater = GraphUpdater(
                ingestor=store,
                repo_path=repo,
                parsers=parsers,
                queries=queries,
                project_name=_PROJECT,
                skip_embeddings=True,
                state_dir=scratch / "state",
                handoff_dir=scratch / "handoffs",
                index_engine=parse_index_engine(_SELECTION),
                capture=MEMBERS,
            )
            recorder = _ParentRecorder(updater)
            imported = _ImportRecorder(updater)
            fold = _FoldRecorder(updater)
            facts = _FactsRecorder(updater)
            _keeping_pythons_exports(previewed, updater)
            on_pythons_call_pass(previewed, updater)
            with _covering(store, recorder, imported, fold, facts):
                updater.run(force=True)
        index = updater.js_ts_engine_index
        assert index is not None, "the preview did not fold the JS/TS files"
        assert fold.again is not None
        self.index = index
        self.fold_again = fold.again
        self.facts = facts
        self.updater = updater
        self.written = (scratch / "handoffs" / _INDEX).read_bytes()
        self.python = {
            node: props for node, props in store.covered.items() if _is_js_ts(props)
        }
        self.relationships = sorted(store.relationships)
        self.class_parents = recorder.classes
        self.import_processor = updater.factory.import_processor
        self.direct_exports = dict(self.import_processor.commonjs_direct_exports)
        self.default_exports = dict(self.import_processor.esm_default_exports)
        self.imports = {
            module_qn: tables._replace(missing=imported.missing.get(module_qn, []))
            for module_qn, tables in imported.tables.items()
        }
        self.final = {
            (label, str(props[cs.KEY_QUALIFIED_NAME])): props
            for (label, _uid), props in store.nodes.items()
            if (label, str(props.get(cs.KEY_QUALIFIED_NAME))) in self.python
        }
        self.repo = repo

    def files(self) -> list[JsTsDefinitionFile]:
        return [folded.file for folded in self.index.files]

    def engine(self) -> dict[tuple[str, str], PropertyDict]:
        return {
            (str(row.label), row.qualified_name): row.properties
            for file in self.files()
            for row in file.rows
        }

    def modules(self) -> list[tuple[str, JsTsDefinitionFile]]:
        """Each file the engine read, with the module it read it as."""
        return [(folded.module_qn, folded.file) for folded in self.index.files]


def _differences(
    python: Mapping[tuple[str, str], PropertyDict],
    engine: Mapping[tuple[str, str], PropertyDict],
) -> list[str]:
    differences = [f"-{node}" for node in sorted(set(python) - set(engine))]
    differences += [f"+{node}" for node in sorted(set(engine) - set(python))]
    for node in sorted(set(python) & set(engine)):
        written, read = python[node], engine[node]
        if carried := set(read) & _RUN_KEYS:
            differences.append(f"{node} carries the run's {sorted(carried)}")
        for key in sorted((set(written) | set(read)) - _RUN_KEYS):
            expected = _typed(written.get(key, _ABSENT))
            found = _typed(read.get(key, _ABSENT))
            if expected != found:
                differences.append(f"{node} {key}: - {expected!r} + {found!r}")
    return differences


def _table_differences(read: Read) -> list[str]:
    """The module extras' tables and the class pass's parents, the engine's
    against what Python's run recorded."""
    modules = read.modules()
    differences: list[str] = []
    for name, python, engine in (
        (
            "direct export",
            read.direct_exports,
            {
                module_qn: file.extras.direct_export
                for module_qn, file in modules
                if file.extras.direct_export is not None
            },
        ),
        (
            "default export",
            read.default_exports,
            {
                module_qn: file.extras.default_export
                for module_qn, file in modules
                if file.extras.default_export is not None
            },
        ),
    ):
        js_ts = {module_qn for module_qn, _ in modules}
        python = {key: value for key, value in python.items() if key in js_ts}
        differences += [
            f"{name} of {module_qn}: - {python.get(module_qn)!r} + {engine.get(module_qn)!r}"
            for module_qn in sorted(set(python) | set(engine))
            if python.get(module_qn) != engine.get(module_qn)
        ]
    relationships = sorted(_engine_relationships(modules))
    if relationships != read.relationships:
        missing = sorted(set(read.relationships) - set(relationships))
        extra = sorted(set(relationships) - set(read.relationships))
        differences += [f"- {row}" for row in missing] + [f"+ {row}" for row in extra]
    return differences + _parent_differences(read, modules)


def _engine_relationships(
    modules: list[tuple[str, JsTsDefinitionFile]],
) -> Iterator[_Relationship]:
    for module_qn, file in modules:
        for label, qualified_name in file.extras.load_calls:
            yield (
                str(cs.NodeLabel.MODULE),
                module_qn,
                str(cs.RelationshipType.CALLS),
                label,
                qualified_name,
                (),
            )


def _parent_differences(
    read: Read, modules: list[tuple[str, JsTsDefinitionFile]]
) -> list[str]:
    """Each class's parents, read in the class pass's order: the label, the
    append rule and where each parent is written, with what the class pass
    named it. The read's own are held to it where the module's imports bind
    the parent (`_engine_parents`), and the fold's names for every parent
    (`_named`)."""
    read_classes: dict[str, list[tuple[JsTsClassParents, Mapping[str, str]]]] = {}
    for module_qn, file in modules:
        tables = read.imports.get(module_qn)
        bound = {} if tables is None else tables.mapping
        for found in file.classes:
            read_classes.setdefault(found.qualified_name, []).append((found, bound))
    folded: dict[str, list[_Parents]] = {}
    for file in read.index.files:
        for found, (extends, implements) in zip(
            file.file.classes, file.bases, strict=True
        ):
            folded.setdefault(found.qualified_name, []).append(
                (
                    found.label,
                    found.append,
                    _named(found.extends, extends),
                    _named(found.implements, implements),
                )
            )
    differences = []
    for class_qn in sorted(set(read.class_parents) | set(read_classes) | set(folded)):
        python = read.class_parents.get(class_qn, [])
        expected = [_python_parents(found) for found in python]
        ours = read_classes.get(class_qn, [])
        theirs: list[_ClassRecord | None] = [*python, *[None] * len(ours)]
        if expected != [
            _engine_parents(found, bound, their)
            for (found, bound), their in zip(ours, theirs)
        ]:
            read_parents = [found for found, _bound in ours]
            differences.append(
                f"parents of {class_qn}: - {python!r} + {read_parents!r}"
            )
        if expected != folded.get(class_qn, []):
            differences.append(
                f"folded parents of {class_qn}: - {expected!r} + {folded.get(class_qn)!r}"
            )
    return differences


type _Site = tuple[int, int, int, int] | None
type _Resolved = list[tuple[str | None, _Site]]
type _Parents = tuple[str, bool, _Resolved, _Resolved]


def _python_parents(found: _ClassRecord) -> _Parents:
    return (
        found.label,
        found.append,
        [(qn, site) for qn, site in found.extends],
        [(qn, site) for qn, site in found.implements],
    )


def _resolved(
    parents: Sequence[JsTsParentRef],
    bound: Mapping[str, str],
    theirs: _Sited,
    written: Sequence[str] = (),
) -> _Resolved:
    """The engine's parents with what the imports bind them to, and, for
    one they do not bind (`bound`, the module's import map), the name
    Python resolved, which the fold's names check (`_named`). One they bind
    carries its target itself, so a read that lost it differs. So does an
    unbound one the engine spells otherwise than Python's resolver was
    handed it (`written`, as the class pass met them): `React` read for
    `React.Component` would resolve as Python's does only by chance (#3990
    review)."""
    names: list[str | None] = [qn for qn, _site in theirs] + [None] * len(parents)
    spelled: list[str | None] = [*written] + [None] * len(parents)
    return [
        (
            _unbound(parent, name, spelling)
            if parent.imported is None and parent.written not in bound
            else parent.imported,
            parent.site,
        )
        for parent, name, spelling in zip(parents, names, spelled)
    ]


def _unbound(
    parent: JsTsParentRef, name: str | None, spelling: str | None
) -> str | None:
    if spelling is None or parent.written == spelling:
        return name
    return f"{parent.written!r}, which Python read as {spelling!r}"


def _engine_parents(
    found: JsTsClassParents, bound: Mapping[str, str], python: _ClassRecord | None
) -> _Parents:
    return (
        found.label,
        found.append,
        _resolved(
            found.extends,
            bound,
            python.extends if python else [],
            python.extends_written if python else [],
        ),
        _resolved(found.implements, bound, python.implements if python else []),
    )


def _named(parents: Sequence[JsTsParentRef], names: Sequence[str]) -> _Resolved:
    """The engine's parents, each with the name the fold gave it."""
    return [(name, parent.site) for parent, name in zip(parents, names, strict=True)]


def _import_differences(read: Read) -> list[str]:
    """Each module's import tables, the engine's (its read, resolved by its
    own module resolution) against what Python's imports pass left."""
    differences: list[str] = []
    for module_qn, file in read.modules():
        python = read.imports.get(module_qn)
        engine = file.imports
        if python is None or engine is None:
            differences.append(f"imports of {module_qn}: - {python!r} + {engine!r}")
            continue
        for field in JsTsImports._fields:
            expected, found = getattr(python, field), getattr(engine, field)
            if expected != found:
                differences.append(
                    f"{field} of {module_qn}: - {expected!r} + {found!r}"
                )
    return differences


def _keyed_differences[K, V](
    name: str, python: Mapping[K, V], engine: Mapping[K, V]
) -> list[str]:
    return [
        f"{name} {key!r}: - {python.get(key)!r} + {engine.get(key)!r}"
        for key in sorted(set(python) | set(engine), key=repr)
        if python.get(key) != engine.get(key)
    ]


def _js_ts_modules(read: Read) -> dict[str, str]:
    """Python's JS/TS modules, with their paths from the root."""
    modules = read.updater.factory.definition_processor.module_qn_to_file_path
    return {
        qn: cached_relative_path(path, read.repo).as_posix()
        for qn, path in modules.items()
        if module_language(path) in cs.JS_TS_LANGUAGES
    }


def _registry_differences(read: Read) -> list[str]:
    """The fold's modules, definitions, simple names and parents against
    what Python's registries hold of JS/TS's."""
    updater = read.updater
    registry = updater.function_registry
    dp = updater.factory.definition_processor
    js_ts = _js_ts_modules(read)
    index = read.index

    def own(qn: str) -> bool:
        return registry.language_of(qn) in cs.JS_TS_LANGUAGES

    simple_names = {
        name: frozenset(qn for qn in found if own(qn))
        for name, found in updater.simple_name_lookup.items()
    }
    return (
        _keyed_differences(
            "module",
            js_ts,
            {folded.module_qn: folded.file.path for folded in index.files},
        )
        + _keyed_differences(
            "definition",
            {qn: str(label) for qn, label in registry.items() if own(qn)},
            {qn: str(label) for qn, label in index.labels.items()},
        )
        + _keyed_differences(
            "simple name",
            {name: found for name, found in simple_names.items() if found},
            dict(index.simple_names),
        )
        + _keyed_differences(
            "parents",
            {
                qn: list(parents)
                for qn, parents in dp.class_inheritance.items()
                if dp.class_owner_module.get(qn) in js_ts
            },
            {qn: list(parents) for qn, parents in index.parents.items()},
        )
    )


def _js_export_kind(export: JsExport) -> str:
    if isinstance(export, JsNamespaceExport):
        return str(cs.JsExportKind.NAMESPACE)
    if isinstance(export, JsMemberExport):
        return str(cs.JsExportKind.MEMBER)
    return str(cs.JsExportKind.LOCAL if export.local else cs.JsExportKind.REEXPORT)


def _fold_table_differences(read: Read) -> list[str]:
    """The fold's tables keyed by module against Python's: the export tables,
    the workspace package imports, the folded overloads and the Symbol
    constants. A file's import map is held to what pass 2 left
    (`_import_differences`), and the index's, which stage 6 points at modules
    JS/TS can load, to the `index.txt` Python's run wrote
    (`_index_differences`)."""
    updater = read.updater
    imports = read.import_processor
    js_ts = _js_ts_modules(read)
    files = read.index.files
    return (
        _keyed_differences(
            "exports",
            {
                m: {
                    name: (export.target, _js_export_kind(export))
                    for name, export in table.items()
                }
                for m, table in imports.js_export_bindings.items()
                if m in js_ts and table
            },
            {
                folded.module_qn: {
                    name: (export.target, export.kind)
                    for name, export in folded.exports.items()
                }
                for folded in files
                if folded.exports
            },
        )
        + _keyed_differences(
            "package imports",
            {
                m: frozenset(names)
                for m, names in imports.js_ts_package_imports.items()
                if m in js_ts and names
            },
            {
                folded.module_qn: folded.file.imports.package
                for folded in files
                if folded.file.imports and folded.file.imports.package
            },
        )
        + _keyed_differences(
            "folded overloads",
            {
                m: frozenset(starts)
                for m, starts in updater.factory.definition_processor.folded_overloads.items()
                if m in js_ts
            },
            {
                folded.module_qn: folded.overloads
                for folded in files
                if folded.overloads is not None
            },
        )
        + _keyed_differences(
            "Symbol constants",
            {"all": frozenset(updater.factory.call_processor.js_symbol_constants)},
            {"all": frozenset(qn for folded in files for qn in folded.symbols)},
        )
    )


# The kinds of `index.txt` line that hold JS/TS's facts alone, module
# resolution's workspace packages and tsconfig rules among them.
_JS_TS_ONLY_KINDS = frozenset(
    {
        cs.HandoffKind.JS_EXPORT,
        cs.HandoffKind.JS_STAR_EXPORT,
        cs.HandoffKind.JS_DEFAULT_EXPORT,
        cs.HandoffKind.JS_COMMONJS_EXPORT,
        cs.HandoffKind.TS_OVERLOAD,
        cs.HandoffKind.JS_PACKAGE,
        cs.HandoffKind.JS_TSCONFIG,
    }
)


def _js_ts_line(read: Read, js_ts: Mapping[str, str], line: str) -> str | None:
    """`line` of Python's `index.txt` as it holds JS/TS's facts, None for
    one that holds none: a module, a definition, an import map or a class's
    parents of JS/TS's, a simple name's JS/TS definitions alone."""
    registry = read.updater.function_registry
    owners = read.updater.factory.definition_processor.class_owner_module
    kind, key, value = line.split(cs.REFERENCE_FIELD_SEPARATOR, 2)
    match kind:
        case cs.HandoffKind.MODULE | cs.HandoffKind.IMPORTS:
            return line if key in js_ts else None
        case cs.HandoffKind.DEFINITION:
            return line if registry.language_of(key) in cs.JS_TS_LANGUAGES else None
        case cs.HandoffKind.INHERITS:
            return line if owners.get(key) in js_ts else None
        case cs.HandoffKind.SIMPLE_NAME:
            found = [
                qn
                for qn in json.loads(value)
                if registry.language_of(qn) in cs.JS_TS_LANGUAGES
            ]
            if not found:
                return None
            return cs.REFERENCE_FIELD_SEPARATOR.join((kind, key, canonical_json(found)))
        case _:
            return line if kind in _JS_TS_ONLY_KINDS else None


def _index_differences(read: Read) -> list[str]:
    """The project index hand-off's JS/TS sections the fold wrote, byte for
    byte, against the `index.txt` Python's run wrote, read for JS/TS's
    facts."""
    header, *lines = read.written.decode(cs.ENCODING_UTF8).split(cs.LINE_FEED)[:-1]
    js_ts = _js_ts_modules(read)
    kept = sorted(
        found for line in lines if (found := _js_ts_line(read, js_ts, line)) is not None
    )
    python = "".join(f"{line}{cs.LINE_FEED}" for line in (header, *kept))
    engine = read.index.index_text
    if python.encode(cs.ENCODING_UTF8) == engine.encode(cs.ENCODING_UTF8):
        return []
    written, folded = set(python.splitlines()), set(engine.splitlines())
    return [f"index - {line}" for line in sorted(written - folded)] + [
        f"index + {line}" for line in sorted(folded - written)
    ] or ["index: the same lines in another order"]


def _list_differences[T](
    name: str, python: Sequence[T], engine: Sequence[T]
) -> list[str]:
    """Two lists entry for entry, in order."""
    differences = [
        f"{name}[{at}]: - {expected!r}\n  + {found!r}"
        for at, (expected, found) in enumerate(zip(python, engine, strict=False))
        if expected != found
    ]
    if len(python) != len(engine):
        differences.append(
            f"{name}: {len(python)} entries - Python's, {len(engine)} + the engine's;"
            f" past the shorter: - {list(python[len(engine) :])[:3]!r}"
            f" + {list(engine[len(python) :])[:3]!r}"
        )
    return differences


def _engine_members(
    rows: JsTsDefinitionRows,
) -> tuple[dict[tuple[str, str], PropertyDict], list[_MemberEdge]]:
    """The engine's members of one file: each node, merged as the store
    merges a node written twice, without its file's paths, which the run
    adds as it does a definition's (`_RUN_KEYS`), and what declares each."""
    nodes: dict[tuple[str, str], PropertyDict] = {}
    for row in rows.nodes:
        if row.label in _MEMBER_LABELS:
            node = (str(row.label), row.qualified_name)
            nodes.setdefault(node, {}).update(row.properties)
    edges = [
        _member_edge(link.start, link.rel_type, link.end, link.properties)
        for link in rows.relationships
        if link.rel_type in _MEMBER_RELATIONSHIPS
    ]
    return nodes, edges


def _facts_differences(read: Read) -> list[str]:
    """For each JS/TS file, what Python's pass 2 queued for after stage 6,
    entry for entry and in order, and the members it wrote, key for key,
    against what the engine read of the file."""
    facts = read.facts
    differences: list[str] = []
    for path in sorted(set(facts.queued) | set(facts.engine)):
        python = facts.queued.get(path)
        rows = facts.engine.get(path)
        if python is None or rows is None or rows.pending is None:
            differences.append(f"facts of {path}: - {python!r} + {rows!r}")
            continue
        for name, expected, found in zip(
            go_engine.GoPendingFacts._fields, python, rows.pending, strict=True
        ):
            differences += _list_differences(f"{name} of {path}", expected, found)
        nodes, edges = _engine_members(rows)
        differences += _differences(facts.nodes.get(path, {}), nodes)
        python_edges = sorted(facts.edges.get(path, []))
        if python_edges != sorted(edges):
            missing = set(python_edges) - set(edges)
            extra = set(edges) - set(python_edges)
            differences += [f"- {edge}" for edge in sorted(missing)]
            differences += [f"+ {edge}" for edge in sorted(extra)]
            if not missing and not extra:
                differences.append(f"member edges of {path}: as often - no")
    return differences + _list_differences(
        "constant types",
        sorted(q for q in facts.constant_types if q.path.endswith(_JS_TS_SUFFIXES)),
        sorted(js_ts_engine.constant_types(list(facts.engine.values()))),
    )


def _facts_sizes(read: Read) -> tuple[int, int, int, int, int]:
    """How many type facts, parameter types, field types and IMPORTS entries
    the engine handed on, and how many members it wrote."""
    pending = [rows.pending for rows in read.facts.engine.values() if rows.pending]
    return (
        sum(len(found.type_facts) for found in pending),
        sum(len(found.parameter_types) for found in pending),
        sum(len(found.field_types) for found in pending),
        sum(len(found.imports) for found in pending),
        sum(
            row.label in _MEMBER_LABELS
            for rows in read.facts.engine.values()
            for row in rows.nodes
        ),
    )


def _assert_same(read: Read) -> int:
    engine = read.engine()
    differences = (
        _differences(read.python, engine)
        + _table_differences(read)
        + _import_differences(read)
        + _registry_differences(read)
        + _fold_table_differences(read)
        + _index_differences(read)
        + _facts_differences(read)
    )
    assert not differences, (
        f"{len(differences)} differences, - Python's, + the engine's:\n"
        + "\n".join(differences[:_SHOWN])
    )
    return len(engine)


def _repo(root: Path, files: Mapping[str, str | bytes]) -> Path:
    for rel, data in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(data, bytes):
            path.write_bytes(data)
        else:
            path.write_bytes(data.encode(cs.ENCODING_UTF8))
    return root


def _corpus_files(rng: random.Random) -> Iterator[tuple[str, str]]:
    for index, (extension, text) in enumerate(written_snippets()):
        yield f"s{index:04d}/s{extension}", text
    for index, (extension, text) in enumerate(
        generated_definition_sources(rng, _GENERATED)
    ):
        yield f"g{index:04d}/g{extension}", text


class TestTheEnginesDefinitionsArePythons:
    @pytest.mark.parametrize("corner", sorted(CORNERS))
    def test_on_each_corner(self, corner: str, tmp_path: Path) -> None:
        repo = _repo(tmp_path / "repo", CORNERS[corner])

        assert _assert_same(Read(repo, tmp_path)) > len(CORNERS[corner])

    def test_a_parent_the_imports_bind_carries_their_target(
        self, tmp_path: Path
    ) -> None:
        repo = _repo(
            tmp_path / "repo",
            {
                "base.ts": "export class Base {}\n",
                "child.ts": (
                    "import { Base } from './base';\nclass Child extends Base {}\n"
                ),
            },
        )
        child, target = f"{_PROJECT}.child.Child", f"{_PROJECT}.base.Base"

        read = Read(repo, tmp_path)

        python = read.class_parents[child][0]
        engine = next(
            parents
            for _module_qn, file in read.modules()
            for parents in file.classes
            if parents.qualified_name == child
        )
        bound = read.imports[f"{_PROJECT}.child"].mapping
        assert bound == {"Base": target}
        assert [qn for qn, _site in python.extends] == [target]
        assert [parent.imported for parent in engine.extends] == [target]
        # A read that lost the target differs; Python's name stands in only
        # for a parent no import binds.
        lost = [parent._replace(imported=None) for parent in engine.extends]
        assert _resolved(lost, bound, python.extends) != python.extends
        assert _resolved(lost, {}, python.extends) == python.extends
        assert _assert_same(read) > 2

    def test_an_unbound_parent_carries_its_written_spelling(
        self, tmp_path: Path
    ) -> None:
        # No import binds `React`, so the comparison takes Python's resolved
        # name; the engine's spelling must still be the one Python's resolver
        # was handed, or `React` read for `React.Component` would pass
        # (#3990 review).
        repo = _repo(
            tmp_path / "repo", {"w.ts": "class Widget extends React.Component {}\n"}
        )
        widget = f"{_PROJECT}.w.Widget"

        read = Read(repo, tmp_path)

        python = read.class_parents[widget][0]
        engine = next(
            parents
            for _module_qn, file in read.modules()
            for parents in file.classes
            if parents.qualified_name == widget
        )
        assert python.extends_written == ["React.Component"]
        assert [parent.written for parent in engine.extends] == ["React.Component"]
        right = _resolved(engine.extends, {}, python.extends, python.extends_written)
        short = [parent._replace(written="React") for parent in engine.extends]
        wrong = _resolved(short, {}, python.extends, python.extends_written)
        assert right == python.extends
        assert wrong != python.extends

    def test_on_every_js_ts_source_the_tests_write(self, tmp_path: Path) -> None:
        snippets = written_snippets()
        repo = _repo(
            tmp_path / "repo",
            {
                f"s{index:04d}/s{extension}": text
                for index, (extension, text) in enumerate(snippets)
            },
        )

        read = Read(repo, tmp_path)
        rows = _assert_same(read)

        # The corpus must not shrink unnoticed. #3958's consolidation of the
        # suite left 1,026 sources and 5,349 rows; the floors sit some 13%
        # under them.
        assert len(snippets) > 900
        assert rows > 4500
        # On this branch it left 2,368 facts, 1,167 parameters, 417 fields,
        # 746 imports and 3,387 members; their floors sit as far under.
        facts, parameters, fields, imports, members = _facts_sizes(read)
        assert facts > 2050
        assert parameters > 1000
        assert fields > 360
        assert imports > 650
        assert members > 2950

    def test_on_generated_files(self, tmp_path: Path) -> None:
        rng = random.Random(_SEED)
        repo = _repo(
            tmp_path / "repo",
            {
                f"g{index:04d}/g{extension}": text
                for index, (extension, text) in enumerate(
                    generated_definition_sources(rng, _GENERATED)
                )
            },
        )

        read = Read(repo, tmp_path)
        assert _assert_same(read) > 2000
        facts, parameters, fields, imports, members = _facts_sizes(read)
        assert facts > 500
        assert parameters > 150
        assert fields > 25
        assert imports > 600
        assert members > 550


class TestTheFactsArePythons:
    @pytest.mark.parametrize("corner", sorted(FACTS_CORNERS))
    def test_on_each_corner_of_a_fact(self, corner: str, tmp_path: Path) -> None:
        repo = _repo(tmp_path / "repo", FACTS_CORNERS[corner])

        read = Read(repo, tmp_path)

        assert _assert_same(read) > 0
        facts, parameters, fields, imports, members = _facts_sizes(read)
        assert facts + parameters + fields + imports + members > 3


class TestTheFoldIsPythons:
    @pytest.mark.parametrize("corner", sorted(FOLD_CORNERS))
    def test_on_each_corner_of_the_fold(self, corner: str, tmp_path: Path) -> None:
        repo = _repo(tmp_path / "repo", FOLD_CORNERS[corner])

        assert _assert_same(Read(repo, tmp_path)) > 0

    def test_a_name_another_file_took_reads_the_file_again(
        self, tmp_path: Path
    ) -> None:
        # `foo.ts`, walked first, holds `demo.foo.bar.baz`, which the
        # function `baz` of `foo/bar.ts` asks for: the read on the pool named
        # it plainly, and only the project's registry says otherwise.
        repo = _repo(tmp_path / "repo", FOLD_CORNERS["clash_across_files"])

        read = Read(repo, tmp_path)

        reread = [folded.file.path for folded in read.index.files if folded.reread]
        assert reread == ["foo/bar.ts", "x/y.ts"]
        assert "demo.foo.bar.baz@1" in read.index.labels
        _assert_same(read)

    def test_the_index_holds_every_js_ts_section(self, tmp_path: Path) -> None:
        files = {
            f"{name}/{rel}": text
            for name, fixture in FOLD_CORNERS.items()
            for rel, text in fixture.items()
        }
        read = Read(_repo(tmp_path / "repo", files), tmp_path)

        kinds = {
            line.split("\t", 1)[0] for line in read.index.index_text.splitlines()[1:]
        }

        assert kinds >= {
            str(kind) for kind in cs.HandoffKind if kind.startswith(("js_", "ts_"))
        } | {"module", "definition", "simple_name", "imports", "inherits"}
        _assert_same(read)


class TestTheRecordsAreTheRunsOwn:
    def test_a_replica_run_inside_the_run_records_nothing(self, tmp_path: Path) -> None:
        # The `both` engine mode indexes a compared repository twice more
        # inside the run's `run`, through replicas: their class pass, imports
        # pass and fold are not the run's.
        repo = _repo(tmp_path / "repo", FOLD_CORNERS["bases_through_barrels"])
        alone = Read(repo, tmp_path / "alone")
        run = GraphUpdater.run

        def run_then_a_replica(updater: GraphUpdater, force: bool = False) -> None:
            run(updater, force)
            replica = updater.replica(
                _StatefulIngestor(),
                state_dir=tmp_path / "replica" / "state",
                handoff_dir=tmp_path / "replica" / "handoffs",
            )
            run(replica, True)

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(GraphUpdater, "run", run_then_a_replica)
            beside = Read(repo, tmp_path / "beside")

        assert alone.class_parents
        assert beside.class_parents == alone.class_parents
        assert beside.imports == alone.imports
        fold = beside.fold_again
        assert isinstance(fold, partial)
        called = inspect.signature(js_ts_engine.js_ts_index).bind(
            *fold.args, **fold.keywords
        )
        assert called.arguments["imports"] is beside.import_processor
        _assert_same(beside)


@pytest.fixture(scope="module")
def corpus(tmp_path_factory: pytest.TempPathFactory) -> Read:
    root = tmp_path_factory.mktemp("js_ts_props")
    rng = random.Random(_SEED)
    files: dict[str, str | bytes] = dict(_corpus_files(rng))
    files.update(
        (f"c_{corner}/{rel}", data)
        for corner, corner_files in CORNERS.items()
        for rel, data in corner_files.items()
    )
    return Read(_repo(root / "repo", files), root)


def _index_on(read: Read, threads: int) -> JsTsIndexParts:
    """The fold the run made, made again on `threads`."""
    made = engine_frame.new_engine(threads)
    assert made is not None, "the extension lacks the engine; rebuild the crate"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(engine_frame, "engine", lambda: made)
        return read.fold_again()


class TestTheReadIsTheSameEverywhere:
    def test_on_one_thread_two_and_every_core(self, corpus: Read) -> None:
        one = _index_on(corpus, 1)

        # 9,554 rows and 15,581 index lines since #3958's consolidation of
        # the suite; the floors sit some 13% under them.
        assert sum(len(folded.file.rows) for folded in one.files) > 8300
        assert len(one.index_text.splitlines()) > 13500
        assert _index_on(corpus, 2) == one
        assert _index_on(corpus, 0) == one

    def test_each_file_carries_the_md5_of_the_bytes_read(self, corpus: Read) -> None:
        written = sorted(
            path.relative_to(corpus.repo).as_posix()
            for path in corpus.repo.rglob("*")
            if path.is_file()
        )
        files = corpus.files()

        assert sorted(file.path for file in files) == written
        for file in files:
            data = (corpus.repo / file.path).read_bytes()
            assert file.digest == hashlib.md5(data, usedforsecurity=False).hexdigest()

    def test_a_file_that_cannot_be_read_reads_as_none(self, tmp_path: Path) -> None:
        repo = _repo(tmp_path / "repo", {"a.ts": "function f() {}\n"})
        claims = [
            JsTsClaim("a.ts", L.TS, f"{_PROJECT}.a"),
            JsTsClaim("gone.ts", L.TS, f"{_PROJECT}.gone"),
            JsTsClaim("a.ts", L.PYTHON, f"{_PROJECT}.a"),
        ]

        found = js_ts_engine.js_ts_read(repo, claims)

        assert [file is None for file in found] == [False, True, True]

    def test_later_passes_rewrite_only_what_the_next_slice_moves(
        self, corpus: Read
    ) -> None:
        # No pass after the covered ones writes again on a node they wrote:
        # the direct export's `is_exported`, the last such write, is the
        # module extras' own.
        rewritten = {
            (node, key)
            for node, written in corpus.python.items()
            for key, value in corpus.final[node].items()
            if key in written and _typed(written[key]) != _typed(value)
        }

        assert not rewritten


class TestTheRulesAreTheSameText:
    def test_the_modifiers_queries_are_the_ones_python_compiles(self) -> None:
        made = engine_frame.engine()
        if made is None or not hasattr(made, "JS_TS_DEFINITION_NAMES"):
            pytest.skip("the extension lacks the JS/TS engine")
        _names, highlights = made.JS_TS_DEFINITION_NAMES
        # Python reads the modifiers from each grammar's own query file,
        # which a base install (no `treesitter-full` extra) does not ship:
        # there Python parses no JS/TS file, so it has no modifiers to hold
        # the engine's to.
        parsers, _queries = parser_loader.load_parsers()
        if any(language not in parsers for language in (L.JS, L.TS, L.TSX)):
            pytest.skip("the JS/TS grammars are not installed")

        assert dict(highlights) == {
            language: parser_loader._highlights_source(language)
            for language in (L.JS, L.TS, L.TSX)
        }

    def test_the_queries_are_the_ones_python_runs(self) -> None:
        made = engine_frame.engine()
        if made is None or not hasattr(made, "JS_TS_QUERIES"):
            pytest.skip("the extension lacks the JS/TS engine's queries")
        texts = dict(made.JS_TS_QUERIES)
        imports = texts.pop("imports")
        spec = LANGUAGE_SPECS[L.TS]
        inlined_literals = _python_js_ts_query_literals()

        for name, text in texts.items():
            if hasattr(cs, name):
                assert text == getattr(cs, name)
            else:
                assert text in inlined_literals
        assert imports == parser_loader._build_query_pattern(
            spec.import_node_types, cs.CAPTURE_IMPORT
        )
        assert spec.import_node_types == LANGUAGE_SPECS[L.JS].import_node_types

    def test_the_rows_carry_the_graphs_names(self) -> None:
        made = engine_frame.engine()
        if made is None or not hasattr(made, "JS_TS_DEFINITION_NAMES"):
            pytest.skip("the extension lacks the JS/TS engine")
        names, _highlights = made.JS_TS_DEFINITION_NAMES

        assert dict(names) == {name: getattr(cs, name) for name, _value in names}

    def test_the_index_lines_carry_the_hand_offs_names(self) -> None:
        made = engine_frame.engine()
        if made is None or not hasattr(made, "JS_TS_INDEX_NAMES"):
            pytest.skip("the extension lacks the JS/TS fold")
        header, kinds, keys, export_kinds = made.JS_TS_INDEX_NAMES
        index = cs.HandoffFile.INDEX

        assert header == cs.HANDOFF_HEADER.format(
            file=index, version=cs.HANDOFF_FORMAT_VERSIONS[index]
        )
        assert dict(kinds) == {name: str(cs.HandoffKind[name]) for name, _ in kinds}
        handoff_literals = _module_string_literals(handoff)
        for name, value in keys:
            if hasattr(cs, name):
                assert value == getattr(cs, name)
            else:
                assert value in handoff_literals
        assert dict(export_kinds) == {
            name: str(kind) for name, kind in cs.JsExportKind.__members__.items()
        }

    def test_the_bases_are_named_by_pythons_tables(self) -> None:
        made = engine_frame.engine()
        if made is None or not hasattr(made, "JS_TS_BASE_NAMES"):
            pytest.skip("the extension lacks the JS/TS fold")
        global_classes, labels, builtin = made.JS_TS_BASE_NAMES

        assert frozenset(global_classes) == cs.JS_GLOBAL_CLASS_NAMES
        assert frozenset(labels) == {
            str(kind) for kind in base_target_kinds(cs.SupportedLanguage.JS)
        }
        assert builtin == cs.BUILTIN_PREFIX

    def test_every_node_kind_and_field_ast_js_names_is_the_engines(self) -> None:
        # Each value `constants/ast_js.py` names that a JS/TS grammar has as
        # a named node kind or a field, and each `TS_` one it has as a
        # token, is one of the engine's constants.
        made = engine_frame.engine()
        if made is None or not hasattr(made, "JS_TS_NODE_KINDS"):
            pytest.skip("the extension lacks the JS/TS engine")
        javascript = pytest.importorskip("tree_sitter_javascript")
        typescript = pytest.importorskip("tree_sitter_typescript")
        grammars = [
            Language(javascript.language()),
            Language(typescript.language_typescript()),
            Language(typescript.language_tsx()),
        ]
        kinds, tokens, fields = set(), set(), set()
        for name in _module_names():
            for value in _string_values(name):
                if any(grammar.id_for_node_kind(value, True) for grammar in grammars):
                    kinds.add(value)
                elif name.startswith("TS_") and any(
                    grammar.id_for_node_kind(value, False) for grammar in grammars
                ):
                    tokens.add(value)
                if any(grammar.field_id_for_name(value) for grammar in grammars):
                    fields.add(value)

        assert len(kinds) > 80
        assert tokens
        assert len(fields) > 10
        assert kinds <= set(made.JS_TS_NODE_KINDS)
        assert tokens <= set(made.JS_TS_TOKENS)
        assert fields <= set(made.JS_TS_FIELDS)


def _module_names() -> list[str]:
    """The names `constants/ast_js.py` assigns, its imports left out."""
    tree = ast.parse(Path(ast_js.__file__).read_text(encoding=cs.ENCODING_UTF8))
    return [
        target.id
        for node in tree.body
        if isinstance(node, ast.Assign | ast.AnnAssign)
        for target in (node.targets if isinstance(node, ast.Assign) else [node.target])
        if isinstance(target, ast.Name)
    ]


def _module_string_literals(*modules: ModuleType) -> set[str]:
    """String literals in the given Python modules' source files."""
    literals: set[str] = set()
    for module in modules:
        path = module.__file__
        if path is None:
            continue
        tree = ast.parse(Path(path).read_text(encoding=cs.ENCODING_UTF8))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                literals.add(node.value)
    return literals


def _python_js_ts_query_literals() -> set[str]:
    """String literals in the JS/TS parser modules holding inlined queries."""
    return _module_string_literals(ingest, module_system, import_processor)


def _string_values(name: str) -> list[str]:
    """The strings `ast_js` binds `name` to: itself, or a collection's."""
    value = getattr(ast_js, name)
    if isinstance(value, str):
        return [value]
    if isinstance(value, frozenset | set | tuple | list):
        return [item for item in value if isinstance(item, str)]
    return []


def _index(
    repo: Path, scratch: Path, selection: str
) -> tuple[GraphUpdater, _StatefulIngestor]:
    parsers, queries = load_parsers()
    if not cs.JS_TS_LANGUAGES <= set(parsers):
        pytest.skip("the JS/TS parsers are not available")
    store = _StatefulIngestor()
    updater = GraphUpdater(
        ingestor=store,
        repo_path=repo,
        parsers=parsers,
        queries=queries,
        project_name=_PROJECT,
        skip_embeddings=True,
        state_dir=scratch,
        index_engine=parse_index_engine(selection),
    )
    updater.run(force=True)
    return updater, store


def _nodes(store: _StatefulIngestor) -> dict[tuple[str, str], PropertyDict]:
    """The store's nodes but the time each run synced at."""
    return {
        (label, str(uid)): {
            key: value for key, value in props.items() if key != cs.KEY_LAST_SYNCED_AT
        }
        for (label, uid), props in store.nodes.items()
    }


class TestThePreviewReadsBesidePass2:
    def test_a_run_under_the_preview_keeps_the_engines_read_and_writes_pythons(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        files = {
            f"c_{corner}/{rel}": data
            for corner, corner_files in CORNERS.items()
            for rel, data in corner_files.items()
        }
        repo = _repo(tmp_path / "repo", files)
        python_run, python_store = _index(repo, tmp_path / "python", L.PYTHON)
        monkeypatch.setattr(index_engine, "PREVIEW", cs.JS_TS_LANGUAGES)
        selection = ",".join(
            f"{language}=rust" for language in sorted(cs.JS_TS_LANGUAGES)
        )

        preview_run, preview_store = _index(repo, tmp_path / "preview", selection)

        assert python_run.js_ts_engine_files is None
        read = preview_run.js_ts_engine_files
        assert read is not None
        assert len(read) == len(files)
        assert all(file is not None for file in read)
        assert _nodes(preview_store) == _nodes(python_store)
        assert preview_store.edge_props == python_store.edge_props
        assert preview_store.keyed_edges == python_store.keyed_edges

    def test_a_file_made_before_the_read_leaves_pythons_resolution_as_it_was(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # `./fmt.js` names no file when pass 2 reads it, only `fmt/index.js`,
        # and the import pass marks it so. A `fmt.js` made before the
        # engine's own resolution reads the specifier again must leave the
        # mark, and what call resolution makes of it, as Python's run left
        # them.
        repo = _repo(
            tmp_path / "repo",
            {
                "fmt/index.js": "export function trim(s) { return s.trim(); }\n",
                "a.js": (
                    "import { trim } from './fmt.js';\n"
                    "export function run(s) { return trim(s); }\n"
                ),
            },
        )
        made = repo / "fmt.js"
        hand_back = GraphUpdater._hand_back_go_index

        def making(updater: GraphUpdater) -> None:
            made.write_bytes(b"export const other = 1;\n")
            hand_back(updater)

        monkeypatch.setattr(GraphUpdater, "_hand_back_go_index", making)
        python_run, python_store = _index(repo, tmp_path / "python", L.PYTHON)
        made.unlink()
        monkeypatch.setattr(index_engine, "PREVIEW", cs.JS_TS_LANGUAGES)
        selection = ",".join(
            f"{language}=rust" for language in sorted(cs.JS_TS_LANGUAGES)
        )

        preview_run, preview_store = _index(repo, tmp_path / "preview", selection)

        assert preview_run.js_ts_engine_files is not None
        missing = {f"{_PROJECT}.fmt"}
        assert python_run.factory.import_processor._js_missing_file_modules == missing
        assert preview_run.factory.import_processor._js_missing_file_modules == missing
        assert _nodes(preview_store) == _nodes(python_store)
        assert preview_store.edge_props == python_store.edge_props
        assert preview_store.keyed_edges == python_store.keyed_edges

    def test_a_reingest_folds_its_walk(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # A retained updater keeps every file an earlier run parsed in
        # `_parsed_files` (#3989 review). The fold names every module of the
        # repository, so a one-file re-ingest hands it the re-ingest's own
        # walk, each file once and as it is now on disk (with `b.js`, deleted
        # since, omitted, #3992 review); and it builds rows for the file the
        # re-ingest re-parses alone.
        repo = _repo(
            tmp_path / "repo",
            {
                "a.js": "export function a() {}\n",
                "b.js": "export function b() {}\n",
                "c.ts": "export const c = 1;\n",
            },
        )
        monkeypatch.setattr(index_engine, "PREVIEW", cs.JS_TS_LANGUAGES)
        selection = ",".join(
            f"{language}=rust" for language in sorted(cs.JS_TS_LANGUAGES)
        )
        updater, _store = _index(repo, tmp_path / "state", selection)
        assert updater.js_ts_engine_files is not None
        assert len(updater.js_ts_engine_files) == 3
        fold = js_ts_engine.js_ts_index
        signature = inspect.signature(fold)
        claimed: list[tuple[list[str], list[str]]] = []

        def recording[**P](
            original: Callable[P, JsTsIndexParts],
        ) -> Callable[P, JsTsIndexParts]:
            def run(*args: P.args, **kwargs: P.kwargs) -> JsTsIndexParts:
                bound = signature.bind(*args, **kwargs).arguments
                claimed.append(
                    (
                        sorted(claim.rel_path for claim in bound["claims"]),
                        sorted(bound.get("rows_paths") or ()),
                    )
                )
                return original(*args, **kwargs)

            return run

        monkeypatch.setattr(js_ts_engine, "js_ts_index", recording(fold))
        (repo / "b.js").unlink()
        edited = b"export function a() { return 1; }\n"
        (repo / "a.js").write_bytes(edited)

        updater.reingest([repo / "a.js"])

        # Under `--engine-mode both` a fresh replica re-ingests the same file
        # for the comparison, so the engine may be asked more than once, each
        # time the same.
        assert claimed
        assert all(folded == (["a.js", "c.ts"], ["a.js"]) for folded in claimed), (
            claimed
        )
        files = updater.js_ts_engine_files
        assert files is not None
        digests = {file.path: file.digest for file in files if file is not None}
        assert sorted(digests) == ["a.js", "c.ts"]
        assert digests["a.js"] == hashlib.md5(edited, usedforsecurity=False).hexdigest()

    def test_a_workspace_miss_the_preview_meets_is_not_kept(
        self, tmp_path: Path, no_engine_preview: None
    ) -> None:
        # The preview reads files after pass 2 did, so it can look up a
        # workspace specifier pass 2 never met. Its miss must not stay in the
        # import pass's cache: once the file is made, the next run of the
        # same updater binds the name to it (#3990 review).
        repo = _repo(
            tmp_path / "repo",
            {
                "packages/pkg/package.json": '{"name": "@demo/pkg"}',
                "packages/pkg/index.js": "export const index = 1;\n",
                "app.js": "export const app = 1;\n",
            },
        )
        updater, _store = _index(repo, tmp_path / "state", L.PYTHON)
        imports = updater.factory.import_processor
        importer = f"{_PROJECT}.app"

        [preview_answer] = js_ts_engine.js_ts_resolve(
            repo, _PROJECT, [("app.js", "@demo/pkg/sub", False)]
        ).answers
        (repo / "packages/pkg/sub.js").write_text(
            "export const x = 1;\n", encoding="utf-8"
        )
        target = imports._resolve_js_import_target("@demo/pkg/sub", importer)

        assert preview_answer.module_qn == "@demo.pkg.sub"
        assert target.module_qn == f"{_PROJECT}.packages.pkg.sub"

    def test_a_batch_of_the_previews_requests_reads_each_manifest_once(
        self,
        tmp_path: Path,
        no_engine_preview: None,
    ) -> None:
        # A rows-only sync asks the resolver for one workspace package from
        # every importer. Looked up afresh each time, its manifest was read
        # and parsed once per importer (#4003 review): one batch reads it
        # once, and still leaves the import pass's cache as it found it.
        importers = [f"app{k}" for k in range(5)]
        repo = _repo(
            tmp_path / "repo",
            {
                "packages/pkg/package.json": (
                    '{"name": "@demo/pkg", "exports": {"./sub": "./sub.js"}}'
                ),
                "packages/pkg/sub.js": "export const sub = 1;\n",
                **{f"{name}.js": "export const app = 1;\n" for name in importers},
            },
        )
        updater, _store = _index(repo, tmp_path / "state", L.PYTHON)
        imports = updater.factory.import_processor
        cached = imports._map_js_workspace_import.cache_info().currsize
        requests = [
            (f"{name}.js", "@demo/pkg/sub", require)
            for require in (False, True)
            for name in importers
        ]

        resolved = js_ts_engine.js_ts_resolve(repo, _PROJECT, requests)

        assert [answer.module_qn for answer in resolved.answers] == [
            f"{_PROJECT}.packages.pkg.sub"
        ] * len(requests)
        assert [path for path, _ in resolved.reads] == ["packages/pkg/package.json"]
        assert imports._map_js_workspace_import.cache_info().currsize == cached

    def test_a_run_without_it_reads_nothing(
        self, tmp_path: Path, no_engine_preview: None
    ) -> None:
        repo = _repo(tmp_path / "repo", CORNERS["declarations"])
        selection = ",".join(
            f"{language}=rust" for language in sorted(cs.JS_TS_LANGUAGES)
        )

        updater, _store = _index(repo, tmp_path / "state", selection)

        assert updater.js_ts_engine_files is None

    def test_stopped_relationship_write_keeps_unreached_files_containment_edges(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # If writing the engine's relationship rows stops partway through,
        # cleanup must still replay Python's held containment edges for every
        # file whose engine relationships had not finished submitting.
        parsers, queries = load_parsers()
        if not cs.JS_TS_LANGUAGES <= set(parsers):
            pytest.skip("the JS/TS parsers are not available")
        repo = _repo(
            tmp_path / "repo",
            {
                "a.js": "export function alpha() {}\n",
                "b.js": "export function beta() {}\n",
            },
        )
        monkeypatch.setattr(index_engine, "PREVIEW", cs.JS_TS_LANGUAGES)
        selection = ",".join(
            f"{language}=rust" for language in sorted(cs.JS_TS_LANGUAGES)
        )
        store = _StatefulIngestor()
        original = store.ensure_relationship_batch
        failed = False

        def fail_once(
            from_spec: tuple[str, str, PropertyValue],
            rel_type: str,
            to_spec: tuple[str, str, PropertyValue],
            properties: PropertyDict | None = None,
        ) -> None:
            nonlocal failed
            if (
                not failed
                and str(rel_type) == str(cs.RelationshipType.DEFINES)
                and to_spec[2] == f"{_PROJECT}.a.alpha"
            ):
                failed = True
                raise RuntimeError("transient flush failure")
            original(from_spec, rel_type, to_spec, properties)

        monkeypatch.setattr(store, "ensure_relationship_batch", fail_once)
        updater = GraphUpdater(
            ingestor=store,
            repo_path=repo,
            parsers=parsers,
            queries=queries,
            project_name=_PROJECT,
            skip_embeddings=True,
            state_dir=tmp_path / "state",
            index_engine=parse_index_engine(selection),
        )

        with pytest.raises(RuntimeError, match="transient flush failure"):
            updater.run(force=True)

        defines = {
            (edge[1], edge[4])
            for edge in store.keyed_edges
            if edge[2] == str(cs.RelationshipType.DEFINES)
        }
        assert (f"{_PROJECT}.a", f"{_PROJECT}.a.alpha") in defines
        assert (f"{_PROJECT}.b", f"{_PROJECT}.b.beta") in defines

    def test_interrupted_fallback_release_preserves_remaining_batches_for_cleanup(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        no_engine_preview: None,
    ) -> None:
        # CodeRabbit Major on #3994: if fallback replay in `release()` is
        # interrupted by KeyboardInterrupt, the interrupted row and remaining
        # batches must stay on the gate so `finally` cleanup replays them.
        parsers, queries = load_parsers()
        if not cs.JS_TS_LANGUAGES <= set(parsers):
            pytest.skip("the JS/TS parsers are not available")
        repo = _repo(
            tmp_path / "repo",
            {
                "a.js": "export function alpha() {}\n",
                "b.js": "export function beta() {}\n",
            },
        )
        monkeypatch.setattr(index_engine, "PREVIEW", cs.JS_TS_LANGUAGES)
        selection = ",".join(
            f"{language}=rust" for language in sorted(cs.JS_TS_LANGUAGES)
        )

        def fail_fold(*_args: object, **_kwargs: object) -> object:
            raise RuntimeError("fold failed")

        monkeypatch.setattr(js_ts_engine, "js_ts_index", fail_fold)
        store = _StatefulIngestor()
        original = store.ensure_relationship_batch
        interrupted = False

        def interrupt_once(
            from_spec: tuple[str, str, PropertyValue],
            rel_type: str,
            to_spec: tuple[str, str, PropertyValue],
            properties: PropertyDict | None = None,
        ) -> None:
            nonlocal interrupted
            if (
                not interrupted
                and str(rel_type) == str(cs.RelationshipType.DEFINES)
                and to_spec[2] == f"{_PROJECT}.a.alpha"
            ):
                interrupted = True
                raise KeyboardInterrupt("stop replay")
            original(from_spec, rel_type, to_spec, properties)

        monkeypatch.setattr(store, "ensure_relationship_batch", interrupt_once)
        updater = GraphUpdater(
            ingestor=store,
            repo_path=repo,
            parsers=parsers,
            queries=queries,
            project_name=_PROJECT,
            skip_embeddings=True,
            state_dir=tmp_path / "state",
            index_engine=parse_index_engine(selection),
        )

        with pytest.raises(KeyboardInterrupt, match="stop replay"):
            updater.run(force=True)

        defines = {
            (edge[1], edge[4])
            for edge in store.keyed_edges
            if edge[2] == str(cs.RelationshipType.DEFINES)
        }
        assert (f"{_PROJECT}.a", f"{_PROJECT}.a.alpha") in defines
        assert (f"{_PROJECT}.b", f"{_PROJECT}.b.beta") in defines

    def test_deeply_nested_typescript_mixin_extends_does_not_hit_recursion_limit(
        self, tmp_path: Path
    ) -> None:
        # Review on #4003: 1,500 nested mixin calls in TypeScript `extends`
        # must walk iteratively without hitting Python's recursion limit and
        # keep depth-first parent order and source sites.
        parsers, queries = load_parsers()
        depth = 1500
        nested = ("M(" * depth) + "Base" + (")" * depth)
        repo = tmp_path / "repo"
        repo.mkdir()
        (repo / "deep.ts").write_text(
            f"class Base {{}}\n"
            f"class First {{}}\n"
            f"class Second {{}}\n"
            f"class Third {{}}\n"
            f"class Deep extends {nested} {{}}\n"
            f"class Multi extends MixA(MixB(First, Second), Third) {{}}\n",
            encoding="utf-8",
        )
        store = _StatefulIngestor()
        updater = GraphUpdater(
            ingestor=store,
            repo_path=repo,
            parsers=parsers,
            queries=queries,
            project_name=_PROJECT,
            skip_embeddings=True,
            state_dir=tmp_path / "state",
        )
        updater.run(force=True)

        inherits = {
            (edge[1], edge[4])
            for edge in store.keyed_edges
            if edge[2] == str(cs.RelationshipType.INHERITS)
        }
        assert (f"{_PROJECT}.deep.Deep", f"{_PROJECT}.deep.Base") in inherits
        assert updater.factory.definition_processor.class_inheritance[
            f"{_PROJECT}.deep.Multi"
        ] == [
            f"{_PROJECT}.deep.First",
            f"{_PROJECT}.deep.Second",
            f"{_PROJECT}.deep.Third",
        ]
