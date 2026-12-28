"""The JS/TS engine's corpus: every JS/TS source the JS/TS tests write
(`written_snippets`), and sources built from the pieces each definition's
name and node properties are read from (`generated_definition_sources`).

`test_js_ts_engine_definition_props.py` writes these sources to files and
holds what the Rust engine extracts from each (docs/reports/PHASE4_JSTS.md,
step 4a) to what Python's pass 2 writes for it. The pieces aim at the
corners of the rules the engine ports: JSDoc and the comments that are not
JSDoc, the `export` forms and the CommonJS ones that decide `is_exported`,
modifiers the highlights query reads, decorators above a member, every
parameter shape, annotations, overloads, the names an arrow or a class
expression takes from what it is bound to, members and the functions nested
in them, namespaces, a type and a value of one name, and names declared
twice. Each generated source is a whole file, TypeScript or JavaScript by
its pieces.
"""

from __future__ import annotations

import ast
import random
import re
from functools import cache
from pathlib import Path

TESTS = Path(__file__).parent
# The test files named for JS/TS, by the extension their sources are
# written under: TSX first, as its names start like TypeScript's.
SNIPPET_FILES = (
    (re.compile(r"test_tsx"), ".tsx"),
    (re.compile(r"test_(ts|typescript)"), ".ts"),
    (re.compile(r"test_jsx"), ".jsx"),
    (re.compile(r"test_(js|javascript)"), ".js"),
)
# What a string literal of a JS/TS test holds when it is a source: more than
# one line, and a word only code spells.
SNIPPET_MARKERS = (
    "function",
    "=>",
    "class ",
    "export ",
    "import ",
    "const ",
    "let ",
    "var ",
    "interface ",
    "module.exports",
    "require(",
    "namespace ",
    "enum ",
    "type ",
)

NAMES = ("run", "helper", "Box", "make", "été", "_x", "$y", "default")
TYPES = ("number", "string", "Box", "Promise<void>", "T[]", "{ a: number }", "A | B")
DOCS = (
    "",
    "/** Does it. */\n",
    "/**\n * Spans\n * two lines.\n */\n",
    "/*! Bang doc. */\n",
    "// a line comment\n",
    "/* a plain block */\n",
    "/** detached */\n\n",
    "/***/\n",
    "/** @deprecated */\n",
    "/**\n */\n",
)
PARAMETERS_TS = (
    "",
    "a",
    "a: number",
    "a?: string",
    "a = 1",
    "a: number = 1",
    "...rest: number[]",
    "{ a, b }: { a: number; b: string }",
    "[x, y]",
    "this: Window, a: number",
    "a, /* note */ b",
    "public a: number",
    "readonly b?: string",
)
PARAMETERS_JS = (
    "",
    "a",
    "a = 1",
    "...rest",
    "{ a, b }",
    "[x, y] = []",
    "a, b",
    "a /* c */, b",
)
RETURNS = ("", ": void", ": number", ": Promise<Box>", ":  string ")


@cache
def written_snippets() -> tuple[tuple[str, str], ...]:
    """Every JS/TS source the JS/TS tests write, as their string literals
    hold them, each `(extension, text)` by the test file's name."""
    found: dict[tuple[str, str], None] = {}
    for path in sorted(TESTS.glob("test_*.py")):
        extension = next(
            (ext for pattern, ext in SNIPPET_FILES if pattern.match(path.name)), None
        )
        if extension is None:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and "\n" in node.value
                and any(marker in node.value for marker in SNIPPET_MARKERS)
            ):
                found.setdefault((extension, node.value), None)
    return tuple(found)


def _pick[T](rng: random.Random, items: tuple[T, ...]) -> T:
    return items[rng.randrange(len(items))]


def _params(rng: random.Random, typescript: bool) -> str:
    return _pick(rng, PARAMETERS_TS if typescript else PARAMETERS_JS)


def _returns(rng: random.Random, typescript: bool) -> str:
    return _pick(rng, RETURNS) if typescript else ""


def _body(rng: random.Random, typescript: bool, depth: int) -> str:
    inner = ""
    if depth < 2 and rng.random() < 0.4:
        inner = _nested(rng, typescript, depth + 1)
    return (
        "{ "
        + inner
        + _pick(rng, ("return 1;", "", "x(); y = 2;", "if (a) { b(); }"))
        + " }"
    )


def _nested(rng: random.Random, typescript: bool, depth: int) -> str:
    name = _pick(rng, NAMES)
    match rng.randrange(5):
        case 0:
            return f"function {name}() {_body(rng, typescript, depth)} "
        case 1:
            return f"const {name} = () => {_body(rng, typescript, depth)}; "
        case 2:
            return f"class {name.capitalize()}In {{ m() {_body(rng, typescript, depth)} }} "
        case 3:
            return f"const o = {{ {name}() {{}}, k: function () {{}} }}; "
        case _:
            return f"setTimeout(function {name}() {{}}); "


def _function(rng: random.Random, typescript: bool) -> str:
    name = _pick(rng, NAMES)
    params = _params(rng, typescript)
    returns = _returns(rng, typescript)
    body = _body(rng, typescript, 0)
    lead = _pick(rng, ("", "export ", "export default ", "async ", "export async "))
    match rng.randrange(9):
        case 0:
            return f"{lead}function {name}({params}){returns} {body}"
        case 1:
            return f"{lead}function* {name}({params}) {body}"
        case 2:
            keyword = _pick(rng, ("const", "let", "var"))
            exported = _pick(rng, ("", "export "))
            return f"{exported}{keyword} {name} = ({params}){returns} => {body};"
        case 3:
            return (
                f"const {name} = async function {_pick(rng, NAMES)}({params}) {body};"
            )
        case 4:
            return f"const {name} = function* () {body};"
        case 5:
            cast = " as Fn" if typescript else ""
            return f"export const {name} = (({params}) => 1){cast};"
        case 6:
            return f"module.exports.{name} = function {name}({params}) {body};"
        case 7:
            return f"module.exports = function {name}({params}) {body};"
        case _:
            return f"exports.{name} = ({params}) => {body};"


def _member(rng: random.Random, typescript: bool) -> str:
    name = _pick(rng, NAMES)
    params = _params(rng, typescript)
    returns = _returns(rng, typescript)
    body = _body(rng, typescript, 1)
    doc = _pick(rng, DOCS)
    decorator = _pick(rng, ("", "@dec ", "@dec()\n  ")) if typescript else ""
    access = _pick(rng, ("", "private ", "protected ", "public ")) if typescript else ""
    static = _pick(rng, ("", "static "))
    match rng.randrange(7):
        case 0:
            return f"  {doc}{decorator}{access}{static}{name}({params}){returns} {body}"
        case 1:
            return f"  {doc}{access}{static}get {name}(){returns} {{ return 1; }}"
        case 2:
            return f"  {doc}{static}set {name}(v) {{}}"
        case 3:
            return f"  {doc}{access}{name} = ({params}) => {body};"
        case 4:
            return f"  #{name}() {{}}"
        case 5:
            return f"  {doc}async *{name}() {{}}"
        case _:
            return f"  {doc}{access}{static}async {name}({params}) {body}"


def _class(rng: random.Random, typescript: bool) -> str:
    name = _pick(rng, NAMES).capitalize()
    members = "\n".join(_member(rng, typescript) for _ in range(rng.randrange(4)))
    decorator = _pick(rng, ("", "@dec\n", "@dec() ")) if typescript else ""
    lead = _pick(rng, ("", "export ", "export default "))
    heritage = _pick(rng, ("", " extends Base", " implements I" if typescript else ""))
    match rng.randrange(4):
        case 0:
            return f"{decorator}{lead}class {name}{heritage} {{\n{members}\n}}"
        case 1:
            return f"const {name} = class {{\n{members}\n}};"
        case 2:
            return f"const {name} = class Inner{name} {{\n{members}\n}};"
        case _:
            abstract = "abstract " if typescript else ""
            extra = (
                "\n  abstract am(): void;\n  abstract am(a: number): void;"
                if typescript
                else ""
            )
            return f"{lead}{abstract}class {name} {{{extra}\n{members}\n}}"


def _typescript_only(rng: random.Random) -> str:
    name = _pick(rng, NAMES).capitalize()
    lead = _pick(rng, ("", "export ", "declare "))
    match rng.randrange(7):
        case 0:
            return (
                f"{lead}interface {name} {{\n  m(a: number): void;\n"
                f"  m(a: string): void;\n  p: string;\n  q?(): {_pick(rng, TYPES)};\n}}"
            )
        case 1:
            return f"{lead}enum {name} {{ A, B = 2 }}"
        case 2:
            return f"{lead}type {name} = {_pick(rng, TYPES)};"
        case 3:
            inner = _function(rng, True)
            return f"{lead}namespace {name} {{\n  {inner}\n  export class C {{ k() {{}} }}\n}}"
        case 4:
            return (
                f"function {name}(a: string): void;\nfunction {name}(a: number): void;\n"
                f"function {name}(a: any) {{}}"
            )
        case 5:
            return f"interface {name} {{ x: number }}\nconst {name} = 1;\nfunction {name}() {{}}"
        case _:
            return f'declare module "{name.lower()}" {{ function f(): void; }}'


def _declaration(rng: random.Random, typescript: bool) -> str:
    doc = _pick(rng, DOCS)
    match rng.randrange(5 if typescript else 3):
        case 0 | 3:
            return doc + _function(rng, typescript)
        case 1:
            return doc + _class(rng, typescript)
        case 2:
            return doc + _pick(
                rng,
                (
                    "const o = { a() {}, b: () => 1 };",
                    "export default { run() {} };",
                    "let p = { q() {} }; p = {};",
                ),
            )
        case _:
            return doc + _typescript_only(rng)


# What pass 2's module extras register, and what they record beside it.
MODULE_EXTRAS = (
    "function Base() {}\nfunction Child() {}\n"
    "Child.prototype = Object.create(Base.prototype);\n"
    "Child.prototype.run = function () {};",
    "Foo.prototype.go = function* go() {};\nFoo.prototype.arrow = () => 1;",
    "module.exports = (function () { return 1; })();",
    "module.exports = function () {}();",
    "module.exports = () => {};",
    "obj.handler = () => 1;\nthis.x.y = function () {};\na.b.c = function named() {};",
    "const api = { get: () => 1, put: async () => 2, del: function () {} };",
    "export default function () {}",
    "export default () => 1;",
    "export default helper;\nfunction helper() {}",
    "export { helper as default };\nfunction helper() {}",
    "export default (class {});",
    "exports.a = exports.b = function () {};",
    "module.exports.x = () => {};\nexports.y = function y() {};",
    "if (x) { exports.z = function z() {}; }",
    "(function () { this.z = () => 1; })();\n(() => {})();",
    "setTimeout(() => {}, 1);\n[1].map(function (v) { return v; });",
    "const o = { nested: { deep() {}, arrow: () => 1 } };",
    "const kept = function given() { function under() {} };",
    "Foo.prototype = { go: function given() {}, stop() {} };\nfunction Foo() {}",
    "function Kid() {}\nfunction Old() {}\nrequire('util').inherits(Kid, Old);",
    "class Whole {}\nmodule.exports = exports = Whole;",
)
# Each import form `_parse_js_ts_imports` reads, and some it does not.
IMPORT_FORMS = (
    "import a from './a';",
    "import * as ns from './b';",
    "import { x, y as z } from './c';",
    "import './side';",
    "import {} from './empty';",
    "import d, { e } from 'pkg';",
    "import d2, * as all from '@scope/pkg/sub';",
    "import p from 'node:path';",
    "import q from 'ext:alias/x.ts';",
    "import type { T } from './types';",
    "import j from './data.json';",
    "import r from '../up';",
    "import s from './dir/index.js';",
    "const fs = require('fs');",
    "const { readFile, writeFile: wf, other = 1 } = require('fs');",
    "let { a: { b } } = require('./nested');",
    "var h = require('./h.js'), k = require(\"./k\");",
    "const u = require('./u').v;",
    "require('./setup');",
    "await import('./lazy');",
    "void import('./v');",
    "const later = () => import('./later');",
    "export * from './all';",
    "export * as math from './math';",
    "export { p1, q1 as r1 } from './pq';",
    "export { default as Dflt } from './d';",
    "const { pad } = ns;",
    "function inner() { const z = require('./inner'); require('./inner2'); }",
    "const { m1, m2: n2 } = require('./destructured');",
    "import { Base, I } from './base';",
    "const { Base } = require('./base');",
    "const req = createRequire(import.meta.url);\nreq('./made');",
)


def generated_definition_sources(
    rng: random.Random, count: int
) -> list[tuple[str, str]]:
    """`count` whole sources, each `(extension, text)`, of a few declarations
    each, some repeated so a name is declared twice."""
    sources: list[tuple[str, str]] = []
    for _ in range(count):
        extension = _pick(rng, (".ts", ".tsx", ".js", ".jsx"))
        typescript = extension in (".ts", ".tsx")
        declarations = [
            _declaration(rng, typescript) for _ in range(1 + rng.randrange(4))
        ]
        if rng.random() < 0.3:
            declarations.append(declarations[0])
        if rng.random() < 0.5:
            declarations.append(_pick(rng, MODULE_EXTRAS))
        if rng.random() < 0.5:
            forms = [_pick(rng, IMPORT_FORMS) for _ in range(1 + rng.randrange(4))]
            declarations.insert(0, "\n".join(forms))
        head = _pick(rng, DOCS) if rng.random() < 0.3 else ""
        tail = _pick(
            rng,
            (
                "",
                "\nmodule.exports = { run };",
                "\nexport { helper };",
                "\nimport x from './x';",
            ),
        )
        newline = "\r\n" if rng.random() < 0.1 else "\n"
        text = head + "\n".join(declarations) + tail + "\n"
        sources.append((extension, text.replace("\n", newline)))
    return sources
