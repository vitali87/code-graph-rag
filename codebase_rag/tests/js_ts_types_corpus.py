"""Sources whose variables the JS/TS call pass types, for the recorded answers
(`js_ts_recorded.py`): a library of classes and the callables that
hand them back (`TYPES_LIBRARY`), and files of nested functions that bind,
write, narrow and read variables of them (`generated_typed_sources`).

The pieces aim at the corners of the rules the engine ports: `var`, `let` and
`const` in blocks, cases and loops, writes that may be skipped, names a
nested function or a class hides, hoisted functions, destructured and caught
names, `instanceof` tests and the arms they decide, annotations, casts,
factories with and without a return type, immediately called functions,
async and generator callables, and names bound through re-exports, default,
namespace and CommonJS imports.
"""

from __future__ import annotations

import random

_TS_LIBRARY = """\
export class Base {
  base(): Base { return this; }
  clone() { return this; }
}
export class Lid extends Base {
  seal(): void {}
  box(): Box { return new Box(); }
}
export class Box extends Base {
  static it: Box;
  lids: Map<string, Lid> = new Map();
  open(): Lid { return new Lid(); }
  lid() { return new Lid(); }
  self() { return this; }
  either(k: number) { if (k) { return new Lid(); } return new Box(); }
  crates(): Crate[] { return []; }
  async later(): Promise<Crate> { return new Crate(); }
  *each(): Generator<Box> { yield this; }
  static create(): Box { return new Box(); }
  static cached() { if (!Box.it) { Box.it = new Box(); } return Box.it; }
  static make() { const made = new Box(); return made; }
}
export class Crate {
  pack(): Box { return new Box(); }
  lid() { let made; made = new Lid(); return made; }
  map() { return (() => { return new Lid(); })(); }
}
export default class Shelf {
  take() { return new Crate(); }
}
export interface Opener { open(): Lid; next(): Opener; }
export type Factory = { make(): Box };
export type Boxes = Box[];
export function makeBox(): Box { return new Box(); }
export function makeCrate() { return new Crate(); }
export const makeLid = () => new Lid();
export const makeLater = async () => { const made = new Crate(); return made; };
export async function loadBox(): Promise<Box> { return new Box(); }
export function* boxes(): Generator<Box> { yield new Box(); }
export function allBoxes(): Box[] { return [new Box()]; }
export function either(k: number) { return k ? new Box() : new Lid(); }
export { Box as Renamed };
"""
_JS_LIBRARY = """\
export class Lid { seal() {} box() { return new Box(); } }
export class Box {
  open() { return new Lid(); }
  lid() { return new Lid(); }
  self() { return this; }
  crates() { return [new Crate()]; }
  async later() { return new Crate(); }
  static create() { return new Box(); }
  static cached() { if (!this.it) { this.it = new Box(); } return this.it; }
  static make() { const made = new Box(); return made; }
}
export class Crate {
  pack() { return new Box(); }
  lid() { let made; made = new Lid(); return made; }
}
export default class Shelf { take() { return new Crate(); } }
export function makeBox() { return new Box(); }
export function makeCrate() { return new Crate(); }
export const makeLid = () => new Lid();
export const makeLater = async () => { const made = new Crate(); return made; };
export async function loadBox() { return new Box(); }
export function* boxes() { yield new Box(); }
export { Box as Renamed };
"""
TYPES_LIBRARY = {
    "lib.ts": _TS_LIBRARY,
    "again.ts": (
        "export * from './lib';\nexport { makeCrate as craft } from './lib';\n"
        "export * as nested from './lib';\nexport { default as Rack } from './lib';\n"
    ),
    "plain.js": _JS_LIBRARY,
    "common.js": (
        "class Lid { seal() {} }\nclass Box { lid() { return new Lid(); } "
        "static create() { return new Box(); } }\n"
        "function Thing() { this.lid = new Lid(); }\n"
        "Thing.prototype.open = function () { return new Lid(); };\n"
        "function makeBox() { return new Box(); }\n"
        "module.exports = { Lid, Box, Thing, makeBox };\n"
    ),
}
_IMPORTS_TS = (
    "import Shelf, { Base, Box, Crate, Lid, makeBox, makeCrate, loadBox } from './lib';",
    "import { Box, Crate, Lid, makeBox, craft, makeLid, boxes, allBoxes } from './again';",
    "import * as ns from './lib';\nimport { Renamed as Box, makeLater } from './lib';",
    "import type { Opener, Factory, Boxes } from './lib';\nimport { Box, Lid } from './lib';",
    "import { nested, Rack } from './again';\nconst { Box, makeBox } = require('./lib');",
    "import ns = require('./lib');\nimport { Box } from './plain';",
)
_IMPORTS_JS = (
    "import Shelf, { Box, Crate, Lid, makeBox, makeCrate, loadBox } from './plain';",
    "import * as ns from './plain';\nimport { Renamed as Box, makeLater, boxes } from './plain';",
    "const { Box, Lid, makeBox, Thing } = require('./common');",
    "const ns = require('./common');\nconst Box = require('./common').Box;",
    "const { Box: Renamed } = require('./common'), Lid = ns.Lid;",
)
_LOCALS = (
    "class Tin { lid() { return new Lid(); } self() { return this; } }",
    "class Tin extends Box { static of() { return new Tin(); } pack() { return this.lid(); } }",
    "class Box { lid() { return new Tin(); } }",
    "function makeTin() { return new Tin(); }",
    "const makeTin = function () { return new Tin(); };",
    "const makeTin = () => { const x = new Tin(); return x; };",
    "function make(k) { if (k) { return new Box(); } return null; }",
    "let shared = new Box();",
    "var shared;\nshared = makeBox();",
    "const shared = { run() { return new Box(); }, lid: () => new Lid() };",
    "export default function () { const x = new Box(); x.lid(); }",
)
_LOCALS_TS = (
    "let shared: Opener;",
    "const shared: Box = makeCrate();",
    "namespace Inner { export class Box { lid(): Lid { return new Lid(); } } }",
    "interface Maker { make(): Box; }",
    "enum Kind { A, B }",
    "abstract class Tin<T> { constructor(private box: Box, public t: T) {} "
    "get(): Box { const { box } = this; return this.box; } }",
    "function makeTin(): Tin;\nfunction makeTin(k?: number) { return new Tin(); }",
)
_NAMES = ("x", "y", "box", "lid", "shared", "Box", "makeBox", "tins")
_CLASSES = ("Box", "Lid", "Crate", "Tin", "ns.Box", "Shelf", "Renamed", "Missing")
_CALLED = (
    "makeBox()",
    "makeCrate()",
    "makeLid()",
    "makeTin()",
    "make(k)",
    "boxes()",
    "allBoxes()",
    "craft()",
    "ns.makeBox()",
    "nested.makeBox()",
    "Box.create()",
    "Box.cached()",
    "Box.make()",
    "Tin.of()",
    "await loadBox()",
    "await makeLater()",
    "(await loadBox()).lid()",
    "unknown()",
    "shared.run()",
    "Object.assign(x, y)",
    "factory()",
    "factory()",
    "new Box().self()",
)
# What a factory variable is given: a function whose class its calls hand
# back, or one that hands back no single class.
_FACTORIES = (
    "() => new Box()",
    "() => { return new Lid(); }",
    "function () { return new Crate(); }",
    "async () => new Lid()",
    "function* () { yield new Box(); }",
    "(() => new Tin())",
    "(k) => k ? new Box() : new Lid()",
    "makeLid",
    "k",
)
_METHODS = ("lid", "open", "self", "clone", "pack", "crates", "later", "either", "box")
_TYPES = (
    "Box",
    "Lid",
    "Crate | null",
    "Box[]",
    "Array<Lid>",
    "Map<string, Box>",
    "Set<Crate>",
    "Promise<Box>",
    "Opener",
    "Boxes",
    "ns.Box",
    "typeof Box",
    "Partial<Box>",
    "Inner.Box",
    "readonly Lid[]",
    "any",
    "string",
    "{ lid: Lid }",
)
_PARAMETERS_JS = ("", "k", "x", "x, box", "{ x, y }", "[x]", "x = new Box()", "...tins")
_PARAMETERS_TS = (
    "k: number",
    "x: Box",
    "x: Box, y?: Lid",
    "{ x, y }: { x: Box; y: Lid }",
    "x: Lid = new Lid()",
    "...tins: Box[]",
    "this: Box, x: Crate[]",
)


class _Writer:
    """One file's functions, written piece by piece from `rng`."""

    def __init__(self, rng: random.Random, typescript: bool, jsx: bool) -> None:
        self.rng = rng
        self.typescript = typescript
        self.jsx = jsx

    def pick[T](self, items: tuple[T, ...]) -> T:
        return items[self.rng.randrange(len(items))]

    def name(self) -> str:
        return self.pick(_NAMES)

    def annotation(self) -> str:
        if not self.typescript or self.rng.random() < 0.6:
            return ""
        return f": {self.pick(_TYPES)}"

    def parameters(self) -> str:
        if self.typescript and self.rng.random() < 0.5:
            return self.pick(_PARAMETERS_TS)
        return self.pick(_PARAMETERS_JS)

    def value(self, depth: int = 0) -> str:
        inner = self.value(depth + 1) if depth < 3 else "x"
        match self.rng.randrange(20):
            case 0 | 1 | 2 | 3:
                return f"new {self.pick(_CLASSES)}()"
            case 4 | 5 | 6 | 7:
                return self.pick(_CALLED)
            case 8 | 9:
                return self.name()
            case 10 | 11:
                return f"{self.name()}.{self.pick(_METHODS)}()"
            case 12:
                return f"({inner})"
            case 13:
                return f"(k ? {inner} : {self.value(3)})"
            case 14:
                return f"({inner} {self.pick(('||', '&&', '??'))} {self.value(3)})"
            case 15:
                return self.pick(
                    (f"[{inner}]", f"new Set([{inner}])", "null", "this", "'text'")
                )
            case 16:
                return f"(({self.pick(('', 'x', 'box'))}) => {{ return {inner}; }})()"
            case 17:
                return f"{self.name()}?.{self.pick(_METHODS)}()"
            case 18:
                return self.pick(
                    (
                        f"() => {inner}",
                        f"function () {{ return {inner}; }}",
                        f"{{ run() {{ return {inner}; }} }}",
                        f"class {{ make() {{ return {inner}; }} }}",
                    )
                )
            case _:
                return self.cast(inner)

    def cast(self, inner: str) -> str:
        if not self.typescript:
            return f"await ({inner})"
        kind = self.pick(_TYPES)
        forms = (f"({inner} as {kind})", f"({inner})!", f"({inner} satisfies {kind})")
        return self.pick(forms if self.jsx else (*forms, f"<{kind}>({inner})"))

    def test(self) -> str:
        name, kind = self.name(), self.pick(_CLASSES)
        return self.pick(
            (
                "k",
                f"{name} instanceof {kind}",
                f"!({name} instanceof {kind})",
                f"k && {name} instanceof {kind}",
                f"!({name} instanceof {kind}) || k",
                f"{name} instanceof {kind} && {name}.lid()",
                f"({name} = {self.value(2)})",
            )
        )

    def block(self, depth: int) -> str:
        count = 1 + self.rng.randrange(3)
        return "{ " + " ".join(self.statement(depth + 1) for _ in range(count)) + " }"

    def body(self, depth: int) -> str:
        return self.block(depth) if self.rng.random() < 0.8 else self.statement(depth)

    def case(self, depth: int) -> str:
        label = self.pick(("case 1:", "case k:", "default:"))
        end = self.pick(("break;", "", "return x;", "{ break; }", "// falls\n"))
        inner = " ".join(
            self.statement(depth + 1) for _ in range(1 + self.rng.randrange(2))
        )
        if self.rng.random() < 0.3:
            inner = "{ " + inner + " }"
        return f"{label} {inner} {end}"

    def declaration(self) -> str:
        keyword = self.pick(("const", "let", "var"))
        name, value = self.name(), self.value()
        match self.rng.randrange(6):
            case 0:
                target = self.pick(
                    (
                        f"{{ {name} }}",
                        f"{{ lid: {name} }}",
                        f"[{name}]",
                        f"{{ {name} = 1 }}",
                    )
                )
                return f"{keyword} {target} = {value};"
            case 1 if keyword != "const":
                return f"{keyword} {name}{self.annotation()};"
            case 2:
                return f"{keyword} {name} = {value}, {self.name()} = {self.value()};"
            case _:
                return f"{keyword} {name}{self.annotation()} = {value};"

    def loop(self, depth: int) -> str:
        head = self.pick(("const ", "let ", "var ", ""))
        name, value = self.name(), self.value()
        return (
            self.pick(
                (
                    f"for ({head}{name} of {value})",
                    f"for ({head}{name} in {value})",
                    f"for ({head}[{name}, k] of {value})",
                    f"for (let i = 0; i < k; {name} = {value})",
                    f"for (let {name} = {value}; k; k--)",
                    f"while ({self.test()})",
                )
            )
            + f" {self.body(depth)}"
        )

    def function(self, depth: int) -> str:
        name, body = self.name(), self.block(depth)
        returns = self.annotation()
        head = self.pick(("", "async "))
        parameters = self.parameters()
        return self.pick(
            (
                f"{head}function {name}({parameters}){returns} {body}",
                f"function* {name}({parameters}) {body}",
                f"const {name} = {head}({parameters}){returns} => {body};",
                f"tins.forEach({head}({parameters}) => {body});",
                f"const {name} = {{ run({parameters}) {body} }};",
                f"class {name} {{ static {{ var x = new Lid(); }} "
                f"{head}run({parameters}){returns} {body} }}",
                f"({head}function ({parameters}) {body})();",
            )
        )

    def factory(self) -> str:
        """A binding of, or a write to, the variable calls of `factory()`
        read, or a function of that name, hoisted in its block."""
        value = self.pick(_FACTORIES)
        return self.pick(
            (
                f"let factory = {value};",
                f"var factory = {value};",
                f"factory = {value};",
                f"factory = {value};",
                f"{self.name()} = factory();",
                f"{self.name()} = factory();",
                f"const {self.name()} = factory();",
                "function factory() { return new Crate(); }",
                "let factory;",
            )
        )

    def statement(self, depth: int) -> str:
        if self.rng.random() < 0.2:
            return self.factory()
        deep = depth > 3
        match self.rng.randrange(6 if deep else 16):
            case 0 | 1:
                return self.declaration()
            case 2 | 3:
                operator = self.pick(("=", "=", "=", "=", "??=", "+="))
                return f"{self.name()} {operator} {self.value()};"
            case 4:
                return f"{self.name()}.{self.pick(_METHODS)}();"
            case 5:
                return self.pick((f"return {self.value()};", "return;", "throw x;"))
            case 6 | 7 | 8:
                text = f"if ({self.test()}) {self.body(depth)}"
                if self.rng.random() < 0.4:
                    text += f" else {self.body(depth)}"
                return text
            case 9:
                cases = " ".join(
                    self.case(depth) for _ in range(1 + self.rng.randrange(3))
                )
                return f"switch (k) {{ {cases} }}"
            case 10 | 11:
                return self.loop(depth)
            case 12:
                caught = self.pick(("(x) ", "({ box }) ", ""))
                return f"try {self.block(depth)} catch {caught}{self.block(depth)}"
            case 13:
                return self.block(depth)
            case _:
                return self.function(depth)


def generated_typed_sources(rng: random.Random, count: int) -> list[tuple[str, str]]:
    """`count` whole files, each `(extension, text)`, that import from
    `TYPES_LIBRARY` and bind, write and read variables in functions."""
    sources: list[tuple[str, str]] = []
    for _ in range(count):
        extension = rng.choice((".ts", ".ts", ".tsx", ".js", ".mjs"))
        typescript = extension in (".ts", ".tsx")
        writer = _Writer(rng, typescript, extension == ".tsx")
        lines = [rng.choice(_IMPORTS_TS if typescript else _IMPORTS_JS)]
        kinds = _LOCALS + _LOCALS_TS if typescript else _LOCALS
        lines += rng.sample(kinds, 1 + rng.randrange(3))
        lines += [writer.statement(2) for _ in range(rng.randrange(3))]
        lines += [writer.function(0) for _ in range(2 + rng.randrange(3))]
        sources.append((extension, "\n".join(lines) + "\n"))
    return sources
