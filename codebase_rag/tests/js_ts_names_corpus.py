"""Sources whose calls name a definition in every way, for the recorded answers
(`js_ts_recorded.py`): a library of modules that export and pass on
the same few names (`NAMES_LIBRARY`), and files of nested functions, classes
and prototypes that call them (`generated_name_sources`).

They are `js_ts_types_corpus.py`'s functions with calls put in: a name a
callback, a block, a parameter and an import each bind; members of `this`,
`super`, `self` and a prototype; of an object literal, a namespace, a default
import and a value of a known class; static and instance members of one name;
chains typed by what each call hands back; and names another package, a guess
by the name alone, or nothing answers.
"""

from __future__ import annotations

import random

from codebase_rag.tests.js_ts_types_corpus import _Writer

_LIBRARY = """\
export class Base {
  up() { return this; }
  both() { return new Lid(); }
  static low() { return new this(); }
  static self() { return this; }
}
export class Lid extends Base {
  seal() { return this.up(); }
  static make() { return new Lid(); }
  static Knob = class { turn() { return new Lid(); } };
}
export class Box extends Lid {
  open() { return new Lid(); }
  both() { return new Box(); }
  far() { return this.lone().up(); }
  static open() { return Box.create(); }
  static create() { return new Box(); }
}
export class StoreProtocol { save() {} open() {} }
export class Store extends StoreProtocol { save() { return new Box(); } }
export const tools = { run() { return pack(); }, tape: () => new Box(), deep: { run() {} } };
export function pack() { return new Box(); }
export const make = () => new Lid();
export default class Shelf extends Box { stack() { return super.open(); } }
"""
NAMES_LIBRARY = {
    "lib.ts": _LIBRARY,
    "plain.js": _LIBRARY,
    "barrel.ts": (
        "export * from './lib';\nexport * as nested from './lib';\n"
        "export { pack as wrap, default as Rack } from './lib';\n"
        "import { make } from './deep/far';\nexport { make };\n"
        "export { default } from './deep/far';\n"
    ),
    "deep/far.ts": (
        "export function make() { return far(); }\n"
        "export default function far() {}\n"
        "export const run = { pack() {} };\n"
    ),
    "deep/near.ts": "export function lone() {}\nexport class Far { alone() {} up() {} }\n",
    "objects.ts": "export default { run() {}, pack: () => {} };\n",
    "common.js": (
        "class Box { open() { return this; } static create() { return new Box(); } }\n"
        "function pack() { return new Box(); }\n"
        "module.exports = { Box, pack, run: function () {}, make() {} };\n"
        "module.exports.wrap = pack;\n"
    ),
    "one.js": "module.exports = function one() {};\nmodule.exports.run = () => {};\n",
    "pass.js": "module.exports = require('./one');\n",
    "whole.ts": "class Whole { static run() {} open() {} }\nexport = Whole;\n",
}
_IMPORTS_TS = (
    "import Shelf, { Box, Lid, pack, make, tools } from './lib';\nimport * as ns from './lib';",
    "import Shelf, { Box, Lid as Knob, wrap, make, nested, tools } from './barrel';",
    "import * as ns from './barrel';\nimport { Box } from './barrel';\nimport run from './deep/far';",
    "import tools from './objects';\nimport { Store, StoreProtocol, Box } from './lib';",
    "import ns = require('./whole');\nimport { pack, Box } from './plain';\nimport './deep/near';",
    "import { pack, run } from 'pkg';\nimport { Lid, Box } from './gone';\nimport tools from '../up';",
    "import type { Box, Lid } from './lib';\nimport { make } from '@/lone';\nexport * from './lib';",
    "import Box from './lib';\nimport * as tools from 'pkg/deep';\nimport { run } from './deep/far';",
)
_IMPORTS_JS = (
    "import Shelf, { Box, Lid, pack, make, tools } from './plain';\nimport * as ns from './plain';",
    "const ns = require('./common');\nconst { Box, pack, make: run } = require('./common');",
    "const run = require('./one');\nconst wrap = require('./pass');\nconst { Lid } = ns;",
    "const pack = require('./common').pack;\nconst Box = require('./common').Box;",
    "const ns = require('./common'), tools = require('pkg');\nexports.pack = pack;",
    "import tools from './objects';\nimport { Box, wrap as make } from './barrel';",
    "module.exports = { run, pack() { return this.run(); } };",
)
_LOCALS = (
    "class Lid { seal() { return new Box(); } static make() { return new this(); } }",
    "class Tin extends Box { up() { return this.seal(); } static of() { return new Tin(); } }",
    "class Tin { open() { return self.seal(); } static seal() {} }\nclass Can extends Tin { seal() {} }",
    "function pack() { return new Box(); }",
    "const run = function pack() { return pack(); };",
    "const run = () => new Lid();",
    "const tools = { run() { return this.pack(); }, pack: () => new Lid() };",
    "const tools = Object.freeze({ run() {}, seal() {} });",
    "let tools = { run() {} };\ntools = { pack() {} };",
    "const wrap = ns.pack;\nconst make = pack;",
    "const shared = new Box();",
    "const shared = pack();",
    "function Old() { this.x = 1; }\nOld.prototype.run = function () { return this.seal(); };\n"
    "Old.prototype.seal = function () { return new Box(); };",
    "function Old() {}\nOld.prototype = { run() { return this.open(); }, open: () => this.run() };",
    "function Old() {}\nOld.prototype = Object.create(Box.prototype);\n"
    "Old.prototype.run = function () { return this.up(); };",
    "(function () { run(); })();",
    "(() => { pack(); })();",
)
_LOCALS_TS = (
    "interface Held { alone(): void; open(): Box; }",
    "abstract class Tin { abstract alone(): Lid; seal(): Box { return this.alone(); } }",
    "namespace inner { export function run() {} export class Box { open() {} } }",
    "function pack(): Box;\nfunction pack(k?: number) { return new Lid(); }",
    "const shared: Lid = make();",
    "enum Kind { A }",
)
_NAMES = ("x", "y", "box", "shared", "tools", "run", "pack", "Box")
_CLASSES = ("Box", "Box", "Lid", "Shelf", "Tin", "Old", "ns.Box", "Store", "nested.Lid")
_BARE = ("run", "pack", "make", "wrap", "far", "step", "x", "gone", "ns", "Box", "Tin")
_MEMBERS = (
    "open",
    "seal",
    "up",
    "both",
    "create",
    "low",
    "self",
    "make",
    "run",
    "pack",
    "save",
    "alone",
    "far",
    "stack",
    "Knob",
    "gone",
)
_HOLDERS = (
    "x",
    "y",
    "box",
    "shared",
    "tools",
    "ns",
    "nested",
    "Box",
    "Lid",
    "Shelf",
    "Tin",
    "Old",
    "this",
    "this",
    "super",
    "self",
    "exports",
    "module",
    "tools.deep",
    "ns.Box",
    "ns.tools",
    "inner",
    "inner.Box",
    "Box.Knob",
    "this.x",
    "x.y",
    "x[0]",
    "Object",
    "k",
)
_ANNOTATIONS = (
    "Box",
    "Lid | null",
    "Shelf",
    "ns.Lid",
    "StoreProtocol",
    "typeof Box",
    "string[]",
    "Map<string, Box>",
    "Held",
    "Outside",
)
_PARAMETERS = (
    "",
    "",
    "k",
    "x",
    "run",
    "{ pack, tools }",
    "x, box",
    "[step]",
    "x = new Box()",
    "...tools",
)


class _NameWriter(_Writer):
    """One file's functions, whose statements also call by every name."""

    def name(self) -> str:
        return self.pick(_NAMES)

    def annotation(self) -> str:
        if not self.typescript or self.rng.random() < 0.4:
            return ""
        return f": {self.pick(_ANNOTATIONS)}"

    def parameters(self) -> str:
        if self.typescript and self.rng.random() < 0.4:
            return f"{self.name()}: {self.pick(_ANNOTATIONS)}"
        return self.pick(_PARAMETERS)

    def value(self, depth: int = 0) -> str:
        match self.rng.randrange(8):
            case 0 | 1:
                return f"new {self.pick(_CLASSES)}()"
            case 2 | 3 | 4:
                return self.call(depth)
            case 5:
                return self.name()
            case _:
                return super().value(depth)

    def holder(self, depth: int) -> str:
        """What a member is called on: a name, a construction, or a call."""
        kind = self.pick(_CLASSES)
        match self.rng.randrange(12):
            case 0 | 1:
                return f"new {kind}()"
            case 2 | 3 | 4 if depth < 3:
                return self.call(depth + 1)
            case 5:
                return f"({self.name()})"
            case 6 if self.typescript:
                return self.pick(
                    (f"({self.name()} as {kind})", f"{self.name()}!", f"pack<{kind}>()")
                )
            case _:
                return self.pick(_HOLDERS)

    def call(self, depth: int = 0) -> str:
        given = self.pick(("", "", "k", "() => this.up()", "x, 1"))
        if self.rng.random() < 0.3:
            return f"{self.pick(_BARE)}({given})"
        joined = self.pick((".", ".", ".", ".", ".", "?."))
        return f"{self.holder(depth)}{joined}{self.pick(_MEMBERS)}({given})"

    def bound(self) -> str:
        """A statement that binds one of the bare names, then calls it."""
        name = self.pick(_BARE[:6])
        start = self.pick(
            (
                f"function {name}() {{ {self.call()}; }}",
                f"const {name} = () => {self.call()};",
                f"let {name} = function own() {{ own(); }};",
                f"const {name} = {{ run() {{ {self.call()}; }}, seal: () => {{}} }};",
                f"var {name} = {self.value(2)};",
                f"class {name} {{ static run() {{ this.make(); }} static make() {{}} }}",
            )
        )
        called = self.pick(
            (f"{name}();", f"{name}.run();", f"{name}(); {name}.seal();")
        )
        return self.pick(
            (
                f"{start} {called}",
                f"{called} {start}",
                f"{{ {start} {called} }} {called}",
                f"k(() => {{ {start} {called} }}); {called}",
                f"k(({name}) => {{ {called} }}); {start}",
                f"if (k) {{ {start} }} else {{ {called} }}",
            )
        )

    def statement(self, depth: int) -> str:
        match self.rng.randrange(10):
            case 0 | 1 | 2 | 3:
                return f"{self.call()};"
            case 4:
                return self.bound()
            case 5:
                return f"const {self.name()} = {self.value()}; {self.call()};"
            case _:
                return super().statement(depth)

    def member(self) -> str:
        """A class of the file whose members call their own and others'."""
        base = self.pick(("", " extends Box", " extends Shelf", " extends ns.Lid"))
        side, other = self.pick(("", "static ")), self.pick(("", "static "))
        parts = (
            f"{side}x = {self.value(2)};",
            f"{side}run({self.parameters()}) {{ this.{self.pick(_MEMBERS)}(); "
            f"{self.statement(3)} super.{self.pick(_MEMBERS)}(); }}",
            f"{other}{self.pick(_MEMBERS[:8])}() {{ return () => {{ "
            f"this.{self.pick(_MEMBERS[:8])}().{self.pick(_MEMBERS)}(); "
            f"{self.statement(3)} }}; }}",
            f"static {{ this.{self.pick(_MEMBERS)}(); }}",
        )
        kept = [part for part in parts if self.rng.random() < 0.8]
        return f"class {self.pick(('Tin', 'Can', 'Old'))}{base} {{ {' '.join(kept)} }}"


def generated_name_sources(rng: random.Random, count: int) -> list[tuple[str, str]]:
    """`count` whole files, each `(extension, text)`, that import from
    `NAMES_LIBRARY` and call by name in functions."""
    sources: list[tuple[str, str]] = []
    for _ in range(count):
        extension = rng.choice((".ts", ".ts", ".tsx", ".js", ".mjs"))
        typescript = extension in (".ts", ".tsx")
        writer = _NameWriter(rng, typescript, extension == ".tsx")
        lines = [rng.choice(_IMPORTS_TS if typescript else _IMPORTS_JS)]
        kinds = _LOCALS + _LOCALS_TS if typescript else _LOCALS
        lines += rng.sample(kinds, 1 + rng.randrange(4))
        lines += [writer.statement(2) for _ in range(rng.randrange(3))]
        lines += [writer.member() for _ in range(rng.randrange(3))]
        lines += [writer.function(0) for _ in range(2 + rng.randrange(3))]
        sources.append((extension, "\n".join(lines) + "\n"))
    return sources
