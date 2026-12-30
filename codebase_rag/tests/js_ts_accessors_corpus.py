"""Sources whose member accesses run getters and setters, for the recorded
answers (`js_ts_recorded.py`): a library of classes with accessors and the
callables that hand their instances back (`ACCESSORS_LIBRARY`), and files of
nested functions that read and write members of what their variables hold
(`generated_accessor_sources`).

They are `js_ts_types_corpus.py`'s functions with accesses put in: a name held
by a getter, a setter, both, a method and a field; instance and static sides
of one name; accessors inherited, overridden on one side and reached by
`super`; reads, writes, both at once and writes through patterns, casts and
loops; receivers that are parameters, captured variables, copies, elements a
loop walks and casts; and the classes, type parameters and functions that
hide a name.
"""

from __future__ import annotations

import random

from codebase_rag.tests.js_ts_types_corpus import _Writer

_TS_LIBRARY = """\
export abstract class Base {
  private held = 1;
  get size(): number { return this.held; }
  set size(next: number) { this.held = next; }
  get first(): Lid { return new Lid(); }
  static get size(): number { return 0; }
  static set last(next: Lid) {}
}
export class Lid {
  get size() { return 2; }
  set last(next: number) {}
  first() { return this.size; }
  seal(): void {}
}
export class Box extends Base {
  static it: Box;
  get last(): Lid { return new Lid(); }
  set size(next: number) { super.size = next; }
  static get first(): Box { return Box.it; }
  open(): Lid { return new Lid(); }
  lid() { return new Lid(); }
  self() { return this; }
  crates(): Crate[] { return []; }
  static create(): Box { return new Box(); }
  static all(): Box[] { return []; }
  static lids = () => [new Lid(), new Lid()];
}
export class Crate extends Box {
  size = 3;
  get last(): Lid { return super.last; }
  pack(): Box { return new Box(); }
}
export default class Shelf extends Crate {
  get first(): Lid { return super.first; }
  static get size() { return super.size; }
}
export function makeBox(): Box { return new Box(); }
export function makeCrate() { return new Crate(); }
export function allBoxes(): Box[] { return [new Box()]; }
export const allLids = () => [new Lid()];
export async function loadBox(): Promise<Box> { return new Box(); }
export { Box as Renamed };
"""
_JS_LIBRARY = """\
class Base {
  get size() { return 1; }
  set size(next) {}
  static get first() { return new Lid(); }
}
export class Lid {
  get size() { return 2; }
  set last(next) {}
  first() { return this.size; }
}
export class Box extends Base {
  get last() { return new Lid(); }
  static get size() { return 0; }
  static set size(next) {}
  lid() { return new Lid(); }
  self() { return this; }
  crates() { return [new Crate()]; }
  static create() { return new Box(); }
}
export class Crate extends Box {
  get first() { return super.last; }
  set last(next) { super.size = next; }
}
export default class Shelf extends Lid { get last() { return super.size; } }
export function makeBox() { return new Box(); }
export function makeCrate() { return new Crate(); }
export const allLids = () => [new Lid()];
export async function loadBox() { return new Box(); }
export { Box as Renamed };
"""
ACCESSORS_LIBRARY = {
    "lib.ts": _TS_LIBRARY,
    "again.ts": "export * from './lib';\nexport { default as Rack } from './lib';\n",
    "plain.js": _JS_LIBRARY,
}
_IMPORTS_TS = (
    "import Shelf, { Base, Box, Crate, Lid, makeBox, allBoxes, loadBox } from './lib';",
    "import { Box, Crate, Lid, Rack as Shelf, makeBox, makeCrate, allLids } from './again';",
    "import * as ns from './lib';\nimport { Renamed as Box, Lid, allBoxes } from './lib';",
    "import type { Crate } from './lib';\nimport { Box, Lid } from './plain';",
)
_IMPORTS_JS = (
    "import Shelf, { Box, Crate, Lid, makeBox, makeCrate, loadBox } from './plain';",
    "import * as ns from './plain';\nimport { Renamed as Box, Lid, allLids } from './plain';",
)
# What the file holds beside its functions; each may hide an import.
_LOCALS = (
    "class Tin { get size() { return 1; } set last(k) {} lid() { return this.size; } }",
    "class Tin extends Box { get size() { return super.size; } "
    "static of() { return new Tin(); } static get last() { return this.size; } }",
    "class Box { get last() { return 1; } get size() { return this.last; } }",
    "class Pile { held = new Box(); top = () => this.first.size; "
    "get first() { return this.held; } static size = Box.first; "
    "static { Pile.size = new Lid().size; } "
    "run(x, k) { const y = x; return function () { return this.size + y.size; }; } }",
    "const Tin = class { get size() { return 1; } };",
    "function tins() { return [new Tin()]; }",
    "const tins = () => [new Tin(), new Tin()];",
    "const shared = new Box();",
    "let shared = new Lid();\nshared = makeBox();",
    "var x = new Box(), lid = new Lid();",
    "const shared = { get size() { return 1; }, run() { return this.size; } };",
    "for (const box of [new Lid()]) { box.size; }",
)
_LOCALS_TS = (
    "const shared: Box = makeCrate();",
    "let lid: Lid | null = null;",
    "abstract class Tin<T> { constructor(private box: Box, public t: T) {} "
    "get size(): number { return this.box.size; } abstract get last(): Lid; }",
    "namespace Inner { export class Box { get size(): number { return 1; } } "
    "export function run(x: Box) { return x.size; } }",
    "class Tin { get size(): number; get size() { return 1; } }",
    "function tins<Box>(x: Box, y: Lid): Box[] { return [y.size, x.size]; }",
)
_NAMES = ("x", "y", "box", "lid", "shared", "Box", "tins", "y")
_CLASSES = ("Box", "Lid", "Crate", "Tin", "ns.Box", "Shelf", "Box", "Lid")
_CALLED = (
    "makeBox()",
    "makeCrate()",
    "tins()",
    "allBoxes()",
    "allLids()",
    "Box.all()",
    "Box.lids()",
    "Box.create()",
    "Tin.of()",
    "ns.allBoxes()",
    "await loadBox()",
    "x.crates()",
)
_MEMBERS = ("size", "size", "last", "first", "lid", "held", "'size'")
_TYPES = (
    "Box",
    "Box",
    "Lid",
    "Crate | null",
    "Box[]",
    "Array<Lid>",
    "Promise<Box>",
    "ns.Box",
    "typeof Box",
    "Inner.Box",
    "any",
    "T",
    "{ size: Lid }",
)
_PARAMETERS_JS = ("", "k", "x", "x, box", "{ x, y }", "[x]", "x = new Box()", "...tins")
_PARAMETERS_TS = (
    "x: Box",
    "x: Box, y?: Lid",
    "x: Box, y?: Lid",
    "{ x, y }: { x: Box; y: Lid }",
    "x: Lid = new Lid()",
    "tins: Box[]",
    "this: Box, x: Crate, k = x.size",
)


class _AccessorWriter(_Writer):
    """One file's functions, whose statements also read and write members."""

    def name(self) -> str:
        return self.pick(_NAMES)

    def annotation(self) -> str:
        if not self.typescript or self.rng.random() < 0.6:
            return ""
        return f": {self.pick(_TYPES)}"

    def parameters(self) -> str:
        if self.typescript and self.rng.random() < 0.7:
            return self.pick(_PARAMETERS_TS)
        return self.pick(_PARAMETERS_JS)

    def value(self, depth: int = 0) -> str:
        match self.rng.randrange(10):
            case 0 | 1 | 2:
                return f"new {self.pick(_CLASSES)}()"
            case 3:
                return self.pick(_CALLED)
            case 4 | 5:
                return self.name()
            case 6 | 7:
                return self.access()
            case _:
                return super().value(depth)

    def known(self) -> str:
        """A variable of a known class, in what holds its accesses."""
        name, value = self.name(), f"new {self.pick(_CLASSES)}()"
        start = self.pick(
            (
                f"const {name} = {value};",
                f"let {name} = {value};",
                f"var {name} = {value};",
                f"let {name}; {name} = {value};",
                f"const {name} = {value}, {self.name()} = {name};",
                f"{name} = {value};",
            )
        )
        if self.typescript and self.rng.random() < 0.3:
            start = f"let {name}: {self.pick(_CLASSES)} = {self.pick(_CALLED)};"
        read = f"{name}.{self.pick(_MEMBERS[:4])};"
        return self.pick(
            (
                f"{start} {read}",
                f"{start} {self.statement(4)} {read}",
                f"{start} {self.use()} {read}",
                f"{start} {{ {self.statement(4)} {read} }} {read}",
                f"{start} tins.map(({self.parameters()}) => {{ {read} }}); {self.write()}",
                f"{read} {start} {self.pick(_CALLED)}; {self.statement(4)} {read}",
                f"{start} if (k) {{ {self.write()} {read} }} else {read} {read}",
            )
        )

    def block(self, depth: int) -> str:
        text = super().block(depth)
        if self.rng.random() < 0.4:
            return f"{{ {self.known()} {text[1:]}"
        return text

    def receiver(self) -> str:
        name, kind = self.name(), self.pick(_CLASSES)
        forms = (
            name,
            name,
            name,
            name,
            kind,
            f"({name})",
            "this",
            f"{name}.{self.pick(('first', 'last'))}",
            f"new {kind}()",
            f"{name}[0]",
        )
        if not self.typescript:
            return self.pick(forms)
        typed = (
            f"({name} as {self.pick(_TYPES)})",
            f"{name}!",
            f"({name} satisfies {kind})",
        )
        return self.pick((*forms, *typed))

    def access(self) -> str:
        receiver, member = self.receiver(), self.pick(_MEMBERS)
        if member.startswith("'"):
            return f"{receiver}[{member}]"
        return f"{receiver}{self.pick(('.', '.', '.', '?.'))}{member}"

    def target(self) -> str:
        return f"{self.receiver()}.{self.pick(_MEMBERS[:-1])}"

    def write(self) -> str:
        """A statement that writes a member, or reads and writes it."""
        target, value = self.target(), self.value(2)
        forms = (
            f"{target} = {value};",
            f"{target} = {value};",
            f"{target} {self.pick(('+=', '??=', '||='))} {value};",
            f"{target}{self.pick(('++', '--'))};",
            f"++{target};",
            f"[{target}, {self.name()}] = {value};",
            f"({{ size: {target}, last: {self.target()} = {self.access()} }} = {value});",
            f"[...{target}] = {value};",
            f"{target}.size = {value};",
            f"delete {target};",
            f"for ({target} of {value}) {{ {self.access()}; }}",
        )
        if not self.typescript:
            return self.pick(forms)
        return self.pick(
            (*forms, f"({target} as {self.pick(_TYPES)}) = {value};", f"{target}!++;")
        )

    def use(self) -> str:
        """A statement that reads members."""
        return self.pick(
            (
                f"{self.access()};",
                f"if ({self.access()}) {{ {self.access()}; }}",
                f"k({self.access()}, {self.access()});",
                f"return {self.access()} + {self.access()};",
                f"k && ({self.name()} = {self.value(2)}); {self.access()};",
                f"k ? {self.access()} : {self.access()};",
                f"tins.map(({self.parameters()}) => {self.access()});",
                f"tins.map(function ({self.parameters()}) {{ {self.access()}; }});",
                f"for (const {self.name()} of {self.walked()}) {{ {self.access()}; }}",
                f"for (var {self.name()} of {self.walked()}) {self.access()};",
                f"for (let {self.name()} = {self.value(2)}; k; {self.access()}) "
                f"{{ {self.access()}; }}",
                f"do {{ {self.access()}; {self.name()} = {self.value(2)}; }} "
                f"while ({self.access()});",
            )
        )

    def walked(self) -> str:
        kind = self.pick(_CLASSES)
        return self.pick(
            (
                f"[new {kind}(), new {kind}()]",
                f"[new {kind}(), {self.value(2)}]",
                self.pick(_CALLED),
                self.pick(_CALLED),
                "tins",
            )
        )

    def statement(self, depth: int) -> str:
        match self.rng.randrange(8):
            case 0 | 1 | 2:
                return self.use()
            case 3:
                return self.write()
            case _:
                return super().statement(depth)

    def member(self) -> str:
        """A class of the file whose members read their own and others'."""
        base = self.pick(("", " extends Box", " extends Lid", " extends Shelf"))
        own = self.pick(
            ("", "get size() { return 1; }", "static get last() { return 1; }")
        )
        parts = [
            own,
            f"{self.pick(('', 'static '))}held = {self.value(2)};",
            f"{self.pick(('', 'static ', 'get ', 'async '))}"
            f"{self.pick(('run', 'size', 'first'))}() "
            f"{{ {self.use()} {self.pick(('this', 'super'))}.{self.pick(_MEMBERS[:4])}; "
            f"{self.statement(3)} }}",
            f"run2({self.parameters()}) {{ return () => {{ this.size; {self.use()} }}; }}",
        ]
        return f"class {self.pick(('Pack', 'Tin'))}{base} {{ {' '.join(parts)} }}"


def generated_accessor_sources(rng: random.Random, count: int) -> list[tuple[str, str]]:
    """`count` whole files, each `(extension, text)`, that import from
    `ACCESSORS_LIBRARY` and read and write members in functions."""
    sources: list[tuple[str, str]] = []
    for _ in range(count):
        extension = rng.choice((".ts", ".ts", ".tsx", ".js", ".mjs"))
        typescript = extension in (".ts", ".tsx")
        writer = _AccessorWriter(rng, typescript, extension == ".tsx")
        lines = [rng.choice(_IMPORTS_TS if typescript else _IMPORTS_JS)]
        kinds = _LOCALS + _LOCALS_TS if typescript else _LOCALS
        lines += rng.sample(kinds, 1 + rng.randrange(3))
        lines += [writer.statement(2) for _ in range(rng.randrange(3))]
        lines += [writer.member() for _ in range(rng.randrange(2))]
        lines += [writer.function(0) for _ in range(2 + rng.randrange(3))]
        sources.append((extension, "\n".join(lines) + "\n"))
    return sources
