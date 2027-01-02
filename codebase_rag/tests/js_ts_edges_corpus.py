"""JS/TS files whose calls write edges in every way the recorded answers
(`js_ts_recorded.py`) hold: through a generic's method, an
element of an array, a function a factory built, a module loaded where it is
called, a key that is a Symbol, a function written where it is called, a
member a subclass overrides or a prototype holds under two names.

`EDGES_LIBRARY` is what the files import; `generated_edge_sources` writes
files whose statements hold those calls under shadowed, rewritten and
conditional names, from a seed.
"""

from __future__ import annotations

import random
from collections.abc import Sequence

EDGES_LIBRARY = {
    "kit.ts": """\
export class Widget {
  render() { return this.drop(); }
  drop() {}
  static make() { return new Widget(); }
  static drop() {}
}
export class Gadget extends Widget {
  constructor(size?: number) { super(); }
  render() { return super.render(); }
}
export class Box<T> {
  held: T[] = [];
  get(): T { return this.held[0]; }
  all(): T[] { return this.held; }
  name(): string { return ""; }
  pick(): T;
  pick(at: number): string;
  pick(at?: number): any {}
  own<T>(): T { return null as any; }
}
export class Pair<A, B> { left(): A { return null as any; } right(): B { return null as any; } }
export class WidgetBox extends Box<Widget> { render() { return this.get().render(); } }
export class Crate<T> extends Box<T> { get(): T { return super.get(); } }
export interface Shown { render(): void; hide(): void; }
export class Page implements Shown { render() { this.hide(); } hide() {} }
export interface Many { render(): void; }
export class One implements Many { render() {} }
export class Two implements Many { render() {} }
export abstract class Shape { abstract area(): number; draw() { return this.area(); } }
export class Square extends Shape { area() { return 1; } }
export class Round extends Shape { area() { return 2; } draw() { return super.draw(); } static area() {} }
export function widget() { return new Widget(); }
""",
    "mk.js": """\
export function build() { function inner() {} return inner; }
export const boxed = () => { const run = function () {}; if (boxed) return run; return (run); };
export function two() { function a() {} function b() {} if (two) return a; return b; }
export function later() { let made = () => 1; return made; }
export const run = build();
export const step = boxed();
const local = two();
export { local as either };
export default build;
""",
    "far.ts": """\
export function render() {}
export function run() {}
export class Chart { constructor(at?: number) {} draw() {} static make() { return new Chart(); } }
export { run as go } from "./mk";
export default function main() {}
""",
    "index.ts": 'export * from "./far";\nexport * as far from "./far";\n',
    "keys.js": """\
const kBox = Symbol("box"), kMany = Symbol.for("many"), kBare = Symbol();
class Heads { set() {} get() {} }
class Tails { set() {} drop() {} }
function Old() { function helper() {} }
Old.prototype.set = function set() {};
Old.prototype.get = function () { return this.set(); };
const held = { [kBox]: new Heads(), [kMany]: new Tails(), other: 1 };
held[kMany] = new Heads();
module.exports = { kBox, kMany, kBare, Heads, Tails, Old };
""",
}
_IMPORTS = (
    'import { Widget, Gadget, Box, Pair, WidgetBox, widget } from "./kit";',
    'import { Shown, Many, Shape, Square, Crate, Box, Widget } from "./kit";',
    'import build, { run, step, boxed, either } from "./mk";',
    'import { build as made, later, two } from "./mk";\nimport { run } from "./index";',
    'import * as kit from "./kit";\nimport { kBox, kMany, kBare } from "./keys";',
    'const { kBox, kMany, Heads, Old } = require("./keys");\nconst run = require("./mk");',
)
_NAMES = ("a", "b", "run", "item", "Widget", "render")
_CLASSES = ("Widget", "Gadget", "Box", "Square", "Old", "Page", "kit.Widget", "Tin")
_TYPES = (
    "Box<Widget>",
    "Box<Gadget>",
    "Crate<Widget>",
    "Pair<Widget, Gadget>",
    "Pair<string, Widget>",
    "WidgetBox",
    "kit.Box<Widget>",
    "Tub<Gadget>",
    "Widget[]",
    "Array<Gadget>",
    "ReadonlyArray<Shown>",
    "Gadget[][]",
    "Shown",
    "Many",
    "Shape",
    "Widget",
    "T",
    "T[]",
)
_MEMBERS = ("render", "drop", "get", "set", "area", "draw", "hide", "run", "gone")
_RESULTS = (
    "get()",
    "left()",
    "right()",
    "all()",
    "pick(1)",
    "own()",
    "name()",
    "get(a)",
)
_KEYS = ("kBox", "kMany", "kBare", "kOwn", "i", '"box"')
_MODULES = ('"./far"', '"./index"', '"./mk"', '"./kit"', '"far"', '"./gone"', "where")
_EXPORTS = ("run", "go", "render", "Chart", "default", "main", "far", "Widget", "gone")
_DECLARED = (
    "class Tin extends Widget { render() { this.drop(); } static drop() { this.make(); } }",
    "class Tin { constructor() { this.run(); } run() {} set() {} }",
    "class Tin extends Tin2 { run() {} }\nclass Tin2 { go() { this.run(); } run() {} }",
    "if (where) { class Tin { constructor() {} run() {} } } else { class Tin { constructor(a) {} run() {} } }",
    "function Old() {}\nOld.prototype.run = function run() { this.set(); };\n"
    "Old.prototype.set = function put() {};",
    "function run() { function inner() {} return inner; }\nconst step2 = run();\nstep2();",
    "const kOwn = Symbol();\nconst keyed = { [kOwn]: new Widget(), [kBox]: new Tin() };",
    "const item = { run() {}, render: () => item.run() };",
    "const [a, b] = [1, 2];",
    "const run = function own() { own(); };",
    "function render() {}\nfunction render() {}\nrender();",
    "let where = await import('./far');\nwhere.run();",
)
_DECLARED_TS = (
    "class Tub<T> { held: T[]; get(): T { return this.held[0]; } }",
    "interface Lone { run(): void }\nclass Only implements Lone { run() {} }",
    "namespace inner { export class Widget { render() {} } export class Tub<T> { get(): T {} } }",
    "function run(a: string): void;\nfunction run(a?: any) {}",
)


class _EdgeWriter:
    """One file's functions and classes, whose calls write edges."""

    def __init__(self, rng: random.Random, typescript: bool) -> None:
        self.rng = rng
        self.typescript = typescript

    def pick(self, choices: Sequence[str]) -> str:
        return self.rng.choice(choices)

    def typed(self, name: str) -> str:
        if not self.typescript or self.rng.random() < 0.2:
            return name
        return f"{name}: {self.pick(_TYPES)}"

    def parameters(self) -> str:
        names = self.rng.sample(_NAMES[:4], self.rng.randrange(4))
        return ", ".join(self.typed(name) for name in names)

    def receiver(self) -> str:
        return self.pick((*_NAMES, "this", "this", "super", "Box", "this.held", "kit"))

    def call(self) -> str:
        """A call whose receiver, or whose name alone, decides its edges."""
        receiver, member = self.receiver(), self.pick(_MEMBERS)
        optional = self.pick((".", ".", ".", "?."))
        match self.rng.randrange(9):
            case 0:
                return f"{receiver}.{self.pick(_RESULTS)}{optional}{member}()"
            case 1:
                return f"{receiver}[{self.pick(('0', 'i', '1', '0][0'))}]{optional}{member}()"
            case 2:
                return f"{receiver}[{self.pick(_KEYS)}]{optional}{member}(1)"
            case 3:
                return f"{self.pick(_NAMES)}(...{receiver})"
            case 4:
                return f"{self.pick(_NAMES)}.{self.pick(('call', 'apply', 'bind'))}(this, 1)"
            case 5:
                return f"new {self.pick(_CLASSES)}({self.pick(('', '1, ...a'))})"
            case 6:
                return f"new {self.pick(_CLASSES)}().{member}()"
            case _:
                return f"{receiver}{optional}{member}({self.pick(('', 'a', 'a, b'))})"

    def written_here(self) -> str:
        """A function called where it is written."""
        body = f"{{ {self.call()}; }}"
        function = self.pick(
            (f"function {body}", f"function own() {body}", f"() => {body}")
        ).replace("function {", "function () {")
        name, other = self.pick(_NAMES), self.pick(_NAMES)
        return self.pick(
            (
                f"({function})();",
                f"(0, {function})();",
                f"({function}).call(this);",
                f"(where ? {function} : {name})();",
                f"({name} || ({function}))();",
                f"(where ? {name} : {other})(1);",
                f"const {name} = function {other}() {{ {other}(); {name}(); }};",
                f"void {function.replace('() =>', 'function () ')}();"
                if not function.startswith("(")
                else f"({function})(...a);",
            )
        )

    def loaded(self) -> str:
        """A use of a module loaded where it is called."""
        name, member = self.pick(_NAMES[:4]), self.pick(_EXPORTS)
        module = self.pick(_MODULES)
        used = self.pick(
            (
                f"{name}.{member}()",
                f"new {name}.Chart().draw()",
                f"new {name}.{member}()",
                f"{name}.Chart.make()",
                f"{name}()",
            )
        )
        return self.pick(
            (
                f"const {name} = await import({module}); {used};",
                f"let {name} = await import({module}); {self.write(name)} {used};",
                f"let {name}; {name} = await import({module}); {used};",
                f"const {{ {member}: {name} }} = await import({module}); {name}();",
                f"const {{ run, Chart }} = await import({module}); run(); new Chart().draw();",
                f"import({module}).then(({name}) => {used});",
                f"import({module}).then(function ({name}) {{ {self.write(name)} {used}; }});",
                f"import({module}).then(({{ {member}: {name} }}) => {name}());",
                f"(await import({module})).{member}();",
            )
        )

    def write(self, name: str) -> str:
        value = self.pick(
            (
                f"await import({self.pick(_MODULES)})",
                f"new {self.pick(_CLASSES)}()",
                f"{self.receiver()}.{self.pick(_RESULTS)}",
                "null",
            )
        )
        return self.pick(
            (
                f"{name} = {value};",
                f"{name} = {value};",
                f"if (where) {{ {name} = {value}; }}",
                f"while (where) {{ {name} = {value}; }}",
                f"later(() => {{ {name} = {value}; }});",
                f"[{name}] = [{value}];",
            )
        )

    def bound(self) -> str:
        """A name given a value, and the calls of it around other writes."""
        name = self.pick(_NAMES[:4])
        value = self.pick(
            (
                f"new {self.pick(_CLASSES)}()",
                f"{self.receiver()}.{self.pick(_RESULTS)}",
                f"[new {self.pick(_CLASSES)}(), new Widget()]",
                "widget()",
                "build()",
                "[]",
                "function () {}",
            )
        )
        used = f"{name}{self.pick(('', '', '[0]', '.get()'))}.{self.pick(_MEMBERS)}();"
        keyword = self.pick(("const", "let", "var"))
        return self.pick(
            (
                f"{keyword} {self.typed(name)} = {value}; {used}",
                f"let {self.typed(name)} = {value}; {self.write(name)} {used} {name}();",
                f"{{ let {self.typed(name)} = {value}; {used} }} {used}",
                f"for (const {name} of {self.receiver()}) {{ {used} }}",
                f"[].map(({self.typed(name)}) => {used.removesuffix(';')});",
                f"{keyword} {name} = {value}; {name}.call(1); {name}();",
            )
        )

    def statement(self, depth: int = 0) -> str:
        match self.rng.randrange(9 if depth < 2 else 7):
            case 0 | 1 | 2:
                return f"{self.call()};"
            case 3 | 4:
                return self.bound()
            case 5:
                return self.loaded()
            case 6:
                return self.written_here()
            case 7:
                return f"if (where) {{ {self.statement(depth + 1)} }}"
            case _:
                return f"later(({self.parameters()}) => {{ {self.statement(depth + 1)} }});"

    def body(self, size: int) -> str:
        return " ".join(self.statement() for _ in range(1 + self.rng.randrange(size)))

    def function(self, index: int) -> str:
        generic = self.pick(("", "", "<T>", "<Widget>")) if self.typescript else ""
        return f"async function f{index}{generic}({self.parameters()}) {{ {self.body(5)} }}"

    def member(self) -> str:
        """A class of the file over one of the library's."""
        base = self.pick(("", " extends Widget", " extends Shape", " extends kit.Page"))
        generic = self.pick(("", "", "<T>")) if self.typescript else ""
        field = self.typed("held") if self.typescript else "held"
        parts = (
            f"{field} = [new Widget()];",
            f"[{self.pick(_KEYS[:4])}] = new {self.pick(_CLASSES)}();",
            f"async {self.pick(_MEMBERS)}({self.parameters()}) {{ {self.body(4)} }}",
            f"{self.pick(('', 'static '))}{self.pick(_MEMBERS)}() {{ this.{self.pick(_MEMBERS)}(); }}",
            f"static async {self.pick(_MEMBERS)}() {{ {self.body(3)} }}",
        )
        kept = [part for part in parts if self.rng.random() < 0.7]
        return (
            f"class {self.pick(('Tin', 'Can'))}{generic}{base} {{ {' '.join(kept)} }}"
        )


def generated_edge_sources(rng: random.Random, count: int) -> list[tuple[str, str]]:
    """`count` whole files, each `(extension, text)`, that import from
    `EDGES_LIBRARY`."""
    sources: list[tuple[str, str]] = []
    for _ in range(count):
        extension = rng.choice((".ts", ".ts", ".tsx", ".js", ".mjs"))
        typescript = extension in (".ts", ".tsx")
        writer = _EdgeWriter(rng, typescript)
        lines = rng.sample(_IMPORTS, 1 + rng.randrange(3))
        declared = _DECLARED + _DECLARED_TS if typescript else _DECLARED
        lines += rng.sample(declared, 1 + rng.randrange(4))
        lines += [writer.statement() for _ in range(rng.randrange(3))]
        lines += [writer.member() for _ in range(rng.randrange(3))]
        lines += [writer.function(at) for at in range(1 + rng.randrange(4))]
        sources.append((extension, "\n".join(lines) + "\n"))
    return sources
