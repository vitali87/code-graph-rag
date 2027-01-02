"""JS/TS files that hand functions on in every way the recorded answers
(`js_ts_recorded.py`) hold: to a parameter that is called where it
is declared, in a function within, or in another file it is passed on to; and
out of a factory, to whoever calls what it returned.

`FLOW_LIBRARY` is what the files import; `generated_flow_sources` writes files
whose functions take, call, hide, write and pass on parameters of a few names,
so that they meet, from a seed.
"""

from __future__ import annotations

import random
from collections.abc import Sequence

FLOW_LIBRARY = {
    "flow.ts": """\
export function show() {}
export const hide = () => {};
export function apply(fn: () => void, next?: () => void) { fn(); next?.(); }
export const later = (fn) => { setTimeout(() => fn(), 1); };
export function relay(fn, next) {
  apply(next, fn);
  function inner(go) { go(); fn(); }
  inner(next);
}
export function make(kind) {
  function built(fn, next) { next(); apply(fn); }
  if (kind) return built;
  return show;
}
export const twice = (fn) => { return make as any; };
export class Base {
  size = show();
  constructor(fn) { apply(fn); }
  on(fn, next) { next(); return this; }
  static each(list, fn) { list.forEach(one => fn(one)); }
  get held() { return show; }
}
export class Late extends Base { constructor(next) { super(next); } on(fn) { super.on(fn, fn); } }
export function many(fn: string): void;
export function many(fn: () => void): void;
export function many(fn) { fn(); }
export default function main(fn = show) { fn(); }
""",
    "tools.js": """\
function show() {}
exports.apply = function (fn) { fn(); };
module.exports.later = (fn, next) => { exports.apply(next); };
exports.make = function make() { return function built(fn) { fn(); }; };
exports.pick = () => { return show; };
const table = { on(fn) { fn(); }, apply: (fn) => { fn(); } };
exports.table = table;
""",
    "index.ts": "export * from './flow';\nexport { default as main } from './flow';\n",
}
_IMPORTS = (
    "import { show, hide, apply, later, make } from './flow';",
    "import main, { relay, Base, Late, many, twice } from './flow';",
    "import * as kit from './flow';",
    "import { relay, make, apply as each, show as done } from './index';",
    "const { apply, make, pick, table } = require('./tools');",
    "const tools = require('./tools');",
    "import { apply, next } from 'outside';",
)
_PARAMETERS = ("fn", "next", "go")
_FUNCTIONS = ("show", "hide", "done", "own", "run", "next", "Base")
_TAKERS = (
    "apply",
    "apply",
    "later",
    "relay",
    "relay",
    "many",
    "main",
    "each",
    "own",
    "run",
    "kit.apply",
    "kit.relay",
    "tools.apply",
    "tools.later",
    "table.on",
    "this.on",
    "Base.each",
    "base.on",
    "new Late",
    "new Base",
)
_FACTORIES = ("make", "make", "kit.make", "tools.make", "pick", "twice", "own", "gone")
_HELD = ("built", "called", "fn")
_OWNERS = ("own", "run", "done")


class _FlowWriter:
    """One file's functions, and what they do with their parameters."""

    def __init__(self, rng: random.Random, typescript: bool) -> None:
        self.rng = rng
        self.typescript = typescript

    def pick(self, choices: Sequence[str]) -> str:
        return self.rng.choice(choices)

    def name(self) -> str:
        """A parameter's name more often than a function's."""
        return self.pick(_PARAMETERS if self.rng.random() < 0.6 else _FUNCTIONS)

    def argument(self, depth: int) -> str:
        name = self.name()
        match self.rng.randrange(12):
            case 0:
                return f"{name}.bind(this)"
            case 1 if self.typescript:
                return f"({name} as any)" if depth % 2 else f"{name}!"
            case 2:
                return f"{self.pick(('kit', 'tools', 'this', 'base'))}.{self.pick(('show', 'on', 'held', 'gone'))}"
            case 3 if depth < 3:
                return self.callback(depth)
            case 4:
                return f"/* it */ {name}"
            case 5:
                return self.pick(("1", "...rest", "{ fn }", "ok ? fn : show", "null"))
            case _:
                return name

    def arguments(self, depth: int) -> str:
        count = 1 + self.rng.randrange(3)
        return ", ".join(self.argument(depth) for _ in range(count))

    def parameters(self) -> str:
        names = self.rng.sample(_PARAMETERS, self.rng.randrange(4))
        return ", ".join(self.parameter(name) for name in names)

    def parameter(self, name: str) -> str:
        if self.typescript and self.rng.random() < 0.3:
            return f"{name}{self.pick(('', '?'))}: {self.pick(('any', '() => void'))}"
        match self.rng.randrange(10):
            case 0:
                return f"{name} = {self.pick(_FUNCTIONS)}"
            case 1:
                return f"{{ {name} }}"
            case 2:
                return f"...{name}"
            case _:
                return name

    def callback(self, depth: int) -> str:
        """A function written as a value."""
        body = self.body(depth + 1)
        return self.pick(
            (
                f"() => {{ {body} }}",
                f"() => {self.pick(_PARAMETERS)}()",
                f"({self.parameters()}) => {{ {body} }}",
                f"{self.pick(_PARAMETERS)} => {{ {body} }}",
                f"function () {{ {body} }}",
                f"function {self.pick(_OWNERS)}({self.parameters()}) {{ {body} }}",
                f"async ({self.parameters()}) => {{ {body} }}",
            )
        )

    def call(self, depth: int) -> str:
        return f"{self.pick(_TAKERS)}({self.arguments(depth)});"

    def hidden(self, depth: int) -> str:
        """Code that binds or writes a parameter's name."""
        name, other = self.pick(_PARAMETERS), self.name()
        used = self.pick((self.call(depth), f"{name}();", f"apply({name});"))
        return self.pick(
            (
                f"{name} = {other};",
                f"{{ let {name} = {other}; {used} }}",
                f"if (ok) {{ var {name} = {other}; }} {used}",
                f"for (const {name} of list) {{ {used} }}",
                f"for (var {name} in list) {{ {used} }}",
                f"for ({name} of list) {{ {used} }}",
                f"for (let {name} = {other}; ok;) {{ {used} }}",
                f"try {{ {used} }} catch ({name}) {{ {used} }}",
                f"{{ function {name}() {{}} {used} }}",
                f"{{ class {name} {{}} {used} }}",
                f"{name}++; {used}",
                f"[{name}] = list; {used}",
                f"const {{ {name} }} = tools; {used}",
            )
        )

    def statement(self, depth: int) -> str:
        name = self.pick(_PARAMETERS)
        match self.rng.randrange(16 if depth < 3 else 9):
            case 0 | 1 | 2:
                return f"{name}();"
            case 3 | 4 | 5:
                return self.call(depth)
            case 6:
                held, factory = self.pick(_HELD), self.pick(_FACTORIES)
                keyword = self.pick(("const", "const", "let", "var"))
                cast = " as any" if self.typescript and self.rng.random() < 0.2 else ""
                return f"{keyword} {held} = {factory}(){cast}; {self.pick((held, held, 'fn'))}({self.arguments(depth)});"
            case 7:
                return f"{self.pick(_HELD)}({self.arguments(depth)});"
            case 8:
                return f"return {self.pick((self.name(), self.name(), f'{name}()', 'this.on'))};"
            case 9 | 10:
                return self.hidden(depth + 1)
            case 11 | 12:
                return self.declared(depth + 1)
            case 13:
                return f"if (ok) {{ {self.statement(depth + 1)} }}"
            case 14:
                return self.classed(self.pick(("Own", "Base")), depth + 1)
            case _:
                return f"list.forEach({self.callback(depth + 1)});"

    def body(self, depth: int) -> str:
        size = 1 + self.rng.randrange(3 if depth > 1 else 5)
        return " ".join(self.statement(depth) for _ in range(size))

    def declared(self, depth: int) -> str:
        name = self.pick(_OWNERS)
        head = f"({self.parameters()})"
        body = self.body(depth)
        return self.pick(
            (
                f"function {name}{head} {{ {body} }}",
                f"function {name}{head} {{ {body} }}",
                f"const {name} = {head} => {{ {body} }};",
                f"const {name} = function {self.pick(_PARAMETERS)}{head} {{ {body} }};",
                f"exports.{name} = function {head} {{ {body} }};",
                f"function* {name}{head} {{ {body} }}",
                f"function {name}() {{}}\nfunction {name}{head} {{ {body} }}",
                f"const table = {{ {name}{head} {{ {body} }}, on: {head} => {{ {body} }} }};",
            )
        )

    def classed(self, name: str, depth: int) -> str:
        base = self.pick(("", " extends Base", " extends kit.Late"))
        parts = (
            f"held = {self.pick(_TAKERS)}({self.arguments(depth)});",
            f"held = ({self.parameters()}) => {{ {self.body(depth)} }};",
            f"constructor({self.parameters()}) {{ super({self.arguments(depth)}); {self.body(depth)} }}",
            f"on({self.parameters()}) {{ {self.body(depth)} }}",
            f"static on({self.parameters()}) {{ {self.body(depth)} }}",
            f"get held() {{ {self.body(depth)} }}",
        )
        kept = " ".join(part for part in parts if self.rng.random() < 0.5)
        return f"class {name}{base} {{ {kept} }}"


def generated_flow_sources(rng: random.Random, count: int) -> list[tuple[str, str]]:
    """`count` whole files, each `(extension, text)`, that import from
    `FLOW_LIBRARY`."""
    sources: list[tuple[str, str]] = []
    for _ in range(count):
        extension = rng.choice((".ts", ".ts", ".tsx", ".js", ".jsx", ".mjs"))
        writer = _FlowWriter(rng, extension in (".ts", ".tsx"))
        lines = rng.sample(_IMPORTS, 1 + rng.randrange(4))
        lines += [writer.declared(0) for _ in range(1 + rng.randrange(4))]
        if rng.random() < 0.5:
            lines.append(writer.classed("Own", 0))
        lines += [
            writer.statement(1).replace("return ", "void ")
            for _ in range(rng.randrange(4))
        ]
        sources.append((extension, "\n".join(lines) + "\n"))
    return sources
