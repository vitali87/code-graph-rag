"""JS/TS files that refer to functions in every way the recorded answers
(`js_ts_recorded.py`) hold: as a value stored, chosen, returned,
passed on, bound, held by a table or by a class's field, or as the default of
a parameter, and as what JSX or a component's template renders.

`FILES_LIBRARY` is what the files import; `generated_file_sources` writes
files whose functions, classes and top level hold those values under shadowed
and imported names, from a seed.
"""

from __future__ import annotations

import random
from collections.abc import Sequence

FILES_LIBRARY = {
    "kit.ts": """\
export class Panel {
  constructor(at?: () => void) {}
  get size() { return 1; }
  set size(to) {}
  static get size() { return 2; }
  open() { return this.size; }
  static open() {}
  close = () => {};
  onClick() { return this.close; }
}
export class Drawer extends Panel { open() { return super.open; } }
export class Bare { __init__() {} }
export interface Handler { (): void }
export type Kind = 'a';
export enum Side { Left }
export function open() {}
export function close() {}
export const pick = (from) => from;
export default function main() {}
""",
    "ui.jsx": """\
export const Card = ({ onOpen, children }) => <div onClick={onOpen}>{children}</div>;
export function Row({ render = Cell }) { return render ? <Cell /> : null; }
export class Cell extends React.Component { render() { return <Card onOpen={this.open} />; } open() {} }
export default Card;
""",
    "tools.js": """\
function open() {}
const run = () => {}, table = { open, close() {}, run: () => {}, nested: { open: function () {} } };
exports.close = function () {};
exports.run = run;
module.exports.start = function start() { return run; };
exports.table = table;
""",
    "Tile.vue": """\
<script setup>
import { open as show } from './kit';
import Card from './ui';
function save() {}
const cancel = () => {};
</script>
<template><Card @click="ok ? save : cancel" @close="show" /><Panel :size="save" /><Missing /></template>
""",
    "index.ts": "export * from './kit';\nexport { default as Card, Row } from './ui';\n",
}
_IMPORTS = (
    "import { Panel, Drawer, open, close } from './kit';",
    "import main, { pick, Bare, Side, open as show } from './kit';",
    "import * as kit from './kit';",
    "import { open, Card, Row, Panel } from './index';",
    "import Card, { Row, Cell } from './ui';",
    "const { run, table, close } = require('./tools');",
    "const tools = require('./tools');",
    "import Tile from './Tile.vue';\nimport * as Prim from 'primitives';",
    "import { run as open } from 'outside';",
)
_NAMES = ("open", "close", "run", "pick", "save", "Panel", "main", "own")
_PLAIN = _NAMES[:4]
_MEMBERS = ("open", "close", "size", "run", "onClick", "constructor", "gone")
_RECEIVERS = (
    "this",
    "this",
    "super",
    "kit",
    "tools",
    "Panel",
    "Drawer",
    "panel",
    "table",
    "this.held",
    "new Panel()",
    "(panel as Panel)",
    "Side",
)
_TAGS = (
    "Card",
    "Row",
    "Cell",
    "Panel",
    "Tile",
    "kit.Panel",
    "Prim.Item",
    "Own",
    "Side",
    "Gone",
    "this.Item",
    "div",
)
_CHOICES = ("||", "??", "&&", "+", "===")
_TYPES = ("Panel", "Drawer", "Handler", "kit.Panel", "any", "typeof Panel")


class _FileWriter:
    """One file's callers, and the values they hold."""

    def __init__(self, rng: random.Random, typescript: bool, markup: bool) -> None:
        self.rng = rng
        self.typescript = typescript
        self.markup = markup

    def pick(self, choices: Sequence[str]) -> str:
        return self.rng.choice(choices)

    def member(self) -> str:
        receiver = self.pick(_RECEIVERS)
        if not self.typescript:
            receiver = receiver.replace(" as Panel", "")
        return f"{receiver}{self.pick(('.', '.', '?.'))}{self.pick(_MEMBERS)}"

    def function(self, depth: int = 0) -> str:
        """A function written as a value."""
        body = self.pick(
            (
                "",
                f"{self.pick(_NAMES)}();",
                f"return {self.value(depth + 1)};",
                f"{self.pick(_PLAIN)} = {self.value(depth + 1)};",
            )
        )
        name, other = self.pick(_NAMES), self.pick(_PLAIN)
        return self.pick(
            (
                f"() => {{ {body} }}",
                f"({other}) => {self.pick((other, name, f'{other}.run'))}",
                f"{other} => {name}",
                f"() => {self.pick((name, self.member()))}",
                f"function () {{ {body} }}",
                f"function {name}({other}) {{ {body} }}",
                f"async function* {name}() {{ {body} }}",
                f"async () => {{ {body} }}",
                "() => () => {}",
            )
        )

    def value(self, depth: int = 0) -> str:
        """Something that may be a function where it is used."""
        if depth > 2:
            return self.pick(_NAMES)
        match self.rng.randrange(14):
            case 0 | 1 | 2:
                return self.pick(_NAMES)
            case 3 | 4:
                return self.member()
            case 5 | 6:
                return self.function(depth)
            case 7:
                bound = self.pick((self.pick(_NAMES), self.member()))
                method = self.pick(("bind", "bind", "call", "apply", "gone"))
                return f"{bound}.{method}(this)"
            case 8:
                left, right = self.value(depth + 1), self.value(depth + 1)
                return f"({left}) {self.pick(_CHOICES)} ({right})"
            case 9:
                left, right = self.value(depth + 1), self.value(depth + 1)
                return f"ok ? {left} : {right}"
            case 10:
                return self.table(depth)
            case 11 if self.typescript:
                cast = self.pick(("as any", "as Handler", "!", "satisfies Handler"))
                return f"({self.value(depth + 1)} {cast})"
            case 12 if self.markup:
                return self.element(depth)
            case _:
                return f"{self.pick(_NAMES)}({self.value(depth + 1)})"

    def table(self, depth: int = 0) -> str:
        if self.rng.random() < 0.3:
            held = (self.value(depth + 1) for _ in range(self.rng.randrange(3)))
            return f"[{', '.join(held)}]"
        entries = (
            self.pick(_NAMES),
            f"{self.pick(_MEMBERS)}: {self.value(depth + 1)}",
            f"{self.pick(_MEMBERS)}: {self.function(depth + 1)}",
            f"'{self.pick(_NAMES)}': {self.value(depth + 1)}",
            f"[{self.pick(_NAMES)}]: {self.function(depth + 1)}",
            f"{self.pick(_NAMES)}({self.pick(_PLAIN)}) {{ {self.pick(_NAMES)}(); }}",
            f"get {self.pick(_MEMBERS)}() {{ return {self.pick(_NAMES)}; }}",
            f"...{self.pick(_NAMES)}",
            f"nested: {{ {self.pick(_NAMES)}: {self.function(depth + 1)} }}",
        )
        return f"{{ {', '.join(self.rng.sample(entries, 1 + self.rng.randrange(3)))} }}"

    def element(self, depth: int = 0) -> str:
        tag = self.pick(_TAGS)
        props = " ".join(
            f"{self.pick(('onOpen', 'render', 'value'))}={{{self.value(depth + 1)}}}"
            for _ in range(self.rng.randrange(3))
        )
        if depth > 1 or self.rng.random() < 0.5:
            return f"<{tag} {props} />"
        return f"<{tag} {props}>{{{self.value(depth + 1)}}}{self.element(depth + 1)}</{tag}>"

    def typed(self, name: str) -> str:
        if not self.typescript or self.rng.random() < 0.4:
            return name
        return f"{name}: {self.pick(_TYPES)}"

    def parameters(self) -> str:
        names = self.rng.sample(("panel", *_PLAIN), self.rng.randrange(4))
        return ", ".join(
            self.pick(
                (
                    self.typed(name),
                    f"{self.typed(name)} = {self.value(1)}",
                    f"{{ {name} }}",
                    f"{{ {name} = {self.pick(_NAMES)} }}",
                )
            )
            for name in names
        )

    def statement(self, depth: int = 0) -> str:
        name, value = self.pick(_NAMES), self.value()
        target = self.pick(
            (name, self.member(), f"exports.{name}", f"module.exports.{name}")
        )
        match self.rng.randrange(13 if depth < 2 else 9):
            case 0 | 1:
                return f"{target} = {value};"
            case 2:
                return f"{target} {self.pick(('||=', '??=', '&&=', '+='))} {value};"
            case 3 | 4:
                keyword = self.pick(("const", "let", "var"))
                return f"{keyword} {self.typed(name)} = {value};"
            case 5:
                return f"{self.pick(_NAMES)}({value}, {self.value()});"
            case 6:
                return f"{self.member()}({value});"
            case 7:
                return f"new {self.pick(('Panel', 'Drawer', 'Bare', 'Gone'))}({value});"
            case 8:
                return f"const {{ {self.pick(_PLAIN)} }} = {self.pick(('tools', 'panel', value))};"
            case 9:
                return self.declared(depth + 1)
            case 10:
                return f"if (ok) {{ {self.statement(depth + 1)} return {value}; }}"
            case 11:
                return f"run(() => {{ {self.statement(depth + 1)} }});"
            case _:
                return f"return {value};"

    def body(self, depth: int = 0) -> str:
        size = 1 + self.rng.randrange(4)
        return " ".join(self.statement(depth) for _ in range(size))

    def declared(self, depth: int = 0) -> str:
        name = self.pick((*_NAMES, "Own"))
        return self.pick(
            (
                f"function {name}({self.parameters()}) {{ {self.body(depth)} }}",
                f"const {name} = ({self.parameters()}) => {{ {self.body(depth)} }};",
                f"const {name} = {self.value()};",
                f"exports.{name} = function ({self.parameters()}) {{ {self.body(depth)} }};",
                f"function {name}() {{}}\nfunction {name}() {{ {self.body(depth)} }}",
                self.classed(name, depth),
            )
        )

    def classed(self, name: str, depth: int) -> str:
        base = self.pick(("", " extends Panel", " extends kit.Drawer"))
        static = self.pick(("", "", "static "))
        parts = (
            f"{static}{self.pick(_MEMBERS[:5])} = {self.value()};",
            f"{static}held = {self.pick(_NAMES)}({self.value()});",
            f"{self.typed('held')} = new Panel({self.value()});",
            f"constructor({self.parameters()}) {{ super(); {self.body(depth)} }}",
            f"{static}{self.pick(_MEMBERS[:5])}({self.parameters()}) {{ {self.body(depth)} }}",
            f"{static}get {self.pick(_MEMBERS[:5])}() {{ return {self.value()}; }}",
            f"static {{ {self.pick(_NAMES)} = {self.value()}; }}",
            f"[{self.pick(_NAMES)}]() {{ return {self.value()}; }}",
        )
        kept = " ".join(part for part in parts if self.rng.random() < 0.5)
        return self.pick(
            (
                f"class {name}{base} {{ {kept} }}",
                f"const {name} = class{base} {{ {kept} }};",
                f"run(class{base} {{ {kept} }});",
            )
        )

    def template(self) -> str:
        """A component's template."""
        handler = self.pick((self.pick(_NAMES), "ok ? open : close", "open()"))
        return (
            f'<template><{self.pick(_TAGS[:8])} @click="{handler}" '
            f':size="{self.pick(_NAMES)}" /></template>\n'
        )


def generated_file_sources(rng: random.Random, count: int) -> list[tuple[str, str]]:
    """`count` whole files, each `(extension, text)`, that import from
    `FILES_LIBRARY`."""
    sources: list[tuple[str, str]] = []
    for _ in range(count):
        extension = rng.choice((".ts", ".tsx", ".tsx", ".js", ".jsx", ".mjs", ".vue"))
        writer = _FileWriter(
            rng, extension in (".ts", ".tsx"), extension not in (".ts", ".vue")
        )
        lines = rng.sample(_IMPORTS, 1 + rng.randrange(4))
        lines += [writer.declared() for _ in range(1 + rng.randrange(5))]
        lines += [
            writer.statement().replace("return ", "void ")
            for _ in range(rng.randrange(4))
        ]
        if rng.random() < 0.4:
            lines.append(f"export default {writer.value()};")
        text = "\n".join(lines) + "\n"
        if extension == ".vue":
            text = f"<script setup>\n{text}</script>\n{writer.template()}"
        sources.append((extension, text))
    return sources
