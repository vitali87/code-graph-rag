"""The grammars compiled into cgr-graph-rs, held to the Python packages cgr pins.

The crate compiles Go's, JavaScript's, Python's, TypeScript's and TSX's
grammars and the patched C and C++ forks in (rust/cgr_graph_rs/src/grammars),
and the parser loader hands py-tree-sitter the C and C++ ones on every install
(codebase_rag/crate_grammars.py). So each
compiled grammar must be exactly the release or commit `uv.lock` holds for
its Python package, and must be the same grammar, not just the same version
(docs/reports/PHASE2_FRAME.md, section 11): these compare the pins in
`uv.lock`, `pyproject.toml`, `Cargo.toml`, `Cargo.lock` and the built
extension, then each grammar's structure as py-tree-sitter reads the Python
package and as the crate reads its own, then whole trees parsed by the two
runtimes, and last where the loader takes each language from.

C's and C++'s Python packages are the forks in a checkout ([tool.uv.sources])
and are no longer loaded anywhere; they stay the independent copy the
compiled grammars are compared with. A base install has no grammar package,
so the comparisons that need one skip there, as other grammar tests do.

Lean 4 has no Python package at all (issue #3838): its crate is its only
grammar, so there is no second copy to compare it with. It is held to one
release across `Cargo.toml`, both lock files and the built extension, to
parsing alike on both runtimes, and to building beside one tree-sitter
runtime, not two (`TestCrateOnly`).

TypeScript's Python package and crate each hold two grammars, TypeScript's
and TSX's (docs/reports/PHASE4_JSTS.md, section 3), so the two languages
share one pin and are compared apart, each through its own entry point.

Python's grammar is compiled in with its scanner repaired (issue #3831,
rust/cgr_graph_rs/src/grammars/bounded_scanner.rs). The repair changes no tree
the package's own grammar can finish, so it is compared like the others;
test_deep_python_indent_scanner.py parses what the package's cannot.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import json
import tomllib
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import NamedTuple
from unittest.mock import patch

import pytest
from packaging.requirements import Requirement
from tree_sitter import Language, Node, Parser

from codebase_rag import constants as cs
from codebase_rag import crate_grammars, index_engine, parser_loader
from codebase_rag.crate_grammars import (
    crate_grammar,
    crate_language,
    grammar_fingerprint,
    native_fingerprint,
)
from codebase_rag.embedded_graph.extension import rust_extension
from codebase_rag.parsers.native_trees import describe

REPO_ROOT = Path(__file__).resolve().parents[2]
CRATE_DIR = REPO_ROOT / "rust" / "cgr_graph_rs"
BUMP_GUIDE = "see AGENTS.md, 'Bumping a compiled grammar'"
# The crates every grammar build needs that are not grammars themselves.
RUNTIME_CRATES = frozenset({"tree-sitter", "tree-sitter-language"})


class Compiled(NamedTuple):
    # The grammar's Python distribution and its crate. They share a name for
    # the grammars so far; SQL's and Markdown's will not (PHASE2_FRAME.md,
    # section 11). Lean has a crate and no distribution.
    dist: str | None
    crate: str
    # The function of the Python package, the distribution's name as a
    # module, that returns this grammar: TypeScript's returns TypeScript's
    # and TSX's from two.
    entry: str = cs.QUERY_LANGUAGE


_TYPESCRIPT = "tree-sitter-typescript"
COMPILED: dict[str, Compiled] = {
    cs.SupportedLanguage.C: Compiled("tree-sitter-c", "tree-sitter-c"),
    cs.SupportedLanguage.CPP: Compiled("tree-sitter-cpp", "tree-sitter-cpp"),
    cs.SupportedLanguage.GO: Compiled("tree-sitter-go", "tree-sitter-go"),
    cs.SupportedLanguage.JS: Compiled(
        "tree-sitter-javascript", "tree-sitter-javascript"
    ),
    cs.SupportedLanguage.LEAN: Compiled(None, "tree-sitter-lean4"),
    cs.SupportedLanguage.PYTHON: Compiled("tree-sitter-python", "tree-sitter-python"),
    cs.SupportedLanguage.TS: Compiled(
        _TYPESCRIPT, _TYPESCRIPT, cs.LANG_ATTR_TYPESCRIPT
    ),
    cs.SupportedLanguage.TSX: Compiled(_TYPESCRIPT, _TYPESCRIPT, cs.LANG_ATTR_TSX),
}
# The grammars with a Python package to be held to, and those without.
PACKAGED = sorted(name for name, compiled in COMPILED.items() if compiled.dist)
CRATE_ONLY = sorted(name for name, compiled in COMPILED.items() if not compiled.dist)
SHIM_DIR = CRATE_DIR / "shims" / "tree-sitter-0.25"
FUZZ_DIR = CRATE_DIR / "fuzz"

# The shape of issue #555: a block comment between two tokens of a macro's
# value. Upstream tree-sitter-c has one `preproc_arg` for the value, so the
# rest matches no rule and the function after it is lost in an ERROR.
COMMENTED_MACRO = (
    b"#define TEN(x)   \\\n  do {           \\\n    f(x);        \\\n"
    b"    /*comment*/; \\\n  } while (0)\n\nvoid after(void) {}\n"
)

# A Lean module of the usual shape: a structure, its operations in its
# namespace, an instance, and the lemmas about them proved by tactics.
LEAN_QUEUE = """import Std.Data.List.Basic

namespace Batch

/-- A queue as two lists: the front, and the back reversed. -/
structure Queue (a : Type) where
  front : List a
  back : List a
  deriving Repr

namespace Queue

def empty : Queue a := { front := [], back := [] }

def isEmpty (q : Queue a) : Bool :=
  q.front.isEmpty && q.back.isEmpty

def push (x : a) (q : Queue a) : Queue a :=
  { q with back := x :: q.back }

def toList (q : Queue a) : List a :=
  q.front ++ q.back.reverse

def pop? (q : Queue a) : Option (a × Queue a) :=
  match q.front with
  | x :: rest => some (x, { q with front := rest })
  | [] =>
    match q.back.reverse with
    | [] => none
    | x :: rest => some (x, { front := rest, back := [] })

def size (q : Queue a) : Nat :=
  q.front.length + q.back.length

def ofList (xs : List a) : Queue a :=
  xs.foldl (fun q x => push x q) empty

instance : Inhabited (Queue a) where
  default := empty

instance [ToString a] : ToString (Queue a) where
  toString q := toString (toList q)

theorem toList_empty : toList (empty : Queue a) = [] := by
  simp [toList, empty]

theorem size_push (x : a) (q : Queue a) : size (push x q) = size q + 1 := by
  simp [size, push]
  omega

theorem toList_push (x : a) (q : Queue a) : toList (push x q) = toList q ++ [x] := by
  simp [toList, push, List.append_assoc]

theorem isEmpty_iff (q : Queue a) : isEmpty q = true -> size q = 0 := by
  intro h
  simp [isEmpty] at h
  simp [size, h]

def drain (q : Queue a) (fuel : Nat) : List a :=
  match fuel with
  | 0 => []
  | n + 1 =>
    match pop? q with
    | none => []
    | some (x, rest) => x :: drain rest n

def main : IO Unit := do
  let q := ofList [1, 2, 3]
  let q := push 4 q
  IO.println (toString q)
  for x in drain q (size q) do
    IO.println x

end Queue

end Batch
""".encode()

# JavaScript reaches its external scanner through template strings,
# automatic semicolons, regexes against division and JSX text; TypeScript adds
# types, decorators, overloads and declarations; TSX adds JSX to them.
JAVASCRIPT_SOURCES = [
    b"'use strict';\nconst path = require('path');\nconst { join: j } = require('./x');\n\n"
    b"function Store(items) {\n  this.items = items || [];\n}\n"
    b"Store.prototype.put = function put(key, value) {\n"
    b"  this.items.push([key, value]);\n  return this;\n};\n\n"
    b"module.exports = Store;\nmodule.exports.slug = (s) => s.replace(/[^a-z]+/gi, '-');\n"
    b"exports.ratio = (a, b) => a / b / 2;\n",
    b"import fs, { readFile as rf } from 'node:fs';\nimport * as ns from './ns.js';\n"
    b"export * from './util.js';\nexport * as helpers from './helpers.js';\n"
    b"export { default as Store, put } from './store.js';\n\n"
    b"export default class Queue extends Base {\n  #items = [];\n  static of(...xs) { return new Queue(xs); }\n"
    b"  get size() { return this.#items.length; }\n"
    b"  async *drain() { for await (const x of this.#items) yield x?.value ?? null; }\n}\n"
    b"const tag = `size: ${new Queue().size} and ${`nested ${1 + 2}`}`\n"
    b"let a = 1\nlet b = a\n++b\n",
    "const greet = (name = 'wörld') => <div className=\"g\">Héllo, {name}!<br /></div>;\r\n"
    "label: for (const [k, v] of Object.entries({ a: 1 })) { if (v) continue label; }\r\n"
    "<!-- an HTML comment -->\r\nvar x = 1 <!-- also one\r\n".encode(),
    b"function broken(a, { return a +; }\nconst = 3;\nclass { m( }\n",
    b"",
]
TYPESCRIPT_SOURCES = [
    b"export interface Shape<T = number> extends Base {\n  readonly area: T;\n"
    b"  scale?(by: number): this;\n  [key: string]: unknown;\n}\n\n"
    b"@sealed()\nexport abstract class Box<T extends Shape> implements Shape {\n"
    b"  constructor(private readonly items: T[], protected name?: string) { super(); }\n"
    b"  abstract open(): void;\n  @log() static make<U extends Shape>(xs: U[]): Box<U> { return null!; }\n}\n\n"
    b"export function pick(x: string): string;\nexport function pick(x: number): number;\n"
    b"export function pick(x: string | number) { return x; }\n",
    b"type Id = string | number;\ntype Keys<T> = { [K in keyof T]-?: T[K] extends Function ? K : never }[keyof T];\n"
    b"type Tpl = `id-${Id}`;\nenum Color { Red, Green = 'g' }\nconst enum Flag { A = 1 << 0 }\n"
    b"namespace Geo.Plane { export const origin = { x: 0 } as const; }\n"
    b"declare module 'lib' { export function f(): void; }\ndeclare global { interface Window { app: unknown } }\n"
    b"const n = <number>pick(1);\nconst cfg = { port: 1 } satisfies Record<string, number>;\n"
    b"import type { A } from './a';\nexport = Box;\n",
    "function assertIsString(v: unknown): asserts v is string {}\r\n"
    "let s: string = 'é' as unknown as string;\r\n"
    "for (const x of [1, 2] as const) { s += `${x}`; }\r\n".encode(),
    b"interface Broken { a: ; b(: void }\nclass C<T { m(x: ): void {} }\nlet x: = 1;\n",
    b"",
]
TSX_SOURCES = [
    b"import React, { useState } from 'react';\n\n"
    b"interface Props { name: string; count?: number; onClick?: () => void }\n\n"
    b"export function Badge({ name, count = 0, onClick }: Props) {\n"
    b"  const [open, setOpen] = useState<boolean>(false);\n"
    b'  return (\n    <>\n      <button type="button" onClick={() => setOpen(!open)} {...rest}>\n'
    b"        {name} <b>{count}</b>\n      </button>\n"
    b'      {open && <Panel.Body xlink:href="#a" title={`t ${name}`} />}\n    </>\n  );\n}\n',
    b"const identity = <T,>(x: T): T => x;\nconst list = <ul>{[1, 2].map((n) => <li key={n}>{n}</li>)}</ul>;\n"
    b"export default class App extends React.Component<Props, { n: number }> {\n"
    b"  state = { n: 0 };\n  render() { return <div>{this.state.n}</div>; }\n}\n",
    b"type Action = { type: 'add'; item: Item } | { type: 'clear' };\n"
    b"function reducer(state: Item[], action: Action): Item[] {\n"
    b"  switch (action.type) {\n    case 'add': return [...state, action.item];\n"
    b"    case 'clear': return [];\n  }\n}\n"
    b"export const Ctx = React.createContext<{ items: Item[] } | null>(null);\n"
    b"export function List<T extends Item>({ items, render }: { items: T[]; render: (t: T) => JSX.Element }) {\n"
    b"  const [state, dispatch] = React.useReducer(reducer, items);\n"
    b"  return (\n    <Ctx.Provider value={{ items: state }}>\n"
    b"      <ol onClick={(e: React.MouseEvent<HTMLOListElement>) => dispatch({ type: 'clear' })}>\n"
    b"        {state.map((item, i) => (\n          <li key={item.id ?? i} data-index={i}>{render(item as T)}</li>\n"
    b"        ))}\n      </ol>\n    </Ctx.Provider>\n  );\n}\n",
    "const t = <p>héllo &amp; wörld</p>;\r\nconst u = <input disabled />;\r\n".encode(),
    b"const broken = <div><span></div>;\nconst x = <T>(y);\nfunction f(: Props) { return <a; }\n",
    b"",
]
# Python reaches its external scanner through every line: indentation, a
# comment between two levels, a line joined inside brackets or by a backslash,
# and strings of every prefix and quote, f-strings inside f-strings included.
PYTHON_SOURCES = [
    b"from __future__ import annotations\n\nimport os, sys as system\n"
    b"from . import sibling\nfrom ..pkg.mod import (a, b as c,)\nfrom x import *\n\n"
    b"@decorated\n@app.route('/x', methods=['GET'])\n"
    b"async def fetch(url: str, /, *args: int, timeout=1.5, **kw) -> dict[str, int]:\n"
    b'    """Fetch it."""\n    async with session.get(url) as resp, other():\n'
    b"        return await resp.json()\n\n"
    b"class Box[T: Shape](Base[T], metaclass=Meta):\n    __slots__ = ('items',)\n"
    b"    limit: ClassVar[int] = 3\n\n    @property\n    def size(self) -> int:\n"
    b"        return len(self.items)\n\n    @overload\n    def get(self) -> T: ...\n\n"
    b"type Pair[K, V] = tuple[K, V]\n",
    b"def walk(tree, *, depth=0):\n    global count\n    for i, (k, v) in enumerate(tree):\n"
    b"        if (n := len(v)) > 3 and not k or v is None:\n            continue\n"
    b"        elif k in {1, 2, *extra}:\n            yield from walk(v)\n"
    b"        else:\n            del v[0], k\n    else:\n        raise ValueError from None\n"
    b"    # a comment one level out\n    while True:\n        try:\n            pass\n"
    b"        except* (OSError, KeyError) as error:\n            break\n"
    b"        finally:\n            assert x, 'm'\n    return [y for y in x if y] + [*a, *b]\n",
    b"match command.split():\n    case ['go', direction] if direction in exits:\n        go()\n"
    b"    case Point(x=0, y=0) | {'k': 1, **rest}:\n        pass\n"
    b"    case [Color.RED, *_] as seen:\n        pass\n    case _:\n        ...\n"
    b"handlers = {'a': lambda x, *y: x @ y, 'b': print}\nprint >>sys.stderr, 'old'\n",
    "naïve = f\"{f'{a!r:>{width}}'} é {b=}\" rb'\\x00' u'ü'\n"
    "text = '''one\n  two \"\"\" three\n'''\nlong = 1 + \\\n    2\n"
    "call(\n  a,\n        b=1,\n    **c\n)\nn = 0xFF + 1_000 + 3j + 1e-3\n".encode(),
    b"def crlf():\r\n    if True:\r\n\treturn 1\r\n    return 2\r\n\r\nclass A: x = 1; y = 2\r\n",
    b"def broken(a, :\n    return a +\nclass (B:\n  x = = 3\nif x\n    pass\n      y = 'open\n",
    b"",
]
# Sources for each compiled grammar that reach what tends to break when one
# grammar is read by two runtimes: external scanners (C++ raw strings, Go's
# automatic semicolons), error recovery, MISSING nodes, fields, aliases,
# non-ASCII text, CRLF and an empty file.
SOURCES: dict[str, list[bytes]] = {
    cs.SupportedLanguage.C: [
        COMMENTED_MACRO,
        b"#include <stdio.h>\n#define M(x) ((x) + 1) /* c */\n"
        b"#if defined(A) && B > 2\nstatic int g = M(1);\n#elif C\n"
        b"extern const char *s;\n#else\nint h(void);\n#endif\n",
        b"typedef struct node { struct node *next; int v[4]; } node_t;\n"
        b"enum e { A = 1 << 2, B };\nunion u { float f; unsigned u; };\n",
        'int main(int argc, char **argv) {\r\n  const char *s = "é\\n";\r\n'
        "  for (int i = 0; i < argc; i++) { switch (i) { case 0: break;"
        " default: goto out; } }\r\nout:\r\n  return argc ? 0 : -1;\r\n}\r\n".encode(),
        b"int f(int a { return a +; }\nint g( {\n",
        b"",
    ],
    cs.SupportedLanguage.CPP: [
        COMMENTED_MACRO,
        b"template <typename T, int N = 3>\nconcept Small = sizeof(T) < N;\n"
        b"template <Small T> auto sum(const std::vector<T>& xs) -> T {\n"
        b"  return std::accumulate(xs.begin(), xs.end(), T{});\n}\n",
        b"namespace a::b { class C : public D<int>, private E {\n public:\n"
        b"  C() = default;\n  virtual ~C() override;\n"
        b"  C& operator+=(const C& o) noexcept;\n"
        b"  [[nodiscard]] static constexpr int k() { return 1; }\n};\n}\n",
        b'auto s = R"delim(raw " ) string)delim";\n'
        b"auto f = [&, x = 1](auto&&... ys) mutable { return (ys + ... + x); };\n"
        b"auto [p, q] = std::pair{1, 2};\n",
        "class K {\n#ifdef X\n  int a;\n#else\n  long a;\n#endif\n"
        '  const char* n = u8"é";\n};\n'.encode(),
        b"template <class T> struct S { void f() { if (x) { } ; } ;\n",
    ],
    cs.SupportedLanguage.GO: [
        b'package p\n\nimport (\n\t"fmt"\n\tx "strings"\n)\n\n'
        b'type Pair[K comparable, V any] struct {\n\tKey K `json:"k"`\n\tVal V\n}\n\n'
        b'func (p *Pair[K, V]) String() string { return fmt.Sprint(p.Key, x.ToUpper("\xc3\xa9")) }\n',
        b"package p\n\nfunc f(ch chan<- int, xs ...int) (n int, err error) {\n"
        b"\tdefer func() { recover() }()\n\tselect {\n\tcase ch <- 1:\n\tdefault:\n\t}\n"
        b"\tfor i := range 10 {\n\t\tn += i\n\t}\n\tgo f(ch)\n\treturn\n}\n",
        b"package p\n\nvar s = `raw\nstring`\nconst (\n\tA = iota\n\tB\n)\n",
        b"package p\r\n\r\nfunc g() {\r\n\tswitch v := x.(type) {\r\n\tcase int:\r\n\t}\r\n}\r\n",
        b"package p\n\nfunc broken( {\n\tx :=\n}\n",
        b"",
    ],
    # Lean's layout comes from an external scanner, and its names from far
    # outside ASCII: a `do` block, a `where` body, match arms below their
    # binding, a tactic proof, guillemets, subscripts the grammar cannot lex.
    cs.SupportedLanguage.LEAN: [
        b"import Init.Data.Nat.Basic\nimport Std.Data.HashMap\n\n"
        b"namespace Geometry.Plane\n\n/-- A point. -/\n"
        b"structure Point where\n  x : Nat\n  y : Nat := 0\n  deriving Repr\n\n"
        b"structure Point3 (a : Type) extends Point, Foo a where\n  z : Nat\n\n"
        b"inductive Shape where\n  | circle (r : Nat)\n  | square (side : Nat)\n"
        b"  deriving Repr\n\nclass Area (a : Type) where\n  area : a -> Nat\n\n"
        b"@[simp] private def Point.add (p q : Point) : Point :=\n"
        b"  { x := p.x + q.x, y := p.y + q.y }\n\n"
        b"protected theorem add_comm' (p q : Point) : Point.add p q = Point.add q p"
        b" := by\n  simp [Point.add, Nat.add_comm]\n\n"
        b"instance : Add Point where\n  add := Point.add\n\nend Geometry.Plane\n",
        b"def main (args : List String) : IO Unit := do\n  let n := args.length\n"
        b"  let mut total := 0\n  for a in args do\n    total := total + a.length\n"
        b'  if n == 0 then\n    IO.println "none"\n  else\n'
        b'    IO.println s!"{n} args, {total} chars"\n  return ()\n',
        b"def fib : Nat -> Nat\n  | 0 => 0\n  | 1 => 1\n  | n + 2 => fib n + fib (n + 1)\n\n"
        b"def depth (s : Shape) : Nat :=\n  match s with\n  | .circle r => r\n"
        b"  | .square side => side * side\n\n"
        b"theorem fib_pos (n : Nat) (h : 0 < n) : 0 < fib n := by\n  induction n with\n"
        b"  | zero => contradiction\n  | succ k ih =>\n    cases k\n"
        b"    \xc2\xb7 simp [fib]\n    \xc2\xb7 have := ih (by omega)\n      omega\n",
        "open Geometry in\ndef «my def» (h₁ : α → β) (xs : List α) : List β :=\n"
        "  xs.map fun x => h₁ x |>.id\n\nsection\nvariable {α : Type} [Inhabited α]\n"
        "universe u\ndef π' : Nat := 3\nexample : π' = 3 := rfl\n#eval π'\nend\n".encode(),
        b"namespace A\r\ndef one := 1\r\nend A\r\n",
        LEAN_QUEUE,
        b"def broken (x : Nat :=\nstructure where where where\ntheorem t : := by\n",
        b"",
    ],
    cs.SupportedLanguage.JS: JAVASCRIPT_SOURCES,
    cs.SupportedLanguage.PYTHON: PYTHON_SOURCES,
    cs.SupportedLanguage.TS: TYPESCRIPT_SOURCES,
    cs.SupportedLanguage.TSX: TSX_SOURCES,
}
# The repository's own sources in each language, files no snippet imitates.
# It has no C++, and C++ parses most C.
REPO_FILES: dict[str, list[str]] = {
    cs.SupportedLanguage.C: ["codebase_rag/trace/c_agent/cgr_trace_shim.c"],
    cs.SupportedLanguage.CPP: ["codebase_rag/trace/c_agent/cgr_trace_shim.c"],
    cs.SupportedLanguage.GO: [
        "codebase_rag/parsers/go_frontend/gotypes/main.go",
        "evals/oracles/go_ast.go",
        "evals/flows_corpus/go/app.go",
    ],
    cs.SupportedLanguage.JS: [
        "evals/oracles/ts_oracle/ts_ast.js",
        "evals/flows_corpus/javascript/app.js",
        "fixtures/well_known_symbols/box.js",
    ],
    cs.SupportedLanguage.PYTHON: [
        "codebase_rag/handoff.py",
        "codebase_rag/constants/ast_python.py",
        "codebase_rag/tests/test_grammar_pins.py",
        "evals/flows_corpus/python/app.py",
    ],
    # TSX parses TypeScript written without `<T>x` assertions.
    cs.SupportedLanguage.TS: ["fixtures/well_known_symbols/iterables.ts"],
    cs.SupportedLanguage.TSX: ["fixtures/well_known_symbols/iterables.ts"],
}


class Packaged(NamedTuple):
    dist: str
    crate: str


def _packaged(name: str) -> Packaged:
    compiled = COMPILED[name]
    assert compiled.dist is not None, f"{name} has no Python package"
    return Packaged(compiled.dist, compiled.crate)


def _toml(path: Path) -> dict:
    with path.open("rb") as handle:
        return tomllib.load(handle)


def _uv_package(dist: str) -> dict:
    found = [p for p in _toml(REPO_ROOT / "uv.lock")["package"] if p["name"] == dist]
    assert len(found) == 1, f"uv.lock holds {len(found)} {dist}"
    return found[0]


def _cargo_package(crate: str, lock_dir: Path = CRATE_DIR) -> dict:
    found = [p for p in _toml(lock_dir / "Cargo.lock")["package"] if p["name"] == crate]
    assert len(found) == 1, f"{lock_dir.name}/Cargo.lock holds {len(found)} {crate}"
    return found[0]


class Pin(NamedTuple):
    # A crates.io or PyPI release, or a git repository and commit.
    version: str | None
    repository: str | None
    commit: str | None


def _uv_pin(dist: str) -> Pin:
    package = _uv_package(dist)
    if (git := package["source"].get("git")) is None:
        return Pin(package["version"], None, None)
    url, _, commit = git.partition("#")
    return Pin(None, url.partition("?")[0], commit)


def _cargo_toml_pin(crate: str) -> Pin:
    spec = _toml(CRATE_DIR / "Cargo.toml")["dependencies"][crate]
    if isinstance(spec, str):
        assert spec.startswith("="), f"{crate} = {spec!r} is not an exact pin"
        return Pin(spec.removeprefix("="), None, None)
    return Pin(None, spec["git"], spec["rev"])


def _cargo_lock_pin(crate: str) -> Pin:
    package = _cargo_package(crate)
    source: str = package["source"]
    if not source.startswith("git+"):
        return Pin(package["version"], None, None)
    url, _, commit = source.removeprefix("git+").partition("#")
    return Pin(None, url.partition("?")[0], commit)


def _built_pin(name: str) -> str:
    grammar = crate_grammar(name)
    assert grammar is not None, "the extension compiles no grammars; rebuild the crate"
    return grammar.pin


def _package_module(name: str) -> ModuleType:
    """The grammar's Python package, or a skip on an install without it."""
    module = _packaged(name).dist.replace("-", "_")
    try:
        return importlib.import_module(module)
    except ImportError:
        pytest.skip(f"{module} is not installed")


def _package_language(name: str) -> Language:
    """The grammar as its Python package gives it, or a skip without one."""
    return Language(getattr(_package_module(name), COMPILED[name].entry)())


def _crate(name: str) -> Language:
    language = crate_language(name)
    assert language is not None, "the extension compiles no grammars; rebuild the crate"
    return language


def _sources(name: str) -> Iterator[tuple[str, bytes]]:
    for index, source in enumerate(SOURCES[name]):
        yield f"snippet {index}", source
    for rel in REPO_FILES.get(name, []):
        yield rel, (REPO_ROOT / rel).read_bytes()


def _parse(language: Language, source: bytes) -> Node:
    return Parser(language).parse(source).root_node


def _crate_highlights(name: str) -> str:
    """The query the loader builds from the crate alone: the grammar's own,
    then cgr's additions where it has a file for the language. Lean's crate
    packages no queries and cgr adds none, so Lean has no highlights query:
    its modifiers and attributes are read from the tree."""
    own = Path(parser_loader.__file__).parent / "queries" / "highlights" / f"{name}.scm"
    query = crate_grammar(name).highlights
    if not own.exists():
        return query
    additions = own.read_text(encoding="utf-8")
    return f"{query}\n{additions}" if query else additions


def test_the_extension_compiles_the_grammars() -> None:
    # cgr requires a cgr-graph-rs with them; a checkout builds its own.
    assert hasattr(rust_extension(), cs.EG_RUST_GRAMMAR), (
        "cgr_graph_rs has no Grammar; rebuild the crate"
    )


class TestPins:
    """One release or commit per grammar, wherever it is pinned."""

    def test_the_crate_compiles_exactly_these_grammars(self) -> None:
        dependencies = _toml(CRATE_DIR / "Cargo.toml")["dependencies"]
        grammar_crates = {
            crate
            for crate in dependencies
            if crate.startswith("tree-sitter-") and crate not in RUNTIME_CRATES
        }
        assert grammar_crates == {c.crate for c in COMPILED.values()}
        names = getattr(rust_extension(), cs.EG_RUST_GRAMMAR).NAMES
        assert sorted(names) == sorted(COMPILED)

    @pytest.mark.parametrize("name", PACKAGED)
    def test_uv_lock_cargo_and_the_built_crate_agree(self, name: str) -> None:
        dist, crate = _packaged(name)
        uv, toml, lock = _uv_pin(dist), _cargo_toml_pin(crate), _cargo_lock_pin(crate)
        assert uv == toml == lock, (
            f"{name}: uv.lock has {uv}, Cargo.toml {toml}, Cargo.lock {lock}; "
            f"the Python package and the crate move together, {BUMP_GUIDE}"
        )
        assert _built_pin(name) == (uv.version or uv.commit), (
            f"the installed cgr_graph_rs compiled {name} from {_built_pin(name)}, "
            f"not {uv}; rebuild the crate, or {BUMP_GUIDE}"
        )

    @pytest.mark.parametrize("name", PACKAGED)
    def test_a_fork_and_its_python_package_have_one_version(self, name: str) -> None:
        # A fork's release number is what treesitter-full pins, so a PyPI
        # resolution finds the release the fork branched from.
        dist, crate = _packaged(name)
        assert _uv_package(dist)["version"] == _cargo_package(crate)["version"]

    @pytest.mark.parametrize("name", PACKAGED)
    def test_treesitter_full_pins_it_exactly(self, name: str) -> None:
        dist = _packaged(name).dist
        extra = _toml(REPO_ROOT / "pyproject.toml")["project"]["optional-dependencies"]
        found = [
            Requirement(r)
            for r in extra["treesitter-full"]
            if Requirement(r).name == dist
        ]
        assert len(found) == 1, f"treesitter-full lists {dist} {len(found)} times"
        specifiers = [(s.operator, s.version) for s in found[0].specifier]
        assert specifiers == [("==", _uv_package(dist)["version"])], (
            f"treesitter-full must pin {dist} exactly, so a PyPI install cannot "
            f"float away from the grammar compiled into cgr-graph-rs; {BUMP_GUIDE}"
        )

    def test_the_base_install_pins_pythons_exactly(self) -> None:
        # Python's grammar is a base dependency too, so an install without the
        # extra must not float away from the compiled one either.
        dist = _packaged(cs.SupportedLanguage.PYTHON).dist
        base = _toml(REPO_ROOT / "pyproject.toml")["project"]["dependencies"]
        found = [Requirement(r) for r in base if Requirement(r).name == dist]
        specifiers = [(s.operator, s.version) for r in found for s in r.specifier]
        assert specifiers == [("==", _uv_package(dist)["version"])], BUMP_GUIDE

    @pytest.mark.parametrize("name", PACKAGED)
    def test_the_installed_python_package_is_the_locked_one(self, name: str) -> None:
        dist = _packaged(name).dist
        try:
            installed = importlib.metadata.distribution(dist)
        except importlib.metadata.PackageNotFoundError:
            pytest.skip(f"{dist} is not installed")
        pin = _uv_pin(dist)
        if pin.commit is None:
            assert installed.version == pin.version
            return
        origin = json.loads(installed.read_text("direct_url.json") or "{}")
        assert (origin.get("url"), origin.get("vcs_info", {}).get("commit_id")) == (
            pin.repository,
            pin.commit,
        ), f"{dist} is installed from {origin}, not the fork uv.lock pins"


class TestFingerprints:
    """The same grammar, not only the same version (an ABI can differ)."""

    @pytest.mark.parametrize("name", PACKAGED)
    def test_the_python_package_is_the_grammar_the_crate_compiles(
        self, name: str
    ) -> None:
        package = _package_language(name)
        native = native_fingerprint(crate_grammar(name))
        assert grammar_fingerprint(package) == native, (
            f"{name}: the Python package's grammar differs from the crate's; "
            f"{BUMP_GUIDE}"
        )

    @pytest.mark.parametrize("name", sorted(COMPILED))
    def test_py_tree_sitter_reads_the_compiled_grammar_as_the_crate_does(
        self, name: str
    ) -> None:
        native = native_fingerprint(crate_grammar(name))
        assert grammar_fingerprint(_crate(name)) == native
        assert native.node_kind_count > 0
        assert native.field_count > 0

    @pytest.mark.parametrize("name", PACKAGED)
    def test_the_highlights_query_is_the_python_packages(self, name: str) -> None:
        assert crate_grammar(name).highlights == _package_module(name).HIGHLIGHTS_QUERY

    def test_a_different_grammar_has_a_different_fingerprint(self) -> None:
        fingerprints = {
            name: grammar_fingerprint(_crate(name)).digest for name in COMPILED
        }
        assert len(set(fingerprints.values())) == len(COMPILED)
        try:
            import tree_sitter_rust
        except ImportError:
            return
        rust = grammar_fingerprint(Language(tree_sitter_rust.language()))
        assert rust.digest not in fingerprints.values()

    def test_a_missing_name_is_marked_apart_from_an_empty_one(self) -> None:
        assert crate_grammars._name_bytes(None) != crate_grammars._name_bytes("")
        assert crate_grammars._name_bytes("é") == b"\x00\x00\x00\x02\xc3\xa9"


class TestBothRuntimes:
    """One source parsed by py-tree-sitter and by the crate, node for node."""

    @pytest.mark.parametrize("name", sorted(COMPILED))
    def test_the_compiled_grammar_parses_alike_on_both(self, name: str) -> None:
        grammar = crate_grammar(name)
        language = _crate(name)
        compared = 0
        for label, source in _sources(name):
            python = describe(_parse(language, source))
            assert grammar.describe(source) == python, f"{name}, {label}"
            compared += len(python)
        assert compared > 1_000

    @pytest.mark.parametrize("name", PACKAGED)
    def test_the_python_package_parses_as_the_compiled_grammar(self, name: str) -> None:
        package = _package_language(name)
        for label, source in _sources(name):
            assert describe(_parse(package, source)) == crate_grammar(name).describe(
                source
            ), f"{name}, {label}"

    def test_the_samples_reach_error_recovery(self) -> None:
        # Recovery is where two copies of a grammar would part first.
        for name in COMPILED:
            roots = [_parse(_crate(name), source) for _, source in _sources(name)]
            assert any(root.has_error for root in roots), name


class TestCrateOnly:
    """A grammar with no Python package: one release, and one runtime."""

    @pytest.mark.parametrize("name", CRATE_ONLY)
    def test_cargo_both_locks_and_the_built_crate_agree(self, name: str) -> None:
        crate = COMPILED[name].crate
        toml, lock = _cargo_toml_pin(crate), _cargo_lock_pin(crate)
        assert toml == lock, f"{name}: Cargo.toml has {toml}, Cargo.lock {lock}"
        assert toml.version is not None, f"{crate} must be a crates.io release"
        assert _built_pin(name) == toml.version, (
            f"the installed cgr_graph_rs compiled {name} from {_built_pin(name)}, "
            f"not {toml.version}; rebuild the crate"
        )
        fuzz = _cargo_package(crate, FUZZ_DIR)
        main = _cargo_package(crate)
        assert (fuzz["version"], fuzz["checksum"]) == (
            main["version"],
            main["checksum"],
        ), "the fuzz workspace locks another release; cargo update it too"

    @pytest.mark.parametrize("name", CRATE_ONLY)
    def test_no_python_package_is_pinned_for_it(self, name: str) -> None:
        # Nothing on PyPI holds this grammar, so nothing may be named as if
        # it did: a package that later takes the name would be a stranger's.
        packages = {
            package["name"] for package in _toml(REPO_ROOT / "uv.lock")["package"]
        }
        project = _toml(REPO_ROOT / "pyproject.toml")["project"]
        declared = {
            Requirement(requirement).name
            for requirements in (
                project["dependencies"],
                *project["optional-dependencies"].values(),
            )
            for requirement in requirements
        }
        for candidate in (f"tree-sitter-{name}", COMPILED[name].crate):
            assert candidate not in packages, f"uv.lock holds {candidate}"
            assert candidate not in declared, f"pyproject.toml names {candidate}"

    def test_one_tree_sitter_runtime_is_compiled(self) -> None:
        # Cargo allows one crate per `links` value, and every tree-sitter
        # runtime declares `links = "tree-sitter"`. tree-sitter-lean4 0.3.0
        # names the 0.25 runtime; a path crate with that name and version
        # stands in for it, so the lock holds one runtime Cargo fetched and
        # one stand-in it did not.
        for lock_dir in (CRATE_DIR, FUZZ_DIR):
            runtimes = [
                package
                for package in _toml(lock_dir / "Cargo.lock")["package"]
                if package["name"] == "tree-sitter"
            ]
            fetched = [package for package in runtimes if "source" in package]
            local = [package for package in runtimes if "source" not in package]
            assert len(fetched) == 1, f"{lock_dir.name}: {fetched}"
            assert len(local) == 1, f"{lock_dir.name}: {local}"
            assert "dependencies" not in local[0], local[0]
            shim = _toml(SHIM_DIR / "Cargo.toml")["package"]
            assert (local[0]["name"], local[0]["version"]) == (
                shim["name"],
                shim["version"],
            )

    def test_the_stand_in_is_no_runtime(self) -> None:
        manifest = _toml(SHIM_DIR / "Cargo.toml")
        package = manifest["package"]
        assert "links" not in package, "the stand-in must not claim the C library"
        assert "build" not in package
        assert not (SHIM_DIR / "build.rs").exists()
        assert not manifest.get("dependencies")
        assert not manifest.get("build-dependencies")
        assert package["publish"] is False
        sources = sorted(path.name for path in (SHIM_DIR / "src").iterdir())
        assert sources == ["lib.rs"]
        lines = (SHIM_DIR / "src" / "lib.rs").read_text(encoding="utf-8").splitlines()
        code = "\n".join(line for line in lines if not line.lstrip().startswith("//"))
        assert "extern" not in code
        assert "ts_" not in code
        assert "unsafe" not in code
        assert "#[repr(transparent)]" in code

    @pytest.mark.parametrize(
        ("manifest", "path"),
        [
            (CRATE_DIR / "Cargo.toml", "shims/tree-sitter-0.25"),
            (FUZZ_DIR / "Cargo.toml", "../shims/tree-sitter-0.25"),
        ],
    )
    def test_each_workspace_root_patches_the_runtime_in(
        self, manifest: Path, path: str
    ) -> None:
        # Cargo reads `[patch]` from a workspace's root alone, and the fuzz
        # targets are a workspace of their own.
        patch_table = _toml(manifest).get("patch", {}).get("crates-io", {})
        assert patch_table == {"tree-sitter": {"path": path}}
        assert (manifest.parent / path).resolve() == SHIM_DIR.resolve()

    @pytest.mark.parametrize("name", CRATE_ONLY)
    def test_the_grammar_asks_for_nothing_but_the_stand_in(self, name: str) -> None:
        package = _cargo_package(COMPILED[name].crate)
        shim = _toml(SHIM_DIR / "Cargo.toml")["package"]["version"]
        assert sorted(package["dependencies"]) == ["cc", f"tree-sitter {shim}"]

    @pytest.mark.parametrize("name", CRATE_ONLY)
    def test_it_is_loaded_from_the_crate(self, name: str) -> None:
        assert name in cs.CRATE_GRAMMAR_LANGUAGES, (
            f"{name} has no Python package, so the crate is its only grammar"
        )


class TestLoader:
    """Where the parser loader takes each compiled grammar from."""

    @pytest.fixture(autouse=True)
    def fresh_store(self) -> Iterator[None]:
        parser_loader._reset_parser_cache()
        with patch.dict(parser_loader._loader_cache, clear=True):
            yield
        parser_loader._reset_parser_cache()

    @pytest.mark.parametrize("name", sorted(cs.CRATE_GRAMMAR_LANGUAGES))
    def test_c_and_cpp_come_from_the_crate(self, name: str) -> None:
        parsers, queries = parser_loader.load_parsers()
        crate = _crate(name)
        # Equal Language objects hold one grammar in memory: the crate's.
        assert queries[name][cs.QUERY_LANGUAGE] == crate
        assert parsers[name].language == crate
        try:
            package = importlib.import_module(cs.TREE_SITTER_MODULE_PREFIX + name)
        except ImportError:
            return
        assert queries[name][cs.QUERY_LANGUAGE] != Language(package.language())

    @pytest.mark.parametrize("name", sorted(cs.CRATE_GRAMMAR_LANGUAGES))
    def test_c_and_cpp_load_without_any_grammar_package(self, name: str) -> None:
        with patch.object(parser_loader, "_import_pip_grammar", return_value=None):
            assert parser_loader.grammar_installed(name)
            assert name not in parser_loader.missing_grammars()
            _, queries = parser_loader.load_parsers()
            assert queries[name][cs.QUERY_LANGUAGE] == _crate(name)

    @pytest.mark.parametrize("name", sorted(cs.CRATE_GRAMMAR_LANGUAGES))
    def test_the_highlights_query_is_the_crates_without_the_package(
        self, name: str
    ) -> None:
        real = importlib.import_module

        def no_grammar_package(module: str, *args: str | None) -> ModuleType:
            if module.startswith(cs.TREE_SITTER_MODULE_PREFIX):
                raise ImportError(module)
            return real(module, *args)

        with patch.object(parser_loader.importlib, "import_module", no_grammar_package):
            expected = _crate_highlights(name)
            assert parser_loader._highlights_source(name) == expected
            _, queries = parser_loader.load_parsers()
            assert (queries[name][cs.QUERY_HIGHLIGHTS] is not None) == bool(expected)
            assert bool(expected) == (name in cs.C_FAMILY_LANGUAGES)

    def test_an_extension_without_grammars_gives_no_c_rather_than_upstreams(
        self,
    ) -> None:
        # No fallback to a Python package: a PyPI install's would be the
        # unpatched upstream grammar, the very difference this removes.
        with patch.object(crate_grammars, "rust_extension", return_value=None):
            assert parser_loader._get_language_library(cs.SupportedLanguage.C) is None
            assert not parser_loader.grammar_installed(cs.SupportedLanguage.C)

    @pytest.mark.usefixtures("no_engine_preview", "engine_lists_nothing")
    def test_a_language_python_indexes_stays_on_its_package(self) -> None:
        # On a build that compiles JavaScript in, for a port under way, and
        # does not list it.
        package = _package_language(cs.SupportedLanguage.JS)
        _, queries = parser_loader.load_parsers()
        language = queries[cs.SupportedLanguage.JS][cs.QUERY_LANGUAGE]
        assert language == package
        assert language != _crate(cs.SupportedLanguage.JS)

    @pytest.mark.usefixtures("no_engine_preview")
    @pytest.mark.parametrize(
        "name", sorted(cs.JS_TS_LANGUAGES | {cs.SupportedLanguage.PYTHON})
    )
    def test_a_language_the_engine_lists_takes_the_crates(self, name: str) -> None:
        # Whichever engine indexes it in this run: the tests of Python's
        # engine and the edit tools parse as the Rust engine does.
        _, queries = parser_loader.load_parsers()
        assert queries[cs.SupportedLanguage(name)][cs.QUERY_LANGUAGE] == _crate(name)

    @pytest.mark.usefixtures("no_engine_preview", "engine_lists_nothing")
    def test_python_stays_on_its_package_until_the_engine_reads_it(self) -> None:
        python = cs.SupportedLanguage.PYTHON
        _, queries = parser_loader.load_parsers()
        language = queries[python][cs.QUERY_LANGUAGE]
        # The package's, with its scanner repaired: neither the package's own
        # nor the compiled one, whose scanner is repaired as well.
        assert language != _crate(python)
        assert language != _package_language(python)
        assert grammar_fingerprint(language) == grammar_fingerprint(_crate(python))

    def test_a_preview_of_python_takes_the_crates(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        python = cs.SupportedLanguage.PYTHON
        monkeypatch.setattr(index_engine, "PREVIEW", frozenset({python}))
        _, queries = parser_loader.load_parsers()
        # Bounded where it is compiled in, so not a copy of a copy.
        assert queries[python][cs.QUERY_LANGUAGE] == _crate(python)

    @pytest.mark.parametrize("name", sorted(cs.C_FAMILY_LANGUAGES))
    def test_a_commented_macro_keeps_the_function_after_it(self, name: str) -> None:
        parsers, _ = parser_loader.load_parsers()
        root = parsers[name].parse(COMMENTED_MACRO).root_node
        assert not root.has_error, str(root)
        assert [child.type for child in root.named_children] == [
            "preproc_function_def",
            "function_definition",
        ]
