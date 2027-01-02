"""The edges a JS/TS call writes on the Rust engine against Python's call pass.

docs/reports/PHASE4_JSTS.md, step 7, part 3d: once what a call calls is known,
`CallProcessor._ingest_call_node` writes its edges from the caller: a CALLS to
each definition of the name it can reach, an INSTANTIATES to a class and a
CALLS to its constructor, the overrides `this.run()` can run below the class,
the one class that implements an interface, a function called through `.call`,
one named by an import made at run time or found by the TypeScript compiler.
Each says where the call stands, what it passes and how sure its target is.
The engine writes the same of its own index and trees
(`js_ts_engine.js_ts_call_edges`).

As `test_js_ts_engine_callees.py` does for what a call calls, these tests
record what Python wrote for every call of every JS/TS file, then ask the
engine for the same calls in the same order and hold its edges to Python's.
The functions passed to the call are the last of its edges (part 4a); what
follows one through parameters and returns is the next part's, and Python
follows none here.
"""

from __future__ import annotations

import os
import random
import re
from collections.abc import Callable, Mapping
from copy import deepcopy
from pathlib import Path
from typing import Concatenate, NamedTuple

import pytest
from tree_sitter import Node

from codebase_rag import constants as cs
from codebase_rag import engine_frame, js_ts_engine
from codebase_rag import exceptions as ex
from codebase_rag.config import settings
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.call_processor import CallProcessor, _CallScanContext
from codebase_rag.parsers.frontends.protocol import CallSiteKey, SemanticFacts
from codebase_rag.parsers.ts_frontend import frontend as ts
from codebase_rag.parsers.ts_frontend.bindings import _token
from codebase_rag.tests.js_ts_calls_harness import (
    PROJECT,
    Compiled,
    Indexed,
    Recorder,
    damaged,
    written_repo,
)
from codebase_rag.tests.js_ts_edges_corpus import (
    EDGES_LIBRARY,
    generated_edge_sources,
)
from codebase_rag.tests.js_ts_engine_corpus import written_snippets
from codebase_rag.tests.test_js_ts_engine_compiler_links import (
    _answering,
    _at,
    _declared,
    _nodes,
    _Point,
)
from codebase_rag.types_defs import (
    JsTsCallEdge,
    JsTsCallEdges,
    JsTsCallsQuery,
    JsTsCompilerCalls,
    PropertyDict,
    PropertyValue,
)

_SHOWN = 10
_SEEDS = (4501, 4502, 4503)
_GENERATED = 90
_DAMAGED = 260
_GRAMMARS = {
    ".ts": cs.SupportedLanguage.TS,
    ".tsx": cs.SupportedLanguage.TSX,
    ".js": cs.SupportedLanguage.JS,
    ".jsx": cs.SupportedLanguage.JS,
    ".mjs": cs.SupportedLanguage.JS,
}
_DECLARING = frozenset(
    {
        "arrow_function",
        "class",
        "class_declaration",
        "abstract_class_declaration",
        "interface_declaration",
        "function_declaration",
        "function_expression",
        "function_signature",
        "method_definition",
        "method_signature",
    }
)
_CALLING = frozenset({"call_expression", "new_expression"})
_RENDERING = frozenset({"jsx_opening_element", "jsx_self_closing_element"})
_EXPRESSIONS = _CALLING | {"identifier", "member_expression", "this"}
# What follows a function passed to a call through parameters and returns
# (part 4b).
_FOLLOWED = ("_collect_callable_flow", "_ingest_callable_param_calls")


def _placed(node: Node) -> tuple[int, int, str]:
    return node.start_byte, node.end_byte, node.type


class _Edges:
    """The ingestor of one call: what `_emit_rel` hands it."""

    def __init__(self) -> None:
        self.written: list[JsTsCallEdge] = []

    def ensure_node_batch(self, label: str, properties: PropertyDict) -> None:
        raise AssertionError(f"a call wrote a node: {label} {properties}")

    def ensure_relationship_batch(
        self,
        from_spec: tuple[str, str, PropertyValue],
        rel_type: str,
        to_spec: tuple[str, str, PropertyValue],
        properties: PropertyDict | None = None,
    ) -> None:
        label, _, qualified_name = to_spec
        self.written.append(
            JsTsCallEdge(
                str(rel_type), str(label), str(qualified_name), dict(properties or {})
            )
        )

    def flush_all(self) -> None:
        raise AssertionError("a call flushed the graph")


def _but_for[**P](
    own: CallProcessor, original: Callable[Concatenate[CallProcessor, P], None]
) -> Callable[Concatenate[CallProcessor, P], None]:
    """The method, which does nothing for `own`."""

    def run(processor: CallProcessor, *args: P.args, **kwargs: P.kwargs) -> None:
        if processor is not own:
            original(processor, *args, **kwargs)

    return run


class _Recorder(Recorder):
    """What the call pass wrote of each call of a run's JS/TS files, by
    module, in the order it read them."""

    def __init__(self, updater: GraphUpdater) -> None:
        super().__init__(updater)
        self.asked: dict[str, list[JsTsCallsQuery]] = {}
        self.answers: dict[str, list[list[JsTsCallEdges]]] = {}
        self.compiler: JsTsCompilerCalls | None = None
        self.waiting: list[str] = []

    def note(self, ctx: _CallScanContext, call: Node, answer: JsTsCallEdges) -> None:
        caller = JsTsCallsQuery(
            _placed(ctx.caller_node), ctx.caller_qn, ctx.class_context, []
        )
        asked = self.asked.setdefault(ctx.module_qn, [])
        answers = self.answers.setdefault(ctx.module_qn, [])
        if not asked or asked[-1][:-1] != caller[:-1]:
            asked.append(caller)
            answers.append([])
        asked[-1].calls.append(_placed(call))
        answers[-1].append(answer)

    def patch(self, patch: pytest.MonkeyPatch) -> None:
        super().patch(patch)
        # Under `--engine-mode both` other updaters run beside this one.
        own = self.updater.factory.call_processor
        bindings = self.updater.factory.import_processor.ts_bindings
        read_call = CallProcessor._ingest_call_node

        def written(
            processor: CallProcessor, ctx: _CallScanContext, call_node: Node
        ) -> None:
            if processor is not own or not ctx.is_js_ts:
                read_call(processor, ctx, call_node)
                return
            if self.compiler is None:
                self.compiler = bindings.calls() or JsTsCompilerCalls()
            edges, ingestor = _Edges(), processor.ingestor
            processor.ingestor = edges
            self.waiting = []
            try:
                read_call(processor, ctx, call_node)
            finally:
                processor.ingestor = ingestor
            self.note(ctx, call_node, JsTsCallEdges(edges.written, self.waiting))

        patch.setattr(CallProcessor, "_ingest_call_node", written)
        patch.setattr(
            own, "_note_unresolved", lambda _, name: self.waiting.append(name)
        )
        for name in _FOLLOWED:
            patch.setattr(
                CallProcessor, name, _but_for(own, getattr(CallProcessor, name))
            )


class Read(Indexed[_Recorder]):
    """An indexed repository with the edges each JS/TS call writes, Python's
    and the engine's."""

    def __init__(self, repo: Path, scratch: Path) -> None:
        super().__init__(repo, scratch, _Recorder)

    def of(self, caller: str) -> tuple[str, ...]:
        """What each call of a caller writes, as the corners spell it."""
        module_qn = next(
            module
            for module, asked in self.python.asked.items()
            if any(query.qualified_name == f"{PROJECT}.{caller}" for query in asked)
        )
        text = (self.repo / self.paths[module_qn]).read_bytes()
        return tuple(
            f"{text[start:end].decode()}: {_shown(answer)}"
            for query, answers in zip(
                self.python.asked[module_qn],
                self.python.answers[module_qn],
                strict=True,
            )
            if query.qualified_name == f"{PROJECT}.{caller}"
            for (start, end, _), answer in zip(query.calls, answers, strict=True)
        )

    def engine(self) -> dict[str, list[list[JsTsCallEdges | None] | None]]:
        return js_ts_engine.js_ts_call_edges(
            self.linked, self.python.asked, self.python.compiler
        )


_WRITTEN = {
    cs.RelationshipType.CALLS: "",
    cs.RelationshipType.INSTANTIATES: "new ",
    cs.RelationshipType.REFERENCES: "&",
}
_SURE = {
    cs.EdgeResolution.EXACT: "",
    cs.EdgeResolution.OVERLOAD: " +",
    cs.EdgeResolution.HEURISTIC: " ~",
}


def _shown(call: JsTsCallEdges) -> str:
    """A CALLS by its target alone, a construction as `new`, a reference as
    `&`; ` +` for one of several overloads, ` ~` for a guess. Python writes a
    function passed in place twice, and it is shown once."""
    edges = [
        f"{_WRITTEN[cs.RelationshipType(edge.rel_type)]}"
        f"{edge.qualified_name.removeprefix(f'{PROJECT}.')}"
        f"{_SURE[cs.EdgeResolution(edge.properties[cs.KEY_RESOLUTION])]}"
        for edge in _ordered(call).edges
    ]
    return ", ".join(dict.fromkeys(edges)) or "-"


def _ordered(edges: JsTsCallEdges) -> JsTsCallEdges:
    """Python goes through the overrides of a `this.run()` as a set."""
    return edges._replace(edges=sorted(edges.edges, key=repr))


class Size(NamedTuple):
    """How many calls were compared, and how many edges they write."""

    calls: int
    edges: int


def _differences(
    where: str,
    query: JsTsCallsQuery,
    python: list[JsTsCallEdges],
    engine: list[JsTsCallEdges | None] | None,
) -> list[str]:
    if engine is None:
        return [f"{where} {query[:-1]}: the engine does not know the caller"]
    return [
        f"{where} {query.qualified_name} {call}\n  - {ours}\n  + {found}"
        for call, ours, found in zip(query.calls, python, engine, strict=True)
        if found is None or _ordered(ours) != _ordered(found)
    ]


def _assert_same(read: Read) -> Size:
    engine = read.engine()
    differences: list[str] = []
    calls = edges = 0
    for module_qn, asked in read.python.asked.items():
        for query, python, found in zip(
            asked, read.python.answers[module_qn], engine[module_qn], strict=True
        ):
            calls += len(python)
            edges += sum(len(call.edges) for call in python)
            differences += _differences(read.paths[module_qn], query, python, found)
    assert not differences, (
        f"{len(differences)} calls write other edges, Python's as - and the "
        f"engine's as +; the first {_SHOWN}:\n" + "\n".join(differences[:_SHOWN])
    )
    return Size(calls, edges)


class Corner(NamedTuple):
    """Files, and what each call of some of their callers writes."""

    files: Mapping[str, str]
    edges: Mapping[str, tuple[str, ...]]


_KIT = """\
export class Widget { render() {} drop() {} }
export class Gadget extends Widget { render() {} }
export class Box<T> {
  held: T[];
  get(): T { return this.held[0]; }
  name(): string { return ""; }
}
"""

CORNERS: dict[str, Corner] = {
    # Each class of one name is built by its own constructor; a class without one
    # is only built.
    "a_construction_builds_the_class_and_runs_its_constructor": Corner(
        {
            "a.js": (
                "class Plain {}\n"
                "class Base { constructor() {} }\n"
                "class Below extends Base { constructor() { super(); } }\n"
                "if (x) { class Twin { constructor() {} } } else { class Twin { constructor() {} } }\n"
                "function f() { new Plain(); new Base(); new Below(); new Twin(); new Gone(); }\n"
            ),
        },
        {
            "a.f": (
                "new Plain(): new a.Plain",
                "new Base(): a.Base.constructor, new a.Base",
                "new Below(): a.Below.constructor, new a.Below",
                "new Twin(): a.Twin.constructor +, a.Twin@4.constructor +, new a.Twin +, new a.Twin@4 +",
                "new Gone(): -",
            ),
            "a.Below.constructor": ("super(): -",),
        },
    ),
    # `this.run()` runs what the class has or inherits, and each override below
    # it, on the side the call stands on. An abstract member never runs, and a
    # function in the method has a `this` of its own.
    "this_runs_the_class_s_member_or_an_override": Corner(
        {
            "a.ts": (
                "abstract class Shape {\n"
                "  abstract area(): number;\n"
                "  draw() { this.area(); this.name(); }\n"
                "  name() { return () => this.draw(); }\n"
                "  static make() { this.name(); }\n"
                "  static name() {}\n"
                "}\n"
                "class Square extends Shape { area() { return 1; } static name() {} }\n"
                "class Round extends Square { area() { return 2; } name() { function f() { this.area(); } return f; } }\n"
                "class Other { area() { this.gone(); this.area.call(this); } }\n"
            ),
        },
        {
            "a.Shape.draw": (
                "this.area(): a.Round.area, a.Shape.area, a.Square.area",
                "this.name(): a.Round.name, a.Shape.name",
            ),
            "a.Shape.name": ("this.draw(): a.Shape.draw",),
            "a.Shape.make": ("this.name(): a.Shape.name@6, a.Square.name",),
            "a.Round.name.f": ("this.area(): -",),
            "a.Other.area": (
                "this.gone(): -",
                "this.area.call(this): -",
            ),
        },
    ),
    # Nor does a member that an interface or an object type declares: it is what
    # the call names, written once, and only an override below it runs.
    "an_interface_s_member_never_runs_itself": Corner(
        {
            "a.ts": (
                "interface Shape { area(): number; name(): string }\n"
                "type Tag = { text(): string };\n"
                "class Square extends Shape { draw() { this.area(); this.name(); } }\n"
                "class Round extends Square { name() { return ''; } }\n"
                "class Label extends Tag { draw() { this.text(); } }\n"
            ),
        },
        {
            "a.Square.draw": (
                "this.area(): a.Shape.area",
                "this.name(): a.Round.name, a.Shape.name",
            ),
            "a.Label.draw": ("this.text(): a.Tag.text",),
        },
    ),
    # Where one class alone implements the interface, its member runs too; of two,
    # neither is known.
    "an_interface_s_member_runs_its_one_class_s": Corner(
        {
            "a.ts": (
                "interface Lone { run(): void; stop(): void }\n"
                "interface Many { run(): void }\n"
                "class Only implements Lone { run() {} }\n"
                "class One implements Many { run() {} }\n"
                "class Two implements Many { run() {} }\n"
                "function f(a: Lone, b: Many) { a.run(); a.stop(); b.run(); }\n"
            ),
        },
        {
            "a.f": (
                "a.run(): a.Lone.run, a.Only.run",
                "a.stop(): a.Lone.stop",
                "b.run(): a.Many.run",
            ),
        },
    ),
    # A function expression with a name of its own on a prototype is the class's
    # member and that name's function.
    "a_function_registered_twice_is_reached_by_both_names": Corner(
        {
            "old.js": (
                "function View() {}\n"
                "View.prototype.lookup = function lookup() {};\n"
                "View.prototype.render = function draw() { this.lookup(); };\n"
                "function f() { new View().lookup(); new View().render(); }\n"
            ),
        },
        {
            "old.draw": ("this.lookup(): old.View.lookup, old.lookup",),
            "old.f": (
                "new View(): old.View",
                "new View().lookup(): old.View.lookup, old.lookup",
                "new View(): old.View",
                "new View().render(): old.View.render",
            ),
        },
    ),
    # A CALLS goes to each the name can mean: every overload written, but the side
    # the receiver is on, and in a named function expression that expression
    # alone.
    "one_name_has_several_definitions": Corner(
        {
            "a.ts": (
                "function run() {}\n"
                "function run() {}\n"
                "class Kit { static make() {} make() {} }\n"
                "const go = function run() { run(); };\n"
                "function f(kit: Kit, any: any) { run(); Kit.make(); kit.make(); (any as Kit).make(); (Kit as any).make(); new Kit().make(); }\n"
                "function g(Kit) { Kit.make(); }\n"
                "function h() { const Kit = class { static make() {} }; Kit.make(); }\n"
            ),
            "m.js": (
                "function run() {}\n"
                "module.exports = { run() {} };\n"
                "function f() { run(); }\n"
            ),
            "n.js": (
                'const { run } = require("./m"), m = require("./m");\n'
                "function f() { run(); m.run(); }\n"
            ),
            "two.js": (
                "module.exports = { run() {} };\n"
                "module.exports = { run() {} };\n"
                "run();\n"
                "function work() {}\n"
                "list.push(function work() { work(); });\n"
            ),
        },
        {
            "a.f": (
                "run(): a.run +, a.run@2 +",
                "Kit.make(): a.Kit.make",
                "kit.make(): a.Kit.make@3",
                "(any as Kit).make(): a.Kit.make@3",
                "(Kit as any).make(): -",
                "new Kit(): new a.Kit",
                "new Kit().make(): a.Kit.make@3",
            ),
            "a.g": ("Kit.make(): a.Kit.make +, a.Kit.make@3 +",),
            "a.h": ("Kit.make(): a.Kit.make ~",),
            "a.go": ("run(): a.go",),
            "m.f": ("run(): m.run",),
            "n.f": (
                "run(): m.run +, m.run@2 +",
                "m.run(): m.run +, m.run@2 +",
            ),
            "two": (
                "run(): -",
                "list.push(function work() { work(); }): &two.work@5",
            ),
            "two.work@5": ("work(): two.work@5",),
        },
    ),
    # One in parentheses, the last of a sequence, or a branch, which may not be
    # the one that runs. The plain unnamed one is found by its place, as any name
    # is.
    "a_function_is_called_where_it_is_written": Corner(
        {
            "a.js": (
                "function plain() {}\n"
                "function f() {\n"
                "  (function named() {})();\n"
                "  (0, function last() {})();\n"
                "  (function () {})();\n"
                "  (function bare() {}).call(this);\n"
                "  (x ? function one() {} : plain)();\n"
                "  (x || (() => 1))();\n"
                "  (/* why */ function noted() {})();\n"
                "  ((function () {}))();\n"
                "  (x + function sum() {})();\n"
                "  (0, function () {})();\n"
                "  (x ? (0, function last2() {}) : plain)();\n"
                "}\n"
            ),
            "b.ts": (
                "function f() { (function cast() {} as any)(); (function sure() {})!(); }\n"
            ),
        },
        {
            "a.f": (
                "(function named() {})(): a.f.named",
                "(0, function last() {})(): a.f.last",
                "(function () {})(): a.f.iife_func_4_3",
                "(function bare() {}).call(this): -",
                "(x ? function one() {} : plain)(): &a.f.one",
                "(x || (() => 1))(): &a.f.anonymous_7_9",
                "(/* why */ function noted() {})(): a.f.noted",
                "((function () {}))(): a.f.anonymous_9_4",
                "(x + function sum() {})(): -",
                "(0, function () {})(): a.f.anonymous_11_6",
                "(x ? (0, function last2() {}) : plain)(): &a.f.last2",
            ),
            "b.f": (
                "(function cast() {} as any)(): b.f.cast",
                "(function sure() {})!(): b.f.sure",
            ),
        },
    ),
    # `run.call(this)` runs the function `run` is where the call stands, when it
    # can be no other; `bind` runs nothing.
    "a_function_is_called_through_its_own_method": Corner(
        {
            "a.js": (
                "function run() {}\n"
                "const go = () => 1;\n"
                "let many = () => 1;\n"
                "many = 2;\n"
                "function f() { run.call(this); run.apply(this, []); go.call(1); many.call(1); run.bind(this)(); (run).call(1); }\n"
                "function g(run) { run.call(1); }\n"
                "function h() { const two = () => 1; if (x) { const two = () => 2; two.call(1); } }\n"
            ),
        },
        {
            "a.f": (
                "run.call(this): a.run",
                "run.apply(this, []): a.run",
                "go.call(1): a.go",
                "many.call(1): -",
                "run.bind(this): -",
                "run.bind(this)(): a.run",
                "(run).call(1): a.run",
            ),
            "a.g": ("run.call(1): -",),
            "a.h": ("two.call(1): -",),
        },
    ),
    # Its own name means it in its body alone, unless a parameter or a variable
    # there takes the name.
    "a_function_expression_calls_itself": Corner(
        {
            "a.js": (
                "const first = function work() { work(); (work)(); [1].map(() => work()); };\n"
                "const second = function work(work) { work(); };\n"
                "const third = function work() { const work = 1; work(); };\n"
                "work();\n"
                "function f() { let four = function own() {}; four = null; four(); }\n"
            ),
        },
        {
            "a.f": ("four(): a.f.four",),
            "a": ("work(): -",),
            "a.first": (
                "work(): a.first",
                "(work)(): -",
                "[1].map(() => work()): &a.first.anonymous_0_58",
                "work(): a.first",
            ),
            "a.second": ("work(): -",),
            "a.third": ("work(): -",),
        },
    ),
    # `const run = build()` holds what every return of `build` names in its own
    # body; a known factory whose result is unknown reaches nothing, whatever
    # shares the name.
    "a_factory_s_result_is_the_function_it_returns": Corner(
        {
            "mk.js": (
                "export function build() { function inner() {} return inner; }\n"
                "export function either() { function a() {} function b() {} if (x) return a; return b; }\n"
                "export function changed() { let made = () => 1; return made; }\n"
                "export async function slow() { function inner() {} return inner; }\n"
                "export function deep() { { const inner = () => 1; return inner; } }\n"
                "export function swapped() { function inner() {} return inner; }\n"
                "swapped = null;\n"
                "export const run = build();\n"
            ),
            "whole.js": (
                "module.exports = function build() { function inner() {} return inner; };\n"
            ),
            "a.js": (
                'import { run, build, either, changed, slow, deep, swapped } from "./mk";\n'
                "const own = build(), split = either(), late = changed();\n"
                "const soon = slow(), under = deep(), other = swapped(), tool = gone();\n"
                'const kit = { build() { function inner() {} return inner; } }, whole = require("./whole");\n'
                "const held = kit.build(), all = whole();\n"
                "let loose = build();\n"
                "function f() { run(); own(); split(); late(); soon(); under(); other(); tool(); loose(); held(); all(); }\n"
                "function g(own) { own(); }\n"
                "function hold() { function split() {} function late() {} function soon() {} function under() {} function other() {} function tool() {} }\n"
            ),
        },
        {
            "a.f": (
                "run(): mk.build.inner",
                "own(): mk.build.inner",
                "split(): -",
                "late(): -",
                "soon(): -",
                "under(): -",
                "other(): -",
                "tool(): -",
                "loose(): -",
                "held(): -",
                "all(): -",
            ),
            "a.g": ("own(): -",),
        },
    ),
    # `box.get()` of a `Box<Widget>` is a `Widget`, by the annotation, by the one
    # generic a class extends, and by what a variable was last given.
    "a_generic_s_method_hands_back_its_argument": Corner(
        {
            "kit.ts": _KIT
            + (
                "export class Holder extends Box<Gadget> { other: Box<Widget>; }\n"
                "export class Pair<A, B> { left(): A {} pick(): A; pick(at: number): B; }\n"
                "export class Reader<T> extends Protocol<T> { read(): T {} }\n"
                "export class Odd extends mixed(null as Box<Widget>) {}\n"
                "function hold() { class Box<A, B> { get(): B {} } }\n"
            ),
            "a.ts": (
                'import { Box, Holder, Odd, Reader, Pair, Widget, Gadget } from "./kit";\n'
                "function f<T>(a: Box<Widget>, b: Holder, c: Box<T>, d: Box<string>) {\n"
                "  a.get().drop(); b.get().render(); c.get().drop(); d.get().drop(); a.name().drop();\n"
                "  let item = a.get(); item.drop();\n"
                "  if (x) { item = b.get(); item.render(); }\n"
                "  item.render(); a.get().gone();\n"
                "}\n"
                "function g<Widget>(a: Box<Widget>, b: Pair<Gadget>, c: Pair<Gadget, string>, d: Odd) {\n"
                "  a.get().drop(); b.left().render(); c.left().render(); c.pick().render(); d.get().drop();\n"
                "}\n"
                "function h(a: Box<Widget>) {\n"
                "  let item = a.get(); function other() { item = null; } item += 1; item.drop();\n"
                "  { let item = a.other; let own; own = a.get(); own.drop(); } item.drop(); own.drop();\n"
                "  [1].map(item => item.drop()); [1].map((item) => item.drop());\n"
                "  this.kept = a.get(); this.kept.drop();\n"
                "  let box: Box<Widget> = a; box.get().drop(); if (x) { box = null; } box.get().drop();\n"
                "  if (x) { var late: Box<Widget> = a; late.get().drop(); } late.get().drop();\n"
                "  let typed: Gadget = a.get(); typed.render();\n"
                "}\n"
                "function k(a: Reader<string>, b: Reader<Widget>) { a.read().drop(); b.read().drop(); }\n"
            ),
        },
        {
            "a.f": (
                "a.get(): kit.Box.get",
                "a.get().drop(): kit.Widget.drop",
                "b.get(): kit.Box.get",
                "b.get().render(): kit.Gadget.render",
                "c.get(): kit.Box.get",
                "c.get().drop(): -",
                "d.get(): kit.Box.get",
                "d.get().drop(): -",
                "a.name(): kit.Box.name",
                "a.name().drop(): -",
                "a.get(): kit.Box.get",
                "item.drop(): kit.Widget.drop",
                "b.get(): kit.Box.get",
                "item.render(): kit.Gadget.render",
                "item.render(): -",
                "a.get(): kit.Box.get",
                "a.get().gone(): -",
            ),
            "a.g": (
                "a.get(): kit.Box.get",
                "a.get().drop(): -",
                "b.left(): kit.Pair.left",
                "b.left().render(): -",
                "c.left(): kit.Pair.left",
                "c.left().render(): kit.Gadget.render",
                "c.pick(): -",
                "c.pick().render(): -",
                "d.get(): kit.Box.get ~",
                "d.get().drop(): -",
            ),
            "a.h": (
                "a.get(): kit.Box.get",
                "item.drop(): kit.Widget.drop",
                "a.get(): kit.Box.get",
                "own.drop(): kit.Widget.drop",
                "item.drop(): kit.Widget.drop",
                "own.drop(): kit.Widget.drop ~",
                "[1].map(item => item.drop()): &a.h.anonymous_13_10",
                "item.drop(): kit.Widget.drop ~",
                "[1].map((item) => item.drop()): &a.h.anonymous_13_40",
                "item.drop(): kit.Widget.drop ~",
                "a.get(): kit.Box.get",
                "this.kept.drop(): kit.Widget.drop ~",
                "box.get(): kit.Box.get",
                "box.get().drop(): kit.Widget.drop",
                "box.get(): kit.Box.get",
                "box.get().drop(): -",
                "late.get(): kit.Box.get",
                "late.get().drop(): kit.Widget.drop",
                "late.get(): kit.Box.get",
                "late.get().drop(): -",
                "a.get(): kit.Box.get",
                "typed.render(): kit.Gadget.render",
            ),
            "a.k": (
                "a.read(): kit.Reader.read",
                "a.read().drop(): -",
                "b.read(): kit.Reader.read",
                "b.read().drop(): kit.Widget.drop",
            ),
        },
    ),
    # `items[0].render()` is the element's method, by the annotation of a
    # parameter or a field, or by the literal a variable holds. A string index
    # names a property.
    "an_element_is_of_the_type_its_array_holds": Corner(
        {
            "kit.ts": _KIT,
            "a.ts": (
                'import { Widget, Gadget } from "./kit";\n'
                "class Rack {\n"
                "  held: Gadget[];\n"
                "  more: Array<Widget>;\n"
                "  some: Set<Widget>;\n"
                "  both: Widget[];\n"
                "  both: Gadget[];\n"
                "  shape: { held: Widget[] };\n"
                "  render(own: Widget[], other: Widget | Gadget[]) {\n"
                '    this.held[0].render(); this.more[0].drop(); own[0].render(); own["0"].render(); this.gone[0].render();\n'
                "    [1].map((own) => own[0].drop());\n"
                "    const list = [new Gadget()]; list[0].render();\n"
                "    [1].map((list) => list[0].render()); const none = []; none[0].drop();\n"
                "    this.some[0].drop(); this.both[0].drop(); other.held[0].drop();\n"
                "    own = [new Gadget()]; own[0].render();\n"
                "  }\n"
                "}\n"
                "function f<Widget>(own: Widget[], more: Array<Gadget>) { own[0].drop(); more[0].render(); }\n"
            ),
            "b.ts": (
                "class Lone { sole(own) { own[0].sole(); } other(own) { own[0].sole(); } }\n"
            ),
        },
        {
            "a.Rack.render": (
                "this.held[0].render(): kit.Gadget.render",
                "this.more[0].drop(): kit.Widget.drop",
                "own[0].render(): kit.Widget.render",
                'own["0"].render(): -',
                "this.gone[0].render(): -",
                "[1].map((own) => own[0].drop()): &a.Rack.render.anonymous_10_12",
                "own[0].drop(): kit.Widget.drop ~",
                "new Gadget(): new kit.Gadget",
                "list[0].render(): kit.Gadget.render",
                "[1].map((list) => list[0].render()): &a.Rack.render.anonymous_12_12",
                "list[0].render(): -",
                "none[0].drop(): kit.Widget.drop ~",
                "this.some[0].drop(): kit.Widget.drop ~",
                "this.both[0].drop(): kit.Widget.drop ~",
                "other.held[0].drop(): kit.Widget.drop ~",
                "new Gadget(): new kit.Gadget",
                "own[0].render(): kit.Widget.render",
            ),
            "a.f": (
                "own[0].drop(): kit.Widget.drop ~",
                "more[0].render(): kit.Gadget.render",
            ),
            "b.Lone.sole": ("own[0].sole(): -",),
            "b.Lone.other": ("own[0].sole(): b.Lone.sole ~",),
        },
    ),
    # A name of an awaited `import()`, of its pattern or of a `then` callback is
    # that module's export, never a namesake of the project.
    "a_module_is_loaded_where_it_is_called": Corner(
        {
            "m.ts": (
                "export function run() {}\n"
                "export class Chart { draw() {} }\n"
                'export { run as go } from "./n";\n'
            ),
            "n.ts": ("export function run() {}\nexport function lone() {}\n"),
            "a.ts": (
                "async function f() {\n"
                '  const m = await import("./m"); m.run(); m.go(); m.lone(); new m.Chart().draw();\n'
                '  const { run: go } = await import("./m"); go();\n'
                '  import("./m").then((it) => it.run()); import("./m").then(({ Chart }) => new Chart());\n'
                '  const p = await import("pkg"); p.lone();\n'
                "  new m.Chart().gone(); later(() => m.run());\n"
                '  import("./m").then(null, (it) => it.run()); import("./m").catch((it) => it.run());\n'
                "}\n"
                "async function h() {\n"
                '  const { Chart } = await import("./m"); Chart.draw();\n'
                '  const load = await loaded("./m"); load.lone(); const held = (import("./m")); held.lone();\n'
                '  const own = await import("./m").then(() => own.lone());\n'
                "}\n"
                "async function g() {\n"
                '  let m = await import("./m"); m = await import("./n"); m.run();\n'
                '  if (x) { m = await import("./m"); }\n'
                "  m.run();\n"
                "}\n"
                "async function k() {\n"
                '  let m = await import("./m"); m = await import("./n"); while (x) { m.run(); }\n'
                '  let n = await import("./m"); [n] = [await import("./n")]; n.run();\n'
                "}\n"
            ),
        },
        {
            "a.f": (
                'import("./m"): -',
                "m.run(): m.run",
                "m.go(): n.run",
                "m.lone(): -",
                "new m.Chart(): new m.Chart",
                "new m.Chart().draw(): m.Chart.draw",
                'import("./m"): -',
                "go(): m.run",
                'import("./m"): -',
                'import("./m").then((it) => it.run()): &a.f.anonymous_3_21',
                "it.run(): m.run",
                'import("./m"): -',
                'import("./m").then(({ Chart }) => new Chart()): &a.f.anonymous_3_59',
                "new Chart(): new m.Chart",
                'import("pkg"): -',
                "p.lone(): -",
                "new m.Chart(): new m.Chart",
                "new m.Chart().gone(): -",
                "later(() => m.run()): &a.f.anonymous_5_30",
                "m.run(): m.run",
                'import("./m"): -',
                'import("./m").then(null, (it) => it.run()): &a.f.anonymous_6_27',
                "it.run(): -",
                'import("./m"): -',
                'import("./m").catch((it) => it.run()): &a.f.anonymous_6_66',
                "it.run(): -",
            ),
            "a.g": (
                'import("./m"): -',
                'import("./n"): -',
                "m.run(): n.run",
                'import("./m"): -',
                "m.run(): -",
            ),
            "a.h": (
                'import("./m"): -',
                "Chart.draw(): -",
                'loaded("./m"): -',
                "load.lone(): -",
                'import("./m"): -',
                "held.lone(): -",
                'import("./m"): -',
                'import("./m").then(() => own.lone()): &a.h.anonymous_11_39',
                "own.lone(): -",
            ),
            "a.k": (
                'import("./m"): -',
                'import("./n"): -',
                "m.run(): -",
                'import("./m"): -',
                'import("./n"): -',
                "n.run(): -",
            ),
        },
    ),
    # The one class installed under the key is what the call runs; of several each
    # is a candidate, and without an installation every method of the name is.
    "a_member_is_kept_under_a_symbol": Corner(
        {
            "keys.js": (
                'const kOne = Symbol("one"), kOld = Symbol("old"), kMany = Symbol.for("many"), kNone = Symbol(), plain = 1;\n'
                "class Heads { set() {} }\n"
                "class Tails { set() {} }\n"
                "function set() {}\n"
                "const held = { [kOne]: new Heads(), [kMany]: new Heads(), [plain]: new Heads(), [kOld]: new Old() };\n"
                "function Old() { function helper() {} }\n"
                "Old.prototype.run = function () {};\n"
                "module.exports = { kOne, kOld, kMany, kNone, plain, Tails };\n"
            ),
            "a.js": (
                'const { kOne, kOld, kMany, kNone, plain, Tails } = require("./keys");\n'
                "class Reply { [kMany] = new Tails(); }\n"
                "function f(reply) { reply[kOne].set(); reply[kMany].set(); reply[kNone].set(); reply[kOne].gone(); reply[plain].set(); reply[kOld].run(); reply[kOld].helper(); }\n"
            ),
        },
        {
            "a.f": (
                "reply[kOne].set(): keys.Heads.set",
                "reply[kMany].set(): &keys.Heads.set, &keys.Tails.set",
                "reply[kNone].set(): &keys.set, &keys.Heads.set, &keys.Tails.set",
                "reply[kOne].gone(): -",
                "reply[plain].set(): keys.Tails.set ~",
                "reply[kOld].run(): keys.Old.run",
                "reply[kOld].helper(): -",
            ),
        },
    ),
    # A call of one writes no edge, unless the project declares the name.
    "the_language_s_own_functions_are_no_definition": Corner(
        {
            "a.js": (
                "function parseInt() {}\n"
                'function f() { parseInt("1"); parseFloat("1"); JSON.parse("{}"); setTimeout(f); gone.bind(this); gone(); }\n'
            ),
        },
        {
            "a.f": (
                'parseInt("1"): a.parseInt',
                'parseFloat("1"): -',
                'JSON.parse("{}"): -',
                "setTimeout(f): &a.f",
                "gone.bind(this): -",
                "gone(): -",
            ),
        },
    ),
}


def _generated(seed: int, count: int) -> dict[str, str]:
    """A generated repository, with the files it imports from."""
    sources = generated_edge_sources(random.Random(seed), count)
    return EDGES_LIBRARY | {
        f"g{index:04d}{extension}": text
        for index, (extension, text) in enumerate(sources)
    }


class TestTheEdgesArePythons:
    @pytest.mark.parametrize("corner", sorted(CORNERS))
    def test_on_each_corner(self, corner: str, tmp_path: Path) -> None:
        files, edges = CORNERS[corner]
        read = Read(written_repo(tmp_path / "repo", files), tmp_path)

        assert {caller: read.of(caller) for caller in edges} == edges
        assert _assert_same(read).calls

    def test_on_every_js_ts_source_the_tests_write(self, tmp_path: Path) -> None:
        files = {
            f"s{index:04d}/s{extension}": text
            for index, (extension, text) in enumerate(written_snippets())
        }

        size = _assert_same(Read(written_repo(tmp_path / "repo", files), tmp_path))
        # The corpus must not shrink unnoticed.
        assert size.calls > 6_300
        assert size.edges > 2_200

    @pytest.mark.parametrize("seed", _SEEDS)
    def test_on_generated_calls(self, seed: int, tmp_path: Path) -> None:
        files = _generated(seed, _GENERATED)

        size = _assert_same(Read(written_repo(tmp_path / "repo", files), tmp_path))
        assert size.calls > 2_500
        assert size.edges > 900

    def test_on_damaged_sources(self, tmp_path: Path) -> None:
        rng = random.Random(_SEEDS[0])
        sources = rng.sample(written_snippets(), _DAMAGED)
        sources += generated_edge_sources(rng, _DAMAGED // 4)
        files = {
            f"d{index:04d}{extension}": damaged(rng, text)
            for index, (extension, text) in enumerate(sources)
        }

        size = _assert_same(
            Read(written_repo(tmp_path / "repo", EDGES_LIBRARY | files), tmp_path)
        )
        assert size.edges > 1_000


_STORE = {
    "store.ts": (
        "export interface Store { set(at: number): void; get(): void }\n"
        "export class Memory { set(at: number) {} }\n"
        "export class Page { open() {} solo() {} }\n"
        "export function put() {}\n"
        "export function keep() {}\n"
        "export function keep() {}\n"
        "export function made(): Store { return new Memory(); }\n"
    ),
    "a.ts": (
        'import { made, Page, Store } from "./store";\n'
        "function open() {}\n"
        "function f(store: Store, other: any, gone) {\n"
        "  store.set(1);\n"
        "  other.set(2);\n"
        "  const page = other.find();\n"
        "  page.open();\n"
        "  other.gone();\n"
        "  open();\n"
        "  store.get();\n"
        "  const own = made();\n"
        "  own.set(3);\n"
        "  gone.solo();\n"
        "}\n"
    ),
}


def _call(text: str) -> CallSiteKey:
    """Where the compiler answers for the call `text` starts with."""
    name = text.partition("(")[0]
    return (*_at(_STORE, "a.ts", text, name), name)


def _told(text: str, name: str) -> _Point:
    return _at(_STORE, "store.ts", text, name)


_STORE_SET = _declared(_told("set(at: number): void", "set"))
_MEMORY_SET = _declared(_told("set(at: number) {}", "set"))
_PUT = _declared(_told("function put", "function"))
_KEEP = _declared(_told("function keep() {}\nexport function made", "function"))
_PAGE = _declared(_told("class Page", "class"))
_NOWHERE = _declared(_Point("store.ts", 40, 2))


# What a compiler says of `_STORE`, true or not, and the edges the calls of
# `f` write of it: `~` a guess, `+` one of several.
SAID: dict[str, tuple[SemanticFacts, Mapping[str, str]]] = {
    "the_function_a_call_reaches": (
        SemanticFacts(
            resolved_call_sites={
                _call("gone()"): _PUT,
                _call("set(2)"): _KEEP,
                _call("open();\n  store"): _NOWHERE,
                _call("set(3)"): _PUT,
            }
        ),
        {
            "store.set(1)": "store.Store.set",
            "other.set(2)": "store.keep@6",
            "other.gone()": "store.put",
            "open()": "a.open",
            "own.set(3)": "store.put",
        },
    ),
    "an_interface_s_member_and_that_of_the_class_built": (
        SemanticFacts(
            resolved_call_sites={
                _call("set(3)"): _STORE_SET,
                _call("set(1)"): _STORE_SET,
            }
        ),
        {
            "store.set(1)": "store.Store.set",
            "own.set(3)": "store.Memory.set, store.Store.set",
        },
    ),
    "a_call_out_of_the_project_or_of_two_exports": (
        SemanticFacts(
            external_sites={_call("open();\n  store")},
            ambiguous_sites={_call("set(1)")},
        ),
        {
            "store.set(1)": "-",
            "open()": "-",
            "gone.solo()": "store.Page.solo ~",
        },
    ),
    "the_functions_a_declared_member_holds": (
        SemanticFacts(
            member_sites={
                _call("set(1)"): (_PUT, _MEMORY_SET, _PUT),
                _call("gone()"): (_KEEP, _MEMORY_SET, _NOWHERE),
                _call("solo()"): (_PUT,),
                _call("get();"): (_NOWHERE,),
            }
        ),
        {
            "store.set(1)": "store.put +, store.Store.set",
            "other.gone()": "store.keep@6 +, store.Memory.set +",
            "gone.solo()": "store.put +",
        },
    ),
    "the_class_an_expression_is_of": (
        SemanticFacts(
            expression_types={
                tuple(_at(_STORE, "a.ts", "other.find()", "other")): _PAGE
            }
        ),
        {"page.open()": "store.Page.open", "open()": "a.open"},
    ),
}


def say(name: str) -> Compiled:
    """`_STORE` with what the compiler says of it in `SAID`."""
    facts, _edges = SAID[name]

    def fresh() -> SemanticFacts:
        # Each run takes its facts into its own state.
        own = deepcopy(facts)
        own.checked_files = frozenset(_STORE)
        return own

    return Compiled(_STORE, fresh)


class TestWhatTheCompilerSays:
    """No compiler runs in the first tests: the frontend is stood in for by
    facts written out, or invented from a seed. Whatever a compiler says,
    true or not, both engines must write the same edges of it."""

    @pytest.mark.parametrize("said", sorted(SAID))
    def test_is_taken_before_the_engines_own_answer(
        self, said: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _facts, edges = SAID[said]
        files, facts = say(said)
        _answering(monkeypatch, facts())

        read = Read(written_repo(tmp_path / "repo", files), tmp_path)

        written = {
            call: writes
            for call, _, writes in (one.rpartition(": ") for one in read.of("a.f"))
        }
        assert {call: written[call] for call in edges} == edges
        assert _assert_same(read).calls

    @pytest.mark.parametrize("seed", _SEEDS)
    def test_on_answers_invented_for_generated_calls(
        self, seed: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        files = _generated(seed, _GENERATED)
        _answering(monkeypatch, _invented(files, seed))

        read = Read(written_repo(tmp_path / "repo", files), tmp_path)

        size = _assert_same(read)
        assert size.edges > 1_000
        assert read.python.compiler is not None
        assert min(map(len, read.python.compiler)) > 100

    def test_on_the_real_compilers_answers(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        if not (path := os.environ.get("CGR_TEST_TYPESCRIPT")):
            pytest.skip("Set CGR_TEST_TYPESCRIPT to the pinned lib/typescript.js")
        monkeypatch.setattr(ts, "_compiler", lambda: Path(path))
        monkeypatch.setattr(settings, "TS_FRONTEND", cs.TsFrontend.AUTO)
        monkeypatch.setattr(settings, "CGR_HOME", tmp_path / "cache")
        files = _generated(_SEEDS[0], _GENERATED)

        read = Read(written_repo(tmp_path / "repo", files), tmp_path)

        assert _assert_same(read).edges > 1_000
        assert read.python.compiler is not None
        assert read.python.compiler.calls
        assert read.python.compiler.expression_types


class _Places(NamedTuple):
    """Where files declare something, call something, and hold an expression."""

    declared: list[_Point]
    calls: list[CallSiteKey]
    expressions: list[_Point]


def _asked(node: Node) -> Node | None:
    """The name a call goes by, or the one an element renders: the compiler is
    asked about both alike."""
    if node.type in _CALLING:
        return _token(node)
    tag = node.child_by_field_name("name") if node.type in _RENDERING else None
    return None if tag is None else _token(tag)


def _places(files: Mapping[str, str]) -> _Places:
    parsers, _queries = load_parsers()
    found = _Places([], [], [])
    grammars = {path: _GRAMMARS.get(Path(path).suffix) for path in files}
    for path, grammar in grammars.items():
        if grammar is None:
            continue
        for node, _ in _nodes(parsers[grammar].parse(files[path].encode()).root_node):
            point = _point(path, node)
            if node.type in _DECLARING:
                found.declared.append(point)
            if (name := _asked(node)) is not None:
                key = (*_point(path, name), (name.text or b"").decode())
                found.calls.append(key)
            if node.type in _EXPRESSIONS:
                found.expressions.append(point)
    return found


def _invented(files: Mapping[str, str], seed: int) -> SemanticFacts:
    """Answers a compiler could give of `files`: for each call the function or
    class it reaches, one of the project's or a place that declares nothing,
    nothing of the project's, or the functions its member holds; for each
    expression a class."""
    rng = random.Random(seed)
    declared, calls, expressions = _places(files)
    facts = SemanticFacts(checked_files=frozenset(files))
    targets = [*map(_declared, declared), _declared(_Point("gone.ts", 1, 0))]
    for call in calls:
        match rng.randrange(8):
            case 0 | 1:
                facts.resolved_call_sites[call] = rng.choice(targets)
            case 2:
                rng.choice((facts.external_sites, facts.ambiguous_sites)).add(call)
            case 3:
                held = rng.choices(targets, k=1 + rng.randrange(3))
                facts.member_sites[call] = tuple(held)
    for point in expressions:
        if rng.random() < 0.3:
            facts.expression_types[tuple(point)] = rng.choice(targets)
    return facts


def _point(path: str, node: Node) -> _Point:
    return _Point(path, node.start_point.row + 1, node.start_point.column)


@pytest.fixture(scope="module")
def generated(tmp_path_factory: pytest.TempPathFactory) -> Read:
    """One generated repository, for the tests that ask the engine again."""
    root = tmp_path_factory.mktemp("read")
    return Read(written_repo(root / "repo", _generated(_SEEDS[0], 40)), root)


_LINKS = cs.MAX_RECEIVER_CHAIN_HOPS + 9
CALLS_WRITTEN = {
    "arguments_of_each_kind": {
        "a.js": (
            "class Kit { constructor(a, b) {} go() {} }\n"
            "function f(at) {\n"
            "  const kit = new Kit(at,\n"
            "    'b');\n"
            "  kit.go(...at); at.go`a${at}`;\n"
            "}\n"
        )
    },
    "a_chain_past_the_bound": {
        "a.js": (
            "class Kit { go() { return this; } }\n"
            f"function f(kit) {{ new Kit(){'.go()' * _LINKS}; }}\n"
        )
    },
}


class TestTheEngineIsAsked:
    def test_what_an_edge_says_of_its_call(self, tmp_path: Path) -> None:
        read = Read(
            written_repo(tmp_path / "repo", CALLS_WRITTEN["arguments_of_each_kind"]),
            tmp_path,
        )

        assert _assert_same(read) == Size(3, 4)
        (calls,) = read.engine()[f"{PROJECT}.a"]
        assert calls is not None
        built, spread, tagged = (call.edges for call in calls if call is not None)
        assert [edge[:3] for edge in built] == [
            (cs.RelationshipType.INSTANTIATES, cs.NodeLabel.CLASS, "demo.a.Kit"),
            (
                cs.RelationshipType.CALLS,
                cs.NodeLabel.METHOD,
                "demo.a.Kit.constructor",
            ),
        ]
        site = {
            cs.KEY_LINE: 3,
            cs.KEY_COL: 14,
            cs.KEY_END_LINE: 4,
            cs.KEY_END_COL: 8,
            cs.KEY_ARG_COUNT: 2,
            cs.KEY_KWARG_NAMES: [],
            cs.KEY_RESOLUTION: cs.EdgeResolution.EXACT,
        }
        assert [edge.properties for edge in built] == [site, site]
        # A member's call stands where the member is named.
        place = {cs.KEY_LINE: 5, cs.KEY_END_LINE: 5}
        # A template passes its strings beside its values.
        passed = {cs.KEY_KWARG_NAMES: [], cs.KEY_SPREAD_ARGS: True}
        assert [edge.properties for edge in (*spread, *tagged)] == [
            place
            | {cs.KEY_COL: 6, cs.KEY_END_COL: 15, cs.KEY_ARG_COUNT: 1}
            | passed
            | {cs.KEY_RESOLUTION: cs.EdgeResolution.EXACT},
            place
            | {cs.KEY_COL: 20, cs.KEY_END_COL: 30, cs.KEY_ARG_COUNT: 2}
            | passed
            | {
                cs.KEY_RESOLUTION: cs.EdgeResolution.HEURISTIC,
                cs.KEY_HEURISTIC_KIND: cs.HeuristicKind.UNIQUE_NAME,
                cs.KEY_CANDIDATES: 1,
            },
        ]

    def test_a_chain_longer_than_any_written_writes_nothing(
        self, tmp_path: Path
    ) -> None:
        read = Read(
            written_repo(tmp_path / "repo", CALLS_WRITTEN["a_chain_past_the_bound"]),
            tmp_path,
        )

        assert _assert_same(read) == Size(1 + _LINKS, 1 + cs.MAX_RECEIVER_CHAIN_HOPS)

    def test_on_one_thread_two_and_every_core(self, generated: Read) -> None:
        def on(threads: int) -> dict[str, list[list[JsTsCallEdges | None] | None]]:
            made = engine_frame.new_engine(threads)
            assert made is not None, "the extension lacks the engine; rebuild it"
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(engine_frame, "engine", lambda: made)
                return generated.engine()

        one = on(1)

        assert one == generated.engine()
        assert on(2) == one

    def test_a_node_its_file_does_not_hold_has_no_answer(self, tmp_path: Path) -> None:
        source = "function go() {}\nfunction f() { go(); }\n"
        read = Read(written_repo(tmp_path / "repo", {"a.js": source}), tmp_path)
        (query,) = read.python.asked[f"{PROJECT}.a"]
        (start, end, kind) = query.node
        ((at, until, call),) = query.calls
        other_caller = query._replace(node=(start, end - 1, kind))
        other_call = query._replace(calls=[(at, until + 1, call)])

        found = js_ts_engine.js_ts_call_edges(
            read.linked,
            {
                f"{PROJECT}.a": [other_caller, other_call, query],
                f"{PROJECT}.gone": [query],
            },
        )

        assert found == {
            f"{PROJECT}.a": [None, None, *read.python.answers[f"{PROJECT}.a"]],
            f"{PROJECT}.gone": [None],
        }

    def test_a_file_gone_since_the_fold_has_no_answer(self, tmp_path: Path) -> None:
        source = "function go() {}\nfunction f() { go(); }\n"
        read = Read(written_repo(tmp_path / "repo", {"a.js": source}), tmp_path)
        assert _assert_same(read) == Size(1, 1)
        read.linked = read.linked_to_the_disk()
        assert read.engine()[f"{PROJECT}.a"][0] is not None
        (read.repo / "a.js").unlink()

        assert read.engine() == {f"{PROJECT}.a": [None]}

    def test_an_extension_without_it_is_named(
        self, generated: Read, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(engine_frame, "engine", object)

        with pytest.raises(RuntimeError, match=re.escape(ex.JS_TS_ENGINE_MISSING)):
            js_ts_engine.js_ts_call_edges(generated.linked, {})
