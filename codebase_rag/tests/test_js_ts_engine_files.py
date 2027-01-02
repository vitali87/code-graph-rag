"""What whole JS/TS files write on the Rust engine against Python's call pass.

docs/reports/PHASE4_JSTS.md, step 7, part 4a: `CallProcessor` walks a file's
callers, the functions and members with a name, the classes for what their
fields are set to, and the file itself, and writes for each the accessors it
runs, what it refers to without calling it (a function it passes on, stores,
returns or puts in a table, a component its JSX renders) and the edges of the
calls that are its own. The engine walks the same files from its own index and
trees (`js_ts_engine.js_ts_file_edges`).

These tests record every row Python writes for every JS/TS file of a run, then
ask the engine for the same files and hold its rows to Python's, in order.
Part 4b adds the rows that take all the files (`callable_flow`): from a
function that calls its parameter to each function the parameter may hold,
and from the call of what a factory returned to that, as
`CallProcessor.finalize_callable_param_flow` writes them.
"""

from __future__ import annotations

import os
import random
import re
from collections.abc import Callable, Mapping
from difflib import unified_diff
from itertools import groupby
from pathlib import Path
from typing import NamedTuple

import pytest
from tree_sitter import Node

from codebase_rag import constants as cs
from codebase_rag import engine_frame
from codebase_rag import exceptions as ex
from codebase_rag.config import settings
from codebase_rag.engine_frame import JsTsLinkedHandle
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parsers.call_processor import CallProcessor
from codebase_rag.parsers.frontends.protocol import SemanticFacts
from codebase_rag.parsers.ts_frontend import frontend as ts
from codebase_rag.tests.js_ts_calls_harness import (
    PROJECT,
    Compiled,
    Indexed,
    JsTsRunEdges,
    Recorder,
    damaged,
    run_edges,
    written_repo,
)
from codebase_rag.tests.js_ts_engine_corpus import written_snippets
from codebase_rag.tests.js_ts_files_corpus import (
    FILES_LIBRARY,
    generated_file_sources,
)
from codebase_rag.tests.test_js_ts_engine_call_edges import _invented
from codebase_rag.tests.test_js_ts_engine_compiler_links import (
    _answering,
    _declared,
    _Point,
)
from codebase_rag.types_defs import (
    GoCallRow,
    JsTsCompilerCalls,
    JsTsFileEdges,
    LanguageQueries,
    PropertyDict,
    PropertyValue,
)

_SHOWN = 10
_SEEDS = (4601, 4602, 4603)
_GENERATED = 120
_DAMAGED = 260


class _Rows:
    """The ingestor of one edge: what `_emit_rel` hands it."""

    def __init__(self, rows: list[GoCallRow]) -> None:
        self.rows = rows

    def ensure_node_batch(self, label: str, properties: PropertyDict) -> None:
        raise AssertionError(f"an edge wrote a node: {label} {properties}")

    def ensure_relationship_batch(
        self,
        from_spec: tuple[str, str, PropertyValue],
        rel_type: str,
        to_spec: tuple[str, str, PropertyValue],
        properties: PropertyDict | None = None,
    ) -> None:
        (from_label, _, start), (to_label, _, end) = from_spec, to_spec
        held = list((properties or {}).items())
        self.rows.append(
            (str(from_label), str(start), str(rel_type), str(to_label), str(end), held)
        )

    def flush_all(self) -> None:
        raise AssertionError("an edge flushed the graph")


class _Recorder(Recorder):
    """What the call pass wrote of each JS/TS file of a run, by its path from
    the root. The passes that hand the graph their own edges (I/O, requests
    between services, data flow) are no part of it."""

    def __init__(self, updater: GraphUpdater) -> None:
        super().__init__(updater)
        self.files: dict[str, JsTsFileEdges] = {}
        self.followed = JsTsFileEdges([], [])
        self.compiler = JsTsCompilerCalls()
        self.reading: JsTsFileEdges | None = None

    def patch(self, patch: pytest.MonkeyPatch) -> None:
        super().patch(patch)
        # Under `--engine-mode both` other updaters run beside this one.
        own = self.updater.factory.call_processor
        emit = CallProcessor._emit_rel

        def emitted(
            processor: CallProcessor,
            from_spec: tuple[str, str, str],
            rel_type: str,
            to_spec: tuple[str, str, str],
            properties: PropertyDict | None = None,
        ) -> None:
            if processor is not own or self.reading is None:
                emit(processor, from_spec, rel_type, to_spec, properties)
                return
            ingestor = processor.ingestor
            processor.ingestor = _Rows(self.reading.rows)
            try:
                emit(processor, from_spec, rel_type, to_spec, properties)
            finally:
                processor.ingestor = ingestor

        def noted(_: str, name: str) -> None:
            if self.reading is not None:
                self.reading.unresolved.append(name)

        patch.setattr(CallProcessor, "_emit_rel", emitted)
        patch.setattr(own, "_note_unresolved", noted)
        patch.setattr(CallProcessor, "_process_calls_in_file", self.watched(own))
        patch.setattr(
            CallProcessor, "finalize_callable_param_flow", self.following(own)
        )

    def following(self, own: CallProcessor) -> Callable[[CallProcessor], None]:
        """`finalize_callable_param_flow`, noting what `own` writes in it."""
        finalize = CallProcessor.finalize_callable_param_flow

        def follow(processor: CallProcessor) -> None:
            self.reading = self.followed if processor is own else None
            try:
                finalize(processor)
            finally:
                self.reading = None

        return follow

    def watched(self, own: CallProcessor) -> Callable[..., None]:
        """`_process_calls_in_file`, noting the file `own` reads."""
        process = CallProcessor._process_calls_in_file
        bindings = self.updater.factory.import_processor.ts_bindings

        def read(
            processor: CallProcessor,
            path: Path,
            root: Node,
            language: cs.SupportedLanguage,
            queries: Mapping[cs.SupportedLanguage, LanguageQueries],
            captures: dict[Path, dict[str, list[Node]]] | None,
        ) -> None:
            if processor is own and language in cs.JS_TS_LANGUAGES:
                self.compiler = bindings.calls() or self.compiler
                self.reading = JsTsFileEdges([], [])
                name = path.relative_to(self.updater.repo_path).as_posix()
                self.files[name] = self.reading
            try:
                process(processor, path, root, language, queries, captures)
            finally:
                self.reading = None

        return read


class Read(Indexed[_Recorder]):
    """An indexed repository with what each JS/TS file writes, Python's and
    the engine's, by its path."""

    def __init__(self, repo: Path, scratch: Path) -> None:
        super().__init__(repo, scratch, _Recorder)

    def of(self, path: str) -> dict[str, tuple[str, ...]]:
        """What each caller of a file writes, as the corners spell it: for
        each expression, what it calls, builds or refers to, once each."""
        lines = (self.repo / path).read_text(encoding="utf-8").splitlines()
        found: dict[str, dict[str, dict[str, None]]] = {}
        for row in self.python.files[path].rows:
            caller = found.setdefault(row[1].removeprefix(f"{PROJECT}."), {})
            caller.setdefault(_site(lines, dict(row[5])), {})[_shown(row)] = None
        return {
            caller: tuple(f"{site}: {', '.join(ends)}" for site, ends in sites.items())
            for caller, sites in found.items()
        }

    def engine(self) -> JsTsRunEdges:
        found = run_edges(
            self.linked, list(self.paths), self.python.compiler, self.strings
        )
        named = {self.paths[module]: edges for module, edges in found.files.items()}
        return found._replace(files=named)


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


def _site(lines: list[str], properties: PropertyDict) -> str:
    """The source an edge stands at, cut after its first line."""
    first, last = properties[cs.KEY_LINE], properties[cs.KEY_END_LINE]
    start, end = properties[cs.KEY_COL], properties[cs.KEY_END_COL]
    assert isinstance(first, int)
    assert isinstance(start, int)
    assert isinstance(end, int)
    line = lines[first - 1]
    return line[start:end] if first == last else f"{line[start:]} ..."


def _shown(row: GoCallRow) -> str:
    """A CALLS by its target alone, a construction as `new`, a reference as
    `&`; ` +` for one of several overloads, ` ~` for a guess."""
    _, _, rel_type, _, end, properties = row
    sure = _SURE[cs.EdgeResolution(dict(properties)[cs.KEY_RESOLUTION])]
    written = _WRITTEN[cs.RelationshipType(rel_type)]
    return f"{written}{end.removeprefix(f'{PROJECT}.')}{sure}"


def _spelled(row: GoCallRow) -> str:
    return repr((*row[:5], sorted((key, str(value)) for key, value in row[5])))


def _ordered(rows: list[GoCallRow]) -> list[str]:
    """`rows` spelled out, with what one expression says of several
    definitions in the order of their names: Python goes through the overrides
    `this.run()` can run as a set, and through a name's twins as its passes
    met them."""
    return [
        _spelled(row)
        for _, said in groupby(rows, key=lambda row: (row[:3], row[5]))
        for row in sorted(said, key=lambda row: row[3:5])
    ]


def _differences(
    path: str, python: JsTsFileEdges, engine: JsTsFileEdges | None
) -> list[str]:
    if engine is None:
        return [f"{path}: the engine does not know the file"]
    rows = unified_diff(_ordered(python.rows), _ordered(engine.rows), lineterm="", n=0)
    waiting = set(python.unresolved) ^ set(engine.unresolved)
    return [
        *(f"{path} {line}" for line in list(rows)[2:]),
        *(f"{path}: one alone waits for {name}" for name in sorted(waiting)),
    ]


def compared(read: Read) -> tuple[int, list[str]]:
    """How many rows Python wrote, and where the engine's are not they."""
    files, followed, _ = read.engine()
    found: list[str] = []
    for path, python in read.python.files.items():
        found += _differences(path, python, files.get(path))
    written = read.python.followed.rows
    found += _unlike(written, followed)
    count = sum(len(file.rows) for file in read.python.files.values())
    return count + len(written), found


def _unlike(python: list[GoCallRow], engine: list[GoCallRow]) -> list[str]:
    """Where the rows that take all the files differ: in no order, as Python
    goes through what a parameter may hold as a set."""
    rows = [sorted(map(_spelled, rows)) for rows in (python, engine)]
    return [
        f"followed {line}" for line in list(unified_diff(*rows, lineterm="", n=0))[2:]
    ]


def _assert_same(read: Read) -> int:
    rows, differences = compared(read)
    shown = "\n".join(differences[:_SHOWN])
    assert not differences, f"{len(differences)} differences:\n{shown}"
    return rows


class Corner(NamedTuple):
    """Files, and what the callers of some of them write."""

    files: Mapping[str, str]
    rows: Mapping[str, Mapping[str, tuple[str, ...]]]


_KIT = """\
export class Panel {
  get size() { return 1; }
  open() {}
  close() {}
}
export class Bare { __init__() {} }
export function show() {}
export const hide = () => {};
export default function main() {}
"""
CORNERS: dict[str, Corner] = {
    "a_function_is_stored_under_another_name": Corner(
        {
            "a.js": (
                "import { show, hide as away } from './kit';\n"
                "function run() {}\n"
                "const own = () => {};\n"
                "const kept = run;\n"
                "let later; later = show; later ||= away;\n"
                "exports.go = function () {};\n"
                "own.again = () => {};\n"
                "function f(at) { at.run = run; const { x } = run; at = () => {}; }\n"
            ),
            "kit.ts": _KIT,
        },
        {
            "a.js": {
                "a.f": ("() => {}: &a.f.anonymous_7_55", "run: &a.run"),
                "a": (
                    "() => {}: &a.again",
                    "own.again = () => {}: &a.again",
                    "function () {}: &a.go",
                    "exports.go = function () {}: &a.go",
                    "away: &kit.hide",
                    "show: &kit.show",
                    "run: &a.run",
                ),
            }
        },
    ),
    "only_what_an_operator_can_evaluate_to_is_stored": Corner(
        {
            "a.js": (
                "function run() {} function go() {}\n"
                "function f(x) {\n"
                "  const a = x || run, b = x && run, c = run && x, d = run ?? go;\n"
                "  const e = x ? run : (go), g = x + run, h = run === go;\n"
                "  const i = (x || run) && (() => {}), j = (() => {}) && x;\n"
                "}\n"
            ),
        },
        {
            "a.js": {
                "a.f": (
                    "() => {}: &a.f.anonymous_4_43, &a.f.anonymous_4_27",
                    "run: &a.run",
                    "go: &a.go",
                )
            }
        },
    ),
    "a_cast_and_a_bind_hand_on_the_function": Corner(
        {
            "a.ts": (
                "function run() {}\n"
                "function f(x: any) {\n"
                "  const a = run.bind(x), b = (run as any)!, c = run.bind(x).bind(1);\n"
                "  const d = run.call(x), e = <any>run;\n"
                "  x(run.bind(x), run as any);\n"
                "}\n"
            ),
        },
        {"a.ts": {"a.f": ("run: &a.run", "call(x): a.run", "bind(x): &a.run")}},
    ),
    "a_table_holds_its_functions": Corner(
        {
            "a.js": (
                "import { show, hide } from './kit';\n"
                "function run() {}\n"
                "const table = {\n"
                "  run, go: run, show, lost, gone: lost,\n"
                "  stop() {}, 'left': () => {}, up: function () {}, down: x ? run : hide,\n"
                "  inner: { deep: () => {}, more: [run, [hide]] },\n"
                "};\n"
                "function f(run, hide) { return [run, { hide, show }]; }\n"
                "function g() { const { go } = require('./kit'); return { go, own() {} }; }\n"
            ),
            "kit.ts": _KIT,
            "b.js": "function lost() {}\n",
        },
        {
            "a.js": {
                "a.f": ("show: &kit.show",),
                "a.g": ("own() {}: &a.g.own",),
                "a": (
                    "run: &a.run",
                    "show: &kit.show",
                    "stop() {}: &a.stop",
                    "() => {}: &a.anonymous_4_21, &a.deep",
                    "function () {}: &a.up",
                    "hide: &kit.hide",
                ),
            }
        },
    ),
    "a_returned_function_is_referred_to": Corner(
        {
            "a.js": (
                "function run() {}\n"
                "function f(x) { if (x) return run; return x ? run : () => {}; }\n"
                "const g = () => run;\n"
                "const h = (run) => run;\n"
                "const i = ({ run }) => run;\n"
                "const j = () => () => run;\n"
                "function k() { return [1].map(() => run); }\n"
                "function l() { function own() {} return own; }\n"
            ),
        },
        {
            "a.js": {
                "a.f": ("run: &a.run", "() => {}: &a.f.anonymous_1_52"),
                "a.g": ("run: &a.run",),
                "a.j": ("() => run: &a.j.anonymous_5_16", "run: &a.run"),
                "a.k": ("run: &a.run", "() => run: &a.k.anonymous_6_30"),
                "a.l": ("own: &a.l.own",),
            }
        },
    ),
    "a_default_is_referred_to": Corner(
        {
            "a.ts": (
                "function run() {}\n"
                "function f(a = run, b: any = () => {}, { c = run } = {}, d = run()) {}\n"
            ),
            "b.js": "function run() {}\nconst f = (a = (run), b = run.x) => {};\n",
        },
        {
            "a.ts": {
                "a.f": ("run: &a.run", "() => {}: &a.f.anonymous_1_29", "run(): a.run")
            },
            "b.js": {"b.f": ("run: &b.run",)},
        },
    ),
    "markup_renders_components_and_hands_them_functions": Corner(
        {
            "a.jsx": (
                "import Card, { Row, Cell } from './ui';\n"
                "import * as ui from './ui';\n"
                "import * as Prim from 'primitives';\n"
                "import Tile from './Tile.vue';\n"
                "function open() {}\n"
                "function View({ close, items }) {\n"
                "  return <Card onOpen={open} onClose={close} at={items || open}>\n"
                "    {items.map((item) => <Row key={item} />)}\n"
                "    <ui.Cell go={items ? open : null} /><Prim.Item /><Tile /><div />\n"
                "    <Lost /><this.Own />{open}\n"
                "  </Card>;\n"
                "}\n"
                "export default <View />;\n"
            ),
            "ui.jsx": (
                "export class Cell {}\nexport function Row() {}\n"
                "export default function Card() {}\n"
            ),
            "Tile.vue": "<script setup>\nconst at = 1;\n</script>\n<template><b/></template>\n",
        },
        {
            "a.jsx": {
                "a.View": (
                    "open: &a.open",
                    "Tile: &Tile.vue",
                    "<Row key={item} />: &ui.Row",
                    "<Card onOpen={open} onClose={close} at={items || open}>: &ui.Card",
                    "(item) => <Row key={item} />: &a.View.anonymous_7_15",
                ),
                "a": ("<View />: &a.View",),
            }
        },
    ),
    "a_component_s_template_renders_and_handles": Corner(
        {
            "App.vue": (
                "<script setup>\n"
                "import Tile from './Tile.vue';\n"
                "import { open } from './kit';\n"
                "function save() {}\n"
                "</script>\n"
                '<template><Tile @click="ok ? save : open" :at="lost" /><Gone /></template>\n'
            ),
            "Tile.vue": "<script setup>\nconst at = 1;\n</script>\n<template><b/></template>\n",
            "kit.js": "export function open() {}\nexport function lost() {}\n",
        },
        {
            "App.vue": {
                "App.vue": ("save: &App.vue.save", "open: &kit.open", "Tile: &Tile.vue")
            }
        },
    ),
    "a_class_or_its_constructor_sets_its_fields_up": Corner(
        {
            "a.ts": (
                "import { Panel } from './kit';\n"
                "function run() { return 1; }\n"
                "class Bare { held = run(); at = () => run(); static all = run(); go = run; }\n"
                "class Built {\n"
                "  held = run();\n"
                "  size = this.held.size;\n"
                "  static own: Panel = new Panel();\n"
                "  constructor(readonly panel: Panel) { run(); }\n"
                "  wide = (this.panel as Panel).size;\n"
                "}\n"
            ),
            "kit.ts": _KIT,
        },
        {
            "a.ts": {
                "a": (
                    "run: &a.run",
                    "() => run(): &a.Bare.at",
                    "run(): a.run",
                    "new Panel(): new kit.Panel",
                ),
                "a.Bare.at": ("run(): a.run",),
                "a.Bare": ("run(): a.run",),
                "a.Built.constructor": (
                    "run(): a.run",
                    "(this.panel as Panel).size: &kit.Panel.size",
                ),
            }
        },
    ),
    "a_member_is_passed_on": Corner(
        {
            "a.ts": (
                "import { Panel, Bare } from './kit';\n"
                "function later(what: any) {}\n"
                "class Own extends Panel {\n"
                "  f(panel: Panel, any: any) {\n"
                "    later(this.open); later(panel.close); later(this.size); later(any.close);\n"
                "    later(Panel); later(Bare); later(super.open); any(this.open, () => {});\n"
                "    return panel.open;\n"
                "  }\n"
                "}\n"
            ),
            "kit.ts": _KIT,
        },
        {
            "a.ts": {
                "a.Own.f": (
                    "this.size: &kit.Panel.size",
                    "panel.open: &kit.Panel.open",
                    "this.open: &kit.Panel.open",
                    "later(this.open): a.later",
                    "panel.close: &kit.Panel.close",
                    "later(panel.close): a.later",
                    "later(this.size): a.later",
                    "later(any.close): a.later",
                    "later(Panel): a.later",
                    "Bare: &kit.Bare.__init__",
                    "later(Bare): a.later",
                    "super.open: &kit.Panel.open",
                    "later(super.open): a.later",
                    "() => {}: &a.Own.f.anonymous_5_65",
                )
            }
        },
    ),
    "a_function_with_a_name_owns_its_calls": Corner(
        {
            "a.js": (
                "function run() {}\n"
                "function f() {\n"
                "  run();\n"
                "  [1].map(() => { run(1); });\n"
                "  const own = () => { run(2); };\n"
                "  const table = { go: function () { run(3); }, up: () => { run(4); } };\n"
                "  function inner(at = run(5)) { return function () { run(6); }; }\n"
                "}\n"
                "exports.out = function () { run(7); };\n"
                "run(8);\n"
                "(function () { run(9); })();\n"
            ),
        },
        {
            "a.js": {
                "a.f": (
                    "function () { run(3); }: &a.f.go",
                    "() => { run(4); }: &a.f.up",
                    "run(): a.run",
                    "() => { run(1); }: &a.f.anonymous_3_10",
                    "run(1): a.run",
                ),
                "a.f.own": ("run(2): a.run",),
                "a.f.go": ("run(3): a.run",),
                "a.f.up": ("run(4): a.run",),
                "a.f.inner": (
                    "function () { run(6); }: &a.f.inner.anonymous_6_39",
                    "run(5): a.run",
                    "run(6): a.run",
                ),
                "a.out": ("run(7): a.run",),
                "a": (
                    "function () { run(7); }: &a.out",
                    "exports.out = function () { run(7); }: &a.out",
                    "run(8): a.run",
                    "(function () { run(9); })(): a.iife_func_10_1",
                    "run(9): a.run",
                ),
            }
        },
    ),
    "a_class_owns_what_its_members_do": Corner(
        {
            "a.js": (
                "function run() {}\n"
                "class A {\n"
                "  m() { run(1); function own() { run(2); } class B { n() { run(3); } } }\n"
                "  static { run(4); }\n"
                "  [run()]() { run(5); }\n"
                "}\n"
                "const C = class { m() { run(6); this.m(); } };\n"
                "run(class { m() { run(7); const own = () => { run(8); }; } });\n"
                "const mixin = (Base) => class extends Base { m() { run(9); } };\n"
            ),
        },
        {
            "a.js": {
                "a.A.m": ("run(1): a.run",),
                "a.A.m.own": ("run(2): a.run",),
                "a.A.[run()]": ("run(): a.run", "run(5): a.run"),
                "a.A.m.B.n": ("run(3): a.run",),
                "a.C.m": ("run(6): a.run", "m(): a.C.m"),
                "a.anonymous_7_4.m": ("run(7): a.run",),
                "a.anonymous_7_4.m.own": ("run(8): a.run",),
                "a.mixin.anonymous_8_24.m": ("run(9): a.run",),
                "a": (
                    "run(4): a.run",
                    "run(): a.run",
                    "run(class { m() { run(7); const own = () => { run(8); }; } }): a.run",
                ),
            }
        },
    ),
    "a_name_still_to_be_typed_owns_nothing": Corner(
        {
            "a.js": (
                "function run() {}\n"
                "class A { (at) { run(1); } m() { run(2); } }\n"
                "const table = { run, { open() { run(3); } };\n"
            ),
        },
        {
            "a.js": {
                "a.run@3": ("run(3): a.run",),
                "a": ("run, { open() { run(3); }: &a.run@3",),
                "a.A.m": ("run(2): a.run",),
            }
        },
    ),
    "an_accessor_of_a_table_is_referred_to": Corner(
        {
            "a.js": (
                "function f() {\n"
                "  function run() {}\n"
                "  function size() {}\n  function go() {}\n"
                "  Object.defineProperty(f, 'go', { get run() { return 1; }, set go(x) {} });\n"
                "  return { get run() { return 1; }, inner: { get size() { return 1; } } };\n"
                "}\n"
                "f.go = function () {};\n"
            )
        },
        {
            "a.js": {
                "a.f": (
                    "get run() { return 1; }: &a.f.run@6, &a.f.run@5",
                    "get size() { return 1; }: &a.f.size@6",
                    "set go(x) {}: &a.f.go@5",
                    "f: &a.f",
                ),
                "a": (
                    "function () {}: &a.go",
                    "f.go = function () {}: &a.go",
                ),
            },
        },
    ),
    "what_is_no_bind_hands_on_nothing": Corner(
        {
            "a.js": (
                "function run() {}\n"
                "function go() {}\n"
                "function f(x) {\n"
                "  const a = run.wrap(x), b = new run.bind(x), c = run ? x : go;\n"
                "  x([() => {}, x ? go : function () {}], { [run]: go, 'run': go });\n"
                "}\n"
                "function g(x) { return go ? x; }\n"
            )
        },
        {
            "a.js": {
                "a.f": (
                    "go: &a.go",
                    "() => {}: &a.f.anonymous_4_5",
                    "function () {}: &a.f.anonymous_4_24",
                ),
                "a.g": ("go: &a.go",),
            },
        },
    ),
    "a_function_is_stored_in_a_local_of_its_name": Corner(
        {
            "a.js": (
                "function f(at) {\n"
                "  function go() {}\n"
                "  const run = function work() { later(work); };\n"
                "  const own = () => { later(own); };\n"
                "  go ||= () => {};\n"
                "  let last = () => {}; last = () => {};\n"
                "  at.go = function go() { return go; };\n"
                "}\n"
                "const { a = () => {} } = f;\n"
                "class Held {}\n"
                "exports.Held = function () {};\n"
            )
        },
        {
            "a.js": {
                "a.f": (
                    "function go() { return go; }: &a.f.go@7",
                    "at.go = function go() { return go; }: &a.f.go, &a.f.go@7",
                    "() => {}: &a.f.anonymous_5_30, &a.f.anonymous_4_9",
                    "last = () => {}: &a.f.last",
                ),
                "a.f.run": ("work: &a.f.run",),
                "a.f.own": ("own: &a.f.own",),
                "a.f.go@7": ("go: &a.f.go@7",),
                "a": (
                    "function () {}: &a.Held@11",
                    "exports.Held = function () {}: &a.Held@11",
                    "f: &a.f",
                ),
            },
        },
    ),
    "a_template_s_name_is_the_file_s_own": Corner(
        {
            "Page.vue": (
                '<template><Lost /><Card /><b @click="lost" @open="open" @x="a.lost"/></template>\n'
                "<script>\n"
                "import Card from './Card.vue';\n"
                "function open() {}\n"
                "</script>\n"
            ),
            "Card.vue": "<script>\nexport default {};\n</script>\n",
            "b.js": "export function Lost() {}\nexport function lost() {}\n",
        },
        {
            "Page.vue": {
                "Page.vue": (
                    "open: &Page.vue.open",
                    "Card: &Card.vue",
                )
            },
        },
    ),
    "a_tag_renders_a_component_alone": Corner(
        {
            "a.tsx": (
                "import * as Prim from 'primitives';\n"
                "import { Shape, Color, Panel, Row } from './kit';\n"
                "const f = () => <Shape><Color /><Panel /><Prim.Item /><Row /></Shape>;\n"
                "function g(x: any) { x(Shape, Color, Panel, Row, [Color, Row]); }\n"
            ),
            "kit.ts": (
                "export interface Shape {}\nexport enum Color { Red }\n"
                "export class Panel {}\nexport function Row() {}\n"
                "export class Item { static Item() {} }\nexport function Item() {}\n"
            ),
        },
        {
            "a.tsx": {
                "a.f": (
                    "<Row />: &kit.Row",
                    "<Panel />: &kit.Panel",
                ),
                "a.g": ("Row: &kit.Row",),
            },
        },
    ),
    "a_name_with_twins_is_passed_on": Corner(
        {
            "a.js": (
                "if (x) { function run() {} x(run); } else { function run() {} }\n"
                "function Twin() {}\n"
                "class Twin { open() {} }\n"
                "class Own { __init__() {} }\n"
                "function Own() {}\n"
                "function f(x) { x(run, Twin, Own, <Twin />, <Own />); }\n"
                "function run() { x(run, () => run, [run], <View />); }\n"
                "class View {}\nclass View {}\n"
                "x(() => { function own() {} x(own, <Row />); class Row {} });\n"
                "x(() => { function own() {} function Row() {} x(own, <Row />); });\n"
            ),
            "b.js": (
                "import { run, Twin, Own } from './a';\n"
                "function f(x) { x(run, Twin, Own); }\n"
            ),
        },
        {
            "a.js": {
                "a.f": (
                    "<Own />: &a.Own, &a.Own@4",
                    "<Twin />: &a.Twin, &a.Twin@3",
                    "run: &a.run +, &a.run@1 +, &a.run@7 +",
                    "Twin: &a.Twin +",
                    "Own: &a.Own +, &a.Own@4.__init__ +",
                ),
                "a.run@7": (
                    "<View />: &a.View, &a.View@9",
                    "run: &a.run +, &a.run@1 +, &a.run@7 +",
                    "() => run: &a.run.anonymous_6_24",
                ),
                "a": (
                    "<Row />: &a.Row, &a.Row@10",
                    "run: &a.run +, &a.run@1 +, &a.run@7 +",
                    "() => { function own() {} x(own, <Row />); class Row {} }: &a.anonymous_9_2",
                    "own: &a.own, &a.own@11",
                    "() => { function own() {} function Row() {} x(own, <Row />); }: &a.anonymous_10_2",
                ),
            },
            "b.js": {
                "b.f": (
                    "run: &a.run +, &a.run@1 +, &a.run@7 +",
                    "Twin: &a.Twin +",
                    "Own: &a.Own +, &a.Own@4.__init__ +",
                )
            },
        },
    ),
    "a_setting_is_no_function_of_its_name": Corner(
        {
            "a.js": (
                "import { hide } from './kit';\n"
                "function f(x, show) {\n"
                "  const hide = 1, { main } = x;\n"
                "  x([show, hide, main, lost], { show, hide, main, lost });\n"
                "}\n"
                "function g(x) { x([hide], { hide }); }\n"
                "function h(x) { const { hide } = x; return () => [hide]; }\n"
                "const { go } = require('./b');\n"
                "function i() { const { hide } = lost; x([hide, go], { go, hide }); }\n"
                "{ function hide() {} x([hide]); }\n"
                "exports.last = () => {};\n"
                "exports.held = () => {};\n"
                "const held = 1;\n"
                "function j(x) { x([last], { held }, held); }\n"
            ),
            "kit.ts": _KIT,
            "b.js": "export function lost() {}\nexport function go() {}\n",
        },
        {
            "a.js": {
                "a.g": ("hide: &kit.hide",),
                "a.h": ("() => [hide]: &a.h.anonymous_6_43",),
                "a.i": ("go: &b.go",),
                "a.j": (
                    "last: &a.last",
                    "held: &a.held",
                ),
                "a": (
                    "hide: &a.hide",
                    "() => {}: &a.held, &a.last",
                    "exports.held = () => {}: &a.held",
                    "exports.last = () => {}: &a.last",
                ),
            },
        },
    ),
    "a_member_of_this_is_passed_on": Corner(
        {
            "a.ts": (
                "import { Panel } from './kit';\n"
                "import { Far } from 'far';\n"
                "function f(x: any) { x(this.close, this.size); }\n"
                "const t = {\n"
                "  run: function (x: any) { x(this.close); },\n"
                "  go(x: any) { x(this.close); },\n"
                "  own: (x: any) => { x(this.close); },\n"
                "};\n"
                "class Side { get run() { return 1; } }\n"
                "function make(): Panel { return new Panel(); }\n"
                "function h() { class In { at = (x: any) => { x(this.close); }; } }\n"
                "class Own { a = (x: any) => { x(this.close); }; b(x: any) { x(this.b, this.a, this.close); } }\n"
                "function g(x: any, p: Panel, q: Far, r: { at: Panel }) {\n"
                "  x(p.open, p.size, q.open, q.size, r.at.open, r.at.size, x.size, x.open);\n"
                "  x(make().open, make().size, new Panel().open, new Panel().size);\n"
                "  x((x as Panel).open, (x as Panel)?.close, (x as Panel).size, (x as Far).open);\n"
                "}\n"
            ),
            "kit.ts": _KIT,
            "b.js": (
                "class Box { static get run() { return 1; } run() {} }\n"
                "function f() { return this.run; }\n"
            ),
        },
        {
            "a.ts": {
                "a.f": ("this.close: &kit.Panel.close ~",),
                "a.make": ("new Panel(): new kit.Panel",),
                "a.g": (
                    "p.size: &kit.Panel.size",
                    "(x as Panel).size: &kit.Panel.size",
                    "p.open: &kit.Panel.open",
                    "make().open: &kit.Panel.open",
                    "make().size: &kit.Panel.size",
                    "new Panel().open: &kit.Panel.open",
                    "new Panel().size: &kit.Panel.size",
                    "make(): a.make",
                    "new Panel(): new kit.Panel",
                    "(x as Panel).open: &kit.Panel.open",
                    "(x as Panel)?.close: &kit.Panel.close",
                ),
                "a": (
                    "function (x: any) { x(this.close); }: &a.run",
                    "go(x: any) { x(this.close); }: &a.go",
                    "(x: any) => { x(this.close); }: &a.own, &a.Own.a",
                ),
                "a.Own.b": (
                    "this.b: &a.Own.b",
                    "this.a: &a.Own.a",
                ),
            },
            "b.js": {"b.f": ("this.run: &b.Box.run@1 ~",)},
        },
    ),
    "an_overload_s_signature_writes_under_the_name": Corner(
        {
            "a.ts": (
                "function run() {}\n"
                "function pad(x = run): string;\n"
                "function pad(x: any) { return x; }\n"
                "function outer() {\n"
                "  function pad(x = run): string;\n"
                "  function pad(x: any) { return x; }\n"
                "}\n"
                "class Own {\n"
                "  at(x = run): void;\n"
                "  at(x: any) {\n"
                "    function pad(y = run): string;\n"
                "    function pad(y: any) { return y; }\n"
                "  }\n"
                "}\n"
                "run(class { at(x = run): void; at(x: any) { run(run); } });\n"
                "function f() { class In { at() { function pad(y = run): void; function pad(y: any) {} } } }\n"
            ),
            "b.ts": (
                "import { run } from './a';\n"
                "export default class { at(x = run): void; at(x: any) { run(run); } }\n"
            ),
        },
        {
            "a.ts": {
                "a.pad": ("run: &a.run",),
                "a.outer.pad": ("run: &a.run",),
                "a.Own.at.pad": ("run: &a.run",),
                "a.anonymous_14_4.at": (
                    "run: &a.run",
                    "run(run): a.run",
                ),
                "a.f.In.at.pad": ("run: &a.run",),
                "a": (
                    "run(class { at(x = run): void; at(x: any) { run(run); } }): a.run",
                ),
            },
            "b.ts": {
                "b.default.at": (
                    "run: &a.run",
                    "run(run): a.run",
                )
            },
        },
    ),
    # `=>` is followed by a call and then by the body, as the parser reads it.
    "a_call_beside_a_functions_body_in_broken_code_is_the_functions_alone": Corner(
        {"a.js": "function run() {}\nconst go = { open: () => run() at = 1 };\n"},
        {
            "a.js": {
                "a.open": ("run(): a.run",),
                "a": ("() => run() at = 1: &a.open",),
            }
        },
    ),
    # The parser reads the call into the return type, whose `)` it misses.
    "a_call_in_a_return_type_in_broken_code_is_the_functions_alone": Corner(
        {"a.ts": "function run(cb) {}\nfunction go(): ((id)run(i => 1): y {}\n"},
        {"a.ts": {"a.go": ("i => 1: &a.go.anonymous_1_24", "run(i => 1): a.run")}},
    ),
    # Found on Nuxt, whose `InlineLinkComponent` has `__inlineLink` alone.
    "a_member_of_an_object_type_is_called_whatever_its_name_starts_with": Corner(
        {
            "a.ts": (
                "type Inline = Base & { __inline?: (n: number) => void };\n"
                "export function go(c: Inline) { return c.__inline?.(1); }\n"
            )
        },
        {"a.ts": {"a.go": ("__inline?.(1): a.Inline.__inline",)}},
    ),
    "a_class_without_a_name_owns_what_its_members_do": Corner(
        {
            "a.js": (
                "function run() {}\n"
                "class First { open() { run(); } }\n"
                "run(class { close() { run(); } at = run(); });\n"
                "const Second = class { open() { run(); } };\n"
                "const Third = class Inner { open() { run(); } };\n"
                "function f() { return class Fourth { open() { run(); } close = run(); }; }\n"
                "class Fifth { at = run; to = this.at; inner = { go() { run(); } }; static on = run; static up = run(); }\n"
            )
        },
        {
            "a.js": {
                "a.f": ("run(): a.run",),
                "a": (
                    "go() { run(); }: &a.Fifth.go",
                    "run: &a.run",
                    "run(class { close() { run(); } at = run(); }): a.run",
                    "run(): a.run",
                ),
                "a.First.open": ("run(): a.run",),
                "a.anonymous_2_4.close": ("run(): a.run",),
                "a.anonymous_2_4": ("run(): a.run",),
                "a.Second.open": ("run(): a.run",),
                "a.Inner.open": ("run(): a.run",),
                "a.f.Fourth.open": ("run(): a.run",),
                "a.f.Fourth": ("run(): a.run",),
                "a.Fifth.go": ("run(): a.run",),
            },
        },
    ),
}


def _generated(seed: int, count: int) -> dict[str, str]:
    sources = generated_file_sources(random.Random(seed), count)
    return FILES_LIBRARY | {
        f"g{index:04d}{extension}": text
        for index, (extension, text) in enumerate(sources)
    }


class TestTheRowsArePythons:
    @pytest.mark.parametrize("corner", CORNERS)
    def test_on_each_corner(self, corner: str, tmp_path: Path) -> None:
        files, rows = CORNERS[corner]
        read = Read(written_repo(tmp_path / "repo", files), tmp_path)

        assert {path: read.of(path) for path in rows} == rows
        assert _assert_same(read)

    def test_on_every_js_ts_source_the_tests_write(self, tmp_path: Path) -> None:
        files = {
            f"s{index:04d}/s{extension}": text
            for index, (extension, text) in enumerate(written_snippets())
        }

        rows = _assert_same(Read(written_repo(tmp_path / "repo", files), tmp_path))
        # The corpus must not shrink unnoticed: it wrote 5,909 rows when this
        # was written.
        assert rows > 5_000

    @pytest.mark.parametrize("seed", _SEEDS)
    def test_on_generated_files(self, seed: int, tmp_path: Path) -> None:
        files = _generated(seed, _GENERATED)

        rows = _assert_same(Read(written_repo(tmp_path / "repo", files), tmp_path))
        # 2,400 rows or more for each seed.
        assert rows > 1_500

    def test_on_damaged_sources(self, tmp_path: Path) -> None:
        rng = random.Random(_SEEDS[0])
        sources = rng.sample(written_snippets(), _DAMAGED)
        sources += generated_file_sources(rng, _DAMAGED // 2)
        files = {
            f"d{index:04d}{extension}": damaged(rng, text)
            for index, (extension, text) in enumerate(sources)
        }

        read = Read(written_repo(tmp_path / "repo", FILES_LIBRARY | files), tmp_path)
        # Which files are drawn, and so how many rows they write, changes with
        # every source a test adds.
        assert _assert_same(read) > 1_500


def _of_the_elements() -> SemanticFacts:
    row = _declared(_Point("ui.tsx", 2, 7))
    return SemanticFacts(
        checked_files=frozenset({"a.tsx", "ui.tsx"}),
        resolved_call_sites={
            ("a.tsx", 2, 17, "Lost"): row,
            ("a.tsx", 2, 42, "Row"): row,
        },
        external_sites={("a.tsx", 2, 23, "Card")},
    )


ELEMENTS = Compiled(
    {
        "a.tsx": (
            "import { Card } from './ui';\n"
            "const f = () => <Lost><Card /><Card /><ui.Row /></Lost>;\n"
        ),
        "ui.tsx": "export function Card() {}\nexport function Row() {}\n",
    },
    _of_the_elements,
)


class TestWhatTheCompilerSays:
    def test_of_an_element_is_what_it_renders(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        files, facts = ELEMENTS
        _answering(monkeypatch, facts())

        read = Read(written_repo(tmp_path / "repo", files), tmp_path)

        assert read.of("a.tsx") == {
            "a.f": ("<ui.Row />: &ui.Row", "<Card />: &ui.Card", "<Lost>: &ui.Row")
        }
        assert _assert_same(read) == 3

    @pytest.mark.parametrize("seed", _SEEDS[:2])
    def test_on_answers_invented_for_generated_files(
        self, seed: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        files = _generated(seed, _GENERATED)
        _answering(monkeypatch, _invented(files, seed))

        read = Read(written_repo(tmp_path / "repo", files), tmp_path)

        assert _assert_same(read) > 1_500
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

        assert _assert_same(read) > 1_500
        assert read.python.compiler.calls
        assert read.python.compiler.expression_types


@pytest.fixture(scope="module")
def generated(tmp_path_factory: pytest.TempPathFactory) -> Read:
    """One generated repository, for the tests that ask the engine again."""
    root = tmp_path_factory.mktemp("read")
    return Read(written_repo(root / "repo", _generated(_SEEDS[0], 40)), root)


class TestTheEngineIsAsked:
    def test_on_one_thread_two_and_every_core(self, generated: Read) -> None:
        def on(threads: int) -> JsTsRunEdges:
            made = engine_frame.new_engine(threads)
            assert made is not None, "the extension lacks the engine; rebuild it"
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(engine_frame, "engine", lambda: made)
                return generated.engine()

        one = on(1)

        for many in (generated.engine(), on(2)):
            assert (many.files, many.followed) == (one.files, one.followed)

    def test_a_file_it_cannot_read_writes_nothing(self, tmp_path: Path) -> None:
        source = "function go() {}\ngo();\n"
        files = {"a.js": source, "b.js": source, "c.py": "def f(): f()\n"}
        read = Read(written_repo(tmp_path / "repo", files), tmp_path)
        assert _assert_same(read) == 2
        disk = read.linked_to_the_disk()
        (read.repo / "a.js").unlink()
        asked = [f"{PROJECT}.{name}" for name in ("a", "b", "c", "gone")]

        def rows(linked: JsTsLinkedHandle) -> list[int]:
            found = run_edges(linked, asked).files
            return [len(found[module_qn].rows) for module_qn in asked]

        assert rows(disk) == [0, 1, 0, 0]
        # One whose bytes the run holds is read from them.
        assert rows(read.linked) == [1, 1, 0, 0]

    def test_an_extension_without_it_is_named(
        self, generated: Read, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(engine_frame, "engine", object)

        with pytest.raises(RuntimeError, match=re.escape(ex.JS_TS_ENGINE_MISSING)):
            run_edges(generated.linked, [])
