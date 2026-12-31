"""The callable-flow closure's read of a JavaScript or TypeScript file on the
engine against py-tree-sitter's
(`rust/cgr_graph_rs/src/engine/js_ts/flow_scan.rs`), as
`test_go_flow_scan.py` compares Go's.

A sync with the family on the engine reads the
files its closure meets there, in a batch on the engine's pool. Each source
below is read both ways and the two must match field for field.
"""

from __future__ import annotations

import json
import random
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path

import pytest
from tree_sitter import QueryCursor

from codebase_rag import constants as cs
from codebase_rag import js_ts_engine
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.callable_flow_scope import (
    FileFlowFunctions,
    engine_file_flow,
)
from codebase_rag.parsers.utils import sorted_captures
from codebase_rag.tests.js_ts_calls_harness import SELECTION, damaged, written_repo
from codebase_rag.tests.js_ts_engine_corpus import written_snippets
from codebase_rag.tests.test_go_engine_incremental import Synced
from codebase_rag.tests.test_js_ts_engine_flow import _generated
from codebase_rag.types_defs import EngineFlowScan
from codebase_rag.utils.source_encoding import grammar_bytes

_JS, _TS, _TSX = (
    cs.SupportedLanguage.JS,
    cs.SupportedLanguage.TS,
    cs.SupportedLanguage.TSX,
)
_LANGUAGES = {
    ".js": _JS,
    ".jsx": _JS,
    ".mjs": _JS,
    ".cjs": _JS,
    ".ts": _TS,
    ".mts": _TS,
    ".cts": _TS,
    ".tsx": _TSX,
    ".vue": _TSX,
    ".svelte": _TSX,
    ".astro": _TSX,
}
_SEEDS = (6101, 6102)
_GENERATED = 40
_DAMAGED = 400
_PYTHON = ",".join(f"{language}=python" for language in sorted(cs.JS_TS_LANGUAGES))
# How many differences a failure shows.
_SHOWN = 3

_SOURCES = {
    "invoked.ts": (
        "function run(ctx: number, cb: () => void, { a }: any, ...rest: any) { cb(); rest(); }\n"
        "const twice = (cb, cb2) => { cb(); cb2(); };\n"
        "const one = cb => cb();\n"
        "function shadowed(cb) { (function (cb) { cb(); })(); (() => cb())(); }\n"
        "function dup(cb, cb) { cb(); }\n"
        "class Box { open(cb) { cb(); } #shut = (cb) => cb(); static make(cb) { return cb; } }\n"
        "function none() {}\n"
    ),
    "names.js": (
        "const outer = wrap(() => { list.map((at) => at()); });\n"
        "const { a, b } = { a: () => 1 };\n"
        "const [c] = [() => 1], d = 1, e = (cb) => cb();\n"
        "exports.pick = (cb) => cb();\n"
        "const f = function (cb) { cb(); }, g = function named(cb) { cb(); };\n"
        "export default (cb) => cb();\n"
        "function* gen(cb) { cb(); }\n"
    ),
    "stored.ts": (
        "export const kept = function (cb) { cb(); }, own = function inner(cb) { cb(); };\n"
        "export const cast = ((cb) => cb()) as Fn;\n"
        "class Box { held = (cb) => cb(); static still = function (cb) { cb(); }; ['at'] = () => 1; }\n"
        "const table = { keyed: (cb) => cb(), short(cb) { cb(); }, 'quoted': function (cb) { cb(); } };\n"
        "exports.member = (cb) => cb(); exports.named = function other(cb) { cb(); };\n"
        "exports['at'] = (cb) => cb(); let late; late = (cb) => cb();\n"
        "Box.prototype.proto = function (cb) { cb(); };\n"
        "module.exports = (cb) => cb(); wrap((cb) => cb()); (function () {})();\n"
    ),
    "whole.js": "module.exports = function whole(cb) { cb(); };\n",
    # The parser takes the field for one whose name is missing.
    "unnamed.js": "class C {\n   = function given(cb) { cb(); };\n}\n",
    "default.ts": "export default (cb) => { cb(); };\n",
    "forwards.ts": (
        "function wrap(ctx: number, cb: any) {\n"
        "  reg.run(ctx, cb); run(/* first */ cb as any, ctx);\n"
        "  run(cb!.bind(null), cb.call(ctx), cb.other()); new Box(cb);\n"
        "  get()(cb); held[1](cb); run(...cb); this.#run(cb); run`${cb}`;\n"
        "  const inner = () => { run(cb); };\n"
        "}\n"
    ),
    "aliases.ts": (
        "import { runCallback as invoke, type Fn as F, default as whole } from './registry';\n"
        "import { 'a.b' as dotted, plain } from './registry';\n"
        "export function go(cb) { invoke(cb); dotted(cb); plain(cb); return invoke; }\n"
        "const made = whole(); made(invoke);\n"
    ),
    "returns.ts": (
        "function a() { return invoke; }\n"
        "function b() { return invoke as any; }\n"
        "function c() { return (invoke); }\n"
        "function d() { return r.run; }\n"
        "function e() { return make(); }\n"
        "function f() { const g = () => { return inner; }; class T { h() { return own; } } return g; }\n"
        "function h() { return a, b; }\n"
        "function i() { if (x) { return one; } return two!.bind(this); }\n"
        "declare function j(): void;\n"
        "interface K { l(): void }\n"
    ),
    "calls.ts": (
        "const clean = setup(1); clean();\n"
        "function f() { const g = api.make() as any; g(handler); let v = 3; v(); }\n"
        "function outer() { const made = factory(); return () => { made(one); }; }\n"
        "function apart() { const lone = factory2(); }\n"
        "function elsewhere() { lone(); }\n"
        "run(1, handler, () => {}, function () {}, obj.method, obj?.other, this.#own, new X(), async () => {});\n"
        "var { x } = pick(); x(); let y; y = later(); y();\n"
        "make()(handler);\n"
    ),
    "types.ts": (
        "class A {}\nabstract class B {}\ninterface C {}\nenum D {}\ntype E = 1;\n"
        "namespace F { class G {} }\nconst H = class I {}, J = class {};\n"
    ),
    "view.tsx": (
        "export const View = ({ onClose }) => <Panel onClose={() => onClose()} run={run(onClose)} />;\n"
    ),
    "part.vue": (
        "<template><Panel @close='run(show)' /></template>\n"
        "<script setup lang='ts'>\nconst use = (cb: any) => { cb(); };\nuse(show);\n</script>\n"
    ),
    "broken.ts": "function a( { run(cb) }\nfunction b(cb) { cb(); }\nconst c = (cb) => { run(cb;\n",
    "empty.js": "",
}


def _python(name: str, source: bytes) -> FileFlowFunctions:
    language = _LANGUAGES[Path(name).suffix]
    held = load_parsers()[1][language]
    parser = held[cs.KEY_PARSER]
    assert parser is not None
    root = parser.parse(grammar_bytes(source, language, Path(name))).root_node
    functions = sorted_captures(QueryCursor(held[cs.QUERY_FUNCTIONS]), root)
    classes = sorted_captures(QueryCursor(held[cs.QUERY_CLASSES]), root)
    return FileFlowFunctions(
        functions.get(cs.CAPTURE_FUNCTION, ()),
        language,
        root,
        class_nodes=classes.get(cs.CAPTURE_CLASS, ()),
    )


def _engine(sources: Mapping[str, bytes]) -> list[FileFlowFunctions]:
    asked = [
        (name, _LANGUAGES[Path(name).suffix], source)
        for name, source in sources.items()
    ]
    read = js_ts_engine.js_ts_flow_scans(asked)
    flows: list[FileFlowFunctions] = []
    for (_name, language, _source), scan in zip(asked, read, strict=True):
        assert scan is not None
        flows.append(engine_file_flow(scan, language))
    return flows


def _fields(flow: FileFlowFunctions) -> tuple[object, ...]:
    return flow.functions, flow.classes, flow.calls, flow.has_closure_calls


def _assert_same(sources: Mapping[str, str]) -> int:
    """How many functions the two read alike in the files of `sources`."""
    encoded = {name: text.encode() for name, text in sources.items()}
    differ: list[str] = []
    read = 0
    for (name, source), engine in zip(encoded.items(), _engine(encoded), strict=True):
        python = _python(name, source)
        read += len(python.functions)
        differ += [
            f"{name}: python {expected}\n{name}: engine {found}\n{source!r}"
            for expected, found in zip(_fields(python), _fields(engine), strict=True)
            if expected != found
        ]
    assert not differ, f"{len(differ)} differ:\n" + "\n".join(differ[:_SHOWN])
    return read


@pytest.mark.parametrize("name", _SOURCES)
def test_the_engine_reads_a_file_as_py_tree_sitter_does(name: str) -> None:
    _assert_same({name: _SOURCES[name]})


@pytest.mark.parametrize("name", ["stored.ts", "whole.js", "default.ts"])
def test_a_function_goes_by_the_name_the_graph_holds_it_under(
    name: str, tmp_path: Path
) -> None:
    # The closure asks the graph for a function's callers, and for the file
    # that defines a name, by these. One the graph names by its position may
    # go by another name here: an edge into such a one always counts.
    repo = written_repo(tmp_path / "repo", {name: _SOURCES[name]})
    graph = Synced(repo, tmp_path, spec=_PYTHON).graph
    nodes = [line.split("\t") for line in graph if line.startswith("N\t")]
    functions = [
        json.loads(qualified_name).rpartition(cs.SEPARATOR_DOT)[2]
        for _kind, label, qualified_name, *_props in nodes
        if label in (cs.NodeLabel.FUNCTION, cs.NodeLabel.METHOD)
    ]
    held = {name for name in functions if not any(map(str.isdigit, name))}
    assert held or name == "default.ts"

    (flow,) = _engine({name: _SOURCES[name].encode()})

    assert held <= {function.name for function in flow.functions}


def _numbered(sources: Iterable[tuple[str, str]]) -> dict[str, str]:
    return {f"s{index}{ext}": text for index, (ext, text) in enumerate(sources)}


def test_on_every_source_the_tests_write() -> None:
    assert _assert_same(_numbered(written_snippets())) > 5_000


@pytest.mark.parametrize("seed", _SEEDS)
def test_on_generated_files(seed: int) -> None:
    assert _assert_same(_generated(seed, _GENERATED)) > 200


def test_on_damaged_sources() -> None:
    rng = random.Random(_SEEDS[0])
    sources = rng.sample(written_snippets(), _DAMAGED)
    assert _assert_same(_numbered((ext, damaged(rng, text)) for ext, text in sources))


def test_a_wide_source_is_read_as_the_grammar_is_handed_it() -> None:
    # A UTF-16 file with its mark, re-encoded as UTF-8 for the grammar
    # (`grammar_bytes`, #3153).
    source = "﻿function run(cb) { cb(); }\n".encode("utf-16-le")

    (flow,) = _engine({"a.js": source})

    assert _fields(flow) == _fields(_python("a.js", source))
    assert [fn.name for fn in flow.functions] == ["run"]


# registry.ts invokes its parameter and plugins.ts hands it a function;
# box.js's factory is the closure call's, and reader.ts calls only what
# invokes nothing. util.ts is what the sync edits.
_FLOW_REPO = {
    "util.ts": "export function log(text: string) {}\n",
    "registry.ts": (
        "import { log } from './util';\n"
        "export function runCallback(fn: any) { log('running'); return fn(); }\n"
        "export function wrap(fn: any) { return runCallback(fn); }\n"
        "export function describe() { return 'registry'; }\n"
    ),
    "plugins.ts": (
        "import { wrap as handOn } from './registry';\n"
        "function onStart() { return 1; }\n"
        "export function main() { return handOn(onStart); }\n"
    ),
    "box.js": (
        "import { log } from './util';\n"
        "export function make() { log('new'); return invoke; }\n"
        "function invoke(cb) { return cb(); }\n"
    ),
    "user.tsx": (
        "import { make } from './box';\n"
        "function one() { return 1; }\n"
        "export function use() { const f = make(); return f(one); }\n"
    ),
    "part.vue": (
        "<script setup>\nimport { wrap } from './registry';\n"
        "const shown = () => 2;\nwrap(shown);\n</script>\n"
    ),
    "reader.ts": (
        "import { describe } from './registry';\n"
        "export function show() { return describe(); }\n"
    ),
}


def test_a_sync_reads_its_files_on_the_engine_and_plans_as_python_does(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The same edit with the engine's read, with an engine from before it, and
    # with the family on Python: the three re-parse the same files, and only
    # the first reads them on the engine.
    batches: list[int] = []
    read: Callable[
        [Sequence[tuple[str, cs.SupportedLanguage, bytes]]],
        list[EngineFlowScan | None],
    ] = js_ts_engine.js_ts_flow_scans

    def counted(
        sources: Sequence[tuple[str, cs.SupportedLanguage, bytes]],
    ) -> list[EngineFlowScan | None]:
        batches.append(len(sources))
        return read(sources)

    def planned(name: str, spec: str, is_read: bool) -> set[str]:
        monkeypatch.setattr(js_ts_engine, "reads_flow", lambda: is_read)
        repo = written_repo(tmp_path / name / "repo", _FLOW_REPO)
        synced = Synced(repo, tmp_path / name, spec=spec)
        batches.clear()
        # What it exports changes, so the files that call into it join.
        written_repo(repo, {"util.ts": "export function log(text: any) {}\n"})
        synced.run()
        assert synced.held is not None
        return set(synced.held._reparsed_file_keys)

    monkeypatch.setattr(js_ts_engine, "js_ts_flow_scans", counted)
    on_the_engine = planned("engine", SELECTION, is_read=True)
    assert sum(batches) > 0
    assert planned("before", SELECTION, is_read=False) == on_the_engine
    assert batches == []
    assert planned("python", _PYTHON, is_read=True) == on_the_engine
    assert batches == []

    assert on_the_engine >= set(_FLOW_REPO) - {"reader.ts"}
