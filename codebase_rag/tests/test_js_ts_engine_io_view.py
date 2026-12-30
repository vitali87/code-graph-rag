"""The I/O group's view of JavaScript and TypeScript on the Rust engine
(docs/reports/PHASE4_JSTS.md, section 6 and step 9).

With the `io` capture group on, the engine walks the calls of the JS/TS files
as it does with the group off, and lists each caller: its node's span, and the
callee of each call under it. Python's I/O access and flow walks run on those
callers (`engine_io_view.py`), the flow walk's `resolve_function_call`
answered from the caller's table. The graph is Python's to the byte, on
`IO_CORNERS`, which holds what a value passes through on its way from a read
to a write, and on generated files that mix all of it.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from collections.abc import Callable, Iterable, MutableMapping, Sequence
from contextlib import ExitStack
from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag import engine_frame, graph_updater
from codebase_rag.capture import resolve_capture
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.js_ts_engine import CallWriter
from codebase_rag.parsers.call_processor import CallProcessor
from codebase_rag.parsers.call_resolver import CallResolver
from codebase_rag.parsers.engine_io_view import EngineIoFile
from codebase_rag.tests.js_ts_calls_harness import SELECTION, written_repo
from codebase_rag.tests.test_go_engine_incremental import (
    Synced,
    _assert_engines_agree,
    _assert_fresh,
)
from codebase_rag.types_defs import JsTsCaller, JsTsFileEdges, JsTsFollowed

_PYTHON = cs.IndexEngine.PYTHON.value
_IO_RELATIONSHIPS = tuple(
    f"\t{rel}\t" for rel in cs.CAPTURE_GROUP_RELS[cs.CaptureGroup.IO]
)
_SEED = 9301
_GENERATED = 12

# ---------------------------------------------------------------------------
# What a value passes through between a read and a write.
# ---------------------------------------------------------------------------

_HELPERS = (
    "import { writeFileSync } from 'fs';\n"
    "export function save(held, at = 'saved.txt') { writeFileSync(at, held); }\n"
    "export function same(held) { return held; }\n"
    "export function token() { return process.env.TOKEN; }\n"
)

IO_CORNERS: dict[str, dict[str, str]] = {
    "helpers_of_another_file": {
        "help.ts": _HELPERS,
        "app.ts": (
            "import { save, same, token as secret } from './help';\n"
            "export function run() {\n"
            "  const key = secret();\n"
            "  save(key);\n"
            "  save(same(key), 'other.txt');\n"
            "}\n"
        ),
    },
    "a_namespace_and_a_reexport": {
        "help.js": _HELPERS,
        "index.js": "export * from './help';\nexport { save as keep } from './help';\n",
        "app.js": (
            "import * as all from './index';\n"
            "export function run() {\n"
            "  const key = all.token();\n"
            "  all.keep(key);\n"
            "}\n"
        ),
    },
    "methods_and_fields": {
        "store.ts": (
            "import { writeFileSync } from 'fs';\n"
            "export class Store {\n"
            "  held = this.read();\n"
            "  static first = Store.open(process.env.FIRST);\n"
            "  static open(name) { console.log(name); return new Store(); }\n"
            "  read() { return process.env.HELD; }\n"
            "  put(value) { writeFileSync('store.txt', value); }\n"
            "  swap() { const old = this.read(); this.put(old); return old; }\n"
            "}\n"
            "export function use() {\n"
            "  const store = new Store();\n"
            "  store.put(store.swap());\n"
            "}\n"
        ),
    },
    "callbacks_and_named_functions_in_functions": {
        "app.js": (
            "const fs = require('fs');\n"
            "function log(value) { console.log(value); }\n"
            "function all(names) {\n"
            "  const key = process.env.KEY;\n"
            "  names.forEach((name) => { log(key); fs.writeFileSync(name, key); });\n"
            "  function inner(value) { log(value); }\n"
            "  inner(key);\n"
            "}\n"
            "all([]);\n"
        ),
    },
    "the_files_top_level": {
        "app.mjs": (
            "import { readFileSync } from 'node:fs';\n"
            "import { save } from './help.mjs';\n"
            "const text = readFileSync('in.txt');\n"
            "save(text);\n"
            "save(process.env.LAST);\n"
        ),
        "help.mjs": _HELPERS,
    },
    "a_name_another_language_holds": {
        "work.py": "def save(held):\n    print(held)\n",
        "work.js": (
            "function save(held) { console.log(held); }\n"
            "export function run() { save(process.env.HOLDER); }\n"
        ),
    },
    "a_component": {
        "Page.vue": (
            "<template><p>{{ name }}</p></template>\n"
            '<script setup lang="ts">\n'
            "import { save } from './help';\n"
            "const name = process.env.NAME;\n"
            "save(name);\n"
            "</script>\n"
        ),
        "help.ts": _HELPERS,
    },
    "a_parameters_decorator": {
        "app.ts": (
            "function inject(held) { console.log(held); }\n"
            "const key = process.env.PLACED;\n"
            "class Panel { open(@inject(key) dep, other) { return dep; } }\n"
        ),
    },
    "a_script_named_by_its_first_line": {
        "tools/start": (
            "#!/usr/bin/env node\n"
            "const { writeFileSync } = require('fs');\n"
            "function keep(value) { writeFileSync('kept.txt', value); }\n"
            "keep(process.env.STARTED);\n"
        ),
    },
    "a_topic": {
        "send.js": (
            "const { Kafka } = require('kafkajs');\n"
            "async function post(payload) {\n"
            "  const producer = new Kafka({}).producer();\n"
            "  const value = process.env.INPUT;\n"
            "  await producer.send({ topic: 'audit', messages: [{ value }] });\n"
            "  await producer.send({ topic: 'late', messages: [{ value: payload }] });\n"
            "}\n"
        ),
    },
    "a_route": {
        "server.js": (
            "const express = require('express');\n"
            "const { save } = require('./help');\n"
            "const app = express();\n"
            "function update(req, res) { save(req.body); res.send('ok'); }\n"
            "app.post('/items', update);\n"
        ),
        "help.js": (
            "const { writeFileSync } = require('fs');\n"
            "exports.save = function (held) { writeFileSync('items.txt', held); };\n"
        ),
        "client.ts": (
            "export async function send(item: string) {\n"
            "  return fetch('http://localhost/items', { method: 'POST', body: item });\n"
            "}\n"
        ),
    },
}


# ---------------------------------------------------------------------------
# Generated files that mix them.
# ---------------------------------------------------------------------------

_SUFFIXES = (".js", ".ts", ".mjs", ".tsx", ".jsx")


class _Writer:
    """Writes the files of a generated project: functions, classes and top
    levels that read, pass on and write values, over what other files export."""

    def __init__(self, seed: int, count: int) -> None:
        self.random = random.Random(seed)
        self.names = [
            f"m{at}{self.random.choice(_SUFFIXES)}" for at in range(max(count, 2))
        ]
        self.fresh = 0

    def files(self) -> dict[str, str]:
        return {name: self._file(at) for at, name in enumerate(self.names)}

    def _file(self, at: int) -> str:
        others = self.random.sample(
            [index for index in range(len(self.names)) if index != at],
            min(2, len(self.names) - 1),
        )
        self.callables = [f"run{at}", f"pass{at}", f"keep{at}"]
        lines = [
            "import { readFileSync, writeFileSync, createWriteStream } from 'fs';",
            f"import {{ run{others[0]}, pass{others[0]} as other }} from './m{others[0]}';",
        ]
        self.callables += [f"run{others[0]}", "other"]
        if len(others) > 1:
            lines.append(f"import * as space from './m{others[1]}';")
            self.callables += [f"space.run{others[1]}", f"space.pass{others[1]}"]
        lines += [
            f"export function run{at}(a, b = 1) {{ {self._body('a', 'b')} }}",
            f"export const pass{at} = (a, ...rest) => {{ {self._body('a')} }};",
            f"function keep{at}({{ held }}, c) {{ {self._body('held', 'c')} }}",
            self._class(at),
            *(self._statement([], 1) for _ in range(3)),
            f"export default run{at};",
        ]
        return "\n".join(lines) + "\n"

    def _class(self, at: int) -> str:
        members = ("read", "put", "swap")
        self.own = [f"this.{member}" for member in members]
        body = [
            f"  held = {self._value([])};",
            f"  static first = {self._value([])};",
            f"  constructor(a) {{ {self._body('a')} }}",
            *(f"  {member}(a, b) {{ {self._body('a', 'b')} }}" for member in members),
        ]
        self.own = []
        return "\n".join([f"export class C{at} {{", *body, "}"])

    own: Sequence[str] = ()

    def _body(self, *known: str) -> str:
        names = list(known)
        return " ".join(
            self._statement(names, 0) for _ in range(self.random.randint(2, 5))
        )

    def _new(self, names: list[str]) -> str:
        self.fresh += 1
        name = f"v{self.fresh}"
        names.append(name)
        return name

    def _called(self) -> str:
        return self.random.choice([*self.callables, *self.own, *self.own])

    def _value(self, names: Sequence[str]) -> str:
        made = [
            f"process.env.K{self.random.randrange(4)}",
            f"readFileSync('in{self.random.randrange(3)}.txt')",
            f"{self._called()}({self._arguments(names)})",
            "'plain'",
        ]
        if names:
            made += [self.random.choice(names)] * 3
        return self.random.choice(made)

    def _arguments(self, names: Sequence[str]) -> str:
        return ", ".join(
            self.random.choice(
                [*names, "1", f"process.env.K{self.random.randrange(4)}"]
            )
            for _ in range(self.random.randint(0, 2))
        )

    def _statement(self, names: list[str], depth: int) -> str:
        choices: list[Callable[[], str]] = [
            lambda: f"const {self._new(names)} = {self._value(names[:])};",
            lambda: f"writeFileSync('out.txt', {self._value(names)});",
            lambda: f"console.log({self._value(names)});",
            lambda: f"{self._called()}({self._arguments(names)});",
        ]
        if depth == 0:
            choices += [
                lambda: f"return {self._value(names)};",
                lambda: (
                    f"[1].forEach((x) => {{ {self._statement([*names, 'x'], 2)} }});"
                ),
                lambda: (
                    f"if (b0) {{ {self._statement(names[:], 2)} }}"
                    f" else {{ {self._statement(names[:], 2)} }}"
                ),
                lambda: self._nested(names),
                lambda: self._stream(names),
                lambda: self._object(names),
            ]
        return self.random.choice(choices)()

    def _nested(self, names: list[str]) -> str:
        self.fresh += 1
        inner = f"inner{self.fresh}"
        body = self._statement([*names, "z"], 2)
        return f"function {inner}(z) {{ {body} }} {inner}({self._value(names)});"

    def _stream(self, names: list[str]) -> str:
        self.fresh += 1
        stream = f"stream{self.fresh}"
        return (
            f"const {stream} = createWriteStream('log.txt');"
            f" {stream}.write({self._value(names)});"
        )

    def _object(self, names: list[str]) -> str:
        self.fresh += 1
        made = f"made{self.fresh}"
        kind = self.random.choice([name for name in self.callables if "run" in name])
        owner = kind.replace("run", "C")
        return f"const {made} = new {owner}(1); {made}.put({self._value(names)});"


def generated_files(seed: int, count: int) -> dict[str, str]:
    return _Writer(seed, count).files()


@pytest.fixture(autouse=True)
def _with_every_group(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = resolve_capture([cs.CAPTURE_TOKEN_ALL])
    monkeypatch.setattr(graph_updater, "default_capture", lambda: captured)


class Asked:
    """What the engine's call pass answered, each time with the names it left
    unresolved, by which a test tells its own run's from another's
    (`--engine-mode both`), and the JS/TS files Python's pass walked."""

    def __init__(self) -> None:
        self.answered: list[
            tuple[MutableMapping[str, set[str]], dict[str, JsTsFileEdges]]
        ] = []
        self.walked: list[tuple[CallProcessor, Path]] = []

    def files(self, run: Synced) -> dict[str, JsTsFileEdges]:
        """What the engine answered for each module of the last pass of `run`."""
        noted = _held(run).factory.import_processor.unresolved_references
        passes = [files for into, files in self.answered if into is noted]
        return passes[-1] if passes else {}

    def callers(self, run: Synced) -> dict[str, JsTsCaller]:
        return {
            caller.qualified_name: caller
            for edges in self.files(run).values()
            for caller in edges.callers
        }

    def on_python(self, run: Synced) -> list[str]:
        processor = _held(run).factory.call_processor
        return [
            path.name
            for by, path in self.walked
            if by is processor and not path.name.endswith((cs.EXT_PY, cs.EXT_GO))
        ]


@pytest.fixture
def asked(monkeypatch: pytest.MonkeyPatch) -> Asked:
    made = Asked()
    real_write, real_finish = CallWriter.write, CallWriter.finish
    walked: dict[CallWriter, dict[str, JsTsFileEdges]] = defaultdict(dict)
    real_walk = CallProcessor.process_calls_in_file

    def writing(self: CallWriter, module_qn: str, edges: JsTsFileEdges) -> None:
        walked[self][module_qn] = edges
        real_write(self, module_qn, edges)

    def finishing(self: CallWriter, followed: JsTsFollowed) -> None:
        made.answered.append((self.unresolved, walked.pop(self, {})))
        real_finish(self, followed)

    def walking(self: CallProcessor, file_path: Path, *args, **kwargs) -> None:
        made.walked.append((self, file_path))
        real_walk(self, file_path, *args, **kwargs)

    monkeypatch.setattr(CallWriter, "write", writing)
    monkeypatch.setattr(CallWriter, "finish", finishing)
    monkeypatch.setattr(CallProcessor, "process_calls_in_file", walking)
    return made


def _held(run: Synced) -> GraphUpdater:
    assert run.held is not None
    return run.held


def _io_lines(run: Synced) -> list[str]:
    """The relationships of the I/O group in the graph `run` left."""
    return [line for line in run.graph if any(rel in line for rel in _IO_RELATIONSHIPS)]


def _flows(run: Synced) -> set[tuple[str, str]]:
    """The FLOWS_TO of the graph, by the names of their ends within the
    project."""
    return {
        (_within(fields[3]), _within(fields[5]))
        for line in run.graph
        if (fields := line.split("\t"))[1] == cs.RelationshipType.FLOWS_TO
    }


def _within(name: str) -> str:
    return name.strip('"').removeprefix("demo.").removeprefix("resource::")


def _on_both(repo: Path, scratch: Path, held_open: ExitStack) -> tuple[Synced, Synced]:
    return (
        Synced(repo, scratch / "python", held_open, spec=_PYTHON),
        Synced(repo, scratch / "rust", held_open, spec=SELECTION),
    )


# The flow each corner is about, from the read to the write, and one step of
# it that only what a call reaches gives.
_CORNER_FLOWS = {
    "helpers_of_another_file": {
        ("ENV::TOKEN", "FILE::<dynamic>"),
        ("help.token", "app.run"),
        ("app.run", "help.same"),
    },
    "a_namespace_and_a_reexport": {
        ("ENV::TOKEN", "FILE::<dynamic>"),
        ("app.run", "help.save"),
    },
    "methods_and_fields": {
        ("ENV::HELD", "FILE::store.txt"),
        ("ENV::FIRST", "STDOUT::<dynamic>"),
        ("store.Store.swap", "store.Store.put"),
        ("store", "store.Store.open"),
    },
    "callbacks_and_named_functions_in_functions": {
        ("ENV::KEY", "FILE::<dynamic>"),
        ("app.all", "app.log"),
        ("app.all", "app.all.inner"),
    },
    "the_files_top_level": {
        ("FILE::in.txt", "FILE::<dynamic>"),
        ("app", "help.save"),
    },
    "a_name_another_language_holds": {
        ("ENV::HOLDER", "STDOUT::<dynamic>"),
        ("work.js.run", "work.js.save"),
    },
    "a_component": {
        ("ENV::NAME", "FILE::<dynamic>"),
        ("Page.vue", "help.save"),
    },
    "a_parameters_decorator": {
        ("ENV::PLACED", "STDOUT::<dynamic>"),
        ("app", "app.inject"),
    },
    "a_script_named_by_its_first_line": {("ENV::STARTED", "FILE::kept.txt")},
    "a_topic": {
        ("ENV::INPUT", "TOPIC::kafka::audit"),
        ("send.post", "TOPIC::kafka::late"),
    },
}


class TestTheIoGroupsView:
    @pytest.mark.parametrize("corner", sorted(IO_CORNERS))
    def test_each_corner(self, corner: str, tmp_path: Path, asked: Asked) -> None:
        repo = written_repo(tmp_path / "repo", IO_CORNERS[corner])
        with ExitStack() as held_open:
            python, rust = _on_both(repo, tmp_path, held_open)

            _assert_engines_agree(python, rust, fresh=True)
            assert _io_lines(rust)
            assert _flows(rust) >= _CORNER_FLOWS.get(corner, set()), _flows(rust)
            assert asked.callers(rust)
            assert asked.on_python(rust) == []
            assert not asked.callers(python)

    @pytest.mark.parametrize("seed", range(_SEED, _SEED + 3))
    def test_on_generated_files(self, seed: int, tmp_path: Path, asked: Asked) -> None:
        files = generated_files(seed, _GENERATED)
        repo = written_repo(tmp_path / "repo", files)
        with ExitStack() as held_open:
            python, rust = _on_both(repo, tmp_path, held_open)

            _assert_engines_agree(python, rust, fresh=True)
            assert len(_flows(rust)) > _GENERATED
            assert len(asked.files(rust)) == len(files)
            assert asked.on_python(rust) == []

    def test_on_one_thread_two_and_every_core(self, tmp_path: Path) -> None:
        repo = written_repo(tmp_path / "repo", generated_files(_SEED, _GENERATED))
        graphs: list[list[str]] = []
        for threads in (1, 2, 0):
            made = engine_frame.new_engine(threads)
            assert made is not None, "the extension lacks the engine; rebuild the crate"
            with pytest.MonkeyPatch.context() as patch, ExitStack() as held_open:
                patch.setattr(engine_frame, "engine", lambda made=made: made)
                scratch = tmp_path / f"t{threads}"
                graphs.append(Synced(repo, scratch, held_open, spec=SELECTION).graph)

        one, *others = graphs
        assert all(other == one for other in others)

    def test_the_calls_are_those_of_a_run_without_the_group(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, asked: Asked
    ) -> None:
        # What the walks ask is resolved apart from the calls, so the edges
        # of the calls say the same whether the group is captured or not.
        repo = written_repo(tmp_path / "repo", generated_files(_SEED, _GENERATED))
        with ExitStack() as held_open:
            on = Synced(repo, tmp_path / "on", held_open, spec=SELECTION)
            with_group = asked.files(on)
            without = resolve_capture([f"{cs.CAPTURE_DROP_PREFIX}io"])
            monkeypatch.setattr(graph_updater, "default_capture", lambda: without)
            off = Synced(repo, tmp_path / "off", held_open, spec=SELECTION)
            without_group = asked.files(off)

        assert any(edges.callers for edges in with_group.values())
        assert not any(edges.callers for edges in without_group.values())
        for module_qn, edges in with_group.items():
            assert edges.rows == without_group[module_qn].rows
            assert edges.unresolved == without_group[module_qn].unresolved

    def test_the_flow_walks_callees_are_the_engines(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        answered: list[tuple[CallResolver, str, tuple[str, str] | None]] = []
        real = CallResolver.resolve_function_call

        def watched(
            self: CallResolver, call_name: str, *args, **kwargs
        ) -> tuple[str, str] | None:
            found = real(self, call_name, *args, **kwargs)
            if (listed := self.js_ts_engine_callees) is not None:
                call = kwargs["call_node"]
                # Listed even when it reaches nothing.
                assert listed[(call.start_byte, call.end_byte)] == found
                answered.append((self, call_name, found))
            return found

        monkeypatch.setattr(CallResolver, "resolve_function_call", watched)
        repo = written_repo(tmp_path / "repo", IO_CORNERS["helpers_of_another_file"])
        with ExitStack() as held_open:
            rust = Synced(repo, tmp_path / "rust", held_open, spec=SELECTION)

        resolver = _held(rust).factory.call_processor._resolver
        own = {(name, found) for by, name, found in answered if by is resolver}
        assert ("save", (cs.NodeLabel.FUNCTION, "demo.help.save")) in own
        assert ("secret", (cs.NodeLabel.FUNCTION, "demo.help.token")) in own
        # Nothing is left for the next caller of another language.
        assert resolver.js_ts_engine_callees is None

    def test_a_caller_the_engine_leaves_out_is_not_walked(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Only in this test's own run: `--engine-mode both` indexes the
        # repository again.
        own_state = tmp_path / "rust" / "state"
        real = GraphUpdater._walk_io_on_the_engine

        def without_run(self: GraphUpdater, files: Iterable[EngineIoFile]) -> None:
            if self._state_dir == own_state:
                files = [
                    file._replace(
                        callers=[
                            caller
                            for caller in file.callers
                            if caller.qualified_name != "demo.app.run"
                        ]
                    )
                    for file in files
                ]
            real(self, files)

        monkeypatch.setattr(GraphUpdater, "_walk_io_on_the_engine", without_run)
        repo = written_repo(tmp_path / "repo", IO_CORNERS["helpers_of_another_file"])
        rust = Synced(repo, tmp_path / "rust", spec=SELECTION)

        assert _io_lines(rust)
        assert not any("demo.app.run" in line for line in _io_lines(rust))


_BESIDE = {"work.js": "console.log(process.env.MODE);\n"}
_EDITED = {
    "help.ts": _HELPERS,
    "app.ts": (
        "import { save, token } from './help';\n"
        "export function run() { const key = token(); save(key); }\n"
    ),
    "other.js": (
        "const { run } = require('./app');\n"
        "function start() { console.log(process.env.MODE); run(); }\n"
    ),
}


class TestAfterAnEdit:
    @pytest.mark.parametrize("how", ["sync", "reingest"])
    @pytest.mark.parametrize(
        ("edited", "old", "new", "expected"),
        [
            pytest.param(
                "help.ts",
                "process.env.TOKEN",
                "process.env.OTHER",
                ("ENV::OTHER", "FILE::<dynamic>"),
                id="the_read",
            ),
            pytest.param(
                "app.ts",
                "save(key);",
                "console.log(key);",
                ("ENV::TOKEN", "STDOUT::<dynamic>"),
                id="the_write",
            ),
        ],
    )
    def test_the_engines_agree(
        self,
        edited: str,
        old: str,
        new: str,
        expected: tuple[str, str],
        how: str,
        tmp_path: Path,
        asked: Asked,
    ) -> None:
        repo = written_repo(tmp_path / "repo", _EDITED)
        with ExitStack() as held_open:
            runs = _on_both(repo, tmp_path, held_open)
            written_repo(repo, {edited: _EDITED[edited].replace(old, new)})
            for run in runs:
                if how == "sync":
                    run.run()
                else:
                    run.reingest([edited], [])

            python, rust = runs
            _assert_engines_agree(python, rust)
            assert expected in _flows(rust), _flows(rust)
            assert asked.callers(rust)
            assert asked.on_python(rust) == []

    def test_a_file_edited_before_the_walks_read_it_is_read_again(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The engine listed app.ts's callers by their spans in the bytes it
        # read; the file is edited before the walks read its tree, and put
        # back before the next sync, whose hash then matches. The walks take
        # no tree of other bytes than the engine's, and the file is marked
        # for the next sync, which writes its edges. Only this test's own
        # run: `--engine-mode both` indexes the repository again.
        source = _HELPERS + (
            "export function run() { const key = token(); save(key); }\n"
        )
        repo = written_repo(tmp_path / "repo", {"app.ts": source, **_BESIDE})
        path, own_state = repo / "app.ts", tmp_path / "rust" / "state"
        real = GraphUpdater._walk_io_on_the_engine

        def edited_first(self: GraphUpdater, files: Iterable[EngineIoFile]) -> None:
            if self._state_dir == own_state:
                path.write_text("// moved\n" + source, encoding="utf-8")
            real(self, files)

        with monkeypatch.context() as racing:
            racing.setattr(GraphUpdater, "_walk_io_on_the_engine", edited_first)
            rust = Synced(repo, tmp_path / "rust", spec=SELECTION)
        path.write_text(source, encoding="utf-8")
        assert ("app.run", "app.save") not in _flows(rust)
        hashes = json.loads(
            (own_state / cs.HASH_CACHE_FILENAME).read_text(encoding=cs.ENCODING_UTF8)
        )
        assert hashes["app.ts"] == cs.HASH_CACHE_UNREADABLE
        assert hashes["work.js"] != cs.HASH_CACHE_UNREADABLE

        rust.run()

        assert ("app.run", "app.save") in _flows(rust)
        _assert_fresh(rust, tmp_path / "fresh")
