"""JavaScript's and TypeScript's calls written by the Rust engine under the
preview (docs/reports/PHASE4_JSTS.md, step 7, part 4c).

A run that parses every file asks the engine for what each JS/TS file writes
of its calls (`GraphUpdater._run_js_ts_calls_on_the_engine`), and Python's
call pass walks and parses none of them. The graph is Python's to the byte:
what the engine answers is held to Python's pass file by file in
`test_js_ts_engine_files.py` and `test_js_ts_engine_flow.py`, and what the
whole run stores here.

Python's pass still walks the JS/TS files of a sync or a re-ingest, of a run
that captures the I/O group, and of one where the engine read, named or
resolved a file otherwise than pass 2 or its own pass failed.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Generator, Mapping, Sequence
from contextlib import ExitStack
from pathlib import Path
from typing import NamedTuple

import pytest
from loguru import logger
from tree_sitter import Node

from codebase_rag import constants as cs
from codebase_rag import graph_updater, index_engine, js_ts_engine
from codebase_rag import logs as ls
from codebase_rag.capture import resolve_capture
from codebase_rag.engine_frame import JsTsLinkedHandle
from codebase_rag.go_engine import StringCallNames
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parsers.call_processor import CallProcessor
from codebase_rag.tests.engine_modes import SCRATCH_RUN_KEY
from codebase_rag.tests.js_ts_calls_harness import SELECTION, written_repo
from codebase_rag.tests.test_go_engine_incremental import (
    Synced,
    _assert_engines_agree,
    _assert_same,
)
from codebase_rag.tests.test_js_ts_engine_call_edges import _invented
from codebase_rag.tests.test_js_ts_engine_compiler_links import _answering
from codebase_rag.tests.test_js_ts_engine_files import (
    _generated as generated_whole_files,
)
from codebase_rag.tests.test_js_ts_engine_flow import (
    _generated as generated_flow_files,
)
from codebase_rag.types_defs import (
    GoCallRow,
    JsTsCompilerCalls,
    JsTsFileEdges,
    JsTsRunEdges,
)
from evals.cgr_graph import _StatefulIngestor

_PROJECT = "demo"
_PYTHON = cs.IndexEngine.PYTHON.value
_GENERATED = 25
_SEED = 4801
# What the extension raises on a call pass it can not make.
_REFUSED = "the calls were refused"

# Calls between files, a function followed through two parameters and one a
# string names, beside the calls of two other languages.
_FILES = {
    ".cgr.toml": '[[string_calls]]\ncallee = "dispatch"\n',
    "a/start.ts": (
        "import { relay } from './relay';\n"
        "import { Panel } from '../b/panel.js';\n"
        "export function show() {}\n"
        "export function start() { relay(show); new Panel().open(); }\n"
        "dispatch('close');\n"
    ),
    "a/relay.ts": (
        "import { apply } from './apply';\n"
        "export function relay(fn: () => void) { apply(fn); }\n"
    ),
    "a/apply.ts": "export function apply(fn: () => void) { fn(); }\n",
    "b/panel.js": (
        "export class Panel { open() { this.close(); } close() { missing(); } }\n"
    ),
    "b/view.jsx": (
        "import { Panel } from './panel.js';\n"
        "export const View = () => <Panel onClose={View} />;\n"
    ),
    "c/work.py": "def show():\n    return 1\n\n\ndef work():\n    return show()\n",
    "d/run.go": "package d\n\nfunc show() {}\n\nfunc work() { show() }\n",
    "go.mod": "module example.com/m\n\ngo 1.22\n",
}
_JS_TS_SUFFIXES = (".js", ".jsx", ".mjs", ".ts", ".tsx", ".vue")
_JS_TS = ("a/apply.ts", "a/relay.ts", "a/start.ts", "b/panel.js", "b/view.jsx")
_CALLS = {
    ("a.start.start", "a.relay.relay"),
    ("a.relay.relay", "a.apply.apply"),
    # Followed through `relay`'s parameter and `apply`'s.
    ("a.apply.apply", "a.start.show"),
    ("a.start.start", "b.panel.Panel.open"),
    ("b.panel.Panel.open", "b.panel.Panel.close"),
    # Named in a string.
    ("a.start", "b.panel.Panel.close"),
    ("c.work.work", "c.work.show"),
    ("d.run.work", "d.run.show"),
}


class Walked(NamedTuple):
    """The files the passes of stage 7 took, by the call processor that ran
    them, and those the engine's was asked for, by where it noted the names
    left unresolved."""

    python: list[tuple[CallProcessor, Path]]
    parsed: list[tuple[GraphUpdater, Path]]
    engine: list[tuple[Mapping[str, set[str]], list[str]]]

    def on_python(self, run: Synced) -> list[str]:
        """The JS/TS files Python's passes walked or parsed for `run`."""
        held = _held(run)
        walked = {
            path for by, path in self.python if by is held.factory.call_processor
        } | {path for by, path in self.parsed if by is held}
        return sorted(
            key
            for path in walked
            if (key := path.relative_to(run.repo).as_posix()).endswith(_JS_TS_SUFFIXES)
        )

    def on_the_engine(self, run: Synced) -> list[list[str]]:
        """The modules of each call pass the engine made for `run`."""
        noted = _held(run).factory.import_processor.unresolved_references
        return [modules for into, modules in self.engine if into is noted]

    def forget(self) -> None:
        for kept in self:
            kept.clear()


def _held(run: Synced) -> GraphUpdater:
    assert run.held is not None
    return run.held


@pytest.fixture
def previewed(monkeypatch: pytest.MonkeyPatch) -> None:
    # The family runs on Rust only under its preview.
    monkeypatch.setattr(index_engine, "PREVIEW", cs.JS_TS_LANGUAGES)


@pytest.fixture
def walked(monkeypatch: pytest.MonkeyPatch) -> Walked:
    made = Walked([], [], [])

    def walking[**P, R](
        real: Callable[P, R],
    ) -> Callable[P, R]:
        def recorded(*args: P.args, **kwargs: P.kwargs) -> R:
            processor, path = args[0], args[1]
            assert isinstance(processor, CallProcessor)
            assert isinstance(path, Path)
            made.python.append((processor, path))
            return real(*args, **kwargs)

        return recorded

    for name in (
        "collect_callable_field_bindings",
        "collect_js_symbol_bindings",
        "process_calls_in_file",
    ):
        monkeypatch.setattr(CallProcessor, name, walking(getattr(CallProcessor, name)))

    in_pass: list[GraphUpdater] = []
    real_pass = GraphUpdater._process_function_calls
    real_ast = GraphUpdater._ast_for
    real_hand_back = js_ts_engine.hand_back_calls

    def passing(self: GraphUpdater, only: Collection[Path] | None = None) -> None:
        in_pass.append(self)
        try:
            real_pass(self, only)
        finally:
            in_pass.pop()

    def parsing(self: GraphUpdater, file_path: Path) -> Node | None:
        if self in in_pass:
            made.parsed.append((self, file_path))
        return real_ast(self, file_path)

    def handing_back(
        found: JsTsRunEdges,
        unresolved: dict[str, set[str]],
        sink: js_ts_engine.IngestorProtocol,
    ) -> None:
        made.engine.append((unresolved, sorted(found.files)))
        real_hand_back(found, unresolved, sink)

    monkeypatch.setattr(GraphUpdater, "_process_function_calls", passing)
    monkeypatch.setattr(GraphUpdater, "_ast_for", parsing)
    monkeypatch.setattr(js_ts_engine, "hand_back_calls", handing_back)
    return made


@pytest.fixture
def warnings() -> Generator[list[str]]:
    """The warnings the updaters log, but those of the scratch runs
    `--engine-mode both` makes beside them."""
    logged: list[str] = []
    sink = logger.add(
        lambda message: logged.append(message.record["message"]),
        level="WARNING",
        filter=lambda record: SCRATCH_RUN_KEY not in record["extra"],
    )
    yield logged
    logger.remove(sink)


def _calls(run: Synced) -> set[tuple[str, str]]:
    """The CALLS of the graph `run` left, by the names of their ends within
    the project."""
    return {
        (_within(fields[3]), _within(fields[5]))
        for line in run.graph
        if (fields := line.split("\t"))[1] == cs.RelationshipType.CALLS
    }


def _within(name: str) -> str:
    return name.strip('"').removeprefix(f"{_PROJECT}.")


def _modules(files: Collection[str]) -> list[str]:
    return sorted(
        f"{_PROJECT}.{Path(rel).with_suffix('').as_posix().replace('/', '.')}"
        for rel in files
    )


def _on_both(repo: Path, scratch: Path, held_open: ExitStack) -> tuple[Synced, Synced]:
    """`repo` indexed on Python, then on the engine, each with an updater held
    for the runs that follow."""
    return (
        Synced(repo, scratch / "python", held_open, spec=_PYTHON),
        Synced(repo, scratch / "rust", held_open, spec=SELECTION),
    )


class TestTheEngineWritesTheCalls:
    def test_python_walks_and_parses_no_js_ts_file(
        self, tmp_path: Path, previewed: None, walked: Walked
    ) -> None:
        repo = written_repo(tmp_path / "repo", _FILES)
        with ExitStack() as held_open:
            python, rust = _on_both(repo, tmp_path, held_open)

            _assert_engines_agree(python, rust, fresh=True)
            assert _calls(rust) >= _CALLS
            assert walked.on_python(python) == sorted(_JS_TS)
            assert walked.on_the_engine(python) == []
            assert walked.on_python(rust) == []
            assert walked.on_the_engine(rust) == [_modules(_JS_TS)]
            # The other languages are Python's as before.
            processor = _held(rust).factory.call_processor
            assert repo / "c/work.py" in {
                path for by, path in walked.python if by is processor
            }

    @pytest.mark.parametrize(
        "sources",
        [
            pytest.param(generated_whole_files, id="files"),
            pytest.param(generated_flow_files, id="flow"),
        ],
    )
    def test_on_generated_files(
        self,
        sources: Callable[[int, int], dict[str, str]],
        tmp_path: Path,
        previewed: None,
        walked: Walked,
    ) -> None:
        files = sources(_SEED, _GENERATED)
        repo = written_repo(tmp_path / "repo", files)
        with ExitStack() as held_open:
            python, rust = _on_both(repo, tmp_path, held_open)

            _assert_engines_agree(python, rust, fresh=True)
            assert walked.on_python(rust) == []
            (asked,) = walked.on_the_engine(rust)
            assert len(asked) == len(files)

    def test_with_what_the_compiler_says(
        self,
        tmp_path: Path,
        previewed: None,
        monkeypatch: pytest.MonkeyPatch,
        walked: Walked,
    ) -> None:
        # It names what a call reaches, and the functions it saw a member
        # hold: that member's name waits for a file that assigns it another,
        # so it is left on the caller's Module for a later sync.
        files = generated_whole_files(_SEED, _GENERATED)
        _answering(monkeypatch, _invented(files, _SEED))
        repo = written_repo(tmp_path / "repo", files)
        with ExitStack() as held_open:
            python, rust = _on_both(repo, tmp_path, held_open)

            _assert_engines_agree(python, rust, fresh=True)
            assert walked.on_python(rust) == []
            noted, expected = (
                _held(run).factory.import_processor.unresolved_references
                for run in (rust, python)
            )
            assert noted == expected
            assert any(noted.values())


def test_what_the_engine_answers_is_written_and_noted() -> None:
    # A name is left unresolved for a later sync, which walks the file again
    # once another defines it: beside what the imports left of the module.
    run, start = f"{_PROJECT}.a.run", f"{_PROJECT}.a.start"
    function, calls = cs.NodeLabel.FUNCTION, cs.RelationshipType.CALLS
    written: GoCallRow = (function, start, calls, function, run, [])
    followed: GoCallRow = (function, run, calls, function, start, [])
    store = _StatefulIngestor()
    noted = {f"{_PROJECT}.a": {"imported"}, f"{_PROJECT}.c": {"kept"}}

    js_ts_engine.hand_back_calls(
        JsTsRunEdges(
            {
                f"{_PROJECT}.a": JsTsFileEdges([written], ["absent"]),
                f"{_PROJECT}.b": JsTsFileEdges([], ["missing", "missing"]),
                f"{_PROJECT}.d": JsTsFileEdges([], []),
            },
            [followed],
        ),
        noted,
        store,
    )

    assert noted == {
        f"{_PROJECT}.a": {"imported", "absent"},
        f"{_PROJECT}.b": {"missing"},
        f"{_PROJECT}.c": {"kept"},
    }
    assert {(edge[1], edge[4]) for edge in store.keyed_edges} == {
        (start, run),
        (run, start),
    }


class TestPythonsPassWalksThem:
    def test_on_a_sync_and_a_re_ingest(
        self, tmp_path: Path, previewed: None, walked: Walked
    ) -> None:
        # The first run's calls are the engine's, so Python's pass kept
        # nothing of the files that hand `show` on: the runs that follow read
        # them again to find who reaches the function edited.
        repo = written_repo(tmp_path / "repo", _FILES)
        with ExitStack() as held_open:
            python, rust = _on_both(repo, tmp_path, held_open)
            for rel in ("a/apply.ts", "a/relay.ts", "a/start.ts", "b/panel.js"):
                for sync in (True, False):
                    walked.forget()
                    text = (repo / rel).read_text(encoding=cs.ENCODING_UTF8)
                    written_repo(repo, {rel: f"\n{text}"})
                    for run in (python, rust):
                        if sync:
                            run.run()
                        else:
                            run.reingest([rel], [])

                    _assert_same(python.graph, rust.graph, f"graph after {rel}")
                    assert _calls(rust) >= _CALLS
                    assert walked.on_the_engine(rust) == []
                    assert rel in walked.on_python(rust)

    def test_on_a_run_that_captures_the_io_group(
        self,
        tmp_path: Path,
        previewed: None,
        monkeypatch: pytest.MonkeyPatch,
        walked: Walked,
    ) -> None:
        # Its walks read the types each caller's pass left.
        captured = resolve_capture(["+io"])
        monkeypatch.setattr(graph_updater, "default_capture", lambda: captured)
        files = _FILES | {
            "a/read.ts": (
                "import { readFileSync } from 'fs';\n"
                "export function read() { return readFileSync('a.txt'); }\n"
            )
        }
        repo = written_repo(tmp_path / "repo", files)
        with ExitStack() as held_open:
            python, rust = _on_both(repo, tmp_path, held_open)

            _assert_engines_agree(python, rust, fresh=True)
            assert any(cs.RelationshipType.READS_FROM in line for line in rust.graph)
            assert walked.on_the_engine(rust) == []
            assert walked.on_python(rust) == sorted([*_JS_TS, "a/read.ts"])

    def test_where_the_engine_read_a_file_edited_since_pass_2(
        self,
        tmp_path: Path,
        previewed: None,
        monkeypatch: pytest.MonkeyPatch,
        walked: Walked,
    ) -> None:
        repo = written_repo(tmp_path / "repo", _FILES)
        real = GraphUpdater._read_js_ts_on_the_engine

        def edited_for_the_read(updater: GraphUpdater) -> None:
            written_repo(repo, {"a/apply.ts": "export const applied = 1;\n"})
            try:
                real(updater)
            finally:
                written_repo(repo, _FILES)

        monkeypatch.setattr(
            GraphUpdater, "_read_js_ts_on_the_engine", edited_for_the_read
        )
        with ExitStack() as held_open:
            python, rust = _on_both(repo, tmp_path, held_open)

            _assert_same(python.graph, rust.graph, "graph")
            assert walked.on_the_engine(rust) == []
            assert walked.on_python(rust) == sorted(_JS_TS)

    def test_where_a_tsconfig_was_edited_before_the_engine_read_it(
        self,
        tmp_path: Path,
        previewed: None,
        monkeypatch: pytest.MonkeyPatch,
        walked: Walked,
        warnings: list[str],
    ) -> None:
        # Every file is read again by the next run, whatever the edit was:
        # until then the graph is one pass's, not of two states.
        config = {"tsconfig.json": '{"compilerOptions": {"baseUrl": "."}}\n'}
        repo = written_repo(tmp_path / "repo", _FILES | config)
        real = GraphUpdater._read_js_ts_on_the_engine

        def edited_for_the_read(updater: GraphUpdater) -> None:
            written_repo(
                repo, {rel: text.replace(": ", ":") for rel, text in config.items()}
            )
            try:
                real(updater)
            finally:
                written_repo(repo, config)

        monkeypatch.setattr(
            GraphUpdater, "_read_js_ts_on_the_engine", edited_for_the_read
        )
        with ExitStack() as held_open:
            python, rust = _on_both(repo, tmp_path, held_open)

            _assert_same(python.graph, rust.graph, "graph")
            changed = ls.JS_TS_RESOLUTION_READ_CHANGED.format(
                count=1, path="tsconfig.json"
            )
            assert changed in warnings
            assert walked.on_the_engine(rust) == []
            assert walked.on_python(rust) == sorted(_JS_TS)

    def test_where_the_engine_resolved_an_import_otherwise(
        self,
        tmp_path: Path,
        previewed: None,
        monkeypatch: pytest.MonkeyPatch,
        walked: Walked,
        warnings: list[str],
    ) -> None:
        # `a/util.js` stands beside the directory only while the engine
        # reads, whose resolver takes it before the directory's index.
        repo = written_repo(
            tmp_path / "repo",
            {
                "a/use.js": (
                    "import * as util from './util';\n"
                    "export function go() { return util.run(); }\n"
                ),
                "a/util/index.js": "export function run() { return 2; }\n",
            },
        )
        made = repo / "a" / "util.js"
        real = GraphUpdater._read_js_ts_on_the_engine

        def made_for_the_read(updater: GraphUpdater) -> None:
            made.write_text("export function run() { return 1; }\n")
            try:
                real(updater)
            finally:
                made.unlink()

        monkeypatch.setattr(
            GraphUpdater, "_read_js_ts_on_the_engine", made_for_the_read
        )
        with ExitStack() as held_open:
            python, rust = _on_both(repo, tmp_path, held_open)

            _assert_same(python.graph, rust.graph, "graph")
            assert ls.JS_TS_ENGINE_IMPORTS_KEPT.format(count=1) in warnings
            assert walked.on_the_engine(rust) == []
            assert walked.on_python(rust) == ["a/use.js", "a/util/index.js"]

    def test_where_a_file_was_made_behind_an_import(
        self,
        tmp_path: Path,
        previewed: None,
        monkeypatch: pytest.MonkeyPatch,
        walked: Walked,
        warnings: list[str],
    ) -> None:
        # `./fmt.js` names no file, only a folder, so nothing is called
        # through it. With a `fmt.js` made for the engine's read the import
        # still names the same module, and the call reaches the folder's
        # index: only the engine's own mark tells the two apart.
        repo = written_repo(
            tmp_path / "repo",
            {
                "fmt/index.js": "export function trim(s) { return s; }\n",
                "a.js": (
                    "import { trim } from './fmt.js';\n"
                    "export function run(s) { return trim(s); }\n"
                ),
            },
        )
        made = repo / "fmt.js"
        real = GraphUpdater._read_js_ts_on_the_engine

        def made_for_the_read(updater: GraphUpdater) -> None:
            made.write_text("export const other = 1;\n")
            try:
                real(updater)
            finally:
                made.unlink()

        monkeypatch.setattr(
            GraphUpdater, "_read_js_ts_on_the_engine", made_for_the_read
        )
        with ExitStack() as held_open:
            python, rust = _on_both(repo, tmp_path, held_open)

            _assert_engines_agree(python, rust, fresh=True)
            assert ls.JS_TS_ENGINE_CALLS_KEPT in warnings
            assert walked.on_the_engine(rust) == []
            assert walked.on_python(rust) == ["a.js", "fmt/index.js"]

    def test_where_the_engines_own_pass_fails(
        self,
        tmp_path: Path,
        previewed: None,
        monkeypatch: pytest.MonkeyPatch,
        walked: Walked,
        warnings: list[str],
    ) -> None:
        def refusing(
            linked: JsTsLinkedHandle,
            modules: Sequence[str],
            compiler: JsTsCompilerCalls | None = None,
            strings: StringCallNames | None = None,
        ) -> JsTsRunEdges:
            raise RuntimeError(_REFUSED)

        monkeypatch.setattr(js_ts_engine, "js_ts_file_edges", refusing)
        repo = written_repo(tmp_path / "repo", _FILES)
        with ExitStack() as held_open:
            python, rust = _on_both(repo, tmp_path, held_open)

            _assert_engines_agree(python, rust, fresh=True)
            refused = ls.JS_TS_PREVIEW_CALLS_FAILED.format(error=_REFUSED)
            assert warnings.count(refused) == 1
            assert walked.on_the_engine(rust) == []
            assert walked.on_python(rust) == sorted(_JS_TS)
