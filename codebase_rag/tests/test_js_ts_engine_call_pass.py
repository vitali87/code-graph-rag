"""JavaScript's and TypeScript's calls written by the Rust engine under the
preview (docs/reports/PHASE4_JSTS.md, step 7, part 4c, and step 8).

A run asks the engine for what each JS/TS file it parses writes of its calls
(`GraphUpdater._run_js_ts_calls_on_the_engine`), and Python's call pass walks
and parses none of them. The graph is Python's to the byte: what the engine
answers is held to Python's pass file by file in `test_js_ts_engine_files.py`
and `test_js_ts_engine_flow.py`, and what the whole run stores here.

A sync and a re-ingest ask it for the files they parse again, and hold what
the walks before them read of the functions one file hands to another
(`JsTsRunEdges.flows`).

What the engine walks is what it read of the files before pass 2: a file
edited or made while the run goes on is the next run's. Python's pass still
walks the JS/TS files of a run that captures the I/O group, and of one where
the engine's own pass failed.
"""

from __future__ import annotations

import random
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
from codebase_rag.engine_frame import JsTsFlowsHandle, JsTsLinkedHandle
from codebase_rag.go_engine import StringCallNames
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parsers.call_processor import CallProcessor
from codebase_rag.tests.engine_modes import SCRATCH_RUN_KEY
from codebase_rag.tests.js_ts_calls_harness import SELECTION, written_repo
from codebase_rag.tests.test_engine_discovery import needs_permissions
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
# The files of a repository that is synced, and the edits that do it.
_SYNCED = 10
_EDITS = 5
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
# Calls a config each leads to, by its path: an alias of a tsconfig, and the
# `exports` of a workspace package.
_CONFIGURED = {
    "tsconfig.json": '{"compilerOptions": {"paths": {"@lib/*": ["lib/*"]}}}\n',
    "lib/shared.ts": "export function shared() {}\n",
    "app.ts": (
        "import { shared } from '@lib/shared';\nimport { made } from 'acme';\n"
        "export function aliased() { shared(); }\n"
        "export function packaged() { made(); }\n"
    ),
    "package.json": '{"name": "root", "workspaces": ["packages/*"]}\n',
    "packages/acme/package.json": (
        '{"name": "acme", "exports": {".": "./src/main.ts"}}\n'
    ),
    "packages/acme/src/main.ts": "export function made() {}\n",
}
_CONFIGURED_BY = {
    "tsconfig.json": ("app.aliased", "lib.shared.shared"),
    "packages/acme/package.json": ("app.packaged", "packages.acme.src.main.made"),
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


def _calls_lines(run: Synced, caller: str) -> list[str]:
    """The CALLS a function writes, each with where it stands."""
    return [
        line
        for line in run.graph
        if (fields := line.split("\t"))[1] == cs.RelationshipType.CALLS
        and _within(fields[3]) == caller
    ]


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


class _Flows:
    """Nothing held for a next run."""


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
            _Flows(),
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


# Where a call leads in the files a sync leaves alone: into a parameter that
# only its own file calls, and out of a function that a file returns.
_HANDED = {
    "make.js": ("function show() {}\nexports.pick = () => { return show; };\n"),
    "user.js": (
        "const { pick } = require('./make');\n"
        "export function use() { const fn = pick(); fn(); }\n"
    ),
    "each.ts": ("export function each(fn: (at: number) => void) {\n  fn(1);\n}\n"),
    "list.ts": (
        "import { each } from './each';\nfunction note(at: number) {}\n"
        "export function list() { each(note); }\n"
    ),
}
_RUNS = ("held", "re-ingest", "afresh")


def _refusing(
    linked: JsTsLinkedHandle,
    modules: Sequence[str],
    compiler: JsTsCompilerCalls | None = None,
    strings: StringCallNames | None = None,
    before: JsTsFlowsHandle | None = None,
) -> JsTsRunEdges:
    raise RuntimeError(_REFUSED)


def _meanwhile(
    patch: pytest.MonkeyPatch,
    before: Callable[[], object],
    after: Callable[[], object],
    during: str = "_hand_back_js_ts_index",
) -> None:
    """Edit a repository `before` a run of the engine reaches its step
    `during`, by default the one after pass 2, and again `after` it: what the
    disk holds in between is neither what the run walked nor what the next
    one finds."""
    real = getattr(GraphUpdater, during)

    def edited(updater: GraphUpdater, *args: object) -> None:
        if not updater._js_ts_preview:
            real(updater, *args)
            return
        before()
        try:
            real(updater, *args)
        finally:
            after()

    patch.setattr(GraphUpdater, during, edited)


class Pair(NamedTuple):
    """One repository indexed on each engine, and synced on both alike."""

    repo: Path
    python: Synced
    rust: Synced
    how: str

    def edit(self, files: Mapping[str, str], gone: Collection[str] = ()) -> None:
        written_repo(self.repo, dict(files))
        for rel in gone:
            (self.repo / rel).unlink()
        for run in (self.python, self.rust):
            if self.how == "re-ingest":
                run.reingest(sorted(files), sorted(gone))
            else:
                run.run()


@pytest.fixture(params=_RUNS)
def pair(
    request: pytest.FixtureRequest, tmp_path: Path, previewed: None, walked: Walked
) -> Generator[Callable[[Mapping[str, str]], Pair]]:
    """Files indexed on both engines, then synced or re-ingested by one
    updater that lives on, or synced by a new one each time."""
    how = request.param
    with ExitStack() as opened:
        held_open = None if how == "afresh" else opened

        def indexed(files: Mapping[str, str]) -> Pair:
            repo = written_repo(tmp_path / "repo", dict(files))
            made = Pair(
                repo,
                Synced(repo, tmp_path / "python", held_open, spec=_PYTHON),
                Synced(repo, tmp_path / "rust", held_open, spec=SELECTION),
                how,
            )
            walked.forget()
            return made

        yield indexed


class TestASyncAndAReIngest:
    def test_the_engine_walks_the_files_parsed_again_alone(
        self, pair: Callable[[Mapping[str, str]], Pair], walked: Walked
    ) -> None:
        # Those that hand `show` on or call what the edited file defines are
        # read again with it, and no other.
        runs = pair(_FILES)
        for rel in ("a/apply.ts", "a/relay.ts", "a/start.ts", "b/panel.js"):
            walked.forget()
            text = (runs.repo / rel).read_text(encoding=cs.ENCODING_UTF8)
            runs.edit({rel: f"\n{text}"})

            _assert_same(runs.python.graph, runs.rust.graph, f"graph after {rel}")
            assert _calls(runs.rust) >= _CALLS
            assert walked.on_python(runs.rust) == []
            again = walked.on_python(runs.python)
            assert rel in again
            assert walked.on_the_engine(runs.rust) == [_modules(again)]

    def test_a_run_that_parses_none_asks_for_none(
        self, pair: Callable[[Mapping[str, str]], Pair], walked: Walked
    ) -> None:
        runs = pair(_FILES)
        runs.edit({"c/work.py": f"\n{_FILES['c/work.py']}"})

        _assert_same(runs.python.graph, runs.rust.graph, "graph")
        assert _calls(runs.rust) >= _CALLS
        assert not any(walked.on_the_engine(runs.rust))
        assert walked.on_python(runs.rust) == []

        # What the first run's walks read of the functions handed on is still
        # there for the next.
        rel = "b/panel.js"
        runs.edit({rel: f"\n{_FILES[rel]}"})
        _assert_same(runs.python.graph, runs.rust.graph, "graph after both")
        assert walked.on_python(runs.rust) == []

    def test_after_a_file_is_made_and_deleted(
        self, pair: Callable[[Mapping[str, str]], Pair], walked: Walked
    ) -> None:
        runs = pair(_FILES)
        closing = {
            "a/apply.ts": (
                "import { late } from './late';\n"
                "export function apply(fn: () => void) { fn(); late(fn); }\n"
            )
        }
        for made, gone in (
            (closing, ()),
            ({"a/late.ts": "export function late(fn: () => void) { fn(); }\n"}, ()),
            ({}, ("b/panel.js",)),
            ({"b/panel.js": _FILES["b/panel.js"]}, ("a/late.ts",)),
            ({"a/apply.ts": _FILES["a/apply.ts"]}, ()),
        ):
            runs.edit(made, gone)
            _assert_same(runs.python.graph, runs.rust.graph, f"{[*made]} {gone}")
            assert walked.on_python(runs.rust) == []
        assert _calls(runs.rust) >= _CALLS

    def test_on_generated_files(
        self, pair: Callable[[Mapping[str, str]], Pair], walked: Walked
    ) -> None:
        files = generated_flow_files(_SEED, _SYNCED)
        runs = pair(files)
        rng = random.Random(_SEED)
        for at, rel in enumerate(rng.sample(sorted(files), _EDITS)):
            added = f"\nexport function added{at}(cb) {{ cb(); }}\n"
            runs.edit({rel: files[rel] + added})
            _assert_same(runs.python.graph, runs.rust.graph, f"graph after {rel}")
            assert walked.on_python(runs.rust) == []

    def test_a_function_handed_on_in_a_file_left_alone(
        self, pair: Callable[[Mapping[str, str]], Pair], walked: Walked
    ) -> None:
        runs = pair(_HANDED)
        before = _calls(runs.rust)
        handed = {("user.use", "make.show"), ("each.each", "list.note")}
        assert before >= handed

        for rel in ("user.js", "list.ts"):
            runs.edit({rel: f"{_HANDED[rel]}\nexport function late() {{}}\n"})

        _assert_same(runs.python.graph, runs.rust.graph, "graph")
        assert walked.on_python(runs.rust) == []
        # An updater that lives on knows what `pick` returns from the run that
        # walked its file; a new one reads that file again to learn it.
        assert _calls(runs.rust) >= handed
        # The callee's own edge has its place, and none stands beside it.
        assert _calls_lines(runs.rust, "each.each") == _calls_lines(
            runs.python, "each.each"
        )

    def test_after_a_run_on_pythons_pass(
        self,
        pair: Callable[[Mapping[str, str]], Pair],
        walked: Walked,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # What the engine held of the file is of its text before Python's pass
        # took the edit: nothing says that `pick` still returns `show`.
        runs = pair(_HANDED)
        with monkeypatch.context() as patch:
            patch.setattr(js_ts_engine, "js_ts_file_edges", _refusing)
            other = _HANDED["make.js"].replace("return show", "return hide")
            runs.edit({"make.js": f"{other}function hide() {{}}\n"})
        _assert_same(runs.python.graph, runs.rust.graph, "graph on Python's pass")
        assert "make.js" in walked.on_python(runs.rust)
        assert ("user.use", "make.hide") in _calls(runs.rust)

        walked.forget()
        runs.edit({"user.js": f"\n{_HANDED['user.js']}"})
        assert walked.on_python(runs.rust) == []
        assert ("user.use", "make.show") not in _calls(runs.rust)

    def test_a_file_edited_while_the_run_goes_on(
        self,
        pair: Callable[[Mapping[str, str]], Pair],
        walked: Walked,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # The calls are those of the text the run read, as its definitions
        # are.
        runs = pair(_FILES)
        rel = "a/apply.ts"
        edited = f"\n{_FILES[rel]}"
        with monkeypatch.context() as patch:
            _meanwhile(
                patch,
                lambda: written_repo(runs.repo, {rel: "export const applied = 1;\n"}),
                lambda: written_repo(runs.repo, {rel: edited}),
            )
            runs.edit({rel: edited})

        _assert_same(runs.python.graph, runs.rust.graph, "graph")
        assert _calls(runs.rust) >= _CALLS
        assert walked.on_python(runs.rust) == []
        assert walked.on_the_engine(runs.rust) == [
            _modules(walked.on_python(runs.python))
        ]

    def test_each_run_resolves_by_the_files_it_walked(
        self, pair: Callable[[Mapping[str, str]], Pair], walked: Walked
    ) -> None:
        # `./fmt.js` names no file, only a folder, until the second edit makes
        # it one: each run takes the files of its own walk alone.
        runs = pair(
            {
                "fmt/index.js": "export function trim(s) { return s; }\n",
                "a.js": (
                    "import { trim } from './fmt.js';\n"
                    "export function run(s) { return trim(s); }\n"
                ),
                "b.js": "export function other() { return 1; }\n",
            }
        )
        for made, gone in (
            ({"b.js": "export function other() { return 2; }\n"}, ()),
            # What the first run looked for goes with the file that asked.
            ({"fmt.js": "export function trim(s) { return s + 1; }\n"}, ("a.js",)),
            ({"b.js": "import { trim } from './fmt.js';\ntrim(1);\n"}, ()),
        ):
            runs.edit(made, gone)
            _assert_same(runs.python.graph, runs.rust.graph, f"graph after {[*made]}")
            assert walked.on_python(runs.rust) == []
        assert ("b", "fmt.trim") in _calls(runs.rust)


class TestPythonsPassWalksThem:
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

    def test_where_the_engines_own_pass_fails(
        self,
        tmp_path: Path,
        previewed: None,
        monkeypatch: pytest.MonkeyPatch,
        walked: Walked,
        warnings: list[str],
    ) -> None:
        monkeypatch.setattr(js_ts_engine, "js_ts_file_edges", _refusing)
        repo = written_repo(tmp_path / "repo", _FILES)
        with ExitStack() as held_open:
            python, rust = _on_both(repo, tmp_path, held_open)

            _assert_engines_agree(python, rust, fresh=True)
            refused = ls.JS_TS_PREVIEW_CALLS_FAILED.format(error=_REFUSED)
            assert warnings.count(refused) == 1
            assert walked.on_the_engine(rust) == []
            assert walked.on_python(rust) == sorted(_JS_TS)


class TestAnEditWhileTheRunGoesOn:
    def test_a_file_edited(
        self,
        tmp_path: Path,
        previewed: None,
        monkeypatch: pytest.MonkeyPatch,
        walked: Walked,
    ) -> None:
        repo = written_repo(tmp_path / "repo", _FILES)
        _meanwhile(
            monkeypatch,
            lambda: written_repo(repo, {"a/apply.ts": "export const applied = 1;\n"}),
            lambda: written_repo(repo, _FILES),
        )
        with ExitStack() as held_open:
            python, rust = _on_both(repo, tmp_path, held_open)

            _assert_same(python.graph, rust.graph, "graph")
            assert _calls(rust) >= _CALLS
            assert walked.on_python(rust) == []
            assert walked.on_the_engine(rust) == [_modules(_JS_TS)]

    def test_a_tsconfig_edited_before_the_engine_read_it(
        self,
        tmp_path: Path,
        previewed: None,
        monkeypatch: pytest.MonkeyPatch,
        walked: Walked,
        warnings: list[str],
    ) -> None:
        # Every file is read again by the next run, whatever the edit was: no
        # rule says which files a tsconfig governs.
        config = {"tsconfig.json": '{"compilerOptions": {"baseUrl": "."}}\n'}
        repo = written_repo(tmp_path / "repo", _FILES | config)
        respaced = {rel: text.replace(": ", ":") for rel, text in config.items()}
        with ExitStack() as held_open:
            with monkeypatch.context() as patch:
                _meanwhile(
                    patch,
                    lambda: written_repo(repo, respaced),
                    lambda: written_repo(repo, config),
                    during="_read_js_ts_ahead",
                )
                python, rust = _on_both(repo, tmp_path, held_open)

            _assert_same(python.graph, rust.graph, "graph")
            changed = ls.JS_TS_RESOLUTION_READ_CHANGED.format(
                count=1, path="tsconfig.json"
            )
            assert changed in warnings
            assert walked.on_python(rust) == []

            walked.forget()
            warnings.clear()
            for run in (python, rust):
                run.run()
            _assert_same(python.graph, rust.graph, "graph of the next run")
            assert changed not in warnings
            assert walked.on_the_engine(rust) == [_modules(_JS_TS)]
            assert walked.on_python(python) == []

    @needs_permissions
    @pytest.mark.parametrize("unreadable", sorted(_CONFIGURED_BY))
    @pytest.mark.parametrize("reingested", [False, True], ids=["sync", "reingest"])
    def test_a_config_that_cannot_be_read_for_a_run(
        self, unreadable: str, reingested: bool, tmp_path: Path, previewed: None
    ) -> None:
        # Editing another config has the run read the rules again, without the
        # one it cannot read now: the next run reads that one, though nobody
        # edited it (#3983 review, on Python's own readers).
        edited = {"web/tsconfig.json": '{"compilerOptions": {"baseUrl": "."}}\n'}
        repo = written_repo(
            tmp_path / "repo", _CONFIGURED | {"web/tsconfig.json": "{}"}
        )
        with ExitStack() as held_open:
            python, rust = _on_both(repo, tmp_path, held_open)
            _assert_engines_agree(python, rust, fresh=True)
            before = rust.graph
            assert _CONFIGURED_BY[unreadable] in _calls(rust)

            written_repo(repo, edited)
            (repo / unreadable).chmod(0)
            for run in (python, rust):
                if reingested:
                    run.reingest(list(edited), [])
                else:
                    run.run()
            (repo / unreadable).chmod(0o644)
            for run in (python, rust):
                run.run()

            _assert_same(python.graph, rust.graph, "graph once it can be read")
            assert _CONFIGURED_BY[unreadable] in _calls(rust)
            assert len(rust.graph) == len(before)

    @pytest.mark.parametrize(
        ("made", "files"),
        [
            # Without it, the directory's index is the only module `./util`
            # names.
            pytest.param(
                "a/util.js",
                {
                    "a/use.js": (
                        "import * as util from './util';\n"
                        "export function go() { return util.run(); }\n"
                    ),
                    "a/util/index.js": "export function run() { return 2; }\n",
                },
                id="beside_a_directory",
            ),
            # Without it, `./fmt.js` names no file, only a folder, so nothing
            # is called through it.
            pytest.param(
                "fmt.js",
                {
                    "fmt/index.js": "export function trim(s) { return s; }\n",
                    "a.js": (
                        "import { trim } from './fmt.js';\n"
                        "export function run(s) { return trim(s); }\n"
                    ),
                },
                id="behind_an_import",
            ),
        ],
    )
    def test_a_file_made(
        self,
        made: str,
        files: dict[str, str],
        tmp_path: Path,
        previewed: None,
        monkeypatch: pytest.MonkeyPatch,
        walked: Walked,
    ) -> None:
        repo = written_repo(tmp_path / "repo", files)
        text = {made: "export function run() { return 1; }\n"}
        with ExitStack() as held_open:
            with monkeypatch.context() as patch:
                _meanwhile(
                    patch, lambda: written_repo(repo, text), (repo / made).unlink
                )
                python, rust = _on_both(repo, tmp_path, held_open)

            _assert_engines_agree(python, rust, fresh=True)
            assert walked.on_python(rust) == []

            written_repo(repo, text)
            for run in (python, rust):
                run.run()
            _assert_same(python.graph, rust.graph, "graph once the file is there")
