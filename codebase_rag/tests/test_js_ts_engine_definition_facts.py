"""JS/TS's type facts, IMPORTS entries, parameters, fields and enum variants
taken from the Rust engine in place of Python's.

docs/reports/PHASE4_JSTS.md, step 4c, as #3974 does for Go: under the
family's preview, besides each definition's node and what contains it, the
engine reads what pass 2 hands on of each JS/TS file it re-parses. Its rows
hold, when the run's capture groups ask for them, each function's and
method's Parameter nodes, each class's and interface's Field nodes and each
TypeScript enum's EnumVariant nodes, with what declares each; and each file
carries what its pass 2 queues for the passes after stage 6: each function's
and method's type facts with the masked spans of its annotations, which the
type pass turns into RETURNS and ACCEPTS edges, each parameter's and field's
declared type, which the OF_TYPE pass resolves, and its IMPORTS entries with
their sites, which the flush writes (`js_ts_engine.JsTsDefinitionRows`). The
run takes Python's out of its lists where pass 2 queued them and puts the
engine's in their place (`go_engine.GoFactsGate`, the gate Go's go through,
released once for both families), and its sink drops Python's members.

`test_js_ts_engine_definition_props.py` holds each file's facts and members
to what its pass 2 queued and wrote, entry for entry and key for key, on
every corpus. These tests hold the run's lists, when the shared passes read
them, to those of the same run on Python, entry for entry and in order,
other languages' entries around JS/TS's included: fresh, on a sync and on a
re-ingest, with the member groups on and off, and with Go's on the engine
beside them. Not one of Python's own reaches the lists; a file the engine
read other bytes of, or whose members it named otherwise, keeps Python's
rows and facts, as does a run stopped before stage 6; and the facts carry
the graph's names.
"""

from __future__ import annotations

from collections.abc import Callable, Generator, Mapping
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import NamedTuple

import pytest
from tree_sitter import Language

from codebase_rag import constants as cs
from codebase_rag import (
    engine_frame,
    go_engine,
    graph_updater,
    index_engine,
    js_ts_engine,
)
from codebase_rag.capture import ALL_ENABLED, CaptureSelection, resolve_capture
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.index_engine import parse_index_engine
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers import type_facts
from codebase_rag.parsers.definition_processor import DefinitionProcessor
from codebase_rag.parsers.field_nodes import PendingFieldType
from codebase_rag.parsers.import_processor import ImportProcessor
from codebase_rag.parsers.parameter_nodes import PendingParameterType
from codebase_rag.tests.test_go_engine_incremental import (
    Synced,
    _assert_engines_agree,
    _assert_same,
)
from codebase_rag.tests.test_js_ts_engine_definition_props import _repo
from codebase_rag.types_defs import (
    DeferredImportEdge,
    GoDefinitionLink,
    GoDefinitionRow,
    GoFileProps,
    JsTsDefinitionRows,
    PendingTypeFact,
    PropertyDict,
    PropertyValue,
)
from evals.cgr_graph import _StatefulIngestor

L = cs.SupportedLanguage
_PROJECT = "demo"
_SHOWN = 20
# Every language of the family on Rust, which the preview allows.
_SELECTION = ",".join(f"{language}=rust" for language in sorted(cs.JS_TS_LANGUAGES))
_JS_TS_SUFFIXES = cs.JS_TS_ALL_EXTENSIONS
# Every member group on, as `--capture
# +parameters,+fields,+enum_variants,+constants` sets them.
_MEMBERS = resolve_capture(["+parameters", "+fields", "+enum_variants", "+constants"])

# A repository whose walk interleaves JS/TS with Python, so each JS/TS file's
# entries stand between Python's, as a sync re-parses some of each.
_MIXED = {
    "a/a.py": (
        "from b.b import B\n\n\ndef f(x: B, y: int) -> B:\n    return x\n\n\n"
        "class A:\n    n: int = 0\n"
    ),
    "b/b.ts": (
        "import { helper } from '../c/c';\nimport './side';\n"
        "export enum Kind { One, Two = 2 }\n"
        "export interface Shape { area: number; kind?: Kind }\n"
        "export class B implements Shape {\n  area = 1;\n"
        "  constructor(public kind: Kind, private scale = 2) {}\n"
        "  grow(by: number, ...rest: Shape[]): B { return helper(this); }\n}\n"
        "export function make<T extends Shape>(t: T, { n }: { n: number }): T"
        " { return t; }\n"
    ),
    "b/b.py": "from b.c import helper\n\n\ndef g(v: int) -> int:\n    return v\n",
    "b/side.js": "module.exports = function side(a, b = 1) { return a; };\n",
    "c/c.js": (
        "const { area } = require('../b/b');\n"
        "class Helper { #n = 0; static make(x) { return x; } }\n"
        "function helper(shape, ...more) { return shape; }\n"
        "module.exports = { helper, Helper };\n"
    ),
    "c/c.py": "def helper(a: str) -> str:\n    return a\n",
}
_MIXED_EDIT = {
    "b/b.ts": (
        "import { helper } from '../c/c';\n"
        "export enum Kind { One, Two = 2, Three }\n"
        "export interface Shape { area: number; kind?: Kind; name: string }\n"
        "export class B implements Shape {\n  area = 1;\n  name = 'b';\n"
        "  constructor(public kind: Kind) {}\n"
        "  grow(by: number): B { return helper(this); }\n"
        "  shrink(to?: Shape): void {}\n}\n"
    ),
    "c/c.py": "def helper(a: str, b: int) -> str:\n    return a\n",
}
_MIXED_REINGESTED = {
    "c/c.js": (
        "class Helper { static make(x, y) { return x; } }\n"
        "function helper(shape) { return shape; }\n"
        "module.exports = { helper, Helper };\n"
    ),
}


@pytest.fixture
def previewed(monkeypatch: pytest.MonkeyPatch) -> None:
    # The family runs on Rust only under its preview.
    monkeypatch.setattr(index_engine, "PREVIEW", cs.JS_TS_LANGUAGES)


class Pending(NamedTuple):
    """The run's lists when the shared passes read them."""

    type_facts: list[PendingTypeFact]
    parameter_types: list[PendingParameterType]
    field_types: list[PendingFieldType]
    imports: list[DeferredImportEdge]


class Recorder:
    """What each run's lists held when the type-edge pass and the IMPORTS
    flush read them, by the processor that ran them: the `both` engine mode
    indexes a repository twice more inside a run, with processors of its
    own."""

    def __init__(self) -> None:
        self.facts: list[tuple[DefinitionProcessor, Pending]] = []
        self.imports: list[tuple[ImportProcessor, list[DeferredImportEdge]]] = []

    def last(self, updater: GraphUpdater | None) -> Pending:
        assert updater is not None
        dp = updater.factory.definition_processor
        ip = updater.factory.import_processor
        facts = [found for owner, found in self.facts if owner is dp]
        imports = [found for owner, found in self.imports if owner is ip]
        held = facts[-1] if facts else Pending([], [], [], [])
        return held._replace(imports=imports[-1] if imports else [])


@pytest.fixture
def recorder(monkeypatch: pytest.MonkeyPatch) -> Recorder:
    made = Recorder()
    real_emit = DefinitionProcessor.emit_type_edges
    real_flush = ImportProcessor.flush_deferred_import_edges

    def emit(
        self: DefinitionProcessor,
        restore_imports: Callable[[str], None] | None = None,
        recover_facts: Callable[[PendingTypeFact], object] | None = None,
        resolve_java_type: Callable[[str, str, str], str | None] | None = None,
    ) -> int:
        made.facts.append(
            (
                self,
                Pending(
                    list(self.pending_type_facts),
                    list(self.pending_parameter_types),
                    list(self.pending_field_types),
                    [],
                ),
            )
        )
        return real_emit(self, restore_imports, recover_facts, resolve_java_type)

    def flush(self: ImportProcessor, known_module_paths: dict[str, str]) -> int:
        made.imports.append((self, list(self.deferred_import_edges)))
        return real_flush(self, known_module_paths)

    monkeypatch.setattr(DefinitionProcessor, "emit_type_edges", emit)
    monkeypatch.setattr(ImportProcessor, "flush_deferred_import_edges", flush)
    return made


def _is_js_ts(path: str | None) -> bool:
    return str(path).endswith(_JS_TS_SUFFIXES)


def _js_ts_only(found: Pending) -> Pending:
    return Pending(
        [fact for fact in found.type_facts if _is_js_ts(fact.path)],
        [fact for fact in found.parameter_types if _is_js_ts(fact.path)],
        [fact for fact in found.field_types if _is_js_ts(fact.path)],
        [entry for entry in found.imports if entry.language in cs.JS_TS_LANGUAGES],
    )


def _list_differences[T](name: str, python: list[T], engine: list[T]) -> list[str]:
    differences = [
        f"{name}[{at}]: - {expected!r}\n  + {found!r}"
        for at, (expected, found) in enumerate(zip(python, engine, strict=False))
        if expected != found
    ]
    if len(python) != len(engine):
        differences.append(
            f"{name}: {len(python)} entries - on Python, {len(engine)} + on the"
            f" engine; past the shorter: - {python[len(engine) :][:3]!r}"
            f" + {engine[len(python) :][:3]!r}"
        )
    return differences


def _assert_same_lists(python: Pending, rust: Pending) -> None:
    differences: list[str] = []
    for name, python_list, rust_list in zip(Pending._fields, python, rust, strict=True):
        differences += _list_differences(name, python_list, rust_list)
    assert not differences, (
        f"{len(differences)} differences, - JS/TS on Python, + on the engine:\n"
        + "\n".join(differences[:_SHOWN])
    )


def _edited(repo: Path, files: Mapping[str, str]) -> None:
    for rel, text in files.items():
        (repo / rel).write_bytes(text.encode(cs.ENCODING_UTF8))


def _with_capture(monkeypatch: pytest.MonkeyPatch, captured: CaptureSelection) -> None:
    def chosen() -> CaptureSelection:
        return captured

    monkeypatch.setattr(graph_updater, "default_capture", chosen)


class Written:
    """The engine's rows each run wrote, by the sink it wrote them to."""

    def __init__(self) -> None:
        self.made: list[tuple[object, list[JsTsDefinitionRows]]] = []

    def last(self, updater: GraphUpdater | None) -> list[str]:
        """The files the last of `updater`'s runs wrote the engine's rows
        of."""
        assert updater is not None
        found = [found for sink, found in self.made if sink is updater._sink]
        return sorted(rows.path for rows in found[-1]) if found else []


@pytest.fixture
def written(monkeypatch: pytest.MonkeyPatch) -> Written:
    made = Written()
    real = js_ts_engine.write_definition_rows

    def recorded(
        found: list[JsTsDefinitionRows],
        file_props: Mapping[str, GoFileProps],
        sink: object,
        then: Callable[[frozenset[tuple[str, str]]], None] | None = None,
        after_file_relationships: Callable[[str], None] | None = None,
    ) -> frozenset[tuple[str, str]]:
        made.made.append((sink, list(found)))
        return real(
            found,
            file_props,
            sink,
            then,
            after_file_relationships=after_file_relationships,
        )

    monkeypatch.setattr(js_ts_engine, "write_definition_rows", recorded)
    return made


class TestTheRunTakesTheEnginesFacts:
    @pytest.mark.parametrize(
        "groups",
        [[], ["+parameters", "+fields", "+enum_variants", "+constants"]],
        ids=["default", "members"],
    )
    def test_the_lists_are_pythons_fresh_on_a_sync_and_on_a_re_ingest(
        self,
        groups: list[str],
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        previewed: None,
        recorder: Recorder,
        written: Written,
    ) -> None:
        _with_capture(monkeypatch, resolve_capture(groups))
        repo = _repo(tmp_path / "repo", _MIXED)
        with ExitStack() as held_open:
            python = Synced(repo, tmp_path / "python", held_open, spec=L.PYTHON)
            rust = Synced(repo, tmp_path / "rust", held_open, spec=_SELECTION)
            fresh = recorder.last(rust.held)
            assert written.last(rust.held) == [
                "b/b.ts",
                "b/side.js",
                "c/c.js",
            ]
            found = _js_ts_only(fresh)
            assert found.type_facts
            assert found.imports
            if groups:
                assert found.parameter_types
                assert found.field_types
            _assert_same_lists(recorder.last(python.held), fresh)
            _assert_engines_agree(python, rust, fresh=True)

            _edited(repo, _MIXED_EDIT)
            for synced in (python, rust):
                synced.run()
            # And the file importing it, whose interface changed.
            assert written.last(rust.held) == ["b/b.ts", "c/c.js"]
            _assert_same_lists(recorder.last(python.held), recorder.last(rust.held))
            _assert_engines_agree(python, rust)

            _edited(repo, _MIXED_REINGESTED)
            for synced in (python, rust):
                synced.reingest(["c/c.js"], [])
            # And the file importing it.
            assert written.last(rust.held) == ["b/b.ts", "c/c.js"]
            _assert_same_lists(recorder.last(python.held), recorder.last(rust.held))
            _assert_same(python.graph, rust.graph, "graph")
        if groups:
            # A same-stem file of another language keeps its extension.
            for rel_type, owner in (
                (cs.RelationshipType.HAS_PARAMETER, "demo.b.b.ts.B.grow"),
                (cs.RelationshipType.HAS_FIELD, "demo.b.b.ts.B"),
                (cs.RelationshipType.HAS_VARIANT, "demo.b.b.ts.Kind"),
            ):
                assert any(rel_type in line and owner in line for line in rust.graph)

    def test_go_and_js_ts_entries_keep_their_walk_order(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        previewed: None,
        recorder: Recorder,
    ) -> None:
        # Go's and JS/TS's files take their entries out of the same lists,
        # and a JS/TS file's and the next Go file's both stand where the one
        # before them left the lists: one release puts each back in walk
        # order, around Python's entries after them.
        _with_capture(monkeypatch, _MEMBERS)
        repo = _repo(
            tmp_path / "repo",
            {
                "m/1.ts": "export function one(a: number): string { return ''; }\n",
                "m/2.go": (
                    'package m\n\nimport "fmt"\n\n'
                    "type T struct{ X int }\n\nfunc Two(b int) T { fmt.Println(); return T{} }\n"
                ),
                "m/3.py": "def three(c: int) -> int:\n    return c\n",
                "m/4.js": "import './1';\nexport class Four { x = 1; m(d) {} }\n",
                "m/5.go": "package m\n\nfunc (t T) Five(e string) string { return e }\n",
            },
        )
        with ExitStack() as held_open:
            python = Synced(repo, tmp_path / "python", held_open, spec=L.PYTHON)
            rust = Synced(
                repo, tmp_path / "rust", held_open, spec=f"{L.GO}=rust,{_SELECTION}"
            )

            found = recorder.last(rust.held)
            paths = [fact.path for fact in found.type_facts]
            assert paths.index("m/1.ts") < paths.index("m/2.go")
            assert paths.index("m/2.go") < paths.index("m/3.py")
            _assert_same_lists(recorder.last(python.held), found)
            _assert_engines_agree(python, rust, fresh=True)

    def test_pythons_own_never_reach_the_lists(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        previewed: None,
        recorder: Recorder,
    ) -> None:
        # What JS/TS's pass 2 queued is held out of the lists, and not one of
        # those entries is in them when the shared passes read them: the
        # engine's equal ones stand in their place.
        held: list[go_engine.HeldGoFacts] = []
        real_holding = go_engine.GoFactsGate.holding

        @contextmanager
        def holding(
            self: go_engine.GoFactsGate,
            lists: Callable[[], go_engine.GoPendingFacts],
            path: str | None,
            active: bool = True,
        ) -> Generator[go_engine.HeldGoFacts]:
            with real_holding(self, lists, path, active) as batch:
                yield batch
            if active and _is_js_ts(path):
                held.append(batch)

        monkeypatch.setattr(go_engine.GoFactsGate, "holding", holding)
        _with_capture(monkeypatch, _MEMBERS)
        repo = _repo(tmp_path / "repo", _MIXED)
        rust = Synced(repo, tmp_path / "rust", spec=_SELECTION)

        pythons = Pending([], [], [], [])
        for batch in held:
            for into, queued in zip(pythons, batch.queued, strict=True):
                into.extend(queued)
        assert all(pythons), "Python queued none of one kind for JS/TS"
        found = recorder.last(rust.held)
        assert all(_js_ts_only(found))
        # Each of Python's is kept alive by `held`, so no other has its id.
        taken = {id(entry) for queued in pythons for entry in queued}
        assert not [entry for queued in found for entry in queued if id(entry) in taken]

    def test_a_file_edited_between_the_two_reads_keeps_pass_2s_until_read_again(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        previewed: None,
        recorder: Recorder,
        written: Written,
    ) -> None:
        # Pass 2 parsed p/a.ts before the edit, the engine read it after: as
        # its rows, its facts and members stay pass 2's, which describe what
        # else pass 2 recorded of it, and so do every other file's, and the
        # next sync reads it again.
        _with_capture(monkeypatch, _MEMBERS)
        repo = _repo(
            tmp_path / "repo",
            {
                "p/a.ts": "import { T } from './b';\nexport function f(a: T): T { return a; }\n",
                "p/b.ts": "export class T { x = 1; }\n",
            },
        )
        real = GraphUpdater._read_js_ts_on_the_engine

        def edited_first(updater: GraphUpdater) -> None:
            _edited(
                repo,
                {
                    "p/a.ts": "import { T } from './b';\nexport function g(b: T): T[] { return [b]; }\n"
                },
            )
            real(updater)

        with ExitStack() as held_open:
            with monkeypatch.context() as racing:
                racing.setattr(GraphUpdater, "_read_js_ts_on_the_engine", edited_first)
                rust = Synced(repo, tmp_path / "rust", held_open, spec=_SELECTION)
            assert written.last(rust.held) == []
            found = _js_ts_only(recorder.last(rust.held))
            assert [fact.qualified_name for fact in found.type_facts] == [
                f"{_PROJECT}.p.a.f"
            ]
            assert [fact.parameter_qn for fact in found.parameter_types] == [
                f"{_PROJECT}.p.a.f.0"
            ]
            assert any(f'"{_PROJECT}.p.a.f.0"' in line for line in rust.graph)
            assert not any(f"{_PROJECT}.p.a.g" in line for line in rust.graph)

            rust.run()

            assert written.last(rust.held) == ["p/a.ts"]
            python = Synced(repo, tmp_path / "python", held_open, spec=L.PYTHON)
            _assert_same(python.graph, rust.graph, "graph")
            assert any(f'"{_PROJECT}.p.a.g.0"' in line for line in rust.graph)

    def test_an_import_the_engine_resolved_otherwise_keeps_pass_2s_entries(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        previewed: None,
        recorder: Recorder,
        written: Written,
    ) -> None:
        # Pass 2 bound `util` to the directory's index, the only module of
        # the name; `a/util.js` was made before the engine read the run, so
        # its resolver found that file instead. No file of the run changed,
        # and the rows are the engine's, but the importer's IMPORTS entries
        # stay pass 2's, which the rest of the run binds the name by.
        repo = _repo(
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

        def made_first(updater: GraphUpdater) -> None:
            made.write_text("export function run() { return 1; }\n")
            try:
                real(updater)
            finally:
                made.unlink()

        monkeypatch.setattr(GraphUpdater, "_read_js_ts_on_the_engine", made_first)
        with ExitStack() as held_open:
            python = Synced(repo, tmp_path / "python", held_open, spec=L.PYTHON)
            rust = Synced(repo, tmp_path / "rust", held_open, spec=_SELECTION)

            assert written.last(rust.held) == ["a/use.js", "a/util/index.js"]
            found = _js_ts_only(recorder.last(rust.held))
            assert [entry.full_name for entry in found.imports] == [
                f"{_PROJECT}.a.util.index"
            ]
            _assert_same_lists(recorder.last(python.held), recorder.last(rust.held))
            _assert_same(python.graph, rust.graph, "graph")

    def test_a_file_whose_members_the_engine_named_otherwise_keeps_pythons_own(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        previewed: None,
        recorder: Recorder,
        written: Written,
    ) -> None:
        # Where the engine's parameters, fields or enum variants of a file
        # are not those pass 2 wrote, every file keeps pass 2's rows and
        # facts, as where its definitions differ.
        real = js_ts_engine.engine_members

        def one_more(found: JsTsDefinitionRows) -> set[tuple[str, str]]:
            named = real(found)
            if found.path == "b/b.ts":
                named.add((cs.NodeLabel.PARAMETER, f"{_PROJECT}.b.b.ts.make.9"))
            return named

        _with_capture(monkeypatch, _MEMBERS)
        monkeypatch.setattr(js_ts_engine, "engine_members", one_more)
        repo = _repo(tmp_path / "repo", _MIXED)
        with ExitStack() as held_open:
            python = Synced(repo, tmp_path / "python", held_open, spec=L.PYTHON)
            rust = Synced(repo, tmp_path / "rust", held_open, spec=_SELECTION)

            assert written.last(rust.held) == []
            _assert_same_lists(recorder.last(python.held), recorder.last(rust.held))
            _assert_same(python.graph, rust.graph, "graph")
        assert any(f'"{_PROJECT}.b.b.ts.make.0"' in line for line in rust.graph)

    def test_a_run_stopped_before_the_engines_keeps_pythons_own(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, previewed: None
    ) -> None:
        # Stopped between pass 2 and stage 6, the run's lists hold what its
        # pass 2 queued for JS/TS, where it queued it, as with JS/TS on
        # Python.
        held: list[Pending] = []

        def fail(updater: GraphUpdater) -> None:
            held.append(_js_ts_only(Pending(*updater._go_pending())))
            raise RuntimeError("stage failed")

        def stopped(updater: GraphUpdater) -> Pending:
            with pytest.raises(RuntimeError, match="stage failed"):
                updater.run(force=True)
            return Pending(*updater._go_pending())

        monkeypatch.setattr(GraphUpdater, "_run_java_frontend", fail)
        repo = _repo(tmp_path / "repo", _MIXED)
        parsers, queries = load_parsers()
        if not cs.JS_TS_LANGUAGES <= set(parsers):
            pytest.skip("the JS/TS parsers are not available")
        found = {
            spec: stopped(
                GraphUpdater(
                    ingestor=_StatefulIngestor(),
                    repo_path=repo,
                    parsers=parsers,
                    queries=queries,
                    project_name=_PROJECT,
                    skip_embeddings=True,
                    state_dir=tmp_path / spec.replace(",", "_") / "state",
                    capture=_MEMBERS,
                    index_engine=parse_index_engine(spec),
                )
            )
            for spec in (L.PYTHON, _SELECTION)
        }

        # While held, JS/TS's are out of the lists.
        assert held[1] == Pending([], [], [], [])
        assert held[0].type_facts
        _assert_same_lists(found[L.PYTHON], found[_SELECTION])


class _Calls:
    """An ingestor that records each row it is handed, in order, with how a
    relationship's properties came."""

    def __init__(self) -> None:
        self.rows: list[tuple[str, str]] = []
        self.keyword: list[PropertyDict] = []
        self.positional: list[PropertyDict] = []

    def ensure_node_batch(self, label: str, properties: PropertyDict) -> None:
        self.rows.append((label, str(properties[cs.KEY_QUALIFIED_NAME])))

    def ensure_relationship_batch(
        self,
        from_spec: tuple[str, str, PropertyValue],
        rel_type: str,
        to_spec: tuple[str, str, PropertyValue],
        *args: PropertyDict | None,
        properties: PropertyDict | None = None,
    ) -> None:
        self.rows.append((rel_type, str(to_spec[2])))
        self.positional.extend(found for found in args if found)
        if properties:
            self.keyword.append(properties)

    def flush_all(self) -> None:
        pass


def _js_file_rows(sink: js_ts_engine.JsTsRowsGate, name: str) -> None:
    """What pass 2 writes for a JS/TS file declaring a function `name` with
    one parameter, a class with one field and an enum with one variant."""
    module = ("Module", cs.KEY_QUALIFIED_NAME, "m")
    function = ("Function", cs.KEY_QUALIFIED_NAME, f"m.{name}")
    sink.ensure_node_batch(module[0], {cs.KEY_QUALIFIED_NAME: "m"})
    sink.ensure_node_batch(function[0], {cs.KEY_QUALIFIED_NAME: function[2]})
    sink.ensure_relationship_batch(module, cs.RelationshipType.DEFINES, function)
    for label, rel_type, index in (
        (cs.NodeLabel.PARAMETER, cs.RelationshipType.HAS_PARAMETER, 0),
        (cs.NodeLabel.FIELD, cs.RelationshipType.HAS_FIELD, None),
        (cs.NodeLabel.ENUM_VARIANT, cs.RelationshipType.HAS_VARIANT, 0),
    ):
        member = (label, cs.KEY_QUALIFIED_NAME, f"m.{name}.{label}")
        sink.ensure_node_batch(label, {cs.KEY_QUALIFIED_NAME: member[2]})
        if index is None:
            sink.ensure_relationship_batch(function, rel_type, member)
        else:
            sink.ensure_relationship_batch(
                function, rel_type, member, properties={cs.KEY_INDEX: index}
            )


def _found(
    path: str, nodes: list[tuple[str, str]], digest: str = "d"
) -> JsTsDefinitionRows:
    return JsTsDefinitionRows(
        path,
        [
            GoDefinitionRow(cs.NodeLabel(label), qn, {cs.KEY_QUALIFIED_NAME: qn})
            for label, qn in nodes
        ],
        [],
        [],
        digest,
    )


class TestTheGate:
    def test_the_rows_gate_drops_pythons_members_only_when_asked(self) -> None:
        inner = _Calls()
        gate = js_ts_engine.JsTsRowsGate(inner, ALL_ENABLED)
        with gate.holding(path="f.ts"):
            _js_file_rows(gate, "F")
        gate.release(files={"f.ts"}, members=True)
        assert inner.rows == []

        with gate.holding(path="f.ts"):
            _js_file_rows(gate, "F")
        gate.release(files={"f.ts"})
        assert [kind for kind, _ in inner.rows] == [
            "Parameter",
            "HAS_PARAMETER",
            "Field",
            "HAS_FIELD",
            "EnumVariant",
            "HAS_VARIANT",
        ]
        # A file whose rows the engine did not write keeps all of Python's.
        inner.rows.clear()
        with gate.holding(path="f.ts"):
            _js_file_rows(gate, "F")
        gate.release(files={"other.ts"}, members=True)
        assert len(inner.rows) == 9

    def test_what_is_held_is_named_by_file_and_label(self) -> None:
        gate = js_ts_engine.JsTsRowsGate(_Calls(), ALL_ENABLED)
        with gate.holding(path="f.ts"):
            _js_file_rows(gate, "F")

        assert gate.held_by_file(["f.ts"], cs.JS_TS_ENGINE_MEMBER_LABELS) == {
            "f.ts": frozenset(
                {
                    ("Parameter", "m.F.Parameter"),
                    ("Field", "m.F.Field"),
                    ("EnumVariant", "m.F.EnumVariant"),
                }
            )
        }
        assert gate.held_by_file(["f.ts"]) == {
            "f.ts": frozenset({("Module", "m"), ("Function", "m.F")})
        }

    def test_a_file_keeps_pass_2s_rows_unless_the_engine_named_its_members_alike(
        self,
    ) -> None:
        definitions = [("Module", "m"), ("Function", "m.F")]
        found = [
            _found("same.ts", [*definitions, ("Parameter", "m.F.0")]),
            _found(
                "more.ts", [*definitions, ("Parameter", "m.F.0"), ("Field", "m.F.x")]
            ),
            _found("none.ts", definitions),
        ]
        parsed = dict.fromkeys(("same.ts", "more.ts", "none.ts"), "d")
        held = dict.fromkeys(parsed, set(definitions))
        members = dict.fromkeys(parsed, {("Parameter", "m.F.0")})

        assert js_ts_engine.kept_files(found, parsed, held, members) == {
            "more.ts",
            "none.ts",
        }
        # Without the members asked for, neither side names any.
        assert js_ts_engine.kept_files(found[2:], parsed, held) == {
            "same.ts",
            "more.ts",
        }

    def test_a_members_place_is_passed_by_keyword(self) -> None:
        inner = _Calls()
        function = (cs.NodeLabel.FUNCTION, cs.KEY_QUALIFIED_NAME, "m.F")
        parameter = (cs.NodeLabel.PARAMETER, cs.KEY_QUALIFIED_NAME, "m.F.0")
        place: PropertyDict = {cs.KEY_INDEX: 0}
        found = JsTsDefinitionRows(
            "f.js",
            [
                GoDefinitionRow(cs.NodeLabel.MODULE, "m", {cs.KEY_QUALIFIED_NAME: "m"}),
                GoDefinitionRow(
                    cs.NodeLabel.FUNCTION, "m.F", {cs.KEY_QUALIFIED_NAME: "m.F"}
                ),
                GoDefinitionRow(
                    cs.NodeLabel.PARAMETER, "m.F.0", {cs.KEY_QUALIFIED_NAME: "m.F.0"}
                ),
            ],
            [],
            [
                GoDefinitionLink(
                    function, cs.RelationshipType.HAS_PARAMETER, parameter, place
                ),
            ],
            "digest",
        )

        written = js_ts_engine.write_definition_rows(
            [found], {"f.js": GoFileProps({cs.KEY_PATH: "f.js"}, {})}, inner
        )

        # A member is no definition the deferred links resolve into.
        assert written == {(cs.NodeLabel.FUNCTION, "m.F")}
        assert inner.keyword == [place]
        assert inner.positional == []


class TestTheNames:
    def test_the_facts_carry_the_graphs_names(self) -> None:
        made = engine_frame.engine()
        if made is None or not hasattr(made, "JS_TS_DEFINITION_FACT_NAMES"):
            pytest.skip("the extension lacks the JS/TS engine's facts")
        names, _other_kinds, hex_prefixes, escapes, continuations = type(
            made
        ).JS_TS_DEFINITION_FACT_NAMES

        assert dict(names) == {
            "ENUM_VARIANT": cs.NodeLabel.ENUM_VARIANT,
            "HAS_VARIANT": cs.RelationshipType.HAS_VARIANT,
            "KEY_VALUE": cs.KEY_VALUE,
            "CONSTANT": cs.NodeLabel.CONSTANT,
            "DEFINES_CONSTANT": cs.RelationshipType.DEFINES_CONSTANT,
            "CHAR_COLON": cs.CHAR_COLON,
        }
        assert len(names) == len(dict(names))
        assert frozenset(hex_prefixes) == cs.JS_HEX_ESCAPE_PREFIXES
        assert dict(escapes) == cs.JS_CHAR_ESCAPES
        assert frozenset(continuations) == cs.JS_LINE_CONTINUATIONS

    def test_every_kind_the_masking_names_is_a_js_ts_grammars_or_listed(
        self,
    ) -> None:
        # The engine reads the kinds of Python's masking a JS/TS tree can
        # hold, and lists the rest, which a Rust test holds every JS/TS
        # grammar to lacking: a kind Python's masking comes to name is
        # either read or listed, never left out unnoticed.
        made = engine_frame.engine()
        if made is None or not hasattr(made, "JS_TS_DEFINITION_FACT_NAMES"):
            pytest.skip("the extension lacks the JS/TS engine's facts")
        _names, other_kinds, *_ = type(made).JS_TS_DEFINITION_FACT_NAMES
        parsers, _queries = load_parsers()
        if not cs.JS_TS_LANGUAGES <= set(parsers):
            pytest.skip("the JS/TS parsers are not available")
        languages: list[Language] = [
            parser.language
            for name, parser in parsers.items()
            if name in cs.JS_TS_LANGUAGES and parser.language is not None
        ]
        named = (
            set(type_facts._DECLARED_NAME_NODE_TYPES)
            | set(type_facts._DECLARED_NAME_FIELDS)
            | set(type_facts._SCOPED_TYPE_PARAM_PARENTS)
            | set(type_facts._QUALIFIED_PARENT_TYPES)
        )

        held = {
            kind
            for kind in named
            if any(language.id_for_node_kind(kind, True) for language in languages)
        }

        assert len(languages) == len(cs.JS_TS_LANGUAGES)
        assert held
        assert named - held <= set(other_kinds)
        assert not held & set(other_kinds)
