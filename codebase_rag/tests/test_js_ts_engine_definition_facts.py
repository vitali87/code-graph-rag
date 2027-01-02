"""JavaScript's and TypeScript's type facts, IMPORTS entries, parameters, fields
and enum variants, which a run takes from the engine.

docs/reports/PHASE4_JSTS.md, step 4c, as #3974 does for Go: besides each
definition's node and what contains it, the engine reads what the passes after
stage 6 need of each JS/TS file a run re-parses. Its rows hold, when the run's
capture groups ask for them, each function's and method's Parameter nodes,
each class's and interface's Field nodes and each TypeScript enum's
EnumVariant nodes, with what declares each; and each file carries what is
queued for those passes: each function's and method's type facts with the
masked spans of its annotations, which the type pass turns into RETURNS and
ACCEPTS edges, each parameter's and field's declared type, which the OF_TYPE
pass resolves, and its IMPORTS entries with their sites, which the flush
writes (`JsTsFileRows`). The run keeps each file's place in its lists as pass
2 comes to it, which parses no JS/TS file, and puts the engine's there
(`go_engine.GoFactsGate`, the gate Go's go through, released once for both
families).

What the edges say is held by the recorded answers (`js_ts_recorded.py`).
These tests hold that the entries stand at their files' places in the walk,
around other languages' own, and that a sync and a re-ingest leave the graph a
fresh index writes, with the member groups on and off, and with Go's beside
them. Pass 2 queues none of its own; a file edited while the run goes on hands
on what the run read of it, and one made then binds no import; a run stopped
before stage 6 puts them there on its way out; and the facts carry the graph's
names.
"""

from __future__ import annotations

from collections.abc import Callable, Generator, Iterable, Mapping
from contextlib import ExitStack, contextmanager
from itertools import groupby
from pathlib import Path
from typing import NamedTuple

import pytest
from tree_sitter import Language

from codebase_rag import constants as cs
from codebase_rag import (
    engine_frame,
    go_engine,
    graph_updater,
    js_ts_engine,
)
from codebase_rag.canonical_graph import difference
from codebase_rag.capture import CaptureSelection, resolve_capture
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers import type_facts
from codebase_rag.parsers.definition_processor import DefinitionProcessor
from codebase_rag.parsers.field_nodes import PendingFieldType
from codebase_rag.parsers.import_processor import ImportProcessor
from codebase_rag.parsers.parameter_nodes import PendingParameterType
from codebase_rag.tests.js_ts_calls_harness import JsTsRows, written_repo
from codebase_rag.tests.test_go_engine_incremental import (
    Synced,
    _assert_fresh,
)
from codebase_rag.types_defs import (
    DeferredImportEdge,
    GoDefinitionLink,
    GoDefinitionRow,
    GoFileProps,
    JsTsFileRows,
    PendingTypeFact,
    PropertyDict,
    PropertyValue,
)
from evals.cgr_graph import _StatefulIngestor

L = cs.SupportedLanguage
_PROJECT = "demo"
_SHOWN = 20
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


_A_PARAMETER, _ITS_TYPE = '"demo.a.a.f.0"', '"demo.b.b.ts.B"'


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


def _list_differences[T](name: str, wanted: list[T], held: list[T]) -> list[str]:
    differences = [
        f"{name}[{at}]: - {expected!r}\n  + {found!r}"
        for at, (expected, found) in enumerate(zip(wanted, held, strict=False))
        if expected != found
    ]
    if len(wanted) != len(held):
        differences.append(f"{name}: - {len(wanted)} entries, + {len(held)}")
    return differences


def _assert_same_lists(wanted: Pending, held: Pending) -> None:
    differences: list[str] = []
    for name, expected, found in zip(Pending._fields, wanted, held, strict=True):
        differences += _list_differences(name, expected, found)
    assert not differences, (
        f"{len(differences)} differences, - first, + second:\n"
        + "\n".join(differences[:_SHOWN])
    )


def _files_in_order(facts: Iterable[PendingTypeFact]) -> list[str | None]:
    """The files whose entries a list holds, in the order it does."""
    return [path for path, _entries in groupby(fact.path for fact in facts)]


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
        self.made: list[tuple[object, list[JsTsFileRows]]] = []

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
        found: list[JsTsFileRows],
        file_props: Mapping[str, GoFileProps],
        sink: object,
    ) -> None:
        made.made.append((sink, list(found)))
        real(found, file_props, sink)

    monkeypatch.setattr(js_ts_engine, "write_definition_rows", recorded)
    return made


class TestTheRunTakesTheEnginesFacts:
    @pytest.mark.index_engine("python=python")
    @pytest.mark.parametrize(
        "groups",
        [[], ["+parameters", "+fields", "+enum_variants", "+constants"]],
        ids=["default", "members"],
    )
    def test_they_stand_in_walk_order_fresh_on_a_sync_and_on_a_re_ingest(
        self,
        groups: list[str],
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        recorder: Recorder,
        written: Written,
    ) -> None:
        _with_capture(monkeypatch, resolve_capture(groups))
        repo = written_repo(tmp_path / "repo", _MIXED)
        with ExitStack() as held_open:
            synced = Synced(repo, tmp_path / "synced", held_open)
            fresh = recorder.last(synced.held)
            assert written.last(synced.held) == ["b/b.ts", "b/side.js", "c/c.js"]
            assert _files_in_order(fresh.type_facts) == [
                "a/a.py",
                "b/b.py",
                "b/b.ts",
                "b/side.js",
                "c/c.js",
                "c/c.py",
            ]
            found = _js_ts_only(fresh)
            assert found.imports
            if groups:
                assert found.parameter_types
                assert found.field_types

            _edited(repo, _MIXED_EDIT)
            synced.run()
            # And the file importing it, whose interface changed.
            assert written.last(synced.held) == ["b/b.ts", "c/c.js"]
            assert _files_in_order(recorder.last(synced.held).type_facts) == [
                "b/b.ts",
                "c/c.js",
                "c/c.py",
            ]
            _assert_fresh(synced, tmp_path / "fresh")

            _edited(repo, _MIXED_REINGESTED)
            synced.reingest(["c/c.js"], [])
            # And the file importing it.
            assert written.last(synced.held) == ["b/b.ts", "c/c.js"]
            again = Synced(repo, tmp_path / "fresh_again")
            # A re-ingest of any language drops the type of an unchanged
            # file's parameter that no import names.
            lost = f"- E\tOF_TYPE\tParameter\t{_A_PARAMETER}\tClass\t{_ITS_TYPE}\t{{}}"
            assert difference(again.graph, synced.graph) == ([lost] if groups else [])
        if groups:
            # A same-stem file of another language keeps its extension.
            for rel_type, owner in (
                (cs.RelationshipType.HAS_PARAMETER, "demo.b.b.ts.B.grow"),
                (cs.RelationshipType.HAS_FIELD, "demo.b.b.ts.B"),
                (cs.RelationshipType.HAS_VARIANT, "demo.b.b.ts.Kind"),
            ):
                assert any(rel_type in line and owner in line for line in synced.graph)

    def test_go_and_js_ts_entries_keep_their_walk_order(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        recorder: Recorder,
    ) -> None:
        # Go's and JS/TS's files take their entries out of the same lists,
        # and a JS/TS file's and the next Go file's both stand where the one
        # before them left the lists: one release puts each back in walk
        # order, around Python's entries after them.
        _with_capture(monkeypatch, _MEMBERS)
        repo = written_repo(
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
            synced = Synced(repo, tmp_path / "synced", held_open)

            found = recorder.last(synced.held)
            assert _files_in_order(found.type_facts) == [
                "m/1.ts",
                "m/2.go",
                "m/3.py",
                "m/4.js",
                "m/5.go",
            ]
            _assert_fresh(synced, tmp_path / "fresh")

    def test_pythons_own_never_reach_the_lists(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        recorder: Recorder,
    ) -> None:
        # Pass 2 comes to each JS/TS file, whose place in the lists is kept,
        # and queues nothing there: what the shared passes read of the family
        # is the engine's.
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
        repo = written_repo(tmp_path / "repo", _MIXED)
        synced = Synced(repo, tmp_path / "synced")

        assert {batch.path for batch in held} == {
            path for path in _MIXED if _is_js_ts(path)
        }
        assert not any(any(batch.queued) for batch in held)
        assert all(_js_ts_only(recorder.last(synced.held)))

    def test_a_file_edited_during_the_run_keeps_its_first_text_until_read_again(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        recorder: Recorder,
        written: Written,
    ) -> None:
        # The run read p/a.ts before the edit, and the fold runs after: as its
        # rows, its facts and members are those of the bytes the run hashed,
        # and the next sync reads the file again.
        _with_capture(monkeypatch, _MEMBERS)
        repo = written_repo(
            tmp_path / "repo",
            {
                "p/a.ts": "import { T } from './b';\nexport function f(a: T): T { return a; }\n",
                "p/b.ts": "export class T { x = 1; }\n",
            },
        )
        real = GraphUpdater._hand_back_js_ts_index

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
                racing.setattr(GraphUpdater, "_hand_back_js_ts_index", edited_first)
                synced = Synced(repo, tmp_path / "synced", held_open)
            assert written.last(synced.held) == ["p/a.ts", "p/b.ts"]
            found = _js_ts_only(recorder.last(synced.held))
            assert [fact.qualified_name for fact in found.type_facts] == [
                f"{_PROJECT}.p.a.f"
            ]
            assert [fact.parameter_qn for fact in found.parameter_types] == [
                f"{_PROJECT}.p.a.f.0"
            ]
            assert any(f'"{_PROJECT}.p.a.f.0"' in line for line in synced.graph)
            assert not any(f"{_PROJECT}.p.a.g" in line for line in synced.graph)

            synced.run()

            assert written.last(synced.held) == ["p/a.ts"]
            _assert_fresh(synced, tmp_path / "fresh")
            assert any(f'"{_PROJECT}.p.a.g.0"' in line for line in synced.graph)

    def test_a_file_made_during_the_run_takes_no_import_from_another(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        recorder: Recorder,
        written: Written,
    ) -> None:
        # `util` is the directory's index, the only module of the name when
        # the run read its files: `a/util.js`, made before the fold, is the
        # next run's to see, and the importer's IMPORTS entries are those of
        # the file the rest of the run binds the name by.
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
        real = GraphUpdater._hand_back_js_ts_index

        def made_first(updater: GraphUpdater) -> None:
            made.write_text("export function run() { return 1; }\n")
            try:
                real(updater)
            finally:
                made.unlink()

        monkeypatch.setattr(GraphUpdater, "_hand_back_js_ts_index", made_first)
        with ExitStack() as held_open:
            synced = Synced(repo, tmp_path / "synced", held_open)
            monkeypatch.undo()

            assert written.last(synced.held) == ["a/use.js", "a/util/index.js"]
            found = _js_ts_only(recorder.last(synced.held))
            assert [entry.full_name for entry in found.imports] == [
                f"{_PROJECT}.a.util.index"
            ]
            _assert_fresh(synced, tmp_path / "fresh")

    def test_a_run_stopped_before_the_engines_queues_them_on_its_way_out(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recorder: Recorder
    ) -> None:
        # Stopped between pass 2 and stage 6, the run's lists end up holding
        # what those of a run that goes on hold when the shared passes read
        # them.
        held: list[Pending] = []

        def fail(updater: GraphUpdater) -> None:
            held.append(_js_ts_only(Pending(*updater._go_pending())))
            raise RuntimeError("stage failed")

        repo = written_repo(tmp_path / "repo", _MIXED)
        parsers, queries = load_parsers()
        if not cs.JS_TS_LANGUAGES <= set(parsers):
            pytest.skip("the JS/TS parsers are not available")

        def updater(name: str) -> GraphUpdater:
            return GraphUpdater(
                ingestor=_StatefulIngestor(),
                repo_path=repo,
                parsers=parsers,
                queries=queries,
                project_name=_PROJECT,
                skip_embeddings=True,
                state_dir=tmp_path / name / "state",
                capture=_MEMBERS,
            )

        gone_on = updater("gone_on")
        gone_on.run(force=True)
        stopped = updater("stopped")
        monkeypatch.setattr(GraphUpdater, "_run_java_frontend", fail)
        with pytest.raises(RuntimeError, match="stage failed"):
            stopped.run(force=True)

        # Until stage 6, JS/TS's are out of the lists.
        assert held == [Pending([], [], [], [])]
        _assert_same_lists(recorder.last(gone_on), Pending(*stopped._go_pending()))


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


class TestTheWriter:
    def test_a_members_place_is_passed_by_keyword(self) -> None:
        inner = _Calls()
        function = (cs.NodeLabel.FUNCTION, cs.KEY_QUALIFIED_NAME, "m.F")
        parameter = (cs.NodeLabel.PARAMETER, cs.KEY_QUALIFIED_NAME, "m.F.0")
        place: PropertyDict = {cs.KEY_INDEX: 0}
        found = JsTsRows(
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

        js_ts_engine.write_definition_rows(
            [found], {"f.js": GoFileProps({cs.KEY_PATH: "f.js"}, {})}, inner
        )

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
