"""JavaScript's and TypeScript's definition rows, which a run writes as the
engine read them.

docs/reports/PHASE4_JSTS.md, steps 4b to 4d and 8c: Python's pass 2 parses no
JS/TS file. A run writes each one it re-parses at stage 6, as the engine read
it ahead and folds it: its Module, its definitions and what contains each of
them, CONTAINS_MODULE, DEFINES and DEFINES_METHOD, the DEFINES stage 6
resolves for what a function declares inside it, and the module extras'
load-time CALLS (`js_ts_engine.write_definition_rows`). A prototype link's
INHERITS is stage 6's, with the classes'.

What the rows say is held by the recorded answers (`js_ts_recorded.py`). These
tests check that pass 2 and the deferred links reach the store with none of
JS/TS's definition rows, fresh, on a sync and on a re-ingest, each of which
leaves the graph a fresh index writes; that a file edited while the run goes
on is written as the run read it, and one the engine could not read by the
next run; that a run stopped before stage 6 writes its rows on its way out;
and that the rows carry the graph's names.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag import engine_frame, graph_updater, js_ts_engine
from codebase_rag.capture import CaptureSelection, resolve_capture
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.definition_processor import DefinitionProcessor
from codebase_rag.services import IngestorProtocol
from codebase_rag.services.graph_service import MemgraphIngestor
from codebase_rag.tests.js_ts_calls_harness import (
    DEFINITION_LABELS,
    DEFINITION_RELATIONSHIPS,
    MEMBER_LABELS,
    MEMBER_RELATIONSHIPS,
    JsTsRows,
    written_repo,
)
from codebase_rag.tests.js_ts_definitions_corners import CORNERS, MEMBERS
from codebase_rag.tests.test_go_engine_incremental import (
    Synced,
    _assert_fresh,
)
from codebase_rag.types_defs import (
    GoDefinitionLink,
    GoDefinitionRow,
    GoFileProps,
    JsTsFileRows,
    PropertyDict,
    PropertyValue,
)
from evals.cgr_graph import _StatefulIngestor

L = cs.SupportedLanguage
_PROJECT = "demo"
_SHOWN = 20
_SEED = 4074
_GENERATED = 400
_JS_TS_SUFFIXES = cs.JS_TS_ALL_EXTENSIONS

# A file of each member the groups ask for, whose rows are the engine's too
# (step 4c), written after the definitions' nodes they hang off.
_MEMBERS = {
    "m.ts": (
        "export enum Color { Red, Green = 3 }\n"
        "export interface Shape { area: number; name?: string; }\n"
        "export class Box implements Shape {\n  area = 1;\n  static count = 0;\n"
        "  constructor(public w: number, private h = 2) {}\n"
        "  grow(by: number, ...rest: number[]): Box { return this; }\n}\n"
        "export function make(a: string, { b }: { b: number } = { b: 1 }) {\n"
        "  const inner = (x: number) => x;\n  return inner(1);\n}\n"
        "/** The first. */\nexport const FIRST: Shape = new Box(1);\n"
    ),
    "p.js": (
        "function Animal(name) { this.name = name; }\n"
        "Animal.prototype.speak = function (loud) { return loud; };\n"
        "function Dog(name) { Animal.call(this, name); }\n"
        "Dog.prototype = Object.create(Animal.prototype);\n"
        "module.exports = (function () { return Dog; })();\n"
    ),
}
# A small repository a sync edits, beside a file it leaves alone.
_EDITED = {
    "a/one.ts": (
        "export class One {\n  run(x: number) { const step = () => x; return step(); }\n}\n"
        "export function helper() { function local() {} return local; }\n"
    ),
    "a/two.js": (
        "const lib = { go() { return 1; } };\n"
        "lib.after = function () { function inner() {} };\n"
        "module.exports = lib;\n"
    ),
    "b/three.ts": "export interface Three { m(): void }\nexport type T = number;\n",
}
_EDIT = {
    "a/one.ts": (
        "export class One {\n  run(x: number) { return x; }\n  added() {}\n}\n"
        "export function helper() { class Local {} return Local; }\n"
    ),
}
_REINGESTED = {
    "a/two.js": (
        "/** The lib. */\nconst lib = { go() { return 2; } };\nmodule.exports = lib;\n"
    ),
}


@pytest.fixture
def members_on(monkeypatch: pytest.MonkeyPatch) -> None:
    # Every member group on, as
    # `CGR_CAPTURE=+parameters,+fields,+enum_variants,+constants`
    # sets them: the engine's Parameter, Field, EnumVariant and Constant rows
    # replace Python's.
    def with_members() -> CaptureSelection:
        return MEMBERS

    monkeypatch.setattr(graph_updater, "default_capture", with_members)


class Written:
    """The rows each run wrote from the engine, by the store it wrote them
    to: `--engine-mode both` indexes a repository twice more, with runs of
    its own."""

    def __init__(self) -> None:
        self.made: list[tuple[IngestorProtocol, Sequence[JsTsFileRows]]] = []

    def of(self, updater: GraphUpdater) -> list[JsTsFileRows]:
        return [
            file for sink, found in self.made if sink is updater._sink for file in found
        ]

    def last(self, updater: GraphUpdater | None) -> list[str]:
        """The files the last of `updater`'s runs wrote rows for."""
        assert updater is not None
        found = [found for sink, found in self.made if sink is updater._sink]
        return sorted(file.path for file in found[-1])


@pytest.fixture
def written(monkeypatch: pytest.MonkeyPatch) -> Written:
    made = Written()
    real = js_ts_engine.write_definition_rows

    def recorded(
        found: Sequence[JsTsFileRows],
        file_props: Mapping[str, GoFileProps],
        sink: IngestorProtocol,
    ) -> None:
        made.made.append((sink, found))
        real(found, file_props, sink)

    monkeypatch.setattr(js_ts_engine, "write_definition_rows", recorded)
    return made


def _indexed(repo: Path, scratch: Path) -> GraphUpdater:
    parsers, queries = load_parsers()
    if not cs.JS_TS_LANGUAGES <= set(parsers):
        pytest.skip("the JS/TS parsers are not available")
    updater = GraphUpdater(
        ingestor=_StatefulIngestor(),
        repo_path=repo,
        parsers=parsers,
        queries=queries,
        project_name=_PROJECT,
        skip_embeddings=True,
        state_dir=scratch / "state",
    )
    updater.run(force=True)
    return updater


class Recorded:
    """The definition rows each store received while Python's pass 2, a
    re-ingest's re-parse or the deferred links ran, by the store."""

    def __init__(self) -> None:
        self.depth = 0
        self.rows: list[tuple[IngestorProtocol, str]] = []

    def of(self, updater: GraphUpdater | None) -> list[str]:
        assert updater is not None
        return [row for store, row in self.rows if store is updater.ingestor]


def _in_python_passes[**P, R](made: Recorded, real: Callable[P, R]) -> Callable[P, R]:
    def counted(*args: P.args, **kwargs: P.kwargs) -> R:
        made.depth += 1
        try:
            return real(*args, **kwargs)
        finally:
            made.depth -= 1

    return counted


def _is_in_the_folders(properties: Mapping[str, PropertyValue]) -> bool:
    return _in_the_folders(properties.get(cs.KEY_QUALIFIED_NAME))


@pytest.fixture
def recorded(monkeypatch: pytest.MonkeyPatch) -> Recorded:
    made = Recorded()
    for owner, name in (
        (GraphUpdater, "_process_files"),
        (GraphUpdater, "_reingest_reparse"),
        (DefinitionProcessor, "resolve_deferred_parent_links"),
    ):
        monkeypatch.setattr(owner, name, _in_python_passes(made, getattr(owner, name)))
    real_node = MemgraphIngestor.ensure_node_batch
    real_relationship = MemgraphIngestor.ensure_relationship_batch

    def node(
        self: MemgraphIngestor, label: str, properties: dict[str, PropertyValue]
    ) -> None:
        if made.depth and label in DEFINITION_LABELS and _is_in_the_folders(properties):
            name = properties[cs.KEY_QUALIFIED_NAME]
            made.rows.append((self, f"{label} {name}"))
        real_node(self, label, properties)

    def relationship(
        self: MemgraphIngestor,
        from_spec: tuple[str, str, PropertyValue],
        rel_type: str,
        to_spec: tuple[str, str, PropertyValue],
        properties: PropertyDict | None = None,
    ) -> None:
        if (
            made.depth
            and rel_type in DEFINITION_RELATIONSHIPS
            and _in_the_folders(to_spec[2])
        ):
            made.rows.append((self, f"{rel_type} {to_spec[2]}"))
        real_relationship(self, from_spec, rel_type, to_spec, properties)

    monkeypatch.setattr(MemgraphIngestor, "ensure_node_batch", node)
    monkeypatch.setattr(MemgraphIngestor, "ensure_relationship_batch", relationship)
    return made


def _in_the_folders(name: PropertyValue) -> bool:
    # The repositories below name their modules under these folders.
    return str(name).startswith((f"{_PROJECT}.a.", f"{_PROJECT}.b."))


def _edited(repo: Path, files: Mapping[str, str]) -> None:
    for rel, text in files.items():
        (repo / rel).write_bytes(text.encode(cs.ENCODING_UTF8))


def _before_the_fold(patch: pytest.MonkeyPatch, change: Callable[[], None]) -> None:
    """Have `change` run once pass 2 is over, before the fold."""
    real = GraphUpdater._hand_back_js_ts_index

    def changed_first(updater: GraphUpdater) -> None:
        change()
        real(updater)

    patch.setattr(GraphUpdater, "_hand_back_js_ts_index", changed_first)


class TestTheRunWritesTheEnginesRows:
    @pytest.mark.index_engine("python=python")
    def test_pythons_passes_reach_the_store_with_none_of_js_ts_rows(
        self, tmp_path: Path, recorded: Recorded
    ) -> None:
        # Beside Python's own rows, which the probe sees there.
        files = {**_EDITED, "a/four.py": "class Four:\n    def run(self): ...\n"}
        repo = written_repo(tmp_path / "repo", files)
        with ExitStack() as held_open:
            synced = Synced(repo, tmp_path / "synced", held_open)

            assert set(recorded.of(synced.held)) == {
                f"{kind} {_PROJECT}.a.four{of}"
                for kind, of in (
                    (cs.NodeLabel.MODULE, ""),
                    (cs.NodeLabel.CLASS, ".Four"),
                    (cs.NodeLabel.METHOD, ".Four.run"),
                    (cs.RelationshipType.CONTAINS_MODULE, ""),
                    (cs.RelationshipType.DEFINES, ".Four"),
                    (cs.RelationshipType.DEFINES_METHOD, ".Four.run"),
                )
            }

    def test_a_sync_and_a_re_ingest_write_the_rows_of_what_they_re_parse(
        self, tmp_path: Path, recorded: Recorded, written: Written
    ) -> None:
        repo = written_repo(tmp_path / "repo", _EDITED)
        with ExitStack() as held_open:
            synced = Synced(repo, tmp_path / "synced", held_open)
            assert written.last(synced.held) == ["a/one.ts", "a/two.js", "b/three.ts"]

            _edited(repo, _EDIT)
            synced.run()
            assert written.last(synced.held) == ["a/one.ts"]
            _assert_fresh(synced, tmp_path / "fresh")

            _edited(repo, _REINGESTED)
            synced.reingest(["a/two.js"], [])
            assert written.last(synced.held) == ["a/two.js"]
            _assert_fresh(synced, tmp_path / "fresh_again")

            assert recorded.of(synced.held) == []

    def test_the_engine_writes_rows_of_these_kinds_alone(
        self, tmp_path: Path, members_on: None, written: Written
    ) -> None:
        # Its Module and definitions under the labels the fold registers, the
        # members the capture groups ask for, and the edges that hold them.
        files = {
            f"{name}/{rel}": data
            for name, corner in {**CORNERS, "members": _MEMBERS}.items()
            for rel, data in corner.items()
        }
        repo = written_repo(tmp_path / "repo", files)

        rows = written.of(_indexed(repo, tmp_path))

        assert {
            row.label for file in rows for row in (*file.nodes, *file.updates)
        } == DEFINITION_LABELS | MEMBER_LABELS
        assert {
            link.rel_type for file in rows for link in file.relationships
        } == DEFINITION_RELATIONSHIPS | MEMBER_RELATIONSHIPS

    def test_a_run_with_the_io_group_on_fills_what_its_passes_read(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Python's I/O walks read the tables the fold leaves: each class's
        # bases among them, on a full build, a sync of a file of another
        # language, which parses no JS/TS file, and a re-ingest of one.
        captured = resolve_capture(["+io"])
        monkeypatch.setattr(graph_updater, "default_capture", lambda: captured)
        files = {
            "a/base.ts": "export class Base { go() {} }\n",
            "a/child.ts": (
                "import { Base } from './base';\n"
                "export class Child extends Base {}\n"
                "export function run() { new Child().go(); }\n"
            ),
            "b/other.py": "def f():\n    return 1\n",
        }
        repo = written_repo(tmp_path / "repo", files)
        call = (f"{_PROJECT}.a.child.run", f"{_PROJECT}.a.base.Base.go")
        with ExitStack() as held_open:
            synced = Synced(repo, tmp_path / "synced", held_open)
            assert any(all(f'"{end}"' in line for end in call) for line in synced.graph)

            _edited(repo, {"b/other.py": "def f():\n    return 2\n"})
            synced.run()
            _assert_fresh(synced, tmp_path / "fresh")

            _edited(repo, {"a/child.ts": files["a/child.ts"] + "// edited\n"})
            synced.reingest(["a/child.ts"], [])
            _assert_fresh(synced, tmp_path / "fresh_again")

    def test_a_file_edited_during_the_run_is_written_as_the_run_read_it(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        written: Written,
    ) -> None:
        # The bytes the run hashed are what the engine reads, whatever the
        # disk holds by stage 6: the graph is the one of the first text, and
        # the next sync finds the edit.
        repo = written_repo(tmp_path / "repo", _EDITED)
        first = written_repo(tmp_path / "first" / "repo", _EDITED)

        with ExitStack() as held_open:
            before = Synced(first, tmp_path / "before", held_open)
            with monkeypatch.context() as racing:
                _before_the_fold(racing, lambda: _edited(repo, _EDIT))
                synced = Synced(repo, tmp_path / "synced", held_open)
            assert written.last(synced.held) == ["a/one.ts", "a/two.js", "b/three.ts"]
            root = str(tmp_path)
            assert [line.replace(f"{root}/first", root) for line in before.graph] == (
                synced.graph
            )

            synced.run()

            assert written.last(synced.held) == ["a/one.ts"]
            _assert_fresh(synced, tmp_path / "fresh")

    def test_a_file_made_between_the_two_reads_leaves_pass_2s_unresolved_note(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        written: Written,
    ) -> None:
        # The engine found nothing at `./missing.js` when it read the files,
        # and the note of the specifier is the only record of the import: a
        # file made there before the fold leaves it, and the next sync, which
        # finds the file new, reads the importer again by it.
        repo = written_repo(
            tmp_path / "repo", {"a/imp.js": "import { m } from './missing.js';\n"}
        )
        made = {"a/missing.js": "export const m = 1;\n"}
        with ExitStack() as held_open:
            with monkeypatch.context() as racing:
                _before_the_fold(racing, lambda: _edited(repo, made))
                synced = Synced(repo, tmp_path / "synced", held_open)
            assert written.last(synced.held) == ["a/imp.js"]
            [noted] = [
                line for line in synced.graph if cs.KEY_UNRESOLVED_SPECIFIERS in line
            ]
            assert "./missing.js" in noted

            synced.run()

            assert written.last(synced.held) == ["a/imp.js", "a/missing.js"]
            _assert_fresh(synced, tmp_path / "fresh")

    def test_a_file_edited_while_the_fold_runs_changes_no_file_s_rows(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        written: Written,
    ) -> None:
        # `foo/bar.ts`'s prototype method hangs off `foo.ts`'s `Ctor`, which
        # `foo.ts` loses while the fold runs and gets back after: a fold that
        # read the disk again would leave the method to its module.
        files = {
            "foo.ts": "export class bar { Ctor() {} }\n",
            "foo/bar.ts": (
                "declare const Ctor: any;\nCtor.prototype.m = function () {};\n"
            ),
        }
        repo = written_repo(tmp_path / "repo", files)
        left_alone = _indexed(repo, tmp_path / "left_alone")
        real = GraphUpdater._hand_back_js_ts_index

        def edited_first(updater: GraphUpdater) -> None:
            _edited(repo, {"foo.ts": "export class bar {}\n"})
            try:
                real(updater)
            finally:
                _edited(repo, files)

        monkeypatch.setattr(GraphUpdater, "_hand_back_js_ts_index", edited_first)
        edited = _indexed(repo, tmp_path / "edited")

        assert written.last(edited) == ["foo.ts", "foo/bar.ts"]
        expected, found = left_alone.ingestor, edited.ingestor
        assert isinstance(expected, _StatefulIngestor)
        assert isinstance(found, _StatefulIngestor)
        assert found.keyed_edges == expected.keyed_edges
        defines = [
            edge
            for edge in found.keyed_edges
            if edge[2] == cs.RelationshipType.DEFINES
            and edge[4] == "demo.foo.bar.Ctor.m"
        ]
        assert [edge[0] for edge in defines] == [cs.NodeLabel.METHOD]

    def test_a_file_a_reingest_leaves_alone_edited_during_it_is_read_again(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        written: Written,
    ) -> None:
        # The re-ingest re-parses `foo/bar.ts` alone, and reads `foo.ts`,
        # whose `Ctor` the prototype method hangs off, from the disk: one
        # edited since the graph was made, though it is as before by the time
        # the re-ingest ends (review on #4003). Neither can be told from the
        # graph, so the next sync reads both again.
        files = {
            "foo.ts": "export class bar { Ctor() {} }\n",
            "foo/bar.ts": (
                "declare const Ctor: any;\nCtor.prototype.m = function () {};\n"
            ),
        }
        repo = written_repo(tmp_path / "repo", files)
        real = GraphUpdater._read_js_ts_ahead

        def edited_during(
            updater: GraphUpdater,
            walked: list[tuple[Path, str]] | None,
            sources: Mapping[str, bytes],
        ) -> None:
            if updater is not synced.held:
                # One `--engine-mode both` runs beside this run.
                real(updater, walked, sources)
                return
            _edited(repo, {"foo.ts": "export class bar {}\n"})
            try:
                real(updater, walked, sources)
            finally:
                _edited(repo, {"foo.ts": files["foo.ts"]})

        with ExitStack() as held_open:
            synced = Synced(repo, tmp_path / "synced", held_open)
            assert written.last(synced.held) == ["foo.ts", "foo/bar.ts"]
            _edited(repo, {"foo/bar.ts": files["foo/bar.ts"] + "// edited\n"})
            with monkeypatch.context() as racing:
                racing.setattr(GraphUpdater, "_read_js_ts_ahead", edited_during)
                synced.reingest(["foo/bar.ts"], [])
            assert written.last(synced.held) == ["foo/bar.ts"]

            synced.run()

            assert written.last(synced.held) == ["foo.ts", "foo/bar.ts"]
            _assert_fresh(synced, tmp_path / "fresh")

    def test_a_file_the_engine_could_not_read_is_the_next_runs(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        written: Written,
    ) -> None:
        # The engine's read of a file did not finish, though the run hashed
        # it: the run writes the others and leaves its hash out, so the next
        # one reads it, and the files that could not see its names.
        repo = written_repo(tmp_path / "repo", _EDITED)
        real = GraphUpdater._read_js_ts_ahead
        scratch = tmp_path / "synced"

        def unread(
            updater: GraphUpdater,
            walked: list[tuple[Path, str]] | None,
            sources: Mapping[str, bytes],
        ) -> None:
            # This run's alone: `--engine-mode both` runs others beside it.
            if walked is not None and updater.state_dir.is_relative_to(scratch):
                walked = [entry for entry in walked if entry[1] != "b/three.ts"]
            real(updater, walked, sources)

        with ExitStack() as held_open:
            with monkeypatch.context() as failing:
                failing.setattr(GraphUpdater, "_read_js_ts_ahead", unread)
                synced = Synced(repo, scratch, held_open)
            assert written.last(synced.held) == ["a/one.ts", "a/two.js"]

            synced.run()

            assert "b/three.ts" in written.last(synced.held)
            _assert_fresh(synced, tmp_path / "fresh")

    def test_a_run_stopped_before_the_engines_rows_writes_them_on_its_way_out(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Stopped between pass 2 and stage 6, which writes the rows, after the
        # old subtrees went: the run folds and writes on its way out.
        def fail(_self: GraphUpdater) -> None:
            raise RuntimeError("stage failed")

        repo = written_repo(tmp_path / "repo", _EDITED)
        monkeypatch.setattr(GraphUpdater, "_run_java_frontend", fail)
        parsers, queries = load_parsers()
        store = _StatefulIngestor()
        updater = GraphUpdater(
            ingestor=store,
            repo_path=repo,
            parsers=parsers,
            queries=queries,
            project_name=_PROJECT,
            skip_embeddings=True,
            state_dir=tmp_path / "state",
        )
        with pytest.raises(RuntimeError, match="stage failed"):
            updater.run(force=True)

        names = {
            str(props.get(cs.KEY_QUALIFIED_NAME)) for props in store.nodes.values()
        }
        for name in ("a.one.One", "a.one.helper", "a.two.go", "b.three.Three"):
            assert f"{_PROJECT}.{name}" in names, name
        assert updater._js_ts_rows_files == []


class _Calls:
    """An ingestor that records each row it is handed, in order, with the
    properties a relationship's came by position."""

    def __init__(self) -> None:
        self.rows: list[tuple[str, str]] = []
        self.positional: list[PropertyDict] = []

    def ensure_node_batch(self, label: str, properties: PropertyDict) -> None:
        self.rows.append((label, str(properties[cs.KEY_QUALIFIED_NAME])))

    def ensure_relationship_batch(
        self,
        from_spec: tuple[str, str, PropertyValue],
        rel_type: str,
        to_spec: tuple[str, str, PropertyValue],
        *args: PropertyDict | None,
    ) -> None:
        self.rows.append((rel_type, str(to_spec[2])))
        self.positional.extend(properties for properties in args if properties)

    def flush_all(self) -> None:
        pass


class TestTheWriter:
    def test_the_rows_are_written_nodes_first_as_pass_2_passes_them(self) -> None:
        inner = _Calls()
        module = (cs.NodeLabel.MODULE, cs.KEY_QUALIFIED_NAME, "m")
        child = (cs.NodeLabel.FUNCTION, cs.KEY_QUALIFIED_NAME, "m.C")
        found = JsTsRows(
            "f.js",
            [
                GoDefinitionRow(cs.NodeLabel.MODULE, "m", {cs.KEY_QUALIFIED_NAME: "m"}),
                GoDefinitionRow(
                    cs.NodeLabel.FUNCTION, "m.C", {cs.KEY_QUALIFIED_NAME: "m.C"}
                ),
            ],
            [
                GoDefinitionRow(
                    cs.NodeLabel.FUNCTION,
                    "m.C",
                    {cs.KEY_QUALIFIED_NAME: "m.C", cs.KEY_IS_EXPORTED: True},
                )
            ],
            [
                GoDefinitionLink(module, cs.RelationshipType.DEFINES, child),
                GoDefinitionLink(module, cs.RelationshipType.CALLS, child),
            ],
            "digest",
        )
        store = _StatefulIngestor()

        js_ts_engine.write_definition_rows(
            [found],
            {"f.js": GoFileProps({cs.KEY_PATH: "f.js"}, {cs.KEY_NAME: "f.js"})},
            store,
        )
        js_ts_engine.write_definition_rows([found], {}, inner)

        assert inner.rows == [
            ("Module", "m"),
            ("Function", "m.C"),
            ("Function", "m.C"),
            ("DEFINES", "m.C"),
            ("CALLS", "m.C"),
        ]
        assert inner.positional == []
        # The file's properties on its first rows, none on the second write.
        assert store.nodes[("Module", "m")] == {
            cs.KEY_QUALIFIED_NAME: "m",
            cs.KEY_NAME: "f.js",
        }
        assert store.nodes[("Function", "m.C")] == {
            cs.KEY_QUALIFIED_NAME: "m.C",
            cs.KEY_PATH: "f.js",
            cs.KEY_IS_EXPORTED: True,
        }

    def test_a_write_that_raises_stops_none_of_the_other_files(self) -> None:
        # The store refuses a.js's function: b.js's rows, whose old subtree is
        # gone already, are written all the same, and so are a.js's module and
        # edges, as pass 2 went on to its next file. The first error is raised
        # once every row was tried.
        class Refusing(_Calls):
            def ensure_node_batch(self, label: str, properties: PropertyDict) -> None:
                if properties[cs.KEY_QUALIFIED_NAME] == "m.a.F":
                    raise RuntimeError("store refused")
                super().ensure_node_batch(label, properties)

        def rows(name: str) -> JsTsRows:
            module = (cs.NodeLabel.MODULE, cs.KEY_QUALIFIED_NAME, f"m.{name}")
            function = (cs.NodeLabel.FUNCTION, cs.KEY_QUALIFIED_NAME, f"m.{name}.F")
            return JsTsRows(
                f"{name}.js",
                [
                    GoDefinitionRow(label, qn, {key: qn})
                    for label, key, qn in (module, function)
                ],
                [],
                [GoDefinitionLink(module, cs.RelationshipType.DEFINES, function)],
                "digest",
            )

        inner = Refusing()
        both = [rows("a"), rows("b")]

        with pytest.raises(RuntimeError, match="store refused"):
            js_ts_engine.write_definition_rows(both, {}, inner)

        assert inner.rows == [
            ("Module", "m.a"),
            ("Module", "m.b"),
            ("Function", "m.b.F"),
            ("DEFINES", "m.a.F"),
            ("DEFINES", "m.b.F"),
        ]


class TestTheNames:
    def test_the_rows_carry_the_graphs_names(self) -> None:
        made = engine_frame.engine()
        if made is None or not hasattr(made, "JS_TS_DEFINITION_ROW_NAMES"):
            pytest.skip("the extension lacks the JS/TS engine's definition rows")
        names = {
            "FUNCTION": cs.NodeLabel.FUNCTION,
            "CALLS": cs.RelationshipType.CALLS,
            "KEY_UNRESOLVED_SPECIFIERS": cs.KEY_UNRESOLVED_SPECIFIERS,
            "KEY_IS_EXPORTED": cs.KEY_IS_EXPORTED,
            "PREFIX_ANONYMOUS": cs.PREFIX_ANONYMOUS,
        }

        assert dict(type(made).JS_TS_DEFINITION_ROW_NAMES) == names
