"""JS/TS's definition rows written from the Rust engine in place of Python's.

docs/reports/PHASE4_JSTS.md, step 4b: under the family's preview, a run
writes each JS/TS file it re-parses as the engine reads and folds it: its
Module, its definitions and what contains each of them, CONTAINS_MODULE,
DEFINES and DEFINES_METHOD, the DEFINES stage 6 resolves for what a function
declares inside it, and the module extras' load-time CALLS
(`js_ts_engine.write_definition_rows`). A prototype link's INHERITS is stage
6's, with the classes'. Python's pass 2 still runs for JS/TS, for what else
it records, and the run's sink holds back what it writes for a JS/TS file
until the engine's rows are written, then lets through all but what those
replace (`js_ts_engine.JsTsRowsGate`).

These tests hold the ingestor calls of a run under the preview to those of
the same run on Python, as a multiset (the engine's rows arrive at stage 6,
where pass 2 wrote them file by file), and the stored graph to Python's, on
the corners of the definition read and the fold, every JS/TS source the
tests write and generated files, and again with the member capture groups
on, whose Parameter, Field and EnumVariant rows are the engine's too (step
4c), on those and the corners of each fact;
check that pass 2 and the deferred links reach the store with none of
JS/TS's definition rows, fresh, on a sync and on a re-ingest; that a file
the engine did not read as pass 2 parsed it, or named otherwise, keeps
Python's rows, as does a run stopped before stage 6; and that the rows carry
the graph's names.
"""

from __future__ import annotations

import inspect
import random
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack
from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag import engine_frame, graph_updater, index_engine, js_ts_engine
from codebase_rag.capture import ALL_ENABLED, CaptureSelection, resolve_capture
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.index_engine import parse_index_engine
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.definition_processor import DefinitionProcessor
from codebase_rag.parsers.import_processor import ImportProcessor
from codebase_rag.services import IngestorProtocol
from codebase_rag.services.graph_service import MemgraphIngestor
from codebase_rag.tests.js_ts_engine_corpus import (
    generated_definition_sources,
    written_snippets,
)
from codebase_rag.tests.test_go_engine_incremental import (
    Synced,
    _assert_engines_agree,
    _assert_same,
)
from codebase_rag.tests.test_js_ts_engine_definition_props import (
    CORNERS,
    FACTS_CORNERS,
    FOLD_CORNERS,
    MEMBERS,
    _repo,
)
from codebase_rag.types_defs import (
    GoDefinitionLink,
    GoDefinitionRow,
    GoFileProps,
    JsTsDefinitionRows,
    JsTsIndexParts,
    PropertyDict,
    PropertyValue,
)
from evals.cgr_graph import _StatefulIngestor

L = cs.SupportedLanguage
_PROJECT = "demo"
_SHOWN = 20
_SEED = 4074
_GENERATED = 400
_LABELS = cs.JS_TS_ENGINE_DEFINITION_LABELS
_RELATIONSHIPS = cs.JS_TS_ENGINE_DEFINITION_RELATIONSHIPS
# Every language of the family on Rust, which the preview allows.
_SELECTION = ",".join(f"{language}=rust" for language in sorted(cs.JS_TS_LANGUAGES))
_JS_TS_SUFFIXES = cs.JS_TS_ALL_EXTENSIONS

# What a value is, with its type: `True == 1` in Python.
type _Frozen = tuple[str, str | int | float | bool | tuple[str, ...] | None]
type _Props = tuple[tuple[str, _Frozen], ...]
type _End = tuple[str, str, _Frozen]
# One ingestor call: a node `(label, properties)`, or a relationship
# `(start, rel_type, end, positional properties, keyword properties)`.
type _Call = tuple[str, _Props] | tuple[_End, str, _End, tuple[_Props, ...], _Props]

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
def previewed(monkeypatch: pytest.MonkeyPatch) -> None:
    # The family runs on Rust only under its preview.
    monkeypatch.setattr(index_engine, "PREVIEW", cs.JS_TS_LANGUAGES)


@pytest.fixture
def members_on(monkeypatch: pytest.MonkeyPatch) -> None:
    # Every member group on, as
    # `CGR_CAPTURE=+parameters,+fields,+enum_variants,+constants`
    # sets them: the engine's Parameter, Field, EnumVariant and Constant rows
    # replace Python's.
    def with_members() -> CaptureSelection:
        return MEMBERS

    monkeypatch.setattr(graph_updater, "default_capture", with_members)


def _frozen(value: PropertyValue) -> _Frozen:
    if isinstance(value, list):
        return type(value).__name__, tuple(value)
    return type(value).__name__, value


def _props(properties: PropertyDict | None) -> _Props:
    # The time a sync completed differs between two runs of one index.
    return tuple(
        sorted(
            (key, _frozen(value))
            for key, value in (properties or {}).items()
            if key != cs.KEY_LAST_SYNCED_AT
        )
    )


def _end(spec: tuple[str, str, PropertyValue]) -> _End:
    label, key, value = spec
    return str(label), key, _frozen(value)


class _Recording(_StatefulIngestor):
    """The graph store, which also counts each call it is handed, as the
    run made it: its arguments, and whether a relationship's properties came
    by position or by keyword."""

    def __init__(self) -> None:
        super().__init__()
        self.calls: Counter[_Call] = Counter()

    def ensure_node_batch(self, label: str, properties: PropertyDict) -> None:
        self.calls[(str(label), _props(properties))] += 1
        super().ensure_node_batch(label, properties)

    def ensure_relationship_batch(
        self,
        from_spec: tuple[str, str, PropertyValue],
        rel_type: str,
        to_spec: tuple[str, str, PropertyValue],
        *args: PropertyDict | None,
        **kwargs: PropertyDict | None,
    ) -> None:
        self.calls[
            (
                _end(from_spec),
                str(rel_type),
                _end(to_spec),
                tuple(_props(properties) for properties in args),
                tuple(
                    (key, ("dict", _props(properties)))
                    for key, properties in sorted(kwargs.items())
                ),
            )
        ] += 1
        super().ensure_relationship_batch(from_spec, rel_type, to_spec, *args, **kwargs)

    def stored(self) -> tuple[dict[tuple[str, PropertyValue], _Props], set[str]]:
        """The graph as it is stored: each node with its properties, and
        each edge with its site and properties, as text."""
        nodes = {node: _props(properties) for node, properties in self.nodes.items()}
        edges = {
            repr((edge, _props(self.edge_props.get(edge)))) for edge in self.keyed_edges
        }
        return nodes, edges


class Written:
    """The rows each run wrote from the engine, by the store it wrote them
    to: `--engine-mode both` indexes a repository twice more, with runs of
    its own."""

    def __init__(self) -> None:
        self.made: list[tuple[IngestorProtocol, Sequence[JsTsDefinitionRows]]] = []

    def of(self, updater: GraphUpdater) -> list[JsTsDefinitionRows]:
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
        found: Sequence[JsTsDefinitionRows],
        file_props: Mapping[str, GoFileProps],
        sink: IngestorProtocol,
        then: Callable[[frozenset[tuple[str, str]]], None] | None = None,
        after_file_relationships: Callable[[str], None] | None = None,
    ) -> frozenset[tuple[str, str]]:
        made.made.append((sink, found))
        return real(
            found,
            file_props,
            sink,
            then,
            after_file_relationships=after_file_relationships,
        )

    monkeypatch.setattr(js_ts_engine, "write_definition_rows", recorded)
    return made


def _indexed(repo: Path, scratch: Path, spec: str) -> GraphUpdater:
    parsers, queries = load_parsers()
    if not cs.JS_TS_LANGUAGES <= set(parsers):
        pytest.skip("the JS/TS parsers are not available")
    updater = GraphUpdater(
        ingestor=_Recording(),
        repo_path=repo,
        parsers=parsers,
        queries=queries,
        project_name=_PROJECT,
        skip_embeddings=True,
        state_dir=scratch / "state",
        index_engine=parse_index_engine(spec),
    )
    updater.run(force=True)
    return updater


def _js_ts_files(files: Mapping[str, str | bytes]) -> set[str]:
    return {path for path in files if path.endswith(_JS_TS_SUFFIXES)}


def _assert_calls_are_pythons(
    files: Mapping[str, str | bytes], scratch: Path, written: Written
) -> int:
    """`files` indexed on Python and under the preview: the same ingestor
    calls, each as often, the same stored graph, and every JS/TS file's rows
    the engine's. The number of calls compared."""
    repo = _repo(scratch / "repo", files)
    python = _indexed(repo, scratch / "python", L.PYTHON)
    with pytest.MonkeyPatch.context() as preview:
        preview.setattr(index_engine, "PREVIEW", cs.JS_TS_LANGUAGES)
        rust = _indexed(repo, scratch / "rust", _SELECTION)
    expected, found = python.ingestor, rust.ingestor
    assert isinstance(expected, _Recording)
    assert isinstance(found, _Recording)
    differences = [f"-{call}" for call in (expected.calls - found.calls)]
    differences += [f"+{call}" for call in (found.calls - expected.calls)]
    assert not differences, (
        f"{len(differences)} calls differ, - Python's, + under the preview:\n"
        + "\n".join(differences[:_SHOWN])
    )
    assert expected.stored() == found.stored()
    # Not Python's own, kept: every JS/TS file pass 2 parsed is the engine's.
    rows = written.of(rust)
    assert {file.path for file in rows} == _js_ts_files(files)
    assert all(file.nodes for file in rows)
    return sum(expected.calls.values())


def _corpus(sources: Iterator[tuple[str, str]], prefix: str) -> dict[str, str | bytes]:
    return {
        f"{prefix}{index:04d}/{prefix}{extension}": text
        for index, (extension, text) in enumerate(sources)
    }


class TestTheIngestorCallsArePythons:
    @pytest.mark.parametrize("corner", sorted(CORNERS))
    def test_on_each_corner_of_the_read(
        self, corner: str, tmp_path: Path, written: Written
    ) -> None:
        assert _assert_calls_are_pythons(CORNERS[corner], tmp_path, written) > 10

    @pytest.mark.parametrize("corner", sorted(FOLD_CORNERS))
    def test_on_each_corner_of_the_fold(
        self, corner: str, tmp_path: Path, written: Written
    ) -> None:
        assert _assert_calls_are_pythons(FOLD_CORNERS[corner], tmp_path, written) > 10

    def test_on_every_js_ts_source_the_tests_write(
        self, tmp_path: Path, written: Written
    ) -> None:
        files = _corpus(iter(written_snippets()), "s")

        # The corpus must not shrink unnoticed. #3958's consolidation of the
        # suite left 24,328 calls; the floor sits some 13% under them.
        assert _assert_calls_are_pythons(files, tmp_path, written) > 21000

    def test_on_generated_files(self, tmp_path: Path, written: Written) -> None:
        rng = random.Random(_SEED)  # noqa: S311 - a reproducible corpus, not a secret
        files = _corpus(iter(generated_definition_sources(rng, _GENERATED)), "g")

        assert _assert_calls_are_pythons(files, tmp_path, written) > 8000

    def test_with_parameters_fields_and_enum_variants_on(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, written: Written
    ) -> None:
        # The engine's members, written after the definitions' nodes they
        # hang off, in place of Python's (step 4c).
        captured = resolve_capture(
            ["+parameters", "+fields", "+enum_variants", "+constants"]
        )

        def with_groups() -> CaptureSelection:
            return captured

        monkeypatch.setattr(graph_updater, "default_capture", with_groups)

        assert _assert_calls_are_pythons(_MEMBERS, tmp_path, written) > 50
        labels = {row.label for file in written.made[-1][1] for row in file.nodes}
        assert labels >= cs.JS_TS_ENGINE_MEMBER_LABELS


class TestTheIngestorCallsArePythonsWithTheMembersOn:
    @pytest.mark.parametrize("corner", sorted(FACTS_CORNERS))
    def test_on_each_corner_of_a_fact(
        self, corner: str, tmp_path: Path, members_on: None, written: Written
    ) -> None:
        assert _assert_calls_are_pythons(FACTS_CORNERS[corner], tmp_path, written) > 10

    @pytest.mark.parametrize("corner", sorted(CORNERS))
    def test_on_each_corner_of_the_read(
        self, corner: str, tmp_path: Path, members_on: None, written: Written
    ) -> None:
        assert _assert_calls_are_pythons(CORNERS[corner], tmp_path, written) > 10

    def test_on_every_js_ts_source_the_tests_write(
        self, tmp_path: Path, members_on: None, written: Written
    ) -> None:
        files = _corpus(iter(written_snippets()), "s")

        # The corpus must not shrink unnoticed. #3958's consolidation of the
        # suite left 31,778 calls; the floor sits some 13% under them.
        assert _assert_calls_are_pythons(files, tmp_path, written) > 27500

    def test_on_generated_files(
        self, tmp_path: Path, members_on: None, written: Written
    ) -> None:
        rng = random.Random(_SEED)  # noqa: S311 - a reproducible corpus, not a secret
        files = _corpus(iter(generated_definition_sources(rng, _GENERATED)), "g")

        assert _assert_calls_are_pythons(files, tmp_path, written) > 9000


class Recorded:
    """The JS/TS definition rows each store received while Python's pass 2,
    a re-ingest's re-parse or the deferred links ran, by the store."""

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


def _is_js_ts_node(properties: Mapping[str, PropertyValue]) -> bool:
    return str(properties.get(cs.KEY_PATH, "")).endswith(_JS_TS_SUFFIXES)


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
        if made.depth and label in _LABELS and _is_js_ts_node(properties):
            made.rows.append((self, label))
        real_node(self, label, properties)

    def relationship(
        self: MemgraphIngestor,
        from_spec: tuple[str, str, PropertyValue],
        rel_type: str,
        to_spec: tuple[str, str, PropertyValue],
        properties: PropertyDict | None = None,
    ) -> None:
        if made.depth and rel_type in _RELATIONSHIPS and _ends_in_js_ts(to_spec):
            made.rows.append((self, rel_type))
        real_relationship(self, from_spec, rel_type, to_spec, properties)

    monkeypatch.setattr(MemgraphIngestor, "ensure_node_batch", node)
    monkeypatch.setattr(MemgraphIngestor, "ensure_relationship_batch", relationship)
    return made


def _ends_in_js_ts(to_spec: tuple[str, str, PropertyValue]) -> bool:
    # The repositories below name their JS/TS modules under these folders.
    return str(to_spec[2]).startswith((f"{_PROJECT}.a.", f"{_PROJECT}.b."))


def _edited(repo: Path, files: Mapping[str, str]) -> None:
    for rel, text in files.items():
        (repo / rel).write_bytes(text.encode(cs.ENCODING_UTF8))


class TestTheRunWritesTheEnginesRows:
    def test_pythons_passes_reach_the_store_with_none_of_js_ts_rows(
        self, tmp_path: Path, previewed: None, recorded: Recorded
    ) -> None:
        repo = _repo(tmp_path / "repo", _EDITED)
        with ExitStack() as held_open:
            python = Synced(repo, tmp_path / "python", held_open, spec=L.PYTHON)
            rust = Synced(repo, tmp_path / "rust", held_open, spec=_SELECTION)

            # The probe sees them where Python writes them.
            assert set(recorded.of(python.held)) >= {
                cs.NodeLabel.MODULE,
                cs.NodeLabel.FUNCTION,
                cs.NodeLabel.CLASS,
                cs.RelationshipType.DEFINES,
                cs.RelationshipType.DEFINES_METHOD,
                cs.RelationshipType.CONTAINS_MODULE,
            }
            assert recorded.of(rust.held) == []
            _assert_engines_agree(python, rust, fresh=True)

    def test_a_sync_and_a_re_ingest_write_the_rows_of_what_they_re_parse(
        self, tmp_path: Path, previewed: None, recorded: Recorded, written: Written
    ) -> None:
        repo = _repo(tmp_path / "repo", _EDITED)
        with ExitStack() as held_open:
            python = Synced(repo, tmp_path / "python", held_open, spec=L.PYTHON)
            rust = Synced(repo, tmp_path / "rust", held_open, spec=_SELECTION)
            assert written.last(rust.held) == ["a/one.ts", "a/two.js", "b/three.ts"]

            _edited(repo, _EDIT)
            for synced in (python, rust):
                synced.run()
            assert written.last(rust.held) == ["a/one.ts"]
            _assert_engines_agree(python, rust)

            _edited(repo, _REINGESTED)
            for synced in (python, rust):
                synced.reingest(["a/two.js"], [])
            assert written.last(rust.held) == ["a/two.js"]
            _assert_same(python.graph, rust.graph, "graph")

            assert recorded.of(rust.held) == []

    def test_only_a_full_build_asks_the_fold_for_the_project_index(
        self,
        tmp_path: Path,
        previewed: None,
        monkeypatch: pytest.MonkeyPatch,
        written: Written,
    ) -> None:
        # The rows read none of the bases stage 6 names: a sync or re-ingest
        # whose calls Python walks (it captures the I/O group) asks the fold
        # for no project index, so an unchanged file's bases are not walked
        # through every barrel again, where Python's stage 6 names only a
        # re-parsed file's. A full build asks, as Python's names every
        # class's bases again, and so does any run whose calls the engine
        # walks (`test_js_ts_engine_call_pass.py`).
        captured = resolve_capture(["+io"])
        monkeypatch.setattr(graph_updater, "default_capture", lambda: captured)
        asked: list[tuple[ImportProcessor, bool]] = []
        real = js_ts_engine.js_ts_index
        signature = inspect.signature(real)

        def recorded(*args: object, **kwargs: object) -> JsTsIndexParts:
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            imports = bound.arguments["imports"]
            assert isinstance(imports, ImportProcessor)
            asked.append((imports, bool(bound.arguments["index"])))
            return real(*args, **kwargs)

        monkeypatch.setattr(js_ts_engine, "js_ts_index", recorded)
        files = {
            "a/base.ts": "export class Base {}\n",
            "a/child.ts": (
                "import { Base } from './base';\nexport class Child extends Base {}\n"
            ),
            "b/other.py": "def f():\n    return 1\n",
        }
        repo = _repo(tmp_path / "repo", files)

        def own(updater: GraphUpdater | None) -> list[bool]:
            assert updater is not None
            processor = updater.factory.import_processor
            return [index for imports, index in asked if imports is processor]

        with ExitStack() as held_open:
            python = Synced(repo, tmp_path / "python", held_open, spec=L.PYTHON)
            rust = Synced(repo, tmp_path / "rust", held_open, spec=_SELECTION)
            assert rust.held is not None
            assert own(rust.held) == [True]
            parts = rust.held.js_ts_engine_index
            assert parts is not None
            assert parts.parents[f"{_PROJECT}.a.child.Child"] == [
                f"{_PROJECT}.a.base.Base"
            ]

            _edited(repo, {"b/other.py": "def f():\n    return 2\n"})
            for synced in (python, rust):
                synced.run()
            assert own(rust.held) == [True, False]
            parts = rust.held.js_ts_engine_index
            assert parts is not None
            assert not parts.parents
            assert not parts.index_text
            _assert_engines_agree(python, rust)

            _edited(repo, {"a/child.ts": files["a/child.ts"] + "// edited\n"})
            for synced in (python, rust):
                synced.reingest(["a/child.ts"], [])
            assert own(rust.held) == [True, False, False]
            assert written.last(rust.held) == ["a/child.ts"]
            _assert_same(python.graph, rust.graph, "graph")

    def test_a_file_edited_between_the_two_reads_keeps_pass_2s_rows(
        self,
        tmp_path: Path,
        previewed: None,
        monkeypatch: pytest.MonkeyPatch,
        written: Written,
    ) -> None:
        # Pass 2 parsed the file before the edit, the engine read it after:
        # its rows would describe another source than what else pass 2
        # recorded of it. It keeps pass 2's, and so does every other file,
        # whose rows the engine built against a registry this one's names
        # changed; the next sync reads it again.
        repo = _repo(tmp_path / "repo", _EDITED)
        real = GraphUpdater._read_js_ts_on_the_engine

        def edited_first(updater: GraphUpdater) -> None:
            _edited(repo, _EDIT)
            real(updater)

        with ExitStack() as held_open:
            with monkeypatch.context() as racing:
                racing.setattr(GraphUpdater, "_read_js_ts_on_the_engine", edited_first)
                rust = Synced(repo, tmp_path / "rust", held_open, spec=_SELECTION)
            assert written.last(rust.held) == []
            # Pass 2's source: the helper's local function, not the edit's
            # class.
            assert any(
                f'"{_PROJECT}.a.one.helper.local"' in line for line in rust.graph
            )
            assert not any(
                f'"{_PROJECT}.a.one.One.added"' in line for line in rust.graph
            )

            rust.run()

            assert written.last(rust.held) == ["a/one.ts"]
            python = Synced(repo, tmp_path / "python", held_open, spec=L.PYTHON)
            _assert_same(python.graph, rust.graph, "graph")

    def test_a_file_made_between_the_two_reads_leaves_pass_2s_unresolved_note(
        self,
        tmp_path: Path,
        previewed: None,
        monkeypatch: pytest.MonkeyPatch,
        written: Written,
    ) -> None:
        # Pass 2 found nothing at `./missing.js` and noted the specifier, the
        # only record of the import; the engine's resolver finds the file
        # made since. The Module keeps pass 2's note until pass 2 parses the
        # importer again, as on Python.
        repo = _repo(
            tmp_path / "repo", {"a/imp.js": "import { m } from './missing.js';\n"}
        )
        real = GraphUpdater._read_js_ts_on_the_engine

        def made_first(updater: GraphUpdater) -> None:
            _edited(repo, {"a/missing.js": "export const m = 1;\n"})
            real(updater)

        monkeypatch.setattr(GraphUpdater, "_read_js_ts_on_the_engine", made_first)
        rust = _indexed(repo, tmp_path / "rust", _SELECTION)

        assert written.last(rust) == ["a/imp.js"]
        assert isinstance(rust.ingestor, _Recording)
        module = rust.ingestor.nodes[(cs.NodeLabel.MODULE, f"{_PROJECT}.a.imp")]
        assert module[cs.KEY_UNRESOLVED_SPECIFIERS] == ["./missing.js"]

    def test_a_file_edited_between_the_two_reads_leaves_no_file_the_engines_rows(
        self,
        tmp_path: Path,
        previewed: None,
        monkeypatch: pytest.MonkeyPatch,
        written: Written,
    ) -> None:
        # `foo/bar.ts`'s prototype method hangs off `foo.ts`'s `Ctor`, a
        # method pass 2 registered; `foo.ts` lost it before the engine read
        # the run. Its rows built against that registry would leave the
        # method to its module, though `foo/bar.ts` is unchanged: no file's
        # rows are the engine's, and the graph is what pass 2 wrote.
        files = {
            "foo.ts": "export class bar { Ctor() {} }\n",
            "foo/bar.ts": (
                "declare const Ctor: any;\nCtor.prototype.m = function () {};\n"
            ),
        }
        repo = _repo(tmp_path / "repo", files)
        real = GraphUpdater._read_js_ts_on_the_engine

        def edited_first(updater: GraphUpdater) -> None:
            _edited(repo, {"foo.ts": "export class bar {}\n"})
            try:
                real(updater)
            finally:
                _edited(repo, files)

        monkeypatch.setattr(GraphUpdater, "_read_js_ts_on_the_engine", edited_first)
        python = _indexed(repo, tmp_path / "python", L.PYTHON)
        rust = _indexed(repo, tmp_path / "rust", _SELECTION)

        assert written.last(rust) == []
        expected, found = python.ingestor, rust.ingestor
        assert isinstance(expected, _Recording)
        assert isinstance(found, _Recording)
        assert expected.stored() == found.stored()
        defines = [
            edge
            for edge in found.keyed_edges
            if edge[2] == cs.RelationshipType.DEFINES
            and edge[4] == "demo.foo.bar.Ctor.m"
        ]
        assert [edge[0] for edge in defines] == [cs.NodeLabel.METHOD]

    def test_a_file_a_reingest_leaves_alone_edited_during_the_read_keeps_pythons(
        self,
        tmp_path: Path,
        previewed: None,
        monkeypatch: pytest.MonkeyPatch,
        written: Written,
    ) -> None:
        # The re-ingest re-parses `foo/bar.ts` alone; `foo.ts`, whose `Ctor`
        # the prototype method hangs off in the registry the re-ingest
        # keeps, loses it while the engine reads the walk and gets it back
        # after (review on #4003). Rows the engine built against its own
        # registry would leave the method to its module, though the file
        # they are for read as pass 2 parsed it: they stay pass 2's.
        files = {
            "foo.ts": "export class bar { Ctor() {} }\n",
            "foo/bar.ts": (
                "declare const Ctor: any;\nCtor.prototype.m = function () {};\n"
            ),
        }
        repo = _repo(tmp_path / "repo", files)
        real = GraphUpdater._read_js_ts_on_the_engine

        def edited_during(updater: GraphUpdater) -> None:
            _edited(repo, {"foo.ts": "export class bar {}\n"})
            try:
                real(updater)
            finally:
                _edited(repo, {"foo.ts": files["foo.ts"]})

        with ExitStack() as held_open:
            python = Synced(repo, tmp_path / "python", held_open, spec=L.PYTHON)
            rust = Synced(repo, tmp_path / "rust", held_open, spec=_SELECTION)
            assert written.last(rust.held) == ["foo.ts", "foo/bar.ts"]
            _edited(repo, {"foo/bar.ts": files["foo/bar.ts"] + "// edited\n"})
            python.reingest(["foo/bar.ts"], [])
            with monkeypatch.context() as racing:
                racing.setattr(GraphUpdater, "_read_js_ts_on_the_engine", edited_during)
                rust.reingest(["foo/bar.ts"], [])

            assert written.last(rust.held) == []
            _assert_same(python.graph, rust.graph, "graph")
            # What the engine leaves alone it reads as the re-ingest found it.
            rust.reingest(["foo/bar.ts"], [])
            assert written.last(rust.held) == ["foo/bar.ts"]
            _assert_same(python.graph, rust.graph, "graph")

    def test_a_file_the_engine_could_not_read_keeps_pass_2s_rows(
        self,
        tmp_path: Path,
        previewed: None,
        monkeypatch: pytest.MonkeyPatch,
        written: Written,
    ) -> None:
        # One the fold read no rows for, as it could not read or parse it:
        # pass 2's rows of it are all there are, and the others keep pass
        # 2's too, the engine's registry lacking its names.
        repo = _repo(tmp_path / "repo", _EDITED)
        python = _indexed(repo, tmp_path / "python", L.PYTHON)
        real = GraphUpdater._read_js_ts_on_the_engine

        def unread(updater: GraphUpdater) -> None:
            real(updater)
            # None on a run with the family on Python, as `--engine-mode
            # both` makes beside this one.
            parts = updater.js_ts_engine_index
            if parts is None:
                return
            rows = [rows for rows in parts.rows if rows.path != "b/three.ts"]
            updater.js_ts_engine_index = parts._replace(
                rows=rows, unreadable=("b/three.ts",)
            )

        monkeypatch.setattr(GraphUpdater, "_read_js_ts_on_the_engine", unread)
        rust = _indexed(repo, tmp_path / "rust", _SELECTION)

        assert written.last(rust) == []
        expected, found = python.ingestor, rust.ingestor
        assert isinstance(expected, _Recording)
        assert isinstance(found, _Recording)
        assert expected.stored() == found.stored()

    def test_the_engines_definitions_must_be_those_pass_2_wrote(
        self,
        tmp_path: Path,
        previewed: None,
        monkeypatch: pytest.MonkeyPatch,
        written: Written,
    ) -> None:
        # Where the engine names a file's definitions otherwise than pass 2
        # did, its registry is not pass 2's: every file keeps pass 2's
        # rows.
        repo = _repo(tmp_path / "repo", _EDITED)
        python = _indexed(repo, tmp_path / "python", L.PYTHON)
        real = js_ts_engine.engine_definitions

        def one_more(found: JsTsDefinitionRows) -> set[tuple[str, str]]:
            named = real(found)
            if found.path == "a/one.ts":
                named.add((cs.NodeLabel.METHOD, f"{_PROJECT}.a.one.One.moved"))
            return named

        monkeypatch.setattr(js_ts_engine, "engine_definitions", one_more)
        rust = _indexed(repo, tmp_path / "rust", _SELECTION)

        assert written.last(rust) == []
        expected, found = python.ingestor, rust.ingestor
        assert isinstance(expected, _Recording)
        assert isinstance(found, _Recording)
        assert expected.stored() == found.stored()

    def test_a_run_stopped_before_the_engines_rows_keeps_pythons_own(
        self, tmp_path: Path, previewed: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Stopped between pass 2 and stage 6, the run writes what its pass 2
        # held back, as with JS/TS on Python.
        def fail(_self: GraphUpdater) -> None:
            raise RuntimeError("stage failed")

        repo = _repo(tmp_path / "repo", _EDITED)
        monkeypatch.setattr(GraphUpdater, "_run_java_frontend", fail)
        parsers, queries = load_parsers()
        store = _Recording()
        updater = GraphUpdater(
            ingestor=store,
            repo_path=repo,
            parsers=parsers,
            queries=queries,
            project_name=_PROJECT,
            skip_embeddings=True,
            state_dir=tmp_path / "state",
            index_engine=parse_index_engine(_SELECTION),
        )
        with pytest.raises(RuntimeError, match="stage failed"):
            updater.run(force=True)

        names = {
            str(props.get(cs.KEY_QUALIFIED_NAME)) for props in store.nodes.values()
        }
        for name in ("a.one.One", "a.one.helper", "a.two.go", "b.three.Three"):
            assert f"{_PROJECT}.{name}" in names, name
        assert updater._js_ts_rows.held_by_file(["a/one.ts"]) == {
            "a/one.ts": frozenset()
        }

    def test_without_the_preview_python_writes_them(
        self, tmp_path: Path, no_engine_preview: None, written: Written
    ) -> None:
        repo = _repo(tmp_path / "repo", _EDITED)

        updater = _indexed(repo, tmp_path, _SELECTION)

        assert updater.js_ts_engine_index is None
        assert written.made == []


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


def _js_file_rows(sink: IngestorProtocol, name: str) -> None:
    """What pass 2 writes for a JS/TS file declaring a function `name` with
    one parameter, and a prototype link."""
    module = ("Module", cs.KEY_QUALIFIED_NAME, "m")
    function = ("Function", cs.KEY_QUALIFIED_NAME, f"m.{name}")
    parameter = ("Parameter", cs.KEY_QUALIFIED_NAME, f"m.{name}.0")
    sink.ensure_node_batch(module[0], {cs.KEY_QUALIFIED_NAME: "m"})
    sink.ensure_node_batch(function[0], {cs.KEY_QUALIFIED_NAME: function[2]})
    sink.ensure_relationship_batch(module, cs.RelationshipType.DEFINES, function)
    sink.ensure_node_batch(parameter[0], {cs.KEY_QUALIFIED_NAME: parameter[2]})
    sink.ensure_relationship_batch(
        function, cs.RelationshipType.HAS_PARAMETER, parameter
    )
    sink.ensure_relationship_batch(
        function, cs.RelationshipType.INHERITS, ("Function", "qualified_name", "m.P")
    )


def _found(path: str, digest: str, names: Sequence[str]) -> JsTsDefinitionRows:
    module = GoDefinitionRow(cs.NodeLabel.MODULE, "m", {cs.KEY_QUALIFIED_NAME: "m"})
    return JsTsDefinitionRows(
        path,
        [
            module,
            *(
                GoDefinitionRow(
                    cs.NodeLabel.FUNCTION, name, {cs.KEY_QUALIFIED_NAME: name}
                )
                for name in names
            ),
        ],
        [],
        [],
        digest,
    )


class TestTheGate:
    def test_once_the_engines_rows_are_written_the_rest_follows(self) -> None:
        inner = _Calls()
        gate = js_ts_engine.JsTsRowsGate(inner, ALL_ENABLED)
        with gate.holding(path="f.ts"):
            _js_file_rows(gate, "F")
        gate.ensure_node_batch("File", {cs.KEY_QUALIFIED_NAME: "f.ts"})
        assert inner.rows == [("File", "f.ts")]

        gate.release(files={"f.ts"})

        # The parameter stays Python's, and so does the prototype link.
        assert inner.rows[1:] == [
            ("Parameter", "m.F.0"),
            ("HAS_PARAMETER", "m.F.0"),
            ("INHERITS", "m.P"),
        ]

    def test_a_file_the_engine_wrote_no_rows_for_keeps_pythons_own(self) -> None:
        inner = _Calls()
        gate = js_ts_engine.JsTsRowsGate(inner, ALL_ENABLED)
        with gate.holding(path="f.ts"):
            _js_file_rows(gate, "F")
        with gate.holding(path="g.ts"):
            _js_file_rows(gate, "G")

        gate.release(files={"f.ts"})

        assert [row for row in inner.rows if row[1].startswith("m.G")] == [
            ("Function", "m.G"),
            ("DEFINES", "m.G"),
            ("Parameter", "m.G.0"),
            ("HAS_PARAMETER", "m.G.0"),
        ]
        assert ("INHERITS", "m.P") in inner.rows
        assert inner.positional == []

    def test_what_is_held_is_named_by_file(self) -> None:
        gate = js_ts_engine.JsTsRowsGate(_Calls(), ALL_ENABLED)
        with gate.holding(path="f.ts"):
            _js_file_rows(gate, "F")
        with gate.holding(path="g.ts"):
            _js_file_rows(gate, "G")

        assert gate.held_by_file(["f.ts", "h.ts"]) == {
            "f.ts": frozenset({("Module", "m"), ("Function", "m.F")}),
            "h.ts": frozenset(),
        }

    def test_the_go_gate_it_wraps_lets_its_rows_through(self) -> None:
        # Nested as the run nests them: a JS/TS file's rows wait in the
        # JS/TS gate alone, and reach the store through the Go gate.
        inner = _Calls()
        go_gate = js_ts_engine.GoRowsGate(inner, ALL_ENABLED)
        gate = js_ts_engine.JsTsRowsGate(go_gate, ALL_ENABLED)
        with gate.holding(path="f.ts"), go_gate.holding(False):
            _js_file_rows(gate, "F")
        go_gate.release()
        assert inner.rows == []

        gate.release()

        assert [kind for kind, _ in inner.rows] == [
            "Module",
            "Function",
            "DEFINES",
            "Parameter",
            "HAS_PARAMETER",
            "INHERITS",
        ]

    def test_a_file_keeps_pass_2s_rows_unless_the_engine_read_it_alike(
        self,
    ) -> None:
        found = [
            _found("same.ts", "a", ["m.F"]),
            _found("edited.ts", "b", ["m.F"]),
            _found("renamed.ts", "c", ["m.F@2"]),
            _found("unparsed.ts", "d", ["m.F"]),
        ]
        parsed = {
            "same.ts": "a",
            "edited.ts": "x",
            "renamed.ts": "c",
            "unparsed.ts": None,
            "unread.ts": "e",
        }
        held = dict.fromkeys(parsed, {("Module", "m"), ("Function", "m.F")})

        assert js_ts_engine.kept_files(found, parsed, held) == {
            "edited.ts",
            "renamed.ts",
            "unparsed.ts",
            "unread.ts",
        }

    def test_the_rows_are_written_nodes_first_as_pass_2_passes_them(self) -> None:
        inner = _Calls()
        module = (cs.NodeLabel.MODULE, cs.KEY_QUALIFIED_NAME, "m")
        child = (cs.NodeLabel.FUNCTION, cs.KEY_QUALIFIED_NAME, "m.C")
        found = JsTsDefinitionRows(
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
        held: list[frozenset[tuple[str, str]]] = []
        store = _Recording()

        written = js_ts_engine.write_definition_rows(
            [found],
            {"f.js": GoFileProps({cs.KEY_PATH: "f.js"}, {cs.KEY_NAME: "f.js"})},
            store,
            then=held.append,
        )
        js_ts_engine.write_definition_rows([found], {}, inner)

        assert written == {(cs.NodeLabel.FUNCTION, "m.C")}
        assert held == [{(cs.NodeLabel.FUNCTION, "m.C")}]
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

    def test_what_the_gate_replaces_is_what_the_engine_writes(self) -> None:
        # Its Module and definitions under the labels the fold registers,
        # and the edges its rows hold.
        assert cs.JS_TS_ENGINE_DEFINITION_LABELS == {
            cs.NodeLabel.MODULE,
            cs.NodeLabel.FUNCTION,
            cs.NodeLabel.METHOD,
            cs.NodeLabel.CLASS,
            cs.NodeLabel.INTERFACE,
            cs.NodeLabel.ENUM,
            cs.NodeLabel.TYPE,
        }
        assert cs.JS_TS_ENGINE_DEFINITION_RELATIONSHIPS == {
            cs.RelationshipType.CONTAINS_MODULE,
            cs.RelationshipType.DEFINES,
            cs.RelationshipType.DEFINES_METHOD,
            cs.RelationshipType.CALLS,
        }
