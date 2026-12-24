"""Go's definition rows written from the Rust engine in place of Python's.

docs/reports/PHASE3_GO.md, section 3, "The rows": with Go on the engine, a
run writes each Go file it re-parses as the engine reads it: its Module, its
definitions and what contains each of them, CONTAINS_MODULE, DEFINES and
DEFINES_METHOD (`go_engine.go_definition_rows`), the receiver methods' and
those of what a function declares inside it included. Python's pass 2 reads
no Go file then; where it does, beside a `[[string_calls]]` dispatcher, the
run's sink holds back what it writes for a Go file until the engine's rows
are written, then lets through all but what those replace
(`go_engine.GoRowsGate`). These tests hold the
engine's containment rows to the edges Python writes into Go's nodes, on
corners of what contains what, every Go corner and snippet the tests write
and generated declarations; check that Python's pass 2, its receiver methods
and its deferred links reach the store with none of Go's definition rows,
fresh, on a sync and on a re-ingest, which ask the engine only for the files
they re-parse, while the graph is the all-Python one, with the parameter,
field and constant groups on too; that a run stopped before the engine's
rows keeps Python's own; and that the rows carry the graph's names.
"""

from __future__ import annotations

import json
import random
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import ExitStack
from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag import engine_frame, go_engine, graph_updater
from codebase_rag.canonical_graph import canonical
from codebase_rag.capture import ALL_ENABLED, CaptureSelection, resolve_capture
from codebase_rag.config import settings
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.index_engine import parse_index_engine
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.definition_processor import DefinitionProcessor
from codebase_rag.parsers.string_call import CONFIG_FILENAME as STRING_CALL_CONFIG
from codebase_rag.services import IngestorProtocol
from codebase_rag.services.graph_service import MemgraphIngestor
from codebase_rag.tests.go_engine_corpus import generated_definition_sources
from codebase_rag.tests.test_engine_go import _go_snippets
from codebase_rag.tests.test_go_engine_definition_props import PROPS_CORNERS
from codebase_rag.tests.test_go_engine_incremental import (
    Synced,
    _assert_engines_agree,
    _assert_same,
)
from codebase_rag.tests.test_go_engine_index import CORNERS, _embedded_graph, _write
from codebase_rag.types_defs import (
    GoCallParts,
    GoDefinitionLink,
    GoDefinitionRow,
    GoDefinitionRows,
    GoFileProps,
    PropertyDict,
    PropertyValue,
)
from evals.cgr_graph import _StatefulIngestor

L = cs.SupportedLanguage
_PROJECT = "demo"
_SHOWN = 20
_SEED = 4073
_GENERATED = 400
_LABELS = cs.GO_ENGINE_DEFINITION_LABELS
_RELATIONSHIPS = cs.GO_ENGINE_DEFINITION_RELATIONSHIPS
# An edge as `(start label, start key's value, rel_type, end label, end
# key's value)`.
type Edge = tuple[str, PropertyValue, str, str, PropertyValue]

# The corners of what contains what, each a repository of its own.
ROWS_CORNERS: dict[str, dict[str, str]] = {
    # A module under the Project, a Folder, a deeper Folder and a Package
    # another language's marker makes.
    "containers": {
        "root.go": "package m\n\nfunc Root() {}\n",
        "dir/plain.go": "package dir\n\nfunc InFolder() {}\n",
        "dir/deeper/deep.go": "package deeper\n",
        "pkg/__init__.py": "",
        "pkg/inpkg.go": "package pkg\n\nfunc InPackage() {}\n",
    },
    # A root that is a package holds the modules at its top.
    "root_package": {
        "__init__.py": "",
        "root.go": "package m\n\nfunc Root() {}\n",
        "sub/__init__.py": "",
        "sub/s.go": "package sub\n",
    },
    # Types declared in functions, closures and methods: in the second of
    # two functions `F`, which Python finds by the first's name; in a method
    # of a type a sibling file declares, of none, and of a type two builds
    # declare.
    "declared_inside": {
        "d/d.go": (
            "package d\n\ntype T struct{}\n\n"
            "func F() {\n\ttype L struct{}\n"
            "\tfunc() {\n\t\ttype InClosure int\n\t}()\n}\n\n"
            "func F() {\n\ttype Second struct{}\n}\n\n"
            "func (t *T) M() {\n\ttype InMethod interface{ N() }\n}\n\n"
            "func (Missing) Orphan() {\n\ttype InOrphan int\n}\n\n"
            "func (s Sib) Uses() {\n\ttype InSibling int\n}\n"
        ),
        "d/sib.go": "package d\n\ntype Sib struct{}\n",
        "d/m_linux.go": "package d\n\nfunc (T) P() {\n\ttype X int\n}\n",
        "d/m_windows.go": "package d\n\nfunc (T) P() {\n\ttype Y int\n}\n",
    },
    # A receiver whose type no Go file declares, named like a C# class of
    # `namespace Util` in `Core.cs`: Python's one registry hangs the method
    # off that class.
    "receiver_under_a_csharp_class": {
        "Core.cs": "namespace Util {\n    public class T {}\n}\n",
        "Core/Util.go": "package util\n\nfunc (T) M() {}\n",
    },
    # An interface declared in a function, with its method specs.
    "interface_inside": {
        "i/i.go": (
            "package i\n\nfunc F() {\n\ttype Local interface {\n\t\tA()\n"
            "\t\tB(int) error\n\t}\n}\n"
        ),
    },
}

# A package a sync edits, beside one it leaves alone.
_EDITED = {
    "p/t.go": "package p\n\ntype T struct{ n int }\n\nfunc New() *T { return &T{} }\n",
    "p/m.go": (
        "package p\n\nfunc (t *T) M(k int) int {\n\ttype Local struct{ k int }\n"
        "\treturn Local{k}.k + t.n\n}\n"
    ),
    "p/i.go": "package p\n\ntype I interface {\n\tM(int) int\n}\n",
    "q/q.go": "package q\n\ntype Q struct{ v string }\n\nfunc (Q) Run(a, b int) {}\n",
}
_EDIT = {
    "p/m.go": (
        "package p\n\nfunc (t *T) M(k int) int {\n\ttype Other struct{ k int }\n"
        "\treturn Other{k}.k + t.n\n}\n\nfunc (t T) Added() {}\n"
    ),
}
# An edit between the run's read and the engine's; what of the run's source
# the graph keeps until the next sync where pass 2 reads Go too: a file's own
# definitions, and the type a sibling's methods hang off; and what of the
# edited source the engine's read writes where pass 2 reads none.
_RACES: dict[str, tuple[dict[str, str], str, str]] = {
    "own_definitions": (_EDIT, "demo.p.m.Local", "demo.p.m.Other"),
    "a_receivers_type": (
        {
            "p/t.go": "package p\n\ntype U struct{ n int }\n\nfunc New() *U { return &U{} }\n"
        },
        "demo.p.t.T",
        "demo.p.t.U",
    ),
}
# A `[[string_calls]]` dispatcher: Python's call pass walks Go then, and pass
# 2 reads Go's files beside the engine.
_STRING_CALLS = {
    STRING_CALL_CONFIG: '[[string_calls]]\ncallee = "callProc"\narg_index = 0\n'
}
_REINGESTED = {
    "p/t.go": (
        "package p\n\ntype T struct{ n int }\n\n// New makes one.\n"
        "func New() *T { return &T{} }\n"
    ),
}


@pytest.fixture(autouse=True)
def _without_the_type_checker(monkeypatch: pytest.MonkeyPatch) -> None:
    # The rows come from pass 2 and stage 6; the helper changes none.
    monkeypatch.setattr(settings, "GO_FRONTEND", cs.GoFrontend.TREESITTER)


class Written:
    """The rows each run wrote from the engine, by the sink it wrote them
    through: `--engine-mode both` indexes a repository twice more, with
    runs of its own."""

    def __init__(self) -> None:
        self.made: list[tuple[IngestorProtocol, Sequence[GoDefinitionRows]]] = []

    def of(self, updater: GraphUpdater) -> list[GoDefinitionRows]:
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
    real = go_engine.write_definition_rows

    def recorded(
        found: Sequence[GoDefinitionRows],
        file_props: Mapping[str, GoFileProps],
        sink: IngestorProtocol,
        then: Callable[[frozenset[tuple[str, str]], frozenset[str]], None]
        | None = None,
    ) -> frozenset[tuple[str, str]]:
        made.made.append((sink, found))
        return real(found, file_props, sink, then)

    monkeypatch.setattr(go_engine, "write_definition_rows", recorded)
    return made


def _indexed(repo: Path, scratch: Path, spec: str) -> GraphUpdater:
    parsers, queries = load_parsers()
    if L.GO not in parsers:
        pytest.skip("go parser not available")
    updater = GraphUpdater(
        ingestor=_StatefulIngestor(),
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


def _containment(store: IngestorProtocol) -> set[Edge]:
    """The CONTAINS_MODULE, DEFINES and DEFINES_METHOD edges into a Go
    file's Module or definitions that `store` holds."""
    assert isinstance(store, _StatefulIngestor)
    go_nodes = {
        node
        for node, props in store.nodes.items()
        if node[0] in _LABELS and str(props.get(cs.KEY_PATH, "")).endswith(cs.EXT_GO)
    }
    return {
        edge
        for edge in store.edges
        if edge[2] in _RELATIONSHIPS and (edge[3], edge[4]) in go_nodes
    }


def _engine_edges(found: Iterable[GoDefinitionRows]) -> list[Edge]:
    # The containment rows alone: with the `parameters` and `fields` groups
    # on, the engine's rows also declare each member (HAS_PARAMETER,
    # HAS_FIELD), which `test_go_engine_definition_facts.py` compares.
    return [
        (link.start[0], link.start[2], link.rel_type, link.end[0], link.end[2])
        for file in found
        for link in file.relationships
        if link.rel_type in _RELATIONSHIPS
    ]


def _assert_rows_are_pythons(repo: Path, scratch: Path, written: Written) -> int:
    python = _containment(_indexed(repo, scratch / "python", L.PYTHON).ingestor)
    rust = _engine_edges(written.of(_indexed(repo, scratch / "rust", f"{L.GO}=rust")))
    differences = [f"-{edge}" for edge in sorted(python - set(rust), key=repr)]
    differences += [f"+{edge}" for edge in sorted(set(rust) - python, key=repr)]
    assert not differences, (
        f"{len(differences)} differences, - Python's, + the engine's:\n"
        + "\n".join(differences[:_SHOWN])
    )
    # Each edge once: the store keeps one of each, and a second is a row
    # Python never wrote.
    assert len(rust) == len(set(rust))
    return len(rust)


def _repo(root: Path, files: Mapping[str, str | bytes]) -> Path:
    repo = _write(
        root, {rel: text for rel, text in files.items() if isinstance(text, str)}
    )
    for rel, data in files.items():
        if isinstance(data, bytes):
            path = repo / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
    return repo


class TestTheEnginesRowsArePythons:
    @pytest.mark.parametrize("corner", sorted(ROWS_CORNERS))
    def test_on_each_corner_of_what_contains_what(
        self, corner: str, tmp_path: Path, written: Written
    ) -> None:
        repo = _repo(tmp_path / "repo", ROWS_CORNERS[corner])

        assert _assert_rows_are_pythons(repo, tmp_path, written) >= 2

    @pytest.mark.parametrize("corner", sorted(CORNERS))
    def test_on_each_corner_of_pass_2(
        self, corner: str, tmp_path: Path, written: Written
    ) -> None:
        repo = _repo(tmp_path / "repo", CORNERS[corner])

        assert _assert_rows_are_pythons(repo, tmp_path, written) >= 1

    def test_on_every_go_snippet_and_generated_declarations(
        self, tmp_path: Path, written: Written
    ) -> None:
        files: dict[str, str | bytes] = {
            f"s{index:04d}/s.go": source for index, source in enumerate(_go_snippets())
        }
        rng = random.Random(_SEED)  # noqa: S311 - a reproducible corpus, not a secret
        files.update(
            (f"g{index:04d}/g.go", source)
            for index, source in enumerate(
                generated_definition_sources(rng, _GENERATED)
            )
        )
        files.update(
            (f"p_{corner}/{rel}", text)
            for corner, corner_files in PROPS_CORNERS.items()
            for rel, text in corner_files.items()
        )
        repo = _repo(tmp_path / "repo", files)

        # The corpus must not shrink unnoticed.
        assert _assert_rows_are_pythons(repo, tmp_path, written) > 4000


class Recorded:
    """The Go definition rows each store received while Python's pass 2, a
    re-ingest's re-parse, the receiver methods or the deferred links ran, by
    the store."""

    def __init__(self) -> None:
        self.depth = 0
        self.rows: list[tuple[MemgraphIngestor, str]] = []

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


@pytest.fixture
def recorded(monkeypatch: pytest.MonkeyPatch) -> Recorded:
    made = Recorded()
    for owner, name in (
        (GraphUpdater, "_process_files"),
        (GraphUpdater, "_reingest_reparse"),
        (DefinitionProcessor, "resolve_deferred_go_methods"),
        (DefinitionProcessor, "resolve_deferred_parent_links"),
    ):
        monkeypatch.setattr(owner, name, _in_python_passes(made, getattr(owner, name)))
    real_node = MemgraphIngestor.ensure_node_batch
    real_relationship = MemgraphIngestor.ensure_relationship_batch

    def node(
        self: MemgraphIngestor, label: str, properties: dict[str, PropertyValue]
    ) -> None:
        if made.depth and label in _LABELS:
            made.rows.append((self, label))
        real_node(self, label, properties)

    def relationship(
        self: MemgraphIngestor,
        from_spec: tuple[str, str, PropertyValue],
        rel_type: str,
        to_spec: tuple[str, str, PropertyValue],
        properties: PropertyDict | None = None,
    ) -> None:
        if made.depth and rel_type in _RELATIONSHIPS:
            made.rows.append((self, rel_type))
        real_relationship(self, from_spec, rel_type, to_spec, properties)

    monkeypatch.setattr(MemgraphIngestor, "ensure_node_batch", node)
    monkeypatch.setattr(MemgraphIngestor, "ensure_relationship_batch", relationship)
    return made


def _edited(repo: Path, files: Mapping[str, str]) -> None:
    for rel, text in files.items():
        (repo / rel).write_text(text, encoding=cs.ENCODING_UTF8)


class _Stopped(BaseException):
    """A stop no per-file handler takes, as Ctrl+C's KeyboardInterrupt."""


class TestTheRunWritesTheEnginesRows:
    def test_pythons_passes_reach_the_store_with_none_of_gos_rows(
        self, tmp_path: Path, recorded: Recorded
    ) -> None:
        repo = _repo(tmp_path / "repo", {**_EDITED, **ROWS_CORNERS["declared_inside"]})
        with ExitStack() as held_open:
            python = Synced(repo, tmp_path / "python", L.PYTHON, held_open)
            rust = Synced(repo, tmp_path / "rust", f"{L.GO}=rust", held_open)

            # The probe sees them where Python writes them.
            assert set(recorded.of(python.held)) == {*_LABELS, *_RELATIONSHIPS}
            assert recorded.of(rust.held) == []
            _assert_engines_agree(python, rust, fresh=True)

    def test_a_sync_and_a_re_ingest_write_the_rows_of_what_they_re_parse(
        self, tmp_path: Path, recorded: Recorded, written: Written
    ) -> None:
        repo = _repo(tmp_path / "repo", _EDITED)
        with ExitStack() as held_open:
            python = Synced(repo, tmp_path / "python", L.PYTHON, held_open)
            rust = Synced(repo, tmp_path / "rust", f"{L.GO}=rust", held_open)
            assert written.last(rust.held) == ["p/i.go", "p/m.go", "p/t.go", "q/q.go"]

            _edited(repo, _EDIT)
            for synced in (python, rust):
                synced.run()
            # The edited file's package, by the same-folder rule; not q/q.go.
            assert written.last(rust.held) == ["p/i.go", "p/m.go", "p/t.go"]
            _assert_engines_agree(python, rust)

            _edited(repo, _REINGESTED)
            for synced in (python, rust):
                synced.reingest(["p/t.go"], [])
            assert "p/t.go" in written.last(rust.held)
            assert "q/q.go" not in written.last(rust.held)
            _assert_same(python.graph, rust.graph, "graph")

            assert recorded.of(rust.held) == []

    def test_with_parameters_fields_and_constants_on_their_rows_follow(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recorded: Recorded
    ) -> None:
        # Python's pass 2 writes them, held until the engine's nodes they
        # hang off are written.
        captured = resolve_capture(["+parameters", "+fields", "+constants"])

        def with_groups() -> CaptureSelection:
            return captured

        repo = _repo(
            tmp_path / "repo",
            {**_EDITED, "c/c.go": "package c\n\nconst Limit = 3\n\nvar Count int\n"},
        )
        monkeypatch.setattr(graph_updater, "default_capture", with_groups)
        with ExitStack() as held_open:
            python = Synced(repo, tmp_path / "python", L.PYTHON, held_open)
            rust = Synced(repo, tmp_path / "rust", f"{L.GO}=rust", held_open)

            assert recorded.of(rust.held) == []
            _assert_engines_agree(python, rust, fresh=True)
        assert any("HAS_PARAMETER" in line and "p.t.T.M" in line for line in rust.graph)
        assert any("HAS_FIELD" in line and "p.t.T" in line for line in rust.graph)

    @pytest.mark.parametrize(
        "string_calls", [False, True], ids=["engine", "string_calls"]
    )
    def test_pass_2_reads_no_go_file_where_the_engines_facts_are_the_runs(
        self, string_calls: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The engine reads the run's Go files ahead of pass 2, fresh, on a
        # sync and on a re-ingest: pass 2 parses none, and stage 6 places no
        # receiver method. Where Python's call pass walks Go, pass 2 still
        # reads them beside the engine.
        parsed: list[tuple[DefinitionProcessor, cs.SupportedLanguage]] = []
        placed: list[DefinitionProcessor] = []
        real_parse = DefinitionProcessor.process_file
        real_place = DefinitionProcessor.resolve_deferred_go_methods

        def parsing(
            self: DefinitionProcessor,
            file_path: Path,
            language: cs.SupportedLanguage,
            *args: object,
            **kwargs: object,
        ) -> object:
            parsed.append((self, language))
            return real_parse(self, file_path, language, *args, **kwargs)

        def placing(self: DefinitionProcessor) -> int:
            placed.append(self)
            return real_place(self)

        monkeypatch.setattr(DefinitionProcessor, "process_file", parsing)
        monkeypatch.setattr(DefinitionProcessor, "resolve_deferred_go_methods", placing)
        extra = _STRING_CALLS if string_calls else {}
        repo = _repo(
            tmp_path / "repo", {**_EDITED, "app.py": "def go():\n    pass\n", **extra}
        )
        with ExitStack() as held_open:
            rust = Synced(repo, tmp_path / "rust", f"{L.GO}=rust", held_open)
            _edited(repo, _EDIT)
            rust.run()
            _edited(repo, _REINGESTED)
            rust.reingest(["p/t.go"], [])
            assert rust.held is not None
            processor = rust.held.factory.definition_processor
            python = Synced(repo, tmp_path / "python", L.PYTHON, held_open)
            _assert_same(python.graph, rust.graph, "graph")

        languages = {language for by, language in parsed if by is processor}
        assert L.PYTHON in languages
        assert (L.GO in languages) is string_calls
        assert (processor in placed) is string_calls

    @pytest.mark.parametrize("race", sorted(_RACES))
    def test_a_file_edited_between_the_two_reads_keeps_pass_2s_rows_until_read_again(
        self,
        race: str,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        written: Written,
    ) -> None:
        # Where Python's call pass walks Go, pass 2 parsed the file before
        # the edit and the engine read it after: its rows would describe
        # another source than what else pass 2 wrote of it, and, a receiver's
        # type renamed, other files' methods would hang off another name.
        # Every Go file keeps pass 2's rows, and the next sync reads them
        # again.
        edit, kept, _read = _RACES[race]
        repo = _repo(tmp_path / "repo", {**_EDITED, **_STRING_CALLS})
        real = GraphUpdater._hand_back_go_index

        def edited_first(updater: GraphUpdater) -> None:
            _edited(repo, edit)
            real(updater)

        with ExitStack() as held_open:
            with monkeypatch.context() as racing:
                racing.setattr(GraphUpdater, "_hand_back_go_index", edited_first)
                rust = Synced(repo, tmp_path / "rust", f"{L.GO}=rust", held_open)
            assert written.of(rust.held) == []
            assert any(f'"{kept}"' in line for line in rust.graph), kept
            # The one method p/m.go declares, under pass 2's name alone.
            methods = [
                line
                for line in rust.graph
                if line.startswith(f"N\t{cs.NodeLabel.METHOD}\t")
                and '"path":"p/m.go"' in line
            ]
            assert len(methods) == 1, methods

            rust.run()

            # Every file the run re-parsed, as it marked each to be read
            # again.
            assert written.last(rust.held) == ["p/i.go", "p/m.go", "p/t.go", "q/q.go"]
            python = Synced(repo, tmp_path / "python", L.PYTHON, held_open)
            _assert_same(python.graph, rust.graph, "graph")

    @pytest.mark.parametrize("race", sorted(_RACES))
    def test_a_file_edited_before_the_engines_read_is_read_again(
        self,
        race: str,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        written: Written,
    ) -> None:
        # Pass 2 reads no Go file: the engine's read, after the run's own
        # read hashed the files, is the one Go's rows, index and calls come
        # from. A file edited in between has the rows of what the engine
        # read, a renamed receiver's type included, and the next sync reads
        # every file the run re-parsed again.
        edit, kept, read = _RACES[race]
        repo = _repo(tmp_path / "repo", _EDITED)
        real = GraphUpdater._read_go_ahead

        def edited_first(
            updater: GraphUpdater,
            walked: Sequence[tuple[Path, str]],
            reparsed: Iterable[str],
            committed: Mapping[str, str],
        ) -> None:
            _edited(repo, edit)
            real(updater, walked, set(reparsed), committed)

        with ExitStack() as held_open:
            with monkeypatch.context() as racing:
                racing.setattr(GraphUpdater, "_read_go_ahead", edited_first)
                rust = Synced(repo, tmp_path / "rust", f"{L.GO}=rust", held_open)
            assert written.last(rust.held) == ["p/i.go", "p/m.go", "p/t.go", "q/q.go"]
            assert any(f'"{read}"' in line for line in rust.graph), read
            assert not any(f'"{kept}"' in line for line in rust.graph), kept

            rust.run()

            # Every file the run re-parsed, as it marked each to be read
            # again.
            assert written.last(rust.held) == ["p/i.go", "p/m.go", "p/t.go", "q/q.go"]
            python = Synced(repo, tmp_path / "python", L.PYTHON, held_open)
            _assert_same(python.graph, rust.graph, "graph")

    def test_a_name_an_edit_before_the_engines_read_gives_reaches_its_waiting_caller(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The run plans from its own read of p/p.go, which defines no
        # `Helper`, so the caller waiting on that name in q/q.go, which holds
        # no edge into p with IMPORTS off, is not planned. The engine reads
        # the file after an edit gives it `Helper`: read apart from what the
        # run hashed, its package is left alone, so no row writes `Helper`
        # ahead of the plan that would offer it to its caller. The next sync
        # re-parses p/p.go, finds the new name, and binds the call as a fresh
        # index does.
        without_imports = resolve_capture(["-imports"])
        monkeypatch.setattr(graph_updater, "default_capture", lambda: without_imports)
        gained = "package p\n\n// touched\nfunc Old() {}\n\nfunc Helper() {}\n"
        repo = _repo(
            tmp_path / "repo",
            {
                "p/p.go": "package p\n\nfunc Old() {}\n",
                "q/q.go": (
                    'package q\n\nimport "example.com/m/p"\n\n'
                    "func Use() { p.Helper() }\n"
                ),
            },
        )
        real = GraphUpdater._read_go_ahead

        def gained_first(
            updater: GraphUpdater,
            walked: Sequence[tuple[Path, str]],
            reparsed: Iterable[str],
            committed: Mapping[str, str],
        ) -> None:
            _edited(repo, {"p/p.go": gained})
            real(updater, walked, set(reparsed), committed)

        with ExitStack() as held_open:
            rust = Synced(repo, tmp_path / "rust", f"{L.GO}=rust", held_open)
            _edited(repo, {"p/p.go": "package p\n\n// touched\nfunc Old() {}\n"})
            with monkeypatch.context() as racing:
                racing.setattr(GraphUpdater, "_read_go_ahead", gained_first)
                rust.run()
            hashes = json.loads(
                (tmp_path / "rust" / "state" / cs.HASH_CACHE_FILENAME).read_text(
                    encoding=cs.ENCODING_UTF8
                )
            )
            assert hashes["p/p.go"] == cs.HASH_CACHE_UNREADABLE
            assert not any(f"{_PROJECT}.p.p.Helper" in line for line in rust.graph)

            rust.run()

            python = Synced(repo, tmp_path / "python", L.PYTHON, held_open)
            _assert_same(python.graph, rust.graph, "graph")
        assert any(
            "CALLS" in line and f"{_PROJECT}.p.p.Helper" in line for line in rust.graph
        )

    def test_an_unchanged_caller_keeps_its_edge_into_a_package_read_apart(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # q/q.go's `Use` takes a `p.Helper`, an ACCEPTS edge that makes it no
        # dependent of p/p.go, nor does an import with IMPORTS off, so the
        # sync leaves it unparsed. `Helper` is gone when the engine reads
        # p/p.go and back after: read apart from what the run hashed, the
        # package is left alone, so `Helper` and the edge into it stay, which
        # no later sync would find q/q.go to rebuild. The next sync leaves
        # what a fresh index does.
        without_imports = resolve_capture(["-imports"])
        monkeypatch.setattr(graph_updater, "default_capture", lambda: without_imports)
        touched = "package p\n\n// touched\ntype Helper struct{}\n\nfunc Old() {}\n"
        repo = _repo(
            tmp_path / "repo",
            {
                "p/p.go": "package p\n\ntype Helper struct{}\n\nfunc Old() {}\n",
                "q/q.go": (
                    'package q\n\nimport "example.com/m/p"\n\nfunc Use(h p.Helper) {}\n'
                ),
            },
        )
        real = GraphUpdater._read_go_ahead
        own_state = tmp_path / "rust" / "state"

        def gone_meanwhile(
            updater: GraphUpdater,
            walked: Sequence[tuple[Path, str]],
            reparsed: Iterable[str],
            committed: Mapping[str, str],
        ) -> None:
            # Only this test's own run: `--engine-mode both` syncs its scratch
            # graphs too, which read what is there.
            if updater._state_dir != own_state:
                real(updater, walked, set(reparsed), committed)
                return
            _edited(repo, {"p/p.go": "package p\n\n// touched\nfunc Old() {}\n"})
            try:
                real(updater, walked, set(reparsed), committed)
            finally:
                _edited(repo, {"p/p.go": touched})

        with ExitStack() as held_open:
            rust = Synced(repo, tmp_path / "rust", f"{L.GO}=rust", held_open)
            _edited(repo, {"p/p.go": touched})
            with monkeypatch.context() as racing:
                racing.setattr(GraphUpdater, "_read_go_ahead", gone_meanwhile)
                rust.run()
            hashes = json.loads(
                (tmp_path / "rust" / "state" / cs.HASH_CACHE_FILENAME).read_text(
                    encoding=cs.ENCODING_UTF8
                )
            )
            assert hashes["p/p.go"] == cs.HASH_CACHE_UNREADABLE
            assert any(
                "ACCEPTS" in line and f"{_PROJECT}.p.p.Helper" in line
                for line in rust.graph
            )

            rust.run()

            python = Synced(repo, tmp_path / "python", L.PYTHON, held_open)
            _assert_same(python.graph, rust.graph, "graph")
        assert any(
            "ACCEPTS" in line and f"{_PROJECT}.p.p.Helper" in line
            for line in rust.graph
        )

    def test_a_file_the_run_leaves_alone_edited_before_the_engines_read_is_read_again(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The engine reads every Go file for its index, those the run leaves
        # alone too. p/u.go loses `Helper` while the engine reads it and has
        # it back after, so q/q.go, which the run re-parses, resolves its
        # call against a file the graph does not hold: the run marks p/u.go
        # and what it re-parsed, and the next sync binds the call as a fresh
        # index does.
        helper = "package p\n\nfunc Helper() {}\n"
        caller = 'package q\n\nimport "example.com/m/p"\n\nfunc Use() { p.Helper() }\n'
        repo = _repo(tmp_path / "repo", {"p/u.go": helper, "q/q.go": caller})
        real = GraphUpdater._read_go_ahead
        own_state = tmp_path / "rust" / "state"

        def gone_meanwhile(
            updater: GraphUpdater,
            walked: Sequence[tuple[Path, str]],
            reparsed: Iterable[str],
            committed: Mapping[str, str],
        ) -> None:
            # Only this test's own run: `--engine-mode both` syncs its
            # scratch graphs too, which read what is there.
            if updater._state_dir != own_state:
                real(updater, walked, set(reparsed), committed)
                return
            _edited(repo, {"p/u.go": "package p\n\nfunc Other() {}\n"})
            try:
                real(updater, walked, set(reparsed), committed)
            finally:
                _edited(repo, {"p/u.go": helper})

        with ExitStack() as held_open:
            rust = Synced(repo, tmp_path / "rust", f"{L.GO}=rust", held_open)
            _edited(repo, {"q/q.go": caller.replace("func Use", "// q\nfunc Use")})
            with monkeypatch.context() as racing:
                racing.setattr(GraphUpdater, "_read_go_ahead", gone_meanwhile)
                rust.run()
            hashes = json.loads(
                (own_state / cs.HASH_CACHE_FILENAME).read_text(
                    encoding=cs.ENCODING_UTF8
                )
            )
            assert hashes["p/u.go"] == cs.HASH_CACHE_UNREADABLE
            assert hashes["q/q.go"] == cs.HASH_CACHE_UNREADABLE

            rust.run()

            python = Synced(repo, tmp_path / "python", L.PYTHON, held_open)
            _assert_same(python.graph, rust.graph, "graph")
        assert any(
            "CALLS" in line and f"{_PROJECT}.p.u.Helper" in line for line in rust.graph
        )

    def test_calls_walked_in_bytes_the_index_was_not_read_from_are_not_written(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Stage 7 reads q/q.go again, while an edit makes `Use` call `Other`
        # instead of `Helper`, put back before the next sync. The calls of
        # bytes other than the index's are not the graph's: the run writes
        # none of the file's, marks it, and the next sync writes the calls a
        # fresh index does.
        caller = 'package q\n\nimport "example.com/m/p"\n\nfunc Use() { p.Helper() }\n'
        repo = _repo(
            tmp_path / "repo",
            {
                "p/p.go": "package p\n\nfunc Helper() {}\n\nfunc Other() {}\n",
                "q/q.go": caller,
            },
        )
        own_state = tmp_path / "rust" / "state"
        real_stage = GraphUpdater._run_go_calls_on_the_engine
        real_calls = go_engine.go_calls
        racing_now: list[bool] = []

        def own_stage(updater: GraphUpdater, paths: list[Path]) -> None:
            racing_now[:] = [updater._state_dir == own_state]
            try:
                real_stage(updater, paths)
            finally:
                racing_now[:] = []

        def edited_meanwhile(
            held: engine_frame.GoIndexHandle,
            paths: Sequence[str],
            facts: go_engine.GoCallFacts,
            io: bool = False,
        ) -> GoCallParts:
            if not any(racing_now):
                return real_calls(held, paths, facts, io=io)
            _edited(repo, {"q/q.go": caller.replace("p.Helper()", "p.Other()")})
            try:
                return real_calls(held, paths, facts, io=io)
            finally:
                _edited(repo, {"q/q.go": caller})

        with ExitStack() as held_open:
            rust = Synced(repo, tmp_path / "rust", f"{L.GO}=rust", held_open)
            caller = caller.replace("func Use", "// q\nfunc Use")
            _edited(repo, {"q/q.go": caller})
            with monkeypatch.context() as racing:
                racing.setattr(GraphUpdater, "_run_go_calls_on_the_engine", own_stage)
                racing.setattr(go_engine, "go_calls", edited_meanwhile)
                rust.run()
            assert not any(
                f"{_PROJECT}.p.p.Other" in line and "CALLS" in line
                for line in rust.graph
            )
            hashes = json.loads(
                (own_state / cs.HASH_CACHE_FILENAME).read_text(
                    encoding=cs.ENCODING_UTF8
                )
            )
            assert hashes["q/q.go"] == cs.HASH_CACHE_UNREADABLE

            rust.run()

            python = Synced(repo, tmp_path / "python", L.PYTHON, held_open)
            _assert_same(python.graph, rust.graph, "graph")
        assert any(
            "CALLS" in line and f"{_PROJECT}.p.p.Helper" in line for line in rust.graph
        )

    def test_a_callback_passed_in_bytes_the_index_was_not_read_from_is_not_written(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # q.Use passes `p.A` to `p.Apply`, which calls it: a callback edge
        # from Apply to A. Stage 7 reads q/q.go while an edit passes `p.B`
        # instead, put back before the next sync. The engine leaves that read
        # out of its rows and of the callable flow's finalize alike, so no
        # edge from Apply to B is written, which re-parsing q would not take
        # away, both its ends being p's, and the edge to A stays. The next
        # sync reads q again and leaves what a fresh index does.
        caller = (
            'package q\n\nimport "example.com/m/p"\n\nfunc Use() { p.Apply(p.A) }\n'
        )
        repo = _repo(
            tmp_path / "repo",
            {
                "p/p.go": (
                    "package p\n\nfunc Apply(f func()) { f() }\n\n"
                    "func A() {}\n\nfunc B() {}\n"
                ),
                "q/q.go": caller,
            },
        )
        own_state = tmp_path / "rust" / "state"
        real_stage = GraphUpdater._run_go_calls_on_the_engine
        real_calls = go_engine.go_calls
        racing_now: list[bool] = []

        def own_stage(updater: GraphUpdater, paths: list[Path]) -> None:
            racing_now[:] = [updater._state_dir == own_state]
            try:
                real_stage(updater, paths)
            finally:
                racing_now[:] = []

        def edited_meanwhile(
            held: engine_frame.GoIndexHandle,
            paths: Sequence[str],
            facts: go_engine.GoCallFacts,
            io: bool = False,
        ) -> GoCallParts:
            if not any(racing_now):
                return real_calls(held, paths, facts, io=io)
            _edited(repo, {"q/q.go": caller.replace("p.A)", "p.B)")})
            try:
                return real_calls(held, paths, facts, io=io)
            finally:
                _edited(repo, {"q/q.go": caller})

        def edge(graph: list[str], start: str, end: str) -> bool:
            return any(
                f'"{_PROJECT}.p.p.{start}"' in line
                and f'"{_PROJECT}.p.p.{end}"' in line
                for line in graph
                if line.startswith("E\t")
            )

        with ExitStack() as held_open:
            rust = Synced(repo, tmp_path / "rust", f"{L.GO}=rust", held_open)
            assert edge(rust.graph, "Apply", "A")
            caller = caller.replace("func Use", "// q\nfunc Use")
            _edited(repo, {"q/q.go": caller})
            with monkeypatch.context() as racing:
                racing.setattr(GraphUpdater, "_run_go_calls_on_the_engine", own_stage)
                racing.setattr(go_engine, "go_calls", edited_meanwhile)
                rust.run()
            assert edge(rust.graph, "Apply", "A")
            assert not edge(rust.graph, "Apply", "B")

            rust.run()

            python = Synced(repo, tmp_path / "python", L.PYTHON, held_open)
            _assert_same(python.graph, rust.graph, "graph")

    def test_the_engines_definitions_must_be_those_pass_2_wrote(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        written: Written,
    ) -> None:
        # Where Python's call pass walks Go, pass 2 reads Go's files beside
        # the engine, and a file the run did not re-parse, edited in between,
        # can move a re-parsed file's method under another type: where the
        # engine's definitions are not pass 2's, every Go file keeps pass 2's
        # rows.
        repo = _repo(tmp_path / "repo", {**_EDITED, **_STRING_CALLS})
        real = go_engine.engine_definitions

        def one_more(
            found: Sequence[GoDefinitionRows],
        ) -> frozenset[tuple[str, str]]:
            return real(found) | {(cs.NodeLabel.METHOD, "demo.p.t.T.Moved")}

        with ExitStack() as held_open:
            with monkeypatch.context() as moved:
                moved.setattr(go_engine, "engine_definitions", one_more)
                rust = Synced(repo, tmp_path / "rust", f"{L.GO}=rust", held_open)
            assert written.of(rust.held) == []
            python = Synced(repo, tmp_path / "python", L.PYTHON, held_open)
            _assert_same(python.graph, rust.graph, "graph")

            rust.run()

            assert written.last(rust.held) == ["p/i.go", "p/m.go", "p/t.go", "q/q.go"]
            _assert_same(python.graph, rust.graph, "graph")

    def test_a_run_stopped_before_the_engines_rows_keeps_pythons_own(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Stopped between pass 2 and stage 6, the run writes what its pass 2
        # held back, as with Go on Python, so the edges it restores on its
        # way out find their targets.
        def fail(_self: GraphUpdater) -> None:
            raise RuntimeError("stage failed")

        repo = _repo(tmp_path / "repo", _EDITED)
        parsers, queries = load_parsers()
        monkeypatch.setattr(GraphUpdater, "_run_java_frontend", fail)
        with _embedded_graph(tmp_path / "graph.sqlite") as ingestor:
            updater = GraphUpdater(
                ingestor=ingestor,
                repo_path=repo,
                parsers=parsers,
                queries=queries,
                project_name=_PROJECT,
                skip_embeddings=True,
                state_dir=tmp_path / "state",
                index_engine=parse_index_engine(f"{L.GO}=rust"),
            )
            with pytest.raises(RuntimeError, match="stage failed"):
                updater.run(force=True)
            ingestor.flush_all()
            graph = canonical(
                json.loads(json.dumps(ingestor.export_graph_to_dict())), repo
            )

        for name in ("p.t.New", "p.t.T", "p.i.I"):
            assert any(f"{_PROJECT}.{name}" in line for line in graph), name
        assert any("DEFINES" in line and "p.t.New" in line for line in graph)

    @pytest.mark.parametrize("how", ["sync", "reingest"])
    def test_a_file_whose_node_the_store_refuses_keeps_pythons_rows(
        self, how: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # CodeRabbit on PR #3986: with a `[[string_calls]]` dispatcher, pass
        # 2 holds Python's rows beside the engine's. The store refuses the
        # engine's `New`, so p/t.go keeps Python's rows, `New` among them, and
        # a sync restores the edge from r's unchanged caller into it on its
        # way out; the other files take the engine's. The graph is the one a
        # run stopped at the same place with nothing refused leaves, and so
        # is the one the next run leaves, Python's after a sync.
        repo = _repo(
            tmp_path / "repo",
            {
                **_EDITED,
                **_STRING_CALLS,
                "r/r.go": (
                    'package r\n\nimport "example.com/m/p"\n\n'
                    "func Use() *p.T {\n\treturn p.New()\n}\n"
                ),
            },
        )
        refused = f"{_PROJECT}.p.t.New"
        real_rows = go_engine.write_definition_rows
        real_stage = GraphUpdater._write_go_definition_rows
        # This test's own runs: `--engine-mode both` syncs its scratch graphs
        # too.
        armed: list[GraphUpdater] = []
        refusing_run: list[GraphUpdater] = []

        class Refusing:
            def __init__(self, inner: IngestorProtocol) -> None:
                self._inner = inner

            def ensure_node_batch(self, label: str, properties: PropertyDict) -> None:
                if properties.get(cs.KEY_QUALIFIED_NAME) == refused:
                    raise RuntimeError("store refused")
                self._inner.ensure_node_batch(label, properties)

            def ensure_relationship_batch(
                self,
                start: tuple[str, str, PropertyValue],
                rel_type: str,
                end: tuple[str, str, PropertyValue],
                properties: PropertyDict | None = None,
            ) -> None:
                self._inner.ensure_relationship_batch(
                    start, rel_type, end, properties=properties
                )

        def refusing(
            found: Sequence[GoDefinitionRows],
            file_props: Mapping[str, GoFileProps],
            sink: IngestorProtocol,
            then: Callable[[frozenset[tuple[str, str]], frozenset[str]], None]
            | None = None,
        ) -> frozenset[tuple[str, str]]:
            if refusing_run and sink is refusing_run[0]._sink:
                return real_rows(found, file_props, Refusing(sink), then)
            return real_rows(found, file_props, sink, then)

        def stopped_alike(self: GraphUpdater) -> None:
            # A run the store refuses nothing writes its rows, then stops
            # where the refused one did.
            if self not in armed or self is refusing_run[0]:
                real_stage(self)
                return
            armed.remove(self)
            real_stage(self)
            raise RuntimeError("store refused")

        def run(synced: Synced) -> None:
            if how == "sync":
                synced.run()
            else:
                synced.reingest(["p/m.go"], [])

        monkeypatch.setattr(go_engine, "write_definition_rows", refusing)
        monkeypatch.setattr(GraphUpdater, "_write_go_definition_rows", stopped_alike)
        with ExitStack() as held_open:
            python = Synced(repo, tmp_path / "python", L.PYTHON, held_open)
            rust = Synced(repo, tmp_path / "rust", f"{L.GO}=rust", held_open)
            accepted = Synced(repo, tmp_path / "accepted", f"{L.GO}=rust", held_open)
            assert rust.held is not None
            refusing_run.append(rust.held)
            _edited(repo, _EDIT)
            run(python)
            for synced in (rust, accepted):
                assert synced.held is not None
                armed.append(synced.held)
                with pytest.raises(RuntimeError, match="store refused"):
                    run(synced)
                assert isinstance(synced.held.ingestor, MemgraphIngestor)
                synced.held.ingestor.flush_all()
                synced._read(synced.held.ingestor)
            armed.clear()
            refusing_run.clear()
            assert any(f'"{refused}"' in line for line in rust.graph)
            assert any(
                "DEFINES" in line and f'Function\t"{refused}"' in line
                for line in rust.graph
            )
            # A re-ingest stopped before it resolves its re-parse restores no
            # edge it captured, refused or not; a sync stopped so restores
            # them on its way out.
            assert any(
                "CALLS" in line and "r.r.Use" in line and refused in line
                for line in rust.graph
            ) is (how == "sync")
            _assert_same(accepted.graph, rust.graph, "graph")

            for synced in (rust, accepted):
                synced.run()
            _assert_same(accepted.graph, rust.graph, "graph")
            if how == "sync":
                _assert_same(python.graph, rust.graph, "graph")

    def test_a_run_stopped_inside_pass_2_writes_the_go_files_it_registered(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Stopped between two Go files, as by Ctrl+C, which no per-file
        # handler takes, the run writes on its way out the rows of the Go
        # file whose place in pass 2 it reached, from the engine's index, as
        # with Go on Python its pass 2 rows are written then.
        repo = _repo(tmp_path / "repo", _EDITED)
        parsers, queries = load_parsers()
        real = GraphUpdater._register_go_slot
        with _embedded_graph(tmp_path / "graph.sqlite") as ingestor:
            updater = GraphUpdater(
                ingestor=ingestor,
                repo_path=repo,
                parsers=parsers,
                queries=queries,
                project_name=_PROJECT,
                skip_embeddings=True,
                state_dir=tmp_path / "state",
                index_engine=parse_index_engine(f"{L.GO}=rust"),
            )
            registered: list[str | None] = []

            def stopped_at_the_second(
                self: GraphUpdater,
                filepath: Path,
                key: str | None,
                digest: str | None,
            ) -> bool:
                if self is updater and registered:
                    raise _Stopped
                registered.append(key)
                return real(self, filepath, key, digest)

            monkeypatch.setattr(
                GraphUpdater, "_register_go_slot", stopped_at_the_second
            )
            with pytest.raises(_Stopped):
                updater.run(force=True)
            ingestor.flush_all()
            graph = canonical(
                json.loads(json.dumps(ingestor.export_graph_to_dict())), repo
            )

        assert registered == ["p/i.go"]
        assert any(f'"{_PROJECT}.p.i.I"' in line for line in graph)
        assert any("DEFINES" in line and f"{_PROJECT}.p.i.I" in line for line in graph)
        assert not any(f'"{_PROJECT}.p.t.T"' in line for line in graph)

    def test_a_run_stopped_before_its_go_rows_are_written_writes_them_on_its_way_out(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Stopped at stage 6 between taking the Go files whose rows are due
        # and writing them, as by Ctrl+C, the run still holds them, and writes
        # them on its way out.
        repo = _repo(tmp_path / "repo", _EDITED)
        parsers, queries = load_parsers()
        real = GraphUpdater._write_engine_go_rows
        with _embedded_graph(tmp_path / "graph.sqlite") as ingestor:
            updater = GraphUpdater(
                ingestor=ingestor,
                repo_path=repo,
                parsers=parsers,
                queries=queries,
                project_name=_PROJECT,
                skip_embeddings=True,
                state_dir=tmp_path / "state",
                index_engine=parse_index_engine(f"{L.GO}=rust"),
            )
            stopped: list[bool] = []

            def stopped_once(
                self: GraphUpdater,
                found: Sequence[GoDefinitionRows],
                props: Mapping[str, GoFileProps],
                held: engine_frame.GoIndexHandle,
                facts: bool,
            ) -> None:
                if self is updater and not stopped:
                    stopped.append(True)
                    raise _Stopped
                real(self, found, props, held, facts)

            monkeypatch.setattr(GraphUpdater, "_write_engine_go_rows", stopped_once)
            with pytest.raises(_Stopped):
                updater.run(force=True)
            ingestor.flush_all()
            graph = canonical(
                json.loads(json.dumps(ingestor.export_graph_to_dict())), repo
            )

        assert stopped
        for name in ("p.t.New", "p.t.T", "p.i.I", "q.q.Q"):
            assert any(f'"{_PROJECT}.{name}"' in line for line in graph), name

    def test_a_fold_stopped_before_its_index_is_held_is_made_again_from_the_same_read(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Stopped as the fold hands its index back, as by Ctrl+C, the run
        # folds again on its way out from the read pass 2 registered the Go
        # files from, not from what is on disk by then: p/i.go, gone since,
        # keeps its rows.
        repo = _repo(tmp_path / "repo", _EDITED)
        parsers, queries = load_parsers()
        real_hand_back = GraphUpdater._hand_back_go_index
        real_fold = go_engine.go_index
        with _embedded_graph(tmp_path / "graph.sqlite") as ingestor:
            updater = GraphUpdater(
                ingestor=ingestor,
                repo_path=repo,
                parsers=parsers,
                queries=queries,
                project_name=_PROJECT,
                skip_embeddings=True,
                state_dir=tmp_path / "state",
                index_engine=parse_index_engine(f"{L.GO}=rust"),
            )
            ours: list[bool] = []
            stopped: list[bool] = []

            def own_hand_back(self: GraphUpdater) -> None:
                ours[:] = [self is updater]
                try:
                    real_hand_back(self)
                finally:
                    ours[:] = []

            def stopped_once(
                *args: object, **kwargs: object
            ) -> go_engine.GoEngineIndex:
                found = real_fold(*args, **kwargs)
                if any(ours) and not stopped:
                    stopped.append(True)
                    (repo / "p" / "i.go").unlink()
                    raise _Stopped
                return found

            monkeypatch.setattr(GraphUpdater, "_hand_back_go_index", own_hand_back)
            monkeypatch.setattr(go_engine, "go_index", stopped_once)
            with pytest.raises(_Stopped):
                updater.run(force=True)
            ingestor.flush_all()
            graph = canonical(
                json.loads(json.dumps(ingestor.export_graph_to_dict())), repo
            )

        assert stopped
        assert any(f'"{_PROJECT}.p.i.I"' in line for line in graph)
        assert any("DEFINES" in line and f"{_PROJECT}.p.i.I" in line for line in graph)

    def test_a_failing_release_on_the_way_out_skips_no_later_step(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # A run stopped before stage 6 releases what it held, then what it
        # queued, then registers the receiver methods, then restores the
        # edges it captured: each step runs whatever the one before raised,
        # or an edge into a receiver method is dropped for good.
        updater = _indexed(_repo(tmp_path / "repo", _EDITED), tmp_path, f"{L.GO}=rust")
        steps: list[str] = []

        def rows_fail() -> None:
            steps.append("rows")
            raise RuntimeError("flush failed")

        def step(name: str) -> Callable[..., None]:
            def record(*_args: object) -> None:
                steps.append(name)

            return record

        monkeypatch.setattr(updater._go_rows, "release", rows_fail)
        monkeypatch.setattr(updater._go_facts, "release", step("facts"))
        monkeypatch.setattr(
            updater.factory.definition_processor,
            "resolve_deferred_go_methods",
            step("receivers"),
        )
        monkeypatch.setattr(updater, "_restore_inbound_edges", step("edges"))
        updater._pending_inbound_edges = [object()]  # type: ignore[list-item]

        with pytest.raises(RuntimeError, match="flush failed"):
            updater._restore_pending_inbound_edges()

        assert steps == ["rows", "facts", "receivers", "edges"]


class _Calls:
    """An ingestor that records each row it is handed, in order."""

    def __init__(self) -> None:
        self.rows: list[tuple[str, str]] = []

    def ensure_node_batch(self, label: str, properties: PropertyDict) -> None:
        self.rows.append((label, str(properties[cs.KEY_QUALIFIED_NAME])))

    def ensure_relationship_batch(
        self,
        from_spec: tuple[str, str, PropertyValue],
        rel_type: str,
        to_spec: tuple[str, str, PropertyValue],
        properties: PropertyDict | None = None,
    ) -> None:
        self.rows.append((rel_type, str(to_spec[2])))

    def flush_all(self) -> None:
        pass


def _go_file_rows(sink: IngestorProtocol, name: str) -> None:
    """What pass 2 writes for a Go file declaring a function `name` with one
    parameter."""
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


class TestTheGate:
    def test_it_holds_what_is_written_inside_and_lets_the_rest_through(self) -> None:
        inner = _Calls()
        gate = go_engine.GoRowsGate(inner, ALL_ENABLED)

        with gate.holding():
            _go_file_rows(gate, "F")
        gate.ensure_node_batch("File", {cs.KEY_QUALIFIED_NAME: "m.go"})

        assert inner.rows == [("File", "m.go")]

    def test_once_the_engines_rows_are_written_the_rest_follows(self) -> None:
        inner = _Calls()
        gate = go_engine.GoRowsGate(inner, ALL_ENABLED)
        with gate.holding(path="f.go"):
            _go_file_rows(gate, "F")

        gate.release(files={"f.go"})

        assert inner.rows == [("Parameter", "m.F.0"), ("HAS_PARAMETER", "m.F.0")]
        gate.release(files={"f.go"})
        assert len(inner.rows) == 2

    def test_a_file_the_engine_wrote_no_rows_for_and_a_stopped_run_keep_pythons_own(
        self,
    ) -> None:
        # One pass 2 failed on, or edited between pass 2's read and the
        # engine's, keeps what pass 2 wrote.
        inner = _Calls()
        gate = go_engine.GoRowsGate(inner, ALL_ENABLED)
        with gate.holding(path="f.go"):
            _go_file_rows(gate, "F")
        with gate.holding(path="g.go"):
            _go_file_rows(gate, "G")

        gate.release(files={"f.go"}, written={("Function", "m.G")})

        assert [row for row in inner.rows if row[1] != "m"] == [
            ("Parameter", "m.F.0"),
            ("HAS_PARAMETER", "m.F.0"),
            ("Function", "m.G"),
            ("DEFINES", "m.G"),
            ("Parameter", "m.G.0"),
            ("HAS_PARAMETER", "m.G.0"),
        ]
        stopped = _Calls()
        gate = go_engine.GoRowsGate(stopped, ALL_ENABLED)
        with gate.holding(path="f.go"):
            _go_file_rows(gate, "F")
        gate.release()
        assert [kind for kind, _ in stopped.rows] == [
            "Module",
            "Function",
            "DEFINES",
            "Parameter",
            "HAS_PARAMETER",
        ]

    def test_the_receiver_methods_give_way_to_the_definitions_the_engine_wrote(
        self,
    ) -> None:
        # Held for no one file, as stage 6 places them across files: a
        # method's rows give way only where the engine wrote that method.
        inner = _Calls()
        gate = go_engine.GoRowsGate(inner, ALL_ENABLED)
        owner = ("Class", cs.KEY_QUALIFIED_NAME, "m.T")
        with gate.holding():
            for qn in ("m.T.M", "m.T.N"):
                method = ("Method", cs.KEY_QUALIFIED_NAME, qn)
                gate.ensure_node_batch("Method", {cs.KEY_QUALIFIED_NAME: qn})
                gate.ensure_relationship_batch(
                    owner, cs.RelationshipType.DEFINES_METHOD, method
                )
                gate.ensure_relationship_batch(
                    method, cs.RelationshipType.RETURNS, owner
                )

        gate.release(files={"m.go"}, written={("Method", "m.T.M")})

        assert inner.rows == [
            ("RETURNS", "m.T"),
            ("Method", "m.T.N"),
            ("DEFINES_METHOD", "m.T.N"),
            ("RETURNS", "m.T"),
        ]

    def test_the_deferred_links_into_the_engines_definitions_are_dropped(
        self,
    ) -> None:
        inner = _Calls()
        gate = go_engine.GoRowsGate(inner, ALL_ENABLED)
        method = ("Method", cs.KEY_QUALIFIED_NAME, "m.T.M")
        other = ("Method", cs.KEY_QUALIFIED_NAME, "m.U.M")
        owner = ("Class", cs.KEY_QUALIFIED_NAME, "m.T")

        with gate.replacing(frozenset({(cs.NodeLabel.METHOD, "m.T.M")})):
            gate.ensure_relationship_batch(
                owner, cs.RelationshipType.DEFINES_METHOD, method
            )
            gate.ensure_relationship_batch(
                owner, cs.RelationshipType.DEFINES_METHOD, other
            )
            gate.ensure_relationship_batch(owner, cs.RelationshipType.CALLS, method)
        gate.ensure_relationship_batch(
            owner, cs.RelationshipType.DEFINES_METHOD, method
        )

        assert inner.rows == [
            ("DEFINES_METHOD", "m.U.M"),
            ("CALLS", "m.T.M"),
            ("DEFINES_METHOD", "m.T.M"),
        ]

    def test_a_write_that_raises_stops_none_of_the_other_files(self) -> None:
        # The store refuses a.go's function: b.go's rows, whose old subtree
        # is gone already, are written all the same, and so are a.go's
        # module and edges, as pass 2 went on to its next file. The first
        # error is raised once every row was tried.
        class Refusing(_Calls):
            def ensure_node_batch(self, label: str, properties: PropertyDict) -> None:
                if properties[cs.KEY_QUALIFIED_NAME] == "m.a.F":
                    raise RuntimeError("store refused")
                super().ensure_node_batch(label, properties)

        def rows(name: str) -> GoDefinitionRows:
            module = ("Module", cs.KEY_QUALIFIED_NAME, f"m.{name}")
            function = ("Function", cs.KEY_QUALIFIED_NAME, f"m.{name}.F")
            return GoDefinitionRows(
                f"{name}.go",
                [
                    GoDefinitionRow(
                        cs.NodeLabel.MODULE,
                        f"m.{name}",
                        {cs.KEY_QUALIFIED_NAME: f"m.{name}"},
                    ),
                    GoDefinitionRow(
                        cs.NodeLabel.FUNCTION,
                        f"m.{name}.F",
                        {cs.KEY_QUALIFIED_NAME: f"m.{name}.F"},
                    ),
                ],
                [GoDefinitionLink(module, cs.RelationshipType.DEFINES, function)],
                "digest",
            )

        sink = Refusing()
        released: list[tuple[frozenset[tuple[str, str]], frozenset[str]]] = []
        files = [rows("a"), rows("b")]

        with pytest.raises(RuntimeError, match="store refused"):
            go_engine.write_definition_rows(
                files,
                {},
                sink,
                then=lambda written, refused: released.append((written, refused)),
            )

        assert sink.rows == [
            ("Module", "m.a"),
            ("Module", "m.b"),
            ("Function", "m.b.F"),
            ("DEFINES", "m.a.F"),
            ("DEFINES", "m.b.F"),
        ]
        # Any node-phase failure marks every file in the batch as refused so
        # Python's fallback rows stay when an earlier buffered file failed to flush.
        assert released == [(frozenset(), frozenset({"a.go", "b.go"}))]

    def test_a_buffered_flush_failure_on_a_later_file_retains_earlier_files_fallback(
        self,
    ) -> None:
        # CodeRabbit Major on PR #3986: a buffered sink (like MemgraphIngestor)
        # can accept a.go's Function into its buffer and only fail when b.go's
        # Module triggers a flush. Retaining fallback rows for all files in the
        # batch ensures a.go's held Python definition row is still emitted.
        class BufferedRefusing(_Calls):
            def __init__(self) -> None:
                super().__init__()
                self._buf: list[tuple[str, PropertyDict]] = []
                self._failed_once = False

            def ensure_node_batch(self, label: str, properties: PropertyDict) -> None:
                self._buf.append((label, properties))
                if len(self._buf) < 3:
                    return
                batch, self._buf = self._buf, []
                failed = False
                for lbl, props in batch:
                    if (
                        not self._failed_once
                        and props[cs.KEY_QUALIFIED_NAME] == "m.a.F"
                    ):
                        self._failed_once = True
                        failed = True
                        continue
                    super().ensure_node_batch(lbl, props)
                if failed:
                    raise RuntimeError("flush failed on earlier Function batch")

            def flush(self) -> None:
                batch, self._buf = self._buf, []
                for lbl, props in batch:
                    super().ensure_node_batch(lbl, props)

        def rows(name: str) -> GoDefinitionRows:
            module = ("Module", cs.KEY_QUALIFIED_NAME, f"m.{name}")
            function = ("Function", cs.KEY_QUALIFIED_NAME, f"m.{name}.F")
            return GoDefinitionRows(
                f"{name}.go",
                [
                    GoDefinitionRow(
                        cs.NodeLabel.MODULE,
                        f"m.{name}",
                        {cs.KEY_QUALIFIED_NAME: f"m.{name}"},
                    ),
                    GoDefinitionRow(
                        cs.NodeLabel.FUNCTION,
                        f"m.{name}.F",
                        {cs.KEY_QUALIFIED_NAME: f"m.{name}.F"},
                    ),
                ],
                [GoDefinitionLink(module, cs.RelationshipType.DEFINES, function)],
                "digest",
            )

        inner = BufferedRefusing()
        gate = go_engine.GoRowsGate(inner, ALL_ENABLED)
        with gate.holding(path="a.go"):
            gate.ensure_node_batch("Function", {cs.KEY_QUALIFIED_NAME: "m.a.F"})
        with gate.holding(path="b.go"):
            gate.ensure_node_batch("Function", {cs.KEY_QUALIFIED_NAME: "m.b.F"})

        files = [rows("a"), rows("b")]
        with pytest.raises(RuntimeError, match="flush failed"):
            go_engine.write_definition_rows(
                files,
                {},
                gate,
                then=lambda written, refused: gate.release(
                    files={"a.go", "b.go"} - refused, written=written
                ),
            )
        inner.flush()
        assert ("Function", "m.a.F") in inner.rows

    def test_what_python_still_writes_is_written_before_the_engines_edges(
        self,
    ) -> None:
        # A type of a file pass 2 failed on, held, starts a DEFINES_METHOD
        # the engine writes for a sibling: a batch flush between the two
        # would write the edge with no node to start it.
        inner = _Calls()
        gate = go_engine.GoRowsGate(inner, ALL_ENABLED)
        with gate.holding(path="t.go"):
            gate.ensure_node_batch("Class", {cs.KEY_QUALIFIED_NAME: "m.T"})
        class_id = ("Class", cs.KEY_QUALIFIED_NAME, "m.T")
        method_id = ("Method", cs.KEY_QUALIFIED_NAME, "m.T.M")
        found = [
            GoDefinitionRows(
                "m.go",
                [
                    GoDefinitionRow(
                        cs.NodeLabel.METHOD,
                        "m.T.M",
                        {cs.KEY_QUALIFIED_NAME: "m.T.M"},
                    )
                ],
                [
                    GoDefinitionLink(
                        class_id, cs.RelationshipType.DEFINES_METHOD, method_id
                    )
                ],
                "digest",
            )
        ]

        written = go_engine.write_definition_rows(
            found,
            {},
            gate,
            then=lambda written, _refused: gate.release(
                files={"m.go"}, written=written
            ),
        )

        assert written == {(cs.NodeLabel.METHOD, "m.T.M")}
        assert inner.rows == [
            ("Method", "m.T.M"),
            ("Class", "m.T"),
            ("DEFINES_METHOD", "m.T.M"),
        ]

    def test_a_digest_missing_or_different_on_either_side_matches_nothing(
        self,
    ) -> None:
        def rows(path: str, digest: str | None) -> GoDefinitionRows:
            return GoDefinitionRows(path, [], [], digest)

        found = [
            rows("same.go", "a"),
            rows("edited.go", "b"),
            rows("unread.go", None),
            rows("unparsed.go", "c"),
            rows("neither.go", None),
        ]
        parsed = {
            "same.go": "a",
            "edited.go": "x",
            "unread.go": "d",
            "unparsed.go": None,
            "neither.go": None,
        }

        assert go_engine.unmatched_reads(found, parsed) == [
            "edited.go",
            "unread.go",
            "unparsed.go",
            "neither.go",
        ]

    def test_a_write_that_raises_stops_none_of_the_rest(self) -> None:
        # As pass 2 went on to its next file: every other row is still
        # handed on, and the first error is raised after.
        class Failing(_Calls):
            def ensure_relationship_batch(
                self,
                from_spec: tuple[str, str, PropertyValue],
                rel_type: str,
                to_spec: tuple[str, str, PropertyValue],
                properties: PropertyDict | None = None,
            ) -> None:
                if to_spec[2] == "m.F.0":
                    raise RuntimeError("flush failed")
                super().ensure_relationship_batch(
                    from_spec, rel_type, to_spec, properties
                )

        inner = Failing()
        gate = go_engine.GoRowsGate(inner, ALL_ENABLED)
        with gate.holding(path="f.go"):
            _go_file_rows(gate, "F")
        with gate.holding(path="g.go"):
            _go_file_rows(gate, "G")

        with pytest.raises(RuntimeError, match="flush failed"):
            gate.release(files={"f.go"})

        assert inner.rows == [
            ("Parameter", "m.F.0"),
            ("Module", "m"),
            ("Function", "m.G"),
            ("DEFINES", "m.G"),
            ("Parameter", "m.G.0"),
            ("HAS_PARAMETER", "m.G.0"),
        ]

    def test_what_is_held_names_the_definitions_of_the_files_asked_for(
        self,
    ) -> None:
        gate = go_engine.GoRowsGate(_Calls(), ALL_ENABLED)
        with gate.holding(path="f.go"):
            _go_file_rows(gate, "F")
        with gate.holding(path="g.go"):
            _go_file_rows(gate, "G")
        with gate.holding():
            for qn, path in (("m.T.M", "f.go"), ("m.T.N", "g.go")):
                gate.ensure_node_batch(
                    "Method", {cs.KEY_QUALIFIED_NAME: qn, cs.KEY_PATH: path}
                )

        assert gate.held_definitions({"f.go"}) == {
            ("Module", "m"),
            ("Function", "m.F"),
            ("Method", "m.T.M"),
        }

    def test_a_new_run_forgets_what_an_earlier_one_held(self) -> None:
        inner = _Calls()
        gate = go_engine.GoRowsGate(inner, ALL_ENABLED)
        with gate.holding():
            _go_file_rows(gate, "F")

        gate.discard()
        gate.release()

        assert inner.rows == []


class TestTheNames:
    def test_the_rows_carry_the_graphs_names(self) -> None:
        made = engine_frame.engine()
        if made is None or not hasattr(made, "GO_DEFINITION_ROW_NAMES"):
            pytest.skip("the extension lacks the Go engine's definition rows")
        names = {
            "MODULE": cs.NodeLabel.MODULE,
            "PACKAGE": cs.NodeLabel.PACKAGE,
            "FOLDER": cs.NodeLabel.FOLDER,
            "PROJECT": cs.NodeLabel.PROJECT,
            "METHOD": cs.NodeLabel.METHOD,
            "INTERFACE": cs.NodeLabel.INTERFACE,
            "CONTAINS_MODULE": cs.RelationshipType.CONTAINS_MODULE,
            "DEFINES": cs.RelationshipType.DEFINES,
            "DEFINES_METHOD": cs.RelationshipType.DEFINES_METHOD,
            "KEY_QUALIFIED_NAME": cs.KEY_QUALIFIED_NAME,
            "KEY_NAME": cs.KEY_NAME,
            "KEY_ABSOLUTE_PATH": cs.KEY_ABSOLUTE_PATH,
            "ROOT_DIR_KEY": cs.ROOT_DIR_KEY,
            "PREFIX_ANONYMOUS": cs.PREFIX_ANONYMOUS,
        }

        assert dict(type(made).GO_DEFINITION_ROW_NAMES) == names
