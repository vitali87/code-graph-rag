"""Go's type facts, IMPORTS entries, parameters and fields on the Rust engine
against Python's pass 2 and stage 6.

docs/reports/PHASE3_GO.md, section 3: besides each definition's node and
what contains it, pass 2 hands three things on for a Go file, which the
engine now reads while it extracts the file (`go_engine.go_definition_facts`,
`go_definition_rows`): each function's and method's type facts with the spans
of its annotations, which the shared pass after stage 6 turns into RETURNS and
ACCEPTS edges; each import's IMPORTS entry with its site and alias, which the
flush writes; and, with the `parameters` and `fields` capture groups on, each
callable's Parameter rows and each struct's Field rows, with the types the
OF_TYPE pass resolves. These tests index the same repository on Python, with
Go on Python and both groups on, record what its pass 2 and stage 6 queued and
wrote, and hold the engine's to it entry by entry and in order: on the corners
of each (masked annotation names, type parameters, blank and unnamed
parameters, embedded fields, documented fields, dot, blank and aliased
imports, repeated names), every Go snippet the Go tests write and generated
declarations. A run with Go on the engine then holds exactly the lists a run
with Go on Python holds when the shared passes read them, other languages'
entries around Go's included, fresh, on a sync and on a re-ingest
(`go_engine.GoFactsGate`), and the graphs agree. The facts are the same on one
thread, two and every core, and asking for them, or for the members, changes
nothing else the index holds.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import NamedTuple

import pytest

from codebase_rag import constants as cs
from codebase_rag import engine_frame, go_engine, graph_updater
from codebase_rag.capture import CaptureSelection, resolve_capture
from codebase_rag.config import settings
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.index_engine import parse_index_engine
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.definition_processor import DefinitionProcessor
from codebase_rag.parsers.field_nodes import PendingFieldType
from codebase_rag.parsers.import_processor import ImportProcessor
from codebase_rag.parsers.parameter_nodes import PendingParameterType
from codebase_rag.parsers.string_call import CONFIG_FILENAME as STRING_CALL_CONFIG
from codebase_rag.parsers.type_facts import TypeFacts
from codebase_rag.tests.go_engine_corpus import generated_definition_sources
from codebase_rag.tests.test_engine_go import _go_snippets
from codebase_rag.tests.test_go_engine_definition_props import PROPS_CORNERS
from codebase_rag.tests.test_go_engine_incremental import (
    Synced,
    _assert_engines_agree,
    _assert_same,
)
from codebase_rag.tests.test_go_engine_index import CORNERS, _write
from codebase_rag.types_defs import (
    DeferredImportEdge,
    PendingTypeFact,
    PropertyDict,
    PropertyValue,
)
from codebase_rag.utils.path_utils import cached_relative_path, cached_resolve_posix
from evals.cgr_graph import _StatefulIngestor

L = cs.SupportedLanguage
_PROJECT = "demo"
_SHOWN = 20
_SEED = 4073
_GENERATED = 400
_MEMBER_LABELS = cs.GO_ENGINE_MEMBER_LABELS
_MEMBER_RELATIONSHIPS = cs.GO_ENGINE_MEMBER_RELATIONSHIPS
# Both groups on, as `--capture +parameters,+fields` sets them.
_MEMBERS = resolve_capture(["+parameters", "+fields"])
# A member's edge as `(start label, start qn, rel_type, end label, end qn,
# properties)`.
type MemberEdge = tuple[str, PropertyValue, str, str, PropertyValue, str]

# The corners of each fact, each a repository of its own.
FACTS_CORNERS: dict[str, dict[str, str]] = {
    # What an annotation's masking blanks: a field's and a method spec's
    # name, a function type's parameter names, a type parameter's use, and
    # what it keeps: a qualified type's name, a variadic parameter's name.
    "masked_annotations": {
        "a/a.go": (
            'package a\n\nimport "example.com/m/pkg"\n\n'
            "type Item struct{}\n\n"
            "func F(s struct{ Item Item; n int }, i interface{ Item(x Item) Item })"
            " struct{ Item *Item } { return struct{ Item *Item }{} }\n\n"
            "func G(f func(a, b Item) (out Item, err error), g func(xs ...Item))"
            " func(Item) Item { return nil }\n\n"
            "func H[T any, Item comparable](t T, i Item, p pkg.Item) (T, Item, pkg.T)"
            " { var z T; var y Item; return z, y, nil }\n\n"
            "type Box[T any] struct{ v T }\n\n"
            "func (b Box[T]) Get(t T) T { return t }\n\n"
            "type Iface[T any] interface {\n\tM(t T) T\n\tN(Item) (n Item)\n}\n\n"
            "func I(m map[string]Item, c chan<- *Item, a [3]Item) "
            "(\n\tItem,\n\t*Item,\n) { return Item{}, nil }\n\n"
            'func J(x struct{ A Item `json:"item"` }) {}\n\n'
            "func K() (  ) {}\n\nfunc L(Item, *Item) {}\n"
        ),
    },
    # Parameters that hold a place without a node, and variadic ones.
    "parameter_slots": {
        "p/p.go": (
            "package p\n\n"
            "func A(_ int, a, _ string, int, b ...bool) {}\n\n"
            "func B(...int) {}\n\n"
            "func C(_ ...int) {}\n\n"
            "func D(a /* c */ int, // d\n\tb int) {}\n\n"
            "func E() {}\n\n"
            "type T struct{}\n\n"
            "func (t T) M(x, y int, z ...string) {}\n\n"
            "func (T) N(_ T) {}\n\n"
            "type I interface {\n\tM(a int, b ...string)\n\tN(int, string)\n}\n"
        ),
    },
    # Every form a field takes: named, several names, embedded, a pointer to
    # an embedded, a qualified embedded, a generic embedded, a tagged one,
    # one named twice, and each documented or not.
    "fields": {
        "f/f.go": (
            'package f\n\nimport "io"\n\n'
            "type Base struct{}\n\n"
            "type G[T any] struct{ v T }\n\n"
            "// S is documented.\ntype S struct {\n"
            "\t// A is documented.\n\tA int\n"
            "\tB, C string // trailing\n"
            "\t// Base is embedded.\n\tBase\n"
            "\t*io.Reader\n\tio.Writer\n\tG[int]\n"
            '\tD []map[string]*Base `json:"d"`\n'
            "\tA string\n\t_ int\n}\n\n"
            "type Alias = struct{ X, Y int }\n\n"
            "type (\n\t// P in a group.\n\tP struct{ Q int }\n)\n\n"
            "type Empty struct{}\n\n"
            "func F() {\n\ttype Local struct{ L int }\n\t_ = Local{}\n}\n"
        ),
    },
    # Imports of every kind: grouped and single, aliased, dot, blank, one
    # name bound twice, a path under the module and one outside it.
    "imports": {
        "i/i.go": (
            "package i\n\n"
            'import "fmt"\n\n'
            "import (\n"
            '\t"example.com/m/a"\n'
            '\tb "example.com/m/a/b"\n'
            '\t. "strings"\n'
            '\t_ "embed"\n'
            '\tfmt "example.com/m/fmt"\n'
            '\t"example.com/m/a"\n'
            '\t"net/http"\n'
            ")\n\n"
            "func F() { fmt.Println(a.X, b.Y, http.StatusOK, Join) }\n"
        ),
        "a/a.go": "package a\n\nvar X = 1\n",
        "a/b/b.go": "package b\n\nvar Y = 2\n",
        "fmt/fmt.go": "package fmt\n\nfunc Println(...any) {}\n",
    },
    # Receiver methods placed at stage 6 across files and builds.
    "receivers": {
        "r/t.go": "package r\n\ntype T struct{ n int }\n",
        "r/m.go": (
            "package r\n\nfunc (t *T) Get(k int) (int, error) { return t.n, nil }\n\n"
            "func (Missing) Orphan(x ...string) {}\n"
        ),
        "r/m_linux.go": "package r\n\nfunc (T) P(a int) T { return T{} }\n",
        "r/m_windows.go": "package r\n\nfunc (T) P(b string) *T { return nil }\n",
    },
}


@pytest.fixture(autouse=True)
def _without_the_type_checker(monkeypatch: pytest.MonkeyPatch) -> None:
    # What pass 2 queues comes from the trees; the helper adds nothing.
    monkeypatch.setattr(settings, "GO_FRONTEND", cs.GoFrontend.TREESITTER)


class Pending(NamedTuple):
    """The run's lists when the shared passes read them, Go's part alone or
    all of them."""

    type_facts: list[PendingTypeFact]
    parameter_types: list[PendingParameterType]
    field_types: list[PendingFieldType]
    imports: list[DeferredImportEdge]


class Recorder:
    """What each run's lists held when the type-edge pass and the IMPORTS
    flush read them, by the updater that ran them."""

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
        recover_facts: Callable[[PendingTypeFact], TypeFacts | None] | None = None,
        resolve_java_type: Callable[[str, str], str | None] | None = None,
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


def _go_only(found: Pending) -> Pending:
    return Pending(
        [fact for fact in found.type_facts if str(fact.path).endswith(cs.EXT_GO)],
        [fact for fact in found.parameter_types if fact.path.endswith(cs.EXT_GO)],
        [fact for fact in found.field_types if fact.path.endswith(cs.EXT_GO)],
        [entry for entry in found.imports if entry.language == L.GO],
    )


class Read:
    """A repository Python indexed, with Go on Python and both groups on:
    what its pass 2 and stage 6 queued for Go's files, in order, and the
    Parameter and Field rows they wrote; and the engine's reading of the
    same files, in the order the run parsed them."""

    def __init__(self, repo: Path, scratch: Path, recorder: Recorder) -> None:
        parsers, queries = load_parsers()
        if L.GO not in parsers:
            pytest.skip("go parser not available")
        store = _StatefulIngestor()
        updater = GraphUpdater(
            ingestor=store,
            repo_path=repo,
            parsers=parsers,
            queries=queries,
            project_name=_PROJECT,
            skip_embeddings=True,
            state_dir=scratch / "state",
            capture=_MEMBERS,
            index_engine=parse_index_engine(L.PYTHON),
        )
        updater.run(force=True)
        self.python = _go_only(recorder.last(updater))
        self.store = store
        walked = [
            (cached_relative_path(path, repo).as_posix(), path)
            for path, language in updater._parsed_files
            if language == L.GO
        ]
        self.paths = [key for key, _path in walked]
        self.claims = [
            engine_frame.ModuleClaim(index, key, L.GO)
            for index, key in enumerate(self.paths)
        ]
        self.files = dict(walked)
        self.module_paths = updater.factory.import_processor.go_module_paths
        self.repo = repo

    def index(
        self, definition_props: bool = True, members: bool = True
    ) -> go_engine.GoEngineIndex:
        return go_engine.go_index(
            self.repo,
            _PROJECT,
            self.files,
            self.claims,
            self.module_paths,
            None,
            None,
            definition_props=definition_props,
            parameters=members,
            fields=members,
        )

    def engine(self, held: engine_frame.GoIndexHandle | None = None) -> Pending:
        """The engine's lists as the run puts them together: each file's
        pass 2 entries in walk order, then every receiver method's."""
        found = go_engine.go_definition_facts(
            held if held is not None else self.index().held, self.paths
        )
        pending = Pending([], [], [], [])
        for file in found:
            pending.type_facts.extend(file.pending.type_facts)
            pending.parameter_types.extend(file.pending.parameter_types)
            pending.field_types.extend(file.pending.field_types)
            pending.imports.extend(file.pending.imports)
        for file in found:
            pending.type_facts.extend(file.receivers.type_facts)
            pending.parameter_types.extend(file.receivers.parameter_types)
        return pending

    def python_members(self) -> tuple[dict[tuple[str, str], PropertyDict], set]:
        nodes = {
            (label, str(uid)): props
            for (label, uid), props in self.store.nodes.items()
            if label in _MEMBER_LABELS
            and str(props.get(cs.KEY_PATH, "")).endswith(cs.EXT_GO)
        }
        edges = {
            (*edge[:5], repr(sorted(self.store.props_for(edge).items())))
            for edge in self.store.keyed_edges
            if edge[2] in _MEMBER_RELATIONSHIPS and (edge[3], str(edge[4])) in nodes
        }
        return nodes, edges

    def engine_members(self) -> tuple[dict[tuple[str, str], PropertyDict], set]:
        found = go_engine.go_definition_rows(self.index().held, self.paths, [], [])
        nodes: dict[tuple[str, str], PropertyDict] = {}
        edges: set[MemberEdge] = set()
        for file in found:
            file_props: PropertyDict = {
                cs.KEY_PATH: file.path,
                cs.KEY_ABSOLUTE_PATH: cached_resolve_posix(self.files[file.path]),
            }
            for row in file.nodes:
                if row.label in _MEMBER_LABELS:
                    # Last wins, as the store merges a field named twice.
                    nodes.setdefault((row.label, row.qualified_name), {}).update(
                        {**row.properties, **file_props}
                    )
            for link in file.relationships:
                if link.rel_type in _MEMBER_RELATIONSHIPS:
                    edges.add(
                        (
                            link.start[0],
                            link.start[2],
                            link.rel_type,
                            link.end[0],
                            link.end[2],
                            repr(sorted((link.properties or {}).items())),
                        )
                    )
        return nodes, edges


def _list_differences[T](
    name: str, python: Sequence[T], engine: Sequence[T]
) -> list[str]:
    differences = [
        f"{name}[{at}]: - {expected!r}\n  + {found!r}"
        for at, (expected, found) in enumerate(zip(python, engine, strict=False))
        if expected != found
    ]
    if len(python) != len(engine):
        differences.append(
            f"{name}: {len(python)} entries - Python's, {len(engine)} + the engine's;"
            f" past the shorter: - {list(python[len(engine) :])[:3]!r}"
            f" + {list(engine[len(python) :])[:3]!r}"
        )
    return differences


def _member_differences(read: Read) -> list[str]:
    python_nodes, python_edges = read.python_members()
    engine_nodes, engine_edges = read.engine_members()
    differences = [f"-{node}" for node in sorted(set(python_nodes) - set(engine_nodes))]
    differences += [
        f"+{node}" for node in sorted(set(engine_nodes) - set(python_nodes))
    ]
    for node in sorted(set(python_nodes) & set(engine_nodes)):
        written, found = python_nodes[node], engine_nodes[node]
        for key in sorted({*written, *found}):
            expected = _typed(written.get(key))
            got = _typed(found.get(key))
            if expected != got:
                differences.append(f"{node} {key}: - {expected!r} + {got!r}")
    differences += [
        f"-{edge}" for edge in sorted(python_edges - engine_edges, key=repr)
    ]
    differences += [
        f"+{edge}" for edge in sorted(engine_edges - python_edges, key=repr)
    ]
    return differences


def _typed(value: PropertyValue) -> tuple[str, PropertyValue]:
    # `True == 1` in Python: the type is part of what the row writes.
    return type(value).__name__, value


def _assert_same_facts(read: Read) -> Pending:
    engine = read.engine()
    differences: list[str] = []
    for name, python_list, engine_list in zip(
        Pending._fields, read.python, engine, strict=True
    ):
        differences += _list_differences(name, python_list, engine_list)
    differences += _member_differences(read)
    assert not differences, (
        f"{len(differences)} differences, - Python's, + the engine's:\n"
        + "\n".join(differences[:_SHOWN])
    )
    return engine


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


def _sizes(found: Pending) -> tuple[int, int, int, int]:
    return (
        len(found.type_facts),
        len(found.parameter_types),
        len(found.field_types),
        len(found.imports),
    )


class TestTheEnginesFactsArePythons:
    @pytest.mark.parametrize("corner", sorted(FACTS_CORNERS))
    def test_on_each_corner_of_a_fact(
        self, corner: str, tmp_path: Path, recorder: Recorder
    ) -> None:
        repo = _repo(tmp_path / "repo", FACTS_CORNERS[corner])

        found = _assert_same_facts(Read(repo, tmp_path, recorder))

        assert sum(_sizes(found)) >= 3

    @pytest.mark.parametrize("corner", sorted({**CORNERS, **PROPS_CORNERS}))
    def test_on_each_corner_of_pass_2_and_of_a_property(
        self, corner: str, tmp_path: Path, recorder: Recorder
    ) -> None:
        files = {**CORNERS, **PROPS_CORNERS}[corner]
        go_only = {rel: text for rel, text in files.items() if rel.endswith(cs.EXT_GO)}
        repo = _repo(tmp_path / "repo", go_only)

        _assert_same_facts(Read(repo, tmp_path, recorder))

    def test_on_every_go_snippet_and_generated_declarations(
        self, tmp_path: Path, recorder: Recorder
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
        repo = _repo(tmp_path / "repo", files)

        found = _assert_same_facts(Read(repo, tmp_path, recorder))

        # The corpus must not shrink unnoticed.
        facts, parameters, fields, imports = _sizes(found)
        assert facts > 1800
        assert parameters > 1500
        assert fields > 500
        assert imports > 150


@pytest.fixture(scope="module")
def corpus_repo(tmp_path_factory: pytest.TempPathFactory) -> Path:
    files: dict[str, str | bytes] = {
        f"s{index:04d}/s.go": source for index, source in enumerate(_go_snippets())
    }
    rng = random.Random(_SEED)  # noqa: S311 - a reproducible corpus, not a secret
    files.update(
        (f"g{index:04d}/g.go", source)
        for index, source in enumerate(generated_definition_sources(rng, _GENERATED))
    )
    files.update(
        (f"f_{corner}/{rel}", text)
        for corner, corner_files in FACTS_CORNERS.items()
        for rel, text in corner_files.items()
    )
    return _repo(tmp_path_factory.mktemp("go_facts") / "repo", files)


def _facts_on(read: Read, threads: int) -> Pending:
    made = engine_frame.new_engine(threads)
    assert made is not None, "the extension lacks the engine; rebuild the crate"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(engine_frame, "engine", lambda: made)
        return read.engine(read.index().held)


class TestTheFactsAreTheSameEverywhere:
    def test_on_one_thread_two_and_every_core(
        self, corpus_repo: Path, tmp_path: Path, recorder: Recorder
    ) -> None:
        read = Read(corpus_repo, tmp_path, recorder)
        one = _facts_on(read, 1)

        assert len(one.type_facts) > 1800
        assert _facts_on(read, 2) == one
        assert _facts_on(read, 0) == one

    def test_asking_for_members_changes_nothing_else_the_index_holds(
        self, corpus_repo: Path, tmp_path: Path, recorder: Recorder
    ) -> None:
        read = Read(corpus_repo, tmp_path, recorder)
        with_members = read.index(members=True)
        without = read.index(members=False)

        assert with_members.parts == without.parts
        assert go_engine.go_definition_props(
            with_members.held, read.paths
        ) == go_engine.go_definition_props(without.held, read.paths)
        found = read.engine(without.held)
        assert found.type_facts == read.engine(with_members.held).type_facts
        assert found.parameter_types == []
        assert found.field_types == []

    def test_an_index_read_without_its_rows_refuses(
        self, corpus_repo: Path, tmp_path: Path, recorder: Recorder
    ) -> None:
        read = Read(corpus_repo, tmp_path, recorder)
        held = read.index(definition_props=False).held

        with pytest.raises(RuntimeError):
            go_engine.go_definition_facts(held, read.paths)


# A repository whose walk interleaves Go with other languages, so each Go
# file's entries stand between theirs, as a sync re-parses some of each.
_MIXED = {
    "a/a.py": (
        "from b.b import B\n\n\ndef f(x: B, y: int) -> B:\n    return x\n\n\n"
        "class A:\n    n: int = 0\n"
    ),
    "b/b.go": (
        'package b\n\nimport (\n\t"fmt"\n\tc "example.com/m/c"\n)\n\n'
        "type B struct {\n\tX c.C\n\tY *B\n}\n\n"
        "func New(x c.C, rest ...B) (*B, error) { fmt.Println(); return nil, nil }\n\n"
        "func (b *B) Get(k int) c.C { return b.X }\n"
    ),
    "b/b.py": "from b.c import helper\n\n\ndef g(v: int) -> int:\n    return v\n",
    "c/c.go": (
        "package c\n\ntype C struct{ V int }\n\n"
        "type I interface {\n\tDo(c C) (C, error)\n}\n\n"
        "func (c C) Do(o C) (C, error) { return o, nil }\n"
    ),
    "c/c.py": "def helper(a: str) -> str:\n    return a\n",
}
_MIXED_EDIT = {
    "c/c.go": (
        "package c\n\ntype C struct{ V int; W string }\n\n"
        "type I interface {\n\tDo(c C) (C, error)\n\tUndo(c *C)\n}\n\n"
        "func (c C) Do(o C) (C, error) { return o, nil }\n\n"
        "func (c *C) Undo(o *C) {}\n"
    ),
    "c/c.py": "def helper(a: str, b: int) -> str:\n    return a\n",
}
_MIXED_REINGESTED = {
    "b/b.go": (
        'package b\n\nimport c "example.com/m/c"\n\n'
        "type B struct {\n\tX c.C\n}\n\n"
        "func New(x c.C) *B { return nil }\n"
    ),
}


def _edited(repo: Path, files: Mapping[str, str]) -> None:
    for rel, text in files.items():
        (repo / rel).write_text(text, encoding=cs.ENCODING_UTF8)


def _assert_same_lists(python: Pending, rust: Pending) -> None:
    differences: list[str] = []
    for name, python_list, rust_list in zip(Pending._fields, python, rust, strict=True):
        differences += _list_differences(name, python_list, rust_list)
    assert not differences, (
        f"{len(differences)} differences, - Go on Python, + Go on the engine:\n"
        + "\n".join(differences[:_SHOWN])
    )


class TestTheRunTakesTheEnginesFacts:
    @pytest.mark.parametrize(
        "groups",
        [[], ["+parameters", "+fields"]],
        ids=["default", "members"],
    )
    def test_the_lists_are_pythons_fresh_on_a_sync_and_on_a_re_ingest(
        self,
        groups: list[str],
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        recorder: Recorder,
    ) -> None:
        captured = resolve_capture(groups)

        def with_groups() -> CaptureSelection:
            return captured

        monkeypatch.setattr(graph_updater, "default_capture", with_groups)
        repo = _repo(tmp_path / "repo", _MIXED)
        with ExitStack() as held_open:
            python = Synced(repo, tmp_path / "python", L.PYTHON, held_open)
            rust = Synced(repo, tmp_path / "rust", f"{L.GO}=rust", held_open)
            fresh = recorder.last(rust.held)
            assert any(fact.path == "b/b.go" for fact in fresh.type_facts)
            assert any(entry.language == L.GO for entry in fresh.imports)
            _assert_same_lists(recorder.last(python.held), fresh)
            _assert_engines_agree(python, rust, fresh=True)

            _edited(repo, _MIXED_EDIT)
            for synced in (python, rust):
                synced.run()
            _assert_same_lists(recorder.last(python.held), recorder.last(rust.held))
            _assert_engines_agree(python, rust)

            _edited(repo, _MIXED_REINGESTED)
            for synced in (python, rust):
                synced.reingest(["b/b.go"], [])
            _assert_same_lists(recorder.last(python.held), recorder.last(rust.held))
            _assert_same(python.graph, rust.graph, "graph")
        if groups:
            # A same-stem file of another language keeps its extension.
            assert any(
                "HAS_PARAMETER" in line and "b.b.go.New" in line for line in rust.graph
            )
            assert any(
                "HAS_FIELD" in line and "b.b.go.B" in line for line in rust.graph
            )

    def test_pythons_own_never_reach_the_lists(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recorder: Recorder
    ) -> None:
        # Pass 2 and the receiver methods' stage read no Go file, so they
        # queue nothing for Go in their places in the lists, and every Go
        # entry the shared passes read is the engine's.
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
            held.append(batch)

        monkeypatch.setattr(go_engine.GoFactsGate, "holding", holding)
        monkeypatch.setattr(graph_updater, "default_capture", lambda: _MEMBERS)
        repo = _repo(tmp_path / "repo", _MIXED)
        rust = Synced(repo, tmp_path / "rust", f"{L.GO}=rust")

        # Every run's scopes, a run with Go on Python holding none.
        pythons = Pending([], [], [], [])
        for batch in held:
            for into, queued in zip(pythons, batch.queued, strict=True):
                into.extend(queued)
        assert {batch.path for batch in held} >= {"b/b.go", "c/c.go", None}
        assert not any(pythons), "Python queued Go's"
        assert all(_go_only(recorder.last(rust.held)))

    def test_a_declared_string_dispatcher_leaves_gos_facts_the_engines(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recorder: Recorder
    ) -> None:
        # The engine reads what a dispatcher's string names, so a declared
        # one takes none of Go's facts back to Python's passes.
        asked: list[Sequence[str]] = []
        real = go_engine.go_definition_facts

        def counted(
            held: engine_frame.GoIndexHandle, paths: Sequence[str]
        ) -> list[go_engine.GoDefinitionFacts]:
            asked.append(paths)
            return real(held, paths)

        monkeypatch.setattr(go_engine, "go_definition_facts", counted)
        monkeypatch.setattr(graph_updater, "default_capture", lambda: _MEMBERS)
        files = {
            **_MIXED,
            STRING_CALL_CONFIG: '[[string_calls]]\ncallee = "callProc"\narg_index = 0\n',
        }
        repo = _repo(tmp_path / "repo", files)
        with ExitStack() as held_open:
            python = Synced(repo, tmp_path / "python", L.PYTHON, held_open)
            rust = Synced(repo, tmp_path / "rust", f"{L.GO}=rust", held_open)
            # `--engine-mode both` asks for its scratch graph's facts too.
            assert asked
            assert _go_only(recorder.last(rust.held)).type_facts
            _assert_engines_agree(python, rust, fresh=True)

            _edited(repo, _MIXED_EDIT)
            asked.clear()
            for synced in (python, rust):
                synced.run()
            assert asked
            _assert_engines_agree(python, rust)

    def test_a_file_edited_before_the_engines_read_is_read_again(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recorder: Recorder
    ) -> None:
        # The run's own read hashed p/a.go before the edit, the engine read
        # it after, and pass 2 reads no Go file: its facts and members are
        # the engine's read, as its rows are, and the next sync reads it
        # again.
        monkeypatch.setattr(graph_updater, "default_capture", lambda: _MEMBERS)
        repo = _repo(
            tmp_path / "repo",
            {
                "p/a.go": "package p\n\nfunc F(a T) T { return a }\n",
                "p/b.go": "package p\n\ntype T struct{ X int }\n",
            },
        )
        real = GraphUpdater._read_go_ahead

        def edited_first(
            updater: GraphUpdater,
            walked: Sequence[tuple[Path, str]],
            reparsed: Iterable[str],
            committed: Mapping[str, str],
        ) -> None:
            _edited(repo, {"p/a.go": "package p\n\nfunc G(b T) *T { return &b }\n"})
            real(updater, walked, set(reparsed), committed)

        with ExitStack() as held_open:
            with monkeypatch.context() as racing:
                racing.setattr(GraphUpdater, "_read_go_ahead", edited_first)
                rust = Synced(repo, tmp_path / "rust", f"{L.GO}=rust", held_open)
            found = _go_only(recorder.last(rust.held))
            assert [fact.qualified_name for fact in found.type_facts] == [
                f"{_PROJECT}.p.a.G"
            ]
            assert [fact.parameter_qn for fact in found.parameter_types] == [
                f"{_PROJECT}.p.a.G.0"
            ]
            assert any(f'"{_PROJECT}.p.a.G.0"' in line for line in rust.graph)
            assert not any(f"{_PROJECT}.p.a.F" in line for line in rust.graph)

            rust.run()

            python = Synced(repo, tmp_path / "python", L.PYTHON, held_open)
            _assert_same(python.graph, rust.graph, "graph")
            assert any(f'"{_PROJECT}.p.a.G.0"' in line for line in rust.graph)

    def test_a_run_stopped_before_the_engines_keeps_pythons_own(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Stopped between pass 2 and stage 6, the run's lists hold what its
        # pass 2 queued for Go, where it queued it, as with Go on Python.
        held: list[Pending] = []

        def fail(updater: GraphUpdater) -> None:
            held.append(_go_only(Pending(*updater._go_pending())))
            raise RuntimeError("stage failed")

        def stopped(updater: GraphUpdater) -> Pending:
            with pytest.raises(RuntimeError, match="stage failed"):
                updater.run(force=True)
            return Pending(*updater._go_pending())

        monkeypatch.setattr(GraphUpdater, "_run_java_frontend", fail)
        repo = _repo(tmp_path / "repo", _MIXED)
        parsers, queries = load_parsers()
        found = {
            spec: stopped(
                GraphUpdater(
                    ingestor=_StatefulIngestor(),
                    repo_path=repo,
                    parsers=parsers,
                    queries=queries,
                    project_name=_PROJECT,
                    skip_embeddings=True,
                    state_dir=tmp_path / spec / "state",
                    capture=_MEMBERS,
                    index_engine=parse_index_engine(spec),
                )
            )
            for spec in (L.PYTHON, f"{L.GO}=rust")
        }

        # While held, Go's are out of the lists.
        assert _go_only(held[1]) == Pending([], [], [], [])
        assert _go_only(held[0]).type_facts
        _assert_same_lists(found[L.PYTHON], found[f"{L.GO}=rust"])


class TestTheGate:
    @staticmethod
    def _fact(qn: str, path: str) -> PendingTypeFact:
        return PendingTypeFact(cs.NodeLabel.FUNCTION, qn, "m", "int", None, path)

    @staticmethod
    def _import(name: str) -> DeferredImportEdge:
        return DeferredImportEdge("m", name, L.GO)

    def _lists(self) -> go_engine.GoPendingFacts:
        return go_engine.GoPendingFacts([self._fact("py.f", "a.py")], [], [], [])

    def test_what_is_queued_inside_is_held_out_of_the_lists(self) -> None:
        lists = self._lists()
        gate = go_engine.GoFactsGate()

        with gate.holding(lambda: lists, "b.go"):
            lists.type_facts.append(self._fact("b.F", "b.go"))
            lists.imports.append(self._import("fmt"))
        lists.type_facts.append(self._fact("py.g", "c.py"))

        assert [fact.qualified_name for fact in lists.type_facts] == ["py.f", "py.g"]
        assert lists.imports == []

    def test_a_list_a_stopped_run_emptied_takes_each_file_at_its_end_in_order(
        self,
    ) -> None:
        # Each list is rebuilt in one pass, each file's entries where they
        # stood and in the order the files were held: past the end of a list
        # emptied since, `b.go`'s still come before `d.go`'s.
        lists = self._lists()
        gate = go_engine.GoFactsGate()
        with gate.holding(lambda: lists, "b.go"):
            lists.type_facts.append(self._fact("b.F", "b.go"))
        lists.type_facts.append(self._fact("py.g", "c.py"))
        lists.type_facts.append(self._fact("py.h", "c.py"))
        with gate.holding(lambda: lists, "d.go"):
            lists.type_facts.extend(
                [self._fact(name, "d.go") for name in ("d.G", "d.H", "d.I")]
            )
        lists.type_facts.clear()

        gate.release(lists)

        assert [fact.qualified_name for fact in lists.type_facts] == [
            "b.F",
            "d.G",
            "d.H",
            "d.I",
        ]

    def test_files_held_at_one_place_keep_their_order(self) -> None:
        # On a fresh index of Go alone, pass 2 queues nothing, so every
        # file's place is the same: the engine's entries follow each other
        # in walk order.
        lists = go_engine.GoPendingFacts([], [], [], [])
        gate = go_engine.GoFactsGate()
        paths = [f"p{index}.go" for index in range(50)]
        for path in paths:
            with gate.holding(lambda: lists, path):
                pass

        gate.release(
            lists,
            {path: self._read(path, [self._fact(f"{path}.F", path)]) for path in paths},
        )

        assert [fact.qualified_name for fact in lists.type_facts] == [
            f"{path}.F" for path in paths
        ]

    @staticmethod
    def _read(
        path: str,
        pending: list[PendingTypeFact],
        receivers: list[PendingTypeFact] | None = None,
        imports: list[DeferredImportEdge] | None = None,
    ) -> go_engine.GoDefinitionFacts:
        return go_engine.GoDefinitionFacts(
            path,
            go_engine.GoPendingFacts(pending, [], [], imports or []),
            go_engine.GoPendingFacts(receivers or [], [], [], []),
        )

    def test_the_engines_take_each_place_and_the_receivers_theirs(self) -> None:
        lists = self._lists()
        gate = go_engine.GoFactsGate()
        with gate.holding(lambda: lists, "b.go"):
            lists.type_facts.append(self._fact("b.F", "b.go"))
        with gate.holding(lambda: lists, "d.go"):
            lists.type_facts.append(self._fact("d.G", "d.go"))
        lists.type_facts.append(self._fact("py.g", "c.py"))
        with gate.holding(lambda: lists, None):
            lists.type_facts.append(self._fact("b.T.M", "b.go"))
            lists.type_facts.append(self._fact("d.U.N", "d.go"))
        lists.type_facts.append(self._fact("read.back", "e.go"))
        engine = {
            "b.go": self._read(
                "b.go",
                [self._fact("b.F2", "b.go")],
                [self._fact("b.T.M2", "b.go")],
                [self._import("os")],
            ),
            "d.go": self._read("d.go", [], [self._fact("d.U.N2", "d.go")]),
        }

        gate.release(lists, engine)

        assert [fact.qualified_name for fact in lists.type_facts] == [
            "py.f",
            "b.F2",
            "py.g",
            "b.T.M2",
            "d.U.N2",
            "read.back",
        ]
        assert lists.imports == [self._import("os")]
        gate.release(lists, {})
        assert len(lists.type_facts) == 6

    def test_a_file_pass_2_failed_on_and_a_stopped_run_keep_pythons_own(
        self,
    ) -> None:
        # Pass 2 failed on `d.go`, or it changed between the two reads: its
        # entries and its receiver methods' stay Python's, where they were.
        lists = self._lists()
        gate = go_engine.GoFactsGate()
        with gate.holding(lambda: lists, "b.go"):
            lists.type_facts.append(self._fact("b.F", "b.go"))
        with gate.holding(lambda: lists, "d.go"):
            lists.type_facts.append(self._fact("d.G", "d.go"))
        with gate.holding(lambda: lists, None):
            lists.type_facts.append(self._fact("b.T.M", "b.go"))
            lists.type_facts.append(self._fact("d.U.N", "d.go"))

        gate.release(
            lists,
            {"b.go": self._read("b.go", [], [self._fact("b.T.M2", "b.go")])},
        )

        assert [fact.qualified_name for fact in lists.type_facts] == [
            "py.f",
            "d.G",
            "b.T.M2",
            "d.U.N",
        ]
        stopped = self._lists()
        gate = go_engine.GoFactsGate()
        with gate.holding(lambda: stopped, "b.go"):
            stopped.type_facts.append(self._fact("b.F", "b.go"))
        gate.release(stopped)
        assert [fact.qualified_name for fact in stopped.type_facts] == ["py.f", "b.F"]

    def test_an_inactive_scope_holds_nothing(self) -> None:
        lists = self._lists()
        gate = go_engine.GoFactsGate()

        with gate.holding(lambda: lists, "b.go", active=False):
            lists.type_facts.append(self._fact("b.F", "b.go"))
        gate.release(lists, {})

        assert [fact.qualified_name for fact in lists.type_facts] == ["py.f", "b.F"]

    def test_a_new_run_forgets_what_an_earlier_one_held(self) -> None:
        lists = self._lists()
        gate = go_engine.GoFactsGate()
        with gate.holding(lambda: lists, "b.go"):
            lists.type_facts.append(self._fact("b.F", "b.go"))

        gate.discard()
        gate.release(lists)

        assert [fact.qualified_name for fact in lists.type_facts] == ["py.f"]

    def test_the_rows_gate_drops_pythons_members_only_when_asked(self) -> None:
        written: list[str] = []

        class Calls:
            def ensure_node_batch(self, label: str, properties: PropertyDict) -> None:
                written.append(label)

            def ensure_relationship_batch(
                self,
                from_spec: tuple[str, str, PropertyValue],
                rel_type: str,
                to_spec: tuple[str, str, PropertyValue],
                properties: PropertyDict | None = None,
            ) -> None:
                written.append(rel_type)

            def flush_all(self) -> None:
                pass

        def held_rows(gate: go_engine.GoRowsGate) -> None:
            function = (cs.NodeLabel.FUNCTION, cs.KEY_QUALIFIED_NAME, "m.F")
            with gate.holding(path="m.go"):
                gate.ensure_node_batch(
                    cs.NodeLabel.FUNCTION, {cs.KEY_QUALIFIED_NAME: "m.F"}
                )
                for label, rel_type in (
                    (cs.NodeLabel.PARAMETER, cs.RelationshipType.HAS_PARAMETER),
                    (cs.NodeLabel.FIELD, cs.RelationshipType.HAS_FIELD),
                ):
                    member = (label, cs.KEY_QUALIFIED_NAME, f"m.F.{label}")
                    gate.ensure_node_batch(label, {cs.KEY_QUALIFIED_NAME: member[2]})
                    gate.ensure_relationship_batch(function, rel_type, member)

        gate = go_engine.GoRowsGate(Calls(), _MEMBERS)
        held_rows(gate)
        gate.release(files={"m.go"}, members=True)
        assert written == []
        held_rows(gate)
        gate.release(files={"m.go"})
        assert written == ["Parameter", "HAS_PARAMETER", "Field", "HAS_FIELD"]
        # A file whose rows the engine did not write keeps all of Python's.
        written.clear()
        held_rows(gate)
        gate.release(files={"other.go"}, members=True)
        assert written == [
            "Function",
            "Parameter",
            "HAS_PARAMETER",
            "Field",
            "HAS_FIELD",
        ]


class TestTheNames:
    def test_the_facts_carry_the_graphs_names(self) -> None:
        made = engine_frame.engine()
        if made is None or not hasattr(made, "GO_DEFINITION_FACT_NAMES"):
            pytest.skip("the extension lacks the Go engine's facts")
        names, other_kinds = type(made).GO_DEFINITION_FACT_NAMES

        assert dict(names) == {
            "PARAMETER": cs.NodeLabel.PARAMETER,
            "FIELD": cs.NodeLabel.FIELD,
            "HAS_PARAMETER": cs.RelationshipType.HAS_PARAMETER,
            "HAS_FIELD": cs.RelationshipType.HAS_FIELD,
            "KEY_INDEX": cs.KEY_INDEX,
            "KEY_IS_VARIADIC": cs.KEY_IS_VARIADIC,
            "KEY_HAS_DEFAULT": cs.KEY_HAS_DEFAULT,
            "KEY_TYPE_NAME": cs.KEY_TYPE_NAME,
            "KEY_IS_STATIC": cs.KEY_IS_STATIC,
            "LANG_ELLIPSIS": cs.LANG_ELLIPSIS,
            "CHAR_UNDERSCORE": cs.CHAR_UNDERSCORE,
            "SEPARATOR_DOT": cs.SEPARATOR_DOT,
            "IMPORTED_NAME_WILDCARD": cs.IMPORTED_NAME_WILDCARD,
        }
        assert len(names) == len(dict(names))
        # The masking reads Go's own kinds alone; the other languages' it
        # reads are listed so the Rust test can hold the Go grammar to having
        # none of them.
        assert other_kinds
