"""Go's definition node properties on the Rust engine against Python's pass 2.

docs/reports/PHASE3_GO.md, section 3, stage 4: Python's pass 2 still writes
every Go Module, Function, Method, Class, Interface and Type node, and a
later step writes those rows from the engine instead. Read with the tree
walks' rules (`go_engine.go_index` with `definition_props`), the engine
computes, while it extracts each file, the properties pass 2 writes on each
of those nodes and hands them back by qualified name
(`go_engine.go_definition_props`). These tests index the same repository on
Python, with Go on Python, record every property its pass 2 wrote, and hold
the engine's to them key by key, absent keys included: the corners of each
property (doc comments and their neighbours, package comments, modifiers
from the highlights query, unnamed and variadic parameters, comments between
tokens, results, receivers, grouped `type (...)` declarations, generics,
recovered parses, text that is not ASCII or not UTF-8), every Go snippet the
Go tests write, and declarations generated from all of those pieces. The
rows are the same on one thread, two and every core, and asking for them
changes nothing else the index holds.
"""

from __future__ import annotations

import codecs
import random
from collections.abc import Mapping
from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag import engine_frame, go_engine, parser_loader
from codebase_rag.config import settings
from codebase_rag.crate_grammars import highlights_query
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.index_engine import parse_index_engine
from codebase_rag.parser_loader import load_parsers
from codebase_rag.tests.go_engine_corpus import generated_definition_sources
from codebase_rag.tests.test_engine_go import _go_snippets
from codebase_rag.tests.test_go_engine_index import CORNERS, _write
from codebase_rag.types_defs import GoDefinitionFile, PropertyDict, PropertyValue
from codebase_rag.utils.path_utils import cached_relative_path
from evals.cgr_graph import _StatefulIngestor

L = cs.SupportedLanguage
_PROJECT = "demo"
_SHOWN = 20
_SEED = 4073
_GENERATED = 400
# What a key Python leaves off reads as, so a missing key differs from None.
_ABSENT = "<absent>"

# The keys this port covers on a definition's node: every one pass 2 writes
# there but the file's path and absolute path. One list for every label, so
# a key pass 2 writes on some labels only (a function's first result, an
# interface's embeds, a struct's fields) must stay absent on the others.
_DEFINITION_KEYS = (
    cs.KEY_QUALIFIED_NAME,
    cs.KEY_NAME,
    cs.KEY_MODIFIERS,
    cs.KEY_DECORATORS,
    cs.KEY_START_LINE,
    cs.KEY_START_COL,
    cs.KEY_NAME_START_LINE,
    cs.KEY_NAME_START_COL,
    cs.KEY_END_LINE,
    cs.KEY_DOCSTRING,
    cs.KEY_IS_EXPORTED,
    cs.KEY_POSITIONAL_PARAMS,
    cs.KEY_RETURN_TYPE,
    cs.KEY_PARAM_TYPES,
    cs.KEY_FIRST_RETURN_TYPE,
    cs.KEY_CHAIN_RETURN_TYPE,
    cs.KEY_AST_FINGERPRINT,
    cs.KEY_AST_FINGERPRINT_NODES,
    cs.KEY_AST_BRANCH_FINGERPRINTS,
    cs.KEY_ANCHOR_HASH,
    cs.KEY_EMBEDS,
    cs.KEY_BASE_TYPES,
    cs.KEY_FIELD_TYPES,
)
# A Module's: its path and its flow and generator marks are the file's.
_MODULE_KEYS = (
    cs.KEY_QUALIFIED_NAME,
    cs.KEY_NAME,
    cs.KEY_DOCSTRING,
    cs.KEY_GO_PACKAGE,
)
_KEYS: dict[str, tuple[str, ...]] = {
    cs.NodeLabel.MODULE: _MODULE_KEYS,
    cs.NodeLabel.FUNCTION: _DEFINITION_KEYS,
    cs.NodeLabel.METHOD: _DEFINITION_KEYS,
    cs.NodeLabel.CLASS: _DEFINITION_KEYS,
    cs.NodeLabel.INTERFACE: _DEFINITION_KEYS,
    cs.NodeLabel.TYPE: _DEFINITION_KEYS,
}
# The keys the engine leaves to Python, as they are the file's.
_FILE_KEYS = frozenset({cs.KEY_PATH, cs.KEY_ABSOLUTE_PATH})
# What the engine leaves to Python on the same nodes: a Module's flow and
# generator marks, which the run's settings and the file's path decide; the
# names its calls left unresolved, which the call pass writes (stage 8); and
# an interface's `implementers_unknown`, which the link writes (stage 6).
_OTHER_STAGES: dict[str, frozenset[str]] = {
    cs.NodeLabel.MODULE: frozenset(
        {
            cs.KEY_FLOW_COVERED,
            cs.KEY_GENERATED,
            cs.KEY_GENERATOR,
            cs.KEY_UNRESOLVED_REFERENCES,
        }
    ),
    cs.NodeLabel.INTERFACE: frozenset({cs.KEY_IMPLEMENTERS_UNKNOWN}),
}

# The corners of each property, each a repository of its own.
PROPS_CORNERS: dict[str, dict[str, str]] = {
    "doc_comments": {
        "d/d.go": (
            "// Package d is documented.\n//\n// More about it.\npackage d\n\n"
            "// F does things.\n// Over two lines.\nfunc F() {}\n\n"
            "// detached\n\nfunc G() {}\n\n"
            "var x = 1 // trailing\nfunc H() {}\n\n"
            "/* block */\nfunc I() {}\n\n"
            "// first\n/* block between */\n// J's doc\nfunc J() {}\n\n"
            "////////\n// K's doc\n////////\nfunc K() {}\n\n"
            "//go:generate stringer\n// L's doc\n//nolint:all\n//export L\n"
            "func L() {}\n\n"
            "// Code generated by x. DO NOT EDIT.\nfunc M() {}\n\n"
            "//\n// N\n//\n\n//\nfunc N() {}\n\n"
            "//\n//\nfunc O() {}\n\n"
            "// T is a type.\ntype T struct{}\n\n"
            "// grouped\ntype (\n\t// A is in a group.\n\tA int\n"
            "\tB string // trailing B\n\t// C\n\tC = int\n)\n\n"
            "// mixed\ntype (\n\tD = int\n\tE struct{}\n)\n\n"
            "// Iface has methods.\ntype Iface interface {\n\t// Run runs.\n"
            "\tRun()\n\tStop() // trailing\n\t// Halt\n\n\tHalt()\n}\n\n"
            "// Meth documents a method.\nfunc (t T) Meth() {}\n"
            "// Pending is right below Meth.\nfunc (t T) Pending() {}\n"
        ),
    },
    "package_comment_detached": {
        "m/m.go": "// Copyright 2026\n\npackage m\n\n// F\nfunc F() {}\n",
    },
    "package_comment_banner": {
        "g/g.go": (
            "// Code generated by tool. DO NOT EDIT.\n// Package g.\npackage g\n"
        ),
    },
    "package_comment_directive": {
        "g/g.go": "//go:build linux\n// Package g does.\npackage g\n",
    },
    "package_comment_rule": {
        "s/s.go": "////////\n// Package s.\n////////\n// More.\npackage s\n",
    },
    "package_comment_block": {
        "b/b.go": "/* Package b */\npackage b\n\n/* F */\nfunc F() {}\n",
    },
    "package_comment_paragraphs": {
        "p/p.go": "// Package p.\n\n// Second paragraph.\npackage p\n",
    },
    "package_comment_only_directives": {
        "o/o.go": "//go:generate x\n//nolint\npackage o\n",
    },
    "carriage_returns": {
        "c/c.go": (
            "// Package c\r\n// docs\r\npackage c\r\n\r\n// F does\r\n"
            "func F(a int, b ...string) (int, error) {\r\n\treturn 0, nil\r\n}\r\n"
            "\r\n// T\r\ntype T struct {\r\n\tx chan int\r\n}\r\n"
        ),
    },
    "modifiers": {
        "k/k.go": (
            "package k\n\n"
            "func F(c chan int, m map[string]func() error, f func(int) (int, error),"
            " i interface{}) <-chan struct{} { for range c {}; return nil }\n\n"
            "func G()\n\n"
            "func (r *R) M(x map[int]int) { go func() {}(); defer r.M(x) }\n\n"
            "type R struct {\n\tc chan int\n\tm map[string]int\n\tf func()\n"
            "\ti interface{ M() }\n}\n\n"
            "type I interface {\n\tM(c chan int) map[int]int\n}\n\n"
            "type Fn func(int) chan string\n\n"
            "type A = map[string]chan int\n\n"
            "func H(s struct{ x int }) (r struct{}) { return }\n"
        ),
    },
    "parameters_and_results": {
        "p/p.go": (
            'package p\n\nimport "example.com/m/pkg"\n\n'
            "func A(a, b int, c string) {}\n\n"
            "func B(int, string) {}\n\n"
            "func C(xs ...int) {}\n\n"
            "func D(...int) {}\n\n"
            "func E(a int /* first */, b /* second */ int, // third\n\tc int) {}\n\n"
            "func F(_ int, _ string) (n int, err error) { return }\n\n"
            "func G() () {}\n\n"
            "func H() (int) { return 0 }\n\n"
            "func I(a, b int,) (x, y string,) { return }\n\n"
            "func J(f func(a, b int) int, xs ...[]map[string]int) {}\n\n"
            "func K[T any, U comparable](t T, u ...U) (T, error) "
            "{ var z T; return z, nil }\n\n"
            "func L() *pkg.Item { return nil }\n\n"
            "func M() (*pkg.Item, error) { return nil, nil }\n\n"
            "func N() []Item { return nil }\n\n"
            "func O() Box[int] { return Box[int]{} }\n\n"
            "func P[T any]() T { var t T; return t }\n\n"
            "func Q(\n\ta int,\n\tb string,\n) (\n\tint,\n\terror,\n) "
            "{ return 0, nil }\n\n"
            "func R() (  int  ) { return 0 }\n\n"
            "func S() /* none */ int { return 0 }\n\n"
            "func T() (ch <-chan int) { return }\n\n"
            "func U() func() int { return nil }\n\n"
            "func V() (Item, *pkg.Item) { return Item{}, nil }\n"
        ),
    },
    "receivers": {
        "r/r.go": (
            "package r\n\n"
            "type T struct{ n int }\n\n"
            "type Box[V any] struct{ v V }\n\n"
            "// Get gets.\nfunc (t *T) Get() int { return t.n }\n\n"
            "func (T) Unnamed(a, b int) T { return T{} }\n\n"
            "func (b *Box[V]) Value() V { return b.v }\n\n"
            "func (b Box[V]) Self() *Box[V] { return &b }\n\n"
            "func (t T) Variadic(xs ...string) (out []string) { return xs }\n\n"
            "func (t T) private() {}\n\n"
            "func (t *T)\n\tMultiline() {}\n\n"
            "func () NoReceiverType() {}\n\n"
            "func (m Missing) Orphan() {}\n\n"
            "func (t T) Item() *pkg.Item { return nil }\n"
        ),
        "r/other.go": 'package r\n\nfunc (t T) Other() string { return "" }\n',
        "r/r_linux.go": "package r\n\nfunc (t T) Platform() {}\n",
        "r/r_windows.go": "package r\n\nfunc (t T) Platform() {}\n",
    },
    "types": {
        "t/t.go": (
            'package t\n\nimport "io"\n\n'
            "type Plain int\n\n"
            "type alias = Plain\n\n"
            "type S struct {\n\tA, B int\n\t*io.PipeReader\n\tio.Writer\n"
            "\tC []map[string]*Plain\n\tA string\n\td chan<- int\n"
            '\te int `json:"e"`\n}\n\n'
            "type Generic[K comparable, V any] struct{ k K; v V }\n\n"
            "type Pair[K comparable, V any] = struct{ k K; v V }\n\n"
            "type Empty interface{}\n\n"
            "type Number interface{ ~int | ~float64 }\n\n"
            "type RW interface {\n\tio.Reader\n\tio.Writer\n\tClose() error\n"
            "\tRead(p []byte) (n int, err error)\n}\n\n"
            "type \u00c9clair struct{}\n\ntype \u00e9clair struct{}\n\n"
            "type _Under struct{}\n\n"
            "func F() {\n\t// Local is local.\n\ttype Local struct{ x int }\n"
            "\t_ = Local{}\n}\n\n"
            "type (\n\tG1 struct{ a int }\n\tG2 interface{ M() }\n\tG3 = G1\n)\n"
        ),
    },
    "recovered": {
        "l/l.go": (
            "package l\n\nfunc f() {\n\ttype local struct{}\n\t_ = local{}\n}\n\n"
            "func (\n\ntype T struct {\n\nfunc g() {}\n"
        ),
        "l/noname.go": "package l\n\nfunc () {}\n\nfunc (r T) () {}\n",
        "l/broken.go": (
            "package l\n\nfunc h(a int, ) {\n\tx := \n}\n\n"
            "func i(a b c) {}\n\ntype U struct { a }\n\n"
            "func j(a int, ...) {}\n"
        ),
    },
    "not_ascii": {
        "u/u.go": (
            "// Paquete \u00fc.\npackage u\n\n// \u00d1and\u00fa corre.\n"
            "func \u00d1and\u00fa(a\u00f1o int, \u540d\u524d string) "
            "(\u7d50\u679c string) { return \u540d\u524d }\n\n"
            "type \u0394 struct{ \u03b5 int }\n\n"
            "func (d \u0394) \u039c() \u0394 { return d }\n"
        ),
    },
}


@pytest.fixture(autouse=True)
def _without_the_type_checker(monkeypatch: pytest.MonkeyPatch) -> None:
    # The properties come from pass 2; the helper adds nothing to them.
    monkeypatch.setattr(settings, "GO_FRONTEND", cs.GoFrontend.TREESITTER)


def _typed(value: PropertyValue) -> tuple[str, PropertyValue]:
    # `True == 1` in Python: the type is part of what the row writes.
    return type(value).__name__, value


class Read:
    """A repository Python indexed, with Go on Python: what its pass 2 wrote
    on each Go node, and what the engine reads for the same files, in the
    order the run parsed them."""

    def __init__(self, repo: Path, scratch: Path) -> None:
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
            index_engine=parse_index_engine(L.PYTHON),
        )
        updater.run(force=True)
        self.python: dict[tuple[str, str], PropertyDict] = {
            (label, str(uid)): props
            for (label, uid), props in store.nodes.items()
            if label in _KEYS and str(props.get(cs.KEY_PATH, "")).endswith(cs.EXT_GO)
        }
        # The order pass 2 registered the files in: the engine's fold must
        # register in the same order to name duplicates alike.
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

    def index(self, definition_props: bool = True) -> go_engine.GoEngineIndex:
        return go_engine.go_index(
            self.repo,
            _PROJECT,
            self.files,
            self.claims,
            self.module_paths,
            None,
            None,
            definition_props=definition_props,
        )

    def engine(self) -> dict[tuple[str, str], PropertyDict]:
        found = go_engine.go_definition_props(self.index().held, self.paths)
        return {
            (row.label, row.qualified_name): row.properties
            for file in found
            for row in file.rows
        }


def _differences(
    python: Mapping[tuple[str, str], PropertyDict],
    engine: Mapping[tuple[str, str], PropertyDict],
) -> list[str]:
    differences = [f"-{node}" for node in sorted(set(python) - set(engine))]
    differences += [f"+{node}" for node in sorted(set(engine) - set(python))]
    for node in sorted(set(python) & set(engine)):
        keys = _KEYS[node[0]]
        written, read = python[node], engine[node]
        for key in keys:
            expected = _typed(written.get(key, _ABSENT))
            found = _typed(read.get(key, _ABSENT))
            if expected != found:
                differences.append(f"{node} {key}: - {expected!r} + {found!r}")
        if extra := set(read) - set(keys):
            differences.append(f"{node} carries keys no port covers: {sorted(extra)}")
        other = _OTHER_STAGES.get(node[0], frozenset())
        if missing := set(written) - set(keys) - _FILE_KEYS - other:
            differences.append(f"{node} lacks Python's {sorted(missing)}")
    return differences


def _assert_same(read: Read) -> int:
    engine = read.engine()
    differences = _differences(read.python, engine)
    assert not differences, (
        f"{len(differences)} differences, - Python's, + the engine's:\n"
        + "\n".join(differences[:_SHOWN])
    )
    return len(engine)


def _repo(root: Path, files: Mapping[str, str | bytes]) -> Path:
    texts = {rel: text for rel, text in files.items() if isinstance(text, str)}
    repo = _write(root, texts)
    for rel, data in files.items():
        if isinstance(data, bytes):
            path = repo / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
    return repo


class TestTheEnginesPropertiesArePythons:
    @pytest.mark.parametrize("corner", sorted(PROPS_CORNERS))
    def test_on_each_corner_of_a_property(self, corner: str, tmp_path: Path) -> None:
        repo = _repo(tmp_path / "repo", PROPS_CORNERS[corner])

        assert _assert_same(Read(repo, tmp_path)) >= 1

    @pytest.mark.parametrize("corner", sorted(CORNERS))
    def test_on_each_corner_of_pass_2(self, corner: str, tmp_path: Path) -> None:
        go_only = {
            rel: text
            for rel, text in CORNERS[corner].items()
            if rel.endswith(cs.EXT_GO)
        }
        repo = _repo(tmp_path / "repo", go_only)

        assert _assert_same(Read(repo, tmp_path)) >= 1

    def test_on_every_go_snippet_the_tests_write(self, tmp_path: Path) -> None:
        snippets = _go_snippets()
        files: dict[str, str | bytes] = {
            f"s{index:04d}/s.go": source for index, source in enumerate(snippets)
        }
        repo = _repo(tmp_path / "repo", files)

        rows = _assert_same(Read(repo, tmp_path))

        # The corpus must not shrink unnoticed.
        assert len(snippets) > 400
        assert rows > 2000

    def test_on_generated_declarations(self, tmp_path: Path) -> None:
        rng = random.Random(_SEED)  # noqa: S311 - a reproducible corpus, not a secret
        files: dict[str, str | bytes] = {
            f"g{index:04d}/g.go": source
            for index, source in enumerate(
                generated_definition_sources(rng, _GENERATED)
            )
        }
        repo = _repo(tmp_path / "repo", files)

        assert _assert_same(Read(repo, tmp_path)) > 2000

    def test_on_wide_and_undecodable_sources(self, tmp_path: Path) -> None:
        # A UTF-16 or UTF-32 file with its mark is read as the UTF-8 it
        # holds (#3153); bytes that are not UTF-8 are read replaced.
        text = (
            "// Package w.\npackage w\n\n// Caf\u00e9 is.\n"
            "func Caf\u00e9(\u00e9 int) int { return 1 }\n"
        )
        files: dict[str, str | bytes] = {
            "a/a.go": codecs.BOM_UTF16_LE + text.encode("utf-16-le"),
            "b/b.go": codecs.BOM_UTF32_BE + text.encode("utf-32-be"),
            "c/c.go": (
                b"// Package c \xff\xfe.\npackage c\n\n// F \xed\xa0\x80 does.\n"
                b"func F(a \xc3 int) \xe2\x82 {}\n\ntype T struct{ x \xff }\n"
            ),
        }
        repo = _repo(tmp_path / "repo", files)

        assert _assert_same(Read(repo, tmp_path)) > 4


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
    for corners, prefix in ((CORNERS, "c"), (PROPS_CORNERS, "p")):
        files.update(
            (f"{prefix}_{corner}/{rel}", text)
            for corner, corner_files in corners.items()
            for rel, text in corner_files.items()
            if rel.endswith(cs.EXT_GO)
        )
    return _repo(tmp_path_factory.mktemp("go_props") / "repo", files)


def _rows_on(read: Read, threads: int) -> list[GoDefinitionFile]:
    made = engine_frame.new_engine(threads)
    assert made is not None, "the extension lacks the engine; rebuild the crate"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(engine_frame, "engine", lambda: made)
        return go_engine.go_definition_props(read.index().held, read.paths)


class TestTheRowsAreTheSameEverywhere:
    def test_on_one_thread_two_and_every_core(
        self, corpus_repo: Path, tmp_path: Path
    ) -> None:
        read = Read(corpus_repo, tmp_path)
        one = _rows_on(read, 1)

        assert sum(len(file.rows) for file in one) > 2000
        assert _rows_on(read, 2) == one
        assert _rows_on(read, 0) == one

    def test_reading_them_changes_nothing_else_the_index_holds(
        self, corpus_repo: Path, tmp_path: Path
    ) -> None:
        read = Read(corpus_repo, tmp_path)

        assert read.index(definition_props=True).parts == read.index().parts

    def test_an_index_read_without_them_refuses(
        self, corpus_repo: Path, tmp_path: Path
    ) -> None:
        held = Read(corpus_repo, tmp_path).index(definition_props=False).held

        with pytest.raises(RuntimeError):
            go_engine.go_definition_props(held, [])


class TestTheRulesAreTheSameText:
    def test_the_modifiers_query_is_the_one_python_compiles_for_go(self) -> None:
        # The engine reads the highlights query of the grammar compiled in;
        # Python's parser loader builds Go's from the package's file, which
        # `test_grammar_pins.py` holds equal to it, and cgr adds none.
        expected = highlights_query(L.GO)
        if expected is None:
            pytest.skip("the extension compiles no Go grammar")

        assert parser_loader._highlights_source(L.GO) == expected

    def test_the_rows_carry_the_graphs_names(self) -> None:
        made = engine_frame.engine()
        if made is None or not hasattr(made, "GO_DEFINITION_NAMES"):
            pytest.skip("the extension lacks the Go engine's definition rows")
        names, excluded = made.GO_DEFINITION_NAMES
        held = dict(names)

        assert held.pop("MODULE") == cs.NodeLabel.MODULE
        assert held == {name: getattr(cs, name) for name in held}
        assert {*_DEFINITION_KEYS, *_MODULE_KEYS} <= set(held.values())
        assert frozenset(excluded) == cs.EXCLUDED_KEYWORDS
        assert len(excluded) == len(cs.EXCLUDED_KEYWORDS)
