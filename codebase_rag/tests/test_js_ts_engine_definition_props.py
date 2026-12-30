"""What the engine reads of JavaScript's and TypeScript's definitions, and how a
run takes it (docs/reports/PHASE4_JSTS.md, step 4).

What it reads is held by the recorded answers (`js_ts_recorded.py`): these
tests hold that it reads the same on one thread, two and every core, that the
names it writes by are the graph's own (`constants`), and that a run, a
re-ingest and one that stops half way write what it read.
"""

from __future__ import annotations

import ast
import hashlib
import inspect
import random
from collections.abc import Callable
from pathlib import Path

import pytest
from tree_sitter import Language

from codebase_rag import constants as cs
from codebase_rag import engine_frame, js_ts_engine, parser_loader
from codebase_rag.constants import ast_js
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.class_ingest.base_targets import base_target_kinds
from codebase_rag.tests.js_ts_calls_harness import (
    PROJECT,
    Folded,
    JsTsRows,
    written_repo,
)
from codebase_rag.tests.js_ts_definitions_corners import (
    CORNERS,
    MEMBERS,
    corpus_files,
)
from codebase_rag.types_defs import (
    JsTsClaim,
    JsTsIndexParts,
    PropertyDict,
    PropertyValue,
)
from evals.cgr_graph import _StatefulIngestor

L = cs.SupportedLanguage
_SEED = 4074


@pytest.fixture(scope="module")
def corpus(tmp_path_factory: pytest.TempPathFactory) -> Folded:
    root = tmp_path_factory.mktemp("js_ts_props")
    files: dict[str, str | bytes] = dict(corpus_files(random.Random(_SEED)))
    files.update(
        (f"c_{corner}/{rel}", data)
        for corner, corner_files in CORNERS.items()
        for rel, data in corner_files.items()
    )
    return Folded(written_repo(root / "repo", files), root, MEMBERS)


def _unlinked(parts: JsTsIndexParts) -> JsTsIndexParts:
    """The fold without its handles, which each fold makes its own of: that
    for the call pass, and that of its rows, each file's of which are made
    here."""
    rows = [
        JsTsRows(
            file.path,
            file.nodes,
            file.updates,
            file.relationships,
            file.digest,
            file.pending,
        )
        for file in parts.rows
    ]
    return parts._replace(linked=None, rows=rows)


class TestTheReadIsTheSameEverywhere:
    def test_on_one_thread_two_and_every_core(self, corpus: Folded) -> None:
        one = _unlinked(corpus.again(1))

        # 9,554 rows since #3958's consolidation of the suite; the floor sits
        # some 13% under them.
        assert sum(len(file.nodes) for file in one.rows) > 8300
        assert _unlinked(corpus.again(2)) == one
        assert _unlinked(corpus.again(0)) == one

    def test_each_file_carries_the_md5_of_the_bytes_read(self, corpus: Folded) -> None:
        written = sorted(
            path.relative_to(corpus.repo).as_posix()
            for path in corpus.repo.rglob("*")
            if path.is_file()
        )
        files = [folded.file for folded in corpus.parts.files]

        assert sorted(file.path for file in files) == written
        for file in files:
            data = (corpus.repo / file.path).read_bytes()
            assert file.digest == hashlib.md5(data, usedforsecurity=False).hexdigest()

    def test_a_file_that_cannot_be_read_reads_as_none(self, tmp_path: Path) -> None:
        repo = written_repo(tmp_path / "repo", {"a.ts": "function f() {}\n"})
        claims = [
            JsTsClaim("a.ts", L.TS, f"{PROJECT}.a"),
            JsTsClaim("gone.ts", L.TS, f"{PROJECT}.gone"),
            JsTsClaim("a.ts", L.PYTHON, f"{PROJECT}.a"),
        ]

        found = js_ts_engine.js_ts_read(repo, claims)

        assert [file is None for file in found] == [False, True, True]


class TestTheRulesAreTheSameText:
    def test_the_modifiers_queries_are_the_ones_python_compiles(self) -> None:
        made = engine_frame.engine()
        if made is None or not hasattr(made, "JS_TS_DEFINITION_NAMES"):
            pytest.skip("the extension lacks the JS/TS engine")
        _names, highlights = made.JS_TS_DEFINITION_NAMES
        # Python reads the modifiers from each grammar's own query file,
        # which a base install (no `treesitter-full` extra) does not ship:
        # there Python parses no JS/TS file, so it has no modifiers to hold
        # the engine's to.
        parsers, _queries = parser_loader.load_parsers()
        if any(language not in parsers for language in (L.JS, L.TS, L.TSX)):
            pytest.skip("the JS/TS grammars are not installed")

        assert dict(highlights) == {
            language: parser_loader._highlights_source(language)
            for language in (L.JS, L.TS, L.TSX)
        }

    def test_the_rows_carry_the_graphs_names(self) -> None:
        made = engine_frame.engine()
        if made is None or not hasattr(made, "JS_TS_DEFINITION_NAMES"):
            pytest.skip("the extension lacks the JS/TS engine")
        names, _highlights = made.JS_TS_DEFINITION_NAMES

        assert dict(names) == {name: getattr(cs, name) for name, _value in names}

    def test_the_bases_are_named_by_pythons_tables(self) -> None:
        made = engine_frame.engine()
        if made is None or not hasattr(made, "JS_TS_BASE_NAMES"):
            pytest.skip("the extension lacks the JS/TS fold")
        global_classes, labels, builtin = made.JS_TS_BASE_NAMES

        assert frozenset(global_classes) == cs.JS_GLOBAL_CLASS_NAMES
        assert frozenset(labels) == {
            str(kind) for kind in base_target_kinds(cs.SupportedLanguage.JS)
        }
        assert builtin == cs.BUILTIN_PREFIX

    def test_every_node_kind_and_field_ast_js_names_is_the_engines(self) -> None:
        # Each value `constants/ast_js.py` names that a JS/TS grammar has as
        # a named node kind or a field, and each `TS_` one it has as a
        # token, is one of the engine's constants.
        made = engine_frame.engine()
        if made is None or not hasattr(made, "JS_TS_NODE_KINDS"):
            pytest.skip("the extension lacks the JS/TS engine")
        javascript = pytest.importorskip("tree_sitter_javascript")
        typescript = pytest.importorskip("tree_sitter_typescript")
        grammars = [
            Language(javascript.language()),
            Language(typescript.language_typescript()),
            Language(typescript.language_tsx()),
        ]
        kinds, tokens, fields = set(), set(), set()
        for name in _module_names():
            for value in _string_values(name):
                if any(grammar.id_for_node_kind(value, True) for grammar in grammars):
                    kinds.add(value)
                elif name.startswith("TS_") and any(
                    grammar.id_for_node_kind(value, False) for grammar in grammars
                ):
                    tokens.add(value)
                if any(grammar.field_id_for_name(value) for grammar in grammars):
                    fields.add(value)

        assert len(kinds) > 60
        assert tokens
        assert len(fields) > 10
        assert kinds <= set(made.JS_TS_NODE_KINDS)
        assert tokens <= set(made.JS_TS_TOKENS)
        assert fields <= set(made.JS_TS_FIELDS)


def _module_names() -> list[str]:
    """The names `constants/ast_js.py` assigns, its imports left out."""
    tree = ast.parse(Path(ast_js.__file__).read_text(encoding=cs.ENCODING_UTF8))
    return [
        target.id
        for node in tree.body
        if isinstance(node, ast.Assign | ast.AnnAssign)
        for target in (node.targets if isinstance(node, ast.Assign) else [node.target])
        if isinstance(target, ast.Name)
    ]


def _string_values(name: str) -> list[str]:
    """The strings `ast_js` binds `name` to: itself, or a collection's."""
    value = getattr(ast_js, name)
    if isinstance(value, str):
        return [value]
    if isinstance(value, frozenset | set | tuple | list):
        return [item for item in value if isinstance(item, str)]
    return []


def _index(
    repo: Path, scratch: Path, store: _StatefulIngestor | None = None
) -> tuple[GraphUpdater, _StatefulIngestor]:
    parsers, queries = load_parsers()
    if not cs.JS_TS_LANGUAGES <= set(parsers):
        pytest.skip("the JS/TS parsers are not available")
    store = store or _StatefulIngestor()
    updater = GraphUpdater(
        ingestor=store,
        repo_path=repo,
        parsers=parsers,
        queries=queries,
        project_name=PROJECT,
        skip_embeddings=True,
        state_dir=scratch,
    )
    updater.run(force=True)
    return updater, store


def _nodes(store: _StatefulIngestor) -> dict[tuple[str, str], PropertyDict]:
    """The store's nodes but the time each run synced at."""
    return {
        (label, str(uid)): {
            key: value for key, value in props.items() if key != cs.KEY_LAST_SYNCED_AT
        }
        for (label, uid), props in store.nodes.items()
    }


class TestARunTakesWhatTheEngineRead:
    def test_a_file_made_during_the_run_is_the_next_runs(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # `./fmt.js` names no file when the engine reads what the specifiers
        # name, only `fmt/index.js`, and the import is marked so. A `fmt.js`
        # made once the files are read must leave the mark, and what call
        # resolution makes of it, as they were.
        repo = written_repo(
            tmp_path / "repo",
            {
                "fmt/index.js": "export function trim(s) { return s.trim(); }\n",
                "a.js": (
                    "import { trim } from './fmt.js';\n"
                    "export function run(s) { return trim(s); }\n"
                ),
            },
        )
        left_alone, stored = _index(repo, tmp_path / "left_alone")
        hand_back = GraphUpdater._hand_back_go_index

        def making(updater: GraphUpdater) -> None:
            (repo / "fmt.js").write_bytes(b"export const other = 1;\n")
            hand_back(updater)

        monkeypatch.setattr(GraphUpdater, "_hand_back_go_index", making)

        made, store = _index(repo, tmp_path / "made")

        for run in (left_alone, made):
            missing = run.factory.import_processor._js_missing_file_modules
            assert missing == {f"{PROJECT}.fmt"}
        assert _nodes(store) == _nodes(stored)
        assert store.edge_props == stored.edge_props
        assert store.keyed_edges == stored.keyed_edges

    def test_a_reingest_folds_its_walk(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # A retained updater keeps every file an earlier run parsed in
        # `_parsed_files` (#3989 review). The fold names every module of the
        # repository, so a one-file re-ingest hands it the re-ingest's own
        # walk, each file once and as it is now on disk (with `b.js`, deleted
        # since, omitted, #3992 review); and it builds rows for the file the
        # re-ingest re-parses alone.
        repo = written_repo(
            tmp_path / "repo",
            {
                "a.js": "export function a() {}\n",
                "b.js": "export function b() {}\n",
                "c.ts": "export const c = 1;\n",
            },
        )
        updater, _store = _index(repo, tmp_path / "state")
        assert updater.js_ts_engine_files is not None
        assert len(updater.js_ts_engine_files) == 3
        fold = js_ts_engine.js_ts_index
        signature = inspect.signature(fold)
        claimed: list[tuple[list[str], list[str]]] = []

        def recording[**P](
            original: Callable[P, JsTsIndexParts],
        ) -> Callable[P, JsTsIndexParts]:
            def run(*args: P.args, **kwargs: P.kwargs) -> JsTsIndexParts:
                bound = signature.bind(*args, **kwargs).arguments
                claimed.append(
                    (
                        sorted(claim.rel_path for claim in bound["claims"]),
                        sorted(bound.get("rows_paths") or ()),
                    )
                )
                return original(*args, **kwargs)

            return run

        monkeypatch.setattr(js_ts_engine, "js_ts_index", recording(fold))
        (repo / "b.js").unlink()
        edited = b"export function a() { return 1; }\n"
        (repo / "a.js").write_bytes(edited)

        updater.reingest([repo / "a.js"])

        # Under `--engine-mode both` a fresh replica re-ingests the same file
        # for the comparison, so the engine may be asked more than once, each
        # time the same.
        assert claimed
        assert all(folded == (["a.js", "c.ts"], ["a.js"]) for folded in claimed), (
            claimed
        )
        files = updater.js_ts_engine_files
        assert files is not None
        digests = {file.path: file.digest for file in files if file is not None}
        assert sorted(digests) == ["a.js", "c.ts"]
        assert digests["a.js"] == hashlib.md5(edited, usedforsecurity=False).hexdigest()

    def test_a_workspace_miss_is_not_kept(self, tmp_path: Path) -> None:
        # Once the file a workspace specifier found none of is made, the next
        # run of the same updater binds the name to it (#3990 review).
        repo = written_repo(
            tmp_path / "repo",
            {
                "packages/pkg/package.json": '{"name": "@demo/pkg"}',
                "packages/pkg/index.js": "export const index = 1;\n",
                "app.js": "import { x } from '@demo/pkg/sub';\nx();\n",
            },
        )
        updater, _store = _index(repo, tmp_path / "state")
        bound = updater.factory.import_processor.import_mapping
        assert bound[f"{PROJECT}.app"] == {"x": "@demo.pkg.sub.x"}
        (repo / "packages/pkg/sub.js").write_text(
            "export const x = () => 1;\n", encoding="utf-8"
        )

        updater.run()

        assert bound[f"{PROJECT}.app"] == {"x": f"{PROJECT}.packages.pkg.sub.x"}

    def test_a_batch_of_requests_reads_each_manifest_once(self, tmp_path: Path) -> None:
        # Asked for one workspace package from every importer, the resolver
        # reads and parses its manifest once (#4003 review).
        importers = [f"app{k}" for k in range(5)]
        repo = written_repo(
            tmp_path / "repo",
            {
                "packages/pkg/package.json": (
                    '{"name": "@demo/pkg", "exports": {"./sub": "./sub.js"}}'
                ),
                "packages/pkg/sub.js": "export const sub = 1;\n",
                **{f"{name}.js": "export const app = 1;\n" for name in importers},
            },
        )
        requests = [
            (f"{name}.js", "@demo/pkg/sub", require)
            for require in (False, True)
            for name in importers
        ]

        resolved = js_ts_engine.js_ts_resolve(repo, PROJECT, requests)

        assert [answer.module_qn for answer in resolved.answers] == [
            f"{PROJECT}.packages.pkg.sub"
        ] * len(requests)
        assert [path for path, _ in resolved.reads] == ["packages/pkg/package.json"]

    def test_stopped_relationship_write_keeps_unreached_files_containment_edges(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # If writing the engine's relationship rows stops partway through,
        # cleanup must still replay Python's held containment edges for every
        # file whose engine relationships had not finished submitting.
        repo = written_repo(
            tmp_path / "repo",
            {
                "a.js": "export function alpha() {}\n",
                "b.js": "export function beta() {}\n",
            },
        )
        store = _StatefulIngestor()
        original = store.ensure_relationship_batch
        failed = False

        def fail_once(
            from_spec: tuple[str, str, PropertyValue],
            rel_type: str,
            to_spec: tuple[str, str, PropertyValue],
            properties: PropertyDict | None = None,
        ) -> None:
            nonlocal failed
            if (
                not failed
                and str(rel_type) == str(cs.RelationshipType.DEFINES)
                and to_spec[2] == f"{PROJECT}.a.alpha"
            ):
                failed = True
                raise RuntimeError("transient flush failure")
            original(from_spec, rel_type, to_spec, properties)

        monkeypatch.setattr(store, "ensure_relationship_batch", fail_once)

        with pytest.raises(RuntimeError, match="transient flush failure"):
            _index(repo, tmp_path / "state", store)

        defines = {
            (edge[1], edge[4])
            for edge in store.keyed_edges
            if edge[2] == str(cs.RelationshipType.DEFINES)
        }
        assert (f"{PROJECT}.a", f"{PROJECT}.a.alpha") in defines
        assert (f"{PROJECT}.b", f"{PROJECT}.b.beta") in defines

    def test_interrupted_rows_are_written_on_the_way_out(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Ctrl+C while the engine's relationship rows are written: the files
        # stay due for their rows, so the interrupted row and those after it
        # are written on the run's way out (CodeRabbit on #3994).
        repo = written_repo(
            tmp_path / "repo",
            {
                "a.js": "export function alpha() {}\n",
                "b.js": "export function beta() {}\n",
            },
        )
        store = _StatefulIngestor()
        original = store.ensure_relationship_batch
        interrupted = False

        def interrupt_once(
            from_spec: tuple[str, str, PropertyValue],
            rel_type: str,
            to_spec: tuple[str, str, PropertyValue],
            properties: PropertyDict | None = None,
        ) -> None:
            nonlocal interrupted
            if (
                not interrupted
                and str(rel_type) == str(cs.RelationshipType.DEFINES)
                and to_spec[2] == f"{PROJECT}.a.alpha"
            ):
                interrupted = True
                raise KeyboardInterrupt("stop writing")
            original(from_spec, rel_type, to_spec, properties)

        monkeypatch.setattr(store, "ensure_relationship_batch", interrupt_once)

        with pytest.raises(KeyboardInterrupt, match="stop writing"):
            _index(repo, tmp_path / "state", store)

        defines = {
            (edge[1], edge[4])
            for edge in store.keyed_edges
            if edge[2] == str(cs.RelationshipType.DEFINES)
        }
        assert (f"{PROJECT}.a", f"{PROJECT}.a.alpha") in defines
        assert (f"{PROJECT}.b", f"{PROJECT}.b.beta") in defines

    def test_deeply_nested_typescript_mixin_extends_does_not_hit_recursion_limit(
        self, tmp_path: Path
    ) -> None:
        # Review on #4003: 1,500 nested mixin calls in TypeScript `extends`
        # must walk iteratively without hitting Python's recursion limit and
        # keep depth-first parent order and source sites.
        depth = 1500
        nested = ("M(" * depth) + "Base" + (")" * depth)
        repo = tmp_path / "repo"
        repo.mkdir()
        (repo / "deep.ts").write_text(
            f"class Base {{}}\n"
            f"class First {{}}\n"
            f"class Second {{}}\n"
            f"class Third {{}}\n"
            f"class Deep extends {nested} {{}}\n"
            f"class Multi extends MixA(MixB(First, Second), Third) {{}}\n",
            encoding="utf-8",
        )
        updater, store = _index(repo, tmp_path / "state")

        inherits = {
            (edge[1], edge[4])
            for edge in store.keyed_edges
            if edge[2] == str(cs.RelationshipType.INHERITS)
        }
        assert (f"{PROJECT}.deep.Deep", f"{PROJECT}.deep.Base") in inherits
        assert updater.factory.definition_processor.class_inheritance[
            f"{PROJECT}.deep.Multi"
        ] == [
            f"{PROJECT}.deep.First",
            f"{PROJECT}.deep.Second",
            f"{PROJECT}.deep.Third",
        ]
