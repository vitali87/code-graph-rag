"""JS/TS's export tables, handed back from the Rust engine.

docs/reports/PHASE4_JSTS.md, step 6: the fold builds each JS/TS module's
export table from its `export` statements and what its `module.exports`
publishes, its ESM default export and the function a direct
`module.exports = function` exports; right after the fold, those are the run's
own for every module the fold read (`js_ts_engine.hand_back_exports`), before
stage 6's deferred bases and the call pass follow a re-export through them.

The repositories of the re-export, barrel, CommonJS and default-import tests
are held by the recorded answers (`js_ts_recorded.py`). These tests hold that
the tables are the fold's alone, whatever a held updater has of an earlier
run, and that a sync holds every module's, as a fresh index does. JS/TS writes
no EXPORTS or EXPORTS_MODULE row.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping
from contextlib import ExitStack
from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag import js_ts_engine, js_ts_hand_back
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.import_processor import ImportProcessor
from codebase_rag.parsers.js_exports import JsExport
from codebase_rag.tests.js_ts_calls_harness import written_repo
from codebase_rag.tests.js_ts_definitions_corners import FOLD_CORNERS
from codebase_rag.tests.test_esm_default_import_calls import (
    FILES as DEFAULT_IMPORT_FILES,
)
from codebase_rag.tests.test_go_engine_incremental import Synced, _assert_fresh
from codebase_rag.tests.test_incremental_js_module_exports import CASES
from codebase_rag.tests.test_js_namespace_barrel import (
    FILES as NAMESPACE_BARREL_FILES,
)
from codebase_rag.tests.test_ts_barrel_reexport_calls import (
    CHAIN_FILES,
    COMMENT_FILES,
    ISSUE_FILES,
    LOCAL_FILES,
    NEGATIVE_FILES,
    WIDGET_FILES,
)
from codebase_rag.tests.test_ts_reexport_visibility import (
    COMMONJS_FILES,
    NAMESPACE_USER_TS,
    PRIVATE_IMPORT_BARREL_TS,
    ROUTER_TS,
    SHARED_STAR_FILES,
)
from codebase_rag.types_defs import JsTsExport, JsTsIndexParts
from evals.cgr_graph import _StatefulIngestor

L = cs.SupportedLanguage
_PROJECT = "demo"
_INDEX = "index.txt"
# What no module of these repositories exports, so a table holding it was
# not built from their sources.
_MARKER = f"{_PROJECT}.nowhere.marker"
_UNNAMED_EXPORT_FILES = {
    "src/anon.ts": "export default function () {\n  return 1;\n}\n",
    "src/expr.ts": "const base = 40;\n\nexport default base + 2;\n",
    "src/blank.ts": 'export { gone } from "";\n',
    "src/listed.ts": (
        "function first(): number {\n  return 1;\n}\n\n"
        "function last(): number {\n  return 2;\n}\n\n"
        "export { first, /* middle was removed */ last as final };\n"
    ),
}

# The repositories whose tables the call pass and the deferred bases read:
# the barrel tests', the re-export visibility tests', the CommonJS and
# default-import tests', and the fold's corners.
REPOSITORIES: dict[str, Mapping[str, str | bytes]] = {
    "barrel_issue": ISSUE_FILES,
    "barrel_comment": COMMENT_FILES,
    "barrel_chain": CHAIN_FILES,
    "barrel_local": LOCAL_FILES,
    "barrel_negative": NEGATIVE_FILES,
    "barrel_widget": WIDGET_FILES,
    "barrel_unnamed": _UNNAMED_EXPORT_FILES,
    "visibility_private_import": {
        "router.ts": ROUTER_TS,
        "barrel.ts": PRIVATE_IMPORT_BARREL_TS,
        "user.ts": NAMESPACE_USER_TS,
    },
    "visibility_commonjs": COMMONJS_FILES,
    "visibility_shared_star": SHARED_STAR_FILES,
    "default_imports": DEFAULT_IMPORT_FILES,
    "namespace_barrel": NAMESPACE_BARREL_FILES,
    **{
        f"module_exports_{name}": {**exporting, "a.js": importer}
        for name, (exporting, importer) in CASES.items()
    },
    **{f"fold_{name}": files for name, files in FOLD_CORNERS.items()},
}

type _Tables = tuple[
    dict[str, dict[str, tuple[str, str, bool]]], dict[str, str], dict[str, str]
]


@pytest.fixture(autouse=True)
def _parsers() -> None:
    parsers, _queries = load_parsers()
    if not cs.JS_TS_LANGUAGES.issubset(parsers):
        pytest.skip("the JS/TS parsers are not available")


def _updater(repo: Path, scratch: Path) -> GraphUpdater:
    parsers, queries = load_parsers()
    return GraphUpdater(
        ingestor=_StatefulIngestor(),
        repo_path=repo,
        parsers=parsers,
        queries=queries,
        project_name=_PROJECT,
        skip_embeddings=True,
        state_dir=scratch / "state",
        handoff_dir=scratch / "handoffs",
    )


def _tables(updater: GraphUpdater) -> _Tables:
    """The run's export tables, each export with its kind of entry."""
    imports = updater.factory.import_processor
    return (
        {
            module_qn: {
                name: (type(export).__name__, export.target, export.local)
                for name, export in table.items()
            }
            for module_qn, table in imports.js_export_bindings.items()
            if table
        },
        dict(imports.esm_default_exports),
        dict(imports.commonjs_direct_exports),
    )


def _stored(updater: GraphUpdater) -> _StatefulIngestor:
    store = updater.ingestor
    assert isinstance(store, _StatefulIngestor)
    return store


def _handing_back(
    patch: pytest.MonkeyPatch,
    updater: GraphUpdater,
    before: Callable[[ImportProcessor], None],
) -> list[int]:
    """Hand the engine's tables back after `before` has changed the run's:
    how many modules' each time, of the test's own run (`--engine-mode both`
    can index the repository again inside it)."""
    made: list[int] = []
    own = updater.factory.import_processor
    real = js_ts_hand_back.hand_back_exports

    def handed(parts: JsTsIndexParts, imports: ImportProcessor) -> int:
        if imports is not own:
            return real(parts, imports)
        before(imports)
        made.append(real(parts, imports))
        return made[-1]

    patch.setattr(js_ts_hand_back, "hand_back_exports", handed)
    return made


def _stale(imports: ImportProcessor) -> None:
    # What an earlier run of a reused updater may hold of each module: a
    # name it exported then, and a default and direct export it had.
    for module_qn in {*imports.js_export_bindings, *imports.import_mapping}:
        table = imports.js_export_bindings.setdefault(module_qn, {})
        table["stale"] = JsExport(_MARKER, local=True)
        imports.esm_default_exports[module_qn] = _MARKER
        imports.commonjs_direct_exports[module_qn] = _MARKER


def _indexed(files: Mapping[str, str | bytes], scratch: Path) -> GraphUpdater:
    updater = _updater(written_repo(scratch / "repo", files), scratch)
    updater.run(force=True)
    return updater


class TestTheRunsExportTablesAreTheEngines:
    @pytest.mark.parametrize(
        "name", ["barrel_issue", "barrel_local", "visibility_commonjs"]
    )
    def test_entries_no_module_exports_are_dropped(
        self, name: str, tmp_path: Path
    ) -> None:
        plain = _indexed(REPOSITORIES[name], tmp_path / "plain")
        updater = _updater(plain.repo_path, tmp_path / "stale")
        with pytest.MonkeyPatch.context() as patch:
            made = _handing_back(patch, updater, _stale)
            updater.run(force=True)

        # Handed back once, for every JS/TS module the fold read.
        assert len(made) == 1
        assert made[0] >= 1
        assert _MARKER not in repr(_tables(updater))
        assert _tables(updater) == _tables(plain)
        found, expected = _stored(updater), _stored(plain)
        assert found.keyed_edges == expected.keyed_edges
        assert found.edge_props == expected.edge_props

    def test_the_tables_hold_every_kind_of_export(self, tmp_path: Path) -> None:
        # A local, a re-exported and a namespace export, a property
        # destructured from another module's object, an ESM default and a
        # direct CommonJS export.
        files = {
            **ISSUE_FILES,
            **FOLD_CORNERS["bases_through_export_assignments"],
            **{f"cjs/{path}": text for path, text in CASES["direct_named"][0].items()},
        }

        exports, defaults, direct = _tables(_indexed(files, tmp_path))

        kinds = {
            (kind, local)
            for table in exports.values()
            for kind, _, local in table.values()
        }
        assert kinds == {
            ("JsExport", True),
            ("JsExport", False),
            ("JsNamespaceExport", False),
            ("JsMemberExport", False),
        }
        assert (
            defaults[f"{_PROJECT}.src.lib.math.mul"]
            == f"{_PROJECT}.src.lib.math.mul.mul"
        )
        assert direct == {f"{_PROJECT}.cjs.m": f"{_PROJECT}.cjs.m.f"}

    def test_js_ts_writes_no_exports_rows(self, tmp_path: Path) -> None:
        # The plan's step 6 names EXPORTS and EXPORTS_MODULE rows: a run
        # writes them for C++'s module exports alone.
        files = {
            path: text
            for name in ("barrel_issue", "visibility_commonjs", "default_imports")
            for path, text in REPOSITORIES[name].items()
        }

        store = _stored(_indexed(files, tmp_path))

        relationships = {edge[2] for edge in store.keyed_edges}
        assert cs.RelationshipType.CALLS in relationships
        assert cs.RelationshipType.EXPORTS not in relationships
        assert cs.RelationshipType.EXPORTS_MODULE not in relationships


class TestTheTablesAreTheFoldsAlone:
    def test_a_run_holds_what_the_fold_names(self, tmp_path: Path) -> None:
        # Every module of the fold exports the marker alone, as no pass of
        # Python's could name it.
        repo = written_repo(tmp_path / "repo", dict(LOCAL_FILES))
        marker = {"marker": JsTsExport(_MARKER, str(cs.JsExportKind.LOCAL))}
        with pytest.MonkeyPatch.context() as patch:
            rust = _updater(repo, tmp_path / "rust")
            real = js_ts_hand_back.hand_back

            def marking(
                parts: JsTsIndexParts,
                reparsed: Collection[str],
                into: js_ts_hand_back.JsTsTables,
            ) -> None:
                # `--engine-mode both` indexes the repository twice more
                # inside the run, with updaters of its own.
                if into.imports is rust.factory.import_processor:
                    files = [folded._replace(exports=marker) for folded in parts.files]
                    parts = parts._replace(files=files)
                real(parts, reparsed, into)

            patch.setattr(js_ts_hand_back, "hand_back", marking)
            rust.run(force=True)
        exports, _defaults, _direct = _tables(rust)

        assert exports
        assert all(
            table == {"marker": ("JsExport", _MARKER, True)}
            for table in exports.values()
        )


# A barrel's source a sync edits, beside a CommonJS module and an ESM
# default export no re-parsed file reaches.
SYNCED = {
    **ISSUE_FILES,
    "cjs/m.js": "module.exports = function f() {\n  return 1;\n};\n",
    "esm/d.ts": "export default function shown(): number {\n  return 1;\n}\n",
}
SYNC_EDIT = {
    "src/lib/math/add.ts": (
        "export function add(a: number, b: number): number {\n  return a + b;\n}\n"
        "function sum(a: number, b: number): number {\n  return a + b;\n}\n"
        "export { sum as total };\n"
    ),
}


class TestASyncHoldsEveryModulesTables:
    @pytest.mark.parametrize("held", [False, True], ids=["new_updater", "held"])
    def test_the_tables_are_a_fresh_index_s(self, held: bool, tmp_path: Path) -> None:
        # The engine reads every JS/TS file on every run, so a sync's tables
        # are a fresh index's, a module no re-parsed file reaches included.
        repo = written_repo(tmp_path / "repo", SYNCED)
        with ExitStack() as held_open:
            synced = Synced(repo, tmp_path / "run", held_open if held else None)
            written_repo(repo, SYNC_EDIT)
            synced.run()
            assert synced.held is not None
            tables = _tables(synced.held)
            _assert_fresh(synced, tmp_path / "fresh_graph")
        fresh = _updater(repo, tmp_path / "fresh")
        fresh.run(force=True)

        assert tables == _tables(fresh)
        exports, defaults, direct = tables
        assert exports[f"{_PROJECT}.src.lib.math.add"]["total"] == (
            "JsExport",
            f"{_PROJECT}.src.lib.math.add.sum",
            True,
        )
        assert defaults[f"{_PROJECT}.esm.d"] == f"{_PROJECT}.esm.d.shown"
        assert direct[f"{_PROJECT}.cjs.m"] == f"{_PROJECT}.cjs.m.f"


class TestWhenTheTablesAreHandedBack:
    def test_a_resolution_file_that_changed_since_the_walk_is_named(self) -> None:
        walked = {"package.json": "bbbb", "tsconfig.json": "cccc"}

        assert js_ts_engine.resolution_reads_changed(
            [("package.json", "aaaa"), ("tsconfig.json", "cccc")], walked
        ) == ["package.json"]

    def test_unrelated_scoped_reingest_skips_js_ts_fold(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        repo = written_repo(
            tmp_path / "repo",
            {
                **ISSUE_FILES,
                "main.py": "def run() -> int:\n    return 1\n",
            },
        )
        updater = _updater(repo, tmp_path / "state")
        updater.run(force=True)

        handed: list[js_ts_hand_back.JsTsTables] = []
        real = js_ts_hand_back.hand_back

        def recording(
            parts: JsTsIndexParts,
            reparsed: Collection[str],
            into: js_ts_hand_back.JsTsTables,
        ) -> None:
            if into.imports is updater.factory.import_processor:
                handed.append(into)
            real(parts, reparsed, into)

        monkeypatch.setattr(js_ts_hand_back, "hand_back", recording)
        (repo / "main.py").write_text(
            "def run() -> int:\n    return 2\n", encoding=cs.ENCODING_UTF8
        )
        report = updater.reingest(["main.py"])

        assert report.reparsed == ("main.py",)
        assert handed == []
