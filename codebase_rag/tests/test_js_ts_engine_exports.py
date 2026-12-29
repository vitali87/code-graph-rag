"""JS/TS's export tables handed back from the Rust engine in place of Python's.

docs/reports/PHASE4_JSTS.md, step 6: under the family's preview, the fold
builds each JS/TS module's export table, as the imports pass fills it from
its `export` statements and what its `module.exports` publishes, its ESM
default export and the function a direct `module.exports = function`
exports; right after the fold, those replace what pass 2 recorded for every
module the fold read (`js_ts_engine.hand_back_exports`), before stage 6's
deferred bases and the call pass follow a re-export through them.

These tests index the repositories of the re-export, barrel, CommonJS and
default-import tests on Python and under the preview with Python's own
tables emptied, or holding entries no module exports, just before the
hand-back: the run's tables, its stored graph and the project index
hand-off it writes are Python's, so they come from the engine's tables
alone. A run whose files the engine read otherwise than pass 2 parsed them,
or named otherwise, keeps Python's tables; a sync holds every module's, as a
fresh index does; without the preview nothing is handed back. JS/TS writes
no EXPORTS or EXPORTS_MODULE row on either engine.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping
from contextlib import ExitStack
from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag import index_engine, js_ts_engine
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.index_engine import parse_index_engine
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.import_processor import ImportProcessor
from codebase_rag.parsers.js_ts.reexports import JsExport
from codebase_rag.tests.test_esm_default_import_calls import (
    FILES as DEFAULT_IMPORT_FILES,
)
from codebase_rag.tests.test_go_engine_incremental import (
    Synced,
    _assert_engines_agree,
)
from codebase_rag.tests.test_incremental_js_module_exports import CASES
from codebase_rag.tests.test_js_namespace_barrel import (
    FILES as NAMESPACE_BARREL_FILES,
)
from codebase_rag.tests.test_js_ts_engine_definition_props import FOLD_CORNERS, _repo
from codebase_rag.tests.test_js_ts_engine_definition_rows import _Recording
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

L = cs.SupportedLanguage
_PROJECT = "demo"
# Every language of the family on Rust, which the preview allows.
_SELECTION = ",".join(f"{language}=rust" for language in sorted(cs.JS_TS_LANGUAGES))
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


def _updater(repo: Path, scratch: Path, spec: str) -> GraphUpdater:
    parsers, queries = load_parsers()
    return GraphUpdater(
        ingestor=_Recording(),
        repo_path=repo,
        parsers=parsers,
        queries=queries,
        project_name=_PROJECT,
        skip_embeddings=True,
        state_dir=scratch / "state",
        index_engine=parse_index_engine(spec),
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


def _index_text(scratch: Path) -> str:
    return (scratch / "handoffs" / _INDEX).read_text(encoding=cs.ENCODING_UTF8)


def _store(updater: GraphUpdater) -> _Recording:
    store = updater.ingestor
    assert isinstance(store, _Recording)
    return store


class HandBacks:
    """The hand-backs of the test's own run: `--engine-mode both` indexes a
    repository twice more inside it, with updaters of its own."""

    def __init__(self) -> None:
        self.imports: ImportProcessor | None = None
        self.modules: list[int] = []


def _handing_back(
    patch: pytest.MonkeyPatch,
    updater: GraphUpdater,
    before: Callable[[ImportProcessor], None],
) -> HandBacks:
    """Hand the engine's tables back after `before` has changed the run's."""
    made = HandBacks()
    made.imports = updater.factory.import_processor
    real = js_ts_engine.hand_back_exports

    def handed(parts: JsTsIndexParts, imports: ImportProcessor) -> int:
        if imports is made.imports:
            before(imports)
            made.modules.append(real(parts, imports))
            return made.modules[-1]
        return real(parts, imports)

    patch.setattr(js_ts_engine, "hand_back_exports", handed)
    return made


def _emptied(imports: ImportProcessor) -> None:
    imports.js_export_bindings.clear()
    imports.esm_default_exports.clear()
    imports.commonjs_direct_exports.clear()


def _stale(imports: ImportProcessor) -> None:
    # What an earlier run of a reused updater may hold of each module: a
    # name it exported then, and a default and direct export it had.
    for module_qn in {*imports.js_export_bindings, *imports.import_mapping}:
        table = imports.js_export_bindings.setdefault(module_qn, {})
        table["stale"] = JsExport(_MARKER, local=True)
        imports.esm_default_exports[module_qn] = _MARKER
        imports.commonjs_direct_exports[module_qn] = _MARKER


def _indexed_both_ways(
    files: Mapping[str, str | bytes],
    scratch: Path,
    before: Callable[[ImportProcessor], None],
) -> tuple[GraphUpdater, GraphUpdater, HandBacks]:
    """`files` indexed on Python, then under the preview with `before`
    changing the run's tables just before the hand-back."""
    repo = _repo(scratch / "repo", dict(files))
    python = _updater(repo, scratch / "python", L.PYTHON)
    python.run(force=True)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(index_engine, "PREVIEW", cs.JS_TS_LANGUAGES)
        rust = _updater(repo, scratch / "rust", _SELECTION)
        made = _handing_back(patch, rust, before)
        rust.run(force=True)
    return python, rust, made


class TestTheRunsExportTablesAreTheEngines:
    @pytest.mark.parametrize("name", sorted(REPOSITORIES))
    def test_on_each_repository_with_pythons_tables_emptied(
        self, name: str, tmp_path: Path
    ) -> None:
        python, rust, made = _indexed_both_ways(REPOSITORIES[name], tmp_path, _emptied)

        # Handed back once, for every JS/TS module the fold read.
        assert len(made.modules) == 1
        assert made.modules[0] >= 1
        assert _tables(rust) == _tables(python)
        assert _store(rust).stored() == _store(python).stored()
        assert _index_text(tmp_path / "rust") == _index_text(tmp_path / "python")

    @pytest.mark.parametrize(
        "name", ["barrel_issue", "barrel_local", "visibility_commonjs"]
    )
    def test_python_s_entries_no_module_exports_are_dropped(
        self, name: str, tmp_path: Path
    ) -> None:
        python, rust, _made = _indexed_both_ways(REPOSITORIES[name], tmp_path, _stale)

        assert _MARKER not in repr(_tables(rust))
        assert _tables(rust) == _tables(python)
        assert _store(rust).stored() == _store(python).stored()

    def test_the_tables_hold_every_kind_of_export(self, tmp_path: Path) -> None:
        # The repositories hold a local, a re-exported and a namespace
        # export, a property destructured from another module's object, an ESM
        # default and a direct CommonJS export.
        files = {
            **ISSUE_FILES,
            **FOLD_CORNERS["bases_through_export_assignments"],
            **{f"cjs/{path}": text for path, text in CASES["direct_named"][0].items()},
        }
        _python, rust, _made = _indexed_both_ways(files, tmp_path, _emptied)

        exports, defaults, direct = _tables(rust)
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

    def test_js_ts_writes_no_exports_rows_on_either_engine(
        self, tmp_path: Path
    ) -> None:
        # The plan's step 6 names EXPORTS and EXPORTS_MODULE rows: pass 2
        # writes them for C++'s module exports alone, so the engine has none
        # to write for JS/TS either.
        files = {
            path: text
            for name in ("barrel_issue", "visibility_commonjs", "default_imports")
            for path, text in REPOSITORIES[name].items()
        }
        python, rust, _made = _indexed_both_ways(files, tmp_path, _emptied)

        for store in (_store(python), _store(rust)):
            relationships = {edge[2] for edge in store.keyed_edges}
            assert cs.RelationshipType.CALLS in relationships
            assert cs.RelationshipType.EXPORTS not in relationships
            assert cs.RelationshipType.EXPORTS_MODULE not in relationships


def _marked(parts: JsTsIndexParts, apart: str) -> JsTsIndexParts:
    """The fold's parts with every module exporting the marker alone, and,
    by `apart`, read otherwise than pass 2 parsed the files."""
    marker = {"marker": JsTsExport(_MARKER, str(cs.JsExportKind.LOCAL))}
    files = [folded._replace(exports=marker) for folded in parts.files]
    first = files[0]
    match apart:
        case "unreadable":
            return parts._replace(files=files, unreadable=("gone.ts",))
        case "edited":
            edited = first.file._replace(digest="0" * 32)
            files[0] = first._replace(file=edited)
        case "named_otherwise":
            files[0] = first._replace(module_qn=f"{_PROJECT}.elsewhere")
    return parts._replace(files=files)


class TestARunReadApartKeepsPythonsTables:
    @pytest.mark.parametrize("apart", ["unreadable", "edited", "named_otherwise"])
    def test_the_tables_are_pythons(self, apart: str, tmp_path: Path) -> None:
        tables = self._tables_with_the_fold_marked(apart, tmp_path)

        assert _MARKER not in repr(tables)

    def test_a_run_read_as_pass_2_parsed_takes_the_engines(
        self, tmp_path: Path
    ) -> None:
        exports, _defaults, _direct = self._tables_with_the_fold_marked(
            "as_read", tmp_path
        )

        assert exports
        assert all(
            table == {"marker": ("JsExport", _MARKER, True)}
            for table in exports.values()
        )

    @staticmethod
    def _tables_with_the_fold_marked(apart: str, scratch: Path) -> _Tables:
        repo = _repo(scratch / "repo", dict(LOCAL_FILES))
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(index_engine, "PREVIEW", cs.JS_TS_LANGUAGES)
            rust = _updater(repo, scratch / "rust", _SELECTION)
            marking = _marking(
                js_ts_engine.js_ts_index, rust.factory.import_processor, apart
            )
            patch.setattr(js_ts_engine, "js_ts_index", marking)
            rust.run(force=True)
        return _tables(rust)


def _marking[**P](
    real: Callable[P, JsTsIndexParts], own: ImportProcessor, apart: str
) -> Callable[P, JsTsIndexParts]:
    """The fold, its parts `_marked` for the run whose import processor is
    `own`: `--engine-mode both` indexes the repository twice more inside the
    run, with updaters of its own."""
    signature = inspect.signature(real)

    def folded(*args: P.args, **kwargs: P.kwargs) -> JsTsIndexParts:
        parts = real(*args, **kwargs)
        imports = signature.bind(*args, **kwargs).arguments["imports"]
        return _marked(parts, apart) if imports is own else parts

    return folded


@pytest.fixture
def previewed(monkeypatch: pytest.MonkeyPatch) -> None:
    # The family runs on Rust only under its preview.
    monkeypatch.setattr(index_engine, "PREVIEW", cs.JS_TS_LANGUAGES)


# A barrel's source a sync edits, beside a CommonJS module and an ESM
# default export no re-parsed file reaches.
_SYNCED = {
    **ISSUE_FILES,
    "cjs/m.js": "module.exports = function f() {\n  return 1;\n};\n",
    "esm/d.ts": "export default function shown(): number {\n  return 1;\n}\n",
}
_SYNC_EDIT = {
    "src/lib/math/add.ts": (
        "export function add(a: number, b: number): number {\n  return a + b;\n}\n"
        "function sum(a: number, b: number): number {\n  return a + b;\n}\n"
        "export { sum as total };\n"
    ),
}


class TestASyncHoldsEveryModulesTables:
    @pytest.mark.parametrize("held", [False, True], ids=["new_updater", "held"])
    def test_the_tables_are_a_fresh_index_s(
        self, held: bool, tmp_path: Path, previewed: None
    ) -> None:
        # The engine reads every JS/TS file on every run, so a sync's tables
        # are a fresh index's, a module no re-parsed file reaches included,
        # where Python's sync holds what it re-parsed and restored; the graph
        # is Python's sync's all the same.
        repo = _repo(tmp_path / "repo", _SYNCED)
        with ExitStack() as held_open:
            opened = held_open if held else None
            python = Synced(repo, tmp_path / "python", opened, spec=L.PYTHON)
            rust = Synced(repo, tmp_path / "rust", opened, spec=_SELECTION)
            for rel, text in _SYNC_EDIT.items():
                (repo / rel).write_text(text, encoding=cs.ENCODING_UTF8)
            for synced in (python, rust):
                synced.run()
            assert rust.held is not None
            tables = _tables(rust.held)
            _assert_engines_agree(python, rust)
        fresh = _updater(repo, tmp_path / "fresh", L.PYTHON)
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


class TestWithoutThePreview:
    def test_nothing_is_handed_back(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(index_engine, "PREVIEW", frozenset())
        handed: list[JsTsIndexParts] = []

        def recorded(parts: JsTsIndexParts, imports: ImportProcessor) -> int:
            handed.append(parts)
            return 0

        monkeypatch.setattr(js_ts_engine, "hand_back_exports", recorded)
        updater = _updater(_repo(tmp_path / "repo", ISSUE_FILES), tmp_path, L.PYTHON)
        updater.run(force=True)

        assert handed == []
        assert _tables(updater)[0]


class TestHandBackGuardsAndScopedSkip:
    def test_unchanged_file_digest_drift_and_resolution_change_withhold_hand_back(
        self, tmp_path: Path, previewed: None
    ) -> None:
        repo = _repo(tmp_path / "repo", ISSUE_FILES)
        updater = _updater(repo, tmp_path / "state", _SELECTION)
        updater.run(force=True)
        parts = updater.js_ts_engine_index
        assert parts is not None
        modules = updater.factory.definition_processor.module_qn_to_file_path
        matching = {folded.file.path: folded.file.digest for folded in parts.files}

        assert js_ts_engine.exports_read_as_pass_2(
            parts, {}, modules, repo, judged=matching, resolution_changed=False
        )
        # Drift on an unchanged file pass 2 did not reparse withholds hand-back.
        drifted = {**matching, parts.files[0].file.path: "0" * 32}
        assert not js_ts_engine.exports_read_as_pass_2(
            parts, {}, modules, repo, judged=drifted, resolution_changed=False
        )
        # Missing judged digest for an unchanged file also withholds hand-back.
        incomplete = {
            k: v for k, v in matching.items() if k != parts.files[0].file.path
        }
        assert not js_ts_engine.exports_read_as_pass_2(
            parts, {}, modules, repo, judged=incomplete, resolution_changed=False
        )
        # Changed resolution input withholds hand-back even when source hashes match.
        assert not js_ts_engine.exports_read_as_pass_2(
            parts, {}, modules, repo, judged=matching, resolution_changed=True
        )
        assert js_ts_engine.resolution_reads_changed(
            [("package.json", "aaaa")], {"package.json": "bbbb"}
        ) == ["package.json"]

    def test_unrelated_scoped_reingest_skips_js_ts_fold(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, previewed: None
    ) -> None:
        repo = _repo(
            tmp_path / "repo",
            {
                **ISSUE_FILES,
                "main.py": "def run() -> int:\n    return 1\n",
            },
        )
        updater = _updater(repo, tmp_path / "state", _SELECTION)
        updater.run(force=True)

        calls: list[Path] = []
        real_index = js_ts_engine.js_ts_index
        signature = inspect.signature(real_index)

        def recording(*args: object, **kwargs: object) -> JsTsIndexParts:
            bound = signature.bind(*args, **kwargs)
            if bound.arguments["imports"] is updater.factory.import_processor:
                calls.append(bound.arguments["repo_path"])
            return real_index(*args, **kwargs)

        monkeypatch.setattr(js_ts_engine, "js_ts_index", recording)
        (repo / "main.py").write_text(
            "def run() -> int:\n    return 2\n", encoding=cs.ENCODING_UTF8
        )
        report = updater.reingest(["main.py"])

        assert report.reparsed == ("main.py",)
        assert calls == []
