"""Issue #3250: newly introduced unresolved first-party references in structural delta.

`cgr check` and MCP write-tool deltas report broken references the edit
introduces in touched files:
- missing first-party named imports (`from a import gone`, TS `import { gone } from "./w"`),
- missing attributes called on a first-party module object (`a.nothing(2)`, TS `w.nothing()`),
- bare-name calls binding to nothing (`helperr(1)`, TS `padd("y")`), flagged as
  findings when evidence is complete and as hints (`finding=False`) under
  dynamic scope (`exec`, `globals()`, external star imports, JS `eval`/`with`).
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from codebase_rag import constants as cs
from codebase_rag import structural_delta as sd
from codebase_rag.cli import app
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.types_defs import PropertyValue, ResultRow
from evals.cgr_graph import _StatefulIngestor

PROJECT = "un"


def _index(root: Path, files: dict[str, str]) -> tuple[_StatefulIngestor, GraphUpdater]:
    for rel, content in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    store = _StatefulIngestor()
    parsers, queries = load_parsers()
    updater = GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name=PROJECT,
    )
    updater.run(force=True)
    return store, updater


def _observe_edit(
    root: Path,
    store: _StatefulIngestor,
    updater: GraphUpdater,
    writes: dict[str, str],
) -> sd.StructuralDelta:
    bases: dict[str, bytes | None] = {}
    for rel, content in writes.items():
        target = root / rel
        bases[rel] = target.read_bytes() if target.is_file() else None
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")

    def _fetch(
        query: str, params: Mapping[str, PropertyValue] | None = None
    ) -> list[ResultRow]:
        return store.fetch_all(query, dict(params) if params is not None else None)

    paths = sorted(writes)
    return sd.observe(
        _fetch,
        PROJECT,
        paths,
        lambda: updater.reingest(paths),
        repo_root=root,
        base_source=bases.get,
    )


class TestUnresolvedReferencesRepro:
    def test_reports_all_five_python_and_typescript_unresolved_refs(
        self, temp_repo: Path
    ) -> None:
        parsers, _ = load_parsers()
        if cs.SupportedLanguage.TS not in parsers:
            pytest.skip("TypeScript parser not available")
        store, updater = _index(
            temp_repo,
            {
                "a.py": "def helper(x):\n    return x + 1\n",
                "w.ts": "export function pad(s: string): string { return s; }\n",
            },
        )
        delta = _observe_edit(
            temp_repo,
            store,
            updater,
            {
                "b.py": (
                    "import a\n"
                    "from a import helper, gone\n\n"
                    "def use():\n"
                    "    return helperr(1) + a.nothing(2) + gone()\n"
                ),
                "u.ts": (
                    'import { pad, gone } from "./w";\n'
                    'export function show() { return pad("x") + gone() + padd("y"); }\n'
                ),
            },
        )
        refs = delta["unresolved_references"]
        summary = [
            (r["path"], r["kind"], r["name"], r["target"], r["finding"]) for r in refs
        ]
        assert summary == [
            ("b.py", cs.UnresolvedRefKind.IMPORT, "gone", f"{PROJECT}.a", True),
            ("b.py", cs.UnresolvedRefKind.UNKNOWN_NAME, "helperr", None, True),
            (
                "b.py",
                cs.UnresolvedRefKind.MISSING_ATTRIBUTE,
                "a.nothing",
                f"{PROJECT}.a",
                True,
            ),
            ("u.ts", cs.UnresolvedRefKind.IMPORT, "gone", f"{PROJECT}.w", True),
            ("u.ts", cs.UnresolvedRefKind.UNKNOWN_NAME, "padd", None, True),
        ]
        by_name = {r["name"]: r for r in refs}
        assert by_name["helperr"]["suggestion"] == "helper"
        assert by_name["padd"]["suggestion"] == "pad"
        assert sd.has_findings(delta)

    def test_close_match_suggestion_for_misspelled_import_and_attribute(
        self, temp_repo: Path
    ) -> None:
        store, updater = _index(
            temp_repo,
            {
                "pkg/__init__.py": "",
                "pkg/utils.py": "def parse_iso(s):\n    return s\n",
            },
        )
        delta = _observe_edit(
            temp_repo,
            store,
            updater,
            {
                "pkg/use.py": (
                    "from . import utils\n"
                    "from .utils import parse_isoformat\n\n"
                    "def run(s):\n"
                    "    return utils.parse_isoo(s) + parse_isoformat(s)\n"
                )
            },
        )
        by_kind = {r["kind"]: r for r in delta["unresolved_references"]}
        assert by_kind[cs.UnresolvedRefKind.IMPORT]["name"] == "parse_isoformat"
        assert by_kind[cs.UnresolvedRefKind.IMPORT]["suggestion"] == "parse_iso"
        assert (
            by_kind[cs.UnresolvedRefKind.MISSING_ATTRIBUTE]["name"]
            == "utils.parse_isoo"
        )
        assert (
            by_kind[cs.UnresolvedRefKind.MISSING_ATTRIBUTE]["suggestion"] == "parse_iso"
        )
        assert sd.has_findings(delta)

    def test_cli_check_fail_on_found_exits_one_on_unresolved_references(
        self, temp_repo: Path
    ) -> None:
        class _CliStore(_StatefulIngestor):
            def list_projects(self) -> list[str]:
                return [PROJECT]

        (temp_repo / "a.py").write_text(
            "def helper(x):\n    return x + 1\n", encoding="utf-8"
        )
        cli_store = _CliStore()
        parsers, queries = load_parsers()
        GraphUpdater(
            ingestor=cli_store,
            repo_path=temp_repo,
            parsers=parsers,
            queries=queries,
            project_name=PROJECT,
        ).run(force=True)
        subprocess.run(["git", "init", "-q"], cwd=temp_repo, check=True)
        subprocess.run(["git", "add", "-A"], cwd=temp_repo, check=True)
        subprocess.run(
            [
                "git",
                "-c",
                "user.name=t",
                "-c",
                "user.email=t@t",
                "commit",
                "-qm",
                "base",
            ],
            cwd=temp_repo,
            check=True,
        )
        (temp_repo / "b.py").write_text(
            "from a import gone\n\ndef use():\n    return gone()\n",
            encoding="utf-8",
        )

        @contextmanager
        def _fake_connect(batch_size: int | None = None) -> Generator[_CliStore]:
            _ = batch_size
            yield cli_store

        with patch("codebase_rag.cli.connect_memgraph", side_effect=_fake_connect):
            result = CliRunner().invoke(
                app,
                [
                    "check",
                    "--repo-path",
                    str(temp_repo),
                    "--project",
                    PROJECT,
                    "--fail-on-found",
                ],
            )
        assert result.exit_code == 1, result.output
        payload = json.loads(result.stdout)
        assert [r["name"] for r in payload["unresolved_references"]] == ["gone"]


class TestUnresolvedReferencesEdgeCases:
    def test_python_valid_submodules_getattr_shadowing_and_builtins_have_no_findings(
        self, temp_repo: Path
    ) -> None:
        store, updater = _index(
            temp_repo,
            {
                "pkg/__init__.py": "",
                "pkg/sub.py": "def ok():\n    return 1\n",
                "dyn.py": "def __getattr__(name):\n    return lambda: name\n",
                "a.py": "def helper():\n    return 1\n",
            },
        )
        delta = _observe_edit(
            temp_repo,
            store,
            updater,
            {
                "consumer.py": (
                    "from typing import TYPE_CHECKING\n"
                    "import a\n"
                    "import dyn\n"
                    "import pkg\n"
                    "from pkg import sub\n\n"
                    "if TYPE_CHECKING:\n"
                    "    reveal_type(sub)\n\n"
                    "def use(a, items):\n"
                    "    # `a` parameter shadows module `a`, so `a.custom()` is not a module lookup.\n"
                    "    vals = [len(x) for x in items]\n"
                    "    fn = lambda y: sorted(y)\n"
                    "    return a.custom() + dyn.anything() + sub.ok() + pkg.sub.ok() + len(fn(vals))\n"
                )
            },
        )
        assert delta["unresolved_references"] == []
        assert not sd.has_findings(delta)

        # Importing a missing symbol named after the submodule itself STILL reports.
        bad_self_import = _observe_edit(
            temp_repo,
            store,
            updater,
            {"bad_sub.py": "from pkg.sub import sub\n"},
        )
        assert [r["name"] for r in bad_self_import["unresolved_references"]] == ["sub"]
        assert bad_self_import["unresolved_references"][0]["kind"] == (
            cs.UnresolvedRefKind.IMPORT
        )

    def test_preexisting_unresolved_call_is_not_reported_on_unrelated_edit(
        self, temp_repo: Path
    ) -> None:
        store, updater = _index(
            temp_repo,
            {
                "legacy.py": (
                    "def old_broken():\n"
                    "    return missing_fn()\n\n"
                    "def ok():\n"
                    "    return 1\n"
                )
            },
        )
        delta = _observe_edit(
            temp_repo,
            store,
            updater,
            {
                "legacy.py": (
                    "def old_broken():\n"
                    "    return missing_fn()\n\n"
                    "def ok():\n"
                    "    return 2\n"
                )
            },
        )
        assert delta["unresolved_references"] == []
        assert not sd.has_findings(delta)

    def test_dynamic_python_scope_reports_hint_only_without_tripping_has_findings(
        self, temp_repo: Path
    ) -> None:
        store, updater = _index(temp_repo, {"a.py": "x = 1\n"})
        delta = _observe_edit(
            temp_repo,
            store,
            updater,
            {
                "dyn_scope.py": (
                    "def run(code):\n    exec(code)\n    return dynamic_helper()\n"
                )
            },
        )
        assert len(delta["unresolved_references"]) == 1
        ref = delta["unresolved_references"][0]
        assert ref["kind"] == cs.UnresolvedRefKind.UNKNOWN_NAME
        assert ref["name"] == "dynamic_helper"
        assert ref["finding"] is False
        assert not sd.has_findings(delta)

    def test_typescript_reexports_type_imports_and_namespace_attribute_checks(
        self, temp_repo: Path
    ) -> None:
        parsers, _ = load_parsers()
        if cs.SupportedLanguage.TS not in parsers:
            pytest.skip("TypeScript parser not available")
        store, updater = _index(
            temp_repo,
            {
                "core.ts": (
                    "export interface Config { flag: boolean; }\n"
                    "export function formatDate(s: string): string { return s; }\n"
                ),
                "barrel.ts": 'export * from "./core";\n',
            },
        )
        # Valid re-export and type import produce zero findings.
        ok_delta = _observe_edit(
            temp_repo,
            store,
            updater,
            {
                "good.ts": (
                    'import { formatDate, type Config } from "./barrel";\n'
                    'export function run(c: Config) { return formatDate("x"); }\n'
                )
            },
        )
        assert ok_delta["unresolved_references"] == []
        assert not sd.has_findings(ok_delta)

        # Namespace call to a missing export reports missing_attribute + suggestion.
        bad_delta = _observe_edit(
            temp_repo,
            store,
            updater,
            {
                "bad.ts": (
                    'import * as barrel from "./barrel";\n'
                    'export function run() { return barrel.formatDat("x"); }\n'
                )
            },
        )
        assert len(bad_delta["unresolved_references"]) == 1
        ref = bad_delta["unresolved_references"][0]
        assert ref["kind"] == cs.UnresolvedRefKind.MISSING_ATTRIBUTE
        assert ref["name"] == "barrel.formatDat"
        assert ref["suggestion"] == "formatDate"
        assert ref["finding"] is True
        assert sd.has_findings(bad_delta)

    def test_parse_error_suppresses_unresolved_references_for_broken_file(
        self, temp_repo: Path
    ) -> None:
        store, updater = _index(temp_repo, {"a.py": "def ok():\n    return 1\n"})
        delta = _observe_edit(
            temp_repo,
            store,
            updater,
            {"a.py": "def ok(:\n    return broken_call()\n"},
        )
        assert delta["parse_errors"]
        assert delta["unresolved_references"] == []


class TestUnresolvedReferencesReviewRegressions:
    def test_js_var_hoisting_eval_scope_param_defaults_and_default_export(
        self, temp_repo: Path
    ) -> None:
        parsers, _ = load_parsers()
        if (
            cs.SupportedLanguage.JS not in parsers
            or cs.SupportedLanguage.TS not in parsers
        ):
            pytest.skip("JS/TS parsers not available")
        store, updater = _index(
            temp_repo,
            {
                "lib.js": "export default function work() { return 1; }\n",
                "a.mjs": 'export function work() { return 1; }\nexport * from "./b.mjs";\n',
                "b.mjs": 'export * from "./a.mjs";\n',
            },
        )
        delta = _observe_edit(
            temp_repo,
            store,
            updater,
            {
                "hoist.js": (
                    "function run() {\n"
                    "  if (true) { var callback = () => 1; }\n"
                    "  return callback();\n"
                    "}\n"
                    "function blockBad() {\n"
                    "  if (true) { let inner = () => 1; }\n"
                    "  return inner();\n"
                    "}\n"
                ),
                "eval_scope.js": (
                    "function run(code) {\n"
                    "  eval(code);\n"
                    "  return dynamic_helper();\n"
                    "}\n"
                    "function clean() {\n"
                    "  return truly_missing();\n"
                    "}\n"
                ),
                "defaults.ts": (
                    "export function ok(a = () => 1, b = a()) { return b; }\n"
                    "export function bad(value = missing_helper()) { return value; }\n"
                ),
                "bad_default.js": (
                    'import { work } from "./lib.js";\n'
                    "export function run() { return work(); }\n"
                ),
                "ok_default.js": (
                    'import work from "./lib.js";\n'
                    "export function run() { return work(); }\n"
                ),
                "cyclic_use.mjs": (
                    'import * as a from "./a.mjs";\n'
                    'import * as b from "./b.mjs";\n'
                    "export function run() { return a.work() + b.work() + b.nope(); }\n"
                ),
                "missing_rel.ts": (
                    'import { start } from "./missing.js";\n'
                    'import { ext } from "third-party-pkg";\n'
                    "export function run() { return start() + ext(); }\n"
                ),
            },
        )
        refs = delta["unresolved_references"]
        summary = [(r["path"], r["kind"], r["name"], r["finding"]) for r in refs]
        assert ("hoist.js", cs.UnresolvedRefKind.UNKNOWN_NAME, "inner", True) in summary
        assert not any(r["name"] == "callback" for r in refs)
        assert (
            "eval_scope.js",
            cs.UnresolvedRefKind.UNKNOWN_NAME,
            "dynamic_helper",
            False,
        ) in summary
        assert (
            "eval_scope.js",
            cs.UnresolvedRefKind.UNKNOWN_NAME,
            "truly_missing",
            True,
        ) in summary
        assert (
            "defaults.ts",
            cs.UnresolvedRefKind.UNKNOWN_NAME,
            "missing_helper",
            True,
        ) in summary
        assert (
            "bad_default.js",
            cs.UnresolvedRefKind.IMPORT,
            "work",
            True,
        ) in summary
        assert not any(r["path"] == "ok_default.js" for r in refs)
        assert (
            "cyclic_use.mjs",
            cs.UnresolvedRefKind.MISSING_ATTRIBUTE,
            "b.nope",
            True,
        ) in summary
        assert not any(r["name"] in ("a.work", "b.work") for r in refs)
        assert (
            "missing_rel.ts",
            cs.UnresolvedRefKind.IMPORT,
            "start",
            True,
        ) in summary
        assert not any(r["name"] == "ext" for r in refs)

    def test_python_rebound_alias_local_import_walrus_type_checking_dunder_all_and_missing_mod(
        self, temp_repo: Path
    ) -> None:
        store, updater = _index(
            temp_repo,
            {
                "a.py": "def helper():\n    return 1\n",
                "lib.py": "def build():\n    return 1\n",
                "pkg/__init__.py": "",
                "pkg/sub.py": "def ok():\n    return 1\n",
                "exported.py": (
                    '__all__ = ["_run"]\n'
                    "def _run():\n    return 1\n"
                    "def hidden():\n    return 2\n"
                ),
            },
        )
        delta = _observe_edit(
            temp_repo,
            store,
            updater,
            {
                "rebind.py": (
                    "from types import SimpleNamespace\n"
                    "import a\n"
                    "a = SimpleNamespace(custom=lambda: 1)\n"
                    "a.custom()\n"
                ),
                "local_imp.py": (
                    "def run():\n"
                    "    import lib\n"
                    "    return lib.missing()\n"
                    "def shadowed(lib):\n"
                    "    return lib.custom()\n"
                ),
                "walrus_default.py": (
                    "def run(value=(helper := print)):\n    return helper(value)\n"
                ),
                "tc_bad.py": (
                    "from typing import TYPE_CHECKING\n"
                    "if TYPE_CHECKING:\n"
                    "    from lib import build\n"
                    "def run():\n"
                    "    return build()\n"
                ),
                "tc_else.py": (
                    "from typing import TYPE_CHECKING\n"
                    "if TYPE_CHECKING:\n"
                    "    from lib import build\n"
                    "else:\n"
                    "    from lib import build\n"
                    "def run():\n"
                    "    return build()\n"
                ),
                "unloaded_sub.py": ("import pkg\ndef run():\n    return pkg.sub()\n"),
                "loaded_sub.py": ("import pkg.sub\ndef run():\n    return pkg.sub()\n"),
                "star_all.py": (
                    "from exported import *\ndef go():\n    return _run() + hidden()\n"
                ),
                "missing_mod.py": (
                    "from pkg.missing import run\ndef go():\n    return run()\n"
                ),
            },
        )
        refs = delta["unresolved_references"]
        summary = [(r["path"], r["kind"], r["name"], r["finding"]) for r in refs]
        assert not any(r["path"] == "rebind.py" for r in refs)
        assert (
            "local_imp.py",
            cs.UnresolvedRefKind.MISSING_ATTRIBUTE,
            "lib.missing",
            True,
        ) in summary
        assert not any(r["name"] == "lib.custom" for r in refs)
        assert not any(r["path"] == "walrus_default.py" for r in refs)
        assert (
            "tc_bad.py",
            cs.UnresolvedRefKind.UNKNOWN_NAME,
            "build",
            True,
        ) in summary
        assert not any(r["path"] == "tc_else.py" for r in refs)
        assert (
            "unloaded_sub.py",
            cs.UnresolvedRefKind.MISSING_ATTRIBUTE,
            "pkg.sub",
            False,
        ) in summary
        assert not any(r["path"] == "loaded_sub.py" for r in refs)
        assert (
            "star_all.py",
            cs.UnresolvedRefKind.UNKNOWN_NAME,
            "hidden",
            True,
        ) in summary
        assert not any(r["name"] == "_run" for r in refs)
        assert (
            "missing_mod.py",
            cs.UnresolvedRefKind.IMPORT,
            "run",
            True,
        ) in summary

    def test_base_snapshot_bindings_and_surfaces_catch_newly_broken_calls(
        self, temp_repo: Path
    ) -> None:
        parsers, _ = load_parsers()
        if cs.SupportedLanguage.JS not in parsers:
            pytest.skip("JS parser not available")
        store, updater = _index(
            temp_repo,
            {
                "a.py": "helper = print\n",
                "consumer.py": "import a\ndef use():\n    return a.helper('hi')\n",
                "empty.js": "export const other = 1;\n",
                "u.js": "const ns = { work() {} };\nns.work();\n",
            },
        )
        delta = _observe_edit(
            temp_repo,
            store,
            updater,
            {
                "a.py": "x = 1\n",
                "consumer.py": "import a\ndef use():\n    # touched\n    return a.helper('hi')\n",
                "u.js": (
                    'import * as ns from "./empty.js";\n'
                    "export function start() { return ns.work(); }\n"
                ),
            },
        )
        summary = [
            (r["path"], r["kind"], r["name"], r["finding"])
            for r in delta["unresolved_references"]
        ]
        assert (
            "consumer.py",
            cs.UnresolvedRefKind.MISSING_ATTRIBUTE,
            "a.helper",
            True,
        ) in summary
        assert (
            "u.js",
            cs.UnresolvedRefKind.MISSING_ATTRIBUTE,
            "ns.work",
            True,
        ) in summary

    def test_site_correspondence_for_duplicate_calls_and_imports(
        self, temp_repo: Path
    ) -> None:
        store, updater = _index(
            temp_repo,
            {
                "helpers.py": "def ok():\n    return 1\n",
                "dup_calls.py": "def old():\n    return missing_fn()\n",
                "dup_imports.py": (
                    "def first():\n    from helpers import gone\n    return gone()\n"
                ),
            },
        )
        # Insert new broken function above old broken function: reports line 2 (new), not old.
        delta = _observe_edit(
            temp_repo,
            store,
            updater,
            {
                "dup_calls.py": (
                    "def new():\n"
                    "    return missing_fn()\n\n"
                    "def old():\n"
                    "    return missing_fn()\n"
                ),
                "dup_imports.py": (
                    "def first():\n"
                    "    from helpers import gone\n"
                    "    return gone()\n\n"
                    "def second():\n"
                    "    from helpers import gone\n"
                    "    return gone()\n"
                ),
            },
        )
        call_refs = [
            r for r in delta["unresolved_references"] if r["path"] == "dup_calls.py"
        ]
        assert len(call_refs) == 1
        assert call_refs[0]["line"] == 2
        assert call_refs[0]["name"] == "missing_fn"

        imp_refs = [
            r for r in delta["unresolved_references"] if r["path"] == "dup_imports.py"
        ]
        assert len(imp_refs) == 1
        assert imp_refs[0]["line"] == 6
        assert imp_refs[0]["name"] == "gone"

        # Deleting old() and replacing with new() still reports new()'s call.
        replaced = _observe_edit(
            temp_repo,
            store,
            updater,
            {
                "dup_calls.py": "def brand_new():\n    return missing_fn()\n",
            },
        )
        rep_refs = [
            r for r in replaced["unresolved_references"] if r["path"] == "dup_calls.py"
        ]
        assert len(rep_refs) == 1
        assert rep_refs[0]["name"] == "missing_fn"

    def test_skipped_paths_deffree_scripts_and_editing_contract_baseline(
        self, temp_repo: Path
    ) -> None:
        from codebase_rag.editing.contract import measure_transaction
        from codebase_rag.editing.transaction import EditTransaction

        store, updater = _index(
            temp_repo,
            {
                "script.py": "missing_fn()\n",
                "mod.py": (
                    "def existing():\n"
                    "    return 1\n\n"
                    "def old_broken():\n"
                    "    return preexisting_missing()\n"
                ),
            },
        )
        # Existing def-free script edited with a comment WITHOUT base_source stays quiet.
        (temp_repo / "script.py").write_text("# note\nmissing_fn()\n", encoding="utf-8")

        def _fetch(
            query: str, params: Mapping[str, PropertyValue] | None = None
        ) -> list[ResultRow]:
            return store.fetch_all(query, dict(params) if params is not None else None)

        no_base = sd.observe(
            _fetch,
            PROJECT,
            ["script.py"],
            lambda: updater.reingest(["script.py"]),
            repo_root=temp_repo,
        )
        assert no_base["unresolved_references"] == []

        # Excluded path reported in `report.skipped` produces no unresolved refs.
        from codebase_rag.config import load_ignore_patterns

        (temp_repo / ".cgrignore").write_text("ignored.py\n", encoding="utf-8")
        (temp_repo / "ignored.py").write_text("missing_ignored()\n", encoding="utf-8")
        scope = load_ignore_patterns(temp_repo)
        parsers, queries = load_parsers()
        ign_updater = GraphUpdater(
            ingestor=store,
            repo_path=temp_repo,
            parsers=parsers,
            queries=queries,
            project_name=PROJECT,
            exclude_paths=scope.exclude,
            unignore_paths=scope.unignore,
        )
        skipped_delta = sd.observe(
            _fetch,
            PROJECT,
            ["ignored.py"],
            lambda: ign_updater.reingest(["ignored.py"]),
            repo_root=temp_repo,
            base_source=lambda _p: None,
        )
        assert skipped_delta["unresolved_references"] == []

        # Editing contract `measure_transaction` supplies pre-edit bytes so adding
        # `newly_missing()` into an existing function is caught without flagging
        # `preexisting_missing()`.
        tx = EditTransaction(temp_repo)
        tx.stage(
            "mod.py",
            (
                "def existing():\n"
                "    return newly_missing()\n\n"
                "def old_broken():\n"
                "    return preexisting_missing()\n"
            ),
        )
        outcome = tx.commit()
        assert outcome.applied
        measured = measure_transaction(
            _fetch,
            PROJECT,
            temp_repo,
            outcome.files,
            updater.reingest,
            outcome.transaction_id,
        )
        names = [r["name"] for r in measured["unresolved_references"]]
        assert names == ["newly_missing"]

    def test_python_and_js_scope_constructs_and_dunder_all_variants(
        self, temp_repo: Path
    ) -> None:
        parsers, _ = load_parsers()
        if cs.SupportedLanguage.JS not in parsers:
            pytest.skip("JS parser not available")
        store, updater = _index(
            temp_repo,
            {
                "pkg/__init__.py": "",
                "pkg/sub.py": "def ok():\n    return 1\n",
                "ns/leaf.py": "def leaf_fn():\n    return 1\n",
                "all_ext.py": (
                    '__all__: list[str] = ["a"]\n'
                    '__all__ += ["b"]\n'
                    '__all__.append("c")\n'
                    '__all__.extend(["d"])\n'
                    "def a(): return 1\n"
                    "def b(): return 2\n"
                    "def c(): return 3\n"
                    "def d(): return 4\n"
                    "def hidden(): return 5\n"
                ),
                "all_dyn.py": (
                    "__all__ = []\n__all__.append(str(1))\ndef hidden(): return 1\n"
                ),
                "reexp_src.js": "export function orig() { return 1; }\n",
                "reexp.js": (
                    'export { orig as renamed } from "./reexp_src.js";\n'
                    'export * as ns_exp from "./reexp_src.js";\n'
                ),
            },
        )
        delta = _observe_edit(
            temp_repo,
            store,
            updater,
            {
                "py_constructs.py": (
                    "from typing import TYPE_CHECKING\n"
                    "import pkg.missing_mod\n"
                    "from ns import leaf, missing_ns\n"
                    "from all_ext import *\n"
                    "if not TYPE_CHECKING:\n"
                    "    def rt_fn():\n"
                    "        return 1\n"
                    "class Base:\n"
                    "    pass\n"
                    "class Child(Base):\n"
                    "    val = rt_fn()\n"
                    "    def method(self, items):\n"
                    "        d = {k: v for k, v in items if k}\n"
                    "        try:\n"
                    "            with open('x') as fh:\n"
                    "                for item in fh:\n"
                    "                    match item:\n"
                    "                        case [head, *tail] if head:\n"
                    "                            pass\n"
                    "                        case {'k': mapped, **rest}:\n"
                    "                            pass\n"
                    "        except ValueError as err:\n"
                    "            str(err)\n"
                    "        return a() + b() + c() + d() + hidden() + leaf.leaf_fn()\n"
                ),
                "py_dyn_all.py": (
                    "from all_dyn import *\ndef go():\n    return maybe_present()\n"
                ),
                "js_constructs.js": (
                    'import * as rx from "./reexp.js";\n'
                    'import "./no_such_side_effect.js";\n'
                    "function run(obj, xs) {\n"
                    "  for (var item of xs) { item(); }\n"
                    "  for (let i = 0; i < 1; i++) { i(); }\n"
                    "  try { rx.renamed(); rx.ns_exp(); } catch (err) { err(); }\n"
                    "  with (obj) { dyn_with(); }\n"
                    "  return item() + rx.missing_exp();\n"
                    "}\n"
                ),
            },
        )
        refs = delta["unresolved_references"]
        summary = [(r["path"], r["kind"], r["name"], r["finding"]) for r in refs]
        assert (
            "py_constructs.py",
            cs.UnresolvedRefKind.IMPORT,
            "pkg.missing_mod",
            True,
        ) in summary
        assert (
            "py_constructs.py",
            cs.UnresolvedRefKind.IMPORT,
            "missing_ns",
            True,
        ) in summary
        assert (
            "py_constructs.py",
            cs.UnresolvedRefKind.UNKNOWN_NAME,
            "hidden",
            True,
        ) in summary
        assert (
            "py_dyn_all.py",
            cs.UnresolvedRefKind.UNKNOWN_NAME,
            "maybe_present",
            False,
        ) in summary
        assert (
            "js_constructs.js",
            cs.UnresolvedRefKind.IMPORT,
            "./no_such_side_effect.js",
            True,
        ) in summary
        assert (
            "js_constructs.js",
            cs.UnresolvedRefKind.UNKNOWN_NAME,
            "dyn_with",
            False,
        ) in summary
        assert (
            "js_constructs.js",
            cs.UnresolvedRefKind.MISSING_ATTRIBUTE,
            "rx.missing_exp",
            True,
        ) in summary
        assert not any(
            r["name"] in ("a", "b", "c", "d", "item", "rx.renamed") for r in refs
        )

    def test_dotted_ts_imports_edited_lines_conditional_all_and_loop_target_shadowing(
        self, temp_repo: Path
    ) -> None:
        parsers, _ = load_parsers()
        if cs.SupportedLanguage.TS not in parsers:
            pytest.skip("TypeScript parser not available")
        store, updater = _index(
            temp_repo,
            {
                "app.config.ts": "export function load() { return 1; }\n",
                "a.py": "def only_a():\n    return 1\n",
                "cond_all.py": (
                    "__all__ = []\n"
                    "def foo():\n    return 1\n"
                    "if True:\n"
                    '    __all__.append("foo")\n'
                ),
                "edited.py": "def run():\n    return missing_fn(1)\n",
            },
        )
        delta = _observe_edit(
            temp_repo,
            store,
            updater,
            {
                "use_cfg.ts": (
                    'import * as config from "./app.config";\n'
                    "export function start() { return config.load(); }\n"
                ),
                "edited.py": "def run():\n    return missing_fn(2)  # tweaked\n",
                "use_cond_all.py": (
                    "from cond_all import *\ndef go():\n    return foo()\n"
                ),
                "loop_shadow.py": (
                    "def run(items, ctx):\n"
                    "    import a\n"
                    "    for a in items:\n"
                    "        a.custom()\n"
                    "    import a as b\n"
                    "    with ctx() as b:\n"
                    "        b.other()\n"
                ),
            },
        )
        refs = delta["unresolved_references"]
        assert not any(r["path"] == "use_cfg.ts" for r in refs), refs
        assert not any(r["path"] == "edited.py" for r in refs), refs
        assert not any(r["path"] == "loop_shadow.py" for r in refs), refs
        cond_refs = [r for r in refs if r["path"] == "use_cond_all.py"]
        assert all(r["finding"] is False for r in cond_refs), cond_refs
        assert not sd.has_findings(delta)

        # Two JS/TS imports on the same line: one resolved must not hide the missing one.
        same_line = _observe_edit(
            temp_repo,
            store,
            updater,
            {
                "same_line.ts": (
                    'import { load } from "./app.config"; import { gone } from "./missing";\n'
                    "export function run() { return load() + gone(); }\n"
                )
            },
        )
        sl_refs = same_line["unresolved_references"]
        assert [r["name"] for r in sl_refs] == ["gone"]
        assert sl_refs[0]["kind"] == cs.UnresolvedRefKind.IMPORT
        assert sl_refs[0]["finding"] is True

    def test_python_scope_control_flow_source_roots_and_hint_upgrade(
        self, temp_repo: Path
    ) -> None:
        store, updater = _index(
            temp_repo,
            {
                "src/widget/__init__.py": "",
                "src/widget/real.py": "def ok():\n    return 1\n",
                "tc_lib.py": (
                    "from typing import TYPE_CHECKING\n"
                    "if TYPE_CHECKING:\n"
                    "    def work():\n"
                    "        return 1\n"
                ),
                "tc_caller.py": "import tc_lib\ndef go():\n    return tc_lib.work()\n",
                "tc_all.py": (
                    "from typing import TYPE_CHECKING\n"
                    "def _run():\n"
                    "    return 1\n"
                    "if TYPE_CHECKING:\n"
                    "    pass\n"
                    "else:\n"
                    '    __all__ = ["_run"]\n'
                ),
                "pkg/__init__.py": (
                    "class api:\n    @staticmethod\n    def work():\n        return 1\n"
                ),
                "pkg/api.py": "def unrelated():\n    return 2\n",
                "reexp_pkg/__init__.py": "from . import sub\n",
                "reexp_pkg/sub.py": "def ok():\n    return 1\n",
                "empty.py": "",
                "real.py": "def work():\n    return 1\n",
                "live.py": "def run():\n    return 1\n",
                "dyn_hint.py": 'exec("def run(): pass")\nrun()\n',
            },
        )
        delta = _observe_edit(
            temp_repo,
            store,
            updater,
            {
                # 1. Comment-only edit on TYPE_CHECKING base/after symmetry -> no finding.
                "tc_lib.py": (
                    "# comment\n"
                    "from typing import TYPE_CHECKING\n"
                    "if TYPE_CHECKING:\n"
                    "    def work():\n"
                    "        return 1\n"
                ),
                "tc_caller.py": (
                    "# comment\nimport tc_lib\ndef go():\n    return tc_lib.work()\n"
                ),
                # 2. Source-root broken and valid imports under src/.
                "use_src.py": "import widget.missing\nimport widget.real\n",
                # 3. __all__ in else of if TYPE_CHECKING.
                "use_tc_all.py": "from tc_all import *\ndef go():\n    return _run()\n",
                # 4. Package class shadows submodule of same name.
                "use_pkg_cls.py": (
                    "from pkg import api\ndef go():\n    return api.work()\n"
                ),
                # 5. Later stdlib import clears earlier first-party alias.
                "rebind_stdlib.py": (
                    "import empty as api\n"
                    "import json as api\n"
                    "def go():\n"
                    "    return api.dumps({})\n"
                ),
                # 6. Both branches of if/else rebind alias to live.
                "branch_join.py": (
                    "import empty as api\n"
                    "def go(flag):\n"
                    "    if flag:\n"
                    "        import live as api\n"
                    "    else:\n"
                    "        import live as api\n"
                    "    return api.run()\n"
                ),
                # 7. try body binding flows into else branch.
                "try_else.py": (
                    "import empty as api\n"
                    "def go():\n"
                    "    try:\n"
                    "        import real as api\n"
                    "    except Exception:\n"
                    "        raise\n"
                    "    else:\n"
                    "        return api.work()\n"
                ),
                # 8. Method body uses module runtime bindings; default uses class body.
                "class_bindings.py": (
                    "import empty as api\n"
                    "class Service:\n"
                    "    import real as api\n"
                    "    def start(self, val=api.work()):\n"
                    "        return api.run(), val\n"
                    "import live as api\n"
                ),
                # 9. Removing exec upgrades old hint to definite finding.
                "dyn_hint.py": "run()\n",
                # 10. Package re-exporting its own submodule keeps checking calls.
                "use_reexp_sub.py": (
                    "from reexp_pkg import sub\ndef go():\n    return sub.nope()\n"
                ),
                # 11. Walrus in def default replaces module alias for later functions.
                "walrus_rebind.py": (
                    "from types import SimpleNamespace\n"
                    "import empty as a\n"
                    "def setup(val=(a := SimpleNamespace(custom=lambda: 1))):\n"
                    "    return val\n"
                    "def use():\n"
                    "    return a.custom()\n"
                ),
            },
        )
        refs = delta["unresolved_references"]
        summary = {(r["path"], r["kind"], r["name"], r["finding"]) for r in refs}
        assert (
            "use_src.py",
            cs.UnresolvedRefKind.IMPORT,
            "widget.missing",
            True,
        ) in summary
        assert not any(r["name"] == "widget.real" for r in refs)
        assert (
            "dyn_hint.py",
            cs.UnresolvedRefKind.UNKNOWN_NAME,
            "run",
            True,
        ) in summary
        assert (
            "use_reexp_sub.py",
            cs.UnresolvedRefKind.MISSING_ATTRIBUTE,
            "sub.nope",
            True,
        ) in summary
        clean_paths = {
            "tc_lib.py",
            "tc_caller.py",
            "use_tc_all.py",
            "use_pkg_cls.py",
            "rebind_stdlib.py",
            "branch_join.py",
            "try_else.py",
            "class_bindings.py",
            "walrus_rebind.py",
        }
        assert not any(r["path"] in clean_paths for r in refs), refs

    def test_js_star_identity_explicit_file_and_base_import_recheck(
        self, temp_repo: Path
    ) -> None:
        parsers, _ = load_parsers()
        if cs.SupportedLanguage.JS not in parsers:
            pytest.skip("JS parser not available")
        store, updater = _index(
            temp_repo,
            {
                "base.mjs": "export function ok() { return 1; }\n",
                "m1.mjs": 'export * from "./base.mjs";\n',
                "m2.mjs": 'export * from "./base.mjs";\n',
                "diamond.mjs": 'export * from "./m1.mjs";\nexport * from "./m2.mjs";\n',
                "left_alias.mjs": 'import { ok } from "./base.mjs";\nexport { ok as aliased };\n',
                "right_alias.mjs": 'export { ok as aliased } from "./base.mjs";\n',
                "aliased_diamond.mjs": (
                    'export * from "./left_alias.mjs";\n'
                    'export * from "./right_alias.mjs";\n'
                ),
                "a.mjs": "export function run() { return 1; }\n",
                "b.mjs": "export function run() { return 2; }\n",
                "ambig.mjs": 'export * from "./a.mjs";\nexport * from "./b.mjs";\n',
                "explicit.mjs": (
                    'export * from "./a.mjs";\n'
                    'export * from "./b.mjs";\n'
                    'export { run } from "./a.mjs";\n'
                ),
                "worker.js/index.js": "export function work() { return 1; }\n",
                "lib.mjs": "function run() { return 1; }\nexport { run };\n",
                "use_lib.mjs": 'import { run } from "./lib.mjs";\nexport const x = run();\n',
                "stale_idx.mjs": 'console.log("ready");\n',
            },
        )
        delta = _observe_edit(
            temp_repo,
            store,
            updater,
            {
                "check_stars.mjs": (
                    'import * as d from "./diamond.mjs";\n'
                    'import * as ad from "./aliased_diamond.mjs";\n'
                    'import * as amb from "./ambig.mjs";\n'
                    'import * as ex from "./explicit.mjs";\n'
                    "export function go() { return d.ok() + ad.aliased() + amb.run() + ex.run(); }\n"
                ),
                "bad_dir.mjs": 'import "./worker.js";\n',
                # Drop export while keeping declaration + touch importer.
                "lib.mjs": "function run() { return 1; }\n",
                "use_lib.mjs": (
                    'import { run } from "./lib.mjs";\n'
                    "// touched\n"
                    "export const x = run();\n"
                ),
            },
        )
        refs = delta["unresolved_references"]
        summary = {(r["path"], r["kind"], r["name"], r["finding"]) for r in refs}
        assert (
            "check_stars.mjs",
            cs.UnresolvedRefKind.MISSING_ATTRIBUTE,
            "amb.run",
            True,
        ) in summary
        assert not any(r["name"] in ("d.ok", "ad.aliased", "ex.run") for r in refs), (
            refs
        )
        assert (
            "bad_dir.mjs",
            cs.UnresolvedRefKind.IMPORT,
            "./worker.js",
            True,
        ) in summary
        assert (
            "use_lib.mjs",
            cs.UnresolvedRefKind.IMPORT,
            "run",
            True,
        ) in summary

        # Simulate stale pre-indexed graph where `before` already holds the edited
        # working tree while `base_source` holds the original commit text.
        old_stale = (temp_repo / "stale_idx.mjs").read_bytes()
        (temp_repo / "stale_idx.mjs").write_text(
            'import { gone } from "./lib.mjs";\n', encoding="utf-8"
        )
        updater.reingest(["stale_idx.mjs"])

        def _fetch(
            query: str, params: Mapping[str, PropertyValue] | None = None
        ) -> list[ResultRow]:
            return store.fetch_all(query, dict(params) if params is not None else None)

        def _base(rel: str) -> bytes | None:
            if rel == "stale_idx.mjs":
                return old_stale
            p = temp_repo / rel
            return p.read_bytes() if p.is_file() else None

        stale_delta = sd.observe(
            _fetch,
            PROJECT,
            ["stale_idx.mjs"],
            lambda: updater.reingest(["stale_idx.mjs"]),
            repo_root=temp_repo,
            base_source=_base,
        )
        stale_refs = stale_delta["unresolved_references"]
        assert any(
            r["path"] == "stale_idx.mjs"
            and r["kind"] == cs.UnresolvedRefKind.IMPORT
            and r["name"] == "gone"
            for r in stale_refs
        ), stale_refs

    def test_provider_only_edit_and_js_resolve_export_edge_cases(
        self, temp_repo: Path
    ) -> None:
        # Provider-only edit (use_lib.mjs untouched), nested star ambiguity
        # propagation, order-independent cyclic re-exports, and 25-level
        # cyclic diamond barrels.
        files: dict[str, str] = {
            "lib.mjs": "function run() { return 1; }\nexport { run };\n",
            "use_lib.mjs": 'import { run } from "./lib.mjs";\nexport const x = run();\n',
            "a.mjs": "export function run() { return 1; }\n",
            "b.mjs": "export function run() { return 2; }\n",
            "c_ambig.mjs": 'export * from "./a.mjs";\nexport * from "./b.mjs";\n',
            "d_ambig.mjs": 'export * from "./c_ambig.mjs";\nexport * from "./a.mjs";\n',
            "d_explicit.mjs": (
                'export * from "./c_ambig.mjs";\n'
                'export * from "./a.mjs";\n'
                'export { run } from "./a.mjs";\n'
            ),
            "cyc_c.mjs": "export function x() { return 1; }\n",
            "cyc_a.mjs": (
                'export { x } from "./cyc_c.mjs";\nexport { y } from "./cyc_b.mjs";\n'
            ),
            "cyc_b.mjs": 'export { x as y } from "./cyc_a.mjs";\n',
            "cyc_e.mjs": 'export { x as y } from "./cyc_c.mjs";\n',
            "cyc_d.mjs": (
                'export * from "./cyc_a.mjs";\nexport * from "./cyc_e.mjs";\n'
            ),
            "ns_left.mjs": 'export * as ns from "./cyc_c.mjs";\n',
            "ns_right.mjs": 'export * as ns from "./cyc_c.mjs";\n',
            "ns_barrel.mjs": (
                'export * from "./ns_left.mjs";\nexport * from "./ns_right.mjs";\n'
            ),
            "diamond_root.mjs": (
                "export function work() { return 1; }\n"
                'export * from "./lvl_0_a.mjs";\n'
                'export * from "./lvl_0_b.mjs";\n'
            ),
        }
        depth = 25
        for lvl in range(depth):
            if lvl + 1 < depth:
                body = (
                    f'export * from "./lvl_{lvl + 1}_a.mjs";\n'
                    f'export * from "./lvl_{lvl + 1}_b.mjs";\n'
                )
            else:
                body = 'export * from "./diamond_root.mjs";\n'
            files[f"lvl_{lvl}_a.mjs"] = body
            files[f"lvl_{lvl}_b.mjs"] = body

        store, updater = _index(temp_repo, files)
        # Provider-only edit: ONLY lib.mjs is written; use_lib.mjs is untouched.
        provider_delta = _observe_edit(
            temp_repo,
            store,
            updater,
            {"lib.mjs": "function run() { return 1; }\n"},
        )
        assert any(
            r["path"] == "use_lib.mjs"
            and r["kind"] == cs.UnresolvedRefKind.IMPORT
            and r["name"] == "run"
            and r["finding"] is True
            for r in provider_delta["unresolved_references"]
        ), provider_delta["unresolved_references"]

        # Nested ambiguity propagation, order-independent cycle, and 25-level diamond.
        edge_delta = _observe_edit(
            temp_repo,
            store,
            updater,
            {
                "consumer.mjs": (
                    'import * as da from "./d_ambig.mjs";\n'
                    'import * as de from "./d_explicit.mjs";\n'
                    'import * as cd from "./cyc_d.mjs";\n'
                    'import * as dr from "./diamond_root.mjs";\n'
                    'import { ns } from "./ns_barrel.mjs";\n'
                    "export function go() {\n"
                    "  return da.run() + de.run() + cd.y() + dr.work() + ns.x();\n"
                    "}\n"
                ),
            },
        )
        edge_refs = edge_delta["unresolved_references"]
        assert any(
            r["path"] == "consumer.mjs"
            and r["kind"] == cs.UnresolvedRefKind.MISSING_ATTRIBUTE
            and r["name"] == "da.run"
            and r["finding"] is True
            for r in edge_refs
        ), edge_refs
        assert not any(
            r["name"] in ("de.run", "cd.y", "dr.work", "ns", "ns.x") for r in edge_refs
        ), edge_refs

    def test_tsconfig_missing_aliased_first_party_imports(
        self, temp_repo: Path
    ) -> None:
        store, updater = _index(
            temp_repo,
            {
                "package.json": '{"dependencies": {"@app/sdk": "^1.0.0"}}\n',
                "tsconfig.base.json": (
                    '{"compilerOptions": {"paths": {"@shared/*": ["shared/*"]}}}\n'
                ),
                "tsconfig.json": (
                    "{\n"
                    '  "extends": "./tsconfig.base.json",\n'
                    '  "compilerOptions": {\n'
                    '    "baseUrl": ".",\n'
                    '    "paths": {\n'
                    '      "*": ["src/*"],\n'
                    '      "@app/*": ["src/*"],\n'
                    '      "@ext/*": ["../outside/*"],\n'
                    '      "@vendor/*": ["node_modules/vendor/*"]\n'
                    "    }\n"
                    "  }\n"
                    "}\n"
                ),
                "src/real.ts": "export function ok(): number { return 1; }\n",
                "shared/util.ts": "export function util(): number { return 2; }\n",
                "app.ts": "export const start = 0;\n",
            },
        )
        delta = _observe_edit(
            temp_repo,
            store,
            updater,
            {
                "app.ts": (
                    'import { ok } from "@app/real";\n'
                    'import { run } from "@app/missing";\n'
                    'import { sdk } from "@app/sdk";\n'
                    'import { debounce } from "lodash";\n'
                    'import { gone } from "@shared/nope";\n'
                    'import { ext } from "@ext/missing";\n'
                    'import { vend } from "@vendor/missing";\n'
                    'import { util } from "@shared/util";\n'
                    "export const res = ok() + run() + sdk() + debounce() + gone() + ext() + vend() + util();\n"
                ),
            },
        )
        refs = delta["unresolved_references"]
        import_pairs = {
            (r["name"], r["target"], r["finding"])
            for r in refs
            if r["kind"] == cs.UnresolvedRefKind.IMPORT
        }
        assert ("run", "@app/missing", True) in import_pairs, refs
        assert ("gone", "@shared/nope", True) in import_pairs, refs
        assert not any(
            r["target"]
            in (
                "@app/real",
                "@app/sdk",
                "lodash",
                "@shared/util",
                "@ext/missing",
                "@vendor/missing",
            )
            for r in refs
        ), refs

    def test_python_root_precedence_self_imports_cfg_and_closures(
        self, temp_repo: Path
    ) -> None:
        store, updater = _index(
            temp_repo,
            {
                "widget.py": "def run() -> int:\n    return 1\n",
                "src/widget.py": "def other() -> int:\n    return 2\n",
                "empty.py": "def noop() -> int:\n    return 0\n",
                "live.py": "def work() -> int:\n    return 1\n",
                "pkg_reexport/__init__.py": "from . import api\n",
                "pkg_reexport/api.py": "def present() -> int:\n    return 1\n",
                "pkg_ns/__init__.py": (
                    "from types import SimpleNamespace\n"
                    "api = SimpleNamespace(work=lambda: 1)\n"
                ),
                "pkg_ns/api.py": "def unrelated() -> int:\n    return 0\n",
                "pkg_cls/__init__.py": (
                    "class api:\n"
                    "    @staticmethod\n"
                    "    def work() -> int:\n"
                    "        return 1\n"
                ),
                "pkg_cls/api.py": "def unrelated() -> int:\n    return 0\n",
                "client.py": "x = 1\n",
            },
        )
        delta = _observe_edit(
            temp_repo,
            store,
            updater,
            {
                "pkg_ns/__init__.py": (
                    "from types import SimpleNamespace\n"
                    "api = SimpleNamespace(work=lambda: 1)\n"
                    "from . import api as public_api\n"
                    "val = public_api.work()\n"
                ),
                "pkg_cls/__init__.py": (
                    "class api:\n"
                    "    @staticmethod\n"
                    "    def work() -> int:\n"
                    "        return 1\n"
                    "from . import api\n"
                    "val = api.work()\n"
                ),
                "client.py": (
                    "import widget\n"
                    "from pkg_reexport import api as reexp_api\n"
                    "def use_root() -> int:\n"
                    "    return widget.run()\n"
                    "def use_reexp() -> int:\n"
                    "    return reexp_api.missing()\n"
                    "def try_except_rebind() -> int:\n"
                    "    import empty as api\n"
                    "    try:\n"
                    "        import live as api\n"
                    "        int('bad')\n"
                    "        import empty as api\n"
                    "    except ValueError:\n"
                    "        return api.work()\n"
                    "    return 0\n"
                    "def try_finally_return(flag: bool) -> int:\n"
                    "    import live as api\n"
                    "    try:\n"
                    "        if flag:\n"
                    "            return 1\n"
                    "        import empty as api\n"
                    "    finally:\n"
                    "        if flag:\n"
                    "            api.work()\n"
                    "    return 0\n"
                    "def try_finally_invariant() -> None:\n"
                    "    import empty as api\n"
                    "    try:\n"
                    "        x = 1\n"
                    "    finally:\n"
                    "        api.missing_in_fin()\n"
                    "def match_failed_guard(obj: object) -> int:\n"
                    "    import empty as api\n"
                    "    match obj:\n"
                    "        case api if False:\n"
                    "            return 0\n"
                    "    return api.work()\n"
                    "def closure_rebound() -> int:\n"
                    "    import empty as api\n"
                    "    def inner(d: int = api.missing_default()) -> int:\n"
                    "        return api.work() + d\n"
                    "    import live as api\n"
                    "    return inner()\n"
                    "def closure_stable() -> int:\n"
                    "    import empty as api\n"
                    "    def inner() -> int:\n"
                    "        return api.missing_stable()\n"
                    "    return inner()\n"
                ),
            },
        )
        refs = delta["unresolved_references"]
        missing_attrs = {
            (r["path"], r["name"], r["finding"])
            for r in refs
            if r["kind"] == cs.UnresolvedRefKind.MISSING_ATTRIBUTE
        }
        assert ("client.py", "reexp_api.missing", True) in missing_attrs, refs
        assert ("client.py", "api.missing_in_fin", True) in missing_attrs, refs
        assert ("client.py", "api.missing_default", True) in missing_attrs, refs
        assert ("client.py", "api.missing_stable", True) in missing_attrs, refs
        assert not any(
            r["name"] in ("widget.run", "public_api.work", "api.work") for r in refs
        ), refs

    def test_barrel_provider_edit_named_default_external_origin_tsconfig_and_git_ns_baseline(
        self, temp_repo: Path
    ) -> None:
        files = {
            # 1. Provider-only edit through export * barrel.
            "lib.mjs": "export function run() { return 1; }\n",
            "barrel.mjs": 'export * from "./lib.mjs";\n',
            "use_barrel.mjs": (
                'import { run } from "./barrel.mjs";\n'
                "export function go() { return run(); }\n"
            ),
            # 2. Named default export shares local identity with named export.
            "def_lib.mjs": (
                "export default function run() { return 1; }\n"
                "export { run as shared };\n"
            ),
            "def_b1.mjs": 'export { default as run } from "./def_lib.mjs";\n',
            "def_b2.mjs": 'export { shared as run } from "./def_lib.mjs";\n',
            "def_merge.mjs": (
                'export * from "./def_b1.mjs";\nexport * from "./def_b2.mjs";\n'
            ),
            # 3. External named re-export preserves module+name origin.
            "ext_b1.mjs": 'export { readFile as run } from "node:fs";\n',
            "ext_b2.mjs": 'export { readFile as run } from "node:fs";\n',
            "ext_merge.mjs": (
                'export * from "./ext_b1.mjs";\nexport * from "./ext_b2.mjs";\n'
            ),
            # 4. tsconfig extends paths replacement + named specifier check on source-resolved alias.
            "tsconfig.legacy.json": (
                '{"compilerOptions": {"paths": {"@app/live": ["./removed.ts"]}}}\n'
            ),
            "tsconfig.current.json": (
                '{"compilerOptions": {"paths": {"@app/*": ["./src/*"]}}}\n'
            ),
            "tsconfig.json": (
                '{"extends": ["./tsconfig.legacy.json", "./tsconfig.current.json"]}\n'
            ),
            "src/live.ts": "export function run(): number { return 1; }\n",
            "app.ts": 'import { run } from "@app/live";\nexport const x = run();\n',
            # 5. Git baseline namespace import override on already-indexed working tree.
            "ns_live.mjs": "export function work() { return 1; }\n",
            "ns_empty.mjs": "export function other() { return 2; }\n",
            "ns_use.mjs": (
                'import * as ns from "./ns_empty.mjs";\n'
                "export function call() { return ns.work(); }\n"
            ),
            "check_merges.mjs": "export const ok = 1;\n",
        }
        store, updater = _index(temp_repo, files)

        # Provider-only edit on lib.mjs breaks unchanged use_barrel.mjs through barrel.mjs.
        prov_delta = _observe_edit(
            temp_repo,
            store,
            updater,
            {"lib.mjs": "function run() { return 1; }\n"},
        )
        assert any(
            r["path"] == "use_barrel.mjs"
            and r["kind"] == cs.UnresolvedRefKind.IMPORT
            and r["name"] == "run"
            and r["finding"] is True
            for r in prov_delta["unresolved_references"]
        ), prov_delta["unresolved_references"]

        # Named default + external re-export merges are unambiguous; tsconfig alias checks named imports.
        alias_delta = _observe_edit(
            temp_repo,
            store,
            updater,
            {
                "check_merges.mjs": (
                    'import * as dm from "./def_merge.mjs";\n'
                    'import * as em from "./ext_merge.mjs";\n'
                    "export function ok() { return dm.run() + em.run(); }\n"
                ),
                "app.ts": (
                    'import { run, gone } from "@app/live";\nexport const x = run();\n'
                ),
            },
        )
        alias_refs = alias_delta["unresolved_references"]
        assert not any(r["path"] == "check_merges.mjs" for r in alias_refs), alias_refs
        assert any(
            r["path"] == "app.ts"
            and r["kind"] == cs.UnresolvedRefKind.IMPORT
            and r["name"] == "gone"
            and r["finding"] is True
            for r in alias_refs
        ), alias_refs
        assert not any(
            r["path"] == "app.ts" and r["name"] == "run" for r in alias_refs
        ), alias_refs

        # Already-indexed working tree (`ns_empty.mjs`) vs Git baseline (`ns_live.mjs`):
        # baseline must override the graph namespace binding so `ns.work()` is reported.
        base_map: dict[str, bytes | None] = {
            "ns_use.mjs": (
                b'import * as ns from "./ns_live.mjs";\n'
                b"export function call() { return ns.work(); }\n"
            )
        }
        ns_delta = sd.observe(
            store.fetch_all,
            PROJECT,
            ["ns_use.mjs"],
            lambda: updater.reingest(["ns_use.mjs"]),
            repo_root=temp_repo,
            base_source=base_map.get,
        )
        assert any(
            r["path"] == "ns_use.mjs"
            and r["kind"] == cs.UnresolvedRefKind.MISSING_ATTRIBUTE
            and r["name"] == "ns.work"
            and r["finding"] is True
            for r in ns_delta["unresolved_references"]
        ), ns_delta["unresolved_references"]

    def test_python_branch_package_shadow_trystar_and_loop_else_exhaustion(
        self, temp_repo: Path
    ) -> None:
        files = {
            "pkg/__init__.py": (
                "import sys\n"
                "if sys.platform == 'win32':\n"
                "    from . import live_a as api\n"
                "else:\n"
                "    from . import live_b as api\n"
            ),
            "pkg/live_a.py": "def work() -> int:\n    return 1\n",
            "pkg/live_b.py": "def work() -> int:\n    return 2\n",
            "pkg/api.py": "def unrelated() -> int:\n    return 0\n",
            "empty.py": "def other() -> int:\n    return 0\n",
            "live.py": "def work() -> int:\n    return 1\n",
            "client.py": "def placeholder() -> int:\n    return 0\n",
        }
        store, updater = _index(temp_repo, files)
        delta = _observe_edit(
            temp_repo,
            store,
            updater,
            {
                "client.py": (
                    "from pkg import api as pkg_api\n"
                    "def use_pkg() -> int:\n"
                    "    return pkg_api.work()\n"
                    "def use_trystar() -> int:\n"
                    "    import empty as api\n"
                    "    try:\n"
                    "        raise ExceptionGroup('g', [ValueError(), TypeError()])\n"
                    "    except* ValueError:\n"
                    "        import live as api\n"
                    "    except* TypeError:\n"
                    "        return api.work()\n"
                    "    return 0\n"
                    "def use_loop_else() -> int:\n"
                    "    import empty as api\n"
                    "    for _ in (1,):\n"
                    "        import live as api\n"
                    "    else:\n"
                    "        return api.work()\n"
                    "def use_loop_break_else(items: list[int]) -> int:\n"
                    "    import empty as api\n"
                    "    for _ in items:\n"
                    "        import live as api\n"
                    "        break\n"
                    "    else:\n"
                    "        return api.missing_on_zero()\n"
                    "    return 0\n"
                ),
            },
        )
        refs = delta["unresolved_references"]
        missing = {
            (r["path"], r["name"], r["finding"])
            for r in refs
            if r["kind"] == cs.UnresolvedRefKind.MISSING_ATTRIBUTE
        }
        assert ("client.py", "api.missing_on_zero", True) in missing, refs
        assert not any(r["name"] in ("pkg_api.work", "api.work") for r in refs), refs

    def test_empty_unpacked_loop_iters_keep_zero_iter_state_and_barrel_no_baseline_skips_preexisting(
        self, temp_repo: Path
    ) -> None:
        files = {
            "empty.py": "def other() -> int:\n    return 0\n",
            "live.py": "def work() -> int:\n    return 1\n",
            "loop_unpack.py": "def placeholder() -> int:\n    return 0\n",
            "lib.mjs": (
                "export function keep() { return 1; }\n"
                "export function extra() { return 2; }\n"
            ),
            "barrel.mjs": 'export * from "./lib.mjs";\n',
            "consumer.mjs": (
                'import { keep, gone } from "./barrel.mjs";\n'
                "export function use() { return [keep(), gone()]; }\n"
            ),
        }
        store, updater = _index(temp_repo, files)
        py_delta = _observe_edit(
            temp_repo,
            store,
            updater,
            {
                "loop_unpack.py": (
                    "def use_unpacked_empty() -> tuple[int, int, int]:\n"
                    "    import live as api\n"
                    "    for _ in [*()]:\n"
                    "        import empty as api\n"
                    "    else:\n"
                    "        a = api.work()\n"
                    "    for _ in {*()}:\n"
                    "        import empty as api\n"
                    "    else:\n"
                    "        b = api.work()\n"
                    "    for _ in {**{}}:\n"
                    "        import empty as api\n"
                    "    else:\n"
                    "        c = api.work()\n"
                    "    return (a, b, c)\n"
                )
            },
        )
        assert not any(
            r["path"] == "loop_unpack.py" and r["name"] == "api.work"
            for r in py_delta["unresolved_references"]
        ), py_delta["unresolved_references"]

        # Editing an unrelated export in `lib.mjs` without baseline bytes must
        # not report the consumer's pre-existing missing `gone` import as new.
        (temp_repo / "lib.mjs").write_text(
            "export function keep() { return 1; }\n",
            encoding="utf-8",
        )
        no_base_delta = sd.observe(
            store.fetch_all,
            PROJECT,
            ["lib.mjs"],
            lambda: updater.reingest(["lib.mjs"]),
            repo_root=temp_repo,
            base_source=None,
        )
        assert not any(
            r["path"] == "consumer.mjs" and r["name"] == "gone"
            for r in no_base_delta["unresolved_references"]
        ), no_base_delta["unresolved_references"]

        # Deleting a module-level assignment (`helper = print`) still flags an
        # untouched importer even when `before` holds an unrelated function
        # (`extra`) added since the git base.
        base_lib = b"helper = print\n"
        (temp_repo / "assign_lib.py").write_text(
            "helper = print\ndef extra() -> int:\n    return 1\n",
            encoding="utf-8",
        )
        (temp_repo / "assign_use.py").write_text(
            "from assign_lib import helper\n",
            encoding="utf-8",
        )
        updater.reingest(["assign_lib.py", "assign_use.py"])
        (temp_repo / "assign_lib.py").write_text(
            "def extra() -> int:\n    return 1\n",
            encoding="utf-8",
        )
        assign_delta = sd.observe(
            store.fetch_all,
            PROJECT,
            ["assign_lib.py"],
            lambda: updater.reingest(["assign_lib.py"]),
            repo_root=temp_repo,
            base_source=lambda rel: base_lib if rel == "assign_lib.py" else None,
        )
        assert any(
            r["path"] == "assign_use.py"
            and r["name"] == "helper"
            and r["finding"] is True
            for r in assign_delta["unresolved_references"]
        ), assign_delta["unresolved_references"]

        # An unexported JS function in `before.definitions` was already broken
        # in base: editing its body must not report the pre-existing consumer
        # import as newly broken.
        base_priv_js = b"function privRun() { return 1; }\n"
        (temp_repo / "priv_lib.mjs").write_bytes(base_priv_js)
        (temp_repo / "priv_use.mjs").write_text(
            'import { privRun } from "./priv_lib.mjs";\nexport const x = privRun();\n',
            encoding="utf-8",
        )
        updater.reingest(["priv_lib.mjs", "priv_use.mjs"])
        (temp_repo / "priv_lib.mjs").write_text(
            "function privRun() { return 2; }\n",
            encoding="utf-8",
        )
        priv_js_delta = sd.observe(
            store.fetch_all,
            PROJECT,
            ["priv_lib.mjs"],
            lambda: updater.reingest(["priv_lib.mjs"]),
            repo_root=temp_repo,
            base_source=lambda rel: base_priv_js if rel == "priv_lib.mjs" else None,
        )
        assert not any(
            r["path"] == "priv_use.mjs" and r["name"] == "privRun"
            for r in priv_js_delta["unresolved_references"]
        ), priv_js_delta["unresolved_references"]
