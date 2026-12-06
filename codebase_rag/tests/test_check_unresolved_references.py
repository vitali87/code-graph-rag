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
