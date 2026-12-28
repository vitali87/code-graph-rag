# A monorepo application imports its first-party TypeScript packages by the
# NAME in their package manifest (`@acme/sdk/admin`), never by a relative path,
# so no path arithmetic can resolve them and every call through such an import
# was dropped (issue #945). The manifest name maps to the package directory the
# same way a go.mod module directive maps to its anchor (issue #941), and the
# `exports` map (or `main`) says which file a subpath names; when that target is
# a build artefact the indexed source beside it is what the graph holds.
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.js_ts.module_paths import (
    discover_js_workspace_packages,
    resolve_js_workspace_import,
)
from codebase_rag.tests.test_symlink_policy import _make_undecodable
from codebase_rag.types_defs import JsonValue

# Deeper than Python's default recursion limit, well within what
# `json.loads` reads.
_DEEPER_THAN_RECURSION = 1500
ADMIN_SOURCE = "export class AdminClient {\n  getUsers() {\n    return [];\n  }\n}\n"
CALLER_SOURCE = (
    "import {{ AdminClient }} from '{specifier}';\n\n"
    "export function listUsers() {{\n"
    "  const api = new AdminClient();\n"
    "  return api.getUsers();\n"
    "}}\n"
)


def _manifest(name: str, **fields: object) -> str:
    return json.dumps({"name": name, "version": "0.0.0", **fields})


def _run_rels(tmp_path: Path, files: dict[str, str]) -> set[tuple[str, str, str]]:
    parsers, queries = load_parsers()
    if "typescript" not in parsers:
        pytest.skip("typescript parser not available")
    root = tmp_path / "repo"
    root.mkdir(parents=True, exist_ok=True)
    for rel, content in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    mock = MagicMock()
    GraphUpdater(ingestor=mock, repo_path=root, parsers=parsers, queries=queries).run()
    return {
        (c.args[0][2], str(c.args[1]), c.args[2][2])
        for c in mock.ensure_relationship_batch.call_args_list
    }


def _calls(rels: set[tuple[str, str, str]], caller_suffix: str) -> set[str]:
    return {b for a, r, b in rels if r == "CALLS" and a.endswith(caller_suffix)}


class TestWorkspaceImportResolution:
    def test_exports_wildcard_and_barrel_through_build_output(
        self, tmp_path: Path
    ) -> None:
        files = {
            "packages/sdk/package.json": _manifest(
                "@acme/sdk", exports={"./*": {"import": "./dist/src/*.js"}}
            ),
            "packages/sdk/src/admin.ts": ADMIN_SOURCE,
            "app/web/src/main.ts": CALLER_SOURCE.format(specifier="@acme/sdk/admin"),
        }
        calls = _calls(_run_rels(tmp_path / "wc", files), "main.listUsers")
        assert "repo.packages.sdk.src.admin.AdminClient.getUsers" in calls, calls

        barrel_files = {
            "packages/sdk/package.json": _manifest(
                "@acme/sdk", exports={"./*": "./dist/*.js"}
            ),
            "packages/sdk/openapi/admin/sdk.gen.ts": ADMIN_SOURCE,
            "packages/sdk/openapi/admin/index.ts": "export { AdminClient } from './sdk.gen.ts';\n",
            "app/web/src/main.ts": CALLER_SOURCE.format(
                specifier="@acme/sdk/openapi/admin"
            ),
        }
        bcalls = _calls(_run_rels(tmp_path / "barrel", barrel_files), "main.listUsers")
        assert "repo.packages.sdk.openapi.admin.sdk.gen.AdminClient.getUsers" in bcalls

    def test_package_root_main_and_subpath_without_exports(
        self, tmp_path: Path
    ) -> None:
        root_files = {
            "packages/sdk/package.json": _manifest(
                "@acme/sdk", main="./dist/src/index.js"
            ),
            "packages/sdk/src/index.ts": ADMIN_SOURCE,
            "app/web/src/main.ts": CALLER_SOURCE.format(specifier="@acme/sdk"),
        }
        assert "repo.packages.sdk.src.index.AdminClient.getUsers" in _calls(
            _run_rels(tmp_path / "root", root_files), "main.listUsers"
        )
        sub_files = {
            "packages/sdk/package.json": _manifest("@acme/sdk"),
            "packages/sdk/src/admin.ts": ADMIN_SOURCE,
            "app/web/src/main.ts": CALLER_SOURCE.format(specifier="@acme/sdk/admin"),
        }
        assert "repo.packages.sdk.src.admin.AdminClient.getUsers" in _calls(
            _run_rels(tmp_path / "sub", sub_files), "main.listUsers"
        )

    def test_nested_package_shadows_enclosing_and_third_party_stays_external(
        self, tmp_path: Path
    ) -> None:
        nested = {
            "packages/sdk/package.json": _manifest("@acme/sdk"),
            "packages/sdk/src/admin.ts": "export class AdminClient { getUsers() { return ['o']; } }\n",
            "packages/sdk/inner/package.json": _manifest("@acme/sdk-inner"),
            "packages/sdk/inner/src/admin.ts": ADMIN_SOURCE,
            "app/web/src/main.ts": CALLER_SOURCE.format(
                specifier="@acme/sdk-inner/admin"
            ),
        }
        calls = _calls(_run_rels(tmp_path / "nested", nested), "main.listUsers")
        assert "repo.packages.sdk.inner.src.admin.AdminClient.getUsers" in calls
        assert "repo.packages.sdk.src.admin.AdminClient.getUsers" not in calls

        ext = {
            "packages/sdk/package.json": _manifest("@acme/sdk"),
            "packages/sdk/src/admin.ts": ADMIN_SOURCE,
            "app/web/src/main.ts": CALLER_SOURCE.format(specifier="third-party-sdk"),
        }
        assert "repo.packages.sdk.src.admin.AdminClient.getUsers" not in _calls(
            _run_rels(tmp_path / "ext", ext), "main.listUsers"
        )


class TestWorkspaceDiscovery:
    def test_discovery_ignores_node_modules_invalid_json_and_orders_deterministically(
        self, tmp_path: Path
    ) -> None:
        for rel, content in (
            ("packages/sdk/package.json", _manifest("@acme/sdk")),
            ("packages/inner/package.json", _manifest("@acme/sdk-inner")),
            ("node_modules/@acme/sdk/package.json", _manifest("@acme/sdk")),
            ("bad_empty/package.json", "{}"),
            ("bad_json/package.json", "{not json"),
            ("apps/copyB/package.json", _manifest("@acme/dup")),
            ("apps/copyA/package.json", _manifest("@acme/dup")),
        ):
            p = tmp_path / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")

        packages = discover_js_workspace_packages(tmp_path)
        assert [n for n, _ in packages] == [
            "@acme/sdk-inner",
            "@acme/dup",
            "@acme/dup",
            "@acme/sdk",
        ]
        assert [d.relative_to(tmp_path).as_posix() for _n, d in packages] == [
            "packages/inner",
            "apps/copyA",
            "apps/copyB",
            "packages/sdk",
        ]


class TestWorkspaceResolver:
    @staticmethod
    def _package(root: Path, manifest: str, sources: dict[str, str]) -> Path:
        pkg = root / "packages/sdk"
        pkg.mkdir(parents=True, exist_ok=True)
        (pkg / "package.json").write_text(manifest, encoding="utf-8")
        for rel, content in sources.items():
            p = pkg / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
        return pkg

    def test_exports_exact_and_wildcard_precedence_and_source_over_dist(
        self, tmp_path: Path
    ) -> None:
        r1 = tmp_path / "p1"
        pkg = self._package(
            r1,
            _manifest(
                "@acme/sdk",
                exports={
                    "./*": "./dist/*.js",
                    "./openapi/*": "./dist/gen/openapi/*/index.js",
                    "./a/b*": "./src/wrong.ts",
                    "./a/b": "./src/right.ts",
                    "./missing": "./src/missing.ts",
                },
            ),
            {
                "gen/openapi/admin/index.ts": ADMIN_SOURCE,
                "src/admin.ts": ADMIN_SOURCE,
                "src/wrong.ts": ADMIN_SOURCE,
                "src/right.ts": ADMIN_SOURCE,
            },
        )
        (pkg / "dist").mkdir()
        (pkg / "dist/admin.js").write_text("module.exports = {};\n", encoding="utf-8")
        pkgs = discover_js_workspace_packages(r1)
        assert (
            resolve_js_workspace_import(pkgs, "@acme/sdk/openapi/admin", r1)
            == "packages/sdk/gen/openapi/admin/index"
        )
        assert (
            resolve_js_workspace_import(pkgs, "@acme/sdk/admin", r1)
            == "packages/sdk/src/admin"
        )
        assert (
            resolve_js_workspace_import(pkgs, "@acme/sdk/a/b", r1)
            == "packages/sdk/src/right"
        )
        assert resolve_js_workspace_import(pkgs, "@acme/sdk/missing", r1) is None

    def test_exports_condition_selection_ordering_and_module_system(
        self, tmp_path: Path
    ) -> None:
        r1 = tmp_path / "dual"
        self._package(
            r1,
            _manifest(
                "@acme/sdk",
                exports={
                    "./admin": {
                        "types": "./src/declarations.ts",
                        "require": "./src/cjs/admin.ts",
                        "import": "./src/esm/admin.ts",
                    },
                    "./ordered": {
                        "default": "./src/universal.ts",
                        "import": "./src/esm/admin.ts",
                    },
                    "./nested": {
                        "import": {"browser": "./src/browser.ts"},
                        "default": "./src/fallback.ts",
                    },
                    "./cjs_only": {
                        "import": "./src/missing.ts",
                        "require": "./src/cjs/admin.ts",
                    },
                },
            ),
            {
                "src/declarations.ts": ADMIN_SOURCE,
                "src/cjs/admin.ts": ADMIN_SOURCE,
                "src/esm/admin.ts": ADMIN_SOURCE,
                "src/universal.ts": ADMIN_SOURCE,
                "src/browser.ts": ADMIN_SOURCE,
                "src/fallback.ts": ADMIN_SOURCE,
            },
        )
        pkgs = discover_js_workspace_packages(r1)
        assert (
            resolve_js_workspace_import(pkgs, "@acme/sdk/admin", r1)
            == "packages/sdk/src/esm/admin"
        )
        assert (
            resolve_js_workspace_import(pkgs, "@acme/sdk/admin", r1, require=True)
            == "packages/sdk/src/cjs/admin"
        )
        assert (
            resolve_js_workspace_import(pkgs, "@acme/sdk/ordered", r1)
            == "packages/sdk/src/universal"
        )
        assert (
            resolve_js_workspace_import(pkgs, "@acme/sdk/nested", r1)
            == "packages/sdk/src/fallback"
        )
        assert resolve_js_workspace_import(pkgs, "@acme/sdk/cjs_only", r1) is None
        assert (
            resolve_js_workspace_import(pkgs, "@acme/sdk/cjs_only", r1, require=True)
            == "packages/sdk/src/cjs/admin"
        )

    def test_exports_exhaustiveness_null_and_env_conditions(
        self, tmp_path: Path
    ) -> None:
        r1 = tmp_path / "root_cond"
        self._package(
            r1,
            _manifest("@acme/sdk", exports={"import": "./dist/entry.js"}),
            {"src/entry.ts": ADMIN_SOURCE, "src/admin.ts": ADMIN_SOURCE},
        )
        pkgs1 = discover_js_workspace_packages(r1)
        assert (
            resolve_js_workspace_import(pkgs1, "@acme/sdk", r1)
            == "packages/sdk/src/entry"
        )
        assert resolve_js_workspace_import(pkgs1, "@acme/sdk/admin", r1) is None

        r2 = tmp_path / "restricted"
        self._package(
            r2,
            _manifest(
                "@acme/sdk",
                exports={
                    "./public": "./src/public.ts",
                    "./internal/*": None,
                    "./env": {"browser": "./src/browser.ts"},
                    "./missing_import": {
                        "import": "./src/missing.ts",
                        "default": "./src/public.ts",
                    },
                },
                main="./src/legacy.ts",
            ),
            {
                "src/public.ts": ADMIN_SOURCE,
                "src/internal/secret.ts": ADMIN_SOURCE,
                "src/browser.ts": ADMIN_SOURCE,
                "src/legacy.ts": ADMIN_SOURCE,
            },
        )
        pkgs2 = discover_js_workspace_packages(r2)
        assert resolve_js_workspace_import(pkgs2, "@acme/sdk", r2) is None
        assert (
            resolve_js_workspace_import(pkgs2, "@acme/sdk/internal/secret", r2) is None
        )
        assert resolve_js_workspace_import(pkgs2, "@acme/sdk/env", r2) is None
        assert (
            resolve_js_workspace_import(pkgs2, "@acme/sdk/missing_import", r2) is None
        )

    def test_path_escape_hidden_dir_and_prefix_boundary_guards(
        self, tmp_path: Path
    ) -> None:
        r1 = tmp_path / "escape"
        self._package(
            r1,
            _manifest("@acme/sdk", main="../shared/index.js"),
            {"shared/index.ts": ADMIN_SOURCE},
        )
        assert (
            resolve_js_workspace_import(
                discover_js_workspace_packages(r1), "@acme/sdk", r1
            )
            is None
        )

        r2 = tmp_path / "hidden"
        self._package(
            r2,
            _manifest("@acme/sdk", main="./.generated/index.js"),
            {".generated/index.ts": ADMIN_SOURCE, "src/admin.ts": ADMIN_SOURCE},
        )
        pkgs2 = discover_js_workspace_packages(r2)
        assert (
            resolve_js_workspace_import(pkgs2, "@acme/sdk", r2)
            == "packages/sdk/.generated/index"
        )
        assert resolve_js_workspace_import(pkgs2, "@acme/sdk-extras/admin", r2) is None

    @pytest.mark.parametrize("held", ["\ud800", "\x00"])
    def test_a_target_no_path_can_hold_resolves_to_nothing(
        self, tmp_path: Path, held: str
    ) -> None:
        # A lone surrogate the filesystem's encoding refuses, or a NUL, made
        # listing the target's folder raise ValueError, which ended the run.
        self._package(
            tmp_path,
            _manifest("@acme/sdk", exports={".": f"./src{held}/admin.js"}),
            {"src/admin.ts": ADMIN_SOURCE},
        )
        packages = discover_js_workspace_packages(tmp_path)

        assert resolve_js_workspace_import(packages, "@acme/sdk", tmp_path) is None

    def test_a_target_naming_a_file_that_is_not_utf8_resolves_to_nothing(
        self, tmp_path: Path
    ) -> None:
        # The walk leaves `admin\xff.ts` out (#3722), so the module this
        # would name, its name holding a surrogate, is no module the graph
        # holds or a hand-off file can write.
        pkg = self._package(
            tmp_path,
            _manifest("@acme/sdk", exports={"./admin": "./src/admin\udcff.js"}),
            {},
        )
        (pkg / "src").mkdir()
        _make_undecodable(pkg / "src", b"admin\xff.ts", ADMIN_SOURCE)
        packages = discover_js_workspace_packages(tmp_path)

        assert (
            resolve_js_workspace_import(packages, "@acme/sdk/admin", tmp_path) is None
        )

    def test_conditions_nested_past_the_recursion_limit_still_resolve(
        self, tmp_path: Path
    ) -> None:
        # `json.loads` reads a manifest nested some ten thousand levels deep;
        # the walk of its conditions recursed once a level and raised
        # RecursionError, so every file importing the package lost its
        # imports.
        target: JsonValue = "./src/admin.js"
        for _ in range(_DEEPER_THAN_RECURSION):
            target = {"import": target}
        self._package(
            tmp_path,
            _manifest("@acme/sdk", exports={"./*": target}),
            {"src/admin.ts": ADMIN_SOURCE},
        )
        packages = discover_js_workspace_packages(tmp_path)

        assert (
            resolve_js_workspace_import(packages, "@acme/sdk/admin", tmp_path)
            == "packages/sdk/src/admin"
        )

    def test_a_null_in_a_fallback_list_is_passed_over(self, tmp_path: Path) -> None:
        self._package(
            tmp_path,
            _manifest(
                "@acme/sdk", exports={".": [None, {"import": None}, "./src/admin.js"]}
            ),
            {"src/admin.ts": ADMIN_SOURCE},
        )
        packages = discover_js_workspace_packages(tmp_path)

        assert (
            resolve_js_workspace_import(packages, "@acme/sdk", tmp_path)
            == "packages/sdk/src/admin"
        )
