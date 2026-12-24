"""A named import must bind through EVERY JS/TS module extension (#1720)."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

from codebase_rag import constants as cs
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from evals.cgr_graph import _StatefulIngestor

MAIN = "import { go } from './pkg';\nexport const r = go;\n"
IMPL = "export function go() { return 1; }\n"
DECL = "export declare function go(): number;\n"


def _index(
    files: dict[str, str], exclude_paths: frozenset[str] | None = None
) -> _StatefulIngestor:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "proj"
        root.mkdir(parents=True)
        for rel, text in files.items():
            path = root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        store = _StatefulIngestor()
        parsers, queries = load_parsers()
        GraphUpdater(
            ingestor=store,
            repo_path=root,
            parsers=parsers,
            queries=queries,
            project_name="proj",
            exclude_paths=exclude_paths,
        ).run(force=True)
    return store


def _imports(store: _StatefulIngestor) -> list[tuple[Any, ...]]:
    return [edge for edge in store.edges if edge[2] == "IMPORTS"]


def _modules(store: _StatefulIngestor) -> list[str]:
    return sorted(
        props[cs.KEY_QUALIFIED_NAME]
        for (label, _uid), props in store.nodes.items()
        if label == cs.NodeLabel.MODULE.value
    )


class TestEveryModuleExtensionBindsANamedImport:
    def test_every_extension_resolves_directory_and_flat_imports(self) -> None:
        for ext in cs.JS_TS_MODULE_EXTENSIONS:
            body = DECL if ext.startswith(".d.") else IMPL
            dir_store = _index({"main.ts": MAIN, f"pkg/index{ext}": body})
            assert "proj.pkg.index" in _modules(dir_store), ext
            assert _imports(dir_store) == [
                ("Module", "proj.main", "IMPORTS", "Module", "proj.pkg.index")
            ], ext

            flat_store = _index(
                {
                    "main.ts": "import { go } from './util';\nexport const r = go;\n",
                    f"util{ext}": body,
                }
            )
            assert _imports(flat_store) == [
                ("Module", "proj.main", "IMPORTS", "Module", "proj.util")
            ], ext

    def test_declaration_yields_only_to_indexed_implementation(self) -> None:
        files = {
            "main.ts": "import { go } from './foo';\nexport const r = go;\n",
            "foo.ts": IMPL,
            "foo.d.ts": DECL,
        }
        excluded = _modules(_index(files, exclude_paths=frozenset({"foo.ts"})))
        assert "proj.foo.ts" not in excluded
        assert "proj.foo" in excluded

        included = _modules(_index(files))
        assert "proj.foo" in included
        assert "proj.foo.d.ts" in included

    def test_missing_entry_point_and_non_js_package_bind_nothing(self) -> None:
        assert _imports(_index({"main.ts": MAIN, "pkg/other.ts": IMPL})) == []

        py_pkg = _index(
            {"main.ts": MAIN, "pkg/__init__.py": "def go():\n    return 1\n"}
        )
        assert "proj.pkg" in _modules(py_pkg)
        assert _imports(py_pkg) == []
