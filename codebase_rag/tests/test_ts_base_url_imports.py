"""A bare specifier a `baseUrl` resolves is a first-party import (#2808)."""

from __future__ import annotations

from pathlib import Path

from codebase_rag import constants as cs
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from evals.cgr_graph import _StatefulIngestor

_CALLS = cs.RelationshipType.CALLS.value
_IMPORTS = cs.RelationshipType.IMPORTS.value

_FORMAT = 'export function formatPrice(n: number) { return "$" + n.toFixed(2); }\n'
_PRICE_TAG = (
    'import { formatPrice } from "lib/format";\n'
    "export function PriceTag(p: { n: number }) { return formatPrice(p.n); }\n"
)
_APP = (
    'import { PriceTag } from "components/PriceTag";\n'
    'import { useState } from "react";\n'
    "export function App() { useState(0); return PriceTag({ n: 1 }); }\n"
)


def _index(root: Path, files: dict[str, str]) -> _StatefulIngestor:
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    parsers, queries = load_parsers()
    store = _StatefulIngestor()
    GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name="tsb",
    ).run(force=True)
    return store


def _edges(store: _StatefulIngestor, rel: str) -> set[tuple[str, str, str]]:
    return {(str(e[1]), str(e[3]), str(e[4])) for e in store.keyed_edges if e[2] == rel}


def _issue(config: str = "tsconfig.json", base: str = "src") -> dict[str, str]:
    return {
        config: f'{{ "compilerOptions": {{ "baseUrl": "{base}", "jsx": "react-jsx" }} }}\n',
        "src/lib/format.ts": _FORMAT,
        "src/components/PriceTag.tsx": _PRICE_TAG,
        "src/App.tsx": _APP,
    }


def test_base_url_imports_and_calls_across_tsconfig_jsconfig_and_dot_slash(
    tmp_path: Path,
) -> None:
    for case_id, cfg, base in (
        ("tsconfig", "tsconfig.json", "src"),
        ("jsconfig", "jsconfig.json", "src"),
        ("dot_slash", "tsconfig.json", "./src"),
    ):
        store = _index(tmp_path / case_id, _issue(cfg, base))
        imports = _edges(store, _IMPORTS)
        assert (
            "tsb.src.components.PriceTag",
            "Module",
            "tsb.src.lib.format",
        ) in imports
        assert ("tsb.src.App", "Module", "tsb.src.components.PriceTag") in imports
        if case_id == "tsconfig":
            calls = _edges(store, _CALLS)
            assert (
                "tsb.src.components.PriceTag.PriceTag",
                "Function",
                "tsb.src.lib.format.formatPrice",
            ) in calls
            assert (
                "tsb.src.App.App",
                "Function",
                "tsb.src.components.PriceTag.PriceTag",
            ) in calls
            assert ("tsb.src.App", "ExternalModule", "react") in imports

    # Beside `paths` and nested `../src` baseUrl.
    with_paths = _issue(base=".")
    with_paths["tsconfig.json"] = (
        '{ "compilerOptions": { "baseUrl": ".", "paths": { "@/*": ["./src/*"] } } }\n'
    )
    with_paths["src/components/PriceTag.tsx"] = _PRICE_TAG.replace(
        '"lib/format"', '"src/lib/format"'
    )
    assert (
        "tsb.src.components.PriceTag.PriceTag",
        "Function",
        "tsb.src.lib.format.formatPrice",
    ) in _edges(_index(tmp_path / "paths", with_paths), _CALLS)

    nested = _issue(config="app/tsconfig.json", base="../src")
    nested["app/main.ts"] = (
        'import { formatPrice } from "lib/format";\n'
        "export function main() { return formatPrice(1); }\n"
    )
    nested_store = _index(tmp_path / "nested", nested)
    assert ("tsb.app.main", "Module", "tsb.src.lib.format") in _edges(
        nested_store, _IMPORTS
    )
    assert (
        "tsb.app.main.main",
        "Function",
        "tsb.src.lib.format.formatPrice",
    ) in _edges(nested_store, _CALLS)


def test_without_base_url_bare_specifiers_stay_external(tmp_path: Path) -> None:
    files = _issue()
    files["tsconfig.json"] = '{ "compilerOptions": { "jsx": "react-jsx" } }\n'
    imports = _edges(_index(tmp_path / "nobase", files), _IMPORTS)
    assert not any(
        target.startswith("tsb.") for _, _, target in imports if "lib" in target
    )
