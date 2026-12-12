"""A JS/TS side-effect import is an IMPORTS edge (issue #3267).

`import "./instrument"`, `import "reflect-metadata"` and a statement-level
`require("./db");` bind no name, and the import pass recorded only bindings,
so none of them produced an edge: `graph importers` returned nothing for a
module that is imported, and a deleted `./instrument` was invisible to
`cgr check`.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.tests.conftest import create_and_run_updater

_FILES = {
    "src/instrument.ts": "export function initTracing(): void {}\ninitTracing();\n",
    "src/routes.ts": 'export function route(): string { return "/"; }\n',
    "src/main.ts": (
        'import "./instrument";\nimport "reflect-metadata";\n'
        'import { route } from "./routes";\n\nexport const app = route();\n'
    ),
    "src/db.js": "function connect() { return 1; }\nconnect();\nmodule.exports = {};\n",
    "src/cache.js": "module.exports = {};\n",
    "src/polyfill.ts": "export const ok = true;\n",
    "src/boot.ts": 'await import("./polyfill");\nexport const booted = true;\n',
    "src/server.js": (
        'require("./db");\nconst routes = require("./routes");\n'
        'import("./cache");\nmodule.exports = routes;\n'
    ),
}


def _imports(repo: Path, mock: MagicMock) -> dict[tuple[str, str], dict]:
    # (importer, target) -> the edge's properties.
    prefix = f"{repo.name}."
    out: dict[tuple[str, str], dict] = {}
    for c in mock.ensure_relationship_batch.call_args_list:
        if c.args[1] != cs.RelationshipType.IMPORTS.value:
            continue
        props = (
            c.kwargs.get("properties") or (c.args[3] if len(c.args) > 3 else {}) or {}
        )
        out[
            (
                str(c.args[0][2]).removeprefix(prefix),
                str(c.args[2][2]).removeprefix(prefix),
            )
        ] = dict(props)
    return out


@pytest.fixture
def imports(temp_repo: Path, mock_ingestor: MagicMock) -> dict[tuple[str, str], dict]:
    for rel, text in _FILES.items():
        (temp_repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (temp_repo / rel).write_text(text, encoding="utf-8")
    create_and_run_updater(temp_repo, mock_ingestor)
    return _imports(temp_repo, mock_ingestor)


def test_side_effect_package_and_binding_imports(
    imports: dict[tuple[str, str], dict],
) -> None:
    for importer, target, line in (
        ("src.main", "src.instrument", 1),
        ("src.server", "src.db", 1),
        ("src.server", "src.cache", 3),
        ("src.boot", "src.polyfill", 1),
    ):
        props = imports.get((importer, target))
        assert props is not None, (importer, target, sorted(imports))
        assert props.get(cs.KEY_LINE) == line, props
        assert cs.KEY_ALIAS not in props, props
        assert cs.KEY_IMPORTED_NAME not in props, props

    assert ("src.main", "reflect-metadata") in imports, sorted(imports)
    assert imports[("src.main", "src.routes")].get(cs.KEY_LINE) == 3
    assert imports[("src.server", "src.routes")].get(cs.KEY_LINE) == 2


def test_the_target_is_the_imported_file_beside_a_directory_index(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    files = {
        "lib/index.ts": "export const ready = true;\n",
        "lib/setup.ts": "export const done = true;\n",
        "app.ts": 'import "./lib/setup";\nexport const x = 1;\n',
    }
    for rel, text in files.items():
        (temp_repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (temp_repo / rel).write_text(text, encoding="utf-8")
    create_and_run_updater(temp_repo, mock_ingestor)

    targets = {to for frm, to in _imports(temp_repo, mock_ingestor) if frm == "app"}
    assert targets == {"lib.setup"}, targets


def test_a_removed_side_effect_import_loses_its_edge(temp_repo: Path) -> None:
    from codebase_rag.graph_updater import GraphUpdater
    from codebase_rag.parser_loader import load_parsers
    from evals.cgr_graph import _StatefulIngestor

    root = temp_repo / "proj"
    (root / "src").mkdir(parents=True)
    (root / "src/instrument.ts").write_text(_FILES["src/instrument.ts"])
    (root / "src/main.ts").write_text('import "./instrument";\nexport const x = 1;\n')
    store = _StatefulIngestor()
    parsers, queries = load_parsers()
    updater = GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name="proj",
    )
    updater.run(force=True)

    def importers() -> set[str]:
        return {
            str(edge[1])
            for edge in store.edges
            if edge[2] == cs.RelationshipType.IMPORTS.value
            and edge[4] == "proj.src.instrument"
        }

    assert importers() == {"proj.src.main"}
    (root / "src/main.ts").write_text("export const x = 1;\n")
    updater.reingest(["src/main.ts"], deleted=[])
    assert importers() == set()


@pytest.mark.parametrize(
    ("statement", "specifier"),
    [
        ('import "{}";\n', "@scope/pkg"),
        ('require("{}");\n', "zone.js"),
        ('import * as ns from "{}";\n', "pkg/subpath"),
        ('export * from "{}";\n', "node:fs"),
    ],
    ids=["side-effect-scoped", "require-dotted", "namespace-subpath", "star-node"],
)
def test_a_whole_module_import_of_a_package_names_the_package_a_named_one_does(
    temp_repo: Path, mock_ingestor: MagicMock, statement: str, specifier: str
) -> None:
    files = {
        "named.ts": f'import x from "{specifier}";\nexport const a = x;\n',
        "whole.js": statement.format(specifier) + "export const b = 1;\n",
    }
    for rel, text in files.items():
        (temp_repo / rel).write_text(text, encoding="utf-8")
    create_and_run_updater(temp_repo, mock_ingestor)

    edges = _imports(temp_repo, mock_ingestor)
    named = {to for frm, to in edges if frm == "named"}
    whole = {to for frm, to in edges if frm == "whole"}
    assert len(named) == 1, edges
    assert whole == named, edges


@pytest.mark.parametrize(
    ("source", "line"),
    [
        ('if (process.env.TRACE) require("./db");\n', 1),
        ('async function load() {\n  await import("./db");\n}\nload();\n', 2),
        (
            'import { createRequire } from "node:module";\n'
            "export function boot() {\n"
            "  const require = createRequire(import.meta.url);\n"
            '  require("./db");\n}\n',
            4,
        ),
    ],
    ids=["if-branch", "awaited-in-function", "create-require-in-a-function"],
)
def test_a_nested_side_effect_call_is_an_imports_edge(
    temp_repo: Path, mock_ingestor: MagicMock, source: str, line: int
) -> None:
    (temp_repo / "db.js").write_text("module.exports = {};\n", encoding="utf-8")
    (temp_repo / "main.js").write_text(source, encoding="utf-8")
    create_and_run_updater(temp_repo, mock_ingestor)

    props = _imports(temp_repo, mock_ingestor).get(("main", "db"))
    assert props is not None, sorted(_imports(temp_repo, mock_ingestor))
    assert props.get(cs.KEY_LINE) == line, props


@pytest.mark.parametrize(
    "source",
    [
        'function run(require) {\n  require("./db");\n}\nrun(() => {});\n',
        'function run() {\n  const require = () => {};\n  require("./db");\n}\nrun();\n',
        'import { createRequire } from "node:module";\n'
        "let require = createRequire(import.meta.url);\n"
        'require = () => {};\nrequire("./db");\n',
        'function where() {\n  require.resolve("./db");\n  const n = "./o";\n'
        '  require(n, "./db");\n}\nwhere();\n',
    ],
    ids=[
        "parameter",
        "local-const",
        "reassigned-loader",
        "non-statement-or-second-arg",
    ],
)
def test_a_call_to_a_local_named_require_is_no_import(
    temp_repo: Path, mock_ingestor: MagicMock, source: str
) -> None:
    (temp_repo / "db.js").write_text("module.exports = {};\n", encoding="utf-8")
    (temp_repo / "main.js").write_text(source, encoding="utf-8")
    create_and_run_updater(temp_repo, mock_ingestor)

    assert ("main", "db") not in _imports(temp_repo, mock_ingestor)


_BLOCK_FUNCTION = (
    "function boot() {\n  {\n    function require() {}\n  }\n"
    '  require("./db");\n}\nboot();\n'
)


@pytest.mark.parametrize(
    ("name", "source"),
    [
        ("main.js", f'"use strict";\n{_BLOCK_FUNCTION}'),
        ("main.mjs", f"export const ready = true;\n{_BLOCK_FUNCTION}"),
    ],
    ids=["file-directive", "es-module"],
)
def test_strict_code_keeps_a_block_s_function_to_the_block(
    temp_repo: Path, mock_ingestor: MagicMock, name: str, source: str
) -> None:
    (temp_repo / "db.js").write_text("module.exports = {};\n", encoding="utf-8")
    (temp_repo / name).write_text(source, encoding="utf-8")
    create_and_run_updater(temp_repo, mock_ingestor)

    assert ("main", "db") in _imports(temp_repo, mock_ingestor), sorted(
        _imports(temp_repo, mock_ingestor)
    )


_CREATE_REQUIRE = 'import { createRequire } from "node:module";\n'


def _write_loader_module(repo: Path, name: str, source: str) -> None:
    for rel in ("src/setup.js", "plugins/setup.js", "setup.js"):
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text("module.exports = {};\n", encoding="utf-8")
    (repo / "src" / name).write_text(source, encoding="utf-8")


@pytest.mark.parametrize(
    ("name", "source", "target"),
    [
        (
            "main.mjs",
            'import { createRequire as makeRequire } from "node:module";\n'
            "const require = makeRequire(import.meta.url);\n"
            'require("./setup");\n',
            "src.setup",
        ),
        (
            "main.mjs",
            f'{_CREATE_REQUIRE}import {{ fileURLToPath }} from "node:url";\n'
            "const require = createRequire(\n"
            '  fileURLToPath(new URL("../plugins/", import.meta.url)),\n);\n'
            'require("./setup");\n',
            "plugins.setup",
        ),
        (
            "main.ts",
            f"{_CREATE_REQUIRE}const require = createRequire(\n"
            '  new URL("../plugins/entry.js" as string, import.meta.url as string),\n'
            ');\nrequire("./setup");\n',
            "plugins.setup",
        ),
        (
            "main.mjs",
            f"{_CREATE_REQUIRE}const require = createRequire(import.meta.dirname);\n"
            'require("./setup");\n',
            "setup",
        ),
        (
            "main.mjs",
            f"{_CREATE_REQUIRE}const require = createRequire("
            'new URL("../plugins/entry.js", import.meta.url));\n'
            'require("left-pad");\n',
            "left-pad",
        ),
    ],
    ids=[
        "renamed-create-require",
        "file-url-to-path-dir",
        "cast-url-arguments",
        "import-meta-dirname",
        "bare-package-through-loader",
    ],
)
def test_a_create_require_loader_resolves_from_its_base(
    temp_repo: Path, mock_ingestor: MagicMock, name: str, source: str, target: str
) -> None:
    _write_loader_module(temp_repo, name, source)
    create_and_run_updater(temp_repo, mock_ingestor)

    imports = _imports(temp_repo, mock_ingestor)
    assert ("src.main", target) in imports, sorted(imports)
    if target != "left-pad":
        others = {"src.setup", "plugins.setup", "setup"} - {target}
        assert not {("src.main", other) for other in others} & imports.keys()


@pytest.mark.parametrize(
    ("name", "source"),
    [
        (
            "main.mjs",
            f"{_CREATE_REQUIRE}const somewhere = process.argv[2];\n"
            'const require = createRequire(somewhere);\nrequire("./setup");\n',
        ),
        (
            "main.mjs",
            f"{_CREATE_REQUIRE}"
            'const require = createRequire(new URL("https://example.com/e.js", import.meta.url));\n'
            'require("./setup");\n',
        ),
        (
            "main.mjs",
            f"{_CREATE_REQUIRE}function fileURLToPath(url) {{ return process.argv[2]; }}\n"
            "const require = createRequire(fileURLToPath(import.meta.url));\n"
            'require("./setup");\n',
        ),
        (
            "main.mjs",
            f'{_CREATE_REQUIRE}let entry = "../plugins/entry.js";\n'
            "entry = process.argv[2];\n"
            "const require = createRequire(new URL(entry, import.meta.url));\n"
            'require("./setup");\n',
        ),
    ],
    ids=["computed-path", "external-url", "local-converter", "reassigned-path"],
)
def test_a_create_require_loader_whose_file_cannot_be_told_imports_nothing(
    temp_repo: Path, mock_ingestor: MagicMock, name: str, source: str
) -> None:
    _write_loader_module(temp_repo, name, source)
    create_and_run_updater(temp_repo, mock_ingestor)

    imports = _imports(temp_repo, mock_ingestor)
    targets = {"src.setup", "plugins.setup", "setup"}
    assert not {("src.main", t) for t in targets} & imports.keys(), sorted(imports)


@pytest.mark.parametrize(
    ("statement", "binds"),
    [
        ('import {} from "./instrument";\n', False),
        ('import init, {} from "./instrument";\n', True),
    ],
    ids=["empty-named-imports", "default-beside-empty"],
)
def test_an_import_clause_binding_nothing_is_a_side_effect_import(
    temp_repo: Path, mock_ingestor: MagicMock, statement: str, binds: bool
) -> None:
    (temp_repo / "instrument.ts").write_text(
        "export default function init(): void {}\n", encoding="utf-8"
    )
    (temp_repo / "main.ts").write_text(
        statement + "export const x = 1;\n", encoding="utf-8"
    )
    create_and_run_updater(temp_repo, mock_ingestor)

    props = _imports(temp_repo, mock_ingestor).get(("main", "instrument"))
    assert props is not None, sorted(_imports(temp_repo, mock_ingestor))
    assert props.get(cs.KEY_LINE) == 1, props
    assert (cs.KEY_ALIAS in props) is binds, props
