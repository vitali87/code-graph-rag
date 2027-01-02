"""JS/TS's own sections of the project index hand-off, format version 3.

docs/reports/PHASE4_JSTS.md, sections 7 and 11 (step 2). The index Python
writes holds, beside the sections every language fills and Go's, the tables
JS/TS's analysis keeps: what each module exports under each name, the
sources of its `export *` statements in order, its ESM default export and its
CommonJS whole-module export, each workspace package's folder, each tsconfig
file's rules and each module's folded overload signatures. The Rust engine
writes the same from its index, so a difference names the stage at which the
two part. These tests read the sections Python writes for small projects,
each line exactly: a barrel with `export *`, a CommonJS module, a workspace
import and a tsconfig alias.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag.graph_dialects import DIALECT_SQLITE, get_dialect
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.services.graph_service import MemgraphIngestor
from codebase_rag.tests.conftest import force_mtime_after_cache
from codebase_rag.tests.test_graph_updater_index_engine import LANGUAGE_FIXTURES, _write

_PROJECT = "demo"
_INDEX = "index.txt"
_JS_KINDS = tuple(
    f"{kind}\t" for kind in cs.HandoffKind if kind.startswith(("js_", "ts_"))
)

# A barrel passing on two modules whole, one name renamed, a namespace and
# another module's default; the overloads of one of them fold into its
# implementation, and an importer of the barrel has a default export.
BARREL = {
    "src/lib/index.ts": (
        'export * from "./add";\nexport * from "./mul";\n'
        'export { sub as minus } from "./sub";\nexport * as ops from "./ops";\n'
        'export { default as plus } from "./add";\n'
    ),
    "src/lib/add.ts": (
        "export function add(a: number, b: number): number {\n  return a + b;\n}\n"
        "export default add;\n"
    ),
    "src/lib/mul.ts": (
        "export function mul(a: number, b: number): number;\n"
        "export function mul(a: string, b: number): string;\n"
        "export function mul(a: any, b: number): any {\n  return a * b;\n}\n"
    ),
    "src/lib/sub.ts": "export const sub = (a: number, b: number): number => a - b;\n",
    "src/lib/ops.ts": "export function neg(a: number): number {\n  return -a;\n}\n",
    "src/app.ts": (
        'import { add, minus, ops } from "./lib";\n\n'
        "export default function run(): number {\n"
        "  return ops.neg(minus(add(1, 2), 3));\n}\n"
    ),
}
# A module whose whole export is one function, a module publishing an
# object of its own function and an import, and an importer of both.
COMMONJS = {
    "lib/legacy.js": (
        '"use strict";\n\nfunction helper(x) {\n  return x * 2;\n}\n\n'
        "module.exports = function main(y) {\n  return helper(y);\n};\n"
    ),
    "lib/tools.js": (
        'const legacy = require("./legacy");\n\n'
        "function twice(x) {\n  return legacy(x) + legacy(x);\n}\n\n"
        "function hidden() {\n  return 0;\n}\n\n"
        "module.exports = { twice, legacy };\n"
    ),
    "index.js": (
        'const { twice } = require("./lib/tools");\n\n'
        "function run() {\n  return twice(1);\n}\n\nmodule.exports = { run };\n"
    ),
}
# Two packages of a workspace, one with an `exports` map with a subpath and
# conditions, and an application importing both of its entries by name.
WORKSPACE = {
    "package.json": '{"name": "acme", "private": true, "workspaces": ["packages/*"]}',
    "packages/core/package.json": (
        '{"name": "@acme/core", "exports": {".": "./src/index.ts", '
        '"./math": {"import": "./src/math.ts", "require": "./dist/math.cjs"}}}'
    ),
    "packages/core/src/index.ts": (
        'export function version(): string {\n  return "1";\n}\n'
    ),
    "packages/core/src/math.ts": (
        "export function square(x: number): number {\n  return x * x;\n}\n"
    ),
    "packages/app/package.json": '{"name": "@acme/app", "main": "src/main.ts"}',
    "packages/app/src/main.ts": (
        'import { version } from "@acme/core";\n'
        'import { square } from "@acme/core/math";\n\n'
        "export function main(): string {\n  return version() + square(2);\n}\n"
    ),
}
# A root config extending a base, with a wildcard alias and an exact one; an
# application's config extending the root's, with a `baseUrl` and an alias
# of its own, and a jsconfig beside it, which governs nothing. The root
# config is JSONC.
TSCONFIG_ALIAS = {
    "tsconfig.base.json": (
        '{"compilerOptions": {"baseUrl": ".", "customConditions": ["source"]}}'
    ),
    "tsconfig.json": (
        "{\n  // The aliases every application shares.\n"
        '  "extends": "./tsconfig.base.json",\n'
        '  "compilerOptions": {"paths": {"@/*": ["src/*"], '
        '"~config": ["src/config.ts"]}},\n}\n'
    ),
    "apps/web/tsconfig.json": (
        '{"extends": "../../tsconfig.json", "compilerOptions": '
        '{"baseUrl": "src", "paths": {"#ui/*": ["ui/*"], "@/*": ["../../../src/*"]}}}'
    ),
    "apps/web/jsconfig.json": '{"compilerOptions": {"baseUrl": "lib"}}',
    "src/util/format.ts": (
        "export function format(x: number): string {\n  return String(x);\n}\n"
    ),
    "src/config.ts": "export const config = { debug: false };\n",
    "src/main.ts": (
        'import { format } from "@/util/format";\nimport { config } from "~config";\n\n'
        "export function show(): string {\n  return format(config.debug ? 1 : 0);\n}\n"
    ),
    "apps/web/src/ui/button.ts": (
        'export function button(): string {\n  return "b";\n}\n'
    ),
    "apps/web/src/page.ts": (
        'import { button } from "#ui/button";\nimport { format } from "@/util/format";\n\n'
        "export function page(): string {\n  return button() + format(1);\n}\n"
    ),
}
JS_SECTION_FIXTURES = {
    "js_barrel": BARREL,
    "js_commonjs": COMMONJS,
    "js_workspace": WORKSPACE,
    "js_tsconfig_alias": TSCONFIG_ALIAS,
}


@contextmanager
def _embedded_graph(path: Path) -> Iterator[MemgraphIngestor]:
    with MemgraphIngestor(
        host="unused",
        port=0,
        dialect=get_dialect(DIALECT_SQLITE),
        sqlite_path=str(path),
    ) as ingestor:
        ingestor.ensure_constraints()
        yield ingestor


def _updater(
    repo: Path, ingestor: MemgraphIngestor, scratch: Path, *, own_state: bool = False
) -> GraphUpdater:
    parsers, queries = load_parsers()
    return GraphUpdater(
        ingestor=ingestor,
        repo_path=repo,
        parsers=parsers,
        queries=queries,
        project_name=_PROJECT,
        skip_embeddings=True,
        # The checkout's own state directory is the one an edit is stamped
        # after (`force_mtime_after_cache`).
        state_dir=None if own_state else scratch / "state",
        handoff_dir=scratch / "handoffs",
    )


def _written(scratch: Path) -> list[str]:
    """The lines of the `index.txt` a run wrote under `scratch`."""
    data = (scratch / "handoffs" / _INDEX).read_bytes()
    assert data.endswith(b"\n")
    return data.decode("utf-8").split("\n")[:-1]


def _index(files: dict[str, str], tmp_path: Path) -> list[str]:
    """`files` indexed afresh: the lines of the `index.txt` the run wrote."""
    repo = _write(tmp_path / "repo", files)
    with _embedded_graph(tmp_path / "graph.sqlite") as ingestor:
        _updater(repo, ingestor, tmp_path).run()
    return _written(tmp_path)


def _js_lines(lines: list[str]) -> list[str]:
    return [line for line in lines if line.startswith(_JS_KINDS)]


def _lines_of(lines: list[str], kind: cs.HandoffKind) -> list[str]:
    return [line for line in lines if line.startswith(f"{kind}\t")]


class TestTheJsSections:
    def test_a_barrel_with_export_star(self, tmp_path: Path) -> None:
        lines = _index(BARREL, tmp_path)
        # Start bytes of the two signatures as written on disk, which on
        # Windows has CRLF line ends, so each line after the first starts
        # one byte later than the fixture text says.
        mul = (tmp_path / "repo" / "src" / "lib" / "mul.ts").read_bytes()
        signatures = [
            mul.index(b"function mul(a: number"),
            mul.index(b"function mul(a: string"),
        ]

        # The barrel passes `add` and `mul` on whole, in the order written,
        # `sub` renamed, `ops` as a namespace and `add`'s default renamed;
        # each module's own exports are its bindings, `add`'s default among
        # them. `mul`'s two signatures, each after its `export `, fold into
        # its implementation, and `app`'s default export is `run`, which it
        # exports by no other name.
        assert lines[0] == "# cgr handoff index.txt 4"
        assert _js_lines(lines) == [
            'js_default_export\tdemo.src.app\t{"binding":"demo.src.app.run"}',
            'js_default_export\tdemo.src.lib.add\t{"binding":"demo.src.lib.add.add"}',
            'js_export\tdemo.src.app\t{"binding":"demo.src.app.run",'
            '"kind":"local","name":"default"}',
            'js_export\tdemo.src.lib.add\t{"binding":"demo.src.lib.add.add",'
            '"kind":"local","name":"add"}',
            'js_export\tdemo.src.lib.add\t{"binding":"demo.src.lib.add.add",'
            '"kind":"local","name":"default"}',
            'js_export\tdemo.src.lib.index\t{"binding":"demo.src.lib.add.default",'
            '"kind":"reexport","name":"plus"}',
            'js_export\tdemo.src.lib.index\t{"binding":"demo.src.lib.ops",'
            '"kind":"namespace","name":"ops"}',
            'js_export\tdemo.src.lib.index\t{"binding":"demo.src.lib.sub.sub",'
            '"kind":"reexport","name":"minus"}',
            'js_export\tdemo.src.lib.mul\t{"binding":"demo.src.lib.mul.mul",'
            '"kind":"local","name":"mul"}',
            'js_export\tdemo.src.lib.ops\t{"binding":"demo.src.lib.ops.neg",'
            '"kind":"local","name":"neg"}',
            'js_export\tdemo.src.lib.sub\t{"binding":"demo.src.lib.sub.sub",'
            '"kind":"local","name":"sub"}',
            'js_star_export\tdemo.src.lib.index\t["demo.src.lib.add","demo.src.lib.mul"]',
            f"ts_overload\tdemo.src.lib.mul\t[{signatures[0]},{signatures[1]}]",
        ]

    def test_the_star_sources_keep_the_order_written(self, tmp_path: Path) -> None:
        swapped = BARREL | {
            "src/lib/index.ts": 'export * from "./mul";\nexport * from "./add";\n'
        }

        lines = _index(swapped, tmp_path)

        assert _lines_of(lines, cs.HandoffKind.JS_STAR_EXPORT) == [
            'js_star_export\tdemo.src.lib.index\t["demo.src.lib.mul","demo.src.lib.add"]'
        ]

    def test_a_commonjs_module(self, tmp_path: Path) -> None:
        lines = _index(COMMONJS, tmp_path)

        # `legacy.js` exports one function whole; `tools.js` publishes its
        # own `twice` and the `legacy` it requires, and keeps `hidden` to
        # itself; `index.js` publishes `run`.
        assert _js_lines(lines) == [
            'js_commonjs_export\tdemo.lib.legacy\t{"binding":"demo.lib.legacy.main"}',
            'js_export\tdemo.index\t{"binding":"demo.index.run",'
            '"kind":"local","name":"run"}',
            'js_export\tdemo.lib.tools\t{"binding":"demo.lib.legacy",'
            '"kind":"reexport","name":"legacy"}',
            'js_export\tdemo.lib.tools\t{"binding":"demo.lib.tools.twice",'
            '"kind":"local","name":"twice"}',
        ]

    def test_a_workspace_import(self, tmp_path: Path) -> None:
        lines = _index(WORKSPACE, tmp_path)

        # Each package by its manifest's name, with its folder; the root's
        # too. The application's imports reach the core package's entries
        # through its `exports` map.
        assert _lines_of(lines, cs.HandoffKind.JS_PACKAGE) == [
            'js_package\t@acme/app\t{"path":"packages/app"}',
            'js_package\t@acme/core\t{"path":"packages/core"}',
            'js_package\tacme\t{"path":"."}',
        ]
        assert _lines_of(lines, cs.HandoffKind.IMPORTS) == [
            "imports\tdemo.packages.app.src.main\t"
            '{"square":"demo.packages.core.src.math.square",'
            '"version":"demo.packages.core.src.index.version"}'
        ]

    def test_a_tsconfig_alias(self, tmp_path: Path) -> None:
        lines = _index(TSCONFIG_ALIAS, tmp_path)

        # Each config found, in the order found: the root's first. Each
        # holds its own aliases, the targets from the root. The first file
        # of a folder gives its `baseUrl` and `customConditions`, each
        # through `extends`: the root's from its base, the application's
        # its own `baseUrl` and the root's conditions. The base and the
        # jsconfig give their folders nothing.
        assert _lines_of(lines, cs.HandoffKind.JS_TSCONFIG) == [
            'js_tsconfig\tapps/web/jsconfig.json\t{"order":3,"paths":[]}',
            'js_tsconfig\tapps/web/tsconfig.json\t{"base_url":"apps/web/src/",'
            '"custom_conditions":["source"],"order":2,'
            '"paths":[["#ui/","apps/web/src/ui/",true],["@/","apps/web/src/../../../src/",true]]}',
            'js_tsconfig\ttsconfig.base.json\t{"order":1,"paths":[]}',
            'js_tsconfig\ttsconfig.json\t{"base_url":"","custom_conditions":["source"],'
            '"order":0,"paths":[["@/","src/",true],["~config","src/config.ts",false]]}',
        ]
        # The aliases resolve the imports to the files they name.
        assert _lines_of(lines, cs.HandoffKind.IMPORTS) == [
            "imports\tdemo.apps.web.src.page\t"
            '{"button":"demo.apps.web.src.ui.button.button",'
            '"format":"demo.src.util.format.format"}',
            "imports\tdemo.src.main\t"
            '{"config":"demo.src.config.config","format":"demo.src.util.format.format"}',
        ]

    def test_a_lone_surrogate_is_written_as_its_escape(self, tmp_path: Path) -> None:
        # A manifest's or tsconfig's JSON spells a lone surrogate as an
        # escape, which Python holds in a str UTF-8 cannot encode: writing
        # the hand-off raised UnicodeEncodeError and ended the run.
        files = {
            "package.json": '{"name": "@acme/\\ud800"}',
            "tsconfig.json": (
                '{"compilerOptions": {"paths": {"@s/*": ["./src/\\udcff*"]}}}'
            ),
            "main.ts": "export const a = 1;\n",
        }

        lines = _index(files, tmp_path)

        assert _lines_of(lines, cs.HandoffKind.JS_PACKAGE) == [
            'js_package\t@acme/\\ud800\t{"path":"."}'
        ]
        assert _lines_of(lines, cs.HandoffKind.JS_TSCONFIG) == [
            'js_tsconfig\ttsconfig.json\t{"base_url":null,"custom_conditions":[],'
            '"order":0,"paths":[["@s/","./src/\\udcff",true]]}'
        ]

    @pytest.mark.parametrize(
        "language",
        [
            language
            for language in LANGUAGE_FIXTURES
            if language not in cs.JS_TS_LANGUAGES
        ],
    )
    def test_a_repository_without_js_or_ts_has_none(
        self, language: cs.SupportedLanguage, tmp_path: Path
    ) -> None:
        lines = _index(LANGUAGE_FIXTURES[language], tmp_path)

        assert lines[0] == "# cgr handoff index.txt 4"
        assert _js_lines(lines) == []


# A module outside every JS/TS module's imports, whose edit a sync re-parses
# alone.
_LONELY = ("lonely.py", "def lonely():\n    return 1\n")


class TestAfterAnEdit:
    # A sync by a new updater, as `cgr` runs one, parses the edited file and
    # what reaches it, and no JS/TS module here. The hand-off parses every
    # other module's imports on a copy of the import state (#3796), which
    # records what each JS/TS module exports too, and reads each unparsed
    # module's default and CommonJS exports and folded overloads off its
    # tree: `mul.ts`'s two signatures, `add.ts`'s and `app.ts`'s defaults and
    # `legacy.js`'s whole-module export are a fresh index's.
    @pytest.mark.parametrize(
        ("files", "dedicated"),
        [
            (BARREL, (cs.HandoffKind.JS_DEFAULT_EXPORT, cs.HandoffKind.TS_OVERLOAD)),
            (COMMONJS, (cs.HandoffKind.JS_COMMONJS_EXPORT,)),
        ],
        ids=["barrel", "commonjs"],
    )
    def test_the_export_tables_are_a_fresh_index_s(
        self,
        files: dict[str, str],
        dedicated: tuple[cs.HandoffKind, ...],
        tmp_path: Path,
    ) -> None:
        rel, text = _LONELY
        repo = _write(tmp_path / "repo", files | {rel: text})
        synced = tmp_path / "synced"
        with _embedded_graph(tmp_path / "synced.sqlite") as ingestor:
            _updater(repo, ingestor, synced, own_state=True).run()
            (repo / rel).write_text(text.replace("1", "2"), encoding="utf-8")
            force_mtime_after_cache(repo, repo / rel)
            _updater(repo, ingestor, synced, own_state=True).run()
        fresh = tmp_path / "fresh"
        with _embedded_graph(tmp_path / "fresh.sqlite") as ingestor:
            _updater(repo, ingestor, fresh).run()

        for kind in (
            cs.HandoffKind.JS_EXPORT,
            cs.HandoffKind.JS_STAR_EXPORT,
            cs.HandoffKind.JS_DEFAULT_EXPORT,
            cs.HandoffKind.JS_COMMONJS_EXPORT,
            cs.HandoffKind.TS_OVERLOAD,
        ):
            found = _lines_of(_written(synced), kind)
            assert found == _lines_of(_written(fresh), kind), kind
        # Rows, not two empty lists: each fixture has an export table and a
        # table only pass 2 fills.
        for kind in (cs.HandoffKind.JS_EXPORT, *dedicated):
            assert _lines_of(_written(synced), kind), kind

    # An edit to a JS/TS module reaches the modules it imports, whose
    # imports the run restores and whose default export it records; their
    # CommonJS exports and folded overloads are read for the hand-off.
    @pytest.mark.parametrize(
        ("files", "edited"),
        [(BARREL, "src/app.ts"), (COMMONJS, "index.js")],
        ids=["barrel", "commonjs"],
    )
    def test_the_tables_of_the_modules_an_edit_reaches_are_a_fresh_index_s(
        self, files: dict[str, str], edited: str, tmp_path: Path
    ) -> None:
        repo = _write(tmp_path / "repo", files)
        synced = tmp_path / "synced"
        with _embedded_graph(tmp_path / "synced.sqlite") as ingestor:
            _updater(repo, ingestor, synced, own_state=True).run()
            text = (repo / edited).read_text(encoding="utf-8")
            (repo / edited).write_text(text.replace("1", "5"), encoding="utf-8")
            force_mtime_after_cache(repo, repo / edited)
            _updater(repo, ingestor, synced, own_state=True).run()
        fresh = tmp_path / "fresh"
        with _embedded_graph(tmp_path / "fresh.sqlite") as ingestor:
            _updater(repo, ingestor, fresh).run()

        assert _js_lines(_written(synced)) == _js_lines(_written(fresh))


class TestAfterADeletion:
    # A reused updater, as the watcher and the MCP server keep one, after a
    # JS/TS file is deleted: its tables leave the index with its module, so
    # JS/TS's sections are a fresh index's of what is left.
    @pytest.mark.parametrize(
        ("files", "deleted"),
        [
            (BARREL, "src/app.ts"),
            (BARREL, "src/lib/mul.ts"),
            (COMMONJS, "lib/legacy.js"),
            (COMMONJS, "index.js"),
            (WORKSPACE, "packages/app/src/main.ts"),
        ],
    )
    def test_the_hand_off_is_a_fresh_index_s(
        self, files: dict[str, str], deleted: str, tmp_path: Path
    ) -> None:
        repo = _write(tmp_path / "repo", files)
        reused = tmp_path / "reused"
        with _embedded_graph(tmp_path / "reused.sqlite") as ingestor:
            updater = _updater(repo, ingestor, reused)
            updater.run()
            (repo / deleted).unlink()
            updater.run()
        fresh = tmp_path / "fresh"
        with _embedded_graph(tmp_path / "fresh.sqlite") as ingestor:
            _updater(repo, ingestor, fresh).run()

        assert _js_lines(_written(reused)) == _js_lines(_written(fresh))
