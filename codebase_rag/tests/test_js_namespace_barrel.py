"""Issue #2933: a namespace import of a barrel file reaches what it re-exports."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from codebase_rag.tests.test_rename_op import _index, _write

APP = """\
import * as dir from "./classic";
import * as idxJs from "./classic/index.js";
import * as idx from "./classic/index";
import * as schemasJs from "./classic/schemas.js";
import * as top from "./v4/index.js";
import * as renamed from "./renamed/index.js";
import * as ambiguous from "./ambiguous/index.js";
import * as priv from "./private/index.js";
import * as mixed from "./mixed/index.js";
import * as consts from "./consts/index.js";
import * as clauses from "./clauses/index.js";

export function nsDirImport() { return dir.object({}); }
export function nsIndexJs() { return idxJs.object({}); }
export function nsIndex() { return idx.object({}); }
export function nsChain() { return top.number(1); }
export function nsRenamed() { return renamed.make(); }
export function nsDefiningModuleJs() { return schemasJs.object({}); }
export function nsNotExported() { return idxJs.internal(); }
export function nsAmbiguous() { return ambiguous.clash(); }
export function nsMissing() { return idxJs.nothing(); }
export function nsPrivate() { return priv.helper(); }
export function nsPrivateBesideExported() { return mixed.pick(); }
export function nsExportedConst() { return consts.make(); }
export function nsExportClause() { return clauses.later(); }
"""

FILES = {
    "src/classic/schemas.ts": (
        "export function object(shape: object) { return shape; }\n"
        "export function number(n: number) { return n; }\n"
    ),
    "src/classic/internal.ts": "export function internal() { return 1; }\n",
    "src/classic/index.ts": 'export * from "./schemas";\n',
    "src/v4/index.ts": 'export * from "../classic/index.js";\n',
    "src/renamed/impl.ts": "export function build() { return 2; }\n",
    "src/renamed/index.ts": 'export { build as make } from "./impl";\n',
    "src/ambiguous/a.ts": "export function clash() { return 1; }\n",
    "src/ambiguous/b.ts": "export function clash() { return 2; }\n",
    "src/ambiguous/index.ts": 'export * from "./a";\nexport * from "./b";\n',
    "src/private/hidden.ts": (
        "function helper() { return 1; }\nexport function shown() { return helper(); }\n"
    ),
    "src/private/index.ts": 'export * from "./hidden";\n',
    "src/mixed/a.ts": (
        "function pick() { return 1; }\nexport function other() { return pick(); }\n"
    ),
    "src/mixed/b.ts": "export function pick() { return 2; }\n",
    "src/mixed/index.ts": 'export * from "./a";\nexport * from "./b";\n',
    "src/consts/impl.ts": "export const make = () => 1;\n",
    "src/consts/index.ts": 'export * from "./impl";\n',
    "src/clauses/impl.ts": "function later() { return 1; }\nexport { later };\n",
    "src/clauses/index.ts": 'export * from "./impl";\n',
    "src/app.ts": APP,
}


def test_namespace_import_of_barrel_reexports_and_visibility_boundaries(
    tmp_path: Path,
) -> None:
    root = tmp_path / "barrel"
    for path, text in FILES.items():
        _write(root, path, text)
    graph = _index(root, MagicMock())
    prefix = f"{graph.project}."

    def _callees(caller: str) -> dict[str, str]:
        return {
            dst.removeprefix(prefix): str(props.get("resolution"))
            for src, rel, dst, props in graph.edges
            if rel == "CALLS" and src == f"{prefix}src.app.{caller}"
        }

    for caller, callee in (
        ("nsIndexJs", "src.classic.schemas.object"),
        ("nsIndex", "src.classic.schemas.object"),
        ("nsChain", "src.classic.schemas.number"),
        ("nsRenamed", "src.renamed.impl.build"),
        ("nsPrivateBesideExported", "src.mixed.b.pick"),
        ("nsDirImport", "src.classic.schemas.object"),
        ("nsDefiningModuleJs", "src.classic.schemas.object"),
        ("nsExportedConst", "src.consts.impl.make"),
        ("nsExportClause", "src.clauses.impl.later"),
    ):
        assert _callees(caller) == {callee: "exact"}, caller

    for caller in ("nsAmbiguous", "nsMissing", "nsNotExported", "nsPrivate"):
        assert _callees(caller) == {}, caller
