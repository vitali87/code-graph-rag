"""A destructure of a module namespace binds its names as a named import does (#3252)."""

from __future__ import annotations

from pathlib import Path

from codebase_rag import constants as cs
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from evals.cgr_graph import _StatefulIngestor

_U = 'export function pad(s) { return " " + s; }\nexport const api = { pad };\n'


def _calls(files: dict[str, str], root: Path) -> set[tuple[str, str, str]]:
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text, encoding="utf-8")
    store = _StatefulIngestor()
    parsers, queries = load_parsers()
    GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name="proj",
    ).run(force=True)
    return {
        (str(edge[1]), str(edge[4]), str(props.get(cs.KEY_RESOLUTION)))
        for edge, props in store.edge_props.items()
        if edge[2] == cs.RelationshipType.CALLS.value
        and str(edge[1]).startswith("proj.main")
    }


def test_esm_and_cjs_namespace_destructures_bind_exact(temp_repo: Path) -> None:
    esm = _calls(
        {
            "package.json": '{"type": "module"}\n',
            "u.js": _U,
            "main.js": (
                "const { pad } = U;\nconst { pad: p } = U;\n"
                'export function run() { return pad("y") + p("z"); }\n'
                'import * as U from "./u.js";\n'
            ),
        },
        temp_repo / "esm",
    )
    assert esm == {("proj.main.run", "proj.u.pad", cs.EdgeResolution.EXACT)}

    cjs = _calls(
        {
            "u.js": 'function pad(s) { return " " + s; }\nmodule.exports = { pad };\n',
            "main.js": (
                'const U = require("./u");\nconst { pad } = U;\n'
                'function run() { return pad("y"); }\nmodule.exports = { run };\n'
            ),
        },
        temp_repo / "cjs",
    )
    assert ("proj.main.run", "proj.u.pad", cs.EdgeResolution.EXACT) in cjs


def test_namespace_destructure_negative_boundaries(temp_repo: Path) -> None:
    obj = _calls(
        {
            "package.json": '{"type": "module"}\n',
            "u.js": _U,
            "main.js": (
                'import { api } from "./u.js";\nconst { pad } = api;\n'
                'export function run() { return pad("y"); }\n'
            ),
        },
        temp_repo / "obj",
    )
    assert ("proj.main.run", "proj.u.pad", cs.EdgeResolution.EXACT) not in obj

    pkg = _calls(
        {
            "package.json": '{"type": "module"}\n',
            "lib.js": "export class Item {\n  static Root() { return 1; }\n}\n",
            "main.js": (
                'import * as Prim from "some-pkg";\nconst { Item } = Prim;\n'
                "export function run() { return Item.Root(); }\n"
            ),
        },
        temp_repo / "pkg",
    )
    assert not any(callee.startswith("proj.lib") for _c, callee, _r in pkg)

    scoped = _calls(
        {
            "package.json": '{"type": "module"}\n',
            "a.js": 'export function run() { return "a"; }\n',
            "b.js": 'export function run() { return "b"; }\n',
            "main.js": (
                'import * as A from "./a.js";\nimport * as B from "./b.js";\n'
                "export function f() { const { run } = A; return run(); }\n"
                "export function g() { const { run } = B; return run(); }\n"
            ),
        },
        temp_repo / "scoped",
    )
    assert ("proj.main.f", "proj.b.run", cs.EdgeResolution.EXACT) not in scoped
    assert ("proj.main.g", "proj.a.run", cs.EdgeResolution.EXACT) not in scoped
