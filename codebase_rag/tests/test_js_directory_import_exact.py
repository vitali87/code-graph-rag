"""A JS/TS import of a directory binds its `index` module exactly (#3249)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.tests.conftest import create_and_run_updater
from evals.cgr_graph import _StatefulIngestor

_TS_INDEX = (
    "export function pad(s: string, n: number): string { return s.padStart(n); }\n"
)
_JS_INDEX = "export function trim(s) { return s.trim(); }\n"
_ADD = "export function add(a: number, b: number): number { return a + b; }\n"

_CASES = [
    (
        "web/a.ts",
        'import { pad } from "./fmt";\n'
        "export function viaDir(x: string): string { return pad(x, 4); }\n",
        "web.a.viaDir",
        "web.fmt.index.pad",
    ),
    (
        "web/ns.ts",
        'import * as fmt from "./fmt";\n'
        "export function viaNs(x: string): string { return fmt.pad(x, 4); }\n",
        "web.ns.viaNs",
        "web.fmt.index.pad",
    ),
    (
        "web/deep/c.ts",
        'import { pad } from "../fmt";\n'
        "export function viaParent(x: string): string { return pad(x, 4); }\n",
        "web.deep.c.viaParent",
        "web.fmt.index.pad",
    ),
    (
        "js/a.js",
        'import { trim } from "./fmt";\nexport function viaDirJs(x) { return trim(x); }\n',
        "js.a.viaDirJs",
        "js.fmt.index.trim",
    ),
    (
        "js/c.js",
        'const { trim } = require("./fmt");\n'
        "function viaRequire(x) { return trim(x); }\nmodule.exports = { viaRequire };\n",
        "js.c.viaRequire",
        "js.fmt.index.trim",
    ),
    (
        "web/b.ts",
        'import { pad } from "./fmt/index";\n'
        "export function viaIndex(x: string): string { return pad(x, 4); }\n",
        "web.b.viaIndex",
        "web.fmt.index.pad",
    ),
]


def _calls(repo: Path, mock: MagicMock) -> dict[str, set[tuple[str, str]]]:
    prefix = f"{repo.name}."
    out: dict[str, set[tuple[str, str]]] = {}
    for c in mock.ensure_relationship_batch.call_args_list:
        if c.args[1] != cs.RelationshipType.CALLS.value:
            continue
        props = (
            c.kwargs.get("properties") or (c.args[3] if len(c.args) > 3 else {}) or {}
        )
        out.setdefault(str(c.args[0][2]).removeprefix(prefix), set()).add(
            (str(c.args[2][2]).removeprefix(prefix), str(props.get(cs.KEY_RESOLUTION)))
        )
    return out


def _write(repo: Path, files: dict[str, str]) -> None:
    for rel, text in files.items():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(text, encoding="utf-8")


def _run(
    repo: Path, files: dict[str, str]
) -> tuple[dict[str, set[tuple[str, str]]], GraphUpdater]:
    _write(repo, files)
    mock = MagicMock()
    updater = create_and_run_updater(repo, mock)
    return _calls(repo, mock), updater


def test_directory_imports_bind_index_module_exactly(temp_repo: Path) -> None:
    files = {"web/fmt/index.ts": _TS_INDEX, "js/fmt/index.js": _JS_INDEX}
    for rel, text, _caller, _callee in _CASES:
        files[rel] = text
    calls, _ = _run(temp_repo / "all_dir", files)
    for _rel, _text, caller, callee in _CASES:
        assert calls.get(caller) == {(callee, cs.EdgeResolution.EXACT)}, (caller, calls)


def test_file_precedence_missing_index_and_explicit_extension(temp_repo: Path) -> None:
    # Sibling file `fmt.ts` wins over `fmt/index.ts`.
    calls, _ = _run(
        temp_repo / "file_wins",
        {
            "web/fmt/index.ts": _TS_INDEX,
            "web/fmt.ts": "export function pad(s: string): string { return s; }\n",
            "web/a.ts": 'import { pad } from "./fmt";\n'
            "export function viaDir(x: string): string { return pad(x); }\n",
        },
    )
    assert calls.get("web.a.viaDir") == {("web.fmt.pad", cs.EdgeResolution.EXACT)}

    # Directory without index is not rewritten.
    _, upd_no_idx = _run(
        temp_repo / "no_idx",
        {
            "web/fmt/pad.ts": _TS_INDEX,
            "web/a.ts": 'import { pad } from "./fmt";\n'
            "export function viaDir(x: string): string { return pad(x, 4); }\n",
        },
    )
    assert (
        upd_no_idx.factory.import_processor.import_mapping["no_idx.web.a"]["pad"]
        == "no_idx.web.fmt.pad"
    )

    # Explicit `.js` extension never names directory index.
    calls_ext, upd_ext = _run(
        temp_repo / "ext_neg",
        {
            "js/fmt/index.js": _JS_INDEX,
            "js/a.js": 'import { trim } from "./fmt.js";\n'
            "export function viaExt(x) { return trim(x); }\n",
        },
    )
    assert (
        upd_ext.factory.import_processor.import_mapping["ext_neg.js.a"]["trim"]
        == "ext_neg.js.fmt.trim"
    )
    assert ("js.fmt.index.trim", cs.EdgeResolution.EXACT) not in calls_ext.get(
        "js.a.viaExt", set()
    )


def test_namespace_reexported_directory_nesting_shadowing_and_isolation(
    temp_repo: Path,
) -> None:
    for namespace in ("math", "m"):
        calls, _ = _run(
            temp_repo / f"ns_{namespace}",
            {
                "src/lib/math/add.ts": _ADD,
                "src/lib/math/index.ts": 'export * from "./add";\n',
                "src/lib/index.ts": f'export * as {namespace} from "./math";\n',
                "src/app.ts": f'import {{ {namespace} }} from "./lib";\n'
                f"export function run(): number {{ return {namespace}.add(1, 2); }}\n",
            },
        )
        assert calls.get("src.app.run") == {
            ("src.lib.math.add.add", cs.EdgeResolution.EXACT)
        }

    # Local shadowing, nested namespace exports, and stopping at named module.
    calls, _ = _run(
        temp_repo / "ns_complex",
        {
            "src/shadow/ops.ts": _ADD,
            "src/shadow/index.ts": 'export * from "./ops";\n',
            "src/shadow_app.ts": (
                'import * as math from "./shadow";\n'
                "class Local { add(a: number, b: number): number { return a - b; } }\n"
                "export function run(): number { const math = new Local(); return math.add(1, 2); }\n"
            ),
            "src/nested/util.ts": _ADD,
            "src/nested/math.ts": 'export * as util from "./util";\n',
            "src/nested/index.ts": 'export * as math from "./math";\n',
            "src/nested_app.ts": (
                'import { math } from "./nested";\n'
                "export function run(): number { return math.util.add(1, 2); }\n"
            ),
            "src/stop/ops.ts": _ADD,
            "src/stop/other.ts": _ADD,
            "src/stop/index.ts": (
                'export * as math from "./ops";\nexport * as ops from "./other";\n'
            ),
            "src/stop_app.ts": (
                'import { math, ops } from "./stop";\n'
                "export function run(): number { return math.add(1, 2); }\n"
                "export function other(): number { return ops.add(1, 2); }\n"
            ),
        },
    )
    assert calls.get("src.shadow_app.run") == {
        ("src.shadow_app.Local.add", cs.EdgeResolution.EXACT)
    }
    assert calls.get("src.nested_app.run") == {
        ("src.nested.util.add", cs.EdgeResolution.EXACT)
    }
    assert calls.get("src.stop_app.run") == {
        ("src.stop.ops.add", cs.EdgeResolution.EXACT)
    }
    assert calls.get("src.stop_app.other") == {
        ("src.stop.other.add", cs.EdgeResolution.EXACT)
    }

    # `export * as math` does not rebind the barrel's own `import * as math` (both orders).
    for idx, barrel in enumerate(
        (
            'import * as math from "./local";\nexport * as math from "./remote";\n',
            'export * as math from "./remote";\nimport * as math from "./local";\n',
        )
    ):
        b_calls, _ = _run(
            temp_repo / f"order_{idx}",
            {
                "src/local.ts": _ADD,
                "src/remote.ts": _ADD,
                "src/barrel.ts": f"{barrel}export function run(): number {{ return math.add(1, 2); }}\n",
                "src/app.ts": (
                    'import { math } from "./barrel";\n'
                    "export function use(): number { return math.add(1, 2); }\n"
                ),
            },
        )
        assert b_calls.get("src.barrel.run") == {
            ("src.local.add", cs.EdgeResolution.EXACT)
        }
        assert b_calls.get("src.app.use") == {
            ("src.remote.add", cs.EdgeResolution.EXACT)
        }


def test_star_and_named_reexport_boundaries_with_module_name_collisions(
    temp_repo: Path,
) -> None:
    calls, _ = _run(
        temp_repo / "reexports",
        {
            "src/inner/ops.ts": _ADD,
            "src/inner/index.ts": 'export * as math from "./ops";\n',
            "src/outer/index.ts": 'export * from "../inner";\n',
            "src/star_app.ts": (
                'import { math } from "./outer";\n'
                "export function run(): number { return math.add(1, 2); }\n"
            ),
            "src/lib/util.ts": _ADD,
            "src/lib.ts": "export function other(): number { return 0; }\n",
            "src/barrel.ts": 'export * from "./lib";\n',
            "src/unexported_app.ts": (
                'import { util } from "./barrel";\n'
                "export function run(): number { return util.add(1, 2); }\n"
            ),
            "src/ops.ts": "export function bar(): number { return 1; }\n",
            "src/a.ts": 'export { bar as foo } from "./ops";\n',
            "src/a/foo.ts": "export function other(): number { return 2; }\n",
            "src/b.ts": 'export { foo } from "./a";\n',
            "src/named_app.ts": (
                'import { foo } from "./b";\n'
                "export function run(): number { return foo(); }\n"
            ),
        },
    )
    assert calls.get("src.star_app.run") == {
        ("src.inner.ops.add", cs.EdgeResolution.EXACT)
    }
    assert ("src.lib.util.add", cs.EdgeResolution.EXACT) not in calls.get(
        "src.unexported_app.run", set()
    )
    assert calls.get("src.named_app.run") == {("src.ops.bar", cs.EdgeResolution.EXACT)}


def test_an_explicit_extension_follows_once_the_file_exists(tmp_path: Path) -> None:
    if "javascript" not in load_parsers()[0]:
        pytest.skip("javascript parser not available")
    root = tmp_path / "repo"
    _write(
        root,
        {
            "js/fmt/index.js": _JS_INDEX,
            "js/ops.js": "export function trim(s) { return s.trim(); }\n",
            "js/a.js": 'import { clean } from "./fmt.js";\n'
            "export function viaExt(x) { return clean(x); }\n",
        },
    )
    store = _StatefulIngestor()
    parsers, queries = load_parsers()
    updater = GraphUpdater(
        ingestor=store, repo_path=root, parsers=parsers, queries=queries
    )
    updater.run(force=True)

    _write(root, {"js/fmt.js": 'export { trim as clean } from "./ops.js";\n'})
    updater.reingest(["js/fmt.js", "js/a.js"])

    calls = {
        (str(edge[1]), str(edge[4]), str(store.props_for(edge).get(cs.KEY_RESOLUTION)))
        for edge in store.edges
        if edge[2] == cs.RelationshipType.CALLS.value
    }
    assert ("repo.js.a.viaExt", "repo.js.ops.trim", cs.EdgeResolution.EXACT) in calls


@pytest.mark.parametrize("barrel", ["inner", "outer"])
def test_missing_file_through_inner_barrels_never_reaches_index(
    temp_repo: Path, barrel: str
) -> None:
    calls, _ = _run(
        temp_repo / "missing_file",
        {
            "fmt/index.js": _JS_INDEX,
            "inner.js": 'export * as tools from "./fmt.js";\n'
            'export { trim as named } from "./fmt.js";\n'
            'export * from "./fmt.js";\n'
            'export * as valid from "./fmt";\n',
            "outer.js": 'export * from "./inner";\n',
            "app.js": f'import {{tools, valid, named, trim}} from "./{barrel}";\n'
            "export function viaNs(x) { return tools.trim(x); }\n"
            "export function viaName(x) { return named(x); }\n"
            "export function viaStar(x) { return trim(x); }\n"
            "export function viaDir(x) { return valid.trim(x); }\n",
        },
    )
    exact = ("fmt.index.trim", cs.EdgeResolution.EXACT)
    assert calls.get("app.viaDir") == {exact}
    for caller in ("app.viaNs", "app.viaName", "app.viaStar"):
        assert exact not in calls.get(caller, set()), (caller, calls)


@pytest.mark.parametrize("export_first", [True, False])
def test_namespace_export_has_its_own_import_site(
    temp_repo: Path, export_first: bool
) -> None:
    local = 'import * as math from "./local";\n'
    remote = 'export * as math from "./remote";\n'
    repo = temp_repo / "sites"
    _write(
        repo,
        {
            "local.ts": _ADD,
            "remote.ts": _ADD,
            "barrel.ts": remote + local if export_first else local + remote,
        },
    )
    mock = MagicMock()
    create_and_run_updater(repo, mock)
    sites = {
        edge.args[2][2]: (edge.kwargs.get("properties") or edge.args[3])[cs.KEY_LINE]
        for edge in mock.ensure_relationship_batch.call_args_list
        if edge.args[1] == cs.RelationshipType.IMPORTS
        and edge.args[0][2] == "sites.barrel"
    }
    assert sites == {
        "sites.local": 2 if export_first else 1,
        "sites.remote": 1 if export_first else 2,
    }


@pytest.mark.parametrize(
    "source", ['* as math from "./ops"', '{ math } from "./barrel"']
)
def test_parameter_shadows_namespace_only_in_its_caller(
    temp_repo: Path, source: str
) -> None:
    calls, _ = _run(
        temp_repo / "param",
        {
            "ops.ts": _ADD,
            "barrel.ts": 'export * as math from "./ops";\n',
            "app.ts": f"import {source};\n"
            "class Local { add() { return 42; } }\n"
            "export function direct() { return math.add(1, 2); }\n"
            "export function viaParam(math) { return math.add(1, 2); }\n"
            "export function typed(math: Local) { return math.add(); }\n",
        },
    )
    assert calls.get("app.direct") == {("ops.add", cs.EdgeResolution.EXACT)}
    assert not calls.get("app.viaParam")
    assert ("ops.add", cs.EdgeResolution.EXACT) not in calls.get("app.typed", set())


def test_incremental_sync_restores_namespace_reexport_targets(temp_repo: Path) -> None:
    # Greptile P1, PR #4047: syncing an edited importer with a fresh updater
    # must follow `export * as math from "./ops"` from the restored barrel so
    # `ops.ts`'s re-exports (`add as plus`) load and `math.plus()` stays exact.
    repo = temp_repo / "sync_ns"
    _write(
        repo,
        {
            "impl.ts": _ADD,
            "ops.ts": 'export { add as plus } from "./impl";\n',
            "barrel.ts": 'export * as math from "./ops";\n',
            "app.ts": (
                'import { math } from "./barrel";\n'
                "export function run(): number { return math.plus(1, 2); }\n"
            ),
        },
    )
    parsers, queries = load_parsers()
    store = _StatefulIngestor()

    def _new_updater() -> GraphUpdater:
        return GraphUpdater(
            ingestor=store,
            repo_path=repo,
            parsers=parsers,
            queries=queries,
            project_name=repo.name,
        )

    _new_updater().run(force=True)
    (repo / "app.ts").write_text(
        'import { math } from "./barrel";\n'
        "export function run(): number { return math.plus(3, 4); }\n",
        encoding="utf-8",
    )
    _new_updater().reingest(["app.ts"], deleted=[])
    edges = {
        (str(edge[4]), str(store.props_for(edge).get(cs.KEY_RESOLUTION)))
        for edge in store.keyed_edges
        if edge[1] == "sync_ns.app.run" and edge[2] == cs.RelationshipType.CALLS.value
    }
    assert edges == {("sync_ns.impl.add", cs.EdgeResolution.EXACT.value)}
