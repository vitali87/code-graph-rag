"""A JS/TS method call does not also call a same-named top-level function (#3174)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.editing.rename import rename
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.tests.conftest import create_and_run_updater, get_relationships
from codebase_rag.tests.test_rename_op import _index
from evals.cgr_graph import _StatefulIngestor

_STORE = (
    'export function get(key: string): string { return "module-level " + key; }\n\n'
    "export class Store {\n"
    '  get(key: string): string { return "method " + key; }\n'
    "}\n"
)
_USE = (
    'import { Store, get } from "./store";\n'
    'export function run(s: Store): string { return s.get("a"); }\n'
    'export function viaNew(): string { return new Store().get("b"); }\n'
    'export function bare(): string { return get("c"); }\n'
)
_FILES = {
    "src/store.ts": _STORE,
    "src/use.ts": _USE,
    "src/plain.js": (
        "function parse(text) { return text.trim(); }\n"
        "class Parser {\n"
        "  parse(text) { return text; }\n"
        "  run(text) { return this.parse(text); }\n"
        "}\nmodule.exports = { parse, Parser };\n"
    ),
    "src/lifecycle.ts": (
        "export function dispose(items: { dispose(): void }[]): void {\n"
        "  for (const item of items) item.dispose();\n}\n"
        "export class DisposableStore { dispose(): void {} }\n"
        "export function teardown(store: DisposableStore): void { store.dispose(); }\n"
    ),
    "src/ns.ts": (
        "export namespace Outer { export namespace Inner { export function deep(): number { return 1; } } }\n"
        "export function deep(): number { return 2; }\n"
        "export function viaNamespace(): number { return Outer.Inner.deep(); }\n"
    ),
    "src/view.js": (
        "function View(name) { this.name = name; this.lookup(name) }\n"
        "View.prototype.lookup = function lookup(name) { return name }\n"
        "module.exports = View\n"
    ),
    "src/below.js": (
        "function View(name) { this.name = name }\n"
        "View.prototype.lookup = function lookup(name) {\n  return name\n}\n\n"
        'function lookup(name) { return "free " + name }\n'
        "module.exports = { View, lookup }\n"
    ),
    "src/belowuse.js": (
        'const { View } = require("./below");\n'
        "function make() { return new View('y').lookup('z'); }\n"
        "module.exports = { make };\n"
    ),
}


def _write(root: Path) -> None:
    for rel, text in _FILES.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text, encoding="utf-8")


def _short(qn: str) -> str:
    return qn.split(".src.", 1)[-1]


def test_member_calls_target_methods_while_prototype_twins_stay_paired(
    temp_repo: Path,
) -> None:
    root = temp_repo / "tstwin"
    _write(root)
    mock = MagicMock()
    create_and_run_updater(root, mock, skip_if_missing="typescript")
    calls: dict[str, set[str]] = {}
    for c in get_relationships(mock, cs.RelationshipType.CALLS):
        calls.setdefault(_short(str(c.args[0][2])), set()).add(
            _short(str(c.args[2][2]))
        )

    for caller, expected in (
        ("use.run", {"store.Store.get"}),
        ("use.viaNew", {"store.Store.get"}),
        ("plain.Parser.run", {"plain.Parser.parse"}),
        ("lifecycle.teardown", {"lifecycle.DisposableStore.dispose"}),
        ("ns.viaNamespace", {"ns.Outer.Inner.deep"}),
        ("use.bare", {"store.get"}),
        ("view.View", {"view.View.lookup", "view.lookup"}),
    ):
        assert calls.get(caller) == expected, (caller, calls)
    below_targets = {t for t in calls.get("belowuse.make", set()) if "lookup" in t}
    assert below_targets == {"below.View.lookup", "below.lookup"}


def test_rename_of_the_free_function_leaves_the_method_calls(temp_repo: Path) -> None:
    _write(temp_repo)
    graph = _index(temp_repo, MagicMock())
    report = rename(
        temp_repo,
        graph.fetch_all,
        graph.project,
        f"{graph.project}.src.store.get",
        "fetchValue",
    )
    assert report.applied, report.message
    use = (temp_repo / "src/use.ts").read_text()
    assert 'return fetchValue("c");' in use
    assert 's.get("a")' in use
    assert 'new Store().get("b")' in use
    assert "  get(key: string)" in (temp_repo / "src/store.ts").read_text()


def test_incremental_sync_preserves_twins_markers_and_one_line_separation(
    temp_repo: Path,
) -> None:
    parsers, queries = load_parsers()
    if "typescript" not in parsers or "javascript" not in parsers:
        pytest.skip("js/ts parsers not available")

    def _sync(repo: Path, store: _StatefulIngestor, force: bool) -> dict[str, set[str]]:
        GraphUpdater(
            ingestor=store, repo_path=repo, parsers=parsers, queries=queries
        ).run(force=force)
        out: dict[str, set[str]] = {}
        for _, source, rel, _, target in store.edges:
            if rel == cs.RelationshipType.CALLS.value:
                out.setdefault(_short(str(source)), set()).add(_short(str(target)))
        return out

    # 1. Prototype twin survives caller sync, unrelated Store.get/get stays apart.
    r1 = temp_repo / "twins"
    _write(r1)
    st1 = _StatefulIngestor()
    _sync(r1, st1, force=True)
    (r1 / "src/use.ts").write_text(_USE + "// touched\n", encoding="utf-8")
    (r1 / "src/caller.js").write_text(
        'const View = require("./view");\n'
        "function make() { return new View('y').lookup('z'); }\n"
        "module.exports = { make };\n",
        encoding="utf-8",
    )
    after = _sync(r1, st1, force=False)
    clean = _sync(r1, _StatefulIngestor(), force=True)
    assert after.get("use.run") == {"store.Store.get"}
    assert {"view.View.lookup", "view.lookup"} <= after.get("caller.make", set())
    assert after.get("caller.make") == clean.get("caller.make")

    # 2. One-line methods `A.get` and `B.get` stay separate after caller sync.
    r2 = temp_repo / "oneline"
    (r2 / "src").mkdir(parents=True)
    (r2 / "src/oneline.ts").write_text(
        "export class A { get(): number { return 1; } } "
        "export class B { get(): number { return 2; } }\n",
        encoding="utf-8",
    )
    one_caller = 'import { A } from "./oneline";\nexport function viaA(a: A): number { return a.get(); }\n'
    (r2 / "src/oneuse.ts").write_text(one_caller, encoding="utf-8")
    st2 = _StatefulIngestor()
    assert _sync(r2, st2, force=True).get("oneuse.viaA") == {"oneline.A.get"}
    (r2 / "src/oneuse.ts").write_text(one_caller + "// touched\n", encoding="utf-8")
    assert _sync(r2, st2, force=False).get("oneuse.viaA") == {"oneline.A.get"}

    # 3. Prototype twin carrying `@line` duplicate marker stays paired across sync.
    r3 = temp_repo / "marker"
    (r3 / "src").mkdir(parents=True)
    (r3 / "src/shadow.js").write_text(
        'function lookup(name) { return "free " + name }\n'
        "function View(name) { this.name = name }\n"
        "View.prototype.lookup = function lookup(name) {\n  return name\n}\n"
        "module.exports = { View, lookup }\n",
        encoding="utf-8",
    )
    sh_caller = (
        'const { View } = require("./shadow");\n'
        "function make() { return new View('y').lookup('z'); }\n"
        "module.exports = { make };\n"
    )
    (r3 / "src/shadowuse.js").write_text(sh_caller, encoding="utf-8")
    st3 = _StatefulIngestor()
    expected = {"shadow.View.lookup", "shadow.lookup@3"}
    assert {
        t
        for t in _sync(r3, st3, force=True).get("shadowuse.make", set())
        if "lookup" in t
    } == expected
    (r3 / "src/shadowuse.js").write_text(sh_caller + "// touched\n", encoding="utf-8")
    assert {
        t
        for t in _sync(r3, st3, force=False).get("shadowuse.make", set())
        if "lookup" in t
    } == expected
