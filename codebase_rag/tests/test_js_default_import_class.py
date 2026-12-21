"""A default-imported JS/TS class types its instances as a named import does (#3179)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from codebase_rag import constants as cs
from codebase_rag.tests.conftest import create_and_run_updater, get_relationships

_JS = {
    "src/Store.js": "export default class Store {\n  fetch(k) { return k; }\n}\n",
    "src/use.js": (
        'import Store from "./Store.js";\n'
        'export function viaLocal() { const s = new Store(); return s.fetch("k"); }\n'
        'export function viaNew() { return new Store().fetch("k"); }\n'
        "export class Cache {\n"
        "  constructor() { this.store = new Store(); }\n"
        "  fetch(k) { return this.store.fetch(k); }\n"
        "}\n"
    ),
    "src/Utils.js": "class Utils {\n  createDefaultTexture(t) { return t; }\n}\nexport default Utils;\n",
    "src/Backend.js": (
        'import Utils from "./Utils.js";\n'
        "export class Backend {\n"
        "  constructor() { this.textureUtils = new Utils(); }\n"
        "  createDefaultTexture(t) { return this.textureUtils.createDefaultTexture(t); }\n"
        "}\n"
        "export function make() { const u = new Utils(); return u.createDefaultTexture(1); }\n"
    ),
    "src/Anon.js": "export default class {\n  ping() { return 1; }\n}\n",
    "src/anon_use.js": 'import Anon from "./Anon.js";\nexport function pinged() { return new Anon().ping(); }\n',
    "src/Named.js": "export class Named {\n  fetch(k) { return k; }\n}\n",
    "src/named_use.js": 'import { Named } from "./Named.js";\nexport function viaNamed() { return new Named().fetch("k"); }\n',
}
_TS = {
    "src/Store.ts": "export default class Store {\n  lookup(k: string): string { return k; }\n}\n",
    "src/Other.ts": "export class Other {\n  lookup(k: string): string { return k; }\n}\n",
    "src/param.ts": 'import Store from "./Store";\nexport function viaParam(s: Store) { return s.lookup("k"); }\n',
    "src/both.ts": (
        'import Store from "./Store";\nimport { Other } from "./Other";\n'
        'export function viaBoth(s: Store, o: Other) { return s.lookup("k"); }\n'
    ),
    "src/use.ts": (
        'import Store from "./Store";\n'
        'export function viaLocal() { const s = new Store(); return s.lookup("k"); }\n'
        "export class Cache {\n"
        "  private store: Store = new Store();\n"
        "  lookup(k: string): string { return this.store.lookup(k); }\n"
        "}\n"
    ),
}


def _calls(
    root: Path, files: dict[str, str], grammar: str
) -> dict[tuple[str, str], str]:
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text, encoding="utf-8")
    mock = MagicMock()
    create_and_run_updater(root, mock, skip_if_missing=grammar)
    return {
        (str(c.args[0][2]).split(".", 1)[1], str(c.args[2][2]).split(".", 1)[1]): str(
            (c.kwargs.get("properties") or {}).get(cs.KEY_RESOLUTION)
        )
        for c in get_relationships(mock, cs.RelationshipType.CALLS)
    }


def _callees(calls: dict[tuple[str, str], str], caller: str) -> dict[str, str]:
    return {to: res for (src, to), res in calls.items() if src == caller}


def test_default_imported_js_and_ts_classes_type_instances_without_self_loops(
    tmp_path: Path,
) -> None:
    js = _calls(tmp_path / "jsdefcls", _JS, "javascript")
    for caller, callee in (
        ("src.use.viaLocal", "src.Store.Store.fetch"),
        ("src.use.viaNew", "src.Store.Store.fetch"),
        ("src.Backend.make", "src.Utils.Utils.createDefaultTexture"),
        ("src.named_use.viaNamed", "src.Named.Named.fetch"),
        ("src.anon_use.pinged", "src.Anon.default.ping"),
    ):
        assert _callees(js, caller) == {callee: "exact"}, caller
    assert ("src.use.Cache.fetch", "src.use.Cache.fetch") not in js
    assert (
        "src.Backend.Backend.createDefaultTexture",
        "src.Backend.Backend.createDefaultTexture",
    ) not in js

    ts = _calls(tmp_path / "tsdefcls", _TS, "typescript")
    for caller, callee in (
        ("src.param.viaParam", "src.Store.Store.lookup"),
        ("src.use.viaLocal", "src.Store.Store.lookup"),
    ):
        assert _callees(ts, caller) == {callee: "exact"}, caller
    assert ("src.use.Cache.lookup", "src.use.Cache.lookup") not in ts
    assert ("src.both.viaBoth", "src.Other.Other.lookup") not in ts
