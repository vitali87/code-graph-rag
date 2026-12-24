"""An unused module-level arrow const is dead code, like an unused function (issue #2857)."""

from __future__ import annotations

from pathlib import Path

from codebase_rag.tests.test_js_ts_separate_export_class_members import (
    _dead,
    _index,
)

_ISSUE_TS = """\
const unusedArrow = () => 1;
const unusedAsyncArrow = async () => 2;
function unusedFunc() { return 3; }
export function entry() { return 4; }
"""

_LIVE_TSX = """\
import { register } from "./bus";

const called = () => 1;
const callback = (x: number) => x;
const Card = () => <div />;
function named() { return 2; }
const alias = named;
const handlers: { [k: string]: () => number } = {};
handlers.onLoad = () => 3;

export const exported = () => 4;

export function App() {
    register(alias);
    return [called(), [1].map(callback), <Card />];
}
"""


def test_unused_inline_function_declarators_are_dead(tmp_path: Path) -> None:
    dead = _dead(_index(tmp_path / "issue", {"m.ts": _ISSUE_TS}))
    assert {"m.unusedArrow", "m.unusedAsyncArrow", "m.unusedFunc"} <= dead
    assert "m.entry" not in dead

    for idx, (file_name, declaration, name) in enumerate(
        (
            ("m.js", "const unusedArrow = () => 1;", "unusedArrow"),
            ("m.js", "let unusedExpr = function () { return 1; };", "unusedExpr"),
            ("m.js", "var unusedGen = function* () { yield 1; };", "unusedGen"),
            ("m.ts", "const typed: () => number = () => 1;", "typed"),
            ("m.tsx", "const Unused = () => <div />;", "Unused"),
            ("m.js", "const same = function same() { return 1; };", "same"),
        )
    ):
        src = f"{declaration}\nexport function entry() {{ return 4; }}\n"
        assert f"m.{name}" in _dead(_index(tmp_path / f"decl_{idx}", {file_name: src}))


def test_used_and_separately_exported_arrow_consts_stay_live(tmp_path: Path) -> None:
    live_dead = _dead(
        _index(
            tmp_path / "live",
            {
                "app.tsx": _LIVE_TSX,
                "bus.ts": "export function register(f: unknown) {}\n",
            },
        )
    )
    for name in ("called", "callback", "Card", "named", "exported", "App"):
        assert f"app.{name}" not in live_dead, name

    for idx, (file_name, export) in enumerate(
        (
            ("m.ts", "export { later };"),
            ("m.ts", "export default later;"),
            ("m.js", "module.exports = { later };"),
            ("m.js", "exports.later = later;"),
        )
    ):
        src = f"const later = () => 1;\n{export}\n"
        assert "m.later" not in _dead(_index(tmp_path / f"exp_{idx}", {file_name: src}))


def test_function_registered_under_another_name_stays_live(tmp_path: Path) -> None:
    for idx, (file_name, declaration, use) in enumerate(
        (
            ("m.js", "const run = function worker() { return 1; };", "run()"),
            ("m.ts", "const run = function worker() { return 1; };", "run()"),
            ("m.js", "const gen = function* worker() { yield 1; };", "gen()"),
            (
                "m.ts",
                "const cb = function worker(x: number) { return x; };",
                "[1].map(cb)",
            ),
            ("m.js", "const bound = (() => 1).bind(null);", "bound()"),
        )
    ):
        src = f"{declaration}\nexport function entry() {{ return {use}; }}\n"
        assert _dead(_index(tmp_path / f"alias_{idx}", {file_name: src})) == set()
