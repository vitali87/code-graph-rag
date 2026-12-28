"""Calls through factory-produced module constants (#3604)."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.tests.conftest import get_relationships, run_updater


def _targets(
    root: Path, mock: MagicMock, files: dict[str, str]
) -> dict[str, set[tuple[str, str]]]:
    for name, source in files.items():
        (root / name).write_text(source, encoding="utf-8")
    run_updater(root, mock)
    targets: dict[str, set[tuple[str, str]]] = {}
    for edge in get_relationships(mock, cs.RelationshipType.CALLS.value):
        caller, _, callee = edge.args[:3]
        props = (
            edge.args[3] if len(edge.args) > 3 else edge.kwargs.get("properties", {})
        )
        targets.setdefault(caller[2].removeprefix(f"{root.name}."), set()).add(
            (callee[2].removeprefix(f"{root.name}."), str(props.get(cs.KEY_RESOLUTION)))
        )
    return targets


@pytest.mark.parametrize("extension", ["ts", "js"])
def test_the_constant_runs_the_returned_binding_not_its_namesake(
    temp_repo: Path, mock_ingestor: MagicMock, extension: str
) -> None:
    targets = _targets(
        temp_repo,
        mock_ingestor,
        {
            f"api.{extension}": """
const makeA = () => { const ky = u => u; return ky; };
const makeB = () => { const go = u => u; const other = u => go(u); return other; };
function makeC() { function inner(u) { return u; } return inner; }
export const ky = makeA();
export const go = makeB();
export const run = makeC();
export function sameModule() { return go(1); }
""",
            f"app.{extension}": """
import {ky, go, run as renamed} from "./api";
export function first() { return ky(1); }
export function second() { return go(2); }
export function third() { return renamed(3); }
""",
        },
    )
    for caller, function in (
        ("app.first", "api.makeA.ky"),
        ("app.second", "api.makeB.other"),
        ("app.third", "api.makeC.inner"),
        ("api.sameModule", "api.makeB.other"),
        ("api.makeB.other", "api.makeB.go"),
    ):
        assert targets[caller] == {(function, cs.EdgeResolution.EXACT.value)}


def test_a_default_export_can_return_a_cast_function_through_a_barrel(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    targets = _targets(
        temp_repo,
        mock_ingestor,
        {
            "api.ts": """
type Fn = (x: string) => string;
const build = () => {
  const inner: Fn = (x) => x;
  function unrelated() { return build; }
  return (inner as Fn);
};
const run = build();
export default run;
""",
            "barrel.ts": 'export {default as invoke} from "./api";',
            "app.ts": """
import call from "./api";
import {invoke} from "./barrel";
export function direct() { return call("one"); }
export function indirect() { return invoke("two"); }
export function shadow(call: Fn) { return call("three"); }
""",
        },
    )
    expected = {("api.build.inner", cs.EdgeResolution.EXACT.value)}
    assert targets["app.direct"] == expected
    assert targets["app.indirect"] == expected
    assert "app.shadow" not in targets


def test_a_factory_with_no_unique_return_cannot_lend_its_nested_name(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    targets = _targets(
        temp_repo,
        mock_ingestor,
        {
            "api.js": """
function make(flag) {
  const go = () => 1;
  const other = () => 2;
  if (flag) return go;
  return other;
}
function missing() {
  function run() { return 1; }
  return null;
}
export const go = make(flag);
export const run = missing();
""",
            "app.js": """
import {go, run} from "./api";
export function unknown() { go(); run(); }
""",
        },
    )
    assert "app.unknown" not in targets


def test_imported_factory_does_not_return_a_promise_or_a_rebound_local_as_a_function(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    targets = _targets(
        temp_repo,
        mock_ingestor,
        {
            "maker.js": """
export function build() { const inner = () => 1; return inner; }
export async function asyncBuild() { const promise = () => 2; return promise; }
export function changed() { let old = () => 3; old = other; return old; }
""",
            "api.js": """
import {build as make, asyncBuild, changed} from "./maker";
const run = make(), promise = asyncBuild(), old = changed();
export function use() { run(); promise(); old(); }
""",
        },
    )
    assert targets["api.use"] == {("maker.build.inner", cs.EdgeResolution.EXACT.value)}


def test_a_block_a_rewritten_function_and_a_rewritten_factory_hide_the_result(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    targets = _targets(
        temp_repo,
        mock_ingestor,
        {
            "api.js": "export const run = build(); function build() { const inner = () => 1; return inner; }",
            "app.js": """
import {run} from "./api";
run();
{ const run = () => 2; run(); }
""",
            "inner.js": """
function build() { function inner() {} inner = replacement; return inner; }
function twin() { function inner() {} { let inner; inner = 1; } return inner; }
const run = build(), again = twin();
export function use() { run(); }
export function same() { again(); }
""",
            "factory.js": """
function build() { const inner = () => 1; return inner; }
build = () => 0;
const run = build();
export function use() { run(); }
""",
        },
    )
    exact = cs.EdgeResolution.EXACT.value
    assert targets["app"] == {("api.build.inner", exact), ("app.run", exact)}
    assert ("inner.build.inner", exact) not in targets.get("inner.use", set())
    assert targets["inner.same"] == {("inner.twin.inner", exact)}
    assert ("factory.build.inner", exact) not in targets.get("factory.use", set())
