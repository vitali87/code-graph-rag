"""Collection values name lexical callbacks, not lookalikes from other modules (#3199)."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.tests.conftest import create_and_run_updater, get_relationships


def _targets(root: Path, files: dict[str, str]) -> dict[str, set[str]]:
    repo = root / "project"
    repo.mkdir()
    for name, contents in files.items():
        (repo / name).write_text(contents, encoding="utf-8")
    mock = MagicMock()
    create_and_run_updater(repo, mock)
    targets: dict[str, set[str]] = {}
    for rel in (cs.RelationshipType.REFERENCES, cs.RelationshipType.CALLS):
        for call in get_relationships(mock, rel):
            source = call.args[0][2].removeprefix("project.")
            target = call.args[2][2].removeprefix("project.")
            targets.setdefault(source, set()).add(target)
    return targets


@pytest.mark.parametrize("ext", ["js", "ts"])
def test_options_do_not_reference_unrelated_functions(tmp_path: Path, ext: str) -> None:
    targets = _targets(
        tmp_path,
        {
            f"time.{ext}": "export function timeout() {}\nexport function unknown() {}",
            f"headers.{ext}": """
const timeout = 60_000;
export function request(url) { return ky.get(url, {timeout}); }
export function options() { return {value: timeout, items: [timeout]}; }
export function missing() { return {unknown}; }
""",
        },
    )
    for name in ("request", "options", "missing"):
        assert not targets.get(f"headers.{name}")


def test_local_data_masks_functions_only_in_its_scope(tmp_path: Path) -> None:
    targets = _targets(
        tmp_path,
        {
            "a.js": """
function run() {}
function local() { const run = 7; return {run, handler: run, list: [run]}; }
function nested() { const run = 0; function build() {return {run};} return build; }
function other() { { const run = 7; consume({run}); } return {run}; }
function callback() { const run = () => 1; return {run}; }
"""
        },
    )
    assert not targets.get("a.local")
    assert not targets.get("a.nested.build")
    assert targets["a.other"] == {"a.run"}
    assert targets["a.callback"] == {"a.callback.run"}


def test_function_declarations_and_imports_win_over_project_names(
    tmp_path: Path,
) -> None:
    targets = _targets(
        tmp_path,
        {
            "source.js": "export function validate() {}",
            "rule.js": """
import {validate as external} from "./source";
function create() {
  function validate(node) {return node;}
  return {AwaitExpression: validate, listeners:[validate], validate, external};
}
""",
            "elsewhere.py": "def validate(x): return bool(x)\n",
            "local.py": "def create():\n    def validate(x): return x\n    return {'name': validate, 'values': [validate]}\n",
        },
    )
    assert targets["rule.create"] == {"rule.create.validate", "source.validate"}
    assert targets["local.create"] == {"local.create.validate"}


def test_imported_callback_and_shadowing_never_cross_into_each_other(
    tmp_path: Path,
) -> None:
    targets = _targets(
        tmp_path,
        {
            "api.js": "export function run() {}",
            "use.js": """
import {run} from "./api";
export function ok(){ return {run}; }
export function masked(){ const run = 1; return {run}; }
export function again(){ function run(){} return [run]; }
export function inside(xs) { for (const run of xs) { consume({run}); } }
export function values(xs) { for (const run of xs) { consume({run}); } return {run}; }
""",
            "cjs.js": "const {run} = require('./api'); function handlers(){return {run};}",
        },
    )
    assert targets["use.ok"] == {"api.run"}
    assert not targets.get("use.masked")
    assert targets["use.again"] == {"use.again.run"}
    assert not targets.get("use.inside")
    assert targets["use.values"] == {"api.run"}
    assert targets["cjs.handlers"] == {"api.run"}


def test_an_import_inside_a_function_supplies_its_handler(tmp_path: Path) -> None:
    targets = _targets(
        tmp_path,
        {
            "api.js": "exports.run = function run() {};",
            "use.js": """
function short() { const {run} = require('./api'); return {run}; }
function listed() { const {run} = require('./api'); return [run]; }
function named() { const {run} = require('./api'); return {go: run}; }
function masked(run) { return {run}; }
""",
        },
    )
    for name in ("short", "listed", "named"):
        assert targets[f"use.{name}"] == {"api.run"}
    assert not targets.get("use.masked")
