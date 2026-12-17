# A JS/TS bare call resolves through what its name is bound to (issue #2402):
# external require/import bindings never leak to other modules, and a named
# function expression's name is visible inside its own body only.
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.tests.conftest import create_and_run_updater, get_relationships
from evals.cgr_graph import _StatefulIngestor

_TEST_CALLBACKS = (
    "var app = require('../lib/handler')\n"
    "describe('app', function () {\n"
    "  it('one', function () {\n"
    "    app.use(function createError (req, res, next) { next() })\n"
    "  })\n"
    "  it('two', function () {\n"
    "    app.use(function createError (req, res, next) { next() })\n"
    "  })\n"
    "})\n"
)


def _write(root: Path, files: dict[str, str]) -> None:
    for rel, source in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")


def _calls(mock_ingestor: MagicMock) -> dict[tuple[str, str], str | None]:
    edges: dict[tuple[str, str], str | None] = {}
    for c in get_relationships(mock_ingestor, cs.RelationshipType.CALLS):
        props = c.kwargs.get("properties") or (c.args[3] if len(c.args) > 3 else {})
        edges[(c.args[0][2], c.args[2][2])] = props.get(cs.KEY_RESOLUTION)
    return edges


def _index(
    root: Path, files: dict[str, str]
) -> tuple[str, dict[tuple[str, str], str | None]]:
    _write(root, files)
    ingestor = MagicMock()
    create_and_run_updater(root, ingestor, skip_if_missing="javascript")
    return root.name, _calls(ingestor)


def _targets_of(edges: dict[tuple[str, str], str | None], caller: str) -> set[str]:
    return {callee for (source, callee) in edges if source == caller}


def test_external_bindings_never_leak_to_other_modules(temp_repo: Path) -> None:
    for idx, (handler_path, binding) in enumerate(
        (
            ("lib/handler.js", "var createError = require('http-errors')"),
            ("lib/handler.js", "const createError = require('node:util')"),
            ("lib/handler.js", "import * as createError from 'http-errors'"),
            ("lib/handler.ts", "const createError = require('http-errors')"),
        )
    ):
        project, edges = _index(
            temp_repo / f"extbind_{idx}",
            {
                handler_path: (
                    f"{binding}\n"
                    "function handler (req, res, next) { next(createError(404, 'x')) }\n"
                    "module.exports = handler\n"
                ),
                "test/app.test.js": _TEST_CALLBACKS,
            },
        )
        assert not {
            (src, dst)
            for (src, dst) in edges
            if src.startswith(f"{project}.lib.") and dst.startswith(f"{project}.test.")
        }, handler_path

    # Even with a single module-level declaration elsewhere, the external binding wins.
    project, edges = _index(
        temp_repo / "extdecl",
        {
            "lib/handler.js": (
                "var createError = require('http-errors')\n"
                "function handler () { return createError(404) }\n"
                "module.exports = handler\n"
            ),
            "lib/errors.js": "function createError () {}\nmodule.exports = {}\n",
        },
    )
    assert not _targets_of(edges, f"{project}.lib.handler.handler")


def test_named_function_expression_is_scoped_to_its_own_body(temp_repo: Path) -> None:
    project, edges = _index(
        temp_repo / "unbound",
        {
            "lib/handler.js": (
                "function handler () { return createError(404) }\n"
                "module.exports = handler\n"
            ),
            "test/app.test.js": _TEST_CALLBACKS,
        },
    )
    assert not _targets_of(edges, f"{project}.lib.handler.handler")

    project, edges = _index(
        temp_repo / "local_fn_exprs",
        {
            "lib/a.js": (
                "app.use(function helper () {})\n"
                "function caller () { return helper() }\n"
                "function outer () {\n"
                "  app.use(function inner () {})\n"
                "  function sibling () { return inner() }\n"
                "  return sibling\n"
                "}\n"
                "var foo = function bar () {}\n"
                "function callBar () { return bar() }\n"
            )
        },
    )
    assert f"{project}.lib.a.helper" not in _targets_of(
        edges, f"{project}.lib.a.caller"
    )
    assert f"{project}.lib.a.outer.inner" not in _targets_of(
        edges, f"{project}.lib.a.outer.sibling"
    )
    assert f"{project}.lib.a.bar" not in _targets_of(edges, f"{project}.lib.a.callBar")


def test_incremental_sync_of_the_caller_adds_no_edge(temp_repo: Path) -> None:
    parsers, queries = load_parsers()
    if "javascript" not in parsers:
        pytest.skip("javascript parser not available")
    for idx, binding in enumerate(("var createError = require('http-errors')\n", "")):
        root = temp_repo / f"inc_{idx}"
        handler_source = (
            f"{binding}"
            "function handler () { return createError(404) }\n"
            "module.exports = handler\n"
        )
        _write(
            root,
            {"lib/handler.js": handler_source, "test/app.test.js": _TEST_CALLBACKS},
        )
        store = _StatefulIngestor()

        def _run(
            force: bool, repo: Path = root, st: _StatefulIngestor = store
        ) -> set[str]:
            GraphUpdater(
                ingestor=st, repo_path=repo, parsers=parsers, queries=queries
            ).run(force=force)
            return {
                str(target)
                for _, source, rel, _, target in st.edges
                if rel == cs.RelationshipType.CALLS.value
                and str(source).endswith(".lib.handler.handler")
            }

        assert not _run(force=True)
        (root / "lib" / "handler.js").write_text(
            handler_source + "// touched\n", encoding="utf-8"
        )
        assert not _run(force=False)


def test_first_party_require_import_and_default_export_bindings_resolve(
    temp_repo: Path,
) -> None:
    first_party_cases = [
        {
            "lib/a.js": "const { f } = require('./lib')\nfunction caller () { return f() }\n",
            "lib/lib.js": "function f () {}\nmodule.exports = { f }\n",
        },
        {
            "lib/a.js": "const { f } = require('./lib')\nfunction caller () { return f() }\n",
            "lib/lib.js": "exports.f = function f () {}\n",
        },
        {
            "lib/a.js": "import { f } from './lib'\nfunction caller () { return f() }\n",
            "lib/lib.js": "export function f () {}\n",
        },
        {
            "lib/a.ts": "import { f } from './lib'\nfunction caller () { return f() }\n",
            "lib/lib.ts": "export function f () {}\n",
        },
    ]
    for idx, files in enumerate(first_party_cases):
        project, edges = _index(
            temp_repo / f"fp_{idx}", {**files, "test/app.test.js": _TEST_CALLBACKS}
        )
        caller, target = f"{project}.lib.a.caller", f"{project}.lib.lib.f"
        assert _targets_of(edges, caller) == {target}
        assert edges[(caller, target)] == cs.EdgeResolution.EXACT

    for idx, (caller_path, import_line) in enumerate(
        (
            ("lib/a.js", "const createError = require('./errors')"),
            ("lib/a.js", "import createError from './errors'"),
            ("lib/a.ts", "import createError from './errors'"),
        )
    ):
        project, edges = _index(
            temp_repo / f"direct_{idx}",
            {
                caller_path: f"{import_line}\nfunction caller () {{ return createError() }}\n",
                "lib/errors.js": "module.exports = function createError () {}\n",
                "test/app.test.js": _TEST_CALLBACKS,
            },
        )
        assert _targets_of(edges, f"{project}.lib.a.caller") == {
            f"{project}.lib.errors.createError"
        }


def test_same_file_declaration_self_stored_and_exported_fn_expr_resolve(
    temp_repo: Path,
) -> None:
    project, edges = _index(
        temp_repo / "samefile",
        {
            "lib/a.js": (
                "function f () {}\n"
                "function callF () { return f() }\n"
                "var same = function same () {}\n"
                "function callSame () { return same() }\n"
                "function callHandle () { return handle() }\n"
            ),
            "lib/app.js": "exports.handle = function handle () {}\n",
            "test/app.test.js": _TEST_CALLBACKS.replace("createError", "f"),
        },
    )
    assert _targets_of(edges, f"{project}.lib.a.callF") == {f"{project}.lib.a.f"}
    assert edges[(f"{project}.lib.a.callF", f"{project}.lib.a.f")] == (
        cs.EdgeResolution.EXACT
    )
    assert _targets_of(edges, f"{project}.lib.a.callSame") == {f"{project}.lib.a.same"}
    assert _targets_of(edges, f"{project}.lib.a.callHandle") == {
        f"{project}.lib.app.handle"
    }


def test_recursive_named_function_expressions_and_shadowing(temp_repo: Path) -> None:
    project, edges = _index(
        temp_repo / "recursion",
        {
            "lib/a.js": (
                "app.use(function walk (n) { return walk(n - 1) })\n"
                "function outer () {\n"
                "  app.use(function inner (n) {\n"
                "    [n].forEach(function () { inner(n - 1) })\n"
                "  })\n"
                "}\n"
            ),
            "lib/lone.js": "app.use(function f () { return f() })\n",
            "lib/dup.js": (
                "app.use(function walk (n) { return walk(n - 1) })\n"
                "app.use(function walk (n) { return walk(n + 1) })\n"
            ),
        },
    )
    for qn in (f"{project}.lib.a.walk", f"{project}.lib.lone.f"):
        assert _targets_of(edges, qn) == {qn}
        assert edges[(qn, qn)] == cs.EdgeResolution.EXACT
    inner = f"{project}.lib.a.outer.inner"
    assert edges[(inner, inner)] == cs.EdgeResolution.EXACT

    w1, w2 = f"{project}.lib.dup.walk", f"{project}.lib.dup.walk@2"
    assert _targets_of(edges, w1) == {w1, w2}
    assert _targets_of(edges, w2) == {w1, w2}

    shadow_cases = [
        (
            "function f () {}\n"
            "app.use(function f () { return f() })\n"
            "function caller () { return f() }\n",
            "f@2",
            "f",
            "caller",
        ),
        (
            "app.use(function f () { return f() })\n"
            "function f () {}\n"
            "function caller () { return f() }\n",
            "f",
            "f@2",
            "caller",
        ),
        (
            "function outer () {\n"
            "  function f () {}\n"
            "  app.use(function f () { return f() })\n"
            "  return f()\n"
            "}\n",
            "outer.f@3",
            "outer.f",
            "outer",
        ),
    ]
    for idx, (source, callback, declaration, outside_caller) in enumerate(shadow_cases):
        proj, shadow_edges = _index(temp_repo / f"shadow_{idx}", {"lib/a.js": source})
        cb_qn = f"{proj}.lib.a.{callback}"
        decl_qn = f"{proj}.lib.a.{declaration}"
        assert _targets_of(shadow_edges, cb_qn) == {cb_qn}
        assert shadow_edges[(cb_qn, cb_qn)] == cs.EdgeResolution.EXACT
        assert decl_qn in _targets_of(shadow_edges, f"{proj}.lib.a.{outside_caller}")


def test_callback_edges_getter_access_and_mixed_fanout_preserved(
    temp_repo: Path,
) -> None:
    project, edges = _index(
        temp_repo / "preserved",
        {
            "test/app.test.js": _TEST_CALLBACKS,
            "lib/request.js": (
                "var req = exports = module.exports = {}\n"
                "function defineGetter (obj, name, getter) {\n"
                "  Object.defineProperty(obj, name, { get: getter })\n"
                "}\n"
                "defineGetter(req, 'host', function host () { return 'h' })\n"
            ),
            "lib/app.js": (
                "var req = require('./request')\n"
                "function handle (res) { res.end(String(req.host)) }\n"
                "module.exports = handle\n"
            ),
            "test/use.test.js": (
                "describe('use', function () {\n"
                "  it('x', function () { app.use(function fn3 (req, res) {}) })\n"
                "  it('a', function () {\n"
                "    function fn3 () {}\n"
                "    app.use([fn3])\n"
                "  })\n"
                "  it('b', function () {\n"
                "    function fn3 () {}\n"
                "    app.use([fn3])\n"
                "  })\n"
                "})\n"
            ),
        },
    )
    assert {
        f"{project}.test.app.test.createError",
        f"{project}.test.app.test.createError@7",
    } <= _targets_of(edges, f"{project}.test.app.test")
    assert _targets_of(edges, f"{project}.lib.app.handle") == {
        f"{project}.lib.request.host"
    }
    mixed_mod = f"{project}.test.use.test"
    assert {f"{mixed_mod}.fn3@4", f"{mixed_mod}.fn3@8"} <= _targets_of(edges, mixed_mod)
