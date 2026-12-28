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


def _edges(
    mock_ingestor: MagicMock, kind: cs.RelationshipType
) -> dict[tuple[str, str], str | None]:
    edges: dict[tuple[str, str], str | None] = {}
    for c in get_relationships(mock_ingestor, kind):
        props = c.kwargs.get("properties") or (c.args[3] if len(c.args) > 3 else {})
        edges[(c.args[0][2], c.args[2][2])] = props.get(cs.KEY_RESOLUTION)
    return edges


def _index(
    root: Path, files: dict[str, str]
) -> tuple[str, dict[tuple[str, str], str | None]]:
    _write(root, files)
    ingestor = MagicMock()
    create_and_run_updater(root, ingestor, skip_if_missing="javascript")
    return root.name, _edges(ingestor, cs.RelationshipType.CALLS)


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
            "lib/use.js": "const { handle } = require('./app'); handle()\n",
            "test/app.test.js": _TEST_CALLBACKS.replace("createError", "f"),
        },
    )
    assert _targets_of(edges, f"{project}.lib.a.callF") == {f"{project}.lib.a.f"}
    assert edges[(f"{project}.lib.a.callF", f"{project}.lib.a.f")] == (
        cs.EdgeResolution.EXACT
    )
    assert _targets_of(edges, f"{project}.lib.a.callSame") == {f"{project}.lib.a.same"}
    assert not _targets_of(edges, f"{project}.lib.a.callHandle")
    assert _targets_of(edges, f"{project}.lib.use") == {f"{project}.lib.app.handle"}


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
    root = temp_repo / "preserved"
    _write(
        root,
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
    ingestor = MagicMock()
    create_and_run_updater(root, ingestor, skip_if_missing="javascript")
    project = root.name
    refs = _edges(ingestor, cs.RelationshipType.REFERENCES)
    calls = _edges(ingestor, cs.RelationshipType.CALLS)
    module = f"{project}.test.app.test"
    callbacks = {f"{module}.createError", f"{module}.createError@7"}
    assert callbacks <= _targets_of(refs, module)
    assert callbacks.isdisjoint(_targets_of(calls, module))
    assert _targets_of(refs, f"{project}.lib.app.handle") == {
        f"{project}.lib.request.host"
    }
    mixed_mod = f"{project}.test.use.test"
    mixed = {f"{mixed_mod}.fn3@4", f"{mixed_mod}.fn3@8"}
    assert mixed <= _targets_of(refs, mixed_mod)
    assert mixed.isdisjoint(_targets_of(calls, mixed_mod))


_Sites = set[tuple[str, int, str, str]]


def _index_sites(
    root: Path, files: dict[str, str], suffix: str
) -> tuple[_Sites, _Sites]:
    _write(root, files)
    ingestor = MagicMock()
    create_and_run_updater(
        root, ingestor, skip_if_missing="typescript" if suffix == "ts" else "javascript"
    )
    return (
        _sites(root, ingestor, cs.RelationshipType.CALLS),
        _sites(root, ingestor, cs.RelationshipType.REFERENCES),
    )


def _sites(root: Path, ingestor: MagicMock, kind: cs.RelationshipType) -> _Sites:
    sites: _Sites = set()
    for edge in get_relationships(ingestor, kind):
        props = edge.kwargs.get("properties") or (
            edge.args[3] if len(edge.args) > 3 else {}
        )
        sites.add(
            (
                edge.args[0][2].removeprefix(f"{root.name}."),
                props.get(cs.KEY_LINE, 0),
                edge.args[2][2].removeprefix(f"{root.name}."),
                props.get(cs.KEY_RESOLUTION, ""),
            )
        )
    return sites


@pytest.mark.parametrize("suffix", ["js", "ts"])
def test_bare_calls_and_arguments_need_a_binding(temp_repo: Path, suffix: str) -> None:
    sites, _ = _index_sites(
        temp_repo,
        {
            f"keys.test.{suffix}": """suite('keys', () => {
  test('binary', () => {
    [1].forEach(os => {
      function test(k) { return k + os }
      test(1)
    })
  })
})
""",
            f"arrays.test.{suffix}": "suite('arrays', () => test('first', () => {}))",
            f"client.{suffix}": """export function load(url) { return fetch(url) }
export function use(xs) { for (const item of xs) sink(item) }
export function run() { return published() }
""",
            f"net.{suffix}": """function fetch(url) { return url }
function item() {}
export function published() { return fetch('a') }
""",
            f"imported.{suffix}": "import { published } from './net'; published()",
            f"common.{suffix}": "const { published } = require('./net'); published()",
        },
        suffix,
    )
    assert {
        s
        for s in sites
        if s[2] in {"keys.test.test", "net.fetch", "net.item", "net.published"}
    } == {
        ("keys.test", 5, "keys.test.test", "exact"),
        ("net.published", 3, "net.fetch", "exact"),
        ("imported", 1, "net.published", "exact"),
        ("common", 1, "net.published", "exact"),
    }


@pytest.mark.parametrize("suffix", ["js", "ts"])
def test_callback_helpers_shadow_only_inside_their_callback(
    temp_repo: Path, suffix: str
) -> None:
    sites, refs = _index_sites(
        temp_repo,
        {
            f"cases.{suffix}": """function helper() {}
suite('cases', () => {
  test('first', () => {
    helper()
    function helper() {}
    [1].forEach(() => helper())
  })
  test('second', function () {
    const helper = () => 2
    helper()
    sink(helper)
  })
  test('third', helper => helper())
  helper()
})
helper()
"""
        },
        suffix,
    )
    assert {
        (line, target, resolution)
        for _, line, target, resolution in sites
        if target.startswith("cases.helper")
    } == {
        (4, "cases.helper@5", "exact"),
        (6, "cases.helper@5", "exact"),
        (10, "cases.helper@9", "exact"),
        (14, "cases.helper", "exact"),
        (16, "cases.helper", "exact"),
    }
    assert {
        (line, target, resolution)
        for _, line, target, resolution in refs
        if target.startswith("cases.helper")
    } == {(11, "cases.helper@9", "exact")}


def test_sibling_callback_receivers_keep_their_own_type(temp_repo: Path) -> None:
    sites, _ = _index_sites(
        temp_repo,
        {
            "storage.ts": "export class Storage { close() {} }\nexport class Database { close() {} }",
            "storage.test.ts": """import { Storage, Database } from './storage'
suite('storage', () => {
  test('storage', () => { const store = new Storage(); store.close() })
  test('database', () => { const store = new Database(); store.close() })
})
""",
        },
        "ts",
    )
    assert {
        (line, target, resolution)
        for _, line, target, resolution in sites
        if target.endswith(".close")
    } == {
        (3, "storage.Storage.close", "exact"),
        (4, "storage.Database.close", "exact"),
    }


def test_bare_import_alias_and_shadowed_callback(temp_repo: Path) -> None:
    sites, _ = _index_sites(
        temp_repo,
        {
            "dom.ts": "export function $(name: string) { return name }",
            "other.ts": "export function $() {}",
            "ui.ts": """import * as dom from './dom'
const $ = dom.$
const render = dom.$
$('root')
test('local', () => {
  function $() {}
  $()
})
test('parameter', render => render('inner'))
render('again')
""",
        },
        "ts",
    )
    assert {
        (line, target, resolution)
        for _, line, target, resolution in sites
        if target.endswith(".$")
    } == {
        (4, "dom.$", "exact"),
        (7, "ui.$", "exact"),
        (10, "dom.$", "exact"),
    }


def test_a_local_require_names_its_import(temp_repo: Path) -> None:
    # `run` and `again` require the same function, `other` another one of the
    # same name; the import table holds the last require written.
    sites, _ = _index_sites(
        temp_repo,
        {
            "helpers.js": "exports.helper = function helper() {}\n",
            "more.js": "exports.helper = function helper() {}\n",
            "use.js": """function other() {
  const { helper } = require('./more')
  helper()
}
function run() {
  const { helper } = require('./helpers')
  helper()
}
function param(helper) { helper() }
function again() {
  const { helper } = require('./helpers')
  helper()
}
function wider() {
  const { helper, unused } = require('./helpers')
  helper()
}
function renamed() {
  const { unused: helper } = require('./helpers')
  helper()
}
function last() {
  const { unused, helper } = require('./helpers')
}
""",
        },
        "js",
    )
    assert {
        (line, target, resolution)
        for _, line, target, resolution in sites
        if target.endswith(".helper")
    } == {
        (7, "helpers.helper", "exact"),
        (12, "helpers.helper", "exact"),
        (16, "helpers.helper", "exact"),
    }


def test_a_nested_helper_leaves_the_modules_class_visible(temp_repo: Path) -> None:
    sites, _ = _index_sites(
        temp_repo,
        {
            "task.js": """class Task { constructor() {} }
function outer() { function Task() {} Task() }
new Task()
""",
            "suite.js": """class Task { constructor() {} }
suite(() => { function Task() {} Task() })
new Task()
""",
        },
        "js",
    )
    assert {(line, target) for _, line, target, _ in sites if "Task" in target} == {
        (2, "task.outer.Task"),
        (3, "task.Task.constructor"),
        (2, "suite.Task"),
        (3, "suite.Task@1.constructor"),
    }


@pytest.mark.parametrize("strict", [True, False])
def test_a_block_level_helper_is_seen_as_far_as_the_code_allows(
    temp_repo: Path, strict: bool
) -> None:
    # Strict code scopes a function declared in a block to that block; a
    # sloppy script hoists its name to the enclosing function (Annex B).
    load = (
        "import { helper } from './helpers'"
        if strict
        else "const { helper } = require('./helpers')"
    )
    sites, _ = _index_sites(
        temp_repo,
        {
            "helpers.js": "exports.helper = function helper() {}\n",
            "use.js": f"""{load}
suite(() => {{
  {{
    function helper() {{}}
    helper()
  }}
  helper()
}})
""",
        },
        "js",
    )
    outside = "helpers.helper" if strict else "use.helper"
    assert {
        (line, target, resolution)
        for _, line, target, resolution in sites
        if target.endswith(".helper")
    } == {(5, "use.helper", "exact"), (7, outside, "exact")}


def test_a_syntax_error_does_not_cost_the_calls_below_it(temp_repo: Path) -> None:
    # The JavaScript grammar cannot read the Flow return type, and closes the
    # callback there: `helper` and the tests end up in different scopes.
    suite = """describe('x', () => {
  function helper() {}
  function tracked(node: Node): [mixed, mixed] {
    return [1, 2];
  }
  it('one', async () => {
    helper();
  });
});
"""
    whole = """suite(() => { function helper() {} });
helper();
"""
    sites, _ = _index_sites(temp_repo, {"flow.js": suite, "whole.js": whole}, "js")
    assert {site[1:] for site in sites if site[2].endswith(".helper")} == {
        (7, "flow.helper", "heuristic")
    }


def test_a_syntax_error_above_does_not_cost_a_helper_declared_below(
    temp_repo: Path,
) -> None:
    # The grammar cannot read the Flow types above, so the test is not in the
    # callback that declares `helper`. The name is still the file's own, also
    # when an object hands it on; `other` is only a namesake elsewhere.
    broken = """describe('x', () => {
  it('one', async () => {
    helper();
    render({ helper, other });
  });
  function tracked(node: Node): [mixed, mixed] {
    return [1, 2];
  }
  suite(() => {
    function helper() {}
  });
});
"""
    files = {"flow.js": broken, "far.js": "export function other() {}\n"}
    calls, references = _index_sites(temp_repo, files, "js")
    assert {site[1:] for site in calls if site[2].endswith(".helper")} == {
        (3, "flow.helper", "heuristic")
    }
    assert {
        site[1:] for site in references if site[2] in ("flow.helper", "far.other")
    } == {(4, "flow.helper", "heuristic")}


@pytest.mark.parametrize("suffix", ["js", "tsx"])
def test_a_class_answers_to_its_name_in_the_block_that_declares_it(
    temp_repo: Path, suffix: str
) -> None:
    # Each test declares its own `View`: one element names one of them, a
    # class as much as a function, and the import where no test hides it.
    main = """import { View } from './view';
it('function', () => {
  function View() { return null; }
  render(<View />);
});
it('class', () => {
  class View extends React.Component {}
  render(<View />);
  new View();
});
it('another', () => {
  class View extends React.Component {}
  { render(<View />); }
});
it('imported', () => {
  render(<View />);
});
it('passed', () => {
  each((View) => render(<View />));
});
"""
    view = "export function View() { return null; }\n"
    _, references = _index_sites(
        temp_repo, {f"main.{suffix}": main, "view.js": view}, "js"
    )
    assert {site[1:] for site in references if "View" in site[2]} == {
        (4, "main.View", "exact"),
        (8, "main.View@7", "exact"),
        (13, "main.View@12", "exact"),
        (16, "view.View", "exact"),
    }


@pytest.mark.parametrize("suffix", ["js", "ts"])
def test_a_destructured_default_reads_its_import(temp_repo: Path, suffix: str) -> None:
    # `{ label = t('x') }` binds `label` and reads `t`.
    main = """import { t, key } from './text';
export function Button({ label = t('x'), make = () => t('y') }) {
  return t(label);
}
export function Row({ [key()]: value }) {
  return key();
}
export function Hidden({ named: t }) {
  return t();
}
"""
    text = "export function t(x) {}\nexport function key() {}\n"
    sites, _ = _index_sites(
        temp_repo, {f"main.{suffix}": main, "text.js": text}, suffix
    )
    assert {site for site in sites if site[0] != "main"} == {
        ("main.Button", 2, "text.t", "exact"),
        ("main.Button", 3, "text.t", "exact"),
        ("main.Row", 5, "text.key", "exact"),
        ("main.Row", 6, "text.key", "exact"),
    }


def test_a_component_element_reads_its_name_where_it_stands(temp_repo: Path) -> None:
    main = """import ViewComponent from './View';
import { Card } from './Card';
const View = ViewComponent as unknown as React.FC;
test('renders', () => {
  render(<View a={1} />);
});
function Shown() {
  return <Card />;
}
function Hidden() {
  const Card = pick();
  return <Card />;
}
function Passed({ Card }) {
  return <Card />;
}
"""
    files = {
        "main.tsx": main,
        "View.tsx": "export default function View() { return null; }\n",
        "Card.tsx": "export function Card() { return null; }\n",
    }
    _, sites = _index_sites(temp_repo, files, "ts")
    used = {(line, target, how) for _, line, target, how in sites if line > 3}
    assert {site for site in used if not site[1].startswith("main.")} == {
        (5, "View.View", "exact"),
        (8, "Card.Card", "exact"),
    }


def test_a_constant_that_renames_an_import_is_that_import(temp_repo: Path) -> None:
    main = """import { run as start } from './run';
import * as tools from './run';
const go = start;
const stop = tools.stop;
let maybe = start;
function use(stop) {
  go();
  maybe();
  stop();
}
stop();
"""
    run = "export function run() {}\nexport function stop() {}\n"
    sites, _ = _index_sites(temp_repo, {"main.js": main, "run.js": run}, "js")
    assert {site[1:] for site in sites} == {
        (7, "run.run", "exact"),
        (11, "run.stop", "exact"),
    }


@pytest.mark.parametrize("suffix", ["js", "ts"])
def test_an_object_literal_holds_its_own_functions(
    temp_repo: Path, suffix: str
) -> None:
    # A function on a prototype object is its constructor's, and of three
    # `onError` each literal holds one.
    main = """function draw() {}
function Calendar() {}
Calendar.prototype = {
  draw: function () {},
  unused: function () {},
};
go({ onError(e) { log(e); } });
go({ onError(e) {} });
go({ onError: (e) => {} });
"""
    _, references = _index_sites(temp_repo, {f"main.{suffix}": main}, suffix)
    held = {site[1:3] for site in references}
    assert {site for site in held if site[0] in (4, 5)} == {
        (4, "main.Calendar.draw"),
        (5, "main.Calendar.unused"),
    }
    each = [target for line, target in held if line in (7, 8, 9)]
    assert len(each) == len(set(each)) == 3
