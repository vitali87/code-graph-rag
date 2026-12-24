"""A call through the name an object literal is bound to reaches its member (issue #2763)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.editing.rename import rename
from codebase_rag.function_registry import FunctionRegistryTrie
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.tests.conftest import create_and_run_updater, get_relationships
from codebase_rag.tests.test_rename_op import _index
from codebase_rag.types_defs import NodeType
from evals.cgr_graph import _StatefulIngestor

_API = (
    "export const api = {\n"
    "  fetchUser(id: number): string {\n"
    "    return String(id);\n"
    "  },\n"
    "};\n"
)
_VIEW = (
    'import { api } from "./api";\n\n'
    "export function show(): string {\n"
    "  return api.fetchUser(1);\n"
    "}\n"
)

_FILES = {
    "api.ts": _API,
    "view.ts": _VIEW,
    "same.mjs": (
        "export const shared = { go() { return 1; } };\n"
        "export function useShared() { return shared.go(); }\n"
        "export function local() {\n"
        "  const tools = { build: () => 2, make() { return 3; } };\n"
        "  return tools.build() + tools.make();\n"
        "}\n"
    ),
    "other.mjs": (
        'import { shared } from "./same.mjs";\n'
        'import * as ns from "./same.mjs";\n'
        "export function viaNamed() { return shared.go(); }\n"
        "export function viaNs() { return ns.shared.go(); }\n"
    ),
    "cjs_obj.js": (
        "const shared2 = { go2() { return 2; } };\nmodule.exports = { shared2 };\n"
    ),
    "cjs_use.js": (
        'const { shared2 } = require("./cjs_obj");\n'
        "function viaCjs() { return shared2.go2(); }\n"
        "module.exports = { viaCjs };\n"
    ),
    "defapi.mjs": "export default { run() { return 1; } };\n",
    "defuse.mjs": (
        'import api from "./defapi.mjs";\n'
        "export function viaDefault() { return api.run(); }\n"
    ),
    "neg.mjs": (
        'import { shared } from "./same.mjs";\n'
        "const cfg = { retry: { delay() { return 0; } } };\n"
        "export function nested() { return cfg.delay(); }\n"
        "export function missing() { return shared.stop(); }\n"
        "export function passed(f) {\n"
        "  const opts = f({ go() { return 9; } });\n"
        "  return opts.go();\n"
        "}\n"
    ),
    "shadow.mjs": (
        "const api = { run() { return 1; } };\n"
        "export function viaParam(api) { return api.run(); }\n"
        "export function viaLocal(s) { const api = JSON.parse(s); return api.run(); }\n"
        "export function viaModule() { return api.run(); }\n"
        "function make() { return { run() { return 2; } }; }\n"
        "export function viaParamLater(api) { return api.run(); }\n"
    ),
    "dup.mjs": (
        "const a = { go() { return 1; } };\n"
        "const b = { go() { return 2; } };\n"
        "export function useA() { return a.go(); }\n"
        "export function useB() { return b.go(); }\n"
    ),
    "blocks.mjs": (
        "export function both(flag) {\n"
        "  if (flag) {\n"
        "    const api = { run() { return 1; } };\n"
        "    return api.run();\n"
        "  }\n"
        "  {\n"
        "    const api = { run() { return 2; } };\n"
        "    return api.run();\n"
        "  }\n"
        "}\n"
    ),
    "keys.mjs": (
        "export function differentKeys(flag) {\n"
        "  if (flag) {\n"
        "    const api = { run() { return 1; } };\n"
        "    return api.run();\n"
        "  }\n"
        "  {\n"
        "    const api = { other() { return 2; } };\n"
        "    return api.run();\n"
        "  }\n"
        "}\n"
    ),
    "mutate.ts": (
        "export const api = { run() {}, keep() {}, reset() {}, remove() {} };\n"
        "api.run = replacement;\n"
        'api["reset"] = replacement;\n'
        "delete api.remove;\n"
        "export function use() { api.run(); api.keep(); api.reset(); api.remove(); }\n"
        "function shadow(api: any) { api.keep = replacement; }\n"
        "function nested() { const api = { keep() {} }; api.keep = replacement; api.keep(); }\n"
        "function local() { { const api = {}; api[key] = replacement; } api.keep(); }\n"
    ),
    "mutateuse.ts": (
        'import { api } from "./mutate";\n'
        "export function viaImport() { api.run(); api.keep(); }\n"
    ),
    "computedwrite.mjs": (
        "const api = { run() {}, keep() {} };\n"
        "function replace(key) { api[key] = replacement; }\n"
        "export function use() { api.run(); api.keep(); }\n"
    ),
    "fnshadow.mjs": (
        "const api = { run() { return 1; } };\n"
        "export function viaDeclaration() {\n"
        "  function api() {}\n"
        "  api.run = () => 2;\n"
        "  return api.run();\n"
        "}\n"
        "export function viaCallback(items) {\n"
        "  return items.map((api) => api.run());\n"
        "}\n"
        "export function stillModule() { return api.run(); }\n"
    ),
    "spread.mjs": (
        "const base = { run() { return 2; } };\n"
        "const api = { run() { return 1; }, ...base };\n"
        "export function use() { return api.run(); }\n"
    ),
    "shorthand.mjs": (
        "const api = { run() { return 1; }, run };\n"
        "function run() { return 2; }\n"
        "export function use() { return api.run(); }\n"
    ),
    "quoted.mjs": (
        "const api = {\n"
        "  run() { return 1; },\n"
        '  "run": () => 2,\n'
        "};\n"
        "export function use() { return api.run(); }\n"
    ),
    "computed.mjs": (
        'const k = "run";\n'
        "const api = {\n"
        "  run() { return 1; },\n"
        "  [k]: () => 2,\n"
        "};\n"
        "export function use() { return api.run(); }\n"
    ),
    "cbdecl.mjs": (
        "const api = { run() { return 1; } };\n"
        "export function use(items, text) {\n"
        "  items.forEach(() => {\n"
        "    const api = JSON.parse(text);\n"
        "    api.run();\n"
        "  });\n"
        "}\n"
    ),
    "exported.mjs": (
        "const api = { run() { return 1; } };\n"
        "const publicApi = { run() { return 2; } };\n"
        "export { publicApi as api };\n"
    ),
    "exporteduse.mjs": (
        'import { api } from "./exported.mjs";\n'
        "export function viaExport() { return api.run(); }\n"
    ),
    "expired.mjs": (
        "export function outer() {\n"
        "  const api = { run() { return 1; } };\n"
        "  function inner(flag) {\n"
        "    if (flag) {\n"
        "      const api = { run() { return 2; } };\n"
        "    }\n"
        "    return api.run();\n"
        "  }\n"
        "  return inner;\n"
        "}\n"
    ),
    "reassigned.mjs": (
        "export let api = { run() { return 1; } };\n"
        "function replacement() { return 2; }\n"
        "api = { run: replacement };\n"
        "export function use() { return api.run(); }\n"
    ),
    "reassigneduse.mjs": (
        'import { api } from "./reassigned.mjs";\n'
        "export function viaImport() { return api.run(); }\n"
    ),
    "letkept.mjs": (
        "let api = { run() { return 1; } };\n"
        "function shadow(api) { api = {}; }\n"
        "export function use() { return api.run(); }\n"
    ),
    "referenceinner.mjs": (
        "function externalRun() {}\n"
        "export function outer() {\n"
        "  const api = { run() {} };\n"
        "  function inner() { const api = { run: externalRun }; api.run(); }\n"
        "  return [inner, api.run()];\n"
        "}\n"
    ),
    "rewritteninner.mjs": (
        "export function outer() {\n"
        "  const api = { run() { return 1; } };\n"
        "  function inner(s) {\n"
        "    let api = { run() { return 2; } };\n"
        "    api = JSON.parse(s);\n"
        "    return api.run();\n"
        "  }\n"
        "  return [inner, api.run()];\n"
        "}\n"
    ),
    "spreadinner.mjs": (
        "export function outer(base) {\n"
        "  const api = { run() { return 1; } };\n"
        "  function inner() {\n"
        "    const api = { run() { return 2; }, ...base };\n"
        "    return api.run();\n"
        "  }\n"
        "  return inner;\n"
        "}\n"
    ),
    "hoistedvar.mjs": (
        "if (true) {\n"
        "  var api = { run() { return 1; } };\n"
        "}\n"
        "api = other;\n"
        "export function use() { return api.run(); }\n"
    ),
    "destructure.mjs": (
        "const api = {\n"
        "  run() { return 1; },\n"
        "  keep() { return 2; },\n"
        "  written() { return 3; },\n"
        "  arrWritten() { return 4; },\n"
        "};\n"
        "export function reads(options) {\n"
        "  ({ callback = api.run } = options);\n"
        "  ([first = api.keep] = options);\n"
        "  ({ k: api.written = fallback } = options);\n"
        "  ([api.arrWritten = fallback] = options);\n"
        "  return api.run() + api.keep() + api.written() + api.arrWritten();\n"
        "}\n"
    ),
}


@pytest.fixture(scope="module")
def calls(tmp_path_factory: pytest.TempPathFactory) -> dict[tuple[str, str], str]:
    root = tmp_path_factory.mktemp("js2763") / "objts"
    for rel, text in _FILES.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text, encoding="utf-8")
    mock = MagicMock()
    create_and_run_updater(root, mock, skip_if_missing="typescript")
    edges: dict[tuple[str, str], str] = {}
    for c in get_relationships(mock, cs.RelationshipType.CALLS):
        props = c.kwargs.get("properties") or {}
        caller = str(c.args[0][2]).removeprefix("objts.")
        callee = str(c.args[2][2]).removeprefix("objts.")
        edges[(caller, callee)] = str(props.get(cs.KEY_RESOLUTION))
    return edges


def _targets(calls: dict[tuple[str, str], str], caller: str) -> dict[str, str]:
    return {callee: res for (src, callee), res in calls.items() if src == caller}


def test_bound_object_member_calls_resolve_exact(
    calls: dict[tuple[str, str], str],
) -> None:
    for caller, callee in (
        ("view.show", "api.fetchUser"),
        ("same.useShared", "same.go"),
        ("same.local", "same.local.build"),
        ("same.local", "same.local.make"),
        ("other.viaNamed", "same.go"),
        ("other.viaNs", "same.go"),
        ("cjs_use.viaCjs", "cjs_obj.go2"),
        ("defuse.viaDefault", "defapi.run"),
        ("letkept.use", "letkept.run"),
        ("referenceinner.outer", "referenceinner.outer.run"),
        ("rewritteninner.outer", "rewritteninner.outer.run"),
    ):
        assert calls.get((caller, callee)) == cs.EdgeResolution.EXACT, (
            caller,
            callee,
            calls,
        )

    assert _targets(calls, "shadow.viaModule") == {
        "shadow.run": cs.EdgeResolution.EXACT
    }
    assert _targets(calls, "dup.useA") == {"dup.go": cs.EdgeResolution.EXACT}
    ((b_callee, b_res),) = _targets(calls, "dup.useB").items()
    assert b_callee.startswith("dup.go@")
    assert b_res == cs.EdgeResolution.EXACT

    # Aliased export reaches `publicApi`, not the unexported `const api`.
    exported_exact = [
        callee
        for callee, res in _targets(calls, "exporteduse.viaExport").items()
        if res == cs.EdgeResolution.EXACT
    ]
    assert len(exported_exact) == 1
    assert exported_exact[0].startswith("exported.run@")


def test_unbound_keys_nested_objects_and_sibling_blocks(
    calls: dict[tuple[str, str], str],
) -> None:
    assert not [c for (src, c) in calls if src == "neg.nested"], calls
    assert not [c for (src, c) in calls if src == "neg.missing"], calls
    assert ("neg.passed", "neg.go") not in calls, calls
    assert cs.EdgeResolution.EXACT not in _targets(calls, "blocks.both").values()
    assert cs.EdgeResolution.EXACT not in _targets(calls, "keys.differentKeys").values()


def test_shadowing_overwritten_keys_and_reassigned_bindings(
    calls: dict[tuple[str, str], str],
) -> None:
    for caller in ("shadow.viaParam", "shadow.viaLocal", "shadow.viaParamLater"):
        assert _targets(calls, caller).get("shadow.run") != cs.EdgeResolution.EXACT

    for caller in ("fnshadow.viaDeclaration", "fnshadow.viaCallback"):
        assert not {
            callee
            for (src, callee), res in calls.items()
            if src.startswith(caller)
            and callee == "fnshadow.run"
            and res == cs.EdgeResolution.EXACT
        }
    assert _targets(calls, "fnshadow.stillModule") == {
        "fnshadow.run": cs.EdgeResolution.EXACT
    }

    assert not {
        src
        for (src, callee), res in calls.items()
        if src.startswith("cbdecl.use")
        and callee == "cbdecl.run"
        and res == cs.EdgeResolution.EXACT
    }
    assert (
        _targets(calls, "expired.outer.inner").get("expired.outer.inner.run")
        != cs.EdgeResolution.EXACT
    )
    assert _targets(calls, "spread.use").get("spread.run@2") != cs.EdgeResolution.EXACT
    for module in ("shorthand", "quoted", "computed"):
        assert (
            _targets(calls, f"{module}.use").get(f"{module}.run")
            != cs.EdgeResolution.EXACT
        )
    for caller in ("reassigned.use", "reassigneduse.viaImport"):
        assert _targets(calls, caller).get("reassigned.run") != cs.EdgeResolution.EXACT
    for module in ("referenceinner", "rewritteninner", "spreadinner"):
        assert (
            _targets(calls, f"{module}.outer.inner").get(f"{module}.outer.run")
            != cs.EdgeResolution.EXACT
        )


def test_rename_rewrites_the_importing_call_site(temp_repo: Path) -> None:
    (temp_repo / "api.ts").write_text(_API, encoding="utf-8")
    (temp_repo / "view.ts").write_text(_VIEW, encoding="utf-8")
    graph = _index(temp_repo, MagicMock())
    report = rename(
        temp_repo,
        graph.fetch_all,
        graph.project,
        f"{graph.project}.api.fetchUser",
        "loadUser",
        allow_heuristic=True,
    )
    assert report.applied, report.message
    assert "return api.loadUser(1);" in (temp_repo / "view.ts").read_text()
    assert "loadUser(id: number)" in (temp_repo / "api.ts").read_text()


def test_an_incremental_sync_of_the_caller_keeps_the_edge(temp_repo: Path) -> None:
    parsers, queries = load_parsers()
    if "typescript" not in parsers:
        pytest.skip("typescript parser not available")
    (temp_repo / "api.ts").write_text(_API, encoding="utf-8")
    (temp_repo / "view.ts").write_text(_VIEW, encoding="utf-8")
    store = _StatefulIngestor()

    def sync(force: bool) -> set[str]:
        GraphUpdater(
            ingestor=store, repo_path=temp_repo, parsers=parsers, queries=queries
        ).run(force=force)
        return {
            str(target)
            for _, source, rel, _, target in store.edges
            if rel == cs.RelationshipType.CALLS.value
            and str(source).endswith(".view.show")
        }

    assert any(t.endswith(".api.fetchUser") for t in sync(force=True))
    (temp_repo / "view.ts").write_text(_VIEW + "// touched\n", encoding="utf-8")
    assert any(t.endswith(".api.fetchUser") for t in sync(force=False))


def test_a_member_marked_under_a_new_binding_leaves_the_old_one() -> None:
    registry = FunctionRegistryTrie()
    registry["m.run"] = NodeType.FUNCTION
    registry.mark_object_binding("m.run", "m.api", "run")
    registry.mark_object_binding("m.run", "m.service", "run")

    assert registry.object_binding_member("m.api", "run") is None
    assert registry.object_binding_member("m.service", "run") == "m.run"


def test_member_writes_invalidate_only_the_written_keys_and_binding(
    calls: dict[tuple[str, str], str],
) -> None:
    for caller in ("mutate.use", "mutate.local", "mutateuse.viaImport"):
        exact = {
            target
            for target, verdict in _targets(calls, caller).items()
            if verdict == cs.EdgeResolution.EXACT
        }
        assert exact == {"mutate.keep"}, caller
    assert (
        _targets(calls, "mutate.nested").get("mutate.nested.keep")
        != cs.EdgeResolution.EXACT
    )


def test_computed_member_write_from_a_closure_can_replace_any_key(
    calls: dict[tuple[str, str], str],
) -> None:
    assert cs.EdgeResolution.EXACT not in _targets(calls, "computedwrite.use").values()


def test_hoisted_module_var_reassignment_invalidates_members(
    calls: dict[tuple[str, str], str],
) -> None:
    assert (
        _targets(calls, "hoistedvar.use").get("hoistedvar.run")
        != cs.EdgeResolution.EXACT
    )


def test_destructuring_defaults_stay_exact_while_targets_invalidate(
    calls: dict[tuple[str, str], str],
) -> None:
    exact = {
        target
        for target, verdict in _targets(calls, "destructure.reads").items()
        if verdict == cs.EdgeResolution.EXACT
    }
    assert exact == {"destructure.run", "destructure.keep"}


def test_namespace_ambient_and_static_block_var_scopes_stay_isolated() -> None:
    from codebase_rag.parsers.js_ts.commonjs_exports import LocalBindings

    parsers, _ = load_parsers()
    if "typescript" not in parsers:
        pytest.skip("typescript parser not available")
    parser = parsers["typescript"]

    def require_bases(source: str) -> dict[str, str | None]:
        tree = parser.parse(source.encode("utf-8"))
        bindings = LocalBindings(tree.root_node)
        found: dict[str, str | None] = {}
        pending = [tree.root_node]
        while pending:
            node = pending.pop()
            if node.type == cs.TS_CALL_EXPRESSION:
                callee = node.child_by_field_name(cs.FIELD_FUNCTION)
                args = node.child_by_field_name(cs.FIELD_ARGUMENTS)
                if (
                    callee is not None
                    and callee.text == b"require"
                    and args is not None
                    and args.named_children
                ):
                    spec = (
                        (args.named_children[0].text or b"")
                        .decode("utf-8")
                        .strip("\"'")
                    )
                    found[spec] = bindings.loader_base(callee)
            pending.extend(node.named_children)
        return found

    ns_bases = require_bases(
        'namespace N { var require = customLoader; require("./inner"); }\n'
        "module M { var require = customLoader; }\n"
        "declare var require: any;\n"
        'require("./outer");\n'
    )
    assert ns_bases == {"./inner": None, "./outer": cs.PATH_CURRENT_DIR}

    static_bases = require_bases(
        "function outer() {\n"
        '  class C { static { var require = fake; require("./inner"); } }\n'
        '  require("./outer");\n'
        "}\n"
    )
    assert static_bases == {"./inner": None, "./outer": cs.PATH_CURRENT_DIR}
