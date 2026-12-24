"""Issue #2984: a CommonJS renamed property export binds its function."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from codebase_rag.tests.test_rename_op import RecordedGraph, _index, _write

FILES = {
    "lib.js": (
        "function alpha() { return 1; }\n"
        "function beta() { return 2; }\n"
        "function gamma() { return 3; }\n"
        "module.exports = { alpha, renamed: beta, again: alpha, inline: () => 4 };\n"
    ),
    "app.js": (
        'const { alpha, renamed, again, inline } = require("./lib");\n'
        "function run() {\n  return alpha() + renamed() + again() + inline();\n}\n"
    ),
    "shadow.js": (
        "function renamed() { return 1; }\n"
        "function beta() { return 2; }\n"
        "module.exports = { renamed: beta };\n"
    ),
    "esm_shadow.mjs": (
        "function renamed() { return 1; }\n"
        "function beta() { return 2; }\n"
        "export { beta as renamed };\n"
    ),
    "replaced.js": (
        "function beta() { return 2; }\n"
        "module.exports = { renamed: beta };\n"
        "module.exports = {};\n"
    ),
    "user.js": 'const { renamed } = require("./shadow");\nfunction viaShadow() { return renamed(); }\n',
    "replaced_user.js": 'const { renamed } = require("./replaced");\nfunction viaReplaced() { return renamed(); }\n',
    "esm_user.mjs": 'import { renamed } from "./esm_shadow.mjs";\nexport function viaEsmShadow() { return renamed(); }\n',
    "ext_shadow.js": (
        'const { beta } = require("left-pad");\n'
        "function renamed() { return 1; }\n"
        "module.exports = { renamed: beta };\n"
    ),
    "ext_esm_shadow.mjs": (
        'import { beta } from "left-pad";\n'
        "function renamed() { return 1; }\n"
        "export { beta as renamed };\n"
    ),
    "ext_user.js": 'const { renamed } = require("./ext_shadow");\nfunction viaExtShadow() { return renamed(); }\n',
    "ext_esm_user.mjs": 'import { renamed } from "./ext_esm_shadow.mjs";\nexport function viaExtEsmShadow() { return renamed(); }\n',
    "ext_barrel.mjs": 'export { beta as renamed } from "left-pad";\n',
    "ext_barrel_user.mjs": 'import { renamed } from "./ext_barrel.mjs";\nexport function viaExtBarrel() { return renamed(); }\n',
    "helpers.mjs": (
        "export function unplaced() { return 1; }\n"
        "export function aliased() { return 2; }\n"
    ),
    "unplaced_user.mjs": 'import { unplaced } from "./missing.mjs";\nexport function viaMissing() { return unplaced(); }\n',
    "alias_barrel.mjs": 'export { aliased } from "ext:alias/helpers.mjs";\n',
    "alias_user.mjs": 'import { aliased } from "./alias_barrel.mjs";\nexport function viaAliasBarrel() { return aliased(); }\n',
    "pkg/target.js": "module.exports = function target() { return 1; };\n",
    "pkg/index.js": "function other() { return 2; }\nmodule.exports = { target: other };\n",
    "pkg/app.js": 'const fn = require("./target");\nfunction runWhole() { return fn(); }\n',
    "pkg_user.js": 'const { target } = require("./pkg");\nfunction viaFolder() { return target(); }\n',
}


@pytest.fixture(scope="module")
def graph(tmp_path_factory: pytest.TempPathFactory) -> RecordedGraph:
    root = tmp_path_factory.mktemp("cjsren") / "cjsren"
    for rel, text in FILES.items():
        _write(root, rel, text)
    return _index(root, MagicMock())


def _callees(graph: RecordedGraph, caller: str) -> dict[str, str]:
    prefix = f"{graph.project}."
    return {
        dst.removeprefix(prefix): str(props.get("resolution"))
        for src, rel, dst, props in graph.edges
        if rel == "CALLS" and src == f"{prefix}{caller}"
    }


def test_renamed_property_export_and_shadowing_rules(graph: RecordedGraph) -> None:
    app_callees = _callees(graph, "app.run")
    assert app_callees.get("lib.beta") == "exact"
    assert app_callees.get("lib.alpha") == "exact"
    assert "lib.gamma" not in app_callees

    for caller, module in (
        ("user.viaShadow", "shadow"),
        ("esm_user.viaEsmShadow", "esm_shadow"),
    ):
        assert _callees(graph, caller) == {f"{module}.beta": "exact"}, caller

    for caller in (
        "ext_user.viaExtShadow",
        "ext_esm_user.viaExtEsmShadow",
        "ext_barrel_user.viaExtBarrel",
    ):
        assert _callees(graph, caller) == {}, caller


def test_folder_whole_module_fallback_and_replaced_export_boundaries(
    graph: RecordedGraph,
) -> None:
    assert _callees(graph, "pkg.app.runWhole") == {"pkg.target.target": "exact"}
    assert _callees(graph, "pkg_user.viaFolder").get("pkg.index.other") == "exact"
    assert _callees(graph, "unplaced_user.viaMissing") == {
        "helpers.unplaced": "heuristic"
    }
    assert _callees(graph, "alias_user.viaAliasBarrel") == {
        "helpers.aliased": "heuristic"
    }
    assert "replaced.beta" not in _callees(graph, "replaced_user.viaReplaced")
