"""Checker evidence and fallbacks for JS, TS and TSX (#1180)."""

import json
import os
import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.config import settings
from codebase_rag.parsers.frontends import FRONTENDS, LanguageFrontend
from codebase_rag.parsers.ts_frontend import frontend as ts
from codebase_rag.tests.conftest import get_relationships, run_updater

_TOOL = FRONTENDS[cs.SupportedLanguage.TS]


def _repo(root: Path, files: dict[str, str]) -> list[Path]:
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(text.encode())
    return [root / name for name in files]


def _pairs(sink: MagicMock, rel: str) -> set[tuple[str, str]]:
    return {(c.args[0][2], c.args[2][2]) for c in get_relationships(sink, rel)}


def _graph(root: Path) -> MagicMock:
    sink = MagicMock()
    run_updater(root, sink, skip_if_missing="typescript")
    return sink


def test_selection_installation_and_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "proj"
    files = _repo(root, {"app.js": "function work() {} work();"})
    for language in cs.JS_TS_LANGUAGES:
        assert isinstance(FRONTENDS[language], LanguageFrontend)
    monkeypatch.setattr(settings, "CGR_HOME", tmp_path / "cache")
    monkeypatch.setattr(settings, "TS_FRONTEND", cs.TsFrontend.AUTO)
    install = MagicMock(return_value=False)
    monkeypatch.setattr(ts, "_install", install)
    monkeypatch.setattr(ts, "ts_frontend_available", lambda: True)
    monkeypatch.setattr(ts, "program_on_path", lambda name: name)
    assert _TOOL.run(root, files).is_empty()
    install.assert_not_called()
    assert ts.ts_fingerprint(root) == ["TS_FRONTEND=treesitter"]
    (root / "jsconfig.json").write_text("{}")
    assert _TOOL.run(root, files).is_empty()
    install.assert_called_once()
    monkeypatch.setattr(ts, "ts_frontend_available", lambda: False)
    assert ts.resolve_ts_frontend() == cs.TsFrontend.TREESITTER
    assert _TOOL.run(root, files).is_empty()
    assert ts.ts_fingerprint(root) == ["TS_FRONTEND=treesitter"]


def test_timeout_and_invalid_output_keep_syntax_graph(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "proj"
    files = _repo(root, {"app.ts": "function work() {} work();"})
    monkeypatch.setattr(settings, "CGR_HOME", tmp_path / "cache")
    monkeypatch.setattr(settings, "TS_FRONTEND", cs.TsFrontend.TYPESCRIPT)
    monkeypatch.setattr(ts, "ts_frontend_available", lambda: True)
    monkeypatch.setattr(ts, "_compiler", lambda: Path(__file__))
    with monkeypatch.context() as patch:
        patch.setattr(ts, "program_on_path", lambda name: name)
        run = MagicMock(
            side_effect=[
                subprocess.TimeoutExpired("node", 1),
                subprocess.CompletedProcess(["node"], 0, b"{}"),
            ]
        )
        patch.setattr(ts.subprocess, "run", run)
        for _ in range(2):
            assert _TOOL.run(root, files).is_empty()
        assert run.call_count == 2
    monkeypatch.setattr(ts, "ts_frontend_available", lambda: False)
    assert ("proj.app", "proj.app.work") in _pairs(_graph(root), "CALLS")


def test_inputs_and_compiler_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "proj"
    files = _repo(
        root,
        {
            "app.ts": "export function run() {}",
            "other.vue": "<template/>",
            "tsconfig.json": '{"references":[{"path":"./pkg/project.json"}], "files":[]}',
            "pkg/project.json": '{"extends":"../common","include":["../app.ts"]}',
            "common.json": '{"compilerOptions":{"strict":true}}',
            "package.json": '{"name":"@scope/app"}',
            "node_modules/foreign/tsconfig.json": "{}",
        },
    )
    outside = tmp_path / "untracked.ts"
    outside.write_text("export function untracked(){}")
    assert ts._selected(root, [outside, *files]) == ["app.ts"]
    monkeypatch.setattr(settings, "TS_FRONTEND", cs.TsFrontend.AUTO)
    monkeypatch.setattr(ts, "ts_frontend_available", lambda: True)
    uncached = ts.ts_fingerprint(root)
    monkeypatch.setattr(ts, "_compiler", lambda: Path(__file__))
    first = ts.ts_fingerprint(root)
    assert first != uncached
    lock = json.loads((ts._TOOL_SRC / "package-lock.json").read_text())
    assert (
        first[0]
        == "TS_FRONTEND=" + lock["packages"]["node_modules/typescript"]["version"]
    )
    assert {line.split("=")[0] for line in first[1:]} == {
        "tsconfig.json",
        "pkg/project.json",
        "common.json",
        "package.json",
    }
    (root / "common.json").write_text("{}")
    assert first != ts.ts_fingerprint(root)
    monkeypatch.setattr(settings, "CGR_HOME", root / ".cache")
    assert _TOOL.run(root, files).is_empty()


def test_workspace_base_edit_invalidates_compiler_fingerprint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "proj"
    _repo(
        root,
        {
            "tsconfig.json": '{"extends": "@scope/config"}',
            "config/package.json": '{"name": "@scope/config", "exports": "./options.json"}',
            "config/options.json": '{"compilerOptions":{"strict":true}}',
        },
    )
    monkeypatch.setattr(settings, "TS_FRONTEND", cs.TsFrontend.AUTO)
    monkeypatch.setattr(ts, "ts_frontend_available", lambda: True)
    monkeypatch.setattr(ts, "_compiler", lambda: Path(__file__))
    first = ts.ts_fingerprint(root)
    assert any(line.startswith("config/options.json=") for line in first)
    (root / "config/options.json").write_text("{}")
    assert ts.ts_fingerprint(root) != first


def test_graph_joins_by_position_and_keeps_callbacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "proj"
    app = 'import { run } from "./device";\nfunction done() {}\nfunction schedule(fn:()=>void) {}\nrun(); schedule(done);'
    _repo(
        root,
        {
            "app.ts": app,
            "device.ts": "export function run() {}",
            "device.web.ts": "export function run() {}",
        },
    )
    payload = {
        "rows": [
            {
                "file": "app.ts",
                "conflicts": [],
                "imports": [["./device", False, "device.web.ts"]],
                "calls": [
                    [4, 0, "run", ["run", "device.web.ts", 1, 7]],
                    [4, 7, "schedule", None],
                ],
                "types": [],
                "bases": [],
                "members": [],
                "implementers": [],
            }
        ],
        "failed": [],
    }
    facts = ts._facts(json.dumps(payload).encode())
    assert not facts.is_empty()
    monkeypatch.setattr(settings, "TS_FRONTEND", cs.TsFrontend.AUTO)
    monkeypatch.setattr(_TOOL, "run", MagicMock(return_value=facts))
    monkeypatch.setattr(ts, "ts_frontend_available", lambda: False)
    sink = _graph(root)
    assert _pairs(sink, "CALLS") == {("proj.app", "proj.device.web.run")}
    assert ("proj.app", "proj.app.done") in _pairs(sink, "REFERENCES")
    assert ("proj.app", "proj.device.web") in _pairs(sink, "IMPORTS")


@pytest.fixture
def compiler(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    if not (path := os.environ.get("CGR_TEST_TYPESCRIPT")):
        pytest.skip("Set CGR_TEST_TYPESCRIPT to the pinned lib/typescript.js")
    monkeypatch.setattr(ts, "_compiler", lambda: Path(path))
    monkeypatch.setattr(settings, "TS_FRONTEND", cs.TsFrontend.AUTO)
    monkeypatch.setattr(settings, "CGR_HOME", tmp_path / "cache")
    assert ts.resolve_ts_frontend() == cs.TsFrontend.TYPESCRIPT


def test_real_compiler_binds_narrowed_overloads_jsdoc_jsx_and_merged_interfaces(
    tmp_path: Path, compiler: None
) -> None:
    root = tmp_path / "proj"
    files = _repo(root, _PROJECT)
    facts = _TOOL.run(root, files)
    assert not facts.degraded_roots
    assert facts.checked_files == _PROJECT.keys() - {"tsconfig.json"}
    row = _PROJECT["view.tsx"].splitlines()[8].encode()
    assert facts.expression_types["view.tsx", 9, row.index(b"pick")].name == "Primary"
    assert (
        facts.resolved_call_sites["view.tsx", 9, row.index(b"act"), "act"].target_line
        == 3
    )
    assert (
        facts.resolved_call_sites["view.tsx", 9, row.rindex(b"act"), "act"].target_line
        == 8
    )
    assert facts.resolved_call_sites["view.tsx", 10, 34, "act"].target_line == 8
    assert facts.resolved_call_sites["view.tsx", 12, 16, "html"].name == "tag"
    assert facts.external_sites == {
        ("view.tsx", 11, 18, "outside"),
        ("view.tsx", 11, 34, "trim"),
    }
    assert facts.base_kinds["view.tsx", 4] == {"Base": "INHERITS", "Port": "IMPLEMENTS"}
    sink = _graph(root)
    calls = _pairs(sink, "CALLS")
    assert {target for caller, target in calls if caller == "proj.view.render"} == {
        "proj.lib.core.choose",
        "proj.lib.core.Primary.act",
        "proj.lib.core.Other.act",
        "proj.lib.core.Port@11.write",
        "proj.view.Adapter.write",
        "proj.lib.core.tag",
        "proj.lib.device.web.platform",
    }
    assert ("proj.legacy.old", "proj.lib.core.Primary.act") in calls
    assert ("proj.lib.core.Primary.viaThis", "proj.lib.core.Primary.act") in calls
    assert ("proj.view.Adapter.read", "proj.lib.core.Primary.act") in calls
    assert ("proj.view.render", "proj.lib.core.Icon") in _pairs(sink, "REFERENCES")
    assert ("proj.view.render", "proj.lib.core.Primary") in _pairs(sink, "INSTANTIATES")
    assert ("proj.view.Adapter", "proj.lib.core.Primary") in _pairs(sink, "INHERITS")
    assert _pairs(sink, "IMPLEMENTS") == {
        ("proj.view.Adapter", "proj.lib.core.Port"),
        ("proj.view.Adapter", "proj.lib.core.Port@11"),
    }


def test_real_project_references_and_uninstalled_workspace(
    tmp_path: Path, compiler: None
) -> None:
    root = tmp_path / "proj"
    files = _repo(root, _WORKSPACE)
    facts = _TOOL.run(root, files)
    assert not facts.degraded_roots
    assert (
        facts.module_resolutions["apps/ui/entry.tsx", "@components/hello", False]
        == "widgets/hello.jsx"
    )
    assert (
        facts.module_resolutions["apps/ui/entry.tsx", "@acme/core", False]
        == "packages/core/src/index.ts"
    )
    assert (
        facts.module_resolutions["apps/ui/call.js", "@acme/core/nested", True]
        == "packages/core/src/sub.ts"
    )
    assert facts.module_resolutions["ambient.ts", "virtual:x", False] == "amb.d.ts"
    assert not (root / "node_modules").exists()
    sink = _graph(root)
    assert ("proj.apps.ui.entry.main", "proj.packages.core.src.index.run") in _pairs(
        sink, "CALLS"
    )
    assert ("proj.apps.ui.call", "proj.packages.core.src.sub.sub") in _pairs(
        sink, "CALLS"
    )
    assert ("proj.apps.ui.entry.main", "proj.widgets.hello.Hello") in _pairs(
        sink, "REFERENCES"
    )


def test_real_external_types_and_missing_modules_do_not_run_code(
    tmp_path: Path, compiler: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "proj"
    files = _repo(
        root,
        {
            "app.js": 'import {save} from "store"; import * as missing from "absent";\nsave(); missing.run();'
        },
    )
    _repo(
        root,
        {
            "node_modules/store/package.json": '{"name":"store","types":"./types.d.ts","main":"./index.js"}',
            "node_modules/store/types.d.ts": "export function save():void;",
            "node_modules/store/index.js": 'throw new Error("must not run");',
        },
    )
    monkeypatch.setattr(settings, "TS_FRONTEND", cs.TsFrontend.TYPESCRIPT)
    facts = _TOOL.run(root, files)
    assert facts.checked_files == {"app.js"}
    assert facts.external_sites == {("app.js", 2, 0, "save"), ("app.js", 2, 16, "run")}
    assert facts.module_resolutions == {
        ("app.js", "store", False): None,
        ("app.js", "absent", False): None,
    }


_PROJECT = {
    "tsconfig.json": """{
  "compilerOptions": {
    "target":"ES2022","module":"ESNext","moduleResolution":"Bundler",
    "strict":true,"paths":{"@lib/*":["./lib/*"]},"allowJs":true,
    "moduleSuffixes":[".web",""],"checkJs":true,"noEmit":true,"jsx":"preserve"
  }
}""",
    "lib/core.ts": """export class Primary {
  readonly kind = 'a';
  act(): number { return 1; }
  viaThis(): number {return this.act();}
}
export class Other {
  readonly kind = 'b';
  act(): number {return 2;}
}
export interface Port { read(): number; }
export interface Port { write(): number; }
export function choose(x: number): Primary;
export function choose(x: string): Other;
export function choose(x: number | string): Primary | Other {return typeof x === 'string' ? new Other() : new Primary();}
export function tag(p: TemplateStringsArray): string {return p[0];}
export function Icon() {return null;}
""",
    "lib/bridge.ts": 'export {Primary as Base, Other, Port, choose as pick, tag as html, Icon as Glyph} from "./core.js";',
    "lib/index.ts": 'export * from "./bridge.js";',
    "lib/device.ts": "export function platform(){return 0;}",
    "lib/device.web.ts": "export function platform(){return 1;}",
    "other.ts": """export class Unrelated {act(){return 4;} write(){return true;}}
export function trim(){return 2;}
export function outside(){return 1;}
export function Icon(){return 2;}
export function tag(){return 4;}
export function choose(){return 0;}
""",
    "view.tsx": """import {Base, Other, Port, pick, html, Glyph} from "@lib/index";
import {platform} from "@lib/device";
import {outside} from "unknown-pkg";
export class Adapter extends Base implements Port {
 read() {return this.act();}
 write() {return 1;}
}
export function render(value: Base | Other, port: Port) {
    const text = "❄"; const v = pick(7); v.act(); pick("s").act(); platform();
    if (value.kind === 'b') value.act();
    port.write(); outside(); text.trim();
    const msg = html`a`;
    const item = new Base();
    return <Glyph/>;
}
""",
    "legacy.js": """/** @param {import("./lib/core").Primary} item */
export function old(item) { return item.act(); }
""",
}


_WORKSPACE = {
    "tsconfig.json": '{"files":[],"references":[{"path":"./apps/ui/tsconfig.app.json"},{"path":"./packages/core"}]}',
    "apps/ui/tsconfig.app.json": '{"extends":"../../shared.json","include":["*.tsx"],"compilerOptions":{"paths":{"@components/*":["../../widgets/*"]}}}',
    "shared.json": '{"compilerOptions":{"moduleResolution":"bundler","module":"esnext","jsx":"preserve","target":"es2022"}}',
    "packages/core/tsconfig.json": '{"extends":"../../shared.json","compilerOptions":{"composite":true}}',
    "packages/core/package.json": '{"name":"@acme/core","exports":{".":{"types":"./src/index.ts","default":"./dist/index.js"},"./nested":"./src/sub.ts"}}',
    "packages/core/src/index.ts": "export const run = () => 3; export function help(){ return run(); }",
    "packages/core/src/sub.ts": "export function sub() {return 4;}",
    "widgets/hello.jsx": "export const Hello = () => <p/>;",
    "apps/ui/entry.tsx": """import { run, help } from "@acme/core"; import {sub} from "@acme/core/nested"; import {Hello} from "@components/hello";
export function main(){ run(); help(); sub(); return <Hello/>; }""",
    "apps/ui/call.js": 'const { sub } = require("@acme/core/nested"); sub();',
    "amb.d.ts": 'declare module "virtual:x" { export function ping(): void; }',
    "ambient.ts": 'import {ping} from "virtual:x";ping();',
    "dup.ts": "export const run = () => 4; export function help() {} export function sub() {}",
}


def test_real_ambiguous_exports_and_runtime_types(
    tmp_path: Path, compiler: None
) -> None:
    root = tmp_path / "proj"
    files = _repo(
        root,
        {
            "a.ts": "export class A { count() { return 1; } } export function dup() {}",
            "b.ts": "export class B { count() { return 2; } } export function dup() {}",
            "index.ts": 'export * from "./a"; export * from "./b";',
            "use.ts": """import {A, B, dup} from "./index";
interface Countable { count(): number }
function mixed(f: boolean): Countable { if(f) return new B(); return new A(); }
function same(f: boolean): Countable { if(f) return new A(); return new A(); }
export function uncertain(f: boolean) { const x=mixed(f); dup(); return x.count(); }
export function certain(f: boolean) { const x=same(f); return x.count(); }""",
            "view.js": """function View(name) { this.lookup(name); }
View.prototype.lookup = function lookup(name) { return name; }
module.exports = View;""",
        },
    )
    facts = _TOOL.run(root, files)
    assert {site[-1] for site in facts.ambiguous_sites} == {"dup"}
    assert not [site for site in facts.resolved_call_sites if site[-1] == "dup"]
    calls = _pairs(_graph(root), "CALLS")
    assert {target for caller, target in calls if caller == "proj.use.certain"} == {
        "proj.use.same",
        "proj.use.Countable.count",
        "proj.a.A.count",
    }
    assert {target for caller, target in calls if caller == "proj.use.uncertain"} == {
        "proj.use.mixed",
        "proj.use.Countable.count",
    }
    assert {target for caller, target in calls if caller == "proj.view.View"} == {
        "proj.view.View.lookup",
        "proj.view.lookup",
    }


def test_real_checker_distinguishes_static_proofs_from_name_matches(
    tmp_path: Path,
    compiler: None,
) -> None:
    root = tmp_path / "proj"
    _repo(
        root,
        {
            "a.ts": """export class A { run() { return 1; } }
declare const tools: { A: new () => A };
export function generic<T extends A>(x: T) { return x.run(); }
export function made(x: InstanceType<typeof A>) { return x.run(); }
export function constructed() { return new tools.A().run(); }
export function branch(flag: boolean) {
  if(flag) { const obj={ run(){return 1;} }; return obj.run(); }
  { const obj={ run(){return 2;} }; return obj.run(); }
}
"""
        },
    )
    calls = get_relationships(_graph(root), "CALLS")
    assert {(edge.args[0][2], edge.args[2][2]) for edge in calls} == {
        ("proj.a.generic", "proj.a.A.run"),
        ("proj.a.made", "proj.a.A.run"),
        ("proj.a.constructed", "proj.a.A.run"),
        ("proj.a.branch", "proj.a.branch.run"),
        ("proj.a.branch", "proj.a.branch.run@8"),
    }
    assert all(
        edge.kwargs["properties"][cs.KEY_RESOLUTION] == cs.EdgeResolution.EXACT
        for edge in calls
    )


_NAMED_CALLS = """export function a() {}
export function b() {}
export function make() { return function made() {}; }
export function either(f: boolean) { if (f) return a; return b; }
declare function keep<T>(callback: T, deps: unknown[]): T;
const table = { run: a, b };
class Box { readonly held = a; loose = a; get got() { return a; } }
export function annotated() { const f: typeof a = b; f(); }
export function asserted() { const f = b as typeof a; f(); }
export function parameter(f: typeof a) { f(); }
export function defaulted(f = a) { f(); }
export function reassigned() { let f = a; f = b; f(); }
export function picked(i: number) { const fs = [a, b]; for (const f of fs) f(); }
export function chosen(x: boolean) { const f = either(x); f(); }
export function loose(box: Box) { box.loose(); }
export function own() { const f: typeof a = () => { b(); }; f(); }
export function constant() { const f = a, g = f; g(); }
export function member() { table.run(); }
export function shorthand() { table.b(); }
export function unpacked() { const { run } = table; run(); }
export function renamed() { const { run: go } = table; go(); }
export function kept() { const f = keep(a, []); f(); }
export function returned() { const f = make(); f(); }
export function field(box: Box) { box.held(); }
export function getter(box: Box) { box.got(); }
"""


def test_a_signature_names_the_target_only_where_the_callee_holds_it(
    tmp_path: Path, compiler: None
) -> None:
    root = tmp_path / "proj"
    files = _repo(root, {"app.ts": _NAMED_CALLS})
    facts = _TOOL.run(root, files)
    lines = _NAMED_CALLS.splitlines()
    callers = {
        n: line.removeprefix("export function ").split("(")[0]
        for n, line in enumerate(lines, 1)
        if n > lines.index(next(x for x in lines if x.startswith("class Box")))
    }
    found: dict[str, set[str]] = {}
    for (_path, line, _column, _name), target in facts.resolved_call_sites.items():
        found.setdefault(callers[line], set()).add(target.name)
    assert found == {
        "annotated": {"b"},
        "asserted": {"b"},
        "chosen": {"either"},
        "own": {"", "b"},
        "constant": {"a"},
        "member": {"a"},
        "shorthand": {"b"},
        "unpacked": {"a"},
        "renamed": {"a"},
        "kept": {"a", "keep"},
        "returned": {"made", "make"},
        "field": {"a"},
        "getter": {"a"},
    }


def test_a_call_through_another_functions_type_runs_the_value(
    tmp_path: Path, compiler: None
) -> None:
    root = tmp_path / "proj"
    _repo(
        root,
        {
            "app.ts": """function a() {}
function b() {}
export function run() { const f: typeof a = b; f(); }"""
        },
    )
    calls = _pairs(_graph(root), "CALLS")
    assert {target for caller, target in calls if caller == "proj.app.run"} == {
        "proj.app.b"
    }


def test_a_function_named_require_loads_no_module(
    tmp_path: Path, compiler: None
) -> None:
    # PR #4236 review: its result was taken for a package's.
    root = tmp_path / "proj"
    files = _repo(
        root,
        {
            "own.ts": """class Worker { run() {} }
function require(name: string) { return new Worker(); }
const worker = require("local");
export function start() { worker.run(); }
""",
            "node.mjs": """import { createRequire } from "node:module";
const require = createRequire(import.meta.url);
const other = require("absent");
export function start() { other.run(); }
""",
            "plain.js": 'const other = require("absent");\nfunction go() { other.run(); }',
        },
    )
    facts = _TOOL.run(root, files)
    assert {key[0] for key in facts.module_resolutions if key[1] != "node:module"} == {
        "node.mjs",
        "plain.js",
    }
    assert {site[0] for site in facts.external_sites if site[-1] == "run"} == {
        "node.mjs",
        "plain.js",
    }
    assert ("proj.own.start", "proj.own.Worker.run") in _pairs(_graph(root), "CALLS")


def test_an_alias_only_vite_knows_is_left_to_the_indexer(
    tmp_path: Path, compiler: None
) -> None:
    # PR #4236 review: the lookup that failed took the import out of the project.
    root = tmp_path / "proj"
    files = _repo(
        root,
        {
            "web/vite.config.ts": """import { fileURLToPath } from "node:url";
export default { resolve: { alias: {
  "@": fileURLToPath(new URL("./src", import.meta.url)),
} } };
""",
            "web/src/worker.ts": "export function run() {}",
            "web/src/main.ts": 'import { run } from "@/worker";\n'
            'import { gone } from "absent";\n'
            "export function start() { run(); gone(); }\n",
        },
    )
    facts = _TOOL.run(root, files)
    assert {
        key[1] for key in facts.module_resolutions if key[0] == "web/src/main.ts"
    } == {"absent"}
    assert ("web/src/main.ts", 3, 33, "gone") in facts.external_sites
    assert ("proj.web.src.main.start", "proj.web.src.worker.run") in _pairs(
        _graph(root), "CALLS"
    )


@pytest.mark.parametrize(
    ("memory", "limit"), [(2**30, 1024), (8 * 2**30, 2048), (256 * 2**30, 4096)]
)
def test_the_checkers_heap_is_bounded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, memory: int, limit: int
) -> None:
    # PR #4236 review: types that expand without end took the whole machine.
    root = tmp_path / "proj"
    files = _repo(root, {"app.ts": "run();"})
    monkeypatch.setattr(settings, "CGR_HOME", tmp_path / "cache")
    monkeypatch.setattr(settings, "TS_FRONTEND", cs.TsFrontend.TYPESCRIPT)
    monkeypatch.setattr(ts, "ts_frontend_available", lambda: True)
    monkeypatch.setattr(ts, "_compiler", lambda: Path(__file__))
    monkeypatch.setattr(ts, "program_on_path", lambda name: name)
    monkeypatch.setattr(
        ts.os,
        "sysconf",
        {"SC_PAGE_SIZE": 4096, "SC_PHYS_PAGES": memory // 4096}.__getitem__,
        raising=False,
    )
    run = MagicMock(side_effect=subprocess.CalledProcessError(134, ["node"]))
    monkeypatch.setattr(ts.subprocess, "run", run)
    assert _TOOL.run(root, files).is_empty()
    command = run.call_args.args[0]
    assert command[:2] == [cs.TS_NODE_BINARY, f"--max-old-space-size={limit}"]


_STORE = """type Setter = { _(value: number): void }['_'];
export interface Store { set: Setter; load: Setter; }
export interface Other { set: Setter; }
export function build(api: Store) {
  api.set = (value) => { void value; };
  return api;
}
export function wrap(api: Store) {
  const set: Store['set'] = (value) => { void value; };
  (api as Store).set = set;
  return api;
}
"""


def test_a_member_call_reaches_the_functions_the_checker_saw_assigned(
    tmp_path: Path, compiler: None
) -> None:
    root = tmp_path / "proj"
    _repo(
        root,
        {
            "store.ts": _STORE,
            "namesake.ts": """export function other() {
  const set = (value: string) => value;
  const load = (value: string) => value;
  return [set, load];
}
""",
            "use.ts": """import type { Store } from './store';
export function run(store: Store) { store.set(1); }
export function read(store: Store) { store.load(1); }
""",
        },
    )
    calls = {
        (edge.args[0][2], edge.args[2][2]): edge.kwargs["properties"][cs.KEY_RESOLUTION]
        for edge in get_relationships(_graph(root), "CALLS")
    }
    reached = {end: how for (start, end), how in calls.items() if start.endswith("run")}
    assert reached == {
        "proj.store.build.set": cs.EdgeResolution.OVERLOAD,
        "proj.store.wrap.set": cs.EdgeResolution.OVERLOAD,
    }
    # Nothing is seen assigned to `load`, so its namesake stays a guess.
    assert cs.EdgeResolution.OVERLOAD not in {
        how for (start, _), how in calls.items() if start.endswith("read")
    }


def test_a_function_of_another_type_or_a_rebound_name_is_no_implementation(
    tmp_path: Path, compiler: None
) -> None:
    root = tmp_path / "proj"
    files = _repo(
        root,
        {
            "a.ts": """interface Store { set: (value: number) => void; }
interface Other { set: (value: number) => void; }
export function build(api: Store, other: Other, flag: boolean) {
  other.set = (value) => { void value; };
  let chosen = (value: number) => { void value; };
  if (flag) chosen = () => {};
  api.set = chosen;
  api.set(1);
  (api as any).set = () => {};
}
"""
        },
    )
    facts = _TOOL.run(root, files)
    assert facts.member_sites == {}


def test_an_untyped_value_passed_as_the_type_supplies_its_functions(
    tmp_path: Path, compiler: None
) -> None:
    root = tmp_path / "proj"
    source = """interface Store { set: (value: number) => void; }
interface Other { set: (value: number) => void; }
declare function useStore(store: Store): void;
declare function useOther(other: Other): void;
export function create() {
  const set = (value: number) => { void value; };
  const api = { set };
  useStore(api);
  return api as any;
}
class Memory { set(value: number) { void value; } }
export const memory: Store = new Memory();
export function elsewhere() {
  const api = { set: (value: number) => { void value; } };
  useOther(api);
  const loose: any = { set: () => {} };
  useStore(loose);
}
export function run(store: Store) { store.set(1); }
"""
    files = _repo(root, {"a.ts": source})
    facts = _TOOL.run(root, files)
    line = source.splitlines().index(
        "export function run(store: Store) { store.set(1); }"
    )
    column = source.splitlines()[line].index("set(1)")
    found = facts.member_sites["a.ts", line + 1, column, "set"]
    # Neither the object typed as `Other` nor the one hidden by `any`.
    assert [site.target_line for site in found] == [6, 11]


def test_a_property_assigned_later_is_not_what_it_was_declared_with(
    tmp_path: Path, compiler: None
) -> None:
    root = tmp_path / "proj"
    source = """import { shared } from './shared';
interface Store { set: (value: number) => void; get: () => number; }
function obsolete(value: number) { void value; }
function replacement(value: number) { void value; }
function zero() { return 0; }
const api = { set: obsolete, get: zero };
api.set = replacement;
shared.set = replacement;
export const stores: Store[] = [api, shared];
class Memory {
  set(value: number) { void value; }
  get() { return 1; }
  constructor() { this['set'] = replacement; this.get = this.get.bind(this); }
}
export const memory: Store = new Memory();
export function run(store: Store) { store.set(store.get()); }
"""
    shared = """function old(value: number) { void value; }
export const shared = { set: old, get() { return 2; } };
"""
    files = _repo(root, {"a.ts": source, "shared.ts": shared})
    found = {
        site[-1]: {(target.target_file, target.target_line) for target in targets}
        for site, targets in _TOOL.run(root, files).member_sites.items()
    }
    assert found == {"get": {("a.ts", 5), ("a.ts", 12), ("shared.ts", 2)}}


def test_a_call_that_names_a_declared_member_reaches_its_functions_too(
    tmp_path: Path, compiler: None
) -> None:
    # PR #4276 review: the interface's own member was an answer, so what the
    # checker saw it hold was never asked for.
    root = tmp_path / "proj"
    _repo(
        root,
        {
            "a.ts": """export interface I { run(value: number): void; go: (value: number) => void; }
function first(value: number) { void value; }
function second(value: number) { void value; }
export const one: I = { run: first, go: second };
class Two implements I { run(value: number) { void value; } go(value: number) { void value; } }
export const two: I = new Two();
export function runs(x: I) { x.run(1); }
export function goes(x: I) { x.go(1); }
export function own(x: Two) { x.run(1); }
""",
        },
    )
    calls = {
        (edge.args[0][2], edge.args[2][2]): edge.kwargs["properties"][cs.KEY_RESOLUTION]
        for edge in get_relationships(_graph(root), "CALLS")
    }
    exact, overload = cs.EdgeResolution.EXACT, cs.EdgeResolution.OVERLOAD
    assert calls == {
        ("proj.a.runs", "proj.a.I.run"): exact,
        ("proj.a.runs", "proj.a.Two.run"): exact,
        ("proj.a.runs", "proj.a.first"): overload,
        ("proj.a.goes", "proj.a.I.go"): exact,
        ("proj.a.goes", "proj.a.Two.go"): exact,
        ("proj.a.goes", "proj.a.second"): overload,
        ("proj.a.own", "proj.a.Two.run"): exact,
    }


def test_a_value_given_as_a_union_supplies_only_the_types_it_can_be(
    tmp_path: Path, compiler: None
) -> None:
    # PR #4276 review: `second` was taken for what an `A` runs too.
    root = tmp_path / "proj"
    source = """interface A { kind: 'a'; run(): void; }
interface B { kind: 'b'; run(value: number): void; only(): void; }
function first() {}
function second(value: number) { void value; }
export const values: (A | B)[] = [
  { kind: 'a', run: first },
  { kind: 'b', run: second, only: first },
];
export function a(x: A) { x.run(); }
export function b(x: B) { x.run(1); x.only(); }
export function either(x: A | B) { x.run(1); }
"""
    files = _repo(root, {"a.ts": source})
    found = {
        (site[1], site[-1]): {target.target_line for target in targets}
        for site, targets in _TOOL.run(root, files).member_sites.items()
    }
    assert found == {
        (9, "run"): {3},
        (10, "run"): {4},
        (10, "only"): {3},
        (11, "run"): {3, 4},
    }
