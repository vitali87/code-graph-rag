# TypeScript interface `method_signature`s and `abstract` method declarations
# become Method nodes, receive OVERRIDES/CALLS edges, and keep their abstract
# mark across incremental syncs (issue #2524).
from __future__ import annotations

from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from evals.cgr_graph import _capture, _StatefulIngestor
from evals.dead_code import cgr_dead_code, default_dead_code_config

_METHOD = "Method"
_FUNCTION = "Function"

REPO_TS = """\
export interface Repo {
  find(id: string): string;
  save(v: string): void;
}
export class MemRepo implements Repo {
  find(id: string) { return id; }
  save(v: string) {}
}
export class CachedRepo extends MemRepo implements Repo {
  find(id: string) { return "c" + id; }
}
export function use(r: Repo): string { return r.find("x"); }
"""

SHAPE_TS = """\
export interface Shape { area(): number; }
export abstract class Base implements Shape {
  abstract area(): number;
  describe(): string { return "area=" + this.area(); }
}
export class Sq extends Base { area(): number { return 1; } }
"""

DEAD_REPO_TS = """\
interface Repo {
  find(id: string): string;
  unused(): void;
}
class MemRepo implements Repo {
  find(id: string) { return id; }
  unused() {}
}
class DiskRepo implements Repo {
  find(id: string) { return "d" + id; }
  unused() {}
}
function use(r: Repo): string { return r.find("x"); }
export function main() { use(new MemRepo()); use(new DiskRepo()); }
"""


class _Graph:
    def __init__(self, root: Path) -> None:
        ingestor = _capture(root, "proj")
        self.nodes = ingestor.nodes
        self.rels = {(str(f), rel, str(t)) for _fl, f, rel, _tl, t in ingestor.rels}

    def labelled(self, label: str) -> set[str]:
        return {str(uid) for (lbl, uid) in self.nodes if lbl == label}

    def edges(self, rel: str) -> set[tuple[str, str]]:
        return {(f, t) for f, r, t in self.rels if r == rel}


def _graph(tmp_path: Path, files: dict[str, str]) -> _Graph:
    root = tmp_path / "proj"
    root.mkdir(parents=True, exist_ok=True)
    for name, body in files.items():
        (root / name).write_text(body, encoding="utf-8")
    return _Graph(root)


@pytest.mark.parametrize("ext", [".ts", ".tsx"])
def test_interface_method_nodes_overrides_and_calls(tmp_path: Path, ext: str) -> None:
    graph = _graph(tmp_path, {f"i{ext}": REPO_TS})
    methods = graph.labelled(_METHOD)
    assert {"proj.i.Repo.find", "proj.i.Repo.save"} <= methods, sorted(methods)
    defines = graph.edges("DEFINES_METHOD")
    assert ("proj.i.Repo", "proj.i.Repo.find") in defines
    assert ("proj.i.Repo", "proj.i.Repo.save") in defines
    props = graph.nodes[(_METHOD, "proj.i.Repo.find")]
    assert (props["name"], props["start_line"], props["end_line"], props["path"]) == (
        "find",
        2,
        2,
        f"i{ext}",
    )
    overrides = graph.edges("OVERRIDES")
    assert ("proj.i.MemRepo.find", "proj.i.Repo.find") in overrides
    assert ("proj.i.MemRepo.save", "proj.i.Repo.save") in overrides
    assert ("proj.i.use", "proj.i.Repo.find") in graph.edges("CALLS")


def test_sole_cross_file_generic_and_chained_interface_dispatch(tmp_path: Path) -> None:
    sole = _graph(
        tmp_path / "sole",
        {
            "i.ts": (
                "export interface Repo { find(id: string): string; }\n"
                "export class MemRepo implements Repo { find(id: string) { return id; } }\n"
                "export function use(r: Repo): string { return r.find('x'); }\n"
            )
        },
    ).edges("CALLS")
    assert {
        ("proj.i.use", "proj.i.Repo.find"),
        ("proj.i.use", "proj.i.MemRepo.find"),
    } <= sole

    cross = _graph(
        tmp_path / "cross",
        {
            "repo.ts": "export interface Repo { find(id: string): string; }\n",
            "impls.ts": (
                "import { Repo } from './repo';\n"
                "export class A implements Repo { find(id: string) { return id; } }\n"
                "export class B implements Repo { find(id: string) { return id; } }\n"
            ),
            "use.ts": (
                "import { Repo } from './repo';\n"
                "export function use(r: Repo) { return r.find('x'); }\n"
            ),
        },
    )
    assert ("proj.use.use", "proj.repo.Repo.find") in cross.edges("CALLS")
    assert {
        ("proj.impls.A.find", "proj.repo.Repo.find"),
        ("proj.impls.B.find", "proj.repo.Repo.find"),
    } <= cross.edges("OVERRIDES")

    gen_and_chain = _graph(
        tmp_path / "gen",
        {
            "g.ts": (
                "export interface Repo<T> { find(id: string): T; }\n"
                "export class A implements Repo<string> { find(id: string) { return id; } }\n"
                "export class B implements Repo<string> { find(id: string) { return id; } }\n"
                "export function gen(r: Repo<string>) { return r.find('x'); }\n"
                "export function opt(r: Repo<string> | undefined) {\n"
                "  if (r) { return r.find('y'); }\n"
                "}\n"
            ),
            "s.ts": (
                "export interface Reader { read(): string; }\n"
                "export interface Stream extends Reader { read(): string; close(): void; }\n"
                "export class File implements Stream { read() { return ''; } close() {} }\n"
            ),
        },
    )
    assert {
        ("proj.g.gen", "proj.g.Repo.find"),
        ("proj.g.opt", "proj.g.Repo.find"),
    } <= gen_and_chain.edges("CALLS")
    assert {
        ("proj.s.Stream.read", "proj.s.Reader.read"),
        ("proj.s.File.read", "proj.s.Stream.read"),
        ("proj.s.File.close", "proj.s.Stream.close"),
    } <= gen_and_chain.edges("OVERRIDES")


@pytest.mark.parametrize("ext", [".ts", ".tsx"])
def test_abstract_methods_implements_overrides_and_this_calls(
    tmp_path: Path, ext: str
) -> None:
    src = SHAPE_TS + (
        "export abstract class Mid extends Base implements Shape {\n"
        "  abstract extra(): void;\n"
        "}\n"
    )
    graph = _graph(tmp_path, {f"abs{ext}": src})
    assert {"proj.abs.Base.area", "proj.abs.Shape.area"} <= graph.labelled(_METHOD)
    assert ("proj.abs.Base", "proj.abs.Base.area") in graph.edges("DEFINES_METHOD")
    assert "abstract" in graph.nodes[(_METHOD, "proj.abs.Base.area")]["modifiers"]
    assert {
        ("proj.abs.Base", "proj.abs.Shape"),
        ("proj.abs.Mid", "proj.abs.Shape"),
    } <= graph.edges("IMPLEMENTS")
    assert ("proj.abs.Mid", "proj.abs.Base") in graph.edges("INHERITS")
    assert {
        ("proj.abs.Sq.area", "proj.abs.Base.area"),
        ("proj.abs.Base.area", "proj.abs.Shape.area"),
    } <= graph.edges("OVERRIDES")
    assert {
        ("proj.abs.Base.describe", "proj.abs.Base.area"),
        ("proj.abs.Base.describe", "proj.abs.Sq.area"),
    } <= graph.edges("CALLS")


def test_interface_and_abstract_dead_code_reachability(tmp_path: Path) -> None:
    iface_root = tmp_path / "dead_iface"
    iface_root.mkdir()
    (iface_root / "m.ts").write_text(DEAD_REPO_TS, encoding="utf-8")
    dead_iface = cgr_dead_code(
        iface_root, "proj", default_dead_code_config(False, False)
    )
    for live in ("proj.m.Repo.find", "proj.m.MemRepo.find", "proj.m.DiskRepo.find"):
        assert live not in dead_iface
    assert {
        "proj.m.Repo.unused",
        "proj.m.MemRepo.unused",
        "proj.m.DiskRepo.unused",
    } <= dead_iface

    abs_root = tmp_path / "dead_abs"
    abs_root.mkdir()
    (abs_root / "m.ts").write_text(
        "abstract class Base {\n"
        "  abstract area(): number;\n"
        "  abstract never(): number;\n"
        "  describe(): string { return 'a=' + this.area(); }\n"
        "}\n"
        "class Sq extends Base {\n"
        "  area(): number { return 1; }\n"
        "  never(): number { return 2; }\n"
        "}\n"
        "export function main() { const s = new Sq(); return s.describe(); }\n",
        encoding="utf-8",
    )
    dead_abs = cgr_dead_code(abs_root, "proj", default_dead_code_config(False, False))
    assert "proj.m.Base.area" not in dead_abs
    assert "proj.m.Sq.area" not in dead_abs
    assert {"proj.m.Base.never", "proj.m.Sq.never"} <= dead_abs


def test_concrete_methods_and_plain_js_unchanged(tmp_path: Path) -> None:
    graph = _graph(
        tmp_path / "concrete",
        {
            "i.ts": REPO_TS,
            "abs.ts": SHAPE_TS,
            "direct.ts": (
                "import { MemRepo } from './i';\n"
                "export function direct(m: MemRepo) { return m.find('x'); }\n"
            ),
        },
    )
    assert {
        "proj.i.MemRepo.find",
        "proj.i.MemRepo.save",
        "proj.i.CachedRepo.find",
        "proj.abs.Base.describe",
        "proj.abs.Sq.area",
    } <= graph.labelled(_METHOD)
    assert ("proj.i.CachedRepo.find", "proj.i.MemRepo.find") in graph.edges("OVERRIDES")
    assert ("proj.i.MemRepo", "proj.i.Repo") in graph.edges("IMPLEMENTS")
    assert ("proj.abs.Sq", "proj.abs.Base") in graph.edges("INHERITS")
    calls = graph.edges("CALLS")
    assert ("proj.direct.direct", "proj.i.MemRepo.find") in calls
    assert ("proj.direct.direct", "proj.i.Repo.find") not in calls

    js_graph = _graph(
        tmp_path / "js",
        {
            "i.js": (
                "export class MemRepo { find(id) { return id; } }\n"
                "export function use() { const r = new MemRepo(); return r.find('x'); }\n"
            )
        },
    )
    assert js_graph.labelled(_METHOD) == {"proj.i.MemRepo.find"}
    assert ("proj.i.use", "proj.i.MemRepo.find") in js_graph.edges("CALLS")


def test_non_method_signatures_and_overloads(tmp_path: Path) -> None:
    graph = _graph(
        tmp_path,
        {
            "t.ts": (
                "export interface Opts {\n"
                "  name: string;\n"
                "  cb: (x: number) => void;\n"
                "  nested: { inner(): void };\n"
                "  readonly [key: string]: unknown;\n"
                "  new (x: string): Opts;\n"
                "  (x: number): void;\n"
                "}\n"
                "export type Fn = (x: number) => void;\n"
                "export type Shape = { area(): number; label: string };\n"
                "export function take(o: { run(): void }): void { o.run(); }\n"
                "export let holder: { tick(): void };\n"
            ),
            "o.ts": (
                "export class C {\n"
                "  pick(a: string): string;\n"
                "  pick(a: number): string;\n"
                "  pick(a: unknown): string { return String(a); }\n"
                "}\n"
                "export interface I {\n"
                "  pick(a: string): string;\n"
                "  pick(a: number): string;\n"
                "}\n"
                "export abstract class A {\n"
                "  abstract pick(a: string): string;\n"
                "  abstract pick(a: number): string;\n"
                "}\n"
            ),
        },
    )
    callables = graph.labelled(_METHOD) | graph.labelled(_FUNCTION)
    assert {"proj.t.Opts.cb", "proj.t.Shape.area"} <= graph.labelled(_METHOD)
    for leaf in ("name", "nested", "inner", "label", "run", "tick", "Fn"):
        assert not any(qn.rsplit(".", 1)[-1] == leaf for qn in callables)
    assert "proj.t.take" in callables
    picks = {qn for qn in graph.labelled(_METHOD) if ".pick" in qn}
    assert picks == {"proj.o.C.pick", "proj.o.I.pick", "proj.o.A.pick"}
    assert graph.nodes[(_METHOD, "proj.o.C.pick")]["start_line"] == 4
    assert graph.nodes[(_METHOD, "proj.o.I.pick")]["start_line"] == 7


def test_untyped_receiver_sole_vs_multiple_implementations(tmp_path: Path) -> None:
    sole = _graph(
        tmp_path / "one",
        {
            "i.ts": (
                "export interface Repo { find(id: string): string; }\n"
                "export class MemRepo implements Repo { find(id: string) { return id; } }\n"
                "export function use(r) { return r.find('x'); }\n"
            )
        },
    ).edges("CALLS")
    assert ("proj.i.use", "proj.i.MemRepo.find") in sole
    assert ("proj.i.use", "proj.i.Repo.find") not in sole

    ambig = _graph(
        tmp_path / "two",
        {
            "i.ts": (
                "export interface Repo { find(id: string): string; }\n"
                "export class A implements Repo { find(id: string) { return id; } }\n"
                "export class B implements Repo { find(id: string) { return id; } }\n"
                "export function use(r) { return r.find('x'); }\n"
            )
        },
    ).edges("CALLS")
    assert not {c for c in ambig if c[0] == "proj.i.use"}


ABSTRACT_BASE_TS = (
    "export abstract class Base {\n  abstract find(id: string): string;\n}\n"
)
ONE_IMPL_TS = (
    'import { Base } from "./base";\n'
    "export class Impl extends Base {\n  find(id: string) { return id; }\n}\n"
)
TWO_IMPLS_TS = ONE_IMPL_TS + (
    "export class Other extends Base {\n  find(id: string) { return 'o' + id; }\n}\n"
)
INTERFACE_BASE_TS = "export interface Base {\n  find(id: string): string;\n}\n"
INTERFACE_IMPL_TS = (
    'import { Base } from "./base";\n'
    "export class Impl implements Base {\n  find(id: string) { return id; }\n}\n"
)
UNTYPED_USE_TS = (
    'import { Base } from "./base";\n'
    'import { Impl } from "./impl";\n'
    'export function use(r) { return r.find("x"); }\n'
)
UNTYPED_USE_BOTH_TS = (
    'import { Base } from "./base";\n'
    'import { Impl, Other } from "./impl";\n'
    'export function use(r) { return r.find("x"); }\n'
)


def test_caller_only_sync_restores_abstract_mark_and_dispatches(tmp_path: Path) -> None:
    parsers, queries = load_parsers()
    cases = [
        (
            "abs_one",
            ABSTRACT_BASE_TS,
            ONE_IMPL_TS,
            UNTYPED_USE_TS,
            {"proj.impl.Impl.find"},
        ),
        (
            "iface_one",
            INTERFACE_BASE_TS,
            INTERFACE_IMPL_TS,
            UNTYPED_USE_TS,
            {"proj.impl.Impl.find"},
        ),
        (
            "alias_property",
            "export type Base = { find: (id: string) => string };\n",
            INTERFACE_IMPL_TS,
            UNTYPED_USE_TS,
            {"proj.impl.Impl.find"},
        ),
        (
            "typed_alias",
            "export type Base = { find(id: string): string };\n",
            "",
            'import type { Base } from "./base";\nexport function use(r: Base) { return r.find("x"); }\n',
            {"proj.base.Base.find"},
        ),
        ("abs_two", ABSTRACT_BASE_TS, TWO_IMPLS_TS, UNTYPED_USE_BOTH_TS, set()),
    ]
    for case_id, base, impl, use, expected in cases:
        root = tmp_path / case_id
        root.mkdir()
        for name, body in {"base.ts": base, "impl.ts": impl, "use.ts": use}.items():
            (root / name).write_text(body, encoding="utf-8")
        store = _StatefulIngestor()

        def _make_updater(
            repo: Path = root, st: _StatefulIngestor = store
        ) -> GraphUpdater:
            return GraphUpdater(
                ingestor=st,
                repo_path=repo,
                parsers=parsers,
                queries=queries,
                project_name="proj",
            )

        def _use_calls(st: _StatefulIngestor = store) -> set[str]:
            return {
                str(target)
                for _sl, source, rel, _tl, target in st.edges
                if str(source) == "proj.use.use"
                and rel == cs.RelationshipType.CALLS.value
            }

        _make_updater().run(force=True)
        assert _use_calls() == expected, case_id
        (root / "use.ts").write_text(f"{use}// touched\n", encoding="utf-8")
        synced = _make_updater()
        synced.run(force=False)
        assert _use_calls() == expected, case_id
        if case_id == "abs_one":
            assert synced.function_registry.is_abstract("proj.base.Base.find")
            assert not synced.function_registry.is_abstract("proj.impl.Impl.find")
