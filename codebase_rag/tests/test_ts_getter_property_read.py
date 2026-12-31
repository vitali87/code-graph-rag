# A JS/TS getter read as a property invokes the getter, so it must record an
# edge to the getter method regardless of the expression position of the read.
# Reads in direct return/assignment position already linked; reads nested in a
# ternary condition, a member chain, an `if` condition, or a binary expression
# did not, so the getter reported as dead. Found dogfooding TypeORM
# (PlainObjectToDatabaseEntityTransformer's `loadMap.mainLoadMapItem` in a
# ternary+chain, and JoinAttribute's `relation` getter read via `this.relation`
# in `if`/chain positions). Issue #984. The edge is emitted only when the read's
# property is a getter ON THE RECEIVER'S OWN CLASS, so unrelated same-named
# symbols are never revived.
from __future__ import annotations

from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.types_defs import PropertyDict, PropertyValue, ResultRow

PROJECT = "p"


class _Capture:
    def __init__(self) -> None:
        self.rels: list[tuple[PropertyValue, str, PropertyValue]] = []

    def ensure_node_batch(self, label: str, properties: PropertyDict) -> None:
        return None

    def ensure_relationship_batch(
        self,
        from_spec: tuple[str, str, PropertyValue],
        rel_type: str,
        to_spec: tuple[str, str, PropertyValue],
        properties: PropertyDict | None = None,
    ) -> None:
        self.rels.append((from_spec[2], str(rel_type), to_spec[2]))

    def flush_all(self) -> None:
        return None

    def fetch_all(
        self, query: str, params: PropertyDict | None = None
    ) -> list[ResultRow]:
        return []

    def execute_write(self, query: str, params: PropertyDict | None = None) -> None:
        return None


def _edge_to(cap: _Capture, leaf: str, rel: str) -> bool:
    return any(
        r == rel and str(to).rsplit(".", 1)[-1] == leaf for _frm, r, to in cap.rels
    )


_REFERENCES = str(cs.RelationshipType.REFERENCES)
_CALLS = str(cs.RelationshipType.CALLS)


def _run(tmp_path: Path, src: str) -> _Capture:
    (tmp_path / "c.ts").write_text(src)
    parsers, queries = load_parsers()
    cap = _Capture()
    GraphUpdater(
        ingestor=cap,
        repo_path=tmp_path,
        parsers=parsers,
        queries=queries,
        project_name=PROJECT,
    ).run(force=True)
    return cap


def test_getter_reads_across_receivers_and_compound_expressions(
    tmp_path: Path,
) -> None:
    cases = [
        (
            "this_compound",
            "export class T {\n  get thing() { return 1; }\n"
            "  method(a: number[]) { if (this.thing) return a.map(() => this.thing + 1); return this.thing ? 1 : 2; }\n}\n",
        ),
        (
            "local_and_cast",
            "class Base { get thing() { return 1; } }\n"
            "export class Sub extends Base {\n"
            "  method(raw: unknown) { const b = new Base(); return (raw as Base).thing + this!.thing + b.thing; }\n}\n",
        ),
        (
            "static_and_aug_assign",
            "export class Box {\n  static get thing() { return 1; }\n"
            "  static run() { return Box.thing ? 1 : 2; }\n"
            "  get val(): number { return 1; }\n  set val(v: number) {}\n"
            "  bump() { this.val += 1; }\n}\n",
        ),
    ]
    for name, src in cases:
        d = tmp_path / name
        d.mkdir()
        cap = _run(d, src)
        assert _edge_to(cap, "thing", _REFERENCES), name
        if name == "static_and_aug_assign":
            assert _edge_to(cap, "val", _REFERENCES)


def test_negative_non_getter_rebound_this_and_setter_writes(tmp_path: Path) -> None:
    cases = [
        (
            "plain_fn_this",
            "export class T {\n  get thing() { return 1; }\n"
            "  method() { function inner() { return this.thing + 1; } return inner; }\n}\n",
        ),
        (
            "obj_method_this",
            "export class T {\n  get thing() { return 1; }\n"
            "  method() { return { foo() { return this.thing + 1; } }; }\n}\n",
        ),
        (
            "setter_only_writes",
            "export class T {\n  get thing(): number { return 1; }\n"
            "  set thing(v: number) {}\n"
            "  method(arr: number[], o: any) { this.thing = 1; [this.thing] = arr; ({ x: this.thing } = o); }\n}\n",
        ),
        (
            "plain_field",
            "class Box { thing = 1; }\nexport class T { method() { const b = new Box(); return b.thing ? 1 : 0; } }\n",
        ),
        (
            "untyped_receiver",
            "export class Foo { get thing() { return 1; } }\nexport function handle(p: any) { return p.thing ? 1 : 2; }\n",
        ),
    ]
    for name, src in cases:
        d = tmp_path / name
        d.mkdir()
        assert not _edge_to(_run(d, src), "thing", _REFERENCES), name


def test_same_named_method_on_other_class_gets_calls_not_spurious_reference(
    tmp_path: Path,
) -> None:
    src = """class Box { get thing() { return 1; } }
export class Other {
  thing() { return 2; }
  run() {
    const other = new Other();
    return other.thing();
  }
}
"""
    cap = _run(tmp_path, src)
    assert not _edge_to(cap, "thing", _REFERENCES)
    assert _edge_to(cap, "thing", _CALLS)


def _index_stateful(
    tmp_path: Path, files: dict[str, str]
) -> tuple[Path, list[tuple[str, str, int | None, int | None, str | None]]]:
    from evals.cgr_graph import _StatefulIngestor

    root = tmp_path / PROJECT
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    store = _StatefulIngestor()
    parsers, queries = load_parsers()
    GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name=PROJECT,
    ).run(force=True)
    refs = [
        (
            str(edge[1]),
            str(edge[4]),
            props.get(cs.KEY_LINE) if isinstance(props.get(cs.KEY_LINE), int) else None,
            props.get(cs.KEY_COL) if isinstance(props.get(cs.KEY_COL), int) else None,
            str(props.get(cs.KEY_RESOLUTION))
            if props.get(cs.KEY_RESOLUTION) is not None
            else None,
        )
        for edge, props in store.edge_props.items()
        if str(edge[2]) == _REFERENCES
    ]
    return root, refs


def test_barrel_imported_accessor_pair_records_every_read_and_write_as_exact(
    tmp_path: Path,
) -> None:
    files = {
        "core.ts": (
            "export class Box {\n"
            "  private _val = 0;\n"
            "  constructor(v: number) { this._val = v; }\n"
            "  get value(): number { return this._val; }\n"
            "  set value(v: number) { this._val = v; }\n"
            "  run(): number { return this.value; }\n"
            "}\n"
            "export function formatPrice(n: number, c: string): string {\n"
            "  return `${n} ${c}`;\n"
            "}\n"
        ),
        "barrel.ts": 'export * from "./core";\n',
        "consumer.ts": (
            'import { Box, formatPrice } from "./barrel";\n'
            "export function checkout(n: number): string {\n"
            "  const b = new Box(n);\n"
            "  b.value = b.value + 1;\n"
            '  return formatPrice(b.value, "USD");\n'
            "}\n"
            "export function bump(b: Box): void {\n"
            "  b.value += 2;\n"
            "  b.value++;\n"
            "}\n"
        ),
    }
    _root, refs = _index_stateful(tmp_path, files)
    getter = f"{PROJECT}.core.Box.value"
    setter = f"{PROJECT}.core.Box.value@5"
    checkout = f"{PROJECT}.consumer.checkout"
    bump = f"{PROJECT}.consumer.bump"
    exact = cs.EdgeResolution.EXACT.value

    assert (f"{PROJECT}.core.Box.run", getter, 6, 25, exact) in refs
    assert (checkout, setter, 4, 2, exact) in refs
    assert (checkout, getter, 4, 12, exact) in refs
    assert (checkout, getter, 5, 21, exact) in refs
    assert (bump, getter, 8, 2, exact) in refs
    assert (bump, setter, 8, 2, exact) in refs
    assert (bump, getter, 9, 2, exact) in refs
    assert (bump, setter, 9, 2, exact) in refs


def test_setter_before_getter_and_write_only_setter_and_nested_lhs_reads(
    tmp_path: Path,
) -> None:
    files = {
        "a.ts": (
            "export class Flipped {\n"
            "  private _n = 0;\n"
            "  set count(v: number) { this._n = v; }\n"
            "  get count(): number { return this._n; }\n"
            "}\n"
            "export class Sink {\n"
            "  set out(v: number) {}\n"
            "}\n"
            "export class Holder {\n"
            "  get inner(): { nested: number } { return { nested: 0 }; }\n"
            "  get idx(): number { return 0; }\n"
            "  work(arr: number[], xs: number[], o: { k: number }) {\n"
            "    const f = new Flipped();\n"
            "    f.count = f.count + 1;\n"
            "    const s = new Sink();\n"
            "    s.out = 1;\n"
            "    for (s.out of xs) {}\n"
            "    [s.out = 0] = xs;\n"
            "    ({ k: s.out } = o);\n"
            "    this.inner.nested = 1;\n"
            "    arr[this.idx] = 2;\n"
            "    let a = 0;\n"
            "    [a = f.count] = xs;\n"
            "    return a;\n"
            "  }\n"
            "}\n"
        ),
    }
    _root, refs = _index_stateful(tmp_path, files)
    work = f"{PROJECT}.a.Holder.work"
    exact = cs.EdgeResolution.EXACT.value
    assert (work, f"{PROJECT}.a.Flipped.count", 14, 4, exact) in refs
    assert (work, f"{PROJECT}.a.Flipped.count@4", 14, 14, exact) in refs
    assert (work, f"{PROJECT}.a.Flipped.count@4", 23, 9, exact) in refs
    sink_out = f"{PROJECT}.a.Sink.out"
    assert (work, sink_out, 16, 4, exact) in refs
    assert (work, sink_out, 17, 9, exact) in refs
    assert (work, sink_out, 18, 5, exact) in refs
    assert (work, sink_out, 19, 10, exact) in refs
    assert (work, f"{PROJECT}.a.Holder.inner", 20, 4, exact) in refs
    assert (work, f"{PROJECT}.a.Holder.idx", 21, 8, exact) in refs


def test_incremental_reingest_preserves_js_ts_setter_references(
    tmp_path: Path,
) -> None:
    from evals.cgr_graph import _StatefulIngestor

    root = tmp_path / PROJECT
    root.mkdir()
    (root / "box.ts").write_text(
        "export class Box {\n"
        "  get value(): number { return 0; }\n"
        "  set value(v: number) {}\n"
        "}\n",
        encoding="utf-8",
    )
    (root / "use.ts").write_text(
        'import { Box } from "./box";\nexport function f(b: Box) { b.value = 1; }\n',
        encoding="utf-8",
    )
    store = _StatefulIngestor()
    parsers, queries = load_parsers()
    GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name=PROJECT,
    ).run(force=True)
    (root / "use.ts").write_text(
        'import { Box } from "./box";\nexport function f(b: Box) { b.value = 2; }\n',
        encoding="utf-8",
    )
    GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name=PROJECT,
    ).reingest(["use.ts"])
    setter_edges = [
        (edge, props)
        for edge, props in store.edge_props.items()
        if str(edge[1]) == f"{PROJECT}.use.f"
        and str(edge[2]) == _REFERENCES
        and str(edge[4]) == f"{PROJECT}.box.Box.value@3"
    ]
    assert len(setter_edges) == 1
    assert setter_edges[0][1].get(cs.KEY_RESOLUTION) == cs.EdgeResolution.EXACT.value


def test_super_accessor_and_ts_assertion_write_targets(tmp_path: Path) -> None:
    files = {
        "super.ts": (
            "function consume(n: number): number { return n; }\n"
            "export class Base {\n"
            "  private _v = 0;\n"
            "  get value(): number { return this._v; }\n"
            "  set value(v: number) { this._v = v; }\n"
            "}\n"
            "export class Sub extends Base {\n"
            "  get value(): number { return super.value + 1; }\n"
            "  set value(v: number) { super.value = v; }\n"
            "  use(): number { return consume(super.value); }\n"
            "  assertWrites(): void {\n"
            "    this.value! = 1;\n"
            "    (this.value as number) = 2;\n"
            "    (<number>this.value) = 3;\n"
            "    (this.value satisfies number) = 4;\n"
            "  }\n"
            "}\n"
        ),
    }
    _root, refs = _index_stateful(tmp_path, files)
    base_get = f"{PROJECT}.super.Base.value"
    base_set = f"{PROJECT}.super.Base.value@5"
    sub_get = f"{PROJECT}.super.Sub.value"
    sub_set = f"{PROJECT}.super.Sub.value@9"
    exact = cs.EdgeResolution.EXACT.value

    assert (sub_get, base_get, 8, 31, exact) in refs
    assert (sub_set, base_set, 9, 25, exact) in refs
    assert (f"{PROJECT}.super.Sub.use", base_get, 10, 33, exact) in refs
    assert sorted(
        (target, line)
        for caller, target, line, _col, _res in refs
        if caller == f"{PROJECT}.super.Sub.assertWrites"
    ) == [(sub_set, 12), (sub_set, 13), (sub_set, 14), (sub_set, 15)]


def test_class_field_initializers_emit_accessor_references_without_duplicates(
    tmp_path: Path,
) -> None:
    files = {
        "fields.ts": (
            "function id(n: number): number { return n; }\n"
            "export class Box {\n"
            "  static get value(): number { return 1; }\n"
            "}\n"
            "export class View {\n"
            "  get own(): number { return 2; }\n"
            "  copy = Box.value;\n"
            "  mine = this.own;\n"
            "  called = id(Box.value);\n"
            "  static shared = Box.value;\n"
            "  read = () => this.own;\n"
            "  static lazy = () => Box.value;\n"
            "}\n"
        ),
    }
    _root, refs = _index_stateful(tmp_path, files)
    box_get = f"{PROJECT}.fields.Box.value"
    own_get = f"{PROJECT}.fields.View.own"
    view_cls = f"{PROJECT}.fields.View"
    exact = cs.EdgeResolution.EXACT.value

    assert sorted(
        (caller, line, res)
        for caller, target, line, _col, res in refs
        if target == box_get
    ) == sorted(
        [
            (view_cls, 7, exact),
            (view_cls, 9, exact),
            (f"{PROJECT}.fields", 10, exact),
            (f"{PROJECT}.fields.View.lazy", 12, exact),
        ]
    )
    assert sorted(
        (caller, line, res)
        for caller, target, line, _col, res in refs
        if target == own_get
    ) == sorted(
        [
            (view_cls, 8, exact),
            (f"{PROJECT}.fields.View.read", 11, exact),
        ]
    )


def test_closures_and_param_shadowing_capture_class_params(tmp_path: Path) -> None:
    files = {
        "closures.ts": (
            "export class Box {\n"
            "  private _v = 1;\n"
            "  get value(): number { return this._v; }\n"
            "  set value(v: number) { this._v = v; }\n"
            "  reboundThis(items: number[]): number[] {\n"
            "    return items.map(function () { return (this as { value: number }).value; });\n"
            "  }\n"
            "}\n"
            "export function useCallback(box: Box, items: number[]): number[] {\n"
            "  return items.map(function () { return box.value; });\n"
            "}\n"
            "export function runArrow(b: Box) {\n"
            "  const read = () => b.value + 1;\n"
            "  const shadowParam = (b: { value: number }) => b.value;\n"
            "  const shadowLocal = () => { const b = { value: 2 }; return b.value; };\n"
            "  return [read, shadowParam, shadowLocal];\n"
            "}\n"
        ),
    }
    _root, refs = _index_stateful(tmp_path, files)
    box_get = f"{PROJECT}.closures.Box.value"
    exact = cs.EdgeResolution.EXACT.value
    assert sorted(
        (caller, line, res)
        for caller, target, line, _col, res in refs
        if target == box_get
    ) == sorted(
        [
            (f"{PROJECT}.closures.useCallback", 10, exact),
            (f"{PROJECT}.closures.runArrow.read", 13, exact),
        ]
    )


def test_receiver_reassignment_and_for_of_and_static_instance_separation(
    tmp_path: Path,
) -> None:
    files = {
        "flow.ts": (
            "export class A {\n"
            "  get value(): number { return 1; }\n"
            "  set value(v: number) {}\n"
            "}\n"
            "export class B {\n"
            "  get value(): number { return 2; }\n"
            "  set value(v: number) {}\n"
            "}\n"
            "declare function unknownBox(): { value: number };\n"
            "export function sequential(flag: boolean): void {\n"
            "  let box: A | B = new A();\n"
            "  box.value = 1;\n"
            "  box = new B();\n"
            "  box.value = 2;\n"
            "  box = unknownBox() as unknown as A | B;\n"
            "  box.value = 3;\n"
            "  for (const item of [new B()]) { void item.value; }\n"
            "}\n"
        ),
        "sides.ts": (
            "export class Base {\n"
            "  static get value(): number { return 1; }\n"
            "  static set value(v: number) {}\n"
            "  get value(): number { return 2; }\n"
            "  set value(v: number) {}\n"
            "}\n"
            "export class Sub extends Base {\n"
            "  static writeStatic(): void { this.value = 1; super.value = 2; }\n"
            "  writeInstance(): void { this.value = 3; super.value = 4; }\n"
            "}\n"
        ),
    }
    _root, refs = _index_stateful(tmp_path, files)
    exact = cs.EdgeResolution.EXACT.value
    a_set = f"{PROJECT}.flow.A.value@3"
    b_get = f"{PROJECT}.flow.B.value"
    b_set = f"{PROJECT}.flow.B.value@7"
    seq = f"{PROJECT}.flow.sequential"
    assert sorted(
        (target, line, res)
        for caller, target, line, _col, res in refs
        if caller == seq and target in (a_set, b_get, b_set)
    ) == sorted([(a_set, 12, exact), (b_set, 14, exact), (b_get, 17, exact)])

    static_set = f"{PROJECT}.sides.Base.value@3"
    inst_set = f"{PROJECT}.sides.Base.value@5"
    assert (f"{PROJECT}.sides.Sub.writeStatic", static_set, 8, 31, exact) in refs
    assert (f"{PROJECT}.sides.Sub.writeInstance", inst_set, 9, 26, exact) in refs


_TS_PAIR_RENAME_SRC = (
    "export class Box {\n"
    "  private _v = 0;\n"
    "  get value(): number { return this._v; }\n"
    "  set value(v: number) { this._v = v; }\n"
    "}\n"
    "export function readValue(b: Box): number { return b.value; }\n"
    "export function writeValue(b: Box, next: number): void { b.value = next; }\n"
    "export function bumpValue(b: Box, delta: number): void { b.value += delta; }\n"
)

_JS_PAIR_RENAME_SRC = (
    "export class Box {\n"
    "  constructor() { this._v = 0; }\n"
    "  get value() { return this._v; }\n"
    "  set value(v) { this._v = v; }\n"
    "}\n"
    "export function readValue() { const b = new Box(); return b.value; }\n"
    "export function writeValue(next) { const b = new Box(); b.value = next; }\n"
    "export function bumpValue(delta) { const b = new Box(); b.value += delta; }\n"
)


@pytest.mark.parametrize(
    ("filename", "source", "target_qn"),
    [
        pytest.param(
            "box.ts", _TS_PAIR_RENAME_SRC, f"{PROJECT}.box.Box.value", id="ts-getter"
        ),
        pytest.param(
            "box.js",
            _JS_PAIR_RENAME_SRC,
            f"{PROJECT}.box.Box.value{cs.DUP_QN_MARKER}4",
            id="js-setter",
        ),
    ],
)
def test_default_rename_of_js_ts_accessor_pair_rewrites_decls_and_read_write_sites(
    tmp_path: Path, filename: str, source: str, target_qn: str
) -> None:
    from codebase_rag.editing.rename import rename
    from evals.cgr_graph import _StatefulIngestor

    root = tmp_path / PROJECT
    root.mkdir(parents=True, exist_ok=True)
    (root / filename).write_text(source, encoding="utf-8")
    store = _StatefulIngestor()
    parsers, queries = load_parsers()
    updater = GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name=PROJECT,
    )
    updater.run(force=True)
    report = rename(
        root, store.fetch_all, PROJECT, target_qn, "amount", reingest=updater.reingest
    )
    assert report.applied, report.message
    assert report.verdict is not None
    assert report.verdict.ok
    assert (root / filename).read_text(encoding="utf-8") == source.replace(
        "value", "amount"
    )


def test_factory_chained_getter_and_static_method_disambiguation(
    tmp_path: Path,
) -> None:
    from codebase_rag.editing.rename import rename
    from evals.cgr_graph import _StatefulIngestor

    source = (
        "export class Box {\n"
        "  private _v = 0;\n"
        "  get value(): number { return this._v; }\n"
        "  set value(v: number) { this._v = v; }\n"
        "}\n"
        "export function makeBox(): Box { return new Box(); }\n"
        "export function consume(n: number): number { return n; }\n"
        "export function useFactory(): number { return consume(makeBox().value); }\n"
    )
    root = tmp_path / PROJECT
    root.mkdir(parents=True, exist_ok=True)
    (root / "factory.ts").write_text(source, encoding="utf-8")
    store = _StatefulIngestor()
    parsers, queries = load_parsers()
    updater = GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name=PROJECT,
    )
    updater.run(force=True)
    getter_qn = f"{PROJECT}.factory.Box.value"
    report = rename(
        root, store.fetch_all, PROJECT, getter_qn, "amount", reingest=updater.reingest
    )
    assert report.applied, report.message
    assert (root / "factory.ts").read_text(encoding="utf-8") == source.replace(
        "value", "amount"
    )

    _root2, refs = _index_stateful(
        tmp_path / "mixed",
        {
            "mixed.ts": (
                "export class Box {\n"
                "  static self() { return this; }\n"
                "  static value() { return 1; }\n"
                "  get value() { return 2; }\n"
                "}\n"
                "export function consume(x: unknown): void { void x; }\n"
                "export function run(b: Box): void {\n"
                "  consume(Box.self().value);\n"
                "  consume(Box.value);\n"
                "  consume(b.value);\n"
                "}\n"
            ),
        },
    )
    static_fn = f"{PROJECT}.mixed.Box.value"
    inst_get = f"{PROJECT}.mixed.Box.value{cs.DUP_QN_MARKER}4"
    exact = cs.EdgeResolution.EXACT.value
    overload = cs.EdgeResolution.OVERLOAD.value
    assert sorted(
        (caller, target, line, res)
        for caller, target, line, _col, res in refs
        if target in (static_fn, inst_get)
    ) == sorted(
        [
            (f"{PROJECT}.mixed.run", static_fn, 8, overload),
            (f"{PROJECT}.mixed.run", inst_get, 8, overload),
            (f"{PROJECT}.mixed.run", static_fn, 9, exact),
            (f"{PROJECT}.mixed.run", inst_get, 10, exact),
        ]
    )


def test_a_loop_over_another_files_method_reads_its_types_in_that_file(
    tmp_path: Path,
) -> None:
    # `Shop.all()` hands back boxes by the name its own file gives the class:
    # the caller's file imports no such name, and the other `Box` is no box of
    # the shop's.
    _root, refs = _index_stateful(
        tmp_path,
        {
            "another.ts": "export class Box { get size() { return 1; } }\n",
            "shapes.ts": "export class Box { get size() { return 2; } }\n",
            "shop.ts": (
                "import { Box } from './shapes';\n"
                "import { Box as Crate } from './shapes';\n"
                "export class Shop {\n"
                "  static all(): Box[] { return []; }\n"
                "  static crates(): Crate[] { return []; }\n"
                "}\n"
            ),
            "use.ts": (
                "import { Shop } from './shop';\n"
                "export function boxes() { for (const b of Shop.all()) { b.size; } }\n"
                "export function crates() { for (const c of Shop.crates()) { c.size; } }\n"
            ),
        },
    )

    assert sorted((caller, target) for caller, target, *_rest in refs) == [
        (f"{PROJECT}.use.boxes", f"{PROJECT}.shapes.Box.size"),
        (f"{PROJECT}.use.crates", f"{PROJECT}.shapes.Box.size"),
    ]
