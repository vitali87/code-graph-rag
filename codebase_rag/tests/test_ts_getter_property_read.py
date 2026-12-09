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


# `this` receiver: the getter is on the SAME class the read sits in.
_THIS_TEMPLATE = """export class T {{
  get thing() {{ return 1; }}
  method() {{ {body} }}
}}
"""

# typed-local receiver: the getter is on the local's class.
_LOCAL_TEMPLATE = """class Box {{ get thing() {{ return 1; }} }}
export class T {{
  method() {{
    const box = new Box();
    {body}
  }}
}}
"""

_POSITIONS = [
    "return {r}.thing + 1;",
    "return {r}.thing ? 1 : 2;",
    "return {r}.thing.entity;",
    "if ({r}.thing) return 1; return 2;",
]


@pytest.mark.parametrize("body", _POSITIONS)
def test_this_getter_read_in_compound_expression_is_referenced(
    tmp_path: Path, body: str
) -> None:
    cap = _run(tmp_path, _THIS_TEMPLATE.format(body=body.format(r="this")))
    assert _edge_to(cap, "thing", _REFERENCES)


@pytest.mark.parametrize("body", _POSITIONS)
def test_typed_local_getter_read_in_compound_expression_is_referenced(
    tmp_path: Path, body: str
) -> None:
    cap = _run(tmp_path, _LOCAL_TEMPLATE.format(body=body.format(r="box")))
    assert _edge_to(cap, "thing", _REFERENCES)


def test_inherited_getter_read_is_referenced(tmp_path: Path) -> None:
    # A getter defined on a base class and read through a subclass instance must
    # link to the base getter (CodeRabbit review of #984).
    src = """class Base { get thing() { return 1; } }
export class Sub extends Base {
  method() { return this.thing ? 1 : 2; }
}
"""
    assert _edge_to(_run(tmp_path, src), "thing", _REFERENCES)


def test_cast_receiver_read_is_referenced(tmp_path: Path) -> None:
    # An `as` cast asserts the receiver's type, so `(box as Base).thing` links to
    # Base's getter through the cast target type (even for an untyped receiver).
    src = """class Base { get thing() { return 1; } }
export class T {
  method(box: unknown) { return (box as Base).thing ? 1 : 0; }
}
"""
    assert _edge_to(_run(tmp_path, src), "thing", _REFERENCES)


def test_non_null_receiver_read_is_referenced(tmp_path: Path) -> None:
    # A non-null-asserted receiver is transparent: `this!.thing` must link.
    src = """class Base { get thing() { return 1; } }
export class T extends Base {
  method() { return this!.thing ? 1 : 0; }
}
"""
    assert _edge_to(_run(tmp_path, src), "thing", _REFERENCES)


def test_static_getter_read_is_referenced(tmp_path: Path) -> None:
    # `static get thing()` carries `static` before `get`; it must still be
    # detected as a getter and referenced through the class name.
    src = """export class Box {
  static get thing() { return 1; }
  static run() { return Box.thing ? 1 : 2; }
}
"""
    assert _edge_to(_run(tmp_path, src), "thing", _REFERENCES)


def test_getter_read_in_inline_arrow_callback_is_referenced(tmp_path: Path) -> None:
    # An arrow callback captures the enclosing `this`, so `this.thing` read
    # inside `a.map(() => ...)` must link (TypeORM reads getters through
    # .map/.find/.forEach constantly). Adversarial review of #984.
    src = """export class T {
  get thing() { return 1; }
  method(a: number[]) { return a.map(() => this.thing + 1); }
}
"""
    assert _edge_to(_run(tmp_path, src), "thing", _REFERENCES)


def test_typed_local_getter_read_in_inline_arrow_is_referenced(tmp_path: Path) -> None:
    src = """class Box { get thing() { return 1; } }
export class T {
  method(a: number[]) {
    const box = new Box();
    return a.map(() => box.thing + 1);
  }
}
"""
    assert _edge_to(_run(tmp_path, src), "thing", _REFERENCES)


def test_augmented_assignment_reads_the_getter(tmp_path: Path) -> None:
    # `this.thing += 1` reads the current value (invokes the getter) before it
    # writes, so it is a genuine read and must link. Adversarial review of #984.
    src = """export class T {
  get thing(): number { return 1; }
  set thing(v: number) {}
  method() { this.thing += 1; }
}
"""
    assert _edge_to(_run(tmp_path, src), "thing", _REFERENCES)


def test_this_in_nested_plain_function_does_not_link(tmp_path: Path) -> None:
    # A nested non-arrow `function` rebinds `this`, so `this.thing` there is NOT
    # the class instance and must not fabricate an edge to the class getter.
    # Adversarial review of #984.
    src = """export class T {
  get thing() { return 1; }
  method() {
    function inner() { return this.thing + 1; }
    return inner;
  }
}
"""
    assert not _edge_to(_run(tmp_path, src), "thing", _REFERENCES)


def test_this_in_object_literal_method_does_not_link(tmp_path: Path) -> None:
    # An object-literal shorthand method rebinds `this` to the object, not the
    # enclosing class, so `this.thing` there must not link. Review of #984.
    src = """export class T {
  get thing() { return 1; }
  method() {
    const o = { foo() { return this.thing + 1; } };
    return o;
  }
}
"""
    assert not _edge_to(_run(tmp_path, src), "thing", _REFERENCES)


@pytest.mark.parametrize(
    "body",
    [
        "this.thing = 1;",
        "[this.thing] = arr;",
        "({ x: this.thing } = o);",
    ],
)
def test_setter_write_target_does_not_link_getter(tmp_path: Path, body: str) -> None:
    # A plain-assignment write target (direct or via destructuring) invokes the
    # SETTER, not the getter, so it must not link. Adversarial review of #984.
    src = f"""export class T {{
  get thing(): number {{ return 1; }}
  set thing(v: number) {{}}
  method(arr: number[], o: any) {{ {body} }}
}}
"""
    assert not _edge_to(_run(tmp_path, src), "thing", _REFERENCES)


def test_plain_field_read_does_not_fabricate_edge(tmp_path: Path) -> None:
    # `field` is a data field, not a getter; reading it must NOT create an edge.
    src = """class Box { field = 1; }
export class T {
  method() {
    const box = new Box();
    return box.field ? box.field.x : 0;
  }
}
"""
    cap = _run(tmp_path, src)
    assert not _edge_to(cap, "field", _REFERENCES)


def test_unrelated_receiver_does_not_revive_getter(tmp_path: Path) -> None:
    # `p.secret` on an untyped parameter must NOT link to a same-named getter on
    # an unrelated class; the receiver type is unknown, so no class owns it
    # (adversarial review of #984 -- the name-global trie must not fire here).
    src = """export class Foo { get secret() { return 1; } }
export function handle(p: any) { return p.secret ? 1 : 2; }
"""
    cap = _run(tmp_path, src)
    assert not _edge_to(cap, "secret", _REFERENCES)
    assert not _edge_to(cap, "secret", _CALLS)


def test_same_named_method_on_other_class_gets_no_spurious_reference(
    tmp_path: Path,
) -> None:
    # A regular method `Other.thing()` shares the name with a getter `Box.thing`;
    # calling `other.thing()` must record only the CALLS edge to Other.thing, not
    # a spurious REFERENCES edge (adversarial review of #984).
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
    # No REFERENCES edge should target a `thing`; only the CALLS edge is correct.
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
    # Augmented assignment and update expression invoke both getter and setter.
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
    # Flipped: setter is at line 3 (plain QN), getter is at line 4 (@4).
    assert (work, f"{PROJECT}.a.Flipped.count", 14, 4, exact) in refs
    assert (work, f"{PROJECT}.a.Flipped.count@4", 14, 14, exact) in refs
    # Destructuring default value reads getter, not setter.
    assert (work, f"{PROJECT}.a.Flipped.count@4", 23, 9, exact) in refs
    # Write-only Sink.out records plain, for-of, array-default, and object-pattern writes.
    sink_out = f"{PROJECT}.a.Sink.out"
    assert (work, sink_out, 16, 4, exact) in refs
    assert (work, sink_out, 17, 9, exact) in refs
    assert (work, sink_out, 18, 5, exact) in refs
    assert (work, sink_out, 19, 10, exact) in refs
    # Nested reads on the LHS of an assignment invoke the getter, not a setter.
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
    updater = GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name=PROJECT,
    )
    updater.run(force=True)
    # Re-ingest only `use.ts` in a fresh updater backed by the same store so
    # `box.ts`'s setter mark must be rehydrated from the stored Method row.
    (root / "use.ts").write_text(
        'import { Box } from "./box";\nexport function f(b: Box) { b.value = 2; }\n',
        encoding="utf-8",
    )
    updater2 = GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name=PROJECT,
    )
    updater2.reingest(["use.ts"])
    setter_edges = [
        (edge, props)
        for edge, props in store.edge_props.items()
        if str(edge[1]) == f"{PROJECT}.use.f"
        and str(edge[2]) == _REFERENCES
        and str(edge[4]) == f"{PROJECT}.box.Box.value@3"
    ]
    assert len(setter_edges) == 1
    assert setter_edges[0][1].get(cs.KEY_RESOLUTION) == cs.EdgeResolution.EXACT.value


def test_function_registry_remove_entry_cleans_property_and_setter_names() -> None:
    from codebase_rag.function_registry import FunctionRegistryTrie
    from codebase_rag.types_defs import NodeType

    registry = FunctionRegistryTrie()
    registry["p.Box.value"] = NodeType.METHOD
    registry.mark_setter("p.Box.value")
    registry["p.Box.value@4"] = NodeType.METHOD
    registry.mark_property("p.Box.value@4")
    assert "value" in registry.property_names()
    assert "value" in registry.setter_names()

    del registry["p.Box.value@4"]
    assert "value" not in registry.property_names()
    assert "value" in registry.setter_names()

    del registry["p.Box.value"]
    assert "value" not in registry.setter_names()


def test_arrow_and_param_shadowing_blocks_false_accessor_edges(
    tmp_path: Path,
) -> None:
    files = {
        "box.ts": (
            "export class Box {\n"
            "  static get stat(): number { return 1; }\n"
            "  get value(): number { return 2; }\n"
            "}\n"
            "export function run(items: unknown[], boxes: Box[]) {\n"
            "  const b = new Box();\n"
            "  const a = items.map((b) => (b as any).value);\n"
            "  const c = items.map(b => b.value);\n"
            "  const d = boxes.map((x: Box) => x.value);\n"
            "  return [a, c, d, b.value];\n"
            "}\n"
            "export function shadowClass(Box: unknown) {\n"
            "  return (Box as any).stat;\n"
            "}\n"
            "export function shadowClassBare(Box: any) {\n"
            "  return Box.stat;\n"
            "}\n"
        ),
    }
    _root, refs = _index_stateful(tmp_path, files)
    run_value_lines = sorted(
        line
        for caller, target, line, _col, _res in refs
        if caller == f"{PROJECT}.box.run" and target == f"{PROJECT}.box.Box.value"
    )
    # Shadowed arrow parameters on lines 7 and 8 must not inherit outer `b: Box`.
    assert run_value_lines == [9, 10]
    # Shadowed parameter named `Box` must not resolve as static `Box.stat`.
    assert all(
        target != f"{PROJECT}.box.Box.stat"
        for caller, target, _line, _col, _res in refs
        if caller in (f"{PROJECT}.box.shadowClass", f"{PROJECT}.box.shadowClassBare")
    )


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
    assert_writes = f"{PROJECT}.super.Sub.assertWrites"
    assert sorted(
        (target, line)
        for caller, target, line, _col, _res in refs
        if caller == assert_writes
    ) == [
        (sub_set, 12),
        (sub_set, 13),
        (sub_set, 14),
        (sub_set, 15),
    ]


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
    view_read = f"{PROJECT}.fields.View.read"
    view_lazy = f"{PROJECT}.fields.View.lazy"
    mod = f"{PROJECT}.fields"
    exact = cs.EdgeResolution.EXACT.value

    box_refs = [
        (caller, line, res)
        for caller, target, line, _col, res in refs
        if target == box_get
    ]
    assert sorted(box_refs) == sorted(
        [
            (view_cls, 7, exact),
            (view_cls, 9, exact),
            (mod, 10, exact),
            (view_lazy, 12, exact),
        ]
    )
    own_refs = [
        (caller, line, res)
        for caller, target, line, _col, res in refs
        if target == own_get
    ]
    assert sorted(own_refs) == sorted(
        [
            (view_cls, 8, exact),
            (view_read, 11, exact),
        ]
    )


def test_nameless_callbacks_and_named_arrows_capture_class_params_with_shadowing(
    tmp_path: Path,
) -> None:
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
    use_cb = f"{PROJECT}.closures.useCallback"
    run_read = f"{PROJECT}.closures.runArrow.read"
    exact = cs.EdgeResolution.EXACT.value

    got = sorted(
        (caller, line, res)
        for caller, target, line, _col, res in refs
        if target == box_get
    )
    assert got == sorted(
        [
            (use_cb, 10, exact),
            (run_read, 13, exact),
        ]
    )

    # Also verify default rename (without allow_heuristic) rewrites both sites cleanly.
    rename_files = {
        "box.ts": (
            "export class Box {\n"
            "  private _v = 1;\n"
            "  get value(): number { return this._v; }\n"
            "}\n"
            "export function useCallback(box: Box, items: number[]): number[] {\n"
            "  return items.map(function () { return box.value; });\n"
            "}\n"
            "export function runArrow(b: Box) {\n"
            "  const read = () => b.value + 1;\n"
            "  return read;\n"
            "}\n"
        ),
    }
    from codebase_rag.editing.rename import rename as rename_symbol
    from evals.cgr_graph import _StatefulIngestor

    sub = tmp_path / "rename_sub"
    sub.mkdir()
    for rel, content in rename_files.items():
        (sub / rel).write_text(content, encoding="utf-8")
    store = _StatefulIngestor()
    parsers, queries = load_parsers()
    updater = GraphUpdater(
        ingestor=store,
        repo_path=sub,
        parsers=parsers,
        queries=queries,
        project_name=PROJECT,
    )
    updater.run(force=True)
    report = rename_symbol(
        sub,
        store.fetch_all,
        PROJECT,
        f"{PROJECT}.box.Box.value",
        "amount",
        reingest=updater.reingest,
    )
    assert report.applied, report.message
    updated = (sub / "box.ts").read_text(encoding="utf-8")
    assert "return items.map(function () { return box.amount; });" in updated
    assert "const read = () => b.amount + 1;" in updated


def test_hidden_constructor_does_not_link_and_new_beats_interface_annotation(
    tmp_path: Path,
) -> None:
    files = {
        "ctors.ts": (
            "export interface Shape { readonly value: number; }\n"
            "export class Box implements Shape {\n"
            "  get value(): number { return 1; }\n"
            "}\n"
            "export function hiddenCtor(Box: new () => { value: number }): number {\n"
            "  const b = new Box();\n"
            "  return b.value + 1;\n"
            "}\n"
            "export function interfaceAnnotated(): number {\n"
            "  const b: Shape = new Box();\n"
            "  return b.value + 1;\n"
            "}\n"
        ),
    }
    _root, refs = _index_stateful(tmp_path, files)
    box_get = f"{PROJECT}.ctors.Box.value"
    iface_fn = f"{PROJECT}.ctors.interfaceAnnotated"
    exact = cs.EdgeResolution.EXACT.value

    got = [
        (caller, line, res)
        for caller, target, line, _col, res in refs
        if target == box_get
    ]
    assert got == [(iface_fn, 11, exact)]


def test_module_class_expression_and_for_loop_and_destructuring_and_type_params(
    tmp_path: Path,
) -> None:
    files = {
        "expr.ts": (
            "const Box = class {\n"
            "  get value(): number { return 1; }\n"
            "  set value(v: number) {}\n"
            "};\n"
            "const b = new Box();\n"
            "export function readModuleClassExpr(): number {\n"
            "  return b.value + 1;\n"
            "}\n"
            "export function loopShadows(ctors: Array<new () => { value: number }>) {\n"
            "  for (const Box of ctors) {\n"
            "    const x = new Box();\n"
            "    void (x.value + 1);\n"
            "  }\n"
            "  for (let Box = ctors[0]; Box; Box = ctors[1]) {\n"
            "    const y = new Box();\n"
            "    void (y.value + 1);\n"
            "  }\n"
            "}\n"
            "export function typeParamShadow<Box extends { value: number }>(input: Box) {\n"
            "  const x: Box = input;\n"
            "  const y = input;\n"
            "  x.value = 1;\n"
            "  y.value = 2;\n"
            "  (input as Box).value = 3;\n"
            "}\n"
            "export function destructuredBindings(box: { item: { value: number } }) {\n"
            "  const { part } = new Box() as unknown as { part: { value: number } };\n"
            "  part.value = 1;\n"
            "  const { item }: Box = box as unknown as Box;\n"
            "  item.value = 2;\n"
            "}\n"
        ),
    }
    _root, refs = _index_stateful(tmp_path, files)
    box_get = f"{PROJECT}.expr.Box.value"
    box_set = f"{PROJECT}.expr.Box.value@3"
    exact = cs.EdgeResolution.EXACT.value

    got = [
        (caller, target, line, res)
        for caller, target, line, _col, res in refs
        if target in (box_get, box_set)
    ]
    assert got == [(f"{PROJECT}.expr.readModuleClassExpr", box_get, 7, exact)]


def test_receiver_reassignment_tracks_reaching_class_and_invalidates_uncertain(
    tmp_path: Path,
) -> None:
    files = {
        "reassign.ts": (
            "export class A {\n"
            "  private _v = 0;\n"
            "  get value(): number { return this._v; }\n"
            "  set value(v: number) { this._v = v; }\n"
            "}\n"
            "export class B {\n"
            "  private _v = 0;\n"
            "  get value(): number { return this._v; }\n"
            "  set value(v: number) { this._v = v; }\n"
            "}\n"
            "declare function unknownBox(): { value: number };\n"
            "export function sequential(flag: boolean): void {\n"
            "  let box: A | B = new A();\n"
            "  box.value = 1;\n"
            "  box = new B();\n"
            "  box.value = 2;\n"
            "  box = unknownBox() as unknown as A | B;\n"
            "  box.value = 3;\n"
            "  let cond: A | B = new A();\n"
            "  if (flag) {\n"
            "    cond = new B();\n"
            "    cond.value = 4;\n"
            "  }\n"
            "  cond.value = 5;\n"
            "  let deferred: A | B;\n"
            "  if (flag) {\n"
            "    deferred = new B();\n"
            "  }\n"
            "  deferred!.value = 6;\n"
            "}\n"
        ),
    }
    _root, refs = _index_stateful(tmp_path, files)
    a_set = f"{PROJECT}.reassign.A.value@4"
    b_set = f"{PROJECT}.reassign.B.value@9"
    seq = f"{PROJECT}.reassign.sequential"
    exact = cs.EdgeResolution.EXACT.value

    got = sorted(
        (target, line, res)
        for caller, target, line, _col, res in refs
        if caller == seq and target in (a_set, b_set)
    )
    assert got == [
        (a_set, 14, exact),
        (b_set, 16, exact),
        (b_set, 22, exact),
    ]


def test_for_of_inferred_receiver_and_multi_declarator_shadowing(
    tmp_path: Path,
) -> None:
    files = {
        "loop_decl.ts": (
            "function consume(n: number): number { return n; }\n"
            "export class A {\n"
            "  get value(): number { return 1; }\n"
            "}\n"
            "export class B {\n"
            "  get value(): number { return 2; }\n"
            "}\n"
            "function getBoxes(): B[] { return [new B()]; }\n"
            "export function forOfLiteral(): void {\n"
            "  for (const b of [new B()]) {\n"
            "    consume(b.value);\n"
            "  }\n"
            "}\n"
            "export function forOfTypedCall(): void {\n"
            "  for (const b of getBoxes()) {\n"
            "    consume(b.value);\n"
            "  }\n"
            "}\n"
            "export function forOfLiteralShadowsOuter(b: A): void {\n"
            "  for (const b of [new B()]) {\n"
            "    consume(b.value);\n"
            "  }\n"
            "}\n"
            "export function multiDeclShadow(b: A): number {\n"
            "  {\n"
            "    const b = new B(), result = b.value;\n"
            "    return result;\n"
            "  }\n"
            "}\n"
        ),
    }
    _root, refs = _index_stateful(tmp_path, files)
    a_get = f"{PROJECT}.loop_decl.A.value"
    b_get = f"{PROJECT}.loop_decl.B.value"
    exact = cs.EdgeResolution.EXACT.value

    got = sorted(
        (caller, target, line, res)
        for caller, target, line, _col, res in refs
        if target in (a_get, b_get)
    )
    assert got == sorted(
        [
            (f"{PROJECT}.loop_decl.forOfLiteral", b_get, 11, exact),
            (f"{PROJECT}.loop_decl.forOfTypedCall", b_get, 16, exact),
            (f"{PROJECT}.loop_decl.forOfLiteralShadowsOuter", b_get, 21, exact),
            (f"{PROJECT}.loop_decl.multiDeclShadow", b_get, 26, exact),
        ]
    )


def test_for_in_var_hoisting_static_vs_instance_and_local_type_alias(
    tmp_path: Path,
) -> None:
    files = {
        "sides.ts": (
            "function consume(n: number): number { return n; }\n"
            "export class Base {\n"
            "  static get value(): number { return 1; }\n"
            "  static set value(v: number) {}\n"
            "  get value(): number { return 2; }\n"
            "  set value(v: number) {}\n"
            "  get length(): number { return 42; }\n"
            "}\n"
            "export class Sub extends Base {\n"
            "  static writeStatic(): void {\n"
            "    this.value = 1;\n"
            "    super.value = 2;\n"
            "  }\n"
            "  writeInstance(): void {\n"
            "    this.value = 3;\n"
            "    super.value = 4;\n"
            "  }\n"
            "}\n"
            "export function useBothSides(box: Base): void {\n"
            "  Base.value = 10;\n"
            "  box.value = 20;\n"
            "}\n"
            "export function forInKeyDoesNotLink(): void {\n"
            "  for (const key in [new Base()]) {\n"
            "    consume(key.length);\n"
            "  }\n"
            "}\n"
            "export function varInNestedBlock(): number {\n"
            "  {\n"
            "    var b = new Base();\n"
            "  }\n"
            "  return b.value + 1;\n"
            "}\n"
            "export function localTypeAliasShadowsClass(): void {\n"
            "  type Base = { value: number };\n"
            "  const x: Base = { value: 0 };\n"
            "  x.value = 1;\n"
            "}\n"
        ),
    }
    _root, refs = _index_stateful(tmp_path, files)
    base_static_set = f"{PROJECT}.sides.Base.value@4"
    base_inst_get = f"{PROJECT}.sides.Base.value@5"
    base_inst_set = f"{PROJECT}.sides.Base.value@6"
    base_len = f"{PROJECT}.sides.Base.length"
    exact = cs.EdgeResolution.EXACT.value

    assert not any(target == base_len for _c, target, _l, _col, _r in refs)
    got = sorted(
        (caller, target, line, res)
        for caller, target, line, _col, res in refs
        if target in (base_static_set, base_inst_get, base_inst_set)
    )
    assert got == sorted(
        [
            (f"{PROJECT}.sides.Sub.writeStatic", base_static_set, 11, exact),
            (f"{PROJECT}.sides.Sub.writeStatic", base_static_set, 12, exact),
            (f"{PROJECT}.sides.Sub.writeInstance", base_inst_set, 15, exact),
            (f"{PROJECT}.sides.Sub.writeInstance", base_inst_set, 16, exact),
            (f"{PROJECT}.sides.useBothSides", base_static_set, 20, exact),
            (f"{PROJECT}.sides.useBothSides", base_inst_set, 21, exact),
            (f"{PROJECT}.sides.varInNestedBlock", base_inst_get, 32, exact),
        ]
    )


def test_reassignment_in_for_of_iife_callback_initializer_comma_and_captured_alias(
    tmp_path: Path,
) -> None:
    files = {
        "flow.ts": (
            "declare function invoke(cb: () => void): void;\n"
            "declare function noop(): void;\n"
            "export class A {\n"
            "  get value(): number { return 1; }\n"
            "  set value(v: number) {}\n"
            "}\n"
            "export class B {\n"
            "  get value(): number { return 2; }\n"
            "  set value(v: number) {}\n"
            "}\n"
            "export function loopAndCallbacks(flag: boolean): void {\n"
            "  let a1: A | B = new A();\n"
            "  for (a1 of [new B()]) {}\n"
            "  a1.value = 1;\n"
            "  let a2: A | B = new A();\n"
            "  for (const a2 of [new B()]) {}\n"
            "  a2.value = 2;\n"
            "  let a3: A | B = new A();\n"
            "  (() => { a3 = new B(); })();\n"
            "  a3.value = 3;\n"
            "  let a4: A | B = new A();\n"
            "  invoke(() => { a4 = new B(); });\n"
            "  a4.value = 4;\n"
            "  let a5: A | B = new A();\n"
            "  const unused = () => { a5 = new B(); };\n"
            "  void unused;\n"
            "  a5.value = 5;\n"
            "  let a6: A | B = new A();\n"
            "  const changed = (a6 = new B());\n"
            "  void changed;\n"
            "  a6.value = 6;\n"
            "  let a7: A | B = new A();\n"
            "  (a7 = new B(), a7.value = 7);\n"
            "  let a8: A | B = new A();\n"
            "  (flag && (a8 = new B()), a8.value = 8);\n"
            "  let a9: A | B = new A();\n"
            "  (noop(), a9.value = 9);\n"
            "}\n"
            "export function capturedAliasAfterReassign(): () => void {\n"
            "  let box: A | B = new A();\n"
            "  box = new B();\n"
            "  const saved = box;\n"
            "  const write = () => { saved.value = 1; };\n"
            "  return write;\n"
            "}\n"
            "export function capturedAliasBeforeReassign(): () => void {\n"
            "  let box: A | B = new A();\n"
            "  const saved = box;\n"
            "  box = new B();\n"
            "  const write = () => { saved.value = 1; };\n"
            "  return write;\n"
            "}\n"
        ),
    }
    _root, refs = _index_stateful(tmp_path, files)
    a_set = f"{PROJECT}.flow.A.value@5"
    b_set = f"{PROJECT}.flow.B.value@9"
    exact = cs.EdgeResolution.EXACT.value

    got = sorted(
        (caller, target, line, res)
        for caller, target, line, _col, res in refs
        if target in (a_set, b_set)
    )
    assert got == sorted(
        [
            (f"{PROJECT}.flow.loopAndCallbacks", a_set, 17, exact),
            (f"{PROJECT}.flow.loopAndCallbacks", a_set, 27, exact),
            (f"{PROJECT}.flow.loopAndCallbacks", b_set, 31, exact),
            (f"{PROJECT}.flow.loopAndCallbacks", b_set, 33, exact),
            (f"{PROJECT}.flow.loopAndCallbacks", a_set, 37, exact),
            (f"{PROJECT}.flow.capturedAliasAfterReassign.write", b_set, 43, exact),
            (f"{PROJECT}.flow.capturedAliasBeforeReassign.write", a_set, 50, exact),
        ]
    )


def test_deep_member_chain_does_not_hit_recursion_limit(tmp_path: Path) -> None:
    chain = "a" + ".p" * 1500
    files = {
        "deep.ts": (
            "export class Box { get value(): number { return 1; } }\n"
            f"export function deep(a: any, b: Box): number {{ void ({chain}); return b.value; }}\n"
        ),
    }
    _root, refs = _index_stateful(tmp_path, files)
    assert any(
        caller == f"{PROJECT}.deep.deep" and target == f"{PROJECT}.deep.Box.value"
        for caller, target, _line, _col, _res in refs
    )


def test_override_method_late_capture_nested_assign_for_inits_and_var_for_of(
    tmp_path: Path,
) -> None:
    files = {
        "edge_cases.ts": (
            "function consume(n: number): number { return n; }\n"
            "export class A {\n"
            "  get value(): number { return 1; }\n"
            "  set value(v: number) {}\n"
            "}\n"
            "export class B {\n"
            "  get value(): number { return 2; }\n"
            "  set value(v: number) {}\n"
            "  get length(): number { return 42; }\n"
            "}\n"
            "export class SubMethod extends A {\n"
            "  value(): number { return 3; }\n"
            "}\n"
            "export function readOverridingMethod(sub: SubMethod): unknown {\n"
            "  return sub.value;\n"
            "}\n"
            "export function captureLaterDecl(): () => number {\n"
            "  const read = () => b.value;\n"
            "  const b = new B();\n"
            "  return read;\n"
            "}\n"
            "export function nestedBlockAssign(): number {\n"
            "  {\n"
            "    let b: A | B = new A();\n"
            "    {\n"
            "      b = new B();\n"
            "    }\n"
            "    return b.value;\n"
            "  }\n"
            "}\n"
            "export function sharedForOfVarName(words: string[]): void {\n"
            "  for (const item of words) {\n"
            "    consume(item.length);\n"
            "  }\n"
            "  for (const item of [new B()]) {\n"
            "    consume(item.length);\n"
            "  }\n"
            "}\n"
            "export function classicForInitOrder(): number {\n"
            "  var box: A | B = new A();\n"
            "  for (var saved = box.value, box = new B(); false; ) {}\n"
            "  return saved;\n"
            "}\n"
            "export function varForOfExit(unknownItems: unknown[]): number {\n"
            "  var box: A | B = new A();\n"
            "  for (var box of [new B()]) {}\n"
            "  box.value = 1;\n"
            "  var uncertain: A | B = new A();\n"
            "  for (var uncertain of unknownItems) {}\n"
            "  (uncertain as any).value = 2;\n"
            "  for (var item of [new B()]) {}\n"
            "  return item.value + 1;\n"
            "}\n"
        ),
    }
    _root, refs = _index_stateful(tmp_path, files)
    a_get = f"{PROJECT}.edge_cases.A.value"
    a_set = f"{PROJECT}.edge_cases.A.value@4"
    b_get = f"{PROJECT}.edge_cases.B.value"
    b_set = f"{PROJECT}.edge_cases.B.value@8"
    b_len = f"{PROJECT}.edge_cases.B.length"
    exact = cs.EdgeResolution.EXACT.value

    got = sorted(
        (caller, target, line, res)
        for caller, target, line, _col, res in refs
        if target in (a_get, a_set, b_get, b_set, b_len)
    )
    assert got == sorted(
        [
            (f"{PROJECT}.edge_cases.captureLaterDecl.read", b_get, 18, exact),
            (f"{PROJECT}.edge_cases.nestedBlockAssign", b_get, 28, exact),
            (f"{PROJECT}.edge_cases.sharedForOfVarName", b_len, 36, exact),
            (f"{PROJECT}.edge_cases.classicForInitOrder", a_get, 41, exact),
            (f"{PROJECT}.edge_cases.varForOfExit", b_set, 47, exact),
            (f"{PROJECT}.edge_cases.varForOfExit", b_get, 52, exact),
        ]
    )


def test_for_of_call_iterable_respects_shadowing_bindings(tmp_path: Path) -> None:
    files = {
        "param_shadow.ts": (
            "export class A {\n"
            "  get value(): number { return 1; }\n"
            "}\n"
            "export class B {\n"
            "  get value(): number { return 2; }\n"
            "}\n"
            "export class Factory {\n"
            "  static getBoxes(): B[] { return [new B()]; }\n"
            "}\n"
            "export function getBoxes(): B[] {\n"
            "  return [new B()];\n"
            "}\n"
            "export function paramShadowsFn(\n"
            "  b: A,\n"
            "  getBoxes: () => { value: number }[],\n"
            "): void {\n"
            "  for (const b of getBoxes()) {\n"
            "    void b.value;\n"
            "  }\n"
            "}\n"
            "export function localVarShadowsFn(\n"
            "  provider: () => { value: number }[],\n"
            "): void {\n"
            "  const getBoxes = provider;\n"
            "  for (const b of getBoxes()) {\n"
            "    void b.value;\n"
            "  }\n"
            "}\n"
            "export function outerParamShadowsFn(\n"
            "  getBoxes: () => { value: number }[],\n"
            "): () => void {\n"
            "  return () => {\n"
            "    for (const b of getBoxes()) {\n"
            "      void b.value;\n"
            "    }\n"
            "  };\n"
            "}\n"
            "export function paramShadowsFactory(\n"
            "  Factory: { getBoxes(): { value: number }[] },\n"
            "): void {\n"
            "  for (const b of Factory.getBoxes()) {\n"
            "    void b.value;\n"
            "  }\n"
            "}\n"
            "export function localFnShadowsModule(): void {\n"
            "  function getBoxes(): { value: number }[] {\n"
            "    return [{ value: 1 }];\n"
            "  }\n"
            "  for (const b of getBoxes()) {\n"
            "    void b.value;\n"
            "  }\n"
            "}\n"
            "export function unshadowedStillResolves(): number {\n"
            "  let total = 0;\n"
            "  for (const b of getBoxes()) {\n"
            "    total += b.value;\n"
            "  }\n"
            "  return total;\n"
            "}\n"
        ),
        "sibling_local.ts": (
            "export class B {\n"
            "  get value(): number { return 2; }\n"
            "}\n"
            "export function other(): void {\n"
            "  const onlyLocal = (): B[] => [new B()];\n"
            "  void onlyLocal;\n"
            "}\n"
            "export function unrelated(\n"
            "  onlyLocal: () => { value: number }[],\n"
            "): void {\n"
            "  for (const b of onlyLocal()) {\n"
            "    void b.value;\n"
            "  }\n"
            "}\n"
            "export function localFnResolves(): number {\n"
            "  function getBoxes(): B[] {\n"
            "    return [new B()];\n"
            "  }\n"
            "  let total = 0;\n"
            "  for (const b of getBoxes()) {\n"
            "    total += b.value;\n"
            "  }\n"
            "  return total;\n"
            "}\n"
            "export function localConstArrowResolves(): number {\n"
            "  const getBoxes = (): B[] => [new B()];\n"
            "  let total = 0;\n"
            "  for (const b of getBoxes()) {\n"
            "    total += b.value;\n"
            "  }\n"
            "  return total;\n"
            "}\n"
            "export function localReadonlyArrowResolves(): number {\n"
            "  const getBoxes = (): readonly B[] => [new B()];\n"
            "  let total = 0;\n"
            "  for (const b of getBoxes()) {\n"
            "    total += b.value;\n"
            "  }\n"
            "  return total;\n"
            "}\n"
            "export function localFnShadowsModule(): void {\n"
            "  function getBoxes(): { value: number }[] {\n"
            "    return [{ value: 1 }];\n"
            "  }\n"
            "  for (const b of getBoxes()) {\n"
            "    void b.value;\n"
            "  }\n"
            "}\n"
        ),
        "generic_factory.ts": (
            "export class T {\n"
            "  get value(): number { return 1; }\n"
            "}\n"
            "export class Factory {\n"
            "  static items<T>(x: T): T[] { return [x]; }\n"
            "}\n"
            "export function runGeneric(): void {\n"
            "  function items<T>(x: T): T[] {\n"
            "    return [x];\n"
            "  }\n"
            "  for (const b of items({ value: 2 })) {\n"
            "    void b.value;\n"
            "  }\n"
            "  for (const b of Factory.items({ value: 3 })) {\n"
            "    void b.value;\n"
            "  }\n"
            "}\n"
            "export function runLocalTypeShadow(): void {\n"
            "  type T = { value: number };\n"
            "  function items(): Array<T> {\n"
            "    return [{ value: 4 }];\n"
            "  }\n"
            "  for (const b of items()) {\n"
            "    void b.value;\n"
            "  }\n"
            "}\n"
            "export function runFactoryParamShadowsCtor(): void {\n"
            "  const items = (\n"
            "    T: new () => { value: number },\n"
            "  ): readonly { value: number }[] => [new T()];\n"
            "  for (const b of items(class { value = 2; })) {\n"
            "    void b.value;\n"
            "  }\n"
            "  function blockItems(\n"
            "    T: new () => { value: number },\n"
            "  ): readonly { value: number }[] {\n"
            "    return [new T()];\n"
            "  }\n"
            "  for (const b of blockItems(class { value = 3; })) {\n"
            "    void b.value;\n"
            "  }\n"
            "}\n"
        ),
    }
    _root, refs = _index_stateful(tmp_path, files)
    a_get = f"{PROJECT}.param_shadow.A.value"
    b_get = f"{PROJECT}.param_shadow.B.value"
    sib_b_get = f"{PROJECT}.sibling_local.B.value"
    gen_t_get = f"{PROJECT}.generic_factory.T.value"
    exact = cs.EdgeResolution.EXACT.value

    got = sorted(
        (caller, target, line, res)
        for caller, target, line, _col, res in refs
        if target in (a_get, b_get, sib_b_get, gen_t_get)
    )
    assert got == sorted(
        [
            (f"{PROJECT}.param_shadow.unshadowedStillResolves", b_get, 56, exact),
            (f"{PROJECT}.sibling_local.localFnResolves", sib_b_get, 21, exact),
            (f"{PROJECT}.sibling_local.localConstArrowResolves", sib_b_get, 29, exact),
            (
                f"{PROJECT}.sibling_local.localReadonlyArrowResolves",
                sib_b_get,
                37,
                exact,
            ),
        ]
    ), got


_TS_PAIR_RENAME_SRC = (
    "export class Box {\n"
    "  private _v = 0;\n"
    "  get value(): number { return this._v; }\n"
    "  set value(v: number) { this._v = v; }\n"
    "}\n"
    "export function readValue(b: Box): number {\n"
    "  return b.value;\n"
    "}\n"
    "export function writeValue(b: Box, next: number): void {\n"
    "  b.value = next;\n"
    "}\n"
    "export function bumpValue(b: Box, delta: number): void {\n"
    "  b.value += delta;\n"
    "}\n"
)

_JS_PAIR_RENAME_SRC = (
    "export class Box {\n"
    "  constructor() { this._v = 0; }\n"
    "  get value() { return this._v; }\n"
    "  set value(v) { this._v = v; }\n"
    "}\n"
    "export function readValue() {\n"
    "  const b = new Box();\n"
    "  return b.value;\n"
    "}\n"
    "export function writeValue(next) {\n"
    "  const b = new Box();\n"
    "  b.value = next;\n"
    "}\n"
    "export function bumpValue(delta) {\n"
    "  const b = new Box();\n"
    "  b.value += delta;\n"
    "}\n"
)


@pytest.mark.parametrize(
    ("filename", "source", "target_qn"),
    [
        pytest.param(
            "box.ts", _TS_PAIR_RENAME_SRC, f"{PROJECT}.box.Box.value", id="ts-getter"
        ),
        pytest.param(
            "box.ts",
            _TS_PAIR_RENAME_SRC,
            f"{PROJECT}.box.Box.value{cs.DUP_QN_MARKER}4",
            id="ts-setter",
        ),
        pytest.param(
            "box.js", _JS_PAIR_RENAME_SRC, f"{PROJECT}.box.Box.value", id="js-getter"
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
        root,
        store.fetch_all,
        PROJECT,
        target_qn,
        "amount",
        reingest=updater.reingest,
    )
    assert report.applied, report.message
    assert report.verdict is not None
    assert report.verdict.ok
    assert (root / filename).read_text(encoding="utf-8") == source.replace(
        "value", "amount"
    )


def test_factory_chained_getter_argument_keeps_exact_getter_ref_and_renames(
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
        "export function useFactory(): number {\n"
        "  return consume(makeBox().value);\n"
        "}\n"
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
    setter_qn = f"{PROJECT}.factory.Box.value{cs.DUP_QN_MARKER}4"
    refs = [
        (
            str(edge[1]),
            str(edge[4]),
            props.get(cs.KEY_LINE),
            str(props.get(cs.KEY_RESOLUTION)),
        )
        for edge, props in store.edge_props.items()
        if str(edge[2]) == _REFERENCES and str(edge[4]) in (getter_qn, setter_qn)
    ]
    assert refs == [
        (
            f"{PROJECT}.factory.useFactory",
            getter_qn,
            9,
            cs.EdgeResolution.EXACT.value,
        )
    ], refs

    report = rename(
        root,
        store.fetch_all,
        PROJECT,
        getter_qn,
        "amount",
        reingest=updater.reingest,
    )
    assert report.applied, report.message
    assert report.verdict is not None
    assert report.verdict.ok
    assert (root / "factory.ts").read_text(encoding="utf-8") == source.replace(
        "value", "amount"
    )


def test_branch_condition_and_short_circuit_reassignment_updates_branch_receiver(
    tmp_path: Path,
) -> None:
    files = {
        "branch_cond.ts": (
            "export class A {\n"
            "  get value(): number { return 1; }\n"
            "}\n"
            "export class B {\n"
            "  get value(): number { return 2; }\n"
            "}\n"
            "export function ifCond(flag: boolean): void {\n"
            "  let box: A | B = new A();\n"
            "  if ((box = new B())) {\n"
            "    void box.value;\n"
            "  } else {\n"
            "    void box.value;\n"
            "  }\n"
            "  let box2: A | B = new A();\n"
            "  if ((box2 = new B())) {\n"
            "    box2 = new A();\n"
            "    void box2.value;\n"
            "  } else {\n"
            "    void box2.value;\n"
            "  }\n"
            "  let box3: A | B = new A();\n"
            "  if (flag && (box3 = new B())) {\n"
            "    void box3.value;\n"
            "  }\n"
            "}\n"
            "export function shortCircuitAndTernary(): void {\n"
            "  let box: A | B = new A();\n"
            "  void ((box = new B()) && box.value);\n"
            "  let box2: A | B = new A();\n"
            "  void ((box2 = new B()) ? box2.value : box2.value);\n"
            "  let box3: A | B = new A();\n"
            "  switch ((box3 = new B())) {\n"
            "    default:\n"
            "      void box3.value;\n"
            "  }\n"
            "}\n"
        ),
    }
    _root, refs = _index_stateful(tmp_path, files)
    a_get = f"{PROJECT}.branch_cond.A.value"
    b_get = f"{PROJECT}.branch_cond.B.value"
    exact = cs.EdgeResolution.EXACT.value
    got = sorted(
        (caller, target, line, res)
        for caller, target, line, _col, res in refs
        if target in (a_get, b_get)
    )
    assert got == sorted(
        [
            (f"{PROJECT}.branch_cond.ifCond", b_get, 10, exact),
            (f"{PROJECT}.branch_cond.ifCond", b_get, 12, exact),
            (f"{PROJECT}.branch_cond.ifCond", a_get, 17, exact),
            (f"{PROJECT}.branch_cond.ifCond", b_get, 19, exact),
            (f"{PROJECT}.branch_cond.shortCircuitAndTernary", b_get, 28, exact),
            (f"{PROJECT}.branch_cond.shortCircuitAndTernary", b_get, 30, exact),
            (f"{PROJECT}.branch_cond.shortCircuitAndTernary", b_get, 30, exact),
            (f"{PROJECT}.branch_cond.shortCircuitAndTernary", b_get, 34, exact),
        ]
    ), got


def test_static_method_not_replaced_by_same_name_instance_getter_in_callback_arg(
    tmp_path: Path,
) -> None:
    files = {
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
    }
    _root, refs = _index_stateful(tmp_path, files)
    static_fn = f"{PROJECT}.mixed.Box.value"
    inst_get = f"{PROJECT}.mixed.Box.value{cs.DUP_QN_MARKER}4"
    exact = cs.EdgeResolution.EXACT.value
    overload = cs.EdgeResolution.OVERLOAD.value

    got = sorted(
        (caller, target, line, res)
        for caller, target, line, _col, res in refs
        if target in (static_fn, inst_get)
    )
    assert got == sorted(
        [
            (f"{PROJECT}.mixed.run", static_fn, 8, overload),
            (f"{PROJECT}.mixed.run", inst_get, 8, overload),
            (f"{PROJECT}.mixed.run", static_fn, 9, exact),
            (f"{PROJECT}.mixed.run", inst_get, 10, exact),
        ]
    ), got
