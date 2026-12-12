# A locally-known function invoked as `fn.call(this, ...)` or `fn.apply(this,
# ...)` in statement position must record a CALLS edge to `fn`; the receiver is
# a plain identifier resolving to a function, so `.call` is unambiguously
# Function.prototype.call. Value positions (`return fn.call(...)`, `x =
# fn.call(...)`) already link via the bound-callable peel, which is why only
# statement-position invocations report their targets dead. Found dogfooding
# fastify (`multipleBindings.call(this, ...)` in lib/server.js, the
# plugin-utils trio, `_addHook.call(this, ...)`). Issue #988.
from __future__ import annotations

from pathlib import Path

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


def _run(tmp_path: Path, src: str, filename: str = "a.js") -> _Capture:
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / filename).write_text(src)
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


def _edges_to_leaf(cap: _Capture, leaf: str) -> set[tuple[str, str]]:
    return {
        (str(frm), rel)
        for frm, rel, to in cap.rels
        if str(to).rsplit(cs.SEPARATOR_DOT, 1)[-1] == leaf
        and rel != str(cs.RelationshipType.DEFINES)
    }


def _self_loops(cap: _Capture) -> set[str]:
    return {
        str(frm)
        for frm, rel, to in cap.rels
        if str(frm) == str(to) and rel == str(cs.RelationshipType.CALLS)
    }


def test_statement_call_apply_and_receiver_forms_link(tmp_path: Path) -> None:
    js_src = """'use strict'
function helper (x) { return x + 1 }
function useCall () { helper.call(this, 1); return 2 }
function useApply () { helper.apply(this, [1]); return 2 }
function useNested (opts, cb) {
  opts.cb = (err, addr) => { helper.call(this, err, () => { cb(null, addr) }) }
}
function useLocal () {
  const localArrow = () => 1
  const localGen = function* () { yield 1 }
  localArrow.call(this)
  localGen.call(this)
  return 2
}
module.exports = { useCall, useApply, useNested, useLocal }
"""
    cap = _run(tmp_path / "js", js_src)
    helper_edges = _edges_to_leaf(cap, "helper")
    assert any(f.endswith(".useCall") for f, _ in helper_edges)
    assert any(f.endswith(".useApply") for f, _ in helper_edges)
    assert any(f.endswith(".useLocal") for f, _ in _edges_to_leaf(cap, "localArrow"))
    assert any(f.endswith(".useLocal") for f, _ in _edges_to_leaf(cap, "localGen"))

    ts_src = """export const helper = (x: number): number => x + 1
export function main (): number {
  helper.call(this, 1)
  ;(helper as any).call(this, 2)
  return 2
}
"""
    (tmp_path / "ts").mkdir()
    ts_cap = _run(tmp_path / "ts", ts_src, filename="a.ts")
    assert any(f.endswith(".main") for f, _ in _edges_to_leaf(ts_cap, "helper"))


def test_real_method_named_call_and_this_arg_flow(tmp_path: Path) -> None:
    src = """'use strict'
function inv () { return 'decoy' }
class Invoker { call (x) { return x } }
function runner (first, second) { second(); return first }
function target () { return 1 }
function decoy () { return 2 }
function main () {
  const invoker = new Invoker()
  invoker.call(1)
  runner.call(this, target, decoy)
  return 3
}
module.exports = { main, Invoker, inv }
"""
    cap = _run(tmp_path, src)
    assert any(f.endswith(".main") for f, _ in _edges_to_leaf(cap, "call"))
    assert not any(f.endswith(".main") for f, _ in _edges_to_leaf(cap, "inv"))
    assert not any(
        f.endswith(".runner") and rel == str(cs.RelationshipType.CALLS)
        for f, rel in _edges_to_leaf(cap, "target")
    )
    assert any(f.endswith(".main") for f, _ in _edges_to_leaf(cap, "target"))
    assert any(f.endswith(".main") for f, _ in _edges_to_leaf(cap, "decoy"))


def test_shadowing_bindings_suppress_call_edge(tmp_path: Path) -> None:
    calls = str(cs.RelationshipType.CALLS)
    cases = [
        (
            "local_obj",
            "'use strict'\nfunction h () {}\nfunction main (x) { const h = { call: x }; h.call(1) }\n",
        ),
        (
            "param",
            "'use strict'\nfunction h () {}\nfunction main (h) { h.call(this, 1) }\n",
        ),
        (
            "for_of",
            "'use strict'\nfunction h () {}\nfunction main (xs) { for (const h of xs) { h.call(this, 1) } }\n",
        ),
        (
            "catch",
            "'use strict'\nfunction h () {}\nfunction main (fn) { try { fn() } catch (h) { h.call(this, 1) } }\n",
        ),
        (
            "callback_param",
            "'use strict'\nfunction h () {}\nfunction main (xs) { xs.forEach(function (h) { h.call(this, 1) }) }\n",
        ),
        (
            "try_var_hoist",
            "'use strict'\nfunction h () {}\nfunction main (x) { try { var h = x() } catch (e) {} h.call(this, 1) }\n",
        ),
        (
            "destructure_rebind",
            "'use strict'\nfunction h () {}\nfunction main (xs) { ;[h] = xs; h.call(this, 1) }\n",
        ),
        (
            "with_poison",
            "function h () {}\nfunction main (obj) { with (obj) { h.call(this, 1) } }\n",
        ),
    ]
    for name, src in cases:
        d = tmp_path / name
        d.mkdir()
        cap = _run(d, src)
        assert not any(
            rel == calls and f.endswith(".main") for f, rel in _edges_to_leaf(cap, "h")
        ), name


def test_cross_file_sibling_and_duplicate_declarations_do_not_mislink(
    tmp_path: Path,
) -> None:
    calls = str(cs.RelationshipType.CALLS)
    d1 = tmp_path / "cross"
    d1.mkdir()
    (d1 / "other.js").write_text(
        "'use strict'\nfunction hook (x) { return x }\nmodule.exports = { hook }\n"
    )
    cap1 = _run(
        d1,
        "'use strict'\nfunction main (c) { const hook = c.hooks.a; hook.call(c) }\n",
        filename="user.js",
    )
    assert not any(f.endswith(".main") for f, _ in _edges_to_leaf(cap1, "hook"))

    d2 = tmp_path / "sibling"
    d2.mkdir()
    cap2 = _run(
        d2,
        "'use strict'\nfunction other () { function helper (x) { return x }; return helper }\n"
        "function main () { helper.call(this, 1) }\n",
    )
    assert not any(f.endswith(".main") for f, _ in _edges_to_leaf(cap2, "helper"))

    d3 = tmp_path / "dup"
    d3.mkdir()
    cap3 = _run(
        d3,
        "'use strict'\nfunction helper (x) { return x + 1 }\nfunction helper (x) { return x + 2 }\n"
        "function main () { helper.call(this, 1) }\n",
    )
    assert not any(
        rel == calls and f.endswith(".main")
        for f, rel in _edges_to_leaf(cap3, "helper")
    )


def test_unshadowed_scopes_methods_and_hoisted_var_arrow_link(tmp_path: Path) -> None:
    calls = str(cs.RelationshipType.CALLS)
    src = """'use strict'
function helper (x) { return x + 1 }
function siblingLocal (r) { const helper = r.find(); return helper }
function defaultRead (cb = helper) { return cb }
function switchUse (x) {
  switch (x) {
    case 1: { helper.call(this, 1); break }
  }
}
function varArrow (cond) {
  if (cond) { var doIt = () => 1 }
  doIt.call(this)
}
class C { helper (x) { helper.call(this, 1); return x } }
module.exports = { siblingLocal, defaultRead, switchUse, varArrow, C, helper }
"""
    cap = _run(tmp_path, src)
    assert not _self_loops(cap)
    assert any(
        rel == calls and f.endswith(".switchUse")
        for f, rel in _edges_to_leaf(cap, "helper")
    )
    assert any(
        rel == calls and str(to) == "p.a.helper" and str(frm).endswith(".C.helper")
        for frm, rel, to in cap.rels
    )
    assert any(rel == calls for _, rel in _edges_to_leaf(cap, "doIt"))


def test_named_function_expression_self_recursion_and_param_shadow(
    tmp_path: Path,
) -> None:
    d1 = tmp_path / "rec"
    d1.mkdir()
    assert _self_loops(
        _run(
            d1,
            "'use strict'\nconst f = function helper () { helper.call(this) }\nmodule.exports = { f }\n",
        )
    )
    d2 = tmp_path / "shadow"
    d2.mkdir()
    assert not _self_loops(
        _run(
            d2,
            "'use strict'\nconst f = function helper (helper) { helper.call(this, 1) }\nmodule.exports = { f }\n",
        )
    )


def test_block_and_sloppy_function_and_static_block_scoping(tmp_path: Path) -> None:
    calls = str(cs.RelationshipType.CALLS)
    d1 = tmp_path / "sloppy"
    d1.mkdir()
    cap1 = _run(
        d1,
        "function h2 (x) { return 'outer' }\n"
        "function main (cond) { if (cond) { function h2 (y) { return 'inner' } } return h2.call(this, 1) }\n",
    )
    assert not any(rel == calls and str(to) == "p.a.h2" for _, rel, to in cap1.rels)

    d2 = tmp_path / "switch_fn"
    d2.mkdir()
    cap2 = _run(
        d2,
        "'use strict'\nfunction helper () { return 'outer' }\n"
        "function main (x) { switch (x) { case 1: function helper () {} break; case 2: helper.call(this); break } }\n",
    )
    assert not any(rel == calls and str(to) == "p.a.helper" for _, rel, to in cap2.rels)

    d3 = tmp_path / "static_blk"
    d3.mkdir()
    cap3 = _run(
        d3,
        "'use strict'\nclass C { static { var doIt = () => 1 } }\nfunction main () { doIt.call(this) }\n",
    )
    assert not any(rel == calls for _, rel in _edges_to_leaf(cap3, "doIt"))


def test_ts_value_shadows_and_type_queries(tmp_path: Path) -> None:
    calls = str(cs.RelationshipType.CALLS)
    d1 = tmp_path / "enum"
    d1.mkdir()
    cap1 = _run(
        d1,
        "export function helper (x: number): number { return x }\n"
        "export function main (): void { enum helper { A }; helper.call(this, 1) }\n",
        filename="a.ts",
    )
    assert not any(rel == calls for _, rel in _edges_to_leaf(cap1, "helper"))

    d2 = tmp_path / "typeof"
    d2.mkdir()
    cap2 = _run(
        d2,
        "export function helper (x: number): number { return x }\n"
        "export function main (cb: typeof helper = helper): void { helper.call(this, 1); void cb }\n",
        filename="a.ts",
    )
    assert any(
        rel == calls and f.endswith(".main")
        for f, rel in _edges_to_leaf(cap2, "helper")
    )

    d3 = tmp_path / "import_req"
    d3.mkdir()
    (d3 / "other.ts").write_text("export function o (): number { return 1 }\n")
    cap3 = _run(
        d3,
        "export function helper (x: number): number { return x }\n"
        "namespace N { import helper = require('./other'); export function main (): void { helper.call(this, 1) } }\n",
        filename="a.ts",
    )
    assert not any(rel == calls and str(to) == "p.a.helper" for _, rel, to in cap3.rels)


def test_ts_namespace_visibility_and_declaration_merging(tmp_path: Path) -> None:
    calls = str(cs.RelationshipType.CALLS)
    d1 = tmp_path / "scope"
    d1.mkdir()
    cap1 = _run(
        d1,
        "namespace N {\n  function helper (): string { return 'in' }\n"
        "  export function innerUse (): string { return '' + helper.call(this) }\n}\n"
        "export function outerUse (): void { helper.call(this, 1) }\n",
        filename="a.ts",
    )
    assert not any(
        rel == calls and str(f).endswith(".outerUse") for f, rel, _ in cap1.rels
    )
    assert any(
        rel == calls and str(f).endswith(".innerUse") and str(t).endswith(".helper")
        for f, rel, t in cap1.rels
    )

    d2 = tmp_path / "merge"
    d2.mkdir()
    cap2 = _run(
        d2,
        "function helper (): number { return 1 }\n"
        "namespace A { export namespace N { export function helper (): number { return 2 } } }\n"
        "namespace A.N { export function use (): number { return helper.call(this) } }\n",
        filename="a.ts",
    )
    assert not any(rel == calls and str(to) == "p.a.helper" for _, rel, to in cap2.rels)

    d3 = tmp_path / "distinct"
    d3.mkdir()
    cap3 = _run(
        d3,
        "function log (m: string): void {}\n"
        "namespace Foo { export namespace Utils { export function log (m: string): void {} } }\n"
        "namespace Bar { export namespace Utils { export function run (): void { log.call(this, 'x') } } }\n",
        filename="a.ts",
    )
    assert not any(rel == calls and "Foo" in str(to) for _, rel, to in cap3.rels)
    assert any(rel == calls and str(to) == "p.a.log" for _, rel, to in cap3.rels)

    d4 = tmp_path / "merge_link"
    d4.mkdir()
    cap4 = _run(
        d4,
        "namespace N { export const helper = (): number => 1 }\n"
        "namespace N { export function use (): number { return helper.call(this) } }\n",
        filename="a.ts",
    )
    assert any(
        rel == calls
        and str(f).endswith(".use")
        and str(t).rsplit(".", 1)[-1] == "helper"
        for f, rel, t in cap4.rels
    )


def test_reused_updater_does_not_use_stale_bindings(tmp_path: Path) -> None:
    (tmp_path / "a.js").write_text(
        "'use strict'\nfunction helper () { return 1 }\nfunction main () { helper.call(this) }\nmodule.exports = { main }\n"
    )
    parsers, queries = load_parsers()
    cap = _Capture()
    updater = GraphUpdater(
        ingestor=cap,
        repo_path=tmp_path,
        parsers=parsers,
        queries=queries,
        project_name=PROJECT,
    )
    updater.run(force=True)
    (tmp_path / "a.js").write_text(
        "'use strict'\nfunction decoy () { return 9 }\nfunction main () { const helper = require('./z'); helper.call(this) }\nmodule.exports = { main }\n"
    )
    cap.rels.clear()
    updater.run(force=True)
    assert not any(
        str(to).endswith(".decoy") and rel == str(cs.RelationshipType.CALLS)
        for _frm, rel, to in cap.rels
    )
