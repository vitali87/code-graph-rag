# Every hop of a fluent chain binds in TypeScript and Python (issue #2468).
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

from codebase_rag import constants as cs
from codebase_rag.parsers.py.expression_analyzer import PythonExpressionAnalyzerMixin
from codebase_rag.tests.conftest import create_and_run_updater, get_relationships

_EXACT = cs.EdgeResolution.EXACT


def _calls(mock_ingestor: MagicMock) -> dict[tuple[str, str], str | None]:
    edges: dict[tuple[str, str], str | None] = {}
    for c in get_relationships(mock_ingestor, cs.RelationshipType.CALLS):
        props = c.kwargs.get("properties") or (c.args[3] if len(c.args) > 3 else {})
        edges[(c.args[0][2], c.args[2][2])] = props.get(cs.KEY_RESOLUTION)
    return edges


def _callees(
    edges: dict[tuple[str, str], str | None], caller: str
) -> dict[str, str | None]:
    return {callee: res for (src, callee), res in edges.items() if src == caller}


def _from_callers(
    edges: dict[tuple[str, str], str | None], caller_prefix: str
) -> dict[str, str | None]:
    return {
        callee: res
        for (src, callee), res in edges.items()
        if src == caller_prefix or src.startswith(f"{caller_prefix}.")
    }


def _run(
    root: Path, files: dict[str, str], skip_if_missing: str | None = None
) -> dict[tuple[str, str], str | None]:
    for rel, source in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")
    mock = MagicMock()
    create_and_run_updater(root, mock, skip_if_missing=skip_if_missing)
    return _calls(mock)


def test_ts_fluent_chains_positive_negative_and_single_hops(temp_repo: Path) -> None:
    edges = _run(
        temp_repo / "tsproj",
        {
            "box.ts": """\
export class Decoy {
  with(n: number): Decoy { return this; }
  self(): this { return this; }
  plain(n: number) { return this; }
  bump(): number { return 0; }
  finish(): number { return 0; }
}
export class Child { finish(): number { return 1; } }
export class TBox {
  n = 0;
  static create(): TBox { return new TBox(); }
  with(n: number): TBox { this.n = n; return this; }
  self(): this { return this; }
  plain(n: number) { this.n = n; return this; }
  maybe(): TBox | undefined { return this; }
  child(): Child { return new Child(); }
  opaque(): any { return this; }
  loose(n: number) { if (n) { return this; } return null; }
  bump(): number { return this.n + 1; }
}
export function newBox(): TBox { return new TBox(); }
export function mystery(): any { return new TBox(); }
""",
            "alt_box.ts": """\
export class TBox {
  with(n: number): TBox { return this; }
  bump(): number { return 2; }
}
""",
            "use.ts": """\
import { TBox, newBox, mystery } from './box';
export function builderNew(): number { return new TBox().with(1).with(2).bump(); }
export function builderStatic(): number { return TBox.create().with(1).bump(); }
export function viaThisType(): number { return new TBox().self().self().bump(); }
export function viaPlainThis(): number { return new TBox().plain(1).bump(); }
export function viaOptional(): number { return newBox().maybe()!.bump(); }
export function viaFactory(): number { return newBox().with(1).with(2).bump(); }
export function viaLocal(): number { const b = new TBox(); return b.with(1).bump(); }
export function crossType(): number { return newBox().child().finish(); }
export function unknownHop(): number { return newBox().opaque().bump(); }
export function mixedReturns(): number { return newBox().loose(1).bump(); }
export function unknownBase(): number { return mystery().with(1).bump(); }
export function singleNew(): number { return new TBox().bump(); }
export function singleLocal(): number { const b = new TBox(); return b.bump(); }
export function singleFactory(): TBox { return newBox(); }
""",
            "factory_only.ts": """\
import { newBox } from './box';
export function factoryOnly(): number { return newBox().with(1).bump(); }
""",
        },
        skip_if_missing="typescript",
    )

    def _ts(name: str) -> str:
        return f"tsproj.box.{name}"

    def _use(fn: str) -> dict[str, str | None]:
        return _callees(edges, f"tsproj.use.{fn}")

    for fn, expected_keys in (
        ("builderNew", ["TBox.with", "TBox.bump"]),
        ("builderStatic", ["TBox.create", "TBox.with", "TBox.bump"]),
        ("viaThisType", ["TBox.self", "TBox.bump"]),
        ("viaPlainThis", ["TBox.plain", "TBox.bump"]),
        ("viaOptional", ["TBox.maybe", "TBox.bump"]),
        ("viaFactory", ["newBox", "TBox.with", "TBox.bump"]),
        ("viaLocal", ["TBox.with", "TBox.bump"]),
        ("crossType", ["TBox.child", "Child.finish"]),
    ):
        c = _use(fn)
        for k in expected_keys:
            assert c.get(_ts(k)) == _EXACT, (fn, k, c)
    assert _ts("Decoy.finish") not in _use("crossType")

    fo = _callees(edges, "tsproj.factory_only.factoryOnly")
    assert fo.get(_ts("TBox.with")) == _EXACT
    assert fo.get(_ts("TBox.bump")) == _EXACT

    for fn in ("unknownHop", "mixedReturns"):
        assert not {c for c in _use(fn) if c.endswith(".bump")}, fn
    assert _use("unknownBase").get(_ts("mystery")) == _EXACT
    assert not {c for c in _use("unknownBase") if c.endswith((".with", ".bump"))}

    bound = {callee for _, callee in edges}
    assert not {c for c in bound if c.startswith(_ts("Decoy."))}
    assert not {c for c in bound if c.startswith("tsproj.alt_box.")}

    for fn, expected in (
        ("singleNew", {_ts("TBox.bump"): _EXACT}),
        ("singleLocal", {_ts("TBox.bump"): _EXACT}),
        ("singleFactory", {_ts("newBox"): _EXACT}),
    ):
        got = {k: v for k, v in _use(fn).items() if not k.endswith(".constructor")}
        assert got == expected, fn


def test_py_fluent_chains_positive_negative_and_single_hops(temp_repo: Path) -> None:
    edges = _run(
        temp_repo / "pyproj",
        {
            "app/__init__.py": "",
            "app/box.py": """\
from typing import Self
class Decoy:
    def with_(self, n) -> "Decoy": return self
    def bump(self): return 0
    def finish(self): return 0
class Child:
    def finish(self): return 1
class Box:
    def __init__(self): self.n = 0
    @classmethod
    def create(cls) -> "Box": return cls()
    @classmethod
    def make(cls): return cls()
    def with_(self, n) -> "Box": self.n = n; return self
    def me(self) -> Self: return self
    def plain(self): return self
    def child(self) -> Child: return Child()
    def opaque(self): return lookup(self)
    def bump(self): return self.n
def new_box() -> Box: return Box()
""",
            "app/future_box.py": """\
from __future__ import annotations
class QBox:
    def w_future(self) -> QBox: return self
    def bump(self): return 1
""",
            "app/alt_box.py": """\
class Box:
    def with_(self, n) -> "Box": return self
    def bump(self): return 2
""",
            "app/use.py": """\
from app.box import Box, new_box
from app.future_box import QBox
def builder(): return Box().with_(1).with_(2).bump()
def via_create(): return Box.create().with_(1).bump()
def via_make(): return Box.make().with_(1).bump()
def via_self_type(): return Box().me().me().bump()
def via_future(): return QBox().w_future().bump()
def via_plain(): return Box().plain().bump()
def via_factory(): return new_box().with_(1).with_(2).bump()
def via_local(): b = Box(); return b.with_(1).with_(2).bump()
def cross_type(): return new_box().child().finish()
def unknown_hop(): return new_box().opaque().bump()
def single_ctor(): return Box().bump()
def single_factory(): return new_box().bump()
def single_local(): b = Box(); return b.bump()
""",
            "app/factory_only.py": """\
from app.box import new_box
def factory_only(): return new_box().with_(1).bump()
""",
        },
    )

    def _py(name: str) -> str:
        return f"pyproj.app.box.{name}"

    def _use(fn: str) -> dict[str, str | None]:
        return _callees(edges, f"pyproj.app.use.{fn}")

    for fn, expected_keys in (
        ("builder", ["Box.with_", "Box.bump"]),
        ("via_create", ["Box.create", "Box.with_", "Box.bump"]),
        ("via_make", ["Box.make", "Box.with_", "Box.bump"]),
        ("via_self_type", ["Box.me", "Box.bump"]),
        ("via_plain", ["Box.plain", "Box.bump"]),
        ("via_factory", ["new_box", "Box.with_", "Box.bump"]),
        ("via_local", ["Box.with_", "Box.bump"]),
        ("cross_type", ["Box.child", "Child.finish"]),
    ):
        c = _use(fn)
        for k in expected_keys:
            assert c.get(_py(k)) == _EXACT, (fn, k, c)
    assert _py("Decoy.finish") not in _use("cross_type")

    vf = _use("via_future")
    assert vf.get("pyproj.app.future_box.QBox.w_future") == _EXACT
    assert vf.get("pyproj.app.future_box.QBox.bump") == _EXACT

    fo = _callees(edges, "pyproj.app.factory_only.factory_only")
    assert fo.get(_py("Box.with_")) == _EXACT
    assert fo.get(_py("Box.bump")) == _EXACT

    uh = _use("unknown_hop")
    assert uh.get(_py("Box.opaque")) == _EXACT
    assert not {c for c in uh if c.endswith(".bump")}

    bound = {callee for _, callee in edges}
    assert not {c for c in bound if c.startswith(_py("Decoy."))}
    assert not {c for c in bound if c.startswith("pyproj.app.alt_box.")}

    for fn, expected in (
        ("single_ctor", {_py("Box.bump"): _EXACT}),
        ("single_factory", {_py("new_box"): _EXACT, _py("Box.bump"): _EXACT}),
        ("single_local", {_py("Box.bump"): _EXACT}),
    ):
        got = {k: v for k, v in _use(fn).items() if not k.endswith(".__init__")}
        assert got == expected, fn


def test_py_long_chain_under_cap_and_no_recursion_past_cap(temp_repo: Path) -> None:
    tmpl = (
        'class Box:\n    def with_(self, n) -> "Box": return self\n'
        "    def bump(self): return 1\n"
        "def under_cap(): return Box(){hops}.bump()\n"
        "def assigned(b: Box): x = b{long_hops}; return x\n"
    )
    edges = _run(
        temp_repo / "under",
        {
            "m.py": tmpl.format(
                hops=".with_(1)" * (cs.MAX_RECEIVER_CHAIN_HOPS - 4),
                long_hops=".with_(1)",
            )
        },
    )
    c = _callees(edges, "under.m.under_cap")
    assert c.get("under.m.Box.with_") == _EXACT
    assert c.get("under.m.Box.bump") == _EXACT

    overflows: list[str] = []
    original = PythonExpressionAnalyzerMixin._infer_chained_call_return_type_fixed

    def watching(self, call_name, module_qn, local_var_types=None):
        try:
            return original(self, call_name, module_qn, local_var_types)
        except RecursionError:
            overflows.append(module_qn)
            raise

    with patch.object(
        PythonExpressionAnalyzerMixin, "_infer_chained_call_return_type_fixed", watching
    ):
        _run(
            temp_repo / "over",
            {"m.py": tmpl.format(hops=".with_(1)", long_hops=".with_(1)" * 3_000)},
        )
    assert not overflows


def test_ts_overloads_static_instance_and_async(temp_repo: Path) -> None:
    edges = _run(
        temp_repo / "tsover",
        {
            "over.ts": """\
export class A { finish(): number { return 1; } }
export class B extends A { finish(): number { return 2; } }
export class C {
  pick(s: string): A; pick(n: number): B; pick(x: any): A | B { return x ? new A() : new B(); }
  wide(s: string): A; wide(n: number): B; wide(x: any): A { return x ? new A() : new B(); }
  body(s: string): A; body(n: number): B; body(x: any) { return new A(); }
  same(s: string): this; same(n: number): this; same(x: any): this { return this; }
  both(s: string): A; both(n: number): A; both(x: any): A { return new A(); }
  done(): number { return 0; }
  async plainAsync() { return this; }
  async buildAsync() { return new A(); }
}
export function make(s: string): A;
export function make(n: number): B;
export function make(x: any): A { return x ? new A() : new B(); }
export function makeA(s: string): A;
export function makeA(n: number): A;
export function makeA(x: any): A { return new A(); }
export async function makeAsync() { return new A(); }
export const makeArrowAsync = async () => new A();
export class P { finish(): number { return 1; } }
export class Q { done(): number { return 2; } }
export class D {
  static make(s: string): P; static make(n: number): P; static make(x: any): P { return new P(); }
  make(s: string): Q; make(x: any): Q { return new Q(); }
}
export class E {
  build(s: string): Q; build(x: any): Q { return new Q(); }
  static build(s: string): P; static build(n: number): Q; static build(x: any): any { return new P(); }
}
""",
            "use_over.ts": """\
import { C, D, E, make, makeA, makeAsync, makeArrowAsync } from './over';
export function pickUnion(): number { return new C().pick(1).finish(); }
export function pickWide(): number { return new C().wide(1).finish(); }
export function pickBody(): number { return new C().body(1).finish(); }
export function fnOverload(): number { return make(1).finish(); }
export function sameThis(): number { return new C().same(1).done(); }
export function sameClass(): number { return new C().both(1).finish(); }
export function fnSameClass(): number { return makeA(1).finish(); }
export function asyncThis(): number { return new C().plainAsync().done(); }
export function asyncNew(): number { return new C().buildAsync().finish(); }
export function asyncFn(): number { return makeAsync().finish(); }
export function asyncArrow(): number { return makeArrowAsync().finish(); }
export function staticAgree(): number { return D.make("x").finish(); }
export function instanceBesideStatic(): number { return new D().make("x").done(); }
export function instanceFirst(): number { return new E().build("x").done(); }
export function staticDisagreeP(): number { return E.build("x").finish(); }
export function staticDisagreeQ(): number { return E.build("x").done(); }
""",
        },
        skip_if_missing="typescript",
    )

    def _u(fn: str) -> dict[str, str | None]:
        return _callees(edges, f"tsover.use_over.{fn}")

    for fn in (
        "pickUnion",
        "pickWide",
        "pickBody",
        "fnOverload",
        "staticDisagreeP",
        "staticDisagreeQ",
        "asyncThis",
        "asyncNew",
        "asyncFn",
        "asyncArrow",
    ):
        assert not {c for c in _u(fn) if c.endswith((".finish", ".done"))}, fn
    for fn, exp in (
        ("sameThis", "tsover.over.C.done"),
        ("sameClass", "tsover.over.A.finish"),
        ("fnSameClass", "tsover.over.A.finish"),
        ("staticAgree", "tsover.over.P.finish"),
        ("instanceBesideStatic", "tsover.over.Q.done"),
        ("instanceFirst", "tsover.over.Q.done"),
    ):
        c = _u(fn)
        assert c.get(exp) == _EXACT, fn
        assert {k for k in c if k.endswith((".finish", ".done"))} == {exp}, fn


def test_py_coroutines_and_async_generators(temp_repo: Path) -> None:
    edges = _run(
        temp_repo / "pyaio",
        {
            "app/__init__.py": "",
            "app/aio.py": """\
from typing import AsyncIterator
class Box:
    async def step(self) -> "Box": return self
    async def stream(self) -> AsyncIterator["Box"]: yield self
    def step_sync(self) -> "Box": return self
    async def items(self): yield self
    @classmethod
    async def acreate(cls) -> "Box": return cls()
    def with_(self, n) -> "Box": return self
    def close(self): return 0
async def make_box() -> Box: return Box()
def coroutine_hop(): return Box().step().close()
def coroutine_mid_chain(): return Box().with_(1).step().close()
def async_generator_hop(): return Box().items().close()
def annotated_async_generator_hop(): return Box().stream().close()
async def async_for_over_generator():
    async for box in Box().with_(1).stream():
        box.close()
def async_classmethod_base(): return Box.acreate().with_(1).close()
def async_factory_base(): return make_box().with_(1).close()
def sync_hop(): return Box().step_sync().close()
async def awaited_hop(): return (await Box().step()).close()
""",
        },
    )
    for fn in (
        "coroutine_hop",
        "coroutine_mid_chain",
        "async_generator_hop",
        "annotated_async_generator_hop",
        "async_classmethod_base",
        "async_factory_base",
    ):
        assert "pyaio.app.aio.Box.close" not in _callees(
            edges, f"pyaio.app.aio.{fn}"
        ), fn

    sync = _callees(edges, "pyaio.app.aio.sync_hop")
    assert sync.get("pyaio.app.aio.Box.step_sync") == _EXACT
    assert sync.get("pyaio.app.aio.Box.close") == _EXACT
    awaited = _callees(edges, "pyaio.app.aio.awaited_hop")
    assert awaited.get("pyaio.app.aio.Box.step") == _EXACT
    assert "pyaio.app.aio.Box.close" not in awaited
    assert (
        _callees(edges, "pyaio.app.aio.async_for_over_generator").get(
            "pyaio.app.aio.Box.close"
        )
        == _EXACT
    )


def test_ts_static_this_and_super(temp_repo: Path) -> None:
    edges = _run(
        temp_repo / "tsthis",
        {
            "st.ts": """\
export class A {
  static make(): A { return new A(); }
  done(): number { return 1; }
  static run(): number { return this.make().done(); }
  static runArrow(): number { const f = () => this.make().done(); return f(); }
  static runNested(): number { const f = function () { return this.make().done(); }; return f(); }
}
export class Base { static make(): Base { return new Base(); } done(): number { return 2; } }
export class Sub extends Base { static run(): number { return super.make().done(); } }
export class PS { finish(): number { return 1; } }
export class QS { finish(): number { return 2; } }
export class M {
  static make(s: string): PS; static make(x?: any): PS { return new PS(); }
  make(s: string): QS; make(x?: any): QS { return new QS(); }
  static viaStatic(): number { return this.make("s").finish(); }
  viaInstance(): number { return this.make("s").finish(); }
}
""",
        },
        skip_if_missing="typescript",
    )
    for caller, exp in (
        ("tsthis.st.A.run", "tsthis.st.A.done"),
        ("tsthis.st.A.runArrow", "tsthis.st.A.done"),
        ("tsthis.st.Sub.run", "tsthis.st.Base.done"),
    ):
        assert _from_callers(edges, caller).get(exp) == _EXACT, caller
    assert "tsthis.st.A.done" not in _from_callers(edges, "tsthis.st.A.runNested")
    st_m = _from_callers(edges, "tsthis.st.M.viaStatic")
    assert st_m.get("tsthis.st.PS.finish") == _EXACT
    assert "tsthis.st.QS.finish" not in st_m
    in_m = _from_callers(edges, "tsthis.st.M.viaInstance")
    assert in_m.get("tsthis.st.QS.finish") == _EXACT
    assert "tsthis.st.PS.finish" not in in_m


def test_js_ts_object_literal_this_isolation(temp_repo: Path) -> None:
    src = """\
export class Other { done() { return 1; } }
export class Maker { make() { return new Other(); } }
export class Outer {
  make() { return this; }
  done() { return 2; }
  static smake() { return new Outer(); }
  arrowInLiteral() { const o = { make() { return new Other(); }, go() { const f = () => this.make().done(); return f(); } }; return o.go(); }
  shorthand() { const o = { go() { return this.make().done(); } }; Object.setPrototypeOf(o, new Maker()); return o.go(); }
  arrowInShorthand() { const o = { go() { const f = () => this.make().done(); return f(); } }; Object.setPrototypeOf(o, new Maker()); return o.go(); }
  getter() { const o = { get value() { return this.make().done(); } }; Object.setPrototypeOf(o, new Maker()); return o.value; }
  functionProperty() { const o = { go: function () { return this.make().done(); } }; Object.setPrototypeOf(o, new Maker()); return o.go(); }
  direct() { return this.make().done(); }
  arrowInMethod() { const f = () => this.make().done(); return f(); }
  static viaStatic() { return this.smake().done(); }
  classInLiteral() { const o = { K: class { make() { return new Other(); } go() { return this.make().done(); } } }; return new o.K().go(); }
}
"""
    edges = _run(
        temp_repo / "objlit",
        {"lit.ts": src, "lit_js.js": src},
        skip_if_missing="typescript",
    )
    for mod in ("objlit.lit", "objlit.lit_js"):
        for m in (
            "arrowInLiteral",
            "shorthand",
            "arrowInShorthand",
            "getter",
            "functionProperty",
        ):
            assert f"{mod}.Outer.done" not in _from_callers(
                edges, f"{mod}.Outer.{m}"
            ), (mod, m)
        for m in ("direct", "arrowInMethod", "viaStatic"):
            assert (
                _from_callers(edges, f"{mod}.Outer.{m}").get(f"{mod}.Outer.done")
                == _EXACT
            ), (mod, m)
        cls_lit = _from_callers(edges, f"{mod}.Outer.classInLiteral")
        assert f"{mod}.Outer.done" not in cls_lit
        assert f"{mod}.Other.done" not in cls_lit


def test_js_ts_static_class_values_and_subclass_shadowing(temp_repo: Path) -> None:
    cv_src = """\
export class C {
  static self() { return this; }
  static other() { return 1; }
  instMethod() { return 2; }
  inst() { return this; }
}
export class D extends C { static other() { return 3; } }
export class E extends C {}
export function oneHop() { return C.self().other(); }
export function twoHop() { return C.self().self().other(); }
export function subOwn() { return D.self().other(); }
export function subInherited() { return E.self().other(); }
export function staticToInstance() { return C.self().instMethod(); }
export function instanceSelf() { const c = new C(); return c.inst().instMethod(); }
export function objectLiteral() { const o = { me() { return this; }, instMethod() { return 0; } }; return o.me().instMethod(); }
"""
    sh_tmpl = """\
export class X { other() { return 0; } }
export function two() { return 2; }
export function makeX() { return new X(); }
export class C { static self() { return this; } static other() { return 1; } }
export class D extends C { static other = OTHER_VALUE; }
export class G extends C { static get other() { return () => 3; } }
export class H extends C {}
export class K extends C { static other() { return 4; } }
export class S extends C { static self = SELF_VALUE; }
export function viaField() { return D.self().other(); }
export function viaAccessor() { return G.self().other(); }
export function viaInherited() { return H.self().other(); }
export function viaOwn() { return K.self().other(); }
export function viaShadowedFirstHop() { return S.self().other(); }
"""
    edges = _run(
        temp_repo / "clsval",
        {
            "cv.ts": cv_src,
            "cv_js.js": cv_src,
            "sh.ts": sh_tmpl.replace("OTHER_VALUE", "two").replace(
                "SELF_VALUE", "makeX"
            ),
            "sh_js.js": sh_tmpl.replace("OTHER_VALUE", "() => 2").replace(
                "SELF_VALUE", "() => new X()"
            ),
        },
        skip_if_missing="typescript",
    )
    for mod in ("clsval.cv", "clsval.cv_js"):
        for fn, exp, absent in (
            ("oneHop", "C.other", "D.other"),
            ("twoHop", "C.other", "D.other"),
            ("subOwn", "D.other", "C.other"),
            ("subInherited", "C.other", "D.other"),
        ):
            c = _callees(edges, f"{mod}.{fn}")
            assert c.get(f"{mod}.{exp}") == _EXACT, (
                mod,
                fn,
            )
            assert f"{mod}.{absent}" not in c, (
                mod,
                fn,
            )
        assert f"{mod}.C.instMethod" not in _callees(edges, f"{mod}.staticToInstance")
        assert (
            _callees(edges, f"{mod}.instanceSelf").get(f"{mod}.C.instMethod") == _EXACT
        )
        assert f"{mod}.C.instMethod" not in _callees(edges, f"{mod}.objectLiteral")

    for mod in ("clsval.sh", "clsval.sh_js"):
        for fn in ("viaAccessor", "viaShadowedFirstHop"):
            assert not {
                c for c in _callees(edges, f"{mod}.{fn}") if c.endswith(".other")
            }, (mod, fn)
        # `static other = two` holds a value; `static other = () => 2` is D's
        # own method. The base's `other` runs through neither.
        via_field = {
            c: kind
            for c, kind in _callees(edges, f"{mod}.viaField").items()
            if c.endswith(".other")
        }
        own_method = {f"{mod}.D.other": _EXACT} if mod == "clsval.sh_js" else {}
        assert via_field == own_method, mod
        for fn, exp in (
            ("viaInherited", f"{mod}.C.other"),
            ("viaOwn", f"{mod}.K.other"),
        ):
            c = _callees(edges, f"{mod}.{fn}")
            assert c.get(exp) == _EXACT, (mod, fn)
            assert {k for k in c if k.endswith(".other")} == {exp}, (mod, fn)


def test_js_ts_class_name_base_scoping_and_nested_classes(temp_repo: Path) -> None:
    scope_files = {
        "prod": "export class Product { finish() { return 1; } }\nexport class Builder { static make() { return new Product(); } }\n",
        "imp": "import { Builder } from './prod';\nexport function importedBuilder() { return Builder.make().finish(); }\n",
        "local": "export class Item { finish() { return 2; } }\nexport class Builder { static make() { return new Item(); } }\nexport function sameModule() { return Builder.make().finish(); }\n",
        "scope": (
            "export function paramBuilder(Builder) { return Builder.make().finish(); }\n"
            "export function localBuilder(other) { const Builder = other; return Builder.make().finish(); }\n"
            "export function unimported() { return Builder.make().finish(); }\n"
        ),
    }
    nfn = """\
export class Wrong { finish() { return 0; } }
export class Right { finish() { return 1; } }
export function early() { class Box { make() { return new Wrong(); } selfChain() { return this.make().finish(); } } return new Box(); }
export class Box { make() { return new Right(); } }
export function useTop() { return new Box().make().finish(); }
"""
    nmeth = """\
export class Wrong { finish() { return 0; } }
export class Right { finish() { return 1; } }
export class Holder { m() { class Box { make() { return new Wrong(); } } return new Box(); } }
export class Box { make() { return new Right(); } }
export function useTop() { return new Box().make().finish(); }
"""
    lone = """\
class Right { finish() { return 1; } }
class Lone { make() { return new Right(); } }
export default class Dflt { make() { return new Right(); } }
export function useLone() { return new Lone().make().finish(); }
export function useDefault() { return new Dflt().make().finish(); }
"""
    ns = """\
export class Right { finish() { return 1; } }
export class Wrong { finish() { return 0; } }
export function holder() { class Inner { make() { return new Wrong(); } } return new Inner(); }
export namespace N { export class Inner { make() { return new Right(); } } export function useInside() { return new Inner().make().finish(); } }
"""
    for ext in (".ts", ".js"):
        proj = f"bscope_{ext[1:]}"
        files = {f"{name}{ext}": src for name, src in scope_files.items()}
        files.update({f"nfn{ext}": nfn, f"nmeth{ext}": nmeth, f"lone{ext}": lone})
        if ext == ".ts":
            files["ns.ts"] = ns
        edges = _run(temp_repo / proj, files, skip_if_missing="typescript")
        for fn in ("paramBuilder", "localBuilder", "unimported"):
            assert not {
                c
                for c in _callees(edges, f"{proj}.scope.{fn}")
                if c.endswith(".finish")
            }, (ext, fn)
        for caller, exp in (
            (f"{proj}.imp.importedBuilder", f"{proj}.prod.Product.finish"),
            (f"{proj}.local.sameModule", f"{proj}.local.Item.finish"),
        ):
            c = _callees(edges, caller)
            assert c.get(exp) == _EXACT, (ext, caller)
            assert {k for k in c if k.endswith(".finish")} == {exp}, (ext, caller)
        for mod in (f"{proj}.nfn", f"{proj}.nmeth"):
            c = _callees(edges, f"{mod}.useTop")
            assert c.get(f"{mod}.Right.finish") == _EXACT
            assert f"{mod}.Wrong.finish" not in c
        sc = _callees(edges, f"{proj}.nfn.early.Box.selfChain")
        assert sc.get(f"{proj}.nfn.Wrong.finish") == _EXACT
        assert f"{proj}.nfn.Right.finish" not in sc
        for fn in ("useLone", "useDefault"):
            assert (
                _callees(edges, f"{proj}.lone.{fn}").get(f"{proj}.lone.Right.finish")
                == _EXACT
            )
        if ext == ".ts":
            nsc = _callees(edges, f"{proj}.ns.N.useInside")
            assert nsc.get(f"{proj}.ns.Right.finish") == _EXACT
            assert f"{proj}.ns.Wrong.finish" not in nsc


def test_js_ts_scoped_returns_and_type_value_namespaces(temp_repo: Path) -> None:
    vp = """\
export class Product { finish() { return 0; } }
export function f() {
  class Product { finish() { return 1; } }
  class Other { finish() { return 2; } }
  class Builder { make(Product) { return new Product(); } use() { return this.make(Other).finish(); } }
  return new Builder();
}
export class Top { make(Product) { return new Product(); } use() { return this.make(Top).finish(); } }
"""
    edges = _run(
        temp_repo / "scp",
        {
            "fn.ts": """\
export class Product { finish() { return 0; } }
export class Shared { finish() { return 2; } }
export function f() {
  class Product { finish() { return 1; } }
  class Builder {
    make(): Product { return new Product(); }
    use() { return this.make().finish(); }
    makeShared(): Shared { return new Shared(); }
    useShared() { return this.makeShared().finish(); }
  }
  class Inferred {
    make() { return new Product(); }
    use() { return this.make().finish(); }
    makeShared() { return new Shared(); }
    useShared() { return this.makeShared().finish(); }
  }
  return [new Builder(), new Inferred()];
}
export class Generic<Product> { make(): Product { return this.make(); } use() { return this.make().finish(); } }
""",
            "fn_js.js": """\
export class Product { finish() { return 0; } }
export class Shared { finish() { return 2; } }
export function f() {
  class Product { finish() { return 1; } }
  class Inferred {
    make() { return new Product(); }
    use() { return this.make().finish(); }
    makeShared() { return new Shared(); }
    useShared() { return this.makeShared().finish(); }
  }
  return new Inferred();
}
""",
            "ns.ts": """\
export class Product { finish() { return 0; } }
export namespace N {
  export class Product { finish() { return 1; } }
  export class Builder { make(): Product { return new Product(); } use() { return this.make().finish(); } }
  export class Inferred { make() { return new Product(); } use() { return this.make().finish(); } }
}
""",
            "vp.ts": vp.replace("make(Product)", "make(Product: any)"),
            "vp_js.js": vp,
            "tv.ts": """\
export class Product { finish() { return 0; } }
export function withConst() { const Product = 0; class Builder { make(): Product { return undefined as any; } use() { return this.make().finish(); } } return [Product, new Builder()]; }
export function withFunction() { function Product() { return 0; } class Builder { make(): Product { return undefined as any; } use() { return this.make().finish(); } } return [Product, new Builder()]; }
""",
        },
        skip_if_missing="typescript",
    )
    for caller, exp, mod_lvl in (
        ("scp.fn.f.Builder.use", "scp.fn.f.Product.finish", "scp.fn.Product.finish"),
        ("scp.fn.f.Inferred.use", "scp.fn.f.Product.finish", "scp.fn.Product.finish"),
        (
            "scp.fn_js.f.Inferred.use",
            "scp.fn_js.f.Product.finish",
            "scp.fn_js.Product.finish",
        ),
        ("scp.ns.N.Builder.use", "scp.ns.N.Product.finish", "scp.ns.Product.finish"),
        ("scp.ns.N.Inferred.use", "scp.ns.N.Product.finish", "scp.ns.Product.finish"),
    ):
        c = _callees(edges, caller)
        assert mod_lvl not in c, caller
        assert c.get(exp) == _EXACT, caller
    for caller, exp in (
        ("scp.fn.f.Builder.useShared", "scp.fn.Shared.finish"),
        ("scp.fn.f.Inferred.useShared", "scp.fn.Shared.finish"),
        ("scp.fn_js.f.Inferred.useShared", "scp.fn_js.Shared.finish"),
    ):
        assert _callees(edges, caller).get(exp) == _EXACT, caller
    assert not {
        c for c in _callees(edges, "scp.fn.Generic.use") if c.endswith(".finish")
    }
    for mod in ("scp.vp", "scp.vp_js"):
        for caller in ("f.Builder.use", "Top.use"):
            assert not {
                c for c in _callees(edges, f"{mod}.{caller}") if c.endswith(".finish")
            }
    for fn in ("withConst", "withFunction"):
        assert (
            _callees(edges, f"scp.tv.{fn}.Builder.use").get("scp.tv.Product.finish")
            == _EXACT
        )
