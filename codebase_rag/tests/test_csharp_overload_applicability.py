# Issue #2619, review of PR 2814: ranking C# overloads by argument types must
# not bind a call more wrongly than the arity walk it refines did. Each case
# below is one Greptile reproduced against the PR, with the overload C#
# itself selects, and negatives for the cases ranking already got right.
from __future__ import annotations

import os
from pathlib import Path
from typing import NamedTuple
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.checkout_state import state_file
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.csharp import graph_facts
from codebase_rag.tests.conftest import create_and_run_updater, get_relationships
from evals.cgr_graph import _StatefulIngestor

PROJECT = "applic"


SKIP = "c_sharp"


def _calls(
    source: str, temp_repo: Path, mock_ingestor: MagicMock
) -> dict[str, set[str]]:
    # Each `Use` method's CALLS targets, by the caller's leaf.
    root = temp_repo / PROJECT
    root.mkdir()
    (root / "F.cs").write_text(source, encoding="utf-8")
    create_and_run_updater(root, mock_ingestor, skip_if_missing=SKIP)
    found: dict[str, set[str]] = {}
    for c in get_relationships(mock_ingestor, cs.RelationshipType.CALLS):
        caller, callee = str(c.args[0][2]), str(c.args[2][2])
        if ".Use." in caller:
            leaf = caller.split(".Use.", 1)[1]
            found.setdefault(leaf, set()).add(callee.split(f"{PROJECT}.F.", 1)[1])
    return found


PARAMS_CS = """\
namespace P;
public class C {
    public void M(params int[] xs) { }
    public void M(object x) { }
}
public class Use {
    public void One() { var c = new C(); c.M(1); }
    public void Two() { var c = new C(); c.M(1, 2); }
    public void Text() { var c = new C(); c.M("s"); }
}
"""


class TestAParamsOverloadCompetesInItsExpandedForm:
    def test_one_int_binds_params_int_over_boxing_to_object(
        self, temp_repo: Path, mock_ingestor: MagicMock
    ) -> None:
        # `1` binds `int` exactly in the expanded form, and only converts
        # to `object`: C# picks `M(params int[])`.
        calls = _calls(PARAMS_CS, temp_repo, mock_ingestor)
        assert calls["One"] == {"P.C.M(int[])"}, calls


NAMESPACES_CS = """\
namespace A { public class Base { } public class Widget : Base { } }
namespace B { public class Widget { } }
namespace N {
  public class Dispatch { public void M(A.Base x) { } public void M(B.Widget x) { } }
  public class Use {
    public void FromA() { new Dispatch().M(new A.Widget()); }
    public void FromB() { new Dispatch().M(new B.Widget()); }
  }
}
"""


class TestAQualifiedTypeIsNotItsSimpleName:
    def test_another_namespaces_widget_is_not_the_arguments_type(
        self, temp_repo: Path, mock_ingestor: MagicMock
    ) -> None:
        # `A.Widget` converts to `A.Base`; `B.Widget` is another type that
        # only shares its simple name.
        calls = _calls(NAMESPACES_CS, temp_repo, mock_ingestor)
        assert calls["FromA"] == {"N.Dispatch.M(A.Base)"}, calls


CLOSED_CS = """\
namespace R;
public interface IRun<T> { void Go(T x); }
public class Runner : IRun<int>, IRun<string> {
    void IRun<int>.Go(int x) { }
    void IRun<string>.Go(string x) { }
}
public interface IOne<T> { void Go(T x); }
public class One : IOne<int> { void IOne<int>.Go(int x) { } }
public class Use {
    public void Ints(IRun<int> r) { r.Go(1); }
    public void Texts(IRun<string> r) { r.Go("s"); }
    public void Single(IOne<int> r) { r.Go(1); }
}
"""


class TestTwoClosingsOfOneInterfaceKeepTheirBodies:
    def test_no_receiver_runs_the_other_closings_body(
        self, temp_repo: Path, mock_ingestor: MagicMock
    ) -> None:
        # Which closing an `IRun<...>` receiver has is not known where the
        # sole implementer's body is added, so neither body is guessed.
        calls = _calls(CLOSED_CS, temp_repo, mock_ingestor)
        assert "R.Runner.IRun<int>#Go(int)" not in calls["Texts(IRun<string>)"], calls
        assert "R.Runner.IRun<string>#Go(string)" not in calls["Ints(IRun<int>)"], calls
        assert calls["Texts(IRun<string>)"] == {"R.IRun.Go(T)"}, calls
        assert calls["Ints(IRun<int>)"] == {"R.IRun.Go(T)"}, calls


IMPLICIT_CS = """\
namespace I;
public class Target { }
public class Source { public static implicit operator Target(Source s) => new Target(); }
public class Wanted { public static implicit operator Wanted(Given g) => new Wanted(); }
public class Given { }
public class Cast { }
public class Narrow { public static explicit operator Cast(Narrow n) => new Cast(); }
public class Plain { }
public class Demo {
    public void M(Target t) { }
    public void M(Wanted w) { }
    public void M(Cast c) { }
    public void M(object o) { }
}
public class Use {
    public void FromSource() { new Demo().M(new Source()); }
    public void FromGiven() { new Demo().M(new Given()); }
    public void FromNarrow() { new Demo().M(new Narrow()); }
    public void FromPlain() { new Demo().M(new Plain()); }
}
"""


class TestAUserDefinedImplicitConversionApplies:
    def test_an_operator_on_the_source_converts_to_its_target(
        self, temp_repo: Path, mock_ingestor: MagicMock
    ) -> None:
        calls = _calls(IMPLICIT_CS, temp_repo, mock_ingestor)
        assert calls["FromSource"] == {"I.Demo.M(Target)"}, calls

    def test_an_explicit_operator_or_none_leaves_only_object(
        self, temp_repo: Path, mock_ingestor: MagicMock
    ) -> None:
        # Negative: an explicit operator needs a cast, and an unrelated
        # class converts to nothing but `object`.
        calls = _calls(IMPLICIT_CS, temp_repo, mock_ingestor)
        assert calls["FromNarrow"] == {"I.Demo.M(object)"}, calls
        assert calls["FromPlain"] == {"I.Demo.M(object)"}, calls


GENERIC_EXPLICIT_CS = """\
namespace Ge;
using System;
public interface IRen { void M<T>(T x); }
public class Renamed : IRen { void IRen.M<U>(U x) { } public void M<T>(T x) { } }
public interface IJ { void M<T>(T x); }
public class Spelled : IJ { void IJ.M<T>(T x) { } public void M<T>(T x) { } }
public interface IK { void M<T>(T x); }
public class Alone : IK { void IK.M<U>(U x) { } }
public interface IL { void M<T>(T x); void M<T>(T[] x); }
public class Shaped : IL { void IL.M<U>(U x) { } void IL.M<U>(U[] x) { } }
public interface IC { void M<T>(T x) where T : IComparable<T>; }
public class Bounded : IC { void IC.M<U>(U x) { } }
public class Use {
    public void Rename(IRen i) { i.M(1); }
    public void Spell(IJ i) { i.M(1); }
    public void Lone(IK i) { i.M(1); }
    public void Shape(IL i) { i.M(1); }
    public void Bound(IC i) { i.M(1); }
}
"""


class TestAnInterfaceCallRunsAnExplicitGenericBody:
    def test_a_renamed_type_parameter_still_names_the_explicit_body(
        self, temp_repo: Path, mock_ingestor: MagicMock
    ) -> None:
        calls = _calls(GENERIC_EXPLICIT_CS, temp_repo, mock_ingestor)
        assert calls["Rename(IRen)"] == {"Ge.IRen.M(T)", "Ge.Renamed.IRen#M(U)"}, calls
        assert calls["Lone(IK)"] == {"Ge.IK.M(T)", "Ge.Alone.IK#M(U)"}, calls


GENERIC_TWIN_CS = """\
namespace N;
public interface IRun { void Go(int x); }
public interface IRun<T> { void Go(T x); }
public interface IWalk { void Go(int x); }
public interface IWalk<T> { void Go(T x); }
public interface IStop { void Go(int x); }
public interface IStop<T> { void Go(T x); }
public class Both : IRun, IRun<int> { void IRun.Go(int x) { } void IRun<int>.Go(int x) { } }
public class Gen : IWalk<int> { void IWalk<int>.Go(int x) { } }
public class Plain : IStop { void IStop.Go(int x) { } }
public class Use {
    public void One(IRun r) { r.Go(1); }
    public void Two(IRun<int> r) { r.Go(1); }
    public void Gw(IWalk<int> w) { w.Go(1); }
    public void Pw(IWalk w) { w.Go(1); }
    public void Ps(IStop s) { s.Go(1); }
    public void Gs(IStop<int> s) { s.Go(1); }
}
"""


class TestAGenericInterfaceIsNotItsNonGenericNamesake:
    def test_each_body_links_to_its_own_interface(
        self, temp_repo: Path, mock_ingestor: MagicMock
    ) -> None:
        _calls(GENERIC_TWIN_CS, temp_repo, mock_ingestor)
        overrides = {
            (str(c.args[0][2]).split("applic.F.N.", 1)[1], str(c.args[2][2]))
            for c in get_relationships(mock_ingestor, cs.RelationshipType.OVERRIDES)
        }
        linked = {
            (body, parent.split("applic.F.N.", 1)[1]) for body, parent in overrides
        }
        assert linked == {
            ("Both.IRun#Go(int)", "IRun.Go(int)"),
            ("Both.IRun<int>#Go(int)", "IRun`1.Go(T)"),
            ("Gen.IWalk<int>#Go(int)", "IWalk`1.Go(T)"),
            ("Plain.IStop#Go(int)", "IStop.Go(int)"),
        }, linked

    def test_a_call_through_each_runs_its_own_body(
        self, temp_repo: Path, mock_ingestor: MagicMock
    ) -> None:
        calls = _calls(GENERIC_TWIN_CS, temp_repo, mock_ingestor)
        assert calls["One(IRun)"] == {"N.IRun.Go(int)", "N.Both.IRun#Go(int)"}, calls
        assert calls["Two(IRun<int>)"] == {
            "N.IRun`1.Go(T)",
            "N.Both.IRun<int>#Go(int)",
        }, calls


ANNOTATED_CS = """\
#nullable enable
namespace Nl;
public class Widget { }
public struct Point { }
public class Box<T> { }
public class C { public void M(Box<string> b) { } public void M(object o) { } }
public class D { public void M(string s) { } public void M(object o) { } }
public class W { public void M(Box<Widget> b) { } public void M(object o) { } }
public class A { public void M(string[] a) { } public void M(object o) { } }
public class T2 { public void M((string, int) t) { } public void M(object o) { } }
public class H { public void M(Box<string?> b) { } public void M(object o) { } }
public class E { public void M(int i) { } public void M(object o) { } }
public class G { public void M(Box<int> b) { } public void M(object o) { } }
public class P { public void M(Box<Point> b) { } public void M(object o) { } }
public class X { public void M(Box<Ext> b) { } public void M(object o) { } }
public class Use {
    public void Nested(Box<string?> b) { new C().M(b); }
    public void Top(string? s) { new D().M(s); }
    public void Class(Box<Widget?> b) { new W().M(b); }
    public void Element(string?[] a) { new A().M(a); }
    public void Tuple((string?, int) t) { new T2().M(t); }
    public void Declared(Box<string> b) { new H().M(b); }
    public void Value(int? i) { new E().M(i); }
    public void NestedValue(Box<int?> b) { new G().M(b); }
    public void NestedStruct(Box<Point?> b) { new P().M(b); }
    public void External(Box<Ext?> b) { new X().M(b); }
}
"""


def _resolved_calls(
    source: str, temp_repo: Path, mock_ingestor: MagicMock
) -> dict[str, set[tuple[str, str]]]:
    # Each `Use` method's (callee, resolution) pairs, by the caller's leaf.
    _calls(source, temp_repo, mock_ingestor)
    found: dict[str, set[tuple[str, str]]] = {}
    for c in get_relationships(mock_ingestor, cs.RelationshipType.CALLS):
        caller, callee = str(c.args[0][2]), str(c.args[2][2])
        if ".Use." in caller:
            resolution = c.kwargs.get("properties", {}).get(cs.KEY_RESOLUTION)
            found.setdefault(caller.split(".Use.", 1)[1], set()).add(
                (callee.split(f"{PROJECT}.F.", 1)[1], str(resolution))
            )
    return found


_EXACT = str(cs.EdgeResolution.EXACT)


class TestANullableReferenceAnnotationIsNoPartOfAType:
    def test_a_nested_annotation_binds_the_unannotated_overload(
        self, temp_repo: Path, mock_ingestor: MagicMock
    ) -> None:
        calls = _resolved_calls(ANNOTATED_CS, temp_repo, mock_ingestor)
        assert calls["Nested(Box<string?>)"] == {("Nl.C.M(Box<string>)", _EXACT)}
        assert calls["Class(Box<Widget?>)"] == {("Nl.W.M(Box<Widget>)", _EXACT)}
        assert calls["Element(string?[])"] == {("Nl.A.M(string[])", _EXACT)}
        assert calls["Tuple((string?, int))"] == {("Nl.T2.M((string, int))", _EXACT)}
        # The parameter's annotation is no part of it either.
        assert calls["Declared(Box<string>)"] == {("Nl.H.M(Box<string?>)", _EXACT)}

    def test_a_nullable_value_is_another_type(
        self, temp_repo: Path, mock_ingestor: MagicMock
    ) -> None:
        # Negatives: `int?` is `Nullable<int>`, which converts to no `int`,
        # and `Box<int?>` or `Box<Point?>` is no `Box<int>` or `Box<Point>`.
        calls = _resolved_calls(ANNOTATED_CS, temp_repo, mock_ingestor)
        assert ("Nl.E.M(int)", _EXACT) not in calls["Value(int?)"], calls
        assert calls["NestedValue(Box<int?>)"] == {("Nl.G.M(object)", _EXACT)}
        assert calls["NestedStruct(Box<Point?>)"] == {("Nl.P.M(object)", _EXACT)}


CALL_RESULT_CS = """\
namespace Fl;
using System.Threading.Tasks;
public class Input { public void Run() { } }
public class Output { public void Run() { } }
public class Wrapper { public Wrapper(Input i) { } }
public static class Factory {
    public static Output Make(Input i) => new Output();
    public static dynamic Any(Input i) => null;
    public static Task<Output> MakeAsync(Input i) => null;
}
public class Maker { public Output Make(Input i) => new Output(); }
public class Builder { public Builder With(int x) => this; public void Build() { } }
public class U {
    public void M(Input i) { }
    public void M(Output o) { }
    public void M(Wrapper w) { }
}
public class Use {
    public void Static() { var u = new U(); var x = Factory.Make(new Input()); u.M(x); }
    public void Instance() {
        var u = new U(); var m = new Maker(); var x = m.Make(new Input()); u.M(x);
    }
    public void Typed() { var u = new U(); Output x = Factory.Make(new Input()); u.M(x); }
    public void Plain() { var u = new U(); var x = new Input(); u.M(x); }
    public void Wrap() { var u = new U(); var x = new Wrapper(new Input()); u.M(x); }
    public void Cast(object o) { var u = new U(); var x = (Output)o; u.M(x); }
    public void As(object o) { var u = new U(); var x = o as Output; u.M(x); }
    public void Cond(bool b) {
        var u = new U(); var x = b ? Factory.Make(new Input()) : null; u.M(x);
    }
    public void Coalesce(Output p) {
        var u = new U(); var x = p ?? Factory.Make(new Input()); u.M(x);
    }
    public void Unknown() { var u = new U(); var x = Factory.Any(new Input()); u.M(x); }
    public async Task Await() {
        var u = new U(); var x = await Factory.MakeAsync(new Input()); u.M(x);
    }
    public void Receiver() { var x = Factory.Make(new Input()); x.Run(); }
    public void Fluent() { var b = new Builder().With(1); b.Build(); }
}
"""


class TestAVarLocalIsOfItsInitializersOwnType:
    def test_a_call_types_the_local_by_its_result(
        self, temp_repo: Path, mock_ingestor: MagicMock
    ) -> None:
        calls = _resolved_calls(CALL_RESULT_CS, temp_repo, mock_ingestor)
        assert ("Fl.U.M(Output)", _EXACT) in calls["Static"], calls
        assert ("Fl.U.M(Input)", _EXACT) not in calls["Static"], calls
        assert ("Fl.U.M(Output)", _EXACT) in calls["Instance"], calls
        assert ("Fl.U.M(Input)", _EXACT) not in calls["Instance"], calls
        assert ("Fl.U.M(Output)", _EXACT) in calls["Await"], calls
        assert ("Fl.U.M(Input)", _EXACT) not in calls["Await"], calls

    def test_an_initializer_of_no_known_type_binds_no_overload_exactly(
        self, temp_repo: Path, mock_ingestor: MagicMock
    ) -> None:
        # A conditional, a coalescing, and a call of an unknown result type
        # leave the local's type unknown, so the call fans out.
        calls = _resolved_calls(CALL_RESULT_CS, temp_repo, mock_ingestor)
        for caller in ("Cond(bool)", "Coalesce(Output)", "Unknown"):
            ranked = {c for c in calls[caller] if c[0].startswith("Fl.U.")}
            assert ranked, (caller, calls)
            assert all(r != _EXACT for _c, r in ranked), (caller, calls)


def _resolved_file_calls(
    files: dict[str, str], temp_repo: Path, mock_ingestor: MagicMock
) -> dict[str, set[tuple[str, str]]]:
    # `_resolved_calls` over several files: callees past their file's module.
    root = temp_repo / PROJECT
    root.mkdir()
    for rel, text in files.items():
        (root / rel).write_text(text, encoding="utf-8")
    create_and_run_updater(root, mock_ingestor, skip_if_missing=SKIP)
    found: dict[str, set[tuple[str, str]]] = {}
    for c in get_relationships(mock_ingestor, cs.RelationshipType.CALLS):
        caller, callee = str(c.args[0][2]), str(c.args[2][2])
        if caller.split("(", 1)[0].rsplit(".", 2)[-2] == "Use":
            resolution = c.kwargs.get("properties", {}).get(cs.KEY_RESOLUTION)
            found.setdefault(caller.rsplit(".Use.", 1)[1], set()).add(
                (callee.split(".", 2)[2], str(resolution))
            )
    return found


def _ranked(calls: dict[str, set[tuple[str, str]]], caller: str, owner: str) -> set:
    # A caller's edges into one class's methods.
    return {c for c in calls[caller] if c[0].startswith(owner)}


NAMED_PARAMS_CS = """\
namespace Np;
public class C {
    public void M(int x, params int[] xs) { }
    public void M(int x, object y) { }
    public void N(int x = 0, params int[] xs) { }
    public void N(int x, long y) { }
}
public class Use {
    public void Element() { new C().M(x: 1, 2); }
    public void NamedElement() { new C().N(xs: 2); }
    public void ByName() { new C().M(x: 1, y: 2); }
    public void Boxed() { new C().M(1, "s"); }
}
"""


FACTORY_RESULT_CS = """\
namespace Fr;
public class Box<T> { }
public class Holder<T> { public T Get() => default!; }
public static class F {
    public static Box<T> Make<T>(T v) => new Box<T>();
    public static T Id<T>(T v) => v;
}
public class C {
    public void M(Box<int> b) { }
    public void M(Box<string> b) { }
    public void M(object o) { }
    public void S(string s) { }
    public void S(object o) { }
    public void V(int i) { }
    public void V(object o) { }
}
public class Use {
    public void IntBox() { var b = F.Make(1); new C().M(b); }
    public void StringBox() { var b = F.Make("x"); new C().M(b); }
    public void Identity() { var s = F.Id("x"); new C().S(s); }
    public void Unbound() { var b = F.Make(Ext.Thing()); new C().M(b); }
    public void Receiver() { var h = new Holder<int>(); var v = h.Get(); new C().V(v); }
}
"""


SINGLE_TIER_CS = """\
namespace St;
public class C {
    public void M(int a, int b = 1, params int[] rest) { }
    public void M(int a, long b) { }
    public void M(long a) { }
    public void Q(int a, int b = 1) { }
    public void Q(int a) { }
    public void S(int a, params int[] xs) { }
    public void S(int a, int b = 2) { }
    public void R(params int[] xs) { }
    public void R() { }
    public void P(params int[] xs) { }
    public void P(int x, params int[] xs) { }
}
public class Use {
    public void One() { new C().M(1); }
    public void Two() { new C().M(1, 2); }
    public void Named() { new C().M(b: 2, a: 1); }
    public void Long() { new C().M(1L); }
    public void NoDefault() { new C().Q(1); }
    public void Normal() { new C().S(1); }
    public void Empty() { new C().R(); }
    public void MoreDeclared() { new C().P(1, 2, 3); }
}
"""


REF_KINDS_CS = """\
namespace Rk;
public class C {
    public void N(ref int x) { }
    public void N(long x) { }
    public void K(in int x) { }
    public void K(string s) { }
    public void O(out int x) { x = 0; }
    public void O(long x) { }
}
public class Use {
    public void Plain() { new C().N(1); }
    public void ByRef() { int r = 0; new C().N(ref r); }
    public void ByIn() { int r = 0; new C().K(in r); }
    public void InByValue() { new C().K(1); }
    public void Out() { new C().O(out var v); }
    public void OutPlain() { new C().O(1); }
}
"""


EXTENSION_RANK_FILES = {
    "A.cs": """\
namespace Ea;
public class C { public void M(int x) { } public void N(long x) { } }
public static class Ext {
    public static void M(this C c, string s) { }
    public static void M(this C c, int x) { }
    public static void N(this C c, int x) { }
    public static void K(this C c, object o) { }
    public static void K(this C c, string s) { }
}
public class Use {
    public void Text() { new C().M("s"); }
    public void Instance() { new C().M(1); }
    public void Better() { new C().N(1); }
    public void Ranked() { new C().K("s"); }
    public void Boxed() { new C().K(1); }
}
""",
    "B.cs": "namespace Eb;\npublic class C { }\n",
}


OVERRIDES_CS = """\
namespace Ov;
public class B {
    public virtual void M(object o) { }
    public void M(int x) { }
    public virtual void N(int x) { }
}
public class D : B {
    public override void M(object o) { }
    public override void N(int x) { }
    public void N(object o) { }
}
public class Use {
    public void Base() { new D().M(1); }
    public void Derived() { new D().N(1); }
    public void Override() { new D().M("s"); }
}
"""


class TestEveryExactEdgeIsTheOneRoslynRuns:
    def test_a_named_call_passes_its_positional_tail_to_params(
        self, temp_repo: Path, mock_ingestor: MagicMock
    ) -> None:
        # Greptile 4243370510: `M(x: 1, 2)` passes 2 to `params int[] xs`
        # as an int, better than boxing it to `object`.
        calls = _resolved_calls(NAMED_PARAMS_CS, temp_repo, mock_ingestor)
        assert calls["Element"] == {("Np.C.M(int, int[])", _EXACT)}, calls
        assert calls["NamedElement"] == {("Np.C.N(int, int[])", _EXACT)}, calls
        # Negatives: a name only the other overload has, and an element type
        # the argument is not.
        assert calls["ByName"] == {("Np.C.M(int, object)", _EXACT)}, calls
        assert calls["Boxed"] == {("Np.C.M(int, object)", _EXACT)}, calls

    def test_a_generic_factory_returns_its_inferred_type(
        self, temp_repo: Path, mock_ingestor: MagicMock
    ) -> None:
        # Greptile 4243370512: `Make<T>(T)` called with 1 returns a
        # `Box<int>`, which binds `M(Box<int>)`, not `M(object)`.
        calls = _resolved_calls(FACTORY_RESULT_CS, temp_repo, mock_ingestor)
        assert _ranked(calls, "IntBox", "Fr.C.") == {("Fr.C.M(Box<int>)", _EXACT)}
        assert _ranked(calls, "StringBox", "Fr.C.") == {("Fr.C.M(Box<string>)", _EXACT)}
        assert _ranked(calls, "Identity", "Fr.C.") == {("Fr.C.S(string)", _EXACT)}
        assert _ranked(calls, "Receiver", "Fr.C.") == {("Fr.C.V(int)", _EXACT)}

    def test_defaulted_and_params_overloads_compete_with_exact_arity(
        self, temp_repo: Path, mock_ingestor: MagicMock
    ) -> None:
        calls = _resolved_calls(SINGLE_TIER_CS, temp_repo, mock_ingestor)
        best = {("St.C.M(int, int, int[])", _EXACT)}
        assert calls["One"] == best, calls
        assert calls["Two"] == best, calls
        assert calls["Named"] == best, calls
        assert calls["MoreDeclared"] == {("St.C.P(int, int[])", _EXACT)}, calls
        # Negatives: C#'s tie-breaks between equally good conversions.
        assert calls["Long"] == {("St.C.M(long)", _EXACT)}, calls
        assert calls["NoDefault"] == {("St.C.Q(int)", _EXACT)}, calls
        assert calls["Normal"] == {("St.C.S(int, int)", _EXACT)}, calls
        assert calls["Empty"] == {("St.C.R", _EXACT)}, calls

    def test_an_argument_binds_only_a_parameter_of_its_mode(
        self, temp_repo: Path, mock_ingestor: MagicMock
    ) -> None:
        calls = _resolved_calls(REF_KINDS_CS, temp_repo, mock_ingestor)
        assert calls["Plain"] == {("Rk.C.N(long)", _EXACT)}, calls
        assert calls["OutPlain"] == {("Rk.C.O(long)", _EXACT)}, calls
        # Negatives: an argument passed in its parameter's mode binds it,
        # and an `in` parameter takes a value too.
        assert calls["ByRef"] == {("Rk.C.N(int)", _EXACT)}, calls
        assert calls["ByIn"] == {("Rk.C.K(int)", _EXACT)}, calls
        assert calls["InByValue"] == {("Rk.C.K(int)", _EXACT)}, calls
        assert calls["Out"] == {("Rk.C.O(int)", _EXACT)}, calls

    def test_extension_methods_are_ranked_by_their_arguments(
        self, temp_repo: Path, mock_ingestor: MagicMock
    ) -> None:
        calls = _resolved_file_calls(EXTENSION_RANK_FILES, temp_repo, mock_ingestor)
        assert calls["Text"] == {("Ea.Ext.M(C, string)", _EXACT)}, calls
        assert calls["Ranked"] == {("Ea.Ext.K(C, string)", _EXACT)}, calls
        assert calls["Boxed"] == {("Ea.Ext.K(C, object)", _EXACT)}, calls
        # Negatives: an applicable instance method wins over any extension.
        assert calls["Instance"] == {("Ea.C.M(int)", _EXACT)}, calls
        assert calls["Better"] == {("Ea.C.N(long)", _EXACT)}, calls

    def test_an_override_is_weighed_where_its_virtual_is_declared(
        self, temp_repo: Path, mock_ingestor: MagicMock
    ) -> None:
        # C# weighs `D.M(object)` as `B.M(object)`, beside `B.M(int)`; and
        # `D.N(object)`, declared in D, applies, which drops every base
        # method, `B.N(int)` that `D.N(int)` overrides included.
        calls = _resolved_calls(OVERRIDES_CS, temp_repo, mock_ingestor)
        assert calls["Base"] == {("Ov.B.M(int)", _EXACT)}, calls
        assert calls["Derived"] == {("Ov.D.N(object)", _EXACT)}, calls
        # Negative: what the virtual's place takes runs as the override.
        assert calls["Override"] == {("Ov.D.M(object)", _EXACT)}, calls


USER_OPERATOR_CS = """\
namespace Uo;
public struct S {
    public static S operator &(S a, S b) => a;
    public static S operator |(S a, S b) => a;
    public static bool operator true(S s) => true;
    public static bool operator false(S s) => false;
    public static S operator ==(S a, S b) => a;
    public static S operator !=(S a, S b) => a;
    public static S operator +(string a, S b) => b;
    public static S operator +(S a, S b) => a;
    public override bool Equals(object? o) => true;
    public override int GetHashCode() => 0;
    public void Run() { }
}
public class Cb {
    public static implicit operator bool(Cb c) => true;
}
public class K { }
public class C {
    public void M(S v) { }
    public void M(bool v) { }
    public void T(S v) { }
    public void T(string v) { }
}
public static class Ext {
    public static void X(this S v) { }
    public static void X(this bool v) { }
    public static void X(this object v) { }
}
public class Use {
    public void And() { S a = new S(); S b = new S(); new C().M(a && b); }
    public void Or() { S a = new S(); S b = new S(); new C().M(a || b); }
    public void Bools() { bool a = true; bool b = false; new C().M(a && b); }
    public void Convertible() { Cb a = new Cb(); new C().M(a && a); }
    public void Equal() { S a = new S(); S b = new S(); new C().M(a == b); }
    public void Reference() { K a = new K(); K b = new K(); new C().M(a == b); }
    public void Concat() { S a = new S(); string t = "x"; new C().T(t + a); }
    public void Literal() { S a = new S(); new C().T("x" + a); }
    public void Sum() { S a = new S(); new C().T(a + a); }
    public void Wrapped() { S a = new S(); new C().T(("x") + a); }
    public void Plain() { K a = new K(); string t = "x"; new C().T(t + a); }
    public void Receiver() { S a = new S(); S b = new S(); (a && b).X(); }
    public void Member() { S a = new S(); S b = new S(); (a & b).Run(); }
    public void Unknown() { string t = "x"; new C().T(t + Hx.Unknown()); }
}
"""


INDEXER_CS = """\
namespace Ix;
public class Left {
    public void Run() { }
}
public class Right {
    public void Run() { }
}
public class List<T> { public Right this[int i] => new Right(); }
public class Box<T> where T : new() { public T this[int i] => new T(); }
public class BoxD : Box<Right> { }
public class Two {
    public Left this[int i] => new Left();
    public Right this[string s] => new Right();
}
public class C {
    public void M(Left v) { }
    public void M(Right v) { }
}
public class Use {
    public void Own() { List<Left> xs = new List<Left>(); xs[0].Run(); }
    public void Argument() { List<Left> xs = new List<Left>(); new C().M(xs[0]); }
    public void Generic() { Box<Right> b = new Box<Right>(); b[0].Run(); }
    public void Inherited() { BoxD b = new BoxD(); b[0].Run(); }
    public void ByInt() { Two w = new Two(); w[0].Run(); }
    public void ByString() { Two w = new Two(); w["a"].Run(); }
}
"""


GENERIC_OVERRIDE_CS = """\
namespace Go;
public class Base {
    public virtual void M<T>(T x) { }
    public virtual void K<A, B>(A a, B b) { }
}
public class Derived : Base {
    public override void M<U>(U x) { }
    public override void K<B, A>(B a, A b) { }
}
public class Hider : Base {
    public new void M<U>(U x) { }
}
public class GB<T> {
    public virtual void P(T x) { }
    public virtual void Q<W>(T x, W w) { }
}
public class GD<U> : GB<U> {
    public override void P(U x) { }
    public override void Q<Z>(U x, Z w) { }
}
public class GH<U> : GB<U> {
    public new void P(U x) { }
}
public class Use {
    public void Renamed() { new Derived().M(1); }
    public void Spelled() { new Derived().M<int>(1); }
    public void Swapped() { new Derived().K(1, "s"); }
    public void Hidden() { new Hider().M(1); }
    public void Through() { new GD<int>().P(1); }
    public void HiddenThrough() { new GH<string>().P("s"); }
    public void Both() { new GD<int>().Q(1, "s"); }
}
"""


class TestOperatorsIndexersAndRenamedOverridesBindAsCSharpDoes:
    def test_a_conditional_logical_operator_is_its_user_operators_type(
        self, temp_repo: Path, mock_ingestor: MagicMock
    ) -> None:
        # Greptile 4244182212: `a && b` on a struct declaring `operator &`,
        # `true` and `false` is that struct, so `M(S)` runs, not `M(bool)`.
        calls = _resolved_calls(USER_OPERATOR_CS, temp_repo, mock_ingestor)
        assert calls["And"] == {
            ("Uo.C.M(S)", _EXACT),
            ("Uo.S.operator_&(S, S)", _EXACT),
        }, calls
        assert calls["Or"] == {
            ("Uo.C.M(S)", _EXACT),
            ("Uo.S.operator_|(S, S)", _EXACT),
        }, calls
        # Negatives: bool operands, and a type converting to bool with no
        # `operator &`, give a bool.
        assert calls["Bools"] == {("Uo.C.M(bool)", _EXACT)}, calls
        assert calls["Convertible"] == {("Uo.C.M(bool)", _EXACT)}, calls

    def test_a_first_party_list_indexes_as_its_indexer_declares(
        self, temp_repo: Path, mock_ingestor: MagicMock
    ) -> None:
        # Greptile 4244182214: the project's `List<Left>` indexes to `Right`.
        calls = _resolved_calls(INDEXER_CS, temp_repo, mock_ingestor)
        assert calls["Own"] == {
            ("Ix.Right.Run", _EXACT),
            ("Ix.List.this[](int)", _EXACT),
        }, calls
        assert calls["Argument"] == {
            ("Ix.C.M(Right)", _EXACT),
            ("Ix.List.this[](int)", _EXACT),
        }, calls

    def test_an_override_renaming_its_type_parameters_stands_in_its_place(
        self, temp_repo: Path, mock_ingestor: MagicMock
    ) -> None:
        # Greptile 4244182215: `Derived.M<U>(U)` overrides `Base.M<T>(T)`,
        # matched by position, so the inferred `d.M(1)` runs the override.
        calls = _resolved_calls(GENERIC_OVERRIDE_CS, temp_repo, mock_ingestor)
        assert calls["Renamed"] == {("Go.Derived.M(U)", _EXACT)}, calls
        assert calls["Swapped"] == {("Go.Derived.K(B, A)", _EXACT)}, calls
        # Negative: spelled type arguments bound it already.
        assert calls["Spelled"] == {("Go.Derived.M(U)", _EXACT)}, calls


CONSTRUCTED_ANCESTRY_CS = """\
namespace Ca;
public interface IBox<X> { }
public interface IDerived<Y> : IBox<Y> { }
public interface IOut<out X> { }
public class Animal { }
public class Cat : Animal { }
public class Box : IBox<int> { }
public class Two : IBox<int>, IBox<string> { }
public class Base<Z> { }
public class Der : Base<int>, IDerived<string> { }
public class OutCat : IOut<Cat> { }
public class OutInt : IOut<int> { }
public class C {
    public void M(IBox<string> b) { }
    public void M(object o) { }
    public void N(IBox<int> b) { }
    public void N(IBox<string> b) { }
    public void B(Base<string> b) { }
    public void B(object o) { }
    public void V(IOut<Animal> v) { }
    public void V(object o) { }
}
public static class Ext {
    public static void X(this IBox<string> b) { }
    public static void X(this object o) { }
}
public class Use {
    public void Mismatched() { Bounded<Box>(); }
    public void Through() { Derived<Der>(); }
    public void ClassBound() { Based<Base<int>>(); }
    public void Nested() { Inner<Box2, string>(); }
    public void ValueVariance() { Valued<OutInt>(); }
    public void Implemented() { new C().M(new Box()); }
    public void Twice() { new C().M(new Two()); }
    public void Inherited() { new C().M(new Der()); }
    public void TieBreak() { new C().N(new Box()); }
    public void Variant() { new C().V(new OutCat()); }
    public void Invariant() { new C().V(new OutInt()); }
    public void ClassReceiver() { new Two().X(); }
    public void BoxReceiver() { new Box().X(); }
    void Bounded<T>() where T : IBox<int> { T v = default!; new C().M(v); new C().N(v); v.X(); }
    void Derived<U>() where U : IDerived<string> { U v = default!; new C().M(v); v.X(); }
    void Based<B0>() where B0 : Base<int> { B0 v = default!; new C().B(v); }
    void Inner<P, Q>() where P : IBox<Q> where Q : class { P v = default!; new C().M(v); }
    void Valued<R>() where R : IOut<int> { R v = default!; new C().V(v); }
}
public class Box2 : IBox<string> { }
"""


class TestConstructedTypesConvertAsTheirClosingsDo:
    def test_a_class_converts_to_the_interfaces_it_closes(
        self, temp_repo: Path, mock_ingestor: MagicMock
    ) -> None:
        calls = _resolved_calls(CONSTRUCTED_ANCESTRY_CS, temp_repo, mock_ingestor)
        assert calls["Implemented"] == {("Ca.C.M(object)", _EXACT)}, calls
        assert calls["Twice"] == {("Ca.C.M(IBox<string>)", _EXACT)}, calls
        assert calls["Inherited"] == {("Ca.C.M(IBox<string>)", _EXACT)}, calls
        assert calls["TieBreak"] == {("Ca.C.N(IBox<int>)", _EXACT)}, calls

    def test_a_variant_interface_converts_by_its_reference_arguments(
        self, temp_repo: Path, mock_ingestor: MagicMock
    ) -> None:
        calls = _resolved_calls(CONSTRUCTED_ANCESTRY_CS, temp_repo, mock_ingestor)
        assert calls["Variant"] == {("Ca.C.V(IOut<Animal>)", _EXACT)}, calls
        assert calls["Invariant"] == {("Ca.C.V(object)", _EXACT)}, calls


CONSTRAINT_CS = """\
namespace K;
public interface IThing { }
public class Shape { }
public class Circle : Shape { }
public class Square : Shape, IThing { }
public class Person { }
public class C {
    public void M<T>(T x) where T : Person { }
    public void M(Shape s) { }
}
public class D {
    public void M<T>(T x) where T : Shape, new() { }
    public void M(Shape s) { }
}
public class E {
    public void M<T>(T x) where T : IThing { }
    public void M(Shape s) { }
}
public class Use {
    public void Violates() { var c = new C(); c.M(new Circle()); }
    public void Satisfies() { var d = new D(); d.M(new Circle()); }
    public void Unimplemented() { var e = new E(); e.M(new Circle()); }
    public void Implemented() { var e = new E(); e.M(new Square()); }
}
"""


class TestAMethodsTypeParameterConstraintsBindItsArgument:
    def test_a_violated_class_constraint_drops_the_generic_overload(
        self, temp_repo: Path, mock_ingestor: MagicMock
    ) -> None:
        # A Circle is no Person, so `M<T>` cannot take it: `M(Shape)` does.
        calls = _calls(CONSTRAINT_CS, temp_repo, mock_ingestor)
        assert calls["Violates"] == {"K.C.M(Shape)"}, calls

    def test_an_interface_the_argument_implements_keeps_the_generic(
        self, temp_repo: Path, mock_ingestor: MagicMock
    ) -> None:
        # Negative: a Square implements IThing, and T := Square is exact.
        calls = _calls(CONSTRAINT_CS, temp_repo, mock_ingestor)
        assert calls["Implemented"] == {"K.E.M(T)"}, calls


INCREMENTAL_LIB_CS = """\
namespace App;
public class Shape { }
public class Circle : Shape { }
public class Person { }
public class Base<T> { public void Own(T x) { } public void Own(Shape s) { } }
public class Handler : Base<Circle> { }
public class Gen {
    public void Pick<T>(T x) where T : Person { }
    public void Pick(Shape s) { }
    public void Take<T>(T x) { }
    public void Take(Shape s) { }
}
public class Target { }
public class Source { public static implicit operator Target(Source s) => new Target(); }
public class Demo { public void M(Target t) { } public void M(object o) { } }
public interface IValidator<T> { int Validate(T x); int Validate(string s); }
public class PersonValidator : IValidator<Person> {
    public int Validate(Person p) => 1;
    public int Validate(string s) => 2;
}
public class OtherValidator : IValidator<Person> {
    public int Validate(Person p) => 3;
    public int Validate(string s) => 4;
}
"""


INCREMENTAL_USE_CS = """\
namespace App;
public class Use {
    public void Run() {
        new Handler().Own(new Circle());
        new Gen().Pick(new Circle());
        new Gen().Take(new Circle());
        new Demo().M(new Source());
    }
    public int Check(IValidator<Person> v) { return v.Validate(new Person()); }
}
"""


def _index(store: _StatefulIngestor, root: Path, force: bool) -> GraphUpdater:
    parsers, queries = load_parsers()
    updater = GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name="proj",
    )
    updater.run(force=force)
    return updater


def _run_calls(store: _StatefulIngestor) -> set[tuple[str, str]]:
    return {
        (str(edge[4]), str(props.get(cs.KEY_RESOLUTION)))
        for edge, props in store.edge_props.items()
        if edge[2] == cs.RelationshipType.CALLS.value
        and str(edge[1]).startswith("proj.Use.App.Use.")
    }


@pytest.fixture
def indexed(temp_repo: Path) -> tuple[Path, _StatefulIngestor]:
    pytest.importorskip("tree_sitter_c_sharp")
    root = temp_repo / "proj"
    root.mkdir()
    (root / "Lib.cs").write_text(INCREMENTAL_LIB_CS, encoding="utf-8")
    (root / "Use.cs").write_text(INCREMENTAL_USE_CS, encoding="utf-8")
    store = _StatefulIngestor()
    _index(store, root, force=True)
    return root, store


class TestAnIncrementalRunRanksOverloadsAsAFreshIndexDoes:
    def test_an_edited_caller_binds_as_the_fresh_index_did(
        self, indexed: tuple[Path, _StatefulIngestor]
    ) -> None:
        # Only `Use.cs` is re-parsed: the class and interface generic shapes,
        # the method type parameters and their constraints, and the
        # conversion operator of the unchanged `Lib.cs` come back from the
        # graph. (Two validators, so neither run adds a sole-implementer
        # body; TestAnEditedCallerCountsEveryImplementer covers one.)
        root, store = indexed
        fresh = _run_calls(store)
        cache_mtime = state_file(root, cs.HASH_CACHE_FILENAME).stat().st_mtime
        use = root / "Use.cs"
        use.write_text(
            INCREMENTAL_USE_CS.replace(
                "    public void Run", "    // edit\n    public void Run"
            ),
            encoding="utf-8",
        )
        os.utime(use, (cache_mtime + 1, cache_mtime + 1))

        _index(store, root, force=False)

        assert _run_calls(store) == fresh


ROUND_TRIP_CS = """\
namespace Rt;
public interface IThing { }
public class Shape { }
public interface IBox<T> : IThing { T Get(); }
public class Base<K, V> { }
public class Derived<U> : Base<string, U>, IBox<U> where U : Shape {
    public U Get() => default;
    public void A(int a, int b = 1, params int[] rest) { }
    public static void S<T, W>(T x, ref W y) where T : Shape, IThing, new() where W : class { }
    public Derived(int a = 2) { }
    public static implicit operator Shape(Derived<U> d) => null;
    public static explicit operator int(Derived<U> d) => 0;
    public override string ToString() => "";
}
public interface IFlow<in A, out B, C> { }
public struct Money { }
public readonly record struct Point(int X);
"""


def test_what_a_node_stores_rebuilds_what_the_parse_recorded(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # Rehydration reads back exactly the tables a parse fills, for every C#
    # method and type the parse records them for.
    root = temp_repo / PROJECT
    root.mkdir()
    (root / "Rt.cs").write_text(ROUND_TRIP_CS, encoding="utf-8")
    updater = create_and_run_updater(root, mock_ingestor, skip_if_missing=SKIP)
    processor = updater.factory.definition_processor
    stored = {
        c.args[1][cs.KEY_QUALIFIED_NAME]: (c.args[0], c.args[1])
        for c in mock_ingestor.ensure_node_batch.call_args_list
        if c.args[0]
        in (cs.NodeLabel.METHOD, cs.NodeLabel.CLASS, cs.NodeLabel.INTERFACE)
    }
    conversions: dict[str, list[tuple[str, str]]] = {}
    for qn, (label, props) in stored.items():
        if label != cs.NodeLabel.METHOD:
            shape = graph_facts.type_shape(props)
            assert shape == processor.csharp_generic_shapes.get(qn), qn
            continue
        call_shape = graph_facts.method_call_shape(props)
        assert call_shape == processor.csharp_call_shapes[qn], qn
        if (conversion := graph_facts.method_conversion(props)) is not None:
            owner = qn.split("(", 1)[0].rpartition(".")[0]
            conversions.setdefault(owner, []).append(conversion)
    assert conversions == processor.csharp_implicit_conversions
    # What the fixture exercises is stored: an implicit operator, never the
    # explicit one, and a method's `where` clauses.
    assert conversions == {f"{PROJECT}.Rt.Rt.Derived": [("Derived<U>", "Shape")]}
    constrained = {
        qn for qn, shape in processor.csharp_call_shapes.items() if shape.constraints
    }
    assert constrained == {f"{PROJECT}.Rt.Rt.Derived.S(T, W)"}, constrained
    # How each parameter is passed, and an override, are stored too.
    call_shapes = processor.csharp_call_shapes
    assert call_shapes[f"{PROJECT}.Rt.Rt.Derived.S(T, W)"].modes == ("", "ref")
    assert {qn for qn, shape in call_shapes.items() if shape.overrides} == {
        f"{PROJECT}.Rt.Rt.Derived.ToString"
    }
    # A variant interface's variances and a value type are stored too.
    shapes = processor.csharp_generic_shapes
    assert shapes[f"{PROJECT}.Rt.Rt.IFlow"].variances == ("in", "out", "")
    assert {qn for qn, shape in shapes.items() if shape.value_type} == {
        f"{PROJECT}.Rt.Rt.Money",
        f"{PROJECT}.Rt.Rt.Point",
    }


VARIANCE_CS = """\
namespace Va;
using System.Collections.Generic;
public interface IBox<out X> { }
public interface IPlain<X> { }
public interface ICmp<in X> { }
public class Box<X> { }
public class Person { }
public class Employee : Person { }
public class Circle { }
public struct Money { }
public class Cash { }
public class C {
    public void M<T>(IBox<T> a, IBox<T> b) { }
    public void M(object a, object b) { }
}
public class P {
    public void M<T>(IPlain<T> a, IPlain<T> b) { }
    public void M(object a, object b) { }
}
public class K {
    public void M<T>(ICmp<T> a, ICmp<T> b) { }
    public void M(object a, object b) { }
}
public class B {
    public void M<T>(Box<T> a, Box<T> b) { }
    public void M(object a, object b) { }
}
public class E {
    public void M<T>(IEnumerable<T> a, IEnumerable<T> b) { }
    public void M(object a, object b) { }
}
public class Use {
    public void Covariant() { IBox<Employee> e = null; IBox<Person> p = null; new C().M(e, p); }
    public void Unrelated() { IBox<Circle> c = null; IBox<Person> p = null; new C().M(c, p); }
    public void Values() { IBox<int> i = null; IBox<long> l = null; new C().M(i, l); }
    public void Struct() { IBox<Money> m = null; IBox<object> o = null; new C().M(m, o); }
    public void Reference() { IBox<Cash> m = null; IBox<object> o = null; new C().M(m, o); }
    public void Invariant() { IPlain<Employee> e = null; IPlain<Person> p = null; new P().M(e, p); }
    public void Contravariant() { ICmp<Person> p = null; ICmp<Employee> e = null; new K().M(p, e); }
    public void Opposed() { ICmp<Circle> c = null; ICmp<Person> p = null; new K().M(c, p); }
    public void Exact() { Box<Employee> e = null; Box<Person> p = null; new B().M(e, p); }
    public void Framework() { IEnumerable<Employee> e = null; IEnumerable<Person> p = null; new E().M(e, p); }
    public void Lists() { new E().M(new List<Employee>(), new List<Person>()); }
}
"""


class TestAVariantTypeArgumentBoundsItsParameter:
    def test_covariant_arguments_fix_their_common_base(
        self, temp_repo: Path, mock_ingestor: MagicMock
    ) -> None:
        # T := Person: an IBox<Employee> is an IBox<Person>.
        calls = _calls(VARIANCE_CS, temp_repo, mock_ingestor)
        assert calls["Covariant"] == {"Va.C.M(IBox<T>, IBox<T>)"}, calls

    def test_contravariant_arguments_fix_their_common_derived_type(
        self, temp_repo: Path, mock_ingestor: MagicMock
    ) -> None:
        # T := Employee: an ICmp<Person> is an ICmp<Employee>.
        calls = _calls(VARIANCE_CS, temp_repo, mock_ingestor)
        assert calls["Contravariant"] == {"Va.K.M(ICmp<T>, ICmp<T>)"}, calls


CONSTANT_CS = """\
namespace Lc;
public class C { public void M(byte b) { } public void M(long l) { } }
public class S { public void M(sbyte b) { } public void M(long l) { } }
public class U { public void M(uint u) { } public void M(long l) { } }
public class K { public const int Big = 300; }
public class Use {
    public void Large() { var c = new C(); c.M(300); }
    public void Fits() { new C().M(255); }
    public void Over() { new C().M(256); }
    public void Hex() { new C().M(0x100); }
    public void Suffixed() { new C().M(300L); }
    public void NegativeUnsigned() { new U().M(-1); }
    public void NegativeSigned() { new S().M(-1); }
    public void ConstantField() { new C().M(K.Big); }
}
"""


class TestAConstantConvertsToANarrowerTypeOnlyWhenItFits:
    def test_a_constant_field_of_the_callers_file_passes_its_value(
        self, temp_repo: Path, mock_ingestor: MagicMock
    ) -> None:
        # The ground-truth harness for PR 2814: `K.Big` is 300, read off its
        # declaration in the caller's file, and no byte.
        calls = _calls(CONSTANT_CS, temp_repo, mock_ingestor)
        assert calls["ConstantField"] == {"Lc.C.M(long)"}, calls


INFERRED_ACROSS_CS = """\
namespace Gi;
public class Box<X> { }
public class Person { }
public class Employee : Person { }
public class Circle { }
public class Pairs {
    public void M<T>(Box<T> a, Box<T> b) { }
    public void M(object a, object b) { }
}
public class Bounded {
    public void M<T>(Box<T> b) where T : Person { }
    public void M(object o) { }
}
public class Use {
    public void Split() { new Pairs().M(new Box<int>(), new Box<string>()); }
    public void Same() { new Pairs().M(new Box<int>(), new Box<int>()); }
    public void Breaks() { new Bounded().M(new Box<Circle>()); }
    public void Meets() { new Bounded().M(new Box<Employee>()); }
}
"""


class TestATypeParameterIsInferredOnceForEveryArgument:
    def test_arguments_fixing_two_types_bind_object(
        self, temp_repo: Path, mock_ingestor: MagicMock
    ) -> None:
        calls = _calls(INFERRED_ACROSS_CS, temp_repo, mock_ingestor)
        assert calls["Split"] == {"Gi.Pairs.M(object, object)"}, calls

    def test_arguments_fixing_one_type_bind_the_generic(
        self, temp_repo: Path, mock_ingestor: MagicMock
    ) -> None:
        # Negative: T := int fits both.
        calls = _calls(INFERRED_ACROSS_CS, temp_repo, mock_ingestor)
        assert calls["Same"] == {"Gi.Pairs.M(Box<T>, Box<T>)"}, calls


class _Case(NamedTuple):
    lib: str
    use: str
    expected: frozenset[str]


_USE = "using L;\nnamespace U;\n{extra}public class Use {{ public void Run() {{ {call} }} }}\n"


def _use(call: str, extra: str = "") -> str:
    return _USE.format(call=call, extra=extra)


_PAIR = "public void M(object o) { }"


LIB_MS = "namespace L; public class C { public void M(int i) { } public void M(string s) { } }"


SHADOW_USE = (
    "using L;\nnamespace U;\npublic class Holder {{ public string Value; }}\n"
    "public class K {{ public static int Value; }}\n"
    "public class Use {{ {member} public void Run() {{ {run} }} }}\n"
)


SCOPE_USE = (
    "using L;\nnamespace U;\n"
    "public class Owner {{ {owner} public class Holder {{ public string Value; }} }}\n"
    "public class Use : Owner {{ {use} public class Holder {{ public int Value; }} "
    "public void Run() {{ {run} }} }}\n"
)


INVARIANT_CASES: dict[str, _Case] = {
    "score-alias": _Case(
        "namespace L; public class Box<X> { }\n"
        f"public class C {{ public void M(Box<System.Int32> b) {{ }} {_PAIR} }}",
        _use("new C().M(new Box<int>());"),
        frozenset({"C.M(Box<System.Int32>)"}),
    ),
    "arity-to-extension": _Case(
        "namespace L; public class C { public void Foo(int x) { } }\n"
        "public static class CExt { public static void Foo(this C c, string s) { } }",
        _use('new C().Foo("x");'),
        frozenset({"CExt.Foo(C, string)"}),
    ),
    "shape-nullable-value-local": _Case(
        "namespace L; public class Widget { }\n"
        "public class C { public void M((Widget, int) t) { } "
        "public void M((Widget, int)? t) { } }",
        _use("(Widget, int)? t = null; new C().M(t);"),
        frozenset({"C.M((Widget, int)?)"}),
    ),
    "explicit-generic": _Case(
        "namespace L; public interface IRun<T> { void Go(T x); }\n"
        "public class Runner : IRun<int> { void IRun<int>.Go(int x) { } }",
        "using L;\nnamespace U;\npublic class Use { public void Run(IRun<int> r) { r.Go(1); } }\n",
        frozenset({"IRun.Go(T)", "Runner.IRun<int>#Go(int)"}),
    ),
    "open-bound": _Case(
        "namespace L; using System.Collections.Generic;\n"
        "public class Box<X> { } public class Ints : Box<int> { }\n"
        "public class C { public void M<T, V>(T x, V y) where T : Box<List<V>> { } "
        "public void M(object o, object p) { } }",
        _use("new C().M(new Ints(), 1);"),
        frozenset({"C.M(object, object)"}),
    ),
    "variance-delegate-neg": _Case(
        "namespace L; public class Person { } public class Employee : Person { }\n"
        "public delegate void Handler<in X>(X x);\n"
        "public class C { public void M<T>(Handler<T> a, Handler<T> b) { } "
        "public void M(object a, object b) { } }",
        _use("Handler<Person> p = null; Handler<Employee> e = null; new C().M(p, e);"),
        frozenset({"C.M(Handler<T>, Handler<T>)", "C.M(object, object)"}),
    ),
    "rank-fixed-common-base": _Case(
        "namespace L; public class Shape { } public class Circle : Shape { }\n"
        "public class C { public void M<T>(T a, T b) { } "
        "public void M(Shape a, Shape b) { } }",
        _use("new C().M(new Circle(), new Shape());"),
        frozenset({"C.M(Shape, Shape)"}),
    ),
    "literal-typed-by-value": _Case(
        "namespace L; public class C { public void M(int i) { } "
        "public void M(long l) { } }",
        _use("new C().M(3000000000);"),
        frozenset({"C.M(long)"}),
    ),
    "operator-nullable-struct": _Case(
        "namespace L; public struct Tgt { public static implicit operator Tgt(int i) => default; }\n"
        f"public class C {{ public void M(Tgt? t) {{ }} {_PAIR} }}",
        _use("new C().M(1);"),
        frozenset({"C.M(Tgt)"}),
    ),
    "shadow-property": _Case(
        LIB_MS,
        SHADOW_USE.format(
            member="public Holder K { get; set; }", run="new C().M(K.Value);"
        ),
        frozenset({"C.M(string)"}),
    ),
    "scope-this-inherited-field": _Case(
        LIB_MS,
        SCOPE_USE.format(
            owner="public Holder K;", use="", run="new C().M(this.K.Value);"
        ),
        frozenset({"C.M(string)"}),
    ),
    "constraint-class-value": _Case(
        "namespace L; public class C { public void M<T>(T x) where T : class { } "
        "public void M(object o) { } }",
        _use("new C().M(1);"),
        frozenset({"C.M(object)"}),
    ),
}


class _OverrideCase(NamedTuple):
    lib: str
    use: str
    pair: tuple[str, str]
    linked: bool
    # Further files, by path under the project, for chains across files.
    more: tuple[tuple[str, str], ...] = ()
    # Where `lib` is written, when a directory must fold its namespace.
    lib_path: str = "Lib.cs"


SWAPPED_LIB = (
    "namespace L; public interface I { void M<A, B>(A a, B b); "
    "void M<A, B>(B b, A a); }\n"
    "public class Impl : I { void I.M<X, Y>(Y b, X a) { } "
    "void I.M<X, Y>(X a, Y b) { } }"
)


OVERRIDE_CASES: dict[str, _OverrideCase] = {
    "override-alias": _OverrideCase(
        "namespace L; using System.Collections.Generic;\n"
        "public class Base<T> { public virtual void Put(List<T> x) { } "
        "public virtual void Put(List<string> x) { } }\n"
        "public class D : Base<System.Int32> { public override void Put(List<int> x) { } }",
        _use(""),
        ("D.Put(List<int>)", "Base.Put(List<T>)"),
        True,
    ),
    "override-generic": _OverrideCase(
        "namespace L; using System.Collections.Generic;\n"
        "public class Base<T> { public virtual void Put(List<T> x) { } "
        "public virtual void Put(List<string> x) { } }\n"
        "public class D : Base<int> { public override void Put(List<int> x) { } }",
        _use(""),
        ("D.Put(List<int>)", "Base.Put(List<T>)"),
        True,
    ),
    "override-renamed-swapped": _OverrideCase(
        SWAPPED_LIB, _use(""), ("Impl.I#M(Y, X)", "I.M(B, A)"), True
    ),
    "override-chain": _OverrideCase(
        "namespace A; public class Widget { }\n"
        "public class Base<T> { public virtual void Put(T x) { } }",
        "using A; using B; using C;\nnamespace U;\npublic class Widget { }\n"
        "public class D : Mid2 { public override void Put(C.Widget x) { } }\n"
        "public class Use { }\n",
        ("D.Put(C.Widget)", "Base.Put(T)"),
        True,
        (
            (
                "Mid.cs",
                "using A;\nnamespace B;\npublic class Widget { }\n"
                "public class Mid<X> : Base<X> { }",
            ),
            (
                "Mid2.cs",
                "using B;\nnamespace C;\npublic class Widget { }\n"
                "public class Mid2 : Mid<Widget> { }",
            ),
        ),
    ),
    "override-array": _OverrideCase(
        "namespace L; public class Widget { }\n"
        "public class Base<T> { public virtual void Put(T x) { } "
        "public virtual void Put(T[] xs) { } }\n"
        "public class D : Base<Widget> { public override void Put(Widget[] xs) { } }",
        _use(""),
        ("D.Put(Widget[])", "Base.Put(T[])"),
        True,
    ),
    "override-custom-predefined": _OverrideCase(
        "namespace L; public struct Int32 { } public class Box<X> { }\n"
        "public class Base<T> { public virtual void Put(Box<int> x) { } "
        "public virtual void Put(Box<T> x) { } }\n"
        "public class D : Base<Int32> { public override void Put(Box<Int32> x) { } }",
        _use(""),
        ("D.Put(Box<Int32>)", "Base.Put(Box<T>)"),
        True,
    ),
}


def _leaf_pair(qn: str) -> str:
    # `proj.Lib.L.C.M(Box<int>)` -> `C.M(Box<int>)`.
    head, paren, params = qn.partition("(")
    return ".".join(head.rsplit(".", 2)[-2:]) + paren + params


def _index_pair(
    temp_repo: Path,
    mock_ingestor: MagicMock,
    lib: str,
    use: str,
    more: tuple[tuple[str, str], ...] = (),
    lib_path: str = "Lib.cs",
) -> None:
    root = temp_repo / PROJECT
    root.mkdir()
    for rel, text in ((lib_path, lib), ("Use.cs", use), *more):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text, encoding="utf-8")
    create_and_run_updater(root, mock_ingestor, skip_if_missing=SKIP)


def test_passing_modes_separate_hiding_and_override_signatures(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # `Derived.M(ref int)` does not hide `Base.M(int)`, so `new Derived().M(1)`
    # must bind `Base.M(int)` rather than falling through to an extension; an
    # `override V(ref int)` stands only for `Mid.V(ref int)`, leaving
    # `Base.V(int)` reachable for a by-value call; and a generic `G<T>(int)`
    # does not hide non-generic `Base.G(int)` (Greptile, PR #2814).
    source = """\
namespace Pm;
public class Base {
    public void M(int x) { }
    public virtual void V(int x) { }
    public void H(int x) { }
    public void G(int x) { }
}
public class Mid : Base {
    public virtual void V(ref int x) { }
}
public class Derived : Mid {
    public void M(ref int x) { }
    public override void V(ref int x) { }
    public new void H(int x) { }
    public void G<T>(int x) { }
}
public static class Exts {
    public static void M(this Derived d, int x) { }
}
public class Use {
    public void ByVal() { new Derived().M(1); }
    public void ByRef() { int n = 0; new Derived().M(ref n); }
    public void VirtVal() { new Derived().V(1); }
    public void VirtRef() { int n = 0; new Derived().V(ref n); }
    public void Hidden() { new Derived().H(1); }
    public void NonGeneric() { new Derived().G(1); }
    public void Generic() { new Derived().G<string>(1); }
}
"""
    calls = _resolved_calls(source, temp_repo, mock_ingestor)
    assert calls["ByVal"] == {("Pm.Base.M(int)", _EXACT)}, calls
    assert calls["ByRef"] == {("Pm.Derived.M(int)", _EXACT)}, calls
    assert calls["VirtVal"] == {("Pm.Base.V(int)", _EXACT)}, calls
    assert calls["VirtRef"] == {("Pm.Derived.V(int)", _EXACT)}, calls
    assert calls["Hidden"] == {("Pm.Derived.H(int)", _EXACT)}, calls
    assert calls["NonGeneric"] == {("Pm.Base.G(int)", _EXACT)}, calls
    assert calls["Generic"] == {("Pm.Derived.G(int)", _EXACT)}, calls


def test_zero_arg_rejected_generic_methods_do_not_block_or_receive_calls(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # A generic method rejected with zero arguments (uninferable type parameter
    # when optional parameters are omitted, or a violated `where` constraint on
    # a spelled type argument) must not survive with an empty fit list and
    # block extension lookup or claim the call (Greptile, PR #2814).
    source = """\
namespace Zj;
public class C {
    public void M<T>(int x = 0) { }
    public void N<T>() where T : struct { }
}
public static class Exts {
    public static void M(this C c) { }
    public static void N<T>(this C c) where T : class { }
}
public class Use {
    public void UninferableFallsToExt() { new C().M(); }
    public void SpelledHitsInstance() { new C().M<string>(); }
    public void ConstraintBrokenFallsToExt() { new C().N<string>(); }
    public void ConstraintMetHitsInstance() { new C().N<int>(); }
}
"""
    calls = _resolved_calls(source, temp_repo, mock_ingestor)
    assert calls["UninferableFallsToExt"] == {("Zj.Exts.M(C)", _EXACT)}, calls
    assert calls["SpelledHitsInstance"] == {("Zj.C.M(int)", _EXACT)}, calls
    assert calls["ConstraintBrokenFallsToExt"] == {("Zj.Exts.N(C)", _EXACT)}, calls
    assert calls["ConstraintMetHitsInstance"] == {("Zj.C.N", _EXACT)}, calls


def test_each_comparison_path_keeps_each_invariant(temp_repo: Path) -> None:
    for idx, case in enumerate(sorted(INVARIANT_CASES)):
        lib, use, expected = INVARIANT_CASES[case]
        case_repo = temp_repo / f"inv_{idx}"
        case_repo.mkdir()
        mock_ingestor = MagicMock()
        _index_pair(case_repo, mock_ingestor, lib, use)
        targets = {
            _leaf_pair(str(c.args[2][2]))
            for c in get_relationships(mock_ingestor, cs.RelationshipType.CALLS)
            if ".Use.Run" in str(c.args[0][2])
        }
        assert targets == expected, (case, targets)


def test_each_override_path_keeps_each_invariant(temp_repo: Path) -> None:
    for idx, case in enumerate(sorted(OVERRIDE_CASES)):
        lib, use, pair, linked, more, lib_path = OVERRIDE_CASES[case]
        case_repo = temp_repo / f"ov_{idx}"
        case_repo.mkdir()
        mock_ingestor = MagicMock()
        _index_pair(case_repo, mock_ingestor, lib, use, more, lib_path)
        overrides = {
            (_leaf_pair(str(c.args[0][2])), _leaf_pair(str(c.args[2][2])))
            for c in get_relationships(mock_ingestor, cs.RelationshipType.OVERRIDES)
        }
        assert (pair in overrides) is linked, (case, overrides)
