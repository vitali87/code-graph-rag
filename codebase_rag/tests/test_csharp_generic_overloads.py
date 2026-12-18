# Issue #2619: C# overloads that differ by a type parameter (`Validate(T)`), a
# closed generic (`Validate(Ctx<T>)`) and an explicit interface implementation
# (`int IValidator.Validate(Ctx)`), the shape of FluentValidation's
# `AbstractValidator<T>`. Generic arguments were erased from the signature, so
# `Validate(Ctx<T>)` collided with the explicit implementation and became
# `Validate(Ctx)@12`; the explicit implementation, callable only through an
# `IValidator` receiver, was an ordinary overload of the class; and the
# receiver's closed type argument (`T := Person`) never reached overload
# selection, so `v.Validate(new Person())` never bound `Validate(T)`.


from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.tests.conftest import create_and_run_updater, get_relationships
from codebase_rag.types_defs import PropertyDict

PROJECT = "genov"


SKIP = "c_sharp"


LIB_CS = """\
namespace Lib {
  public class Ctx { }
  public class Ctx<T> : Ctx { }
  public class Person { public string Name = ""; }

  public interface IValidator { int Validate(Ctx context); }
  public interface IValidator<T> : IValidator { int Validate(T instance); }

  public abstract class Validator<T> : IValidator<T> {
    int IValidator.Validate(Ctx context) => 0;
    public int Validate(T instance) => 1;
    public int Validate(Ctx<T> context) => 2;
    public int Check(T instance) => 3;
  }
  public class Inline<T> : Validator<T> { }
  public class PersonValidator : Inline<Person> { }
}
"""


USE_CS = """\
using Lib;
namespace App {
  public class Use {
    public int WithPerson() { var v = new PersonValidator(); return v.Validate(new Person()); }
    public int WithCtxT()   { var v = new PersonValidator(); return v.Validate(new Ctx<Person>()); }
    public int WithLocal(Person p) { var v = new PersonValidator(); return v.Validate(p); }
    public int ViaInterface(Ctx c) { IValidator iv = new PersonValidator(); return iv.Validate(c); }
    public int Unknown() { var v = new PersonValidator(); return v.Validate(Make.Thing()); }
  }
}
"""


ASYNC_CS = """\
using System.Threading;
using System.Threading.Tasks;
namespace A;
public class Ctx { }
public class Ctx<T> : Ctx { }
public class Person { }
public interface IValidator { Task<int> ValidateAsync(Ctx context, CancellationToken token); }
public abstract class Validator<T> : IValidator {
    Task<int> IValidator.ValidateAsync(Ctx context, CancellationToken token) => null;
    public Task<int> ValidateAsync(T instance, CancellationToken token = default) => null;
    public Task<int> ValidateAsync(Ctx<T> context, CancellationToken token = default) => null;
}
public class PersonValidator : Validator<Person> { }
public class Use {
    public async Task<int> Run() { var v = new PersonValidator(); return await v.ValidateAsync(new Person()); }
    public async Task<int> Ctx() { var v = new PersonValidator(); return await v.ValidateAsync(new Ctx<Person>()); }
    public async Task<int> Unknown() { var v = new PersonValidator(); return await v.ValidateAsync(Make.Thing()); }
}
"""


VALIDATOR = f"{PROJECT}.Lib.Lib.Validator"


VALIDATE_T = f"{VALIDATOR}.Validate(T)"


VALIDATE_CTX_T = f"{VALIDATOR}.Validate(Ctx<T>)"


EXPLICIT = f"{VALIDATOR}.IValidator#Validate(Ctx)"


INTERFACE_VALIDATE = f"{PROJECT}.Lib.Lib.IValidator.Validate(Ctx)"


USE = f"{PROJECT}.Use.App.Use"


ASYNC_VALIDATOR = f"{PROJECT}.Async.A.Validator"


ASYNC_T = f"{ASYNC_VALIDATOR}.ValidateAsync(T, CancellationToken)"


ASYNC_USE = f"{PROJECT}.Async.A.Use"


def _index(
    temp_repo: Path, mock_ingestor: MagicMock, files: dict[str, str]
) -> GraphUpdater:
    root = temp_repo / PROJECT
    root.mkdir()
    for name, text in files.items():
        (root / name).write_text(text, encoding="utf-8")
    return create_and_run_updater(root, mock_ingestor, skip_if_missing=SKIP)


def _method_qns(mock_ingestor: MagicMock) -> set[str]:
    return {
        c.args[1][cs.KEY_QUALIFIED_NAME]
        for c in mock_ingestor.ensure_node_batch.call_args_list
        if c.args[0] == cs.NodeLabel.METHOD
    }


def _calls_from(mock_ingestor: MagicMock, caller: str) -> dict[str, PropertyDict]:
    return {
        str(c.args[2][2]): c.kwargs.get("properties") or {}
        for c in get_relationships(mock_ingestor, cs.RelationshipType.CALLS)
        if c.args[0][2] == caller
    }


def _resolution(props: PropertyDict) -> object:
    return props.get(cs.KEY_RESOLUTION)


def _overrides(mock_ingestor: MagicMock) -> set[tuple[str, str]]:
    return {
        (str(c.args[0][2]), str(c.args[2][2]))
        for c in get_relationships(mock_ingestor, cs.RelationshipType.OVERRIDES)
    }


@pytest.fixture
def validator_graph(temp_repo: Path, mock_ingestor: MagicMock) -> MagicMock:
    _index(temp_repo, mock_ingestor, {"Lib.cs": LIB_CS, "Use.cs": USE_CS})
    return mock_ingestor


class TestEachOverloadHasItsOwnName:
    def test_the_explicit_implementation_is_named_after_its_interface(
        self, validator_graph: MagicMock
    ) -> None:
        methods = _method_qns(validator_graph)
        assert EXPLICIT in methods, sorted(methods)
        assert f"{VALIDATOR}.Validate(Ctx)" not in methods


class TestTheReceiversTypeArgumentsSelectTheOverload:
    def test_a_person_argument_binds_validate_t(
        self, validator_graph: MagicMock
    ) -> None:
        calls = _calls_from(validator_graph, f"{USE}.WithPerson")
        validates = {t: p for t, p in calls.items() if t.startswith(VALIDATOR)}
        assert set(validates) == {VALIDATE_T}, calls
        assert _resolution(validates[VALIDATE_T]) == cs.EdgeResolution.EXACT

    def test_a_closed_generic_argument_binds_validate_ctx_t(
        self, validator_graph: MagicMock
    ) -> None:
        calls = _calls_from(validator_graph, f"{USE}.WithCtxT")
        validates = {t: p for t, p in calls.items() if t.startswith(VALIDATOR)}
        assert set(validates) == {VALIDATE_CTX_T}, calls
        assert _resolution(validates[VALIDATE_CTX_T]) == cs.EdgeResolution.EXACT

    def test_an_untypeable_argument_fans_out_as_overload(
        self, validator_graph: MagicMock
    ) -> None:
        calls = _calls_from(validator_graph, f"{USE}.Unknown")
        validates = {t: p for t, p in calls.items() if t.startswith(VALIDATOR)}
        assert set(validates) == {VALIDATE_T, VALIDATE_CTX_T}, calls
        assert {_resolution(p) for p in validates.values()} == {
            cs.EdgeResolution.OVERLOAD
        }


SHADOW_CS = """\
namespace S;
public class Person { }
public class Shape { }
public class Circle : Shape { }
public class Box<T> { }
public class Handler<T> {
    public int Handle<T>(T item) => 1;
    public int Handle(Shape item) => 2;
    public int Pack<T>(Box<T> box) => 3;
    public int Pack(Box<Shape> box) => 4;
    public int Process(T item) => 5;
    public int Process(Shape item) => 6;
    public int Tag<U>(T item, U label) => 7;
    public int Tag(Shape item, string label) => 8;
}
public class Renamed<T> {
    public int Handle<U>(U item) => 1;
    public int Handle(Shape item) => 2;
}
public class PersonHandler : Handler<Person> { }
public class Use {
    public int Direct() { return new Handler<Person>().Handle(new Circle()); }
    public int Local() { var h = new Handler<Person>(); return h.Handle(new Circle()); }
    public int Declared(Handler<Person> h) { return h.Handle(new Circle()); }
    public int Subclass() { var h = new PersonHandler(); return h.Handle(new Circle()); }
    public int Nested() { var h = new Handler<Person>(); return h.Pack(new Box<Circle>()); }
    public int ExactShape() { var h = new Handler<Person>(); return h.Handle(new Shape()); }
    public int RenamedCall() { return new Renamed<Person>().Handle(new Circle()); }
    public int ClassT() { var h = new Handler<Person>(); return h.Process(new Circle()); }
    public int ClassTPerson() { var h = new Handler<Person>(); return h.Process(new Person()); }
    public int MixedT() { var h = new Handler<Person>(); return h.Tag(new Circle(), "x"); }
}
"""


SHADOW_HANDLER = f"{PROJECT}.Shadow.S.Handler"


SHADOW_USE = f"{PROJECT}.Shadow.S.Use"


@pytest.fixture
def shadow_graph(temp_repo: Path, mock_ingestor: MagicMock) -> MagicMock:
    _index(temp_repo, mock_ingestor, {"Shadow.cs": SHADOW_CS})
    return mock_ingestor


class TestAMethodsOwnTypeParameterShadowsTheReceivers:
    def test_a_shadowing_t_nested_in_a_generic_parameter_stays_open(
        self, shadow_graph: MagicMock
    ) -> None:
        # `Box<Circle>` binds `Pack<T>(Box<T>)` with `T := Circle`; generic
        # invariance keeps it from converting to `Box<Shape>`.
        calls = _calls_from(shadow_graph, f"{SHADOW_USE}.Nested")
        assert set(calls) == {f"{SHADOW_HANDLER}.Pack(Box<T>)"}, calls

    def test_an_exact_argument_still_binds_the_non_generic_overload(
        self, shadow_graph: MagicMock
    ) -> None:
        # `Handle<Shape>(Shape)` and `Handle(Shape)` take a Shape equally
        # well, and C# then prefers the non-generic method.
        calls = _calls_from(shadow_graph, f"{SHADOW_USE}.ExactShape")
        assert set(calls) == {f"{SHADOW_HANDLER}.Handle(Shape)"}, calls


class TestACallThatLeavesADefaultedArgumentOut:
    @pytest.fixture
    def async_graph(
        self, temp_repo: Path, mock_ingestor: MagicMock
    ) -> tuple[GraphUpdater, MagicMock]:
        return _index(temp_repo, mock_ingestor, {"Async.cs": ASYNC_CS}), mock_ingestor

    def test_a_person_argument_binds_validate_async_t(
        self, async_graph: tuple[GraphUpdater, MagicMock]
    ) -> None:
        calls = _calls_from(async_graph[1], f"{ASYNC_USE}.Run")
        assert set(calls) == {ASYNC_T}, calls
        assert _resolution(calls[ASYNC_T]) == cs.EdgeResolution.EXACT

    def test_an_expanded_params_call_scores_every_argument(
        self, temp_repo: Path, mock_ingestor: MagicMock
    ) -> None:
        # Two `params` overloads of different length both take four ints
        # expanded. Scored on the declared parameters alone, their fits had
        # different lengths, the comparison raised, and the file lost this
        # call and every later one. Of two expanded forms binding the
        # arguments alike, C# takes the one declaring more parameters
        # (Roslyn runs `M(int x, params int[] xs)`; PR 2814's oracle).
        _index(
            temp_repo,
            mock_ingestor,
            {
                "Params.cs": """\
namespace P;
public class C {
    public int M(params int[] xs) => 0;
    public int M(int x, params int[] xs) => 1;
    public int N(params int[] xs) => 2;
    public int N(string s, params int[] xs) => 3;
    public int Other() => 4;
}
public class Use {
    public int Four() { var c = new C(); return c.M(1, 2, 3, 4); }
    public int Three() { var c = new C(); return c.N(1, 2, 3); }
    public int Later() { var c = new C(); return c.Other(); }
}
"""
            },
        )
        klass = f"{PROJECT}.Params.P.C"
        use = f"{PROJECT}.Params.P.Use"
        four = _calls_from(mock_ingestor, f"{use}.Four")
        assert set(four) == {f"{klass}.M(int, int[])"}, four
        assert {_resolution(p) for p in four.values()} == {cs.EdgeResolution.EXACT}
        # The element type is what each expanded argument is scored against,
        # so the overload whose fixed `string` a literal int cannot bind drops.
        assert set(_calls_from(mock_ingestor, f"{use}.Three")) == {f"{klass}.N(int[])"}
        assert set(_calls_from(mock_ingestor, f"{use}.Later")) == {f"{klass}.Other"}


class TestTheExplicitImplementationStillImplementsItsInterface:
    def test_it_overrides_the_interface_member_it_names(
        self, validator_graph: MagicMock
    ) -> None:
        assert (EXPLICIT, INTERFACE_VALIDATE) in _overrides(validator_graph)

    def test_an_interface_call_runs_the_explicit_body_beside_a_public_one(
        self, temp_repo: Path, mock_ingestor: MagicMock
    ) -> None:
        # Both bodies take an int; an `IRun` receiver runs the explicit one,
        # a `Runner` receiver the public one.
        _index(
            temp_repo,
            mock_ingestor,
            {
                "Both.cs": """\
namespace R;
public interface IRun { int Go(int x); }
public class Runner : IRun {
    int IRun.Go(int x) => x;
    public int Go(int x) => 0;
}
public class Use {
    public int ViaInterface(IRun r) { return r.Go(1); }
    public int ViaClass() { var r = new Runner(); return r.Go(1); }
}
"""
            },
        )
        runner = f"{PROJECT}.Both.R.Runner"
        use = f"{PROJECT}.Both.R.Use"
        assert set(_calls_from(mock_ingestor, f"{use}.ViaInterface(IRun)")) == {
            f"{PROJECT}.Both.R.IRun.Go(int)",
            f"{runner}.IRun#Go(int)",
        }
        assert set(_calls_from(mock_ingestor, f"{use}.ViaClass")) == {
            f"{runner}.Go(int)"
        }


GENERIC_EXPLICIT_CS = """\
namespace G;
public class Person { }
public class Ctx<T> { }
public interface IValidator<T> {
    int Validate(T instance);
    int Validate(string name);
}
public interface IMap<K, V> { void Put(K key, V value); void Put(string key, V value); }
public class PersonValidator : IValidator<Person> {
    int IValidator<Person>.Validate(Person p) => 1;
    int IValidator<Person>.Validate(string name) => 2;
}
public class Index : IMap<Ctx<Person>, int> {
    void IMap<Ctx<Person>, int>.Put(Ctx<Person> key, int value) { }
    void IMap<Ctx<Person>, int>.Put(string key, int value) { }
}
public class Use {
    public int ByPerson(IValidator<Person> v) { return v.Validate(new Person()); }
    public int ByName(IValidator<Person> v) { return v.Validate("x"); }
    public void Store(IMap<Ctx<Person>, int> m) { m.Put(new Ctx<Person>(), 1); }
}
"""


GEN = f"{PROJECT}.G.G"


GEN_VALIDATE_T = f"{GEN}.IValidator.Validate(T)"


GEN_VALIDATE_STRING = f"{GEN}.IValidator.Validate(string)"


GEN_EXPLICIT_PERSON = f"{GEN}.PersonValidator.IValidator<Person>#Validate(Person)"


GEN_EXPLICIT_STRING = f"{GEN}.PersonValidator.IValidator<Person>#Validate(string)"


GEN_PUT_KV = f"{GEN}.IMap.Put(K, V)"


GEN_PUT_STRING_V = f"{GEN}.IMap.Put(string, V)"


GEN_EXPLICIT_PUT_CTX = f"{GEN}.Index.IMap<Ctx<Person>, int>#Put(Ctx<Person>, int)"


GEN_EXPLICIT_PUT_STRING = f"{GEN}.Index.IMap<Ctx<Person>, int>#Put(string, int)"


@pytest.fixture
def generic_explicit_graph(temp_repo: Path, mock_ingestor: MagicMock) -> MagicMock:
    _index(temp_repo, mock_ingestor, {"G.cs": GENERIC_EXPLICIT_CS})
    return mock_ingestor


class TestAGenericInterfacesExplicitMembersBindItsTypeArguments:
    def test_each_explicit_member_overrides_the_overload_it_substitutes_to(
        self, generic_explicit_graph: MagicMock
    ) -> None:
        overrides = _overrides(generic_explicit_graph)
        assert {
            (GEN_EXPLICIT_PERSON, GEN_VALIDATE_T),
            (GEN_EXPLICIT_STRING, GEN_VALIDATE_STRING),
            (GEN_EXPLICIT_PUT_CTX, GEN_PUT_KV),
            (GEN_EXPLICIT_PUT_STRING, GEN_PUT_STRING_V),
        } <= overrides, overrides

    def test_an_interface_call_runs_the_explicit_body_its_arguments_spell(
        self, generic_explicit_graph: MagicMock
    ) -> None:
        by_person = _calls_from(
            generic_explicit_graph, f"{GEN}.Use.ByPerson(IValidator<Person>)"
        )
        assert set(by_person) == {GEN_VALIDATE_T, GEN_EXPLICIT_PERSON}, by_person
        store = _calls_from(
            generic_explicit_graph, f"{GEN}.Use.Store(IMap<Ctx<Person>, int>)"
        )
        assert set(store) == {GEN_PUT_KV, GEN_EXPLICIT_PUT_CTX}, store


class TestOverridesReachTheirBaseMember:
    def test_an_override_binds_the_base_overload_its_type_arguments_spell(
        self, temp_repo: Path, mock_ingestor: MagicMock
    ) -> None:
        # Both base overloads erase to `Put(List)` and take one argument, so
        # only substituting `T := int` tells which one `Put(List<int>)`
        # overrides; through `Mid<U>` the binding is carried a level further.
        _index(
            temp_repo,
            mock_ingestor,
            {
                "Subst.cs": """\
using System.Collections.Generic;
namespace G;
public class Base<T> {
    public virtual void Put(List<T> items) { }
    public virtual void Put(List<string> items) { }
}
public class Derived : Base<int> {
    public override void Put(List<int> items) { }
}
public class Other : Base<int> {
    public override void Put(List<string> items) { }
}
public class Mid<U> : Base<U> { }
public class Deep : Mid<int> {
    public override void Put(List<int> items) { }
}
"""
            },
        )
        g = f"{PROJECT}.Subst.G"
        overrides = _overrides(mock_ingestor)
        assert {
            (f"{g}.Derived.Put(List<int>)", f"{g}.Base.Put(List<T>)"),
            (f"{g}.Other.Put(List<string>)", f"{g}.Base.Put(List<string>)"),
            (f"{g}.Deep.Put(List<int>)", f"{g}.Base.Put(List<T>)"),
        } <= overrides, sorted(overrides)


class TestWhatStaysAsItWas:
    def test_overloads_of_different_arity_still_bind_by_arity(
        self, temp_repo: Path, mock_ingestor: MagicMock
    ) -> None:
        _index(
            temp_repo,
            mock_ingestor,
            {
                "Ar.cs": """\
namespace A;
public class W {
    public int M(int a) => a;
    public int M(int a, int b) => a + b;
}
public class Use {
    public int One(W w, int x) { return w.M(x); }
    public int Two(W w, int x) { return w.M(x, x); }
}
"""
            },
        )
        w = f"{PROJECT}.Ar.A.W"
        use = f"{PROJECT}.Ar.A.Use"
        one = _calls_from(mock_ingestor, f"{use}.One(W, int)")
        two = _calls_from(mock_ingestor, f"{use}.Two(W, int)")
        assert set(one) == {f"{w}.M(int)"}, one
        assert set(two) == {f"{w}.M(int, int)"}, two
        assert _resolution(one[f"{w}.M(int)"]) == cs.EdgeResolution.EXACT
