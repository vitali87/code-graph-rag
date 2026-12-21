"""Issue #2938: a C# `foreach` loop variable is typed.

The type map gathered only `variable_declaration` nodes; a `foreach` carries
its binding in its own `type` / `left` / `right` fields. So `foreach (ISink
sink in _sinks) sink.Emit(m)` bound only through the name-only fallback
(heuristic), and `foreach (var sink in _sinks)` bound nothing: the aggregate
sinks and enrichers that fan out to every element were missing from
`callers`.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.tests.test_rename_op import RecordedGraph, _index, _write
from evals.cgr_graph import _StatefulIngestor

SINKS = """\
using System;
using System.Collections.Generic;
using System.Linq;

namespace Acme
{
    public interface ISink { void Emit(string message); string Name(); }

    public class Other
    {
        public void Emit(string message) { }
        public string Name() { return ""; }
        public IEnumerable<Other> GetItems() { return null; }
    }

    public class Source { public IEnumerable<Other> GetItems() { return null; } }

    public class OtherError : Exception { public void Emit(string message) { } }

    public class OtherErrors : Exception
    {
        public IEnumerator<Other> GetEnumerator() { return null; }
    }

    public class OtherBatch : IDisposable
    {
        public void Dispose() { }
        public IEnumerator<Other> GetEnumerator() { return null; }
    }

    public class Widget<T> { public void Run() { } }

    public class Aggregate
    {
        readonly ISink[] _sinks;
        readonly List<ISink> _list;
        readonly IReadOnlyList<ISink> _readOnly;
        readonly Dictionary<string, ISink> _byName;

        public Aggregate(ISink[] sinks, List<ISink> list) { _sinks = sinks; _list = list; }

        public void VarOverArrayField(string m) { foreach (var sink in _sinks) sink.Emit(m); }
        public void ExplicitOverArrayField(string m) { foreach (ISink sink in _sinks) sink.Emit(m); }
        public void VarOverListField(string m) { foreach (var sink in _list) sink.Emit(m); }
        public void VarOverThisField(string m) { foreach (var sink in this._readOnly) sink.Emit(m); }
        public void VarOverParam(ISink[] sinks, string m) { foreach (var sink in sinks) sink.Emit(m); }
        public void VarOverEnumerableParam(IEnumerable<ISink> sinks, string m) { foreach (var sink in sinks) sink.Emit(m); }
        public void VarOverLocal(string m)
        {
            var local = new List<ISink>();
            foreach (var sink in local) sink.Emit(m);
        }
        public void Direct(ISink sink, string m) { sink.Emit(m); }

        public void VarOverCall(string m) { foreach (var sink in Make()) sink.Emit(m); }
        public void VarOverDictionary(string m) { foreach (var pair in _byName) pair.Value.Emit(m); }
        IEnumerable<ISink> Make() { return _sinks; }

        // Bot review on PR #2990: what another binding of the name says.
        public void UntypedLoopAfterTypedLoop(string m)
        {
            foreach (ISink sink in _sinks) { }
            foreach (var sink in MakeOthers()) sink.Emit(m);
        }
        public void LocalHidesField(string m)
        {
            var _sinks = MakeOthers();
            foreach (var sink in _sinks) sink.Emit(m);
        }
        public void LocalInAnotherBlock(string m)
        {
            { Other[] _sinks = new Other[0]; }
            foreach (var sink in _sinks) sink.Emit(m);
        }
        IEnumerable<Other> MakeOthers() { return new Other[0]; }
        public void LocalFromCallWithCreationArgument(string m)
        {
            var items = Wrap(new List<ISink>());
            foreach (var sink in items) sink.Emit(m);
        }
        Other[] Wrap(List<ISink> sinks) { return new Other[0]; }

        // Bot review on PR #2990: an enclosing loop's binding and a `params`
        // parameter hide the `ISink[] _sinks` field as a local does.
        public void OuterLoopHidesField(Other[][] groups, string m)
        {
            foreach (Other[] _sinks in groups) { foreach (var sink in _sinks) sink.Emit(m); }
        }
        public void ImplicitOuterLoopHidesField(List<Other[]> groups, string m)
        {
            foreach (var _sinks in groups) { foreach (var sink in _sinks) sink.Emit(m); }
        }
        public void ParamsHidesField(string m, params Other[] _sinks)
        {
            foreach (var sink in _sinks) sink.Emit(m);
        }

        // Bot review on PR #2990: outside the loop the name is the field.
        readonly Other spare;
        public void FieldBeforeLoop(string m)
        {
            spare.Emit(m);
            foreach (ISink spare in _sinks) { }
        }
        public void FieldAfterLoop(string m)
        {
            foreach (var spare in _sinks) { }
            spare.Emit(m);
        }

        // Bot review on PR #2990: every other binder of the name in scope
        // hides the field as well, typed or not.
        public void PatternHidesField(object value, string m)
        {
            if (value is Other[] _sinks) { foreach (var sink in _sinks) sink.Emit(m); }
        }
        public void RecursivePatternHidesField(object value, string m)
        {
            if (value is Other[] { Length: 1 } _sinks) { foreach (var sink in _sinks) sink.Emit(m); }
        }
        public void CasePatternHidesField(object value, string m)
        {
            switch (value) { case Other[] _sinks: foreach (var sink in _sinks) sink.Emit(m); break; }
        }
        public void IfPatternStaysInScope(object value, string m)
        {
            if (!(value is Other[] _sinks)) return;
            foreach (var sink in _sinks) sink.Emit(m);
        }
        public void OutVariableHidesField(string m)
        {
            if (TryOthers(out Other[] _sinks)) { foreach (var sink in _sinks) sink.Emit(m); }
        }
        public void DeconstructionHidesField(string m)
        {
            (Other[] _sinks, int count) = Pair();
            foreach (var sink in _sinks) sink.Emit(m);
        }
        public void LambdaParameterHidesField(string m)
        {
            Action<Other[]> run = (Other[] _sinks) => { foreach (var sink in _sinks) sink.Emit(m); };
        }
        public void ImplicitOutVariableHidesField(string m)
        {
            TryOthers(out var _sinks);
            foreach (var sink in _sinks) sink.Emit(m);
        }
        public void ImplicitDeconstructionHidesField(string m)
        {
            var (_sinks, count) = Pair();
            foreach (var sink in _sinks) sink.Emit(m);
        }
        public void CatchVariableHidesField(string m)
        {
            try { } catch (OtherErrors _sinks) { foreach (var sink in _sinks) sink.Emit(m); }
        }
        public void UsingVariableHidesField(string m)
        {
            using var _sinks = new OtherBatch();
            foreach (var sink in _sinks) sink.Emit(m);
        }
        public void UsingStatementHidesField(string m)
        {
            using (var _sinks = new OtherBatch()) { foreach (var sink in _sinks) sink.Emit(m); }
        }
        public void UsingStatementEndsItsScope(string m)
        {
            using (var _sinks = new OtherBatch()) { }
            foreach (var sink in _sinks) sink.Emit(m);
        }
        public void WhilePatternEndsItsScope(object value, string m)
        {
            while (value is Other[] _sinks) { value = null; }
            foreach (var sink in _sinks) sink.Emit(m);
        }
        bool TryOthers(out Other[] others) { others = new Other[0]; return true; }
        (Other[], int) Pair() { return (new Other[0], 0); }

        // Bot review on PR #2990: a parameter of a local function or a
        // lambda is no use of the loop variable's name.
        public void LoopBesideLocalFunction(string m)
        {
            foreach (var sink in _sinks) sink.Emit(m);
            void Inspect(Other sink) { sink.Emit(m); }
        }
        public void LoopBesideLambda(string m)
        {
            foreach (var sink in _sinks) sink.Emit(m);
            Action<Other> inspect = (Other sink) => sink.Emit(m);
        }

        // Each receiver named like the `ISink probe` field takes the type of
        // the binder in scope at its call, or none, never the field's.
        readonly ISink probe;
        public void FieldProbe(string m) { probe.Emit(m); }
        public void LoopProbe(Other[] others, string m) { foreach (var probe in others) probe.Emit(m); }
        public void PatternProbe(object value, string m) { if (value is Other probe) probe.Emit(m); }
        public void OutProbe(string m) { if (TryOther(out Other probe)) probe.Emit(m); }
        public void CatchProbe(string m) { try { } catch (OtherError probe) { probe.Emit(m); } }
        public void LambdaProbe(string m) { Action<Other> run = (Other probe) => probe.Emit(m); }
        public void FromProbe(IEnumerable<Other> others)
        {
            var names = from Other probe in others select probe.Name();
        }
        public void JoinProbe(IEnumerable<Other> others)
        {
            var names = from o in others join Other probe in others on o equals probe select probe.Name();
        }
        public void ImplicitOutProbe(string m) { TryOther(out var probe); probe.Emit(m); }
        public void ImplicitLambdaProbe(string m) { Action<Other> run = probe => probe.Emit(m); }
        public void DeconstructionProbe(string m) { var (probe, count) = PairOne(); probe.Emit(m); }
        public void LetProbe(IEnumerable<Other> others)
        {
            var names = from o in others let probe = o select probe.Name();
        }
        public void IntoProbe(IEnumerable<Other> others)
        {
            var names = from o in others select o into probe select probe.Name();
        }
        bool TryOther(out Other other) { other = new Other(); return true; }
        (Other, int) PairOne() { return (new Other(), 0); }

        // Bot review on PR #2990: a query variable is not in scope in its
        // own clause, nor past a continuation, where `feed` is the field.
        readonly Source feed;
        public void FromSourceReadsField()
        {
            var names = from Other feed in feed.GetItems() select feed.Name();
        }
        public void SecondFromSourceReadsField(IEnumerable<Other> others)
        {
            var names = from o in others from Other feed in feed.GetItems() select feed.Name();
        }
        public void LetValueReadsField(IEnumerable<Other> others)
        {
            var names = from o in others let feed = feed.GetItems() select o;
        }
        public void JoinSourceReadsField(IEnumerable<Other> others)
        {
            var names = from o in others join Other feed in feed.GetItems() on o equals feed select feed.Name();
        }
        public void ContinuationEndsTheScope(IEnumerable<Other> others)
        {
            var names = from Other feed in others select feed into g select feed.GetItems();
        }
        public void JoinIntoEndsTheScope(IEnumerable<Other> others)
        {
            var names = from o in others join Other feed in others on o equals feed into g select feed.GetItems();
        }

        // Bot review on PR #2990: an array's element type is read whatever
        // project type it names.
        public void GenericArray(Widget<int>[] widgets) { foreach (var w in widgets) w.Run(); }
        public void JaggedGenericArray(Widget<int>[][] rows)
        {
            foreach (var row in rows) { foreach (var w in row) w.Run(); }
        }
        public void RectangularGenericArray(Widget<int>[,] grid) { foreach (var w in grid) w.Run(); }
        public void NullableGenericArray(Widget<int>[]? widgets) { foreach (var w in widgets) w.Run(); }
    }
}
"""
OTHER_EMIT = "src.Sinks.Acme.Other.Emit(string)"
OTHER_ERROR_EMIT = "src.Sinks.Acme.OtherError.Emit(string)"
OTHER_NAME = "src.Sinks.Acme.Other.Name"
WIDGET_RUN = "src.Sinks.Acme.Widget.Run"
SOURCE_GET_ITEMS = "src.Sinks.Acme.Source.GetItems"
OTHER_GET_ITEMS = "src.Sinks.Acme.Other.GetItems"

EMIT = "src.Sinks.Acme.ISink.Emit(string)"
NAME = "src.Sinks.Acme.ISink.Name"


@pytest.fixture(scope="module")
def graph(tmp_path_factory: pytest.TempPathFactory) -> RecordedGraph:
    root = tmp_path_factory.mktemp("csforeach") / "csforeach"
    _write(root, "src/Sinks.cs", SINKS)
    return _index(root, MagicMock())


def _callees(graph: RecordedGraph, caller: str) -> dict[str, str]:
    # `caller` is a method, or a local function by its `Method.Local` path.
    prefix = f"{graph.project}."
    owner = f"src.Sinks.Acme.Aggregate.{caller}"
    return {
        dst.removeprefix(prefix): str(props.get("resolution"))
        for src, rel, dst, props in graph.edges
        if rel == "CALLS"
        and (
            src.removeprefix(prefix) == owner
            or src.removeprefix(prefix).startswith(f"{owner}(")
        )
    }


def test_a_foreach_binding_is_typed_by_the_collection_element(
    graph: RecordedGraph,
) -> None:
    for caller in (
        "VarOverArrayField",
        "ExplicitOverArrayField",
        "VarOverListField",
        "VarOverThisField",
        "VarOverParam",
        "VarOverEnumerableParam",
        "VarOverLocal",
        "Direct",
    ):
        assert _callees(graph, caller).get(EMIT) == "exact", caller
    for caller in (
        "GenericArray",
        "JaggedGenericArray",
        "RectangularGenericArray",
        "NullableGenericArray",
    ):
        assert _callees(graph, caller).get(WIDGET_RUN) == "exact", caller


def test_unread_bindings_and_unreadable_elements_do_not_leak_types(
    graph: RecordedGraph,
) -> None:
    for caller in (
        "UntypedLoopAfterTypedLoop",
        "LocalHidesField",
        "LocalFromCallWithCreationArgument",
        "ImplicitOutVariableHidesField",
        "ImplicitDeconstructionHidesField",
        "CatchVariableHidesField",
        "UsingVariableHidesField",
        "UsingStatementHidesField",
    ):
        assert _callees(graph, caller).get(EMIT) != "exact", caller
    for caller in (
        "ImplicitOutProbe",
        "ImplicitLambdaProbe",
        "DeconstructionProbe",
        "LetProbe",
        "IntoProbe",
    ):
        callees = _callees(graph, caller)
        assert callees.get(EMIT) != "exact", (caller, callees)
        assert callees.get(NAME) != "exact", (caller, callees)
    for caller in ("VarOverCall", "VarOverDictionary"):
        assert "src.Sinks.Acme.Other.Emit(string)" not in _callees(graph, caller)


def test_a_binding_that_hides_the_field_types_the_loop(
    graph: RecordedGraph,
) -> None:
    for caller in (
        "OuterLoopHidesField",
        "ImplicitOuterLoopHidesField",
        "ParamsHidesField",
        "PatternHidesField",
        "RecursivePatternHidesField",
        "CasePatternHidesField",
        "IfPatternStaysInScope",
        "OutVariableHidesField",
        "DeconstructionHidesField",
        "LambdaParameterHidesField",
        "FieldBeforeLoop",
        "FieldAfterLoop",
    ):
        callees = _callees(graph, caller)
        assert callees.get(OTHER_EMIT) == "exact", (caller, callees)
        assert EMIT not in callees, (caller, callees)


def test_out_of_scope_binders_and_nested_callables_preserve_scopes(
    graph: RecordedGraph,
) -> None:
    for caller in (
        "UsingStatementEndsItsScope",
        "WhilePatternEndsItsScope",
        "LocalInAnotherBlock",
    ):
        callees = _callees(graph, caller)
        assert callees.get(EMIT) == "exact", (caller, callees)
        assert OTHER_EMIT not in callees, (caller, callees)
    for caller in ("LoopBesideLocalFunction", "LoopBesideLambda"):
        assert _callees(graph, caller).get(EMIT) == "exact", caller
    for caller in ("LoopBesideLocalFunction.Inspect", "LoopBesideLambda"):
        assert _callees(graph, caller).get(OTHER_EMIT) == "exact", caller


def test_receiver_binder_types_and_query_variable_scopes(
    graph: RecordedGraph,
) -> None:
    for caller, target in (
        ("FieldProbe", EMIT),
        ("LoopProbe", OTHER_EMIT),
        ("PatternProbe", OTHER_EMIT),
        ("OutProbe", OTHER_EMIT),
        ("CatchProbe", OTHER_ERROR_EMIT),
        ("LambdaProbe", OTHER_EMIT),
        ("FromProbe", OTHER_NAME),
        ("JoinProbe", OTHER_NAME),
    ):
        callees = _callees(graph, caller)
        assert callees.get(target) == "exact", (caller, callees)
        if target != EMIT:
            assert EMIT not in callees
            assert NAME not in callees
    for caller in (
        "FromSourceReadsField",
        "SecondFromSourceReadsField",
        "LetValueReadsField",
        "JoinSourceReadsField",
        "ContinuationEndsTheScope",
        "JoinIntoEndsTheScope",
    ):
        callees = _callees(graph, caller)
        assert callees.get(SOURCE_GET_ITEMS) == "exact", (caller, callees)
        assert OTHER_GET_ITEMS not in callees


OWN_LIST = """\
namespace Mine
{
    public interface ISink { void Emit(string message); }

    public class Other { public void Emit(string message) { } }

    // A project type that only shares the BCL collection's name: what it
    // enumerates is its GetEnumerator's business, not its type argument's.
    public class List<T>
    {
        public System.Collections.Generic.IEnumerator<Other> GetEnumerator() { return null; }
    }

    public class User
    {
        readonly List<ISink> _items;
        public void Run(string m) { foreach (var sink in _items) sink.Emit(m); }
    }

    // Bot review on PR #2990: a path rooted at `System` names the BCL list,
    // whatever project type shares its simple name.
    public class QualifiedUser
    {
        readonly System.Collections.Generic.List<ISink> _items;
        readonly global::System.Collections.Generic.List<ISink> _global;
        public void Run(string m) { foreach (var sink in _items) sink.Emit(m); }
        public void RunGlobal(string m) { foreach (var sink in _global) sink.Emit(m); }
    }
}
"""


@pytest.fixture(scope="module")
def own_list_graph(tmp_path_factory: pytest.TempPathFactory) -> RecordedGraph:
    root = tmp_path_factory.mktemp("csownlist") / "csownlist"
    _write(root, "src/Mine.cs", OWN_LIST)
    return _index(root, MagicMock())


def _own_list_callees(graph: RecordedGraph, caller: str) -> dict[str, str]:
    prefix = f"{graph.project}."
    return {
        dst.removeprefix(prefix): str(props.get("resolution"))
        for src, rel, dst, props in graph.edges
        if rel == "CALLS"
        and src.removeprefix(prefix).startswith(f"src.Mine.Mine.{caller}(")
    }


def test_project_collection_name_vs_system_qualified_collection(
    own_list_graph: RecordedGraph,
) -> None:
    callees = _own_list_callees(own_list_graph, "User.Run")
    assert callees.get("src.Mine.Mine.ISink.Emit(string)") != "exact", callees
    for caller in ("QualifiedUser.Run", "QualifiedUser.RunGlobal"):
        callees = _own_list_callees(own_list_graph, caller)
        assert callees.get("src.Mine.Mine.ISink.Emit(string)") == "exact", (
            caller,
            callees,
        )


@pytest.mark.parametrize(
    ("declaration", "owner", "collection"),
    [
        ("class Base { protected ISink[] items; }", "class Agg : Base", "items"),
        ("partial class Agg { readonly ISink[] items; }", "partial class Agg", "items"),
        (
            "partial class Base {} partial class Base { protected List<ISink> items; }",
            "class Agg : Base",
            "this.items",
        ),
        (
            "partial class Agg { readonly IReadOnlyList<ISink> left, items; }",
            "partial class Agg",
            "items",
        ),
    ],
)
def test_fields_of_bases_and_other_parts_type_a_var_loop_after_sync(
    tmp_path: Path, declaration: str, owner: str, collection: str
) -> None:
    _write(
        tmp_path,
        "Defs.cs",
        "using System.Collections.Generic; namespace Acme { "
        "public interface ISink { void Emit(string m); } "
        "public class Other { public void Emit(string m) {} } " + declaration + " }",
    )
    source = (
        "namespace Acme { " + owner + " { "
        "public void Run(string m) { foreach (var x in "
        + collection
        + ") x.Emit(m); } "
        'public void Shadow(Other[] items) { foreach (var x in items) x.Emit(""); } '
        "} }"
    )
    parsers, queries = load_parsers()
    store = _StatefulIngestor()
    for force in (True, False):
        _write(tmp_path, "Use.cs", source if force else source + "\n// touched\n")
        GraphUpdater(
            ingestor=store,
            repo_path=tmp_path,
            parsers=parsers,
            queries=queries,
            project_name="proj",
        ).run(force=force)
        targets = {
            (
                str(caller).split(".")[-1].split("(")[0],
                str(callee).split(".")[-2],
                props["resolution"],
            )
            for (_, caller, rel, _, callee, _), props in store.edge_props.items()
            if rel == "CALLS" and str(callee).endswith(".Emit(string)")
        }
        assert targets == {("Run", "ISink", "exact"), ("Shadow", "Other", "exact")}


def test_same_file_parts_and_inherited_generic_collections(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "Shared.cs",
        """namespace Acme {
    public interface ISink { void Emit(string m); }
    public class Other { public void Emit(string m) {} }
    public partial class Agg { readonly ISink[] items; }
    public partial class Agg {
        public void Run(string m) { foreach (var x in items) x.Emit(m); }
    }
    public class Base { protected System.Collections.Generic.List< ISink > items; }
    public class Derived : Base {
        public void Run(string m) { foreach (var x in items) x.Emit(m); }
    }
    public class Hides : Base {
        new Other[] items;
        public void Run(string m) { foreach (var x in items) x.Emit(m); }
    }
}""",
    )
    indexed = _index(tmp_path, MagicMock())
    assert {
        (src.split(".")[-2].split("@")[0], dst.split(".")[-2], props["resolution"])
        for src, rel, dst, props in indexed.edges
        if rel == "CALLS" and dst.endswith(".Emit(string)")
    } == {
        ("Agg", "ISink", "exact"),
        ("Derived", "ISink", "exact"),
        ("Hides", "Other", "exact"),
    }


def test_inherited_field_element_resolves_in_owner_file(tmp_path: Path) -> None:
    # Greptile P1, PR #4062: A.Base's `Sink[] items` must resolve `Sink` in
    # A.cs rather than binding to B.cs's same-named `B.Sink`.
    _write(
        tmp_path,
        "A.cs",
        """namespace A {
    public class Sink { public void Emit(string m) {} }
    public class Base { protected Sink[] items; }
}""",
    )
    _write(
        tmp_path,
        "B.cs",
        """namespace B {
    public class Sink { public void Emit(string m) {} }
    public class Derived : A.Base {
        public void Run(string m) { foreach (var x in items) x.Emit(m); }
    }
}""",
    )
    indexed = _index(tmp_path, MagicMock())
    emits = {
        (src.split(".")[-2].split("@")[0], dst, props["resolution"])
        for src, rel, dst, props in indexed.edges
        if rel == "CALLS" and dst.endswith(".Emit(string)")
    }
    assert emits == {("Derived", f"{tmp_path.name}.A.A.Sink.Emit(string)", "exact")}


def test_constrained_type_parameter_field_resolves_while_unconstrained_does_not(
    tmp_path: Path,
) -> None:
    # Greptile P1, PR #4062: `where T : ISink` preserves exact calls on `T[]`,
    # while an unconstrained `T[]` must not bind to an unrelated `class T`.
    _write(
        tmp_path,
        "Generic.cs",
        """namespace Acme {
    public interface ISink { void Emit(string m); }
    public class T { public void Emit(string m) {} }
    public class Constrained<T> where T : ISink {
        readonly T[] items;
        public void Run(string m) { foreach (var x in items) x.Emit(m); }
    }
    public class Unconstrained<T> {
        readonly T[] items;
        public void Run(string m) { foreach (var x in items) x.Emit(m); }
    }
    public class BaseGeneric<T> { protected T[] items; }
    public class DerivedFromGeneric : BaseGeneric<int> {
        public void Run(string m) { foreach (var x in items) x.Emit(m); }
    }
}""",
    )
    indexed = _index(tmp_path, MagicMock())
    exact = {
        (src.split(".")[-2].split("@")[0], dst.split(".")[-2])
        for src, rel, dst, props in indexed.edges
        if rel == "CALLS"
        and dst.endswith(".Emit(string)")
        and props["resolution"] == "exact"
    }
    assert exact == {("Constrained", "ISink")}


def test_nested_foreach_over_type_parameter_containers_respects_bounds(
    tmp_path: Path,
) -> None:
    # Greptile P1, PR #4062: nested `T[][]` and `List<T[]>` fields must check
    # declaring type parameters at every recursive level so `T` resolves through
    # `where T : ISink` rather than binding to an unrelated project `class T`.
    _write(
        tmp_path,
        "NestedGeneric.cs",
        """using System.Collections.Generic;
namespace Acme {
    public interface ISink { void Emit(string m); }
    public class T { public void Emit(string m) {} }
    public class ConstrainedJagged<T> where T : ISink {
        readonly T[][] items;
        public void Run(string m) {
            foreach (var row in items)
                foreach (var x in row)
                    x.Emit(m);
        }
    }
    public class ConstrainedList<T> where T : ISink {
        readonly List<T[]> items;
        public void Run(string m) {
            foreach (var row in items)
                foreach (var x in row)
                    x.Emit(m);
        }
    }
    public class UnconstrainedJagged<T> {
        readonly T[][] items;
        public void Run(string m) {
            foreach (var row in items)
                foreach (var x in row)
                    x.Emit(m);
        }
    }
    public class BaseGenericJagged<T> where T : ISink { protected T[][] items; }
    public class DerivedJagged : BaseGenericJagged<ISink> {
        public void Run(string m) {
            foreach (var row in items)
                foreach (var x in row)
                    x.Emit(m);
        }
    }
}""",
    )
    indexed = _index(tmp_path, MagicMock())
    exact = {
        (src.split(".")[-2].split("@")[0], dst.split(".")[-2])
        for src, rel, dst, props in indexed.edges
        if rel == "CALLS"
        and dst.endswith(".Emit(string)")
        and props["resolution"] == "exact"
    }
    assert exact == {
        ("ConstrainedJagged", "ISink"),
        ("ConstrainedList", "ISink"),
    }


def test_foreach_over_field_preserves_multidimensional_array_rank(
    tmp_path: Path,
) -> None:
    # Codex P2, PR #4062: qualifying elements of `List<int[,]>` must preserve
    # `int[,]` rather than collapsing it to `int[]`, so overload resolution
    # dispatches `this.Pick(matrix)` to `Pick(int[,])`.
    _write(
        tmp_path,
        "MatrixOverload.cs",
        """using System.Collections.Generic;
namespace Acme {
    public class BaseDispatcher {
        protected readonly List<int[,]> inheritedMatrices;
    }
    public class Dispatcher : BaseDispatcher {
        readonly List<int[,]> matrices;
        public void Pick(int[] flat) {}
        public void Pick(int[,] grid) {}
        public void RunOwn() {
            foreach (var matrix in matrices)
                this.Pick(matrix);
        }
        public void RunInherited() {
            foreach (var matrix in inheritedMatrices)
                this.Pick(matrix);
        }
    }
}""",
    )
    indexed = _index(tmp_path, MagicMock())
    picks = {
        (src.split(".")[-1], dst.split(".")[-1])
        for src, rel, dst, props in indexed.edges
        if rel == "CALLS" and ".Pick(" in dst and props["resolution"] == "exact"
    }
    assert picks == {
        ("RunOwn", "Pick(int[,])"),
        ("RunInherited", "Pick(int[,])"),
    }
