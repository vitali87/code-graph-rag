# C# Phase 1: intra-file call resolution.


from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.tests.conftest import get_relationships, run_updater

SKIP = "c_sharp"


@pytest.fixture
def csharp_project(temp_repo: Path) -> Path:
    project = temp_repo / "csharp_calls"
    project.mkdir()
    return project


def _call_targets(mock_ingestor: MagicMock) -> set[str]:
    return {c.args[2][2] for c in get_relationships(mock_ingestor, "CALLS")}


def test_intra_file_method_call(csharp_project: Path, mock_ingestor: MagicMock) -> None:
    (csharp_project / "Svc.cs").write_text(
        """
namespace N;
public class Svc {
    public void Entry() { Helper(); }
    public void Helper() { }
}
""",
        encoding="utf-8",
    )
    run_updater(csharp_project, mock_ingestor, skip_if_missing=SKIP)

    targets = _call_targets(mock_ingestor)
    assert any(t.endswith("N.Svc.Helper") for t in targets), targets


def test_static_method_call_resolves(
    csharp_project: Path, mock_ingestor: MagicMock
) -> None:
    # A same-class static helper remains reachable through C#'s enclosing-type
    # lookup without relying on the global simple-name trie.
    (csharp_project / "Calc.cs").write_text(
        """
namespace N;
public class Calc {
    public int Run() { return Square(3); }
    public static int Square(int n) => n * n;
}
""",
        encoding="utf-8",
    )
    run_updater(csharp_project, mock_ingestor, skip_if_missing=SKIP)

    targets = _call_targets(mock_ingestor)
    # Square takes one parameter, so it registers with a signature (Phase 3).
    assert any(t.endswith("N.Calc.Square(int)") for t in targets), targets


def test_unresolved_bare_call_does_not_fall_to_name_trie(
    csharp_project: Path, mock_ingestor: MagicMock
) -> None:
    (csharp_project / "Other.cs").write_text(
        """
namespace Other;
public static class X {
    public static int Abs(int x) => x;
}
""",
        encoding="utf-8",
    )
    (csharp_project / "App.cs").write_text(
        """
using static System.Math;
namespace App;
public class A {
    public int Run() { return Abs(3); }
}
""",
        encoding="utf-8",
    )
    run_updater(csharp_project, mock_ingestor, skip_if_missing=SKIP)

    pairs = _call_pairs(mock_ingestor)
    assert not any(
        source.endswith("App.A.Run") and target.endswith("Other.X.Abs(int)")
        for source, target in pairs
    ), pairs


def _reference_targets(mock_ingestor: MagicMock) -> set[str]:
    return {c.args[2][2] for c in get_relationships(mock_ingestor, "REFERENCES")}


def _call_pairs(mock_ingestor: MagicMock) -> set[tuple[str, str]]:
    return {
        (c.args[0][2], c.args[2][2]) for c in get_relationships(mock_ingestor, "CALLS")
    }


LOCAL_FN_SHADOW_SRC = """
namespace N;
public class Builder {
    public Builder Handle<TException>() where TException : System.Exception
        => Handle<TException>(static _ => true);

    public Builder Handle<TException>(System.Func<TException, bool> predicate)
        where TException : System.Exception {
        return Add(outcome => Handle(outcome, predicate));

        static bool Handle(System.Exception? outcome,
                           System.Func<TException, bool> predicate) {
            if (outcome != null) {
                return Nested(predicate, outcome);
            }
            return Nested(predicate, outcome);

            static bool Nested(System.Func<TException, bool> predicate,
                               System.Exception? current) {
                if (current == null) { return false; }
                return Nested(predicate, null);
            }
        }
    }

    private Builder Add(System.Func<System.Exception?, bool> p) => this;
}
"""


def test_generic_bare_call_binds_arity_matched_overload(
    csharp_project: Path, mock_ingestor: MagicMock
) -> None:
    # `Handle<TException>(static _ => true)` in the parameterless overload is
    # a bare generic_name callee: without stripping the type arguments the
    # call name never resolves (no edge at all), and a naive bare-name
    # lookup would bind it to the 2-param LOCAL FUNCTION `Handle` textually
    # nested under this overload's own qn. Overload dispatch must pick the
    # arity-1 METHOD (Polly's PredicateBuilder.HandleInner shape).
    (csharp_project / "Builder.cs").write_text(LOCAL_FN_SHADOW_SRC, encoding="utf-8")
    run_updater(csharp_project, mock_ingestor, skip_if_missing=SKIP)

    pairs = _call_pairs(mock_ingestor)
    assert any(
        s.endswith("N.Builder.Handle")
        and t.endswith("N.Builder.Handle(System.Func<TException, bool>)")
        for s, t in pairs
    ), pairs
    assert not any(
        s.endswith("N.Builder.Handle") and t.endswith("N.Builder.Handle.Handle")
        for s, t in pairs
    ), pairs


def test_bare_call_prefers_in_scope_local_function(
    csharp_project: Path, mock_ingestor: MagicMock
) -> None:
    # The 2-arg `Handle(outcome, predicate)` inside the Func overload's
    # lambda must bind to the local function declared in the SAME body, not
    # to the parameterless method overload the trie falls back to (the
    # enclosing-scope walk cannot see through the caller's `(System.Func<TException, bool>)`
    # signature suffix). That mis-bind left Polly's HandleInner/HandleNested
    # local functions with zero incoming edges -- flagged dead.
    (csharp_project / "Builder.cs").write_text(LOCAL_FN_SHADOW_SRC, encoding="utf-8")
    run_updater(csharp_project, mock_ingestor, skip_if_missing=SKIP)

    pairs = _call_pairs(mock_ingestor)
    assert any(
        s.endswith("N.Builder.Handle(System.Func<TException, bool>)")
        and t.endswith("N.Builder.Handle.Handle")
        for s, t in pairs
    ), pairs
    assert not any(
        s.endswith("N.Builder.Handle(System.Func<TException, bool>)")
        and t.endswith("N.Builder.Handle")
        for s, t in pairs
    ), pairs


def test_local_functions_accept_defaults_and_expanded_params(
    csharp_project: Path, mock_ingestor: MagicMock
) -> None:
    (csharp_project / "Opt.cs").write_text(
        """namespace Acme;
public class Opt {
    public int Run() {
        int Scale(int x, int factor = 2) => x * factor;
        int Sum(params int[] xs) => xs.Length;
        int Mix(int x, int factor = 1, params int[] tail) => x * factor + tail.Length;
        return Scale(1)
            + Scale(1, 3)
            + Sum()
            + Sum(1, 2, 3)
            + Sum(4)
            + Mix(1)
            + Mix(1, 2, 3, 4);
    }
    int Scale(int x) => 0;
    int Sum() => 0;
}
""",
        encoding="utf-8",
    )
    run_updater(csharp_project, mock_ingestor, skip_if_missing=SKIP)
    sites = sorted(
        ((edge.kwargs.get("properties") or edge.args[3])[cs.KEY_LINE], edge.args[2][2])
        for edge in get_relationships(mock_ingestor, "CALLS")
        if edge.args[0][2].endswith(".Opt.Run")
    )
    assert sites == [
        (line, f"csharp_calls.Opt.Acme.Opt.Run.{name}")
        for line, name in enumerate(
            ("Scale", "Scale", "Sum", "Sum", "Sum", "Mix", "Mix"), 7
        )
    ]


def test_local_functions_reject_missing_required_and_excess_arguments(
    csharp_project: Path, mock_ingestor: MagicMock
) -> None:
    # Incomplete calls in an editor must still respect both bounds.
    (csharp_project / "Incomplete.cs").write_text(
        """
class Incomplete {
    void Run() {
        void Add(int x, int y = 0) { }
        void Many(int first, params int[] rest) { }
        Add();
        Add(1, 2, 3);
        Many();
    }
}
""",
        encoding="utf-8",
    )
    run_updater(csharp_project, mock_ingestor, skip_if_missing=SKIP)
    assert not _call_pairs(mock_ingestor)


def test_out_of_block_local_function_does_not_shadow_enclosing_method(
    csharp_project: Path, mock_ingestor: MagicMock
) -> None:
    (csharp_project / "BlockScope.cs").write_text(
        """
class BlockScope {
    void L() { }
    void M() {
        {
            void L(int a = 0) { }
            L();
        }
        L();
    }
}
""",
        encoding="utf-8",
    )
    run_updater(csharp_project, mock_ingestor, skip_if_missing=SKIP)
    sites = sorted(
        ((edge.kwargs.get("properties") or edge.args[3])[cs.KEY_LINE], edge.args[2][2])
        for edge in get_relationships(mock_ingestor, "CALLS")
        if edge.args[0][2].endswith(".BlockScope.M")
    )
    assert sites == [
        (7, "csharp_calls.BlockScope.BlockScope.M.L"),
        (9, "csharp_calls.BlockScope.BlockScope.L"),
    ]


def test_method_group_argument_is_referenced(
    csharp_project: Path, mock_ingestor: MagicMock
) -> None:
    # A method passed as a METHOD GROUP argument (`Retry(3, EmptyHandler)`)
    # is never an invocation_expression, so it gets no CALLS edge; without a
    # REFERENCES edge every delegate-style default handler reports dead
    # (16 of Polly's first C# dead-code findings, the EmptyHandler family).
    (csharp_project / "Grp.cs").write_text(
        """
namespace N;
public class Grp {
    public void Configure() { Retry(3, EmptyHandler); }
    public void Retry(int count, System.Action handler) { handler(); }
    private static void EmptyHandler() { }
}
""",
        encoding="utf-8",
    )
    run_updater(csharp_project, mock_ingestor, skip_if_missing=SKIP)

    referenced = _reference_targets(mock_ingestor) | _call_targets(mock_ingestor)
    assert any(t.endswith("N.Grp.EmptyHandler") for t in referenced), referenced


def test_method_group_references_whole_overload_family(
    csharp_project: Path, mock_ingestor: MagicMock
) -> None:
    # A method group carries no argument list, so which overload it binds
    # depends on the delegate type we cannot see; the pass must reference
    # EVERY same-name overload of the enclosing type, not the one the
    # arity-blind trie happens to pick (Polly's AsyncRetrySyntax
    # EmptyHandler family: the arity-3 overload reported dead).
    (csharp_project / "Fam.cs").write_text(
        """
namespace N;
public class Fam {
    public void Configure() { Retry(3, Handler); }
    public void Retry(int count, System.Action<int> cb) { }
    private static void Handler(int a) { }
    private static void Handler(int a, int b) { }
}
""",
        encoding="utf-8",
    )
    run_updater(csharp_project, mock_ingestor, skip_if_missing=SKIP)

    refs = _reference_targets(mock_ingestor)
    assert any(t.endswith("N.Fam.Handler(int)") for t in refs), refs
    assert any(t.endswith("N.Fam.Handler(int, int)") for t in refs), refs


def test_generic_call_prefers_generic_overload_across_partial_parts(
    csharp_project: Path, mock_ingestor: MagicMock
) -> None:
    # Polly's ResiliencePipeline: the non-generic partial part declares
    # `M(X) => M<Void>(x)` while another part declares `M<T>(X)` with the
    # SAME parameter arity. A call `M<TResult>(x)` must bind the GENERIC
    # overload, and a plain `M(x)` call the non-generic one; arity alone
    # cannot tell them apart.
    (csharp_project / "PipeCore.cs").write_text(
        """
namespace N;
public partial class Pipe {
    public int Run(int x) { return M(x); }
    private int M(int x) { return M<int>(x); }
}
""",
        encoding="utf-8",
    )
    (csharp_project / "PipeT.cs").write_text(
        """
namespace N;
public partial class Pipe {
    public int RunT(int x) { return M<int>(x); }
    private int M<T>(int x) { return x; }
}
""",
        encoding="utf-8",
    )
    run_updater(csharp_project, mock_ingestor, skip_if_missing=SKIP)

    pairs = _call_pairs(mock_ingestor)
    # The generic call in PipeT binds its own part's generic overload.
    assert any(
        "PipeT" in s and s.endswith("N.Pipe.RunT(int)") and "PipeT" in t
        for s, t in pairs
    ), pairs
    # The plain call in PipeCore binds the non-generic overload.
    assert any(
        "PipeCore" in s and s.endswith("N.Pipe.Run(int)") and "PipeCore" in t
        for s, t in pairs
    ), pairs


def test_base_receiver_binds_base_chain_never_own_override(
    csharp_project: Path, mock_ingestor: MagicMock
) -> None:
    # `base.X()` inside an override must bind the BASE chain: a first-party
    # base's member when one exists, and NOTHING when the base is external
    # (object.Equals) -- the trie fallback was binding the call to the
    # caller's OWN override (a self-loop false positive on every
    # hide-object-members region, Polly's PolicyBuilder).
    (csharp_project / "BaseRecv.cs").write_text(
        """
namespace N;
public class Root {
    public virtual string Report() => "r";
}
public class Mid : Root {
    public override string Report() => base.Report();
    public override string ToString() => base.ToString();
}
""",
        encoding="utf-8",
    )
    run_updater(csharp_project, mock_ingestor, skip_if_missing=SKIP)

    pairs = _call_pairs(mock_ingestor)
    assert any(
        s.endswith("N.Mid.Report") and t.endswith("N.Root.Report") for s, t in pairs
    ), pairs
    assert not any(t.endswith("N.Mid.ToString") for s, t in pairs), pairs
    assert not any(
        s.endswith("N.Mid.Report") and t.endswith("N.Mid.Report") for s, t in pairs
    ), pairs


def test_object_virtual_names_never_bind_by_name_only(
    csharp_project: Path, mock_ingestor: MagicMock
) -> None:
    # `x.GetType()` / `y.ToString()` on untyped receivers resolve to
    # object's virtuals; binding them BY NAME to whatever first-party
    # override exists fabricates edges (19 exposed by the semantic
    # oracle). A typed receiver still binds via the arity path.
    (csharp_project / "ObjVirt.cs").write_text(
        """
namespace N;
public class Weird {
    public new System.Type GetType() => base.GetType();
    public override string ToString() => "w";
}
public class App {
    public string Run(object x) { return x.GetType().ToString(); }
    public string Typed(Weird w) { return w.ToString(); }
}
""",
        encoding="utf-8",
    )
    run_updater(csharp_project, mock_ingestor, skip_if_missing=SKIP)

    pairs = _call_pairs(mock_ingestor)
    assert not any(
        s.endswith("N.App.Run(object)") and t.endswith("N.Weird.GetType")
        for s, t in pairs
    ), pairs
    # The TYPED receiver keeps its correct override binding.
    assert any(
        s.endswith("N.App.Typed(Weird)") and t.endswith("N.Weird.ToString")
        for s, t in pairs
    ), pairs


def test_untyped_member_receiver_never_falls_to_name_trie(
    csharp_project: Path, mock_ingestor: MagicMock
) -> None:
    # `Wrapper.DisposeAsync()` where Wrapper is a property of an
    # UNREGISTERED (BCL) type: a member call whose receiver cannot be
    # typed must not be attributed by bare name -- the trie self-looped it
    # onto the enclosing class's own DisposeAsync (Polly's
    # RateLimiterResilienceStrategy).
    (csharp_project / "UM.cs").write_text(
        """
namespace N;
public class Strategy {
    private System.Threading.RateLimiting.RateLimiter Wrapper { get; }
    public System.Threading.Tasks.ValueTask DisposeAsync() {
        return Wrapper.DisposeAsync();
    }
}
""",
        encoding="utf-8",
    )
    run_updater(csharp_project, mock_ingestor, skip_if_missing=SKIP)

    pairs = _call_pairs(mock_ingestor)
    assert not any(
        s.endswith("N.Strategy.DisposeAsync") and t.endswith("N.Strategy.DisposeAsync")
        for s, t in pairs
    ), pairs


def test_bare_delegate_member_invoke_is_external(
    csharp_project: Path, mock_ingestor: MagicMock
) -> None:
    # `Callback();` where Callback is a delegate-typed PROPERTY of the
    # enclosing type is Action.Invoke, not a method call; the bare-name
    # trie must not bind it to an unrelated first-party member named
    # Callback. The property read stays covered by the read pass.
    (csharp_project / "DI.cs").write_text(
        """
namespace N;
public class OtherArgs {
    public System.Action Callback { get; }
}
public class Timer {
    public System.Action Callback { get; }
    public void Fire() { Callback(); }
}
""",
        encoding="utf-8",
    )
    run_updater(csharp_project, mock_ingestor, skip_if_missing=SKIP)

    pairs = _call_pairs(mock_ingestor)
    assert not any(t.endswith("Callback") and "OtherArgs" in t for s, t in pairs), pairs


def test_same_arity_overload_family_all_receive_calls(
    csharp_project: Path, mock_ingestor: MagicMock
) -> None:
    # Nine switch arms dispatch `FormatExact(value, output)` to nine
    # same-ARITY overloads differing only by parameter TYPE (Serilog's
    # JsonValueFormatter): syntax cannot pick the arm's overload, so the
    # whole same-arity family must receive the CALLS edge or every
    # sibling but one reports dead.
    (csharp_project / "FamArity.cs").write_text(
        """
namespace N;
public class Fmt {
    public void Write(object v) {
        switch (v) {
            case int i: FormatExact(i, 1); break;
            case string s: FormatExact(s, 1); break;
        }
    }
    static void FormatExact(int value, int o) { }
    static void FormatExact(string value, int o) { }
}
""",
        encoding="utf-8",
    )
    run_updater(csharp_project, mock_ingestor, skip_if_missing=SKIP)

    pairs = _call_pairs(mock_ingestor)
    assert any(t.endswith("N.Fmt.FormatExact(int, int)") for s, t in pairs), pairs
    assert any(t.endswith("N.Fmt.FormatExact(string, int)") for s, t in pairs), pairs


def test_static_import_member_call_resolves(
    csharp_project: Path, mock_ingestor: MagicMock
) -> None:
    # `using static` brings the TYPE's members into bare-call scope. Dropping
    # the name-trie fallback for bare calls must not take this with it: the
    # call is unambiguous (one `Twice` in the project) and first-party, so the
    # edge is real, not a name-wide guess (#2005).
    (csharp_project / "Helpers.cs").write_text(
        """
namespace Helpers;
public static class MathHelpers {
    public static int Twice(int x) => x * 2;
}
""",
        encoding="utf-8",
    )
    (csharp_project / "App.cs").write_text(
        """
using static Helpers.MathHelpers;
namespace App;
public class A {
    public int Run() { return Twice(3); }
}
""",
        encoding="utf-8",
    )
    run_updater(csharp_project, mock_ingestor, skip_if_missing=SKIP)

    targets = _call_targets(mock_ingestor)
    assert any(t.endswith("Helpers.MathHelpers.Twice(int)") for t in targets), targets


def test_global_static_import_reaches_every_file(
    csharp_project: Path, mock_ingestor: MagicMock
) -> None:
    # `global using static` puts the type's members in bare-call scope for
    # the whole compilation, not only the file that declares it (Greptile,
    # #2036). Now that a bare miss no longer falls to the name trie, a call
    # in another file reaches the member only through this scope.
    (csharp_project / "Helpers.cs").write_text(
        """
namespace Helpers;
public static class MathHelpers {
    public static int Twice(int x) => x * 2;
}
""",
        encoding="utf-8",
    )
    (csharp_project / "Usings.cs").write_text(
        "global using static Helpers.MathHelpers;\n", encoding="utf-8"
    )
    (csharp_project / "App.cs").write_text(
        """
namespace App;
public class A {
    public int Run() { return Twice(3); }
}
""",
        encoding="utf-8",
    )
    run_updater(csharp_project, mock_ingestor, skip_if_missing=SKIP)

    pairs = _call_pairs(mock_ingestor)
    assert any(
        source.endswith("App.A.Run") and target.endswith("MathHelpers.Twice(int)")
        for source, target in pairs
    ), pairs


def test_bare_calls_bind_defaulted_and_params_overloads(
    csharp_project: Path, mock_ingestor: MagicMock
) -> None:
    # A bare call that omits a defaulted argument or expands a `params`
    # tail matches no overload by exact arity. The name-wide fallback used
    # to catch it; with that closed to bare calls (#2005) the enclosing type
    # and `using static` tiers must accept a compatible arity themselves
    # (CodeRabbit, PR #2036).
    (csharp_project / "Helpers.cs").write_text(
        """
namespace Helpers;
public static class H {
    public static int Opt(int a, int b = 1) => a;
    public static int Many(params int[] xs) => 0;
}
""",
        encoding="utf-8",
    )
    (csharp_project / "App.cs").write_text(
        """
using static Helpers.H;
namespace App;
public class A {
    void Log(string m, int level = 0) { }
    void Sum(params int[] xs) { }
    public void Run() { Log("x"); Sum(1, 2, 3); Opt(1); Many(1, 2); }
}
""",
        encoding="utf-8",
    )
    run_updater(csharp_project, mock_ingestor, skip_if_missing=SKIP)

    targets = {t for s, t in _call_pairs(mock_ingestor) if s.endswith("App.A.Run")}
    for callee in ("A.Log(string, int)", "A.Sum(int[])", "H.Opt(int, int)"):
        assert any(t.endswith(callee) for t in targets), (callee, targets)
    assert any(t.endswith("H.Many(int[])") for t in targets), targets


def test_null_conditional_calls_keep_the_receiver_and_chain_result(
    csharp_project: Path, mock_ingestor: MagicMock
) -> None:
    (csharp_project / "N.cs").write_text(
        """#nullable enable
namespace Acme
{
    public class Sink
    {
        public void Emit(string s) { }
        public Sink Next() => this;
    }
    public class Other
    {
        public void Emit(string s) { }
        public Other Next() => this;
    }
    public class Pipeline
    {
        private Sink? _sink;
        public Pipeline(Sink? sink) { _sink = sink; }
        public void Local(Sink? s) { s?.Emit("a"); }
        public void Field() { _sink?.Emit("b"); }
        public void This() { this._sink?.Emit("c"); }
        public void Chain(Sink? s) { s?.Next().Emit("d"); }
        public void NullForgiving(Sink? s) { s!.Emit("e"); }
        public void Twice(Sink? s) { s?.Next()?.Emit("g"); }
        public void Plain(Sink s) { s.Emit("f"); }
    }
}
""",
        encoding="utf-8",
    )
    run_updater(csharp_project, mock_ingestor, skip_if_missing=SKIP)
    targets = {
        (
            edge.args[0][2].split(".")[-1],
            edge.args[2][2].split("Acme.")[-1],
            (edge.kwargs.get("properties") or edge.args[3])[cs.KEY_RESOLUTION],
        )
        for edge in get_relationships(mock_ingestor, cs.RelationshipType.CALLS)
        if ".Pipeline." in edge.args[0][2]
    }
    callers = {
        "Local(Sink)",
        "Field",
        "This",
        "Chain(Sink)",
        "Twice(Sink)",
        "NullForgiving(Sink)",
        "Plain(Sink)",
    }
    assert targets == {
        (caller, "Sink.Emit(string)", cs.EdgeResolution.EXACT) for caller in callers
    } | {
        (caller, "Sink.Next", cs.EdgeResolution.EXACT)
        for caller in ("Chain(Sink)", "Twice(Sink)")
    }


def test_members_read_behind_a_null_conditional_type_their_calls(
    csharp_project: Path, mock_ingestor: MagicMock
) -> None:
    """The `.Sink` of `h?.Sink.Emit()` is read from `h`, which stands apart
    from it in the tree, before the `?.`."""
    (csharp_project / "N.cs").write_text(
        """#nullable enable
namespace Acme
{
    public class Sink
    {
        public void Emit(string s) { }
        public Sink Next() => this;
    }
    public class Other
    {
        public void Emit(string s) { }
        public Other Next() => this;
    }
    public class Holder
    {
        public Sink Sink = new Sink();
        public Holder Inner = new Holder();
    }
    public class Pipeline
    {
        private Holder? _holder;
        public void Member(Holder? h) { h?.Sink.Emit("a"); }
        public void Twice(Holder? h) { h?.Inner?.Sink?.Emit("b"); }
        public void Deep(Holder? h) { h?.Inner.Sink.Emit("c"); }
        public void Field() { _holder?.Sink.Emit("d"); }
        public void Grouped(Holder? h) { (h?.Sink)!.Emit("e"); }
        public void Forgiven(Holder? h) { h?.Sink!.Emit("f"); }
        public void Unknown(Missing? m) { m?.Sink.Emit("g"); }
    }
}
""",
        encoding="utf-8",
    )
    run_updater(csharp_project, mock_ingestor, skip_if_missing=SKIP)
    targets = {
        (
            edge.args[0][2].split(".Pipeline.")[-1],
            edge.args[2][2].split("Acme.")[-1],
            (edge.kwargs.get("properties") or edge.args[3])[cs.KEY_RESOLUTION],
        )
        for edge in get_relationships(mock_ingestor, cs.RelationshipType.CALLS)
        if ".Pipeline." in edge.args[0][2]
    }
    assert targets == {
        (caller, "Sink.Emit(string)", cs.EdgeResolution.EXACT)
        for caller in (
            "Member(Holder)",
            "Twice(Holder)",
            "Deep(Holder)",
            "Field",
            "Grouped(Holder)",
            "Forgiven(Holder)",
        )
    }


def test_a_local_holds_what_a_null_conditional_call_returns(
    csharp_project: Path, mock_ingestor: MagicMock
) -> None:
    (csharp_project / "N.cs").write_text(
        """#nullable enable
namespace Acme
{
    public class Sink
    {
        public void Emit(string s) { }
        public Sink Next() => this;
    }
    public class Other
    {
        public void Emit(string s) { }
        public Other Next() => this;
    }
    public class Pipeline
    {
        public void Local(Sink? s) { var n = s?.Next(); n.Emit("a"); }
        public void Grouped(Sink? s) { (s?.Next())!.Emit("b"); }
    }
}
""",
        encoding="utf-8",
    )
    run_updater(csharp_project, mock_ingestor, skip_if_missing=SKIP)
    emitted = {
        (edge.args[0][2].split(".Pipeline.")[-1], edge.args[2][2].split("Acme.")[-1])
        for edge in get_relationships(mock_ingestor, cs.RelationshipType.CALLS)
        if edge.args[2][2].endswith(".Emit(string)")
    }
    assert emitted == {
        ("Local(Sink)", "Sink.Emit(string)"),
        ("Grouped(Sink)", "Sink.Emit(string)"),
    }


# What a receiver says of itself: its type is read off the expression, and it
# is no type of the project (issue #4390).
_FRAMEWORK_VALUES = {
    "string": ('" a "', "Trim()"),
    "string_with_dot": ('"a.b"', "Trim()"),
    "string_with_split_parens": ('"f(a.b)"', "Trim()"),
    "string_with_angle": ('"<a.b"', "Trim()"),
    "string_with_quote": (r'"a\".b"', "Trim()"),
    "string_naming_a_type": ('"A.Real"', "Trim()"),
    "verbatim": ('@"c:\\x "".y"" (z.w)"', "Trim()"),
    "raw": ('"""a "b".c (d.e) <f"""', "Trim()"),
    "interpolated": ('$"a.{x}"', "Trim()"),
    "interpolated_call": ('$"{Find(a.b)} <"', "Trim()"),
    "null_conditional": ('" a "?', "Trim()"),
    "concatenation": ('("a.b" + x)', "Trim()"),
    "char": ("'.'", "GetTypeCode()"),
    "int": ("1", "GetTypeCode()"),
    "real": ("1.5", "GetTypeCode()"),
    "bool": ("true", "GetTypeCode()"),
    "typeof_qualified": ("typeof(A.Real)", "GetMethods()"),
    "typeof_nested": ("typeof(A.Outer.Inner)", "GetMethods()"),
    "typeof_generic": ("typeof(List<A.Real>)", "GetMethods()"),
    "typeof_open_generic": ("typeof(A.Box<>)", "GetMethods()"),
    "typeof_parenthesized": ("(typeof(A.Real))", "GetMethods()"),
    "nameof": ("nameof(A.Real)", "Trim()"),
    "sizeof": ("sizeof(A.Point)", "GetTypeCode()"),
    "default_framework": ("default(System.Guid)", "ToByteArray()"),
    "cast_framework": ("((System.Uri)x)", "IsWellFormedOriginalString()"),
    "new_framework": ("new System.Uri(a.b)", "IsWellFormedOriginalString()"),
    "array": ("new A.Real[1]", "Initialize()"),
    "tuple": ("(a.b, 1)", "CompareTo((a.b, 1))"),
}
_PROJECT_VALUES = {
    "default": "default(A.Real)",
    "cast": "((A.Real)x)",
    "as_cast": "(x as A.Real)",
    "new": "new A.Real(a.b)",
}


def _receiver_call_targets(
    project: Path,
    mock_ingestor: MagicMock,
    receiver: str,
    sources: str,
    call: str = "Zap()",
    constraint: str = "class",
) -> set[str]:
    (project / "Real.cs").write_text(
        """
namespace A;
public class Real : System.IO.MemoryStream
{
    public Real(object o = null) { }
    public void Own() { }
}
public struct Point { }
public class Box<T> { }
public class Outer { public class Inner { } }
""",
        encoding="utf-8",
    )
    (project / "Other.cs").write_text(sources, encoding="utf-8")
    (project / "App.cs").write_text(
        f"""
using System.Collections.Generic;
namespace C;
public class App {{
    static dynamic Find(object o) {{ return o; }}
    public unsafe void Run<T>(object x, dynamic a, dynamic b) where T : {constraint}
    {{
        {receiver}.{call};
    }}
}}
""",
        encoding="utf-8",
    )
    run_updater(project, mock_ingestor, skip_if_missing=SKIP)
    method = call.partition("(")[0]
    return {
        target
        for source, target in _call_pairs(mock_ingestor)
        if ".C.App.Run" in source and target.split("(")[0].endswith(f".{method}")
    }


_LONE_METHOD = """
namespace B;
public class Lone { public object Zap() { return null; } }
"""


@pytest.mark.parametrize(
    ("receiver", "call"),
    [
        *_FRAMEWORK_VALUES.values(),
        *((receiver, "Flush()") for receiver in _PROJECT_VALUES.values()),
    ],
    ids=[*_FRAMEWORK_VALUES, *_PROJECT_VALUES],
)
def test_receiver_of_known_type_is_not_bound_by_name(
    csharp_project: Path, mock_ingestor: MagicMock, receiver: str, call: str
) -> None:
    # `Flush` is a method `A.Real` has from its framework base.
    method = call.partition("(")[0]
    parameter = "object o" if call != f"{method}()" else ""
    targets = _receiver_call_targets(
        csharp_project,
        mock_ingestor,
        receiver,
        f"""
namespace B;
public class Lone {{ public object {method}({parameter}) {{ return null; }} }}
""",
        call=call,
    )
    assert not targets


@pytest.mark.parametrize("receiver", _PROJECT_VALUES.values(), ids=_PROJECT_VALUES)
def test_receiver_of_project_type_binds_its_own_method(
    csharp_project: Path, mock_ingestor: MagicMock, receiver: str
) -> None:
    targets = _receiver_call_targets(
        csharp_project, mock_ingestor, receiver, _LONE_METHOD, call="Own()"
    )
    assert any(t.endswith("A.Real.Own") for t in targets), targets


@pytest.mark.parametrize(
    "receiver",
    ["(a.b as T)", "(a.b as dynamic)", "(a.b as W)", "Find(a.b)", "a[0]"],
)
def test_receiver_of_unread_type_is_still_bound_by_name(
    csharp_project: Path, mock_ingestor: MagicMock, receiver: str
) -> None:
    # A type parameter, `dynamic`, a global alias, and a call or an element
    # whose type is not read may all be the class that declares the method.
    targets = _receiver_call_targets(
        csharp_project,
        mock_ingestor,
        receiver,
        f"global using W = B.Lone;\n{_LONE_METHOD}",
        constraint="B.Lone",
    )
    assert any(t.endswith("B.Lone.Zap") for t in targets), targets


@pytest.mark.parametrize("using", ["", "global using E;\n"], ids=["unseen", "seen"])
@pytest.mark.parametrize(
    ("receiver", "extended"),
    [
        ('" a "', "string"),
        ('"a.b"', "object"),
        ("1", "int"),
        ("typeof(A.Real)", "System.Type"),
        ("typeof(A.Real)", "Type"),
        ("nameof(A.Real)", "string"),
        ("sizeof(A.Point)", "int"),
        ("default(A.Real)", "A.Real"),
    ],
)
def test_extension_method_binds_receiver_of_known_type(
    csharp_project: Path,
    mock_ingestor: MagicMock,
    receiver: str,
    extended: str,
    using: str,
) -> None:
    # "unseen": the project file may import the namespace (`<Using>`).
    targets = _receiver_call_targets(
        csharp_project,
        mock_ingestor,
        receiver,
        f"""{using}using System;
namespace E;
public static class Ext {{ public static void Zap(this {extended} s) {{ }} }}
""",
    )
    assert any(t.startswith(f"{csharp_project.name}.Other.E.Ext.Zap(") for t in targets)


@pytest.mark.parametrize(
    ("receiver", "extended"),
    [('" a "', "string"), ("typeof(A.Real)", "System.Type")],
)
def test_extension_block_method_binds_receiver_of_known_type(
    csharp_project: Path, mock_ingestor: MagicMock, receiver: str, extended: str
) -> None:
    targets = _receiver_call_targets(
        csharp_project,
        mock_ingestor,
        receiver,
        f"""
namespace E;
public static class Ext {{
    extension({extended} s) {{ public void Zap() {{ }} }}
}}
""",
    )
    assert any(t.endswith("E.Ext.Zap") for t in targets), targets


def test_receiver_whose_base_is_an_unjoined_partial_type_keeps_its_method(
    csharp_project: Path, mock_ingestor: MagicMock
) -> None:
    # The two parts of `Token` are not joined and `Value` derives from the one
    # without `Zap` (Newtonsoft.Json's JValue and JToken.ToObject).
    (csharp_project / "Token.cs").write_text(
        """
namespace L
{
    public abstract partial class Token : System.ICloneable
#if DYNAMIC
        , System.IFormattable
#endif
    {
        public object Zap() { return null; }
        public object Zap(int i) { return null; }
        public object Clone() { return null; }
    }
}
""",
        encoding="utf-8",
    )
    (csharp_project / "Token.Async.cs").write_text(
        "namespace L { public abstract partial class Token { } }", encoding="utf-8"
    )
    targets = _receiver_call_targets(
        csharp_project,
        mock_ingestor,
        "new L.Value(a.b)",
        "namespace L { public class Value : Token { public Value(object o) { } } }",
    )
    assert any(".L.Token.Zap" in t for t in targets), targets


@pytest.mark.parametrize(
    ("target", "namespace", "lone"),
    [
        ("B.Lone<int>", "namespace B;", "B.Lone"),
        ("B.Lone<A.Real>", "namespace B;", "B.Lone"),
        ("Lone<int>", "", "Lone"),
    ],
)
def test_receiver_of_generic_alias_type_is_still_bound_by_name(
    csharp_project: Path,
    mock_ingestor: MagicMock,
    target: str,
    namespace: str,
    lone: str,
) -> None:
    targets = _receiver_call_targets(
        csharp_project,
        mock_ingestor,
        "(a.b as W)",
        f"""global using W = {target};
{namespace}
public class Lone<T> {{ public object Zap() {{ return null; }} }}
""",
    )
    assert any(t.endswith(f".Other.{lone}.Zap") for t in targets), targets


CAPTURE_TYPES = """
public class A { }
public class B { }
public class Sink {
    public void Take(A a) { }
    public void Take(B b) { }
}
public class Reversed {
    public void Take(B b) { }
    public void Take(A a) { }
}
"""


def _take_calls(
    project: Path, mock_ingestor: MagicMock, method: str
) -> set[tuple[str, str, str]]:
    (project / "C.cs").write_text(
        f"{CAPTURE_TYPES}\npublic class C {{\n{method}\n}}\n", encoding="utf-8"
    )
    run_updater(project, mock_ingestor, skip_if_missing=SKIP)
    return {
        (
            edge.args[0][2].split(".")[-1],
            ".".join(edge.args[2][2].split(".")[-2:]),
            (edge.kwargs.get("properties") or edge.args[3])[cs.KEY_RESOLUTION],
        )
        for edge in get_relationships(mock_ingestor, cs.RelationshipType.CALLS)
        if ".Take(" in edge.args[2][2]
    }


@pytest.mark.parametrize(
    ("method", "caller", "callee"),
    [
        pytest.param(
            "void Outer(Sink sink) { void Inner(B y) { sink.Take(y); } }",
            "Inner",
            "Sink.Take(B)",
            id="parameter",
        ),
        pytest.param(
            "void Outer(Reversed sink) { void Inner(A y) { sink.Take(y); } }",
            "Inner",
            "Reversed.Take(A)",
            id="parameter-overloads-reversed",
        ),
        pytest.param(
            "void Outer(Sink sink) { void Inner() { sink.Take(new B()); } }",
            "Inner",
            "Sink.Take(B)",
            id="no-own-parameters",
        ),
        pytest.param(
            "void Outer() { var sink = new Sink(); B y = new B();"
            " void Inner() { sink.Take(y); } }",
            "Inner",
            "Sink.Take(B)",
            id="locals",
        ),
        pytest.param(
            "void Outer(Sink sink) { void Inner(B y) {"
            " void Inner2() { sink.Take(y); } } }",
            "Inner2",
            "Sink.Take(B)",
            id="two-levels-out",
        ),
        pytest.param(
            "void Outer(Reversed sink) { void Inner(Sink sink, B y) {"
            " void Inner2() { sink.Take(y); } } }",
            "Inner2",
            "Sink.Take(B)",
            id="nearest-declaration-wins",
        ),
    ],
)
def test_local_function_types_what_it_captures(
    csharp_project: Path,
    mock_ingestor: MagicMock,
    method: str,
    caller: str,
    callee: str,
) -> None:
    calls = _take_calls(csharp_project, mock_ingestor, method)
    assert {(s.split("(")[0], t, r) for s, t, r in calls} == {
        (caller, callee, cs.EdgeResolution.EXACT)
    }


def test_local_function_redeclaring_a_name_hides_the_captured_type(
    csharp_project: Path, mock_ingestor: MagicMock
) -> None:
    # `sink` in Inner is its own local, of a type nothing here declares, so
    # Outer's Sink must not type it.
    calls = _take_calls(
        csharp_project,
        mock_ingestor,
        "void Outer(Sink sink) { void Inner(B y) {"
        " var sink = Missing.Make(); sink.Take(y); } }",
    )
    assert not {c for c in calls if c[2] == cs.EdgeResolution.EXACT}, calls


@pytest.mark.parametrize(
    "value", ["Make()", "new Reversed()"], ids=["call-result", "creation"]
)
@pytest.mark.parametrize(
    ("template", "caller"),
    [
        pytest.param(
            "void Outer(Sink sink) {{ void Inner() {{ {} }} }}",
            "Inner",
            id="in-local-function",
        ),
        pytest.param("void Outer(Sink sink) {{ {} }}", "Outer", id="in-method"),
    ],
)
def test_lambda_local_hides_the_outer_name(
    csharp_project: Path,
    mock_ingestor: MagicMock,
    template: str,
    caller: str,
    value: str,
) -> None:
    body = f"System.Action f = () => {{ var sink = {value}; sink.Take(new B()); }};"
    calls = _take_calls(
        csharp_project,
        mock_ingestor,
        f"static Reversed Make() => null; {template.format(body)}",
    )
    assert {(s.split("(")[0], t, r) for s, t, r in calls} == {
        (caller, "Reversed.Take(B)", cs.EdgeResolution.EXACT)
    }
