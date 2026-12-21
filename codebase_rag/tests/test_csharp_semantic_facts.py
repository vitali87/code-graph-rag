# C# Roslyn hybrid frontend (issue #738), the full semantic set: exact
# overload resolution and extension binding via per-invocation call facts,
# exact partial-class symbol identity via declaration-location groups, and
# LINQ query-operator CALLS edges that query syntax hides from tree-sitter
# (a query expression has no invocation nodes). All joins are location-keyed
# and degrade to the tree-sitter heuristics on any key miss, so these tests
# drive the wiring with synthetic facts and need no dotnet toolchain.


import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag import graph_updater as gu
from codebase_rag.parsers.csharp_frontend import (
    CSharpCallSite,
    CSharpQueryCall,
    CSharpSemanticFacts,
)
from codebase_rag.parsers.csharp_frontend.frontend import _parse_payload
from codebase_rag.tests.conftest import (
    get_relationships,
    run_updater,
)

SKIP = "c_sharp"


_CSPROJ = """<Project Sdk="Microsoft.NET.Sdk">
  <PropertyGroup>
    <TargetFramework>net8.0</TargetFramework>
  </PropertyGroup>
</Project>
"""


def _loc(source: str, needle: str) -> tuple[int, int]:
    # (1-based line, 0-based col) of the first occurrence of `needle`,
    # matching tree-sitter/Roslyn location conventions for ASCII sources.
    for line_no, line in enumerate(source.splitlines(), 1):
        if (col := line.find(needle)) >= 0:
            return line_no, col
    raise AssertionError(needle)


def _pairs(mock_ingestor: MagicMock, rel_type: str) -> set[tuple[str, str]]:
    return {
        (c.args[0][2], c.args[2][2]) for c in get_relationships(mock_ingestor, rel_type)
    }


def _has(pairs: set[tuple[str, str]], caller_suffix: str, callee_suffix: str) -> bool:
    return any(
        ca.endswith(caller_suffix) and ce.endswith(callee_suffix) for ca, ce in pairs
    )


def _hybrid(monkeypatch: pytest.MonkeyPatch, facts: CSharpSemanticFacts) -> None:
    # The C# frontend now runs behind the LanguageFrontend registry (issue #1178),
    # so patch the toolchain gate and the Roslyn runner where the ADAPTER binds them.
    from codebase_rag.parsers.frontends import csharp as csharp_fe

    monkeypatch.setattr(gu.settings, "CSHARP_FRONTEND", cs.CSharpFrontend.HYBRID)
    monkeypatch.setattr(csharp_fe, "csharp_frontend_available", lambda: True)
    monkeypatch.setattr(
        csharp_fe, "run_csharp_frontend", lambda repo_path, ignored_dirs: facts
    )


def test_parse_payload_reads_semantic_fact_sections() -> None:
    payload = json.dumps(
        {
            "types": [
                {
                    "file": "F.cs",
                    "line": 3,
                    "name": "Button",
                    "bases": [{"name": "Widget", "kind": "class"}],
                }
            ],
            "calls": [
                {
                    "file": "A.cs",
                    "line": 5,
                    "col": 8,
                    "name": "Handle",
                    "tfile": "B.cs",
                    "tline": 3,
                    "tcol": 4,
                }
            ],
            "partials": [[{"file": "A.cs", "line": 1}, {"file": "C.cs", "line": 2}]],
            "queries": [
                {
                    "file": "A.cs",
                    "line": 9,
                    "col": 4,
                    "name": "Select",
                    "tfile": "B.cs",
                    "tline": 7,
                    "tcol": 4,
                }
            ],
            "externals": [{"file": "A.cs", "line": 11, "col": 8, "name": "WriteLine"}],
        }
    )
    facts = _parse_payload(payload)
    assert facts.base_kinds[("F.cs", 3)]["Widget"] == "class"
    assert facts.call_sites[("A.cs", 5, 8, "Handle")] == CSharpCallSite(
        "Handle", "B.cs", 3, 4
    )
    assert facts.partial_groups == [[("A.cs", 1), ("C.cs", 2)]]
    assert facts.query_calls == [CSharpQueryCall("A.cs", 9, 4, "B.cs", 7, 4)]
    assert facts.external_sites == {("A.cs", 11, 8, "WriteLine")}


_OVERLOAD_SRC = """namespace N;

public class C
{
    public void Handle(int x) { }
    public void Handle(string s) { }
}

public class App
{
    public C Make() { return new C(); }

    public void Go()
    {
        Make().Handle("x");
    }

    public void GoSafe(C c)
    {
        c?.Handle("y");
    }
}
"""


def test_call_fact_resolves_chained_receiver_to_exact_overload(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # `Make().Handle("x")`: the receiver is a chained call the tree-sitter
    # engine cannot type, and the two overloads share arity 1 so no
    # heuristic may guess. The Roslyn call fact (keyed on the callee NAME
    # token, since nested invocations share an expression start) binds the
    # exact string overload.
    root = temp_repo / "overloadproj"
    root.mkdir()
    (root / "Code.cs").write_text(_OVERLOAD_SRC, encoding="utf-8")
    (root / "Sample.csproj").write_text(_CSPROJ, encoding="utf-8")

    call_line, call_col = _loc(_OVERLOAD_SRC, 'Handle("x")')
    target_line, target_col = _loc(_OVERLOAD_SRC, "public void Handle(string s)")
    facts = CSharpSemanticFacts(
        base_kinds={},
        call_sites={
            ("Code.cs", call_line, call_col, "Handle"): CSharpCallSite(
                "Handle", "Code.cs", target_line, target_col
            )
        },
        partial_groups=[],
        query_calls=[],
        external_sites=set(),
        arg_flows={},
        bind_flows={},
        out_writes={},
    )
    _hybrid(monkeypatch, facts)

    ingestor = MagicMock()
    run_updater(root, ingestor, skip_if_missing=SKIP)

    calls = _pairs(ingestor, "CALLS")
    assert _has(calls, "N.App.Go", "N.C.Handle(string)"), calls
    # Scoped to the fact-driven caller: GoSafe has no fact in THIS test, so
    # its call legitimately falls back to the arity heuristic's guess.
    assert not any(
        ca.endswith("N.App.Go") and ce.endswith("Handle(int)") for ca, ce in calls
    ), calls


_BARE_FANOUT_SRC = """namespace N;

public class C
{
    public void Go()
    {
        Format(1);
    }

    public void Format(int i) { }

    public void Format(string s) { }
}
"""


def test_call_fact_suppresses_same_arity_family_fanout(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A bare `Format(1)` with a Roslyn call fact is the COMPILER's overload
    # choice: the same-arity family fan-out (which keeps type-dispatched
    # switch families reachable when only arity is known) must NOT fire, or
    # it would revive the provably-uncalled `Format(string)` sibling in
    # dead-code output.
    root = temp_repo / "barefanproj"
    root.mkdir()
    (root / "Code.cs").write_text(_BARE_FANOUT_SRC, encoding="utf-8")
    (root / "Sample.csproj").write_text(_CSPROJ, encoding="utf-8")

    call_line, call_col = _loc(_BARE_FANOUT_SRC, "Format(1)")
    target_line, target_col = _loc(_BARE_FANOUT_SRC, "public void Format(int i)")
    facts = CSharpSemanticFacts(
        base_kinds={},
        call_sites={
            ("Code.cs", call_line, call_col, "Format"): CSharpCallSite(
                "Format", "Code.cs", target_line, target_col
            )
        },
        partial_groups=[],
        query_calls=[],
        external_sites=set(),
        arg_flows={},
        bind_flows={},
        out_writes={},
    )
    _hybrid(monkeypatch, facts)

    ingestor = MagicMock()
    run_updater(root, ingestor, skip_if_missing=SKIP)

    calls = _pairs(ingestor, "CALLS")
    assert _has(calls, "N.C.Go", "N.C.Format(int)"), calls
    assert not _has(calls, "N.C.Go", "N.C.Format(string)"), calls


_EXTERNAL_SITE_SRC = """namespace N;

public class Helper
{
    public void Dispose() { }
}

public class App
{
    public void Ping() { }

    public void Run(object value)
    {
        Ping();
        if (value is System.IDisposable disposable)
        {
            disposable.Dispose();
        }
    }
}
"""


def test_external_site_fact_suppresses_name_trie_fallback(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # `disposable.Dispose()` on a pattern variable: the local-type collector
    # never tracks it, so the name trie fabricates a CALLS edge onto the
    # unrelated first-party Helper.Dispose. Roslyn KNOWS the site resolves
    # to metadata; its external-site fact must suppress the fallback (the
    # measured Polly residual: 55 fps, all of this class).
    root = temp_repo / "extsiteproj"
    root.mkdir()
    (root / "Code.cs").write_text(_EXTERNAL_SITE_SRC, encoding="utf-8")
    (root / "Sample.csproj").write_text(_CSPROJ, encoding="utf-8")

    call_line, call_col = _loc(_EXTERNAL_SITE_SRC, "Dispose();")
    facts = CSharpSemanticFacts(
        base_kinds={},
        call_sites={},
        partial_groups=[],
        query_calls=[],
        external_sites={("Code.cs", call_line, call_col, "Dispose")},
        arg_flows={},
        bind_flows={},
        out_writes={},
    )
    _hybrid(monkeypatch, facts)

    ingestor = MagicMock()
    run_updater(root, ingestor, skip_if_missing=SKIP)

    calls = _pairs(ingestor, "CALLS")
    assert not _has(calls, "N.App.Run(object)", "N.Helper.Dispose"), calls
    assert _has(calls, "N.App.Run(object)", "N.App.Ping"), calls


_PART_A = """namespace N;

public partial class W
{
}
"""


_PART_B = """namespace N;

public partial class W
{
    public void FromOther() { }
}
"""


_PART_CALLER = """namespace N;

public class Decoy
{
    public void FromOther(int a) { }
}

public class User
{
    public void Go(W w)
    {
        w.FromOther();
    }
}
"""


def test_partial_fact_merges_parts_across_directories(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The syntactic grouping deliberately under-merges: partial parts in
    # DIFFERENT directories of one project stay separate (the directory key
    # exists to avoid cross-project merges), so `w.FromOther()` is ambiguous
    # between two W candidates and stays unresolved (Decoy's same-named
    # method blocks the simple-name fallback). The Roslyn partial fact
    # carries exact symbol identity, so the parts merge and the member on
    # the other part binds.
    root = temp_repo / "partialproj"
    (root / "dirA").mkdir(parents=True)
    (root / "dirB").mkdir()
    (root / "dirA" / "Part1.cs").write_text(_PART_A, encoding="utf-8")
    (root / "dirB" / "Part2.cs").write_text(_PART_B, encoding="utf-8")
    (root / "Caller.cs").write_text(_PART_CALLER, encoding="utf-8")
    (root / "Sample.csproj").write_text(_CSPROJ, encoding="utf-8")

    line_a, _ = _loc(_PART_A, "public partial class W")
    line_b, _ = _loc(_PART_B, "public partial class W")
    facts = CSharpSemanticFacts(
        base_kinds={},
        call_sites={},
        partial_groups=[[("dirA/Part1.cs", line_a), ("dirB/Part2.cs", line_b)]],
        query_calls=[],
        external_sites=set(),
        arg_flows={},
        bind_flows={},
        out_writes={},
    )
    _hybrid(monkeypatch, facts)

    ingestor = MagicMock()
    run_updater(root, ingestor, skip_if_missing=SKIP)

    calls = _pairs(ingestor, "CALLS")
    assert _has(calls, "N.User.Go(W)", "N.W.FromOther"), calls
    assert not any(ce.endswith("Decoy.FromOther(int)") for _, ce in calls), calls


_LINQ_OPS = """namespace N;

public static class Ops
{
    public static object Select(this Src s, object f)
    {
        return f;
    }
}
"""


_LINQ_SRC_TYPE = """namespace N;

public class Src
{
}
"""


_LINQ_QUERY = """namespace N;

public class Q
{
    public object Go(Src s)
    {
        return from x in s select x;
    }
}
"""


def test_query_fact_emits_calls_edge_for_linq_operator(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Query syntax has NO invocation nodes, so tree-sitter can never emit
    # the `select` -> Ops.Select edge; the Roslyn query fact adds it, keyed
    # on the enclosing member's declaration location.
    root = temp_repo / "linqproj"
    root.mkdir()
    (root / "Ops.cs").write_text(_LINQ_OPS, encoding="utf-8")
    (root / "Src.cs").write_text(_LINQ_SRC_TYPE, encoding="utf-8")
    (root / "Q.cs").write_text(_LINQ_QUERY, encoding="utf-8")
    (root / "Sample.csproj").write_text(_CSPROJ, encoding="utf-8")

    caller_line, caller_col = _loc(_LINQ_QUERY, "public object Go(Src s)")
    target_line, target_col = _loc(_LINQ_OPS, "public static object Select")
    facts = CSharpSemanticFacts(
        base_kinds={},
        call_sites={},
        partial_groups=[],
        query_calls=[
            CSharpQueryCall(
                "Q.cs", caller_line, caller_col, "Ops.cs", target_line, target_col
            )
        ],
        external_sites=set(),
        arg_flows={},
        bind_flows={},
        out_writes={},
    )
    _hybrid(monkeypatch, facts)

    ingestor = MagicMock()
    run_updater(root, ingestor, skip_if_missing=SKIP)

    calls = _pairs(ingestor, "CALLS")
    assert _has(calls, "N.Q.Go(Src)", "N.Ops.Select(Src, object)"), calls


_E2E_LINQ = """using System;

namespace N;

public class Src
{
}

public static class Ops
{
    public static Src Select(this Src s, Func<int, int> f)
    {
        return s;
    }
}

public class Q
{
    public Src Go(Src s)
    {
        return from x in s select x;
    }
}
"""


def test_hybrid_end_to_end_produces_semantic_edges(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The full pipeline with REAL Roslyn facts (no synthetic maps): proves
    # the tool's emitted line/col keys actually match tree-sitter's node
    # positions and the Pass-2 registries, end to end.
    from codebase_rag.parsers.csharp_frontend import (
        csharp_frontend_available,
        run_csharp_frontend,
    )

    if not csharp_frontend_available():
        pytest.skip("dotnet not available")
    root = temp_repo / "hybride2e"
    (root / "dirA").mkdir(parents=True)
    (root / "dirB").mkdir()
    (root / "Code.cs").write_text(_OVERLOAD_SRC, encoding="utf-8")
    (root / "Linq.cs").write_text(_E2E_LINQ, encoding="utf-8")
    (root / "dirA" / "Part1.cs").write_text(_PART_A, encoding="utf-8")
    (root / "dirB" / "Part2.cs").write_text(_PART_B, encoding="utf-8")
    (root / "Caller.cs").write_text(_PART_CALLER, encoding="utf-8")
    (root / "Sample.csproj").write_text(_CSPROJ, encoding="utf-8")

    facts = run_csharp_frontend(root)
    if not facts.call_sites:
        pytest.skip("Roslyn frontend could not build/restore in this environment")

    monkeypatch.setattr(gu.settings, "CSHARP_FRONTEND", cs.CSharpFrontend.HYBRID)
    ingestor = MagicMock()
    run_updater(root, ingestor, skip_if_missing=SKIP)

    calls = _pairs(ingestor, "CALLS")
    assert _has(calls, "N.App.Go", "N.C.Handle(string)"), calls
    # The conditional-access form binds through the real Roslyn fact too.
    assert _has(calls, "N.App.GoSafe(C)", "N.C.Handle(string)"), calls
    assert not any(ce.endswith("Handle(int)") for _, ce in calls), calls
    assert _has(calls, "N.User.Go(W)", "N.W.FromOther"), calls
    assert any(
        ca.endswith("N.Q.Go(Src)") and ".Ops.Select(" in ce for ca, ce in calls
    ), calls


def test_frontend_off_clears_stale_semantic_facts(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Watch-mode reset must cover the new fact stores, not just base kinds:
    # a later run with the frontend off may not keep binding stale targets.
    from codebase_rag.parser_loader import load_parsers

    parsers, queries = load_parsers()
    updater = gu.GraphUpdater(
        ingestor=MagicMock(), repo_path=temp_repo, parsers=parsers, queries=queries
    )
    dp = updater.factory.definition_processor
    dp.csharp_call_sites[("Stale.cs", 1, 0, "Old")] = CSharpCallSite(
        "Old", "Stale.cs", 2, 0
    )
    updater._csharp_partial_decls = [[("Stale.cs", 1)]]
    updater._csharp_query_calls = [CSharpQueryCall("Stale.cs", 1, 0, "Stale.cs", 2, 0)]
    monkeypatch.setattr(gu.settings, "CSHARP_FRONTEND", cs.CSharpFrontend.TREESITTER)

    updater._run_csharp_frontend()

    assert dp.csharp_call_sites == {}
    assert updater._csharp_partial_decls == []
    assert updater._csharp_query_calls == []
