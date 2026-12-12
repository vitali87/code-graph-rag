"""An arity-ambiguous call to an overloaded extension method calls the set.

Two `Ext(this Calc c, ...)` overloads of one static class, both matching the
call's argument count, were refused as if they were a name colliding across
static classes, so `c.Ext(5)` had no CALLS edge at all, while the same
ambiguity among a class's own overloads fans out to every candidate (issue
#2839).
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.tests.conftest import get_relationships, run_updater

SKIP = "c_sharp"


_ISSUE = """\
namespace Demo;

internal class Calc
{
    internal int Add(int a) { return a; }
    internal int Add(string a) { return 0; }
    internal int CallInst(External x) { return Add(x); }
}

internal static class Exts
{
    internal static int Ext(this Calc c, int a) { return a; }
    internal static int Ext(this Calc c, string a) { return 0; }
}

internal class App
{
    internal int CallExt(Calc c, External x) { return c.Ext(x); }
    internal int CallExact(Calc c) { return c.Ext(5); }
}
"""


def _class_and_method(qn: str) -> str:
    # Split off the signature first: a qualified parameter type
    # (`Ext(N.Calc, int)`) has dots of its own.
    base, _, signature = qn.partition("(")
    return ".".join(base.rsplit(".", 2)[-2:]) + "(" + signature


def _callees(mock_ingestor: MagicMock, caller_suffix: str) -> set[str]:
    return set(_verdicts(mock_ingestor, caller_suffix))


def _verdicts(mock_ingestor: MagicMock, caller_suffix: str) -> dict[str, str]:
    return {
        _class_and_method(str(c.args[2][2])): str(
            (c.kwargs.get("properties") or {}).get(cs.KEY_RESOLUTION)
        )
        for c in get_relationships(mock_ingestor, "CALLS")
        if str(c.args[0][2]).split("(", 1)[0].endswith(caller_suffix)
    }


@pytest.fixture
def project(temp_repo: Path) -> Path:
    root = temp_repo / "csext"
    root.mkdir()
    return root


def test_the_overload_set_receives_the_call(
    project: Path, mock_ingestor: MagicMock
) -> None:
    (project / "Ext.cs").write_text(_ISSUE, encoding="utf-8")
    run_updater(project, mock_ingestor, skip_if_missing=SKIP)

    assert _callees(mock_ingestor, ".App.CallExt") == {
        "Exts.Ext(Calc, int)",
        "Exts.Ext(Calc, string)",
    }
    # The instance overloads the issue compares against tie the same way,
    # while a typed literal binds the matching overload alone (#2619).
    assert _callees(mock_ingestor, ".Calc.CallInst") == {
        "Calc.Add(int)",
        "Calc.Add(string)",
    }
    assert _callees(mock_ingestor, ".App.CallExact") == {"Exts.Ext(Calc, int)"}


def test_a_name_colliding_across_static_classes_is_not_fanned_out(
    project: Path, mock_ingestor: MagicMock
) -> None:
    # Negative: an extension in an unimported namespace's static class is
    # outside the caller's scope and is not joined with the in-scope static
    # class's extension of the same name.
    (project / "Ext.cs").write_text(
        """\
namespace Other
{
    internal static class ExtsB { internal static int Ext(this Demo.Calc c, int a) { return a; } }
}
namespace Demo
{
    internal class Calc { }
    internal static class ExtsA { internal static int Ext(this Calc c, int a) { return a; } }
    internal class App { internal int CallExt(Calc c) { return c.Ext(5); } }
}
""",
        encoding="utf-8",
    )
    run_updater(project, mock_ingestor, skip_if_missing=SKIP)

    bound = {c for c in _callees(mock_ingestor, ".App.CallExt") if c.startswith("Exts")}
    assert bound == {"ExtsA.Ext(Calc, int)"}, bound


def test_explicit_type_arguments_skip_a_non_generic_overload(
    project: Path, mock_ingestor: MagicMock
) -> None:
    # C# refuses type arguments on a non-generic method, so `c.Ext<int>(5)`
    # can only run the generic overload. Without them, an untyped argument
    # lets `c.Ext(x)` bind either, and the call still reaches both.
    (project / "Ext.cs").write_text(
        """\
namespace Demo;
internal class Calc { }
internal static class Exts
{
    internal static int Ext<T>(this Calc c, T a) { return 0; }
    internal static int Ext(this Calc c, object a) { return 0; }
}
internal class App
{
    internal int CallGeneric(Calc c) { return c.Ext<int>(5); }
    internal int CallPlain(Calc c) { var x = Unknown.Get(); return c.Ext(x); }
}
""",
        encoding="utf-8",
    )
    run_updater(project, mock_ingestor, skip_if_missing=SKIP)

    assert _callees(mock_ingestor, ".App.CallGeneric") == {"Exts.Ext(Calc, T)"}
    assert _callees(mock_ingestor, ".App.CallPlain") == {
        "Exts.Ext(Calc, T)",
        "Exts.Ext(Calc, object)",
    }


_CHAIN_SOURCE = """\
namespace Demo;
internal class Calc { }
internal class IntResult { internal int Run() { return 0; } }
internal class StringResult { internal int Run() { return 0; } }
internal static class Exts
{
    internal static IntResult Ext(this Calc c, int a) { return new IntResult(); }
    internal static %s Ext(this Calc c, string a) { return new %s(); }
}
internal class App
{
    internal int Chain(Calc c, External x) { return c.Ext(x).Run(); }
}
"""


def test_a_chained_call_on_an_overload_set_with_one_return_type_is_typed(
    project: Path, mock_ingestor: MagicMock
) -> None:
    # Negative: when every overload returns the same type, it still types
    # the next hop.
    (project / "Ext.cs").write_text(
        _CHAIN_SOURCE % ("IntResult", "IntResult"), encoding="utf-8"
    )
    run_updater(project, mock_ingestor, skip_if_missing=SKIP)

    runs = {
        callee.split("(", 1)[0]
        for callee in _callees(mock_ingestor, ".App.Chain")
        if ".Run" in callee
    }
    assert runs == {"IntResult.Run"}
