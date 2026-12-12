# Issue #1344: a literal argument contributed no type, so a call whose
# arguments are all literals fell back to arity-only matching and bound to
# whichever same-arity overload was declared first.
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.tests.conftest import get_relationships


def _call_edges(project: Path, source: str) -> set[tuple[str, str]]:
    (project / "src").mkdir(parents=True)
    (project / "src" / "Main.java").write_text(source, encoding="utf-8")
    parsers, queries = load_parsers()
    mock = MagicMock()
    GraphUpdater(
        ingestor=mock, repo_path=project, parsers=parsers, queries=queries
    ).run()
    return {(c.args[0][2], c.args[2][2]) for c in get_relationships(mock, "CALLS")}


def _callees(edges: set[tuple[str, str]], caller: str) -> set[str]:
    return {t for f, t in edges if f.endswith(caller)}


def test_exact_literal_arguments_select_matching_overload(temp_repo: Path) -> None:
    edges = _call_edges(
        temp_repo / "proj",
        """
class Factory {
    public void take(String text) { }
    public void take(int count) { }
    public void take(boolean flag) { }
    public void take(char ch) { }
    public void take(float flt) { }
    public void take(double dbl) { }
}
public class Main {
    public static void strLit() { new Factory().take("text"); }
    public static void intLit() { new Factory().take(42); }
    public static void boolLit() { new Factory().take(true); }
    public static void charLit() { new Factory().take('x'); }
    public static void floatLit() { new Factory().take(1.5f); }
    public static void doubleLit() { new Factory().take(1.5); }
    public static void hexDoubleLit() { new Factory().take(0x1.0p0); }
    public static void hexFloatLit() { new Factory().take(0x1.0p0f); }
}
""",
    )
    for caller, expected in (
        (".Main.strLit()", "proj.src.Main.Factory.take(String)"),
        (".Main.intLit()", "proj.src.Main.Factory.take(int)"),
        (".Main.boolLit()", "proj.src.Main.Factory.take(boolean)"),
        (".Main.charLit()", "proj.src.Main.Factory.take(char)"),
        (".Main.floatLit()", "proj.src.Main.Factory.take(float)"),
        (".Main.doubleLit()", "proj.src.Main.Factory.take(double)"),
        (".Main.hexDoubleLit()", "proj.src.Main.Factory.take(double)"),
        (".Main.hexFloatLit()", "proj.src.Main.Factory.take(float)"),
    ):
        assert expected in _callees(edges, caller), (caller, _callees(edges, caller))


def test_literal_widening_boxing_and_null_wildcard(temp_repo: Path) -> None:
    edges = _call_edges(
        temp_repo / "proj",
        """
class Boxed { public void take(String s) { } public void take(Integer v) { } }
class Widened { public void take(String s) { } public void take(long v) { } }
class Obj { public void take(String s) { } public void take(Object v) { } }
class Num { public void take(String s) { } public void take(Number v) { } }
public class Main {
    public static void boxed() { new Boxed().take(42); }
    public static void widened() { new Widened().take(42); }
    public static void toObj() { new Obj().take(42); }
    public static void toNum() { new Num().take(42); }
    public static void nullArg() { new Boxed().take(null); }
}
""",
    )
    assert "proj.src.Main.Boxed.take(Integer)" in _callees(edges, ".Main.boxed()")
    assert "proj.src.Main.Widened.take(long)" in _callees(edges, ".Main.widened()")
    assert "proj.src.Main.Obj.take(Object)" in _callees(edges, ".Main.toObj()")
    assert "proj.src.Main.Num.take(Number)" in _callees(edges, ".Main.toNum()")
    assert any(
        t.startswith("proj.src.Main.Boxed.take(")
        for t in _callees(edges, ".Main.nullArg()")
    )


def test_overload_specificity_declaration_order_and_widening_over_boxing(
    temp_repo: Path,
) -> None:
    edges = _call_edges(
        temp_repo / "proj",
        """
class ObjFirst { public void take(Object v) { } public void take(Integer v) { } }
class IntFirst { public void take(Integer v) { } public void take(Object v) { } }
class WidenVsBox { public void take(Integer v) { } public void take(long v) { } }
public class Main {
    public static void objFirst() { new ObjFirst().take(42); }
    public static void intFirst() { new IntFirst().take(42); }
    public static void widenWins() { new WidenVsBox().take(42); }
}
""",
    )
    obj_first = _callees(edges, ".Main.objFirst()")
    assert "proj.src.Main.ObjFirst.take(Integer)" in obj_first
    assert "proj.src.Main.ObjFirst.take(Object)" not in obj_first

    int_first = _callees(edges, ".Main.intFirst()")
    assert "proj.src.Main.IntFirst.take(Integer)" in int_first
    assert "proj.src.Main.IntFirst.take(Object)" not in int_first

    assert "proj.src.Main.WidenVsBox.take(long)" in _callees(edges, ".Main.widenWins()")
