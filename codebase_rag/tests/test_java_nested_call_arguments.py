# Issue #1348: a nested call argument was typed by NAME only, so an overloaded
# inner call contributed the first declaration's return type and the outer call
# bound the wrong overload.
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


def test_nested_call_arguments_overload_selection_field_receiver_and_termination(
    temp_repo: Path,
) -> None:
    edges = _call_edges(
        temp_repo / "proj",
        """
class Wrong { }
class Right { }
class Factory {
    public Wrong make(int n) { return new Wrong(); }
    public Right make(String s) { return new Right(); }
    public void take(Wrong wrong) { }
    public void take(Right right) { }
    public String echo(String s) { return s; }
    public void takeStr(String s) { }
}
public class Main {
    private Factory fieldFactory = new Factory();
    public void viaString() {
        Factory f = new Factory();
        f.take(f.make("x"));
    }
    public void viaInt() {
        Factory f = new Factory();
        f.take(f.make(1));
    }
    public void viaField() {
        this.fieldFactory.take(this.fieldFactory.make("x"));
    }
    public void deepChain() {
        Factory f = new Factory();
        f.takeStr(f.echo(f.echo(f.echo("x"))));
    }
}
""",
    )
    via_str = _callees(edges, ".Main.viaString()")
    assert "proj.src.Main.Factory.make(String)" in via_str
    assert "proj.src.Main.Factory.take(Right)" in via_str
    assert "proj.src.Main.Factory.take(Wrong)" not in via_str

    via_int = _callees(edges, ".Main.viaInt()")
    assert "proj.src.Main.Factory.take(Wrong)" in via_int
    assert "proj.src.Main.Factory.take(Right)" not in via_int

    via_field = _callees(edges, ".Main.viaField()")
    assert "proj.src.Main.Factory.take(Right)" in via_field
    assert "proj.src.Main.Factory.take(Wrong)" not in via_field

    deep = _callees(edges, ".Main.deepChain()")
    assert "proj.src.Main.Factory.takeStr(String)" in deep
    assert "proj.src.Main.Factory.echo(String)" in deep


def test_field_access_argument_uses_the_active_methods_locals(
    temp_repo: Path,
) -> None:
    edges = _call_edges(
        temp_repo / "proj",
        """
class Wrong { }
class Right { }
class WrongHolder { public Wrong target = new Wrong(); }
class RightHolder { public Right target = new Right(); }
class Factory {
    public void take(Wrong wrong) { }
    public void take(Right right) { }
}
public class Main {
    public void run() {
        RightHolder holder = new RightHolder();
        Factory factory = new Factory();
        factory.take(holder.target);
    }
    public void other() {
        WrongHolder holder = new WrongHolder();
        System.out.println(holder);
    }
}
""",
    )
    targets = _callees(edges, ".Main.run()")
    assert "proj.src.Main.Factory.take(Right)" in targets
    assert "proj.src.Main.Factory.take(Wrong)" not in targets
