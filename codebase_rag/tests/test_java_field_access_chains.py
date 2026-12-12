from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.tests.conftest import get_relationships

# Optional grammar: a base install ships only tree-sitter-python, so this
# module must SKIP rather than abort collection (issue #1371).
pytest.importorskip("tree_sitter_java")


def _call_edges(mock_ingestor: MagicMock) -> set[tuple[str, str]]:
    return {
        (c.args[0][2], c.args[2][2]) for c in get_relationships(mock_ingestor, "CALLS")
    }


def _call_targets(mock_ingestor: MagicMock) -> set[str]:
    return {t for _, t in _call_edges(mock_ingestor)}


def _run_files(project_path: Path, files: dict[str, str]) -> MagicMock:
    for rel, content in files.items():
        path = project_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    parsers, queries = load_parsers()
    mock = MagicMock()
    GraphUpdater(
        ingestor=mock,
        repo_path=project_path,
        parsers=parsers,
        queries=queries,
    ).run()
    return mock


def test_field_access_chains_var_inference_and_static_nested_receiver(
    temp_repo: Path,
) -> None:
    mock = _run_files(
        temp_repo / "proj",
        {
            "src/Main.java": """
class Aardvark { public void unused() {} }
class Engine { public void start() {} }
class Car { public Engine engine = new Engine(); }
class City { public void ping() {} }
class Address { public City city = new City(); }
class User { public Address address = new Address(); }
class Container {
    public Address address = new Address();
    public void viaThisVar() { var c = this.address.city; c.ping(); }
    public void viaDirectThis() { this.address.city.ping(); }
}
public class Main {
    static class Checker {
        static final Checker INSTANCE = new Checker();
        boolean canAccess(Object o) { return true; }
    }
    public void mixed() { Car obj = new Car(); obj.engine.start(); }
    public void multilevel() { User obj = new User(); obj.address.city.ping(); }
    public void viaVar() { User obj = new User(); var c = obj.address.city; c.ping(); }
    public boolean staticNested(Object o) { return Checker.INSTANCE.canAccess(o); }
}
""",
        },
    )
    edges = _call_edges(mock)
    for caller, target in (
        (".Main.mixed()", ".Engine.start()"),
        (".Main.multilevel()", ".City.ping()"),
        (".Main.viaVar()", ".City.ping()"),
        (".Container.viaThisVar()", ".City.ping()"),
        (".Container.viaDirectThis()", ".City.ping()"),
        (".Main.staticNested(Object)", ".Checker.canAccess(Object)"),
    ):
        assert any(f.endswith(caller) and t.endswith(target) for f, t in edges), (
            caller,
            target,
            sorted(edges),
        )


def test_inherited_and_nested_superclass_field_chains(temp_repo: Path) -> None:
    mock = _run_files(
        temp_repo / "proj",
        {
            "src/Main.java": """
class Aardvark { public void unused() {} }
class Other {}
class Wrong extends Other { public void unused() {} }
class City { public void ping() {} }
class Address { public City city = new City(); }
class Base { public Address address = new Address(); }
class Derived extends Base {
    public void viaSuperVar() { var c = super.address.city; c.ping(); }
    public void viaThisVar() { var c = this.address.city; c.ping(); }
    public void viaDirectSuper() { super.address.city.ping(); }
}
class Outer {
    static class NestedBase { public Address address = new Address(); }
}
class NestedChild extends Outer.NestedBase {
    public void viaNestedThis() { this.address.city.ping(); }
    public void viaNestedSuperVar() { var c = super.address.city; c.ping(); }
}
public class Main {
    public void viaObject() { Derived obj = new Derived(); obj.address.city.ping(); }
}
""",
        },
    )
    edges = _call_edges(mock)
    for caller in (
        ".Derived.viaSuperVar()",
        ".Derived.viaThisVar()",
        ".Derived.viaDirectSuper()",
        ".NestedChild.viaNestedThis()",
        ".NestedChild.viaNestedSuperVar()",
        ".Main.viaObject()",
    ):
        assert any(
            f.endswith(caller) and t.endswith(".City.ping()") for f, t in edges
        ), (
            caller,
            sorted(edges),
        )


def test_fluent_cross_file_chains_and_unresolvable_fallback(temp_repo: Path) -> None:
    # Fluent chain in a single file with a decoy class.
    fluent_mock = _run_files(
        temp_repo / "fluent",
        {
            "src/Main.java": """
class Decoy {
    public Decoy where(String c) { return this; }
    public void execute() { }
}
class QueryBuilder {
    public QueryBuilder from(String table) { return this; }
    public QueryBuilder where(String condition) { return this; }
    public void execute() { }
}
class Local {
    public void trim() { }
}
public class Main {
    public static void main(String[] args) {
        QueryBuilder obj = new QueryBuilder();
        obj.from("users").where("id = 1").execute();
        java.util.List<String> raw = new java.util.ArrayList<>();
        raw.get(0).trim();
    }
}
""",
        },
    )
    targets = _call_targets(fluent_mock)
    assert "fluent.src.Main.QueryBuilder.from(String)" in targets
    assert "fluent.src.Main.QueryBuilder.where(String)" in targets
    assert "fluent.src.Main.QueryBuilder.execute()" in targets
    assert not {t for t in targets if "Decoy" in t}
    assert "fluent.src.Main.Local.trim()" not in targets

    # Cross-file return-type chain with a decoy file.
    xfile_mock = _run_files(
        temp_repo / "xfile",
        {
            "src/Rows.java": (
                "public class Rows {\n"
                "    public Rows limit(int n) { return this; }\n"
                "    public int count() { return 0; }\n"
                "}\n"
            ),
            "src/Session.java": (
                "public class Session {\n"
                "    public Rows query(String sql) { return new Rows(); }\n"
                "}\n"
            ),
            "src/Other.java": (
                "public class Other {\n"
                "    public Other limit(int n) { return this; }\n"
                "    public int count() { return 1; }\n"
                "}\n"
            ),
            "src/Main.java": (
                "public class Main {\n"
                "    public static void main(String[] args) {\n"
                "        Session s = new Session();\n"
                '        s.query("select 1").limit(10).count();\n'
                "    }\n"
                "}\n"
            ),
        },
    )
    xtargets = _call_targets(xfile_mock)
    assert "xfile.src.Session.Session.query(String)" in xtargets
    assert "xfile.src.Rows.Rows.limit(int)" in xtargets
    assert "xfile.src.Rows.Rows.count()" in xtargets
    assert not {t for t in xtargets if "Other" in t}


def test_overloaded_and_interface_method_chains(temp_repo: Path) -> None:
    mock = _run_files(
        temp_repo / "proj",
        {
            "src/Main.java": """
class Builder {
    public Builder with(String a) { return this; }
    public Builder with(String a, String b) { return this; }
    public void build() { }
}
class Wrong { public void selectedOnly() { } }
class Selected { public void selectedOnly() { } }
class Factory {
    public Wrong create(Integer wrongArg) { return new Wrong(); }
    public Selected create(String selectedArg) { return new Selected(); }
}
interface QueryFactory { Builder query(); }
class RealFactory implements QueryFactory {
    public Builder query() { return new Builder(); }
}
public class Main {
    public static void arity() {
        Builder b = new Builder();
        b.with("a").with("b", "c").build();
    }
    public static void selectedOverload() {
        Factory factory = new Factory();
        String selectedArg = "pick me";
        factory.create(selectedArg).selectedOnly();
    }
    public static void viaInterface(QueryFactory factory) {
        factory.query().build();
    }
}
""",
        },
    )
    targets = _call_targets(mock)
    assert "proj.src.Main.Builder.with(String)" in targets
    assert "proj.src.Main.Builder.with(String,String)" in targets
    assert "proj.src.Main.Builder.build()" in targets
    assert "proj.src.Main.Factory.create(String)" in targets
    assert "proj.src.Main.Selected.selectedOnly()" in targets
    assert "proj.src.Main.Wrong.selectedOnly()" not in targets
    assert any(
        f.endswith(".Main.viaInterface(QueryFactory)")
        and t.endswith(".Builder.build()")
        for f, t in _call_edges(mock)
    )


def test_pathologically_deep_chain_preserves_other_variable_types(
    temp_repo: Path,
) -> None:
    # Issue #1786: deeply chained expressions must hit the depth brake without
    # discarding the rest of the method's local variable typing.
    deep_chain = "b" + "".join(f".with{i}(x)" for i in range(600))
    deep_fields = "b" + "".join(f".f{i}" for i in range(600))
    mock = _run_files(
        temp_repo / "deep",
        {
            "src/Main.java": (
                "class Target { void ping() {} }\n"
                "public class Main {\n"
                "    void run(Object b, Object x) {\n"
                f"        var deep1 = {deep_chain};\n"
                f"        var deep2 = {deep_fields};\n"
                "        Target after = new Target();\n"
                "        after.ping();\n"
                "    }\n"
                "}\n"
            ),
        },
    )
    assert any(t.endswith(".Target.ping()") for t in _call_targets(mock))
