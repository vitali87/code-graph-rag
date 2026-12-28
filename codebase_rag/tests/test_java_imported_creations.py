"""A Java creation uses the type in scope before any name-only guess (#2660)."""

from pathlib import Path
from unittest.mock import MagicMock

from codebase_rag import constants as cs
from codebase_rag.tests.conftest import create_and_run_updater, get_relationships

_FILES = {
    "src/main/java/model/Item.java": """package model;
public class Item { public Item(String name) {} }
""",
    "src/main/java/other/Item.java": """package other;
public class Item { public Item(String name) {} }
""",
    "src/main/java/app/Main.java": """package app;
import model.Item;
class Main {
    Item make() { return new Item("first"); }
    void use() { new Item("second").toString(); }
}
""",
    "src/main/java/app/Owner.java": """package app;
import model.Item;
class Owner {
    final Item item = new Item("field");
    static class Item { Item(String name) {} }
    Item current() { return item; }
}
""",
    "src/test/java/model/Check.java": """package model;
class Check {
    void check() { new Item("test"); }
}
""",
    "src/main/java/app/Collection.java": """package app;
import java.util.ArrayList;
class Collection {
    void example() { new ArrayList<String>(); }
}
""",
    "src/main/java/other/ArrayList.java": """package other;
public class ArrayList<T> {}
""",
}


def test_construction_follows_single_type_imports_and_member_shadowing(
    temp_repo: Path,
) -> None:
    for name, source in _FILES.items():
        dest = temp_repo / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(source, encoding="utf-8")
    graph = MagicMock()
    create_and_run_updater(temp_repo, graph, skip_if_missing="java")
    project = f"{temp_repo.name}.src."
    imported = "main.java.model.Item.Item"
    member = "main.java.app.Owner.Owner.Item"
    expected = {
        ("main.java.app.Main.Main.make()", imported, 4),
        ("main.java.app.Main.Main.use()", imported, 5),
        ("main.java.app.Owner.Owner", member, 4),
        ("test.java.model.Check.Check.check()", imported, 3),
    }
    for kind, suffix in (("INSTANTIATES", ""), ("CALLS", ".Item(String)")):
        edges = []
        for edge in get_relationships(graph, kind):
            props = edge.args[3] if len(edge.args) > 3 else edge.kwargs["properties"]
            edges.append(
                (
                    edge.args[0][2].removeprefix(project),
                    edge.args[2][2].removeprefix(project),
                    props[cs.KEY_LINE],
                    props[cs.KEY_RESOLUTION],
                )
            )
        assert sorted(edges) == sorted(
            (caller, target + suffix, line, "exact")
            for caller, target, line in expected
        )
    assert {
        (edge.args[0][2].removeprefix(project), edge.args[2][2].removeprefix(project))
        for edge in get_relationships(graph, "RETURNS")
    } == {
        ("main.java.app.Main.Main.make()", imported),
        ("main.java.app.Owner.Owner.current()", member),
    }


def _edges_from_main(temp_repo: Path, main: str) -> set[tuple[str, str, str]]:
    """The (method, kind, target) of every edge out of `app.Main`, beside an
    imported `model.Item`."""
    files = {
        "model/Item.java": "package model;\npublic class Item { public Item() {} }\n",
        "app/Main.java": main,
    }
    for name, source in files.items():
        dest = temp_repo / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(source, encoding="utf-8")
    graph = MagicMock()
    create_and_run_updater(temp_repo, graph, skip_if_missing="java")
    found = set()
    for kind in ("INSTANTIATES", "CALLS", "RETURNS", "ACCEPTS"):
        for edge in get_relationships(graph, kind):
            source = edge.args[0][2].partition(".app.Main.Main.")[2]
            target = edge.args[2][2].removeprefix(f"{temp_repo.name}.")
            found.add((source, kind, target))
    return found


def test_a_method_local_class_is_created_ahead_of_an_import(temp_repo: Path) -> None:
    found = _edges_from_main(
        temp_repo,
        """package app;
import model.Item;
class Main {
    void run() { class Item { Item() {} } new Item(); }
    void inLambda() { class Item { Item() {} } Runnable r = () -> new Item(); }
    void before() { new Item(); class Item { Item() {} } }
    void after(boolean b) { if (b) { class Item { Item() {} } } new Item(); }
    void twice() {
        { class Item { Item() {} } new Item(); }
        { class Item { Item() {} } new Item(); }
    }
}
""",
    )
    created = {
        (method, target) for method, kind, target in found if kind == "INSTANTIATES"
    }
    assert created == {
        ("run()", "app.Main.Main.run.Item"),
        ("inLambda()", "app.Main.Main.inLambda.Item"),
        ("before()", "model.Item.Item"),
        ("after(boolean)", "model.Item.Item"),
        ("twice()", "app.Main.Main.twice.Item"),
        ("twice()", "app.Main.Main.twice.Item@10"),
    }
    assert {(method, target) for method, kind, target in found if kind == "CALLS"} == {
        (method, f"{target}.Item()") for method, target in created
    }


def test_an_annotation_reads_the_types_around_it_then_the_import(
    temp_repo: Path,
) -> None:
    found = _edges_from_main(
        temp_repo,
        """package app;
import model.Item;
class Main {
    Item make() { return new Item(); }
    Item held(Item in) { class Item { Item self() { return this; } } return in; }
    static class Other {
        static class Item {}
        Item own(Item in) { return in; }
    }
    static class Child extends Other {
        Item inherited() { return null; }
    }
}
""",
    )
    returned = {(method, target) for method, kind, target in found if kind == "RETURNS"}
    assert returned == {
        ("make()", "model.Item.Item"),
        ("held(Item)", "model.Item.Item"),
        ("held.Item.self()", "app.Main.Main.held.Item"),
        ("Other.own(Item)", "app.Main.Main.Other.Item"),
        ("Child.inherited()", "app.Main.Main.Other.Item"),
    }
    assert {(m, t) for m, kind, t in found if kind == "ACCEPTS"} == {
        ("held(Item)", "model.Item.Item"),
        ("Other.own(Item)", "app.Main.Main.Other.Item"),
    }
