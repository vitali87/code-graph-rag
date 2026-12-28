"""An unrecognised Java receiver cannot imply a call on this (#2659)."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.editing.rename import RenameRefused, rename
from codebase_rag.tests.conftest import create_and_run_updater, get_relationships
from codebase_rag.tests.test_rename_op import _index


def test_only_receiverless_invocations_use_implicit_this(temp_repo: Path) -> None:
    (temp_repo / "Example.java").write_text(
        """class Item {
    Item tag(String s) { return this; }
}
class Example {
    public boolean equals(Object o) { return "root".equals(o); }
    public int hashCode() { return 1; }
    String getName() { return "self"; }
    String describe() { return Example.class.getName(); }
    String parens() { return ("x").toString(); }
    public String toString() { return getName(); }
    void start() { new Thread().start(); }
    void append(String s) { new StringBuilder().append(s); }
    void tag(String s) { new Item().tag(s); }
    String bare() { return getName(); }
    String explicit() { return this.getName(); }
    String wrapped() { return ((/* enclosing */ this)).getName(); }
    boolean conditional(boolean b) { return (b ? "x" : "y").equals(this); }
    int at(String[] names) { return names[0].hashCode(); }
    Item item() { return new Item(); }
    void chain() { (item()).tag("ok"); }
}
""",
        encoding="utf-8",
    )
    graph = MagicMock()
    create_and_run_updater(temp_repo, graph, skip_if_missing="java")
    prefix = f"{temp_repo.name}.Example."
    calls = set()
    for edge in get_relationships(graph, "CALLS"):
        props = edge.args[3] if len(edge.args) > 3 else edge.kwargs["properties"]
        calls.add(
            (
                edge.args[0][2].removeprefix(prefix),
                edge.args[2][2].removeprefix(prefix),
                props[cs.KEY_RESOLUTION],
            )
        )
    assert calls == {
        ("Example.toString()", "Example.getName()", "exact"),
        ("Example.tag(String)", "Item.tag(String)", "exact"),
        ("Example.chain()", "Example.item()", "exact"),
        ("Example.chain()", "Item.tag(String)", "exact"),
        ("Example.bare()", "Example.getName()", "exact"),
        ("Example.explicit()", "Example.getName()", "exact"),
        ("Example.wrapped()", "Example.getName()", "exact"),
    }


@pytest.mark.parametrize(
    ("name", "literal"),
    [("getName", "(Key.class).getName()"), ("trim", '(" value ").trim()')],
)
def test_java_rename_preserves_calls_on_jdk_literals(
    temp_repo: Path, name: str, literal: str
) -> None:
    source = f"""class Key {{
    String {name}() {{ return "local"; }}
    String display() {{ return {name}() + {literal}; }}
}}
"""
    path = temp_repo / "Key.java"
    path.write_text(source, encoding="utf-8")
    graph = _index(temp_repo, MagicMock())
    target = f"{graph.project}.Key.Key.{name}()"
    report = rename(temp_repo, graph.fetch_all, graph.project, target, "localValue")
    assert report.applied
    assert path.read_text(encoding="utf-8") == source.replace(name, "localValue", 2)


def test_java_rename_still_refuses_unproven_receivers(temp_repo: Path) -> None:
    source = """class Key {
    String getName() { return "local"; }
    String display(java.lang.reflect.Method other) { return other.getName(); }
}
"""
    path = temp_repo / "Key.java"
    path.write_text(source, encoding="utf-8")
    graph = _index(temp_repo, MagicMock())
    with pytest.raises(RenameRefused) as exc:
        rename(
            temp_repo,
            graph.fetch_all,
            graph.project,
            f"{graph.project}.Key.Key.getName()",
            "localValue",
            allow_heuristic=True,
        )
    assert {s.resolution for s in exc.value.unplanned} == {"receiver_unknown"}
    assert path.read_text(encoding="utf-8") == source
