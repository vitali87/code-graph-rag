"""A call finds the method its receiver inherits from any interface above it.

Only the interfaces a class names itself were searched: a method an enum, a
record or an interface inherits, or one from further up a class's hierarchy,
got no link at all.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.tests.conftest import force_mtime_after_cache
from evals.cgr_graph import _StatefulIngestor

_PROJECT = "proj"
_ROOT_BASE = "m.Root.Root.base()"
_MID = "m/Mid.java"
_FILES = {
    "m/Root.java": """package m;
public interface Root<T> { void save(T item); default void base() {} }
""",
    "m/Other.java": """package m;
public interface Other { default void base() {} }
""",
    _MID: """package m;
public interface Mid extends Root<String> { default void mid() { this.base(); } }
""",
    "m/Color.java": """package m;
public enum Color implements Mid {
    RED;
    public void save(String item) {}
    void inEnum() { this.base(); }
}
""",
    "m/Point.java": """package m;
public record Point(int x) implements Root<String> {
    public void save(String item) {}
    void inRecord() { this.base(); }
}
""",
    "m/Impl.java": """package m;
public class Impl implements Mid {
    public void save(String item) {}
    void inClass() { this.base(); }
}
""",
    "m/Parent.java": """package m;
public abstract class Parent implements Root<String> { }
""",
    "m/Child.java": """package m;
public class Child extends Parent {
    public void save(String item) {}
    void inChild() { this.base(); }
}
""",
    "u/Use.java": """package u;
import m.Child;
import m.Color;
import m.Impl;
import m.Mid;
import m.Point;
public class Use {
    private Mid field;
    void onField() { field.save("x"); }
    void onInterface(Mid mid) { mid.base(); }
    void onEnum(Color color) { color.base(); }
    void onRecord(Point point) { point.base(); }
    void onClass(Impl impl) { impl.base(); }
    void onChild(Child child) { child.base(); }
    void missing(Impl impl) { impl.base(1); }
}
""",
    "u/Overrides.java": """package u;
interface Top {
    default void over() {}
    default void load(Object key) {}
}
interface Sub extends Top {
    default void over() {}
    default void load(String key) {}
}
interface Both extends Top, Sub { }
class Named implements Top, Sub { void named() { this.over(); } }
class Overrides {
    void nearest(Both both) { both.over(); }
    void byString(Both both) { both.load("x"); }
    void byObject(Both both, Overrides key) { both.load(key); }
}
""",
    "u/Unrelated.java": """package u;
class Shape {}
class Circle extends Shape {}
interface ByShape { default void draw(Shape shape) {} }
interface ByObject { default void draw(Object any) {} }
interface ShapeFirst extends ByShape, ByObject { }
class ObjectFirst implements ByObject, ByShape { }
enum Shade implements ByShape, ByObject { DARK }
record Frame(int x) implements ByShape, ByObject { }
abstract class Holder implements ByShape, ByObject { }
class Held extends Holder { }
class Unrelated {
    void widenInterface(ShapeFirst to, Circle circle) { to.draw(circle); }
    void widenClass(ObjectFirst to, Circle circle) { to.draw(circle); }
    void widenEnum(Shade to, Circle circle) { to.draw(circle); }
    void widenRecord(Frame to, Circle circle) { to.draw(circle); }
    void widenSubclass(Held to, Circle circle) { to.draw(circle); }
    void unrelatedArgument(ShapeFirst to, Unrelated other) { to.draw(other); }
}
""",
    "u/Nested.java": """package u;
class Nested {
    static class Left {
        interface Api { default void act() {} }
        interface More extends Api { }
        enum Kind implements Api { ONE; void leftEnum() { this.act(); } }
        void leftCall(More more) { more.act(); }
    }
    static class Right {
        interface Api { default void act() {} }
        interface More extends Api { }
        enum Kind implements Api { ONE; void rightEnum() { this.act(); } }
        void rightCall(More more) { more.act(); }
    }
}
""",
    "u/Library.java": """package u;
import java.util.AbstractList;
import m.Mid;
abstract class Library extends AbstractList<String> implements Mid {
    void direct() { this.mid(); }
    void further() { this.base(); }
}
""",
    "u/Cycle.java": """package u;
interface One extends Two { }
interface Two extends One { }
class Cycle { void cyclic(One one) { one.absent(); } }
""",
}
_DRAW_SHAPE = "u.Unrelated.ByShape.draw(Shape)"
_LEFT_ACT = "u.Nested.Nested.Left.Api.act()"
_RIGHT_ACT = "u.Nested.Nested.Right.Api.act()"


def _updater(
    root: Path, store: _StatefulIngestor, state: Path | None = None
) -> GraphUpdater:
    parsers, queries = load_parsers()
    if cs.SupportedLanguage.JAVA not in parsers:
        pytest.skip("java parser not available")
    return GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name=_PROJECT,
        state_dir=state,
    )


def _write_project(root: Path) -> None:
    for name, source in _FILES.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")


def _calls(store: _StatefulIngestor) -> dict[str, dict[str, str]]:
    """Each caller's bare name, with its callees and how sure each link is."""
    targets: dict[str, dict[str, str]] = {}
    for edge in store.keyed_edges:
        if edge[2] != cs.RelationshipType.CALLS:
            continue
        caller = str(edge[1]).split(cs.CHAR_PAREN_OPEN, 1)[0].rsplit(".", 1)[-1]
        callee = str(edge[4]).removeprefix(f"{_PROJECT}.")
        targets.setdefault(caller, {})[callee] = str(
            store.props_for(edge).get(cs.KEY_RESOLUTION)
        )
    return targets


@pytest.fixture(scope="module")
def calls(tmp_path_factory: pytest.TempPathFactory) -> dict[str, dict[str, str]]:
    folder = tmp_path_factory.mktemp("java_interfaces")
    _write_project(folder / _PROJECT)
    store = _StatefulIngestor()
    _updater(folder / _PROJECT, store, folder / "state").run()
    return _calls(store)


@pytest.mark.parametrize(
    ("caller", "callee"),
    [
        pytest.param("mid", _ROOT_BASE, id="this-in-interface"),
        pytest.param("inEnum", _ROOT_BASE, id="this-in-enum"),
        pytest.param("inRecord", _ROOT_BASE, id="this-in-record"),
        pytest.param("inClass", _ROOT_BASE, id="this-in-class"),
        pytest.param("inChild", _ROOT_BASE, id="this-in-subclass"),
        pytest.param("onField", "m.Root.Root.save(T)", id="interface-field"),
        pytest.param("onInterface", _ROOT_BASE, id="interface-receiver"),
        pytest.param("onEnum", _ROOT_BASE, id="enum-receiver"),
        pytest.param("onRecord", _ROOT_BASE, id="record-receiver"),
        pytest.param("onClass", _ROOT_BASE, id="class-receiver"),
        pytest.param("onChild", _ROOT_BASE, id="subclass-receiver"),
    ],
)
def test_inherited_interface_method_is_linked(
    calls: dict[str, dict[str, str]], caller: str, callee: str
) -> None:
    assert calls.get(caller, {}).get(callee) == cs.EdgeResolution.EXACT


@pytest.mark.parametrize(
    ("caller", "callee"),
    [
        pytest.param("nearest", "u.Overrides.Sub.over()", id="interface"),
        pytest.param("named", "u.Overrides.Sub.over()", id="class"),
        pytest.param("byString", "u.Overrides.Sub.load(String)", id="own-overload"),
        pytest.param(
            "byObject", "u.Overrides.Top.load(Object)", id="inherited-overload"
        ),
    ],
)
def test_overriding_interface_wins_whatever_the_clause_order(
    calls: dict[str, dict[str, str]], caller: str, callee: str
) -> None:
    assert calls.get(caller) == {callee: cs.EdgeResolution.EXACT}


@pytest.mark.parametrize(
    ("caller", "callee"),
    [
        ("widenInterface", _DRAW_SHAPE),
        ("widenClass", _DRAW_SHAPE),
        ("widenEnum", _DRAW_SHAPE),
        ("widenRecord", _DRAW_SHAPE),
        ("widenSubclass", _DRAW_SHAPE),
        ("unrelatedArgument", "u.Unrelated.ByObject.draw(Object)"),
    ],
)
def test_most_specific_overload_of_unrelated_interfaces_wins(
    calls: dict[str, dict[str, str]], caller: str, callee: str
) -> None:
    assert calls.get(caller) == {callee: cs.EdgeResolution.EXACT}


@pytest.mark.parametrize(
    ("caller", "callee"),
    [
        ("leftEnum", _LEFT_ACT),
        ("leftCall", _LEFT_ACT),
        ("rightEnum", _RIGHT_ACT),
        ("rightCall", _RIGHT_ACT),
    ],
)
def test_same_named_nested_interfaces_stay_apart(
    calls: dict[str, dict[str, str]], caller: str, callee: str
) -> None:
    assert calls.get(caller) == {callee: cs.EdgeResolution.EXACT}


def test_library_superclass_hides_what_is_further_up(
    calls: dict[str, dict[str, str]],
) -> None:
    assert calls.get("direct") == {"m.Mid.Mid.mid()": cs.EdgeResolution.EXACT}
    assert "further" not in calls


@pytest.mark.parametrize("caller", ["missing", "cyclic"])
def test_no_link_without_a_matching_method(
    calls: dict[str, dict[str, str]], caller: str
) -> None:
    assert caller not in calls


def test_edited_superinterface_matches_a_clean_index(tmp_path: Path) -> None:
    root = tmp_path / _PROJECT
    _write_project(root)
    store = _StatefulIngestor()
    updater = _updater(root, store)
    updater.run()
    edited = root / _MID
    edited.write_text(
        _FILES[_MID].replace("Root<String>", "Other"),
        encoding="utf-8",
    )
    force_mtime_after_cache(root, edited)
    updater.run()

    synced = _calls(store)
    assert synced["onInterface"] == {"m.Other.Other.base()": cs.EdgeResolution.EXACT}
    clean = _StatefulIngestor()
    _updater(root, clean, tmp_path / "clean").run(force=True)
    assert synced == _calls(clean)
