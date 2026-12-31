"""A nested Java class's inherited methods are found where its header says (#4358)."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.tests.conftest import create_and_run_updater, get_relationships

_PROJECT = "nested_inheritance"
_BASE_RUN = "m.Base.Base.run()"
_OTHER_RUN = "m.Other.Other.run()"
_GREET = "m.Greeter.Greeter.greet()"
_FILES = {
    "m/Base.java": """package m;
public class Base { public String run() { return "Base"; } }
""",
    "m/Other.java": """package m;
public class Other { public String run() { return "Other"; } }
""",
    "m/Greeter.java": """package m;
public interface Greeter { default String greet() { return "Greeter"; } }
""",
    "u/Use.java": """package u;
import m.Base;
import m.Greeter;
public class Use {
    static String run() { return "Use"; }
    static String greet() { return "Use"; }
    static class Nested extends Base implements Greeter {
        String bare() { return run(); }
        String self() { return this.run(); }
        String bareDefault() { return greet(); }
        String selfDefault() { return this.greet(); }
        static class Deep extends Base {
            String deepBare() { return run(); }
            String deepSelf() { return this.run(); }
        }
    }
    static class Own extends Base {
        public String run() { return "Own"; }
        String ownBare() { return run(); }
        String ownSelf() { return this.run(); }
    }
    static class Plain {
        String plainBare() { return run(); }
    }
    static String outside(Nested n) { return n.run(); }
    static String outsideDefault(Nested n) { return n.greet(); }
    static String outsideDeep(Nested.Deep d) { return d.run(); }
    static String outsideOwn(Own o) { return o.run(); }
}
class Top extends Base implements Greeter {
    String topBare() { return run(); }
    String topSelf() { return this.run(); }
    String topDefault() { return greet(); }
}
""",
    "u/Twins.java": """package u;
import m.Base;
import m.Other;
public class Twins {
    static class A {
        static class Node extends Base {
            String aBare() { return run(); }
            String aSelf() { return this.run(); }
        }
        static String aOutside(Node n) { return n.run(); }
    }
    static class B {
        static class Node extends Other {
            String bBare() { return run(); }
            String bSelf() { return this.run(); }
        }
        static String bOutside(Node n) { return n.run(); }
    }
}
""",
    "u/Siblings.java": """package u;
public class Siblings {
    static class Left {
        static class Base { String run() { return "Left"; } }
        static class Leaf extends Base { String leftLeaf() { return this.run(); } }
    }
    static class Right {
        static class Base { String run() { return "Right"; } }
        static class Leaf extends Base { String rightLeaf() { return this.run(); } }
    }
}
""",
    "u/Locals.java": """package u;
import m.Base;
import m.Other;
public class Locals {
    void blocks(boolean flag) {
        if (flag) {
            class Local extends Base { String firstLocal() { return this.run(); } }
        } else {
            class Local extends Other { String secondLocal() { return this.run(); } }
        }
    }
}
""",
    # A record's and an annotation type's name is no part of its members'
    # qualified names, so these nested classes are the file's own.
    "u/Holders.java": """package u;
import m.Base;
import m.Other;
record First() {
    static class Child extends Base {
        String recordBare() { return run(); }
        String recordSelf() { return this.run(); }
    }
    static String recordOutside(Child c) { return c.run(); }
    static class Same extends Base { String firstSame() { return this.run(); } }
}
record Second() {
    static class Same extends Other { String secondSame() { return this.run(); } }
}
@interface Marker {
    class Held extends Base { String annotationSelf() { return this.run(); } }
}
""",
    "u/Hidden.java": """package u;
import m.Base;
public class Hidden {
    void method() {
        class Inner { String run() { return "local"; } }
        class Local {
            class Inner {
                String run() { return "member"; }
                String memberBare() { return run(); }
                String memberSelf() { return this.run(); }
            }
        }
    }
    static class Named { String run() { return "member"; } }
    void other() {
        class Named extends Base { String localNamed() { return this.run(); } }
    }
}
""",
    "u/Api.java": """package u;
public interface Api {
    String header();
    interface Base<T extends Base<T>> { String header(); }
    interface Request extends Base<Request> { }
}
""",
    # jsoup's HttpConnection: the superclass is written through its outer
    # class, beside an interface nested in a type that declares `header` too.
    "u/Impl.java": """package u;
public class Impl {
    static abstract class Base<T extends Api.Base<T>> implements Api.Base<T> {
        public String header() { return "Impl.Base"; }
    }
    static class Request extends Impl.Base<Api.Request> implements Api.Request { }
    static String scoped(Impl.Request req) { return req.header(); }
}
""",
    "u/Arguments.java": """package u;
import m.Base;
public class Arguments {
    static class Item implements Comparable<Base> {
        public int compareTo(Base other) { return 0; }
    }
    static Object typeArgument(Item item) { return item.run(); }
}
""",
    "u/Blocks.java": """package u;
import m.Base;
import m.Other;
public class Blocks {
    void f(boolean b) {
        if (b) {
            class Parent extends Base { }
            class Child extends Parent { String b1() { return this.run(); } }
        } else {
            class Parent extends Other { }
            class Child extends Parent { String b2() { return this.run(); } }
        }
    }
}
""",
    "u/Own.java": """package u;
public class Own {
    void f(boolean b) {
        if (b) {
            class Root { String go() { return "1"; } }
            class Leaf extends Root { String o1() { return this.go(); } }
        } else {
            class Root { String go() { return "2"; } }
            class Leaf extends Root { String o2() { return this.go(); } }
        }
    }
}
""",
    "u/Recs.java": """package u;
public class Recs {
    record A() {
        static class Root { String go() { return "1"; } }
        static class Node extends Root { String r1() { return this.go(); } }
    }
    record B() {
        static class Root { String go() { return "2"; } }
        static class Node extends Root { String r2() { return this.go(); } }
    }
}
""",
    "u/DeepRec.java": """package u;
record DeepRec() {
    record Inner() {
        static class Root { String go() { return "inner"; } }
        static class Node extends Root { String d1() { return this.go(); } }
    }
    static class Root { String go() { return "outer"; } }
    static class Node extends Root { String d2() { return this.go(); } }
}
""",
    "u/LocRec.java": """package u;
class LocRec {
    void f() {
        class Root { String go() { return "local"; } }
        record Rec() {
            static class Root { String go() { return "member"; } }
            static class Node extends Root { String l1() { return this.go(); } }
        }
        class Node extends Root { String l2() { return this.go(); } }
    }
    record Outer() {
        static class Root { String go() { return "member"; } }
        static void g() {
            class Root { String go() { return "local"; } }
            class Leaf extends Root { String l3() { return this.go(); } }
        }
    }
}
""",
    "u/TopRec.java": """package u;
record TopRec() {
    static class Root { String go() { return "1"; } }
    static class Node extends Root { String t1() { return this.go(); } }
}
record TopRec2() {
    static class Root { String go() { return "2"; } }
    static class Node extends Root { String t2() { return this.go(); } }
}
""",
    "u/Closed.java": """package u;
import m.Base;
public class Closed {
    void f(boolean b) {
        if (b) { class Base { String run() { return "x"; } } }
        class Kid extends Base { String c1() { return this.run(); } }
    }
    void g() {
        class Root { String go() { return "outer"; } }
        class In {
            class Root { String go() { return "inner"; } }
            class Leaf extends Root { String c2() { return this.go(); } }
        }
        class In2 { class Leaf2 extends Root { String c3() { return this.go(); } } }
    }
}
""",
}


@pytest.fixture(scope="module")
def calls(tmp_path_factory: pytest.TempPathFactory) -> dict[str, dict[str, str]]:
    root: Path = tmp_path_factory.mktemp("java") / _PROJECT
    for name, source in _FILES.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")
    mock = MagicMock()
    create_and_run_updater(root, mock, skip_if_missing="java")
    targets: dict[str, dict[str, str]] = {}
    for call in get_relationships(mock, cs.RelationshipType.CALLS):
        caller = str(call.args[0][2]).split("(", 1)[0].rsplit(".", 1)[-1]
        callee = str(call.args[2][2]).removeprefix(f"{_PROJECT}.")
        resolution = (call.kwargs.get("properties") or {}).get(cs.KEY_RESOLUTION)
        targets.setdefault(caller, {})[callee] = str(resolution)
    return targets


@pytest.mark.parametrize(
    ("caller", "callee"),
    [
        ("bare", _BASE_RUN),
        ("self", _BASE_RUN),
        ("outside", _BASE_RUN),
        ("bareDefault", _GREET),
        ("selfDefault", _GREET),
        ("outsideDefault", _GREET),
        ("deepBare", _BASE_RUN),
        ("deepSelf", _BASE_RUN),
        ("outsideDeep", _BASE_RUN),
    ],
)
def test_nested_class_inherits(
    calls: dict[str, dict[str, str]], caller: str, callee: str
) -> None:
    assert calls.get(caller) == {callee: cs.EdgeResolution.EXACT}


@pytest.mark.parametrize(
    ("caller", "callee"),
    [
        ("aBare", _BASE_RUN),
        ("aSelf", _BASE_RUN),
        ("aOutside", _BASE_RUN),
        ("bBare", _OTHER_RUN),
        ("bSelf", _OTHER_RUN),
        ("bOutside", _OTHER_RUN),
        ("firstLocal", _BASE_RUN),
        ("secondLocal", _OTHER_RUN),
        ("firstSame", _BASE_RUN),
        ("secondSame", _OTHER_RUN),
    ],
)
def test_same_named_classes_keep_their_own_superclass(
    calls: dict[str, dict[str, str]], caller: str, callee: str
) -> None:
    assert calls.get(caller) == {callee: cs.EdgeResolution.EXACT}


@pytest.mark.parametrize(
    "caller", ["recordBare", "recordSelf", "recordOutside", "annotationSelf"]
)
def test_class_nested_in_a_record_or_annotation_inherits(
    calls: dict[str, dict[str, str]], caller: str
) -> None:
    assert calls.get(caller) == {_BASE_RUN: cs.EdgeResolution.EXACT}


@pytest.mark.parametrize(
    ("caller", "callee"),
    [
        ("memberBare", "u.Hidden.Hidden.method.Local.Inner.run()"),
        ("memberSelf", "u.Hidden.Hidden.method.Local.Inner.run()"),
        ("localNamed", _BASE_RUN),
    ],
)
def test_this_is_the_class_around_the_call(
    calls: dict[str, dict[str, str]], caller: str, callee: str
) -> None:
    assert calls.get(caller) == {callee: cs.EdgeResolution.EXACT}


@pytest.mark.parametrize(
    ("caller", "callee"),
    [
        ("leftLeaf", "u.Siblings.Siblings.Left.Base.run()"),
        ("rightLeaf", "u.Siblings.Siblings.Right.Base.run()"),
        ("scoped", "u.Impl.Impl.Base.header()"),
    ],
)
def test_supertype_is_read_where_it_is_written(
    calls: dict[str, dict[str, str]], caller: str, callee: str
) -> None:
    assert calls.get(caller) == {callee: cs.EdgeResolution.EXACT}


def test_type_argument_is_no_supertype(calls: dict[str, dict[str, str]]) -> None:
    assert "typeArgument" not in calls


@pytest.mark.parametrize(
    ("caller", "callee"),
    [
        ("ownBare", "u.Use.Use.Own.run()"),
        ("ownSelf", "u.Use.Use.Own.run()"),
        ("outsideOwn", "u.Use.Use.Own.run()"),
        ("plainBare", "u.Use.Use.run()"),
        ("topBare", _BASE_RUN),
        ("topSelf", _BASE_RUN),
        ("topDefault", _GREET),
    ],
)
def test_own_outer_and_top_level_calls_stay(
    calls: dict[str, dict[str, str]], caller: str, callee: str
) -> None:
    assert calls.get(caller) == {callee: cs.EdgeResolution.EXACT}


@pytest.mark.parametrize(
    ("caller", "callee"),
    [
        ("b1", _BASE_RUN),
        ("b2", _OTHER_RUN),
        ("o1", "u.Own.Own.f.Root.go()"),
        ("o2", "u.Own.Own.f.Root@8.go()"),
        ("r1", "u.Recs.Recs.Root.go()"),
        ("r2", "u.Recs.Recs.Root@8.go()"),
        ("d1", "u.DeepRec.Root.go()"),
        ("d2", "u.DeepRec.Root@7.go()"),
        ("l1", "u.LocRec.LocRec.f.Root@6.go()"),
        ("l2", "u.LocRec.LocRec.f.Root.go()"),
        ("l3", "u.LocRec.LocRec.g.Root.go()"),
        ("t1", "u.TopRec.Root.go()"),
        ("t2", "u.TopRec.Root@7.go()"),
        ("c1", _BASE_RUN),
        ("c2", "u.Closed.Closed.g.In.Root.go()"),
        ("c3", "u.Closed.Closed.g.Root.go()"),
    ],
)
def test_supertype_is_the_one_in_scope_at_the_class(
    calls: dict[str, dict[str, str]], caller: str, callee: str
) -> None:
    assert calls.get(caller) == {callee: cs.EdgeResolution.EXACT}
