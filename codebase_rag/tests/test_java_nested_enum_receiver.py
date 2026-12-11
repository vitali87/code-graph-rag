"""Issue #2922: a variable typed by an enum nested in a class is typed.

The type resolver mapped a simple type name to a type declared in the same
file only when that type was a class or an interface, so a nested enum's
name stayed unresolved: every method call on a parameter, local or field of
that type bound nothing, and the enum's methods were reported dead (gson:
61 `factory.create(...)` sites through a nested `enum Factory`).
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from codebase_rag.tests.test_rename_op import RecordedGraph, _index, _write

OUTER = """\
package demo;

public final class Outer {
    static class Box { int size() { return 1; } }

    enum Kind {
        A, B;
        int code() { return ordinal(); }
    }

    enum Factory {
        PLAIN {
            @Override String create() { return "plain"; }
        };
        abstract String create();
    }

    private Kind field = Kind.A;
    private static final Box STATIC_BOX = new Box();

    public static int useKind(Kind kind) { return kind.code(); }

    public static int useLocalEnum() { Kind k = Kind.A; return k.code(); }

    public int useField() { return field.code(); }

    public static int useStaticBoxField() { return STATIC_BOX.size(); }

    public static String useFactory(Factory factory) { return factory.create(); }

    public static int useBox(Box box) { return box.size(); }

    public static String useColor(Color c) { return c.hex(); }
}
"""

COLOR = """\
package demo;

public enum Color {
    RED;
    String hex() { return "#f00"; }
}
"""

# `Helper` names two nested types: the class a member of `Scoped`, and an
# enum a member of `Scoped.Other`. Java resolves each use to the member of
# the innermost enclosing type declaring it.
SCOPED = """\
package demo;

public final class Scoped {
    static class Helper { boolean check() { return true; } }

    public static boolean use(Helper h) { return h.check(); }

    static class Other {
        enum Helper {
            X;
            boolean check() { return false; }
        }

        static boolean useInner(Helper h) { return h.check(); }

        static class Box { int size() { return 2; } }

        static int viaNew() { Box b = new Box(); return b.size(); }

        static class Bag<T> { int count() { return 2; } }

        static int viaGeneric(Bag<String> bag) { return bag.count(); }

        static int viaArray(Box[] boxes) { return boxes[0].size(); }
    }

    static class Box { int size() { return 1; } }

    static class Bag<T> { int count() { return 1; } }
}
"""

# `Kind` inside Child is the member Child inherits from Parent, ahead of
# the one its enclosing Outer2 declares (JLS 8.5: inherited member types).
PARENT = """\
package demo;

public class Parent {
    public enum Kind { A; int code() { return 1; } }
}
"""
OUTER2 = """\
package demo;

public class Outer2 {
    enum Kind { B; int code() { return 2; } }

    static class Child extends Parent {
        int use(Kind k) { return k.code(); }
    }
}
"""

# A member type inherited from an implemented interface wins the same way
# (JLS 8.5), whether that interface is in another file or nested in the
# enclosing class itself.
IFACE = """\
package demo;

public interface Iface {
    enum Kind { A; int code() { return 1; } }
}
"""
OUTER3 = """\
package demo;

public class Outer3 {
    enum Kind { B; int code() { return 2; } }

    interface Local {
        enum Kind { C; int code() { return 3; } }
    }

    static class Child implements Iface {
        int use(Kind k) { return k.code(); }
    }

    static class Sibling implements Local {
        int use(Kind k) { return k.code(); }
    }
}
"""

# A supertype's private member type is not inherited (JLS 8.5), so the
# imported `api.Helper` is the one ViaPrivate reads. A protected one is
# inherited and shadows the import (Greptile, PR #2973).
API_HELPER = """\
package api;

public class Helper {
    public boolean check() { return true; }
}
"""
API_FACTORY = """\
package api;

public class Factory {
    public Helper make() { return new Helper(); }
}
"""
INHERIT = """\
package demo;

import api.Helper;

public class Inherit {
    static class PrivateBase {
        private static class Helper { boolean check() { return false; } }
    }

    static class ProtectedBase {
        protected static class Helper { boolean check() { return false; } }
    }

    static class ViaPrivate extends PrivateBase {
        boolean use(Helper h) { return h.check(); }
    }

    static class ViaProtected extends ProtectedBase {
        boolean use(Helper h) { return h.check(); }
    }
}
"""
# A method's return type is named where the method is declared: `make()`
# returns `api.Helper`, not the `Helper` the caller nests (Greptile, PR
# #2973).
CONSUMER = """\
package demo;

import api.Factory;
import api.Helper;

public class Consumer {
    static class Helper { boolean check() { return false; } }

    boolean use(Factory factory) {
        var x = factory.make();
        return x.check();
    }
}
"""
# A field's type is named where the field is declared: `Button` in Panel is
# the member Panel inherits from Widgets, also when a local copies the field
# (Greptile, PR #2973).
WIDGETS = """\
package demo;

public class Widgets {
    public static class Button { public void click() {} }
}
"""
PANEL = """\
package demo;

public class Panel extends Widgets {
    Button field;

    void press() {
        var x = this.field;
        x.click();
    }
}
"""
# A type parameter is the type variable, not an inherited member type of
# the same name: `Helper field` in Holder reads the type parameter, which
# resolves through the import as before scoping. A method's own type
# parameter shadows the class's member type the same way (Greptile, PR
# #2973).
HOLDER = """\
package demo;

import api.Helper;

class GenBase {
    static class Helper { boolean check() { return false; } }
}

public class Holder<Helper extends api.Helper> extends GenBase {
    Helper field;

    static class Own {
        static class Helper { boolean check() { return false; } }

        <Helper extends api.Helper> boolean viaMethod(Helper h) {
            return h.check();
        }
    }
}

class HolderUser {
    boolean use(Holder holder) {
        var x = holder.field;
        return x.check();
    }
}
"""

PREFIX = "src.main.java.demo"


@pytest.fixture(scope="module")
def graph(tmp_path_factory: pytest.TempPathFactory) -> RecordedGraph:
    root = tmp_path_factory.mktemp("jenum") / "jenum"
    _write(root, f"{PREFIX.replace('.', '/')}/Outer.java", OUTER)
    _write(root, f"{PREFIX.replace('.', '/')}/Color.java", COLOR)
    _write(root, f"{PREFIX.replace('.', '/')}/Scoped.java", SCOPED)
    _write(root, f"{PREFIX.replace('.', '/')}/Parent.java", PARENT)
    _write(root, f"{PREFIX.replace('.', '/')}/Outer2.java", OUTER2)
    _write(root, f"{PREFIX.replace('.', '/')}/Iface.java", IFACE)
    _write(root, f"{PREFIX.replace('.', '/')}/Outer3.java", OUTER3)
    _write(root, "src/main/java/api/Helper.java", API_HELPER)
    _write(root, "src/main/java/api/Factory.java", API_FACTORY)
    _write(root, f"{PREFIX.replace('.', '/')}/Inherit.java", INHERIT)
    _write(root, f"{PREFIX.replace('.', '/')}/Consumer.java", CONSUMER)
    _write(root, f"{PREFIX.replace('.', '/')}/Widgets.java", WIDGETS)
    _write(root, f"{PREFIX.replace('.', '/')}/Panel.java", PANEL)
    _write(root, f"{PREFIX.replace('.', '/')}/Holder.java", HOLDER)
    return _index(root, MagicMock())


def _calls_from(graph: RecordedGraph, caller: str) -> dict[str, str]:
    prefix = f"{graph.project}.{PREFIX}."
    return {
        dst.removeprefix(prefix): str(props.get("resolution"))
        for src, rel, dst, props in graph.edges
        if rel == "CALLS" and src == f"{prefix}{caller}"
    }


def _callees(graph: RecordedGraph, caller: str) -> dict[str, str]:
    return _calls_from(graph, f"Outer.Outer.{caller}")


def test_nested_enum_class_field_and_constant_body_receivers(
    graph: RecordedGraph,
) -> None:
    for caller, callee in (
        ("useKind(Kind)", "Outer.Outer.Kind.code()"),
        ("useLocalEnum()", "Outer.Outer.Kind.code()"),
        ("useField()", "Outer.Outer.Kind.code()"),
        ("useStaticBoxField()", "Outer.Outer.Box.size()"),
        ("useBox(Box)", "Outer.Outer.Box.size()"),
        ("useColor(Color)", "Color.Color.hex()"),
    ):
        assert _callees(graph, caller).get(callee) == "exact", caller

    # Constant body overrides abstract method -> call fans out to both definitions.
    assert _callees(graph, "useFactory(Factory)") == {
        "Outer.Outer.Factory.create()": "overload",
        "Outer.Outer.Factory.create()@15": "overload",
    }


def test_same_named_nested_and_inherited_types_resolve_in_callers_scope(
    graph: RecordedGraph,
) -> None:
    for caller, callee in (
        ("Scoped.Scoped.use(Helper)", "Scoped.Scoped.Helper.check()"),
        ("Scoped.Scoped.Other.useInner(Helper)", "Scoped.Scoped.Other.Helper.check()"),
        ("Scoped.Scoped.Other.viaNew()", "Scoped.Scoped.Other.Box.size()"),
        (
            "Scoped.Scoped.Other.viaGeneric(Bag<String>)",
            "Scoped.Scoped.Other.Bag.count()",
        ),
        ("Outer2.Outer2.Child.use(Kind)", "Parent.Parent.Kind.code()"),
        ("Outer3.Outer3.Child.use(Kind)", "Iface.Iface.Kind.code()"),
        ("Outer3.Outer3.Sibling.use(Kind)", "Outer3.Outer3.Local.Kind.code()"),
    ):
        assert _calls_from(graph, caller) == {callee: "exact"}, caller


_API_CHECK = "api.Helper.Helper.check()"


def test_uninherited_members_type_params_and_declared_types_keep_import(
    graph: RecordedGraph,
) -> None:
    prefix = f"{graph.project}.src.main.java."
    for caller, callee in (
        ("Inherit.Inherit.ViaPrivate.use(Helper)", _API_CHECK),
        (
            "Inherit.Inherit.ViaProtected.use(Helper)",
            "demo.Inherit.Inherit.ProtectedBase.Helper.check()",
        ),
        ("Consumer.Consumer.use(Factory)", _API_CHECK),
        ("Panel.Panel.press()", "demo.Widgets.Widgets.Button.click()"),
        ("Holder.HolderUser.use(Holder)", _API_CHECK),
        ("Holder.Holder.Own.viaMethod(Helper)", _API_CHECK),
    ):
        calls = {
            dst.removeprefix(prefix): str(props.get("resolution"))
            for src, rel, dst, props in graph.edges
            if rel == "CALLS" and src == f"{prefix}demo.{caller}"
        }
        calls.pop("api.Factory.Factory.make()", None)
        assert calls == {callee: "exact"}, (caller, calls)
