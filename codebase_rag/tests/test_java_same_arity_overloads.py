# Java same-arity overloads were told apart only by exact, primitive and boxed
# argument types. A cast argument carried no type; an argument whose type is a
# subtype of the parameter (`new LinkedHashMap<>()` for a `Map`, a project
# class for its project superclass or interface) ruled out every candidate;
# overloads inherited from a superclass were never weighed against the
# receiver's own. Each case fell back to the first declaration, and the edge
# still said `exact` (issue #2548).
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.tests.conftest import create_and_run_updater

PROJECT = "jover"

# The issue's repro, verbatim in shape.
NAMES = """package com.acme;

import java.util.function.Supplier;

class Shape {}
class Circle extends Shape {}
class Square extends Shape {}

public final class Names {
  static String name(Circle c, int n) { return "circle" + n; }
  static String name(Square s, int n) { return "square" + n; }

  static String viaParam(Square s) { return name(s, 1); }
  static String viaCast(Shape x) { return name((Square) x, 2); }
  static String viaParenCast(Shape x) { return name(((Square) x), 3); }
  static String viaVarCast(Shape x) {
    var s = (Square) x;
    return name(s, 5);
  }
  static String viaUnknown(Supplier<Square> s) { return name(s.get(), 4); }
}
"""

EXT = """package com.acme;

import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

public class Ext {
  static String get(List<String> l, Map<String, Integer> m) { return "list"; }
  static String get(Set<String> s, Map<Integer, String> m) { return "set"; }

  static String viaParamExt(Set<String> s) { return get(s, new LinkedHashMap<>()); }
  static String viaParamExt2(Set<String> s, Map<Integer, String> m) { return get(s, m); }

  static String put(Object o) { return "object"; }
  static String put(Map<String, Integer> m) { return "map"; }

  static String viaLibrarySubtype() { return put(new HashMap<String, Integer>()); }
}
"""

HIER = """package com.acme;

class Base2 {
  static String conv(Shape s, int n) { return "base"; }
}

class Stranger {
  static String conv(Square s, int n) { return "stranger"; }
}

public class Hier extends Base2 {
  static String conv(Circle c, int n) { return "child"; }

  static String use(Square s) { return conv(s, 1); }
  static String useCircle(Circle c) { return conv(c, 2); }
}
"""

# Only Base3.java declares the inherited overload: the pool must follow the
# superclass into another file.
BASE3 = """package com.acme;

public class Base3 {
  public String draw(Shape s) { return "base"; }
}
"""

CANVAS = """package com.acme;

public class Canvas extends Base3 {
  public String draw(Circle c) { return "circle"; }

  public String paint(Square s) { return draw(s); }
  public String paintOn(Canvas canvas, Square s) { return canvas.draw(s); }
}
"""

OVERRIDE = """package com.acme;

class Painter {
  String paint(Shape s) { return "painter"; }
}

public class FancyPainter extends Painter {
  @Override String paint(Shape s) { return "fancy"; }

  String run(Square sq) { return paint(sq); }
}
"""

SPECIFIC = """package com.acme;

class Tile extends Square {}

public class Specific {
  static String take(Object o) { return "object"; }
  static String take(Shape s) { return "shape"; }

  static String fit(Shape s) { return "shape"; }
  static String fit(Square s) { return "square"; }

  static String viaSubclass(Square sq) { return take(sq); }
  static String viaNearest(Tile t) { return fit(t); }
}
"""

IFACE = """package com.acme;

interface Api {}
interface Other {}
class Impl implements Api {}

public class Iface {
  static String accept(Other o) { return "other"; }
  static String accept(Api a) { return "api"; }

  static String viaImpl(Impl i) { return accept(i); }
}
"""

PRIM = """package com.acme;

public class Prim {
  static String take(String s) { return "s"; }
  static String take(int n) { return "i"; }

  static String viaPrimitiveCast(double d) { return take((int) d); }
}
"""

PROVEN = """package com.acme;

import java.time.Instant;
import java.time.temporal.Temporal;

class Widget {}

public class Proven {
  static String hold(Object o) { return "object"; }
  static String hold(Widget w) { return "widget"; }

  static String keep(Object o) { return "object"; }
  static String keep(Temporal t) { return "temporal"; }

  static String viaUnrelated(Instant t) { return hold(t); }
  static String viaUnindexedJdkSupertype(Instant t) { return keep(t); }
}
"""

# Type-variable parameters (CodeRabbit on #2800). An unbounded `<T> f(T)` beside
# `f(Object)` would clash by erasure, so the Object-beside-T shapes use bounds.
GENERIC = """package com.acme;

import java.util.function.Supplier;

public class Generic {
  static <T> String f(T x) { return "t"; }
  static String f(String s) { return "s"; }

  static <T extends CharSequence> String g(T x) { return "t"; }
  static String g(Object o) { return "o"; }

  static <T> String put(int k, T v) { return "int"; }
  static <T> String put(String k, T v) { return "string"; }

  static String viaUnknown(Supplier<String> s) { return f(s.get()); }
  static String viaString(String s) { return f(s); }
  static String viaBounded(String s) { return g(s); }
  static String viaTypeVariableArgument() { return put(1, "x"); }
}

class Box<T extends Number> {
  String put(T t) { return "t"; }
  String put(Object o) { return "o"; }
}

class BoxUser {
  String viaInteger(Box<Integer> box, Integer i) { return box.put(i); }
}
"""

# A JDK type outside the supertype table: whether IOException reaches
# Throwable is not visible, so handle(Object) is no certain pick.
FAULTS = """package com.acme;

import java.io.IOException;

class AppError extends Exception {}

class FaultBase {
  String report(Object o) { return "object"; }
}

class FaultChild extends FaultBase {
  String report(Throwable t) { return "throwable"; }

  String viaIo(IOException e) { return report(e); }
}

public class Faults {
  static String handle(Throwable t) { return "throwable"; }
  static String handle(Object o) { return "object"; }

  static String viaIo(IOException e) { return handle(e); }
  static String viaAppError(AppError e) { return handle(e); }
}
"""

# Greptile on #2800: a cast to a generic array type kept no array dimension.
ARRAY_CAST = """package com.acme;

import java.util.List;

public class ArrayCast {
  static String m(List<String> l) { return "list"; }
  static String m(Object[] a) { return "array"; }

  static String viaGenericArrayCast(Object value) { return m((List<String>[]) value); }
}
"""

# Greptile on #2800: parameter types that share a simple name across a
# hierarchy are different types, so neither method overrides the other.
LIST_BASE = """package com.acme;

public class ListBase {
  public String m(java.util.List<String> l) { return "util"; }
}
"""

LIST_CHILD = """package com.acme;

public class ListChild extends ListBase {
  public String m(java.awt.List l) { return "awt"; }

  public String viaUtil(java.util.List<String> l) { return m(l); }
}
"""

# square/javapoet's shape: TypeName.java:360 and ArrayTypeName.java:103.
TYPE_NAME = """package com.acme;

import java.lang.reflect.GenericArrayType;
import java.lang.reflect.Type;
import java.util.LinkedHashMap;
import java.util.Map;

public class TypeName {
  public static TypeName get(Type type) { return get(type, new LinkedHashMap<>()); }

  static TypeName get(Type type, Map<Type, TypeName> map) {
    if (type instanceof GenericArrayType) {
      return ArrayTypeName.get((GenericArrayType) type, map);
    }
    return null;
  }
}
"""

ARRAY_TYPE_NAME = """package com.acme;

import java.lang.reflect.GenericArrayType;
import java.lang.reflect.Type;
import java.util.LinkedHashMap;
import java.util.Map;
import javax.lang.model.type.ArrayType;

public final class ArrayTypeName extends TypeName {
  static ArrayTypeName get(ArrayType mirror, Map<Object, TypeName> typeVariables) {
    return null;
  }

  public static ArrayTypeName get(GenericArrayType type) {
    return get(type, new LinkedHashMap<>());
  }

  static ArrayTypeName get(GenericArrayType type, Map<Type, TypeName> map) {
    return null;
  }
}
"""

# Two overloads of one class whose parameter types share a simple name: one
# cannot override the other, so both stay candidates.
TWINS = """package com.acme;

public class Twins {
  static String of(javax.lang.model.type.TypeVariable t, int n) { return "model"; }
  static String of(java.lang.reflect.TypeVariable<?> t, int n) { return "reflect"; }

  static String viaReflect(java.lang.reflect.TypeVariable<?> t) { return of(t, 1); }
}
"""

# A varargs parameter handed straight on: square/javapoet's
# ParameterSpec.builder(..., Modifier... modifiers).
VARARGS = """package com.acme;

import java.util.Set;

public class Varargs {
  static String mods(String... names) { return "array"; }
  static String mods(Iterable<String> names) { return "iterable"; }

  static String forward(String... names) { return mods(names); }
  static String viaSet(Set<String> names) { return mods(names); }

  static String put(char c) { return "char"; }
  static String put(CharSequence s) { return "chars"; }

  static String viaBuilder(StringBuilder b) { return put(b); }
}
"""

# Greptile on #2800: the same pair written with imports, and a single
# same-named overload beside Object, where javac takes Object.
IMP_BASE = """package com.acme;

import java.util.List;

public class ImpBase {
  public String m(List<String> l) { return "util"; }
}
"""

IMP_CHILD = """package com.acme;

import java.awt.List;

public class ImpChild extends ImpBase {
  public String m(List l) { return "awt"; }
}
"""

IMP_USER = """package com.acme;

import java.util.List;

public class ImpUser {
  String viaChild(ImpChild c, List<String> l) { return c.m(l); }
}
"""

ONE_AWT = """package com.acme;

public class OneAwt {
  static String m(java.awt.List l) { return "awt"; }
  static String m(Object o) { return "object"; }

  static String viaUtil(java.util.List<String> l) { return m(l); }
}
"""

# Greptile on #2800: a class outside the index (org.vendor) may implement
# an interface the project declares, unlike a JDK class.
PLUGIN = """package com.acme;

public interface Plugin {}
"""

PLUGINS = """package com.acme;

import org.vendor.VendorPlugin;

public class Plugins {
  static String handle(Plugin p) { return "plugin"; }
  static String handle(Object o) { return "object"; }

  static String viaVendor(VendorPlugin p) { return handle(p); }
}
"""

# Greptile on #2800: a type variable stands for a reference type, so `T[]`
# takes no `int[]`, while `int[][]` is a `T[]` with T = int[].
GENERIC_ARRAYS = """package com.acme;

public class GenericArrays {
  static <T> String f(T[] a) { return "t"; }
  static String f(Object o) { return "o"; }

  static String viaInts(int[] xs) { return f(xs); }
  static String viaIntegers(Integer[] xs) { return f(xs); }
  static String viaIntGrid(int[][] xs) { return f(xs); }
}
"""

# CodeRabbit on #2800: supertypes written as scoped names (`Outer.Port`,
# `Map.Entry<K, V>`, `extends Outer.Frame`). One the walk drops must not let
# it claim it saw every supertype, which rules out the overload it applies to.
OUTER = """package com.acme;

public class Outer {
  public interface Port {}
  public static class Frame {}
}

class Rival {
  public interface Port {}
}
"""

# Greptile on #2800: another type's nested `Port`, in its own file.
ELSEWHERE = """package com.acme;

public class Elsewhere {
  public interface Port {}
}
"""

SCOPED = """package com.acme;

import java.util.Map;
import org.vendor.Vendor;

interface Unplugged {}
interface Socket {}
interface Holder<T> {}
class PortImpl implements Outer.Port {}
abstract class EntryImpl implements Map.Entry<String, Integer> {}
class FrameChild extends Outer.Frame {}
class Both implements Socket, Holder<String> {}
@interface Mark {}
class Plate {}
class Marked implements @Mark Socket {}
class MarkedPlate extends @Mark Plate {}
class VendorPortImpl implements Vendor.Port {}

public class Scoped {
  static String plug(Unplugged u) { return "unplugged"; }
  static String plug(Outer.Port p) { return "port"; }
  static String viaPort(PortImpl p) { return plug(p); }

  static String wear(Outer.Port p) { return "port"; }
  static String wear(Object o) { return "object"; }
  static String viaPortOrObject(PortImpl p) { return wear(p); }

  static String hold(Map.Entry<String, Integer> e) { return "entry"; }
  static String hold(Object o) { return "object"; }
  static String viaEntry(EntryImpl e) { return hold(e); }

  static String fit(Unplugged u) { return "unplugged"; }
  static String fit(Outer.Frame f) { return "frame"; }
  static String viaFrame(FrameChild c) { return fit(c); }

  static String wrap(Outer.Frame f) { return "frame"; }
  static String wrap(Object o) { return "object"; }
  static String viaFrameOrObject(FrameChild c) { return wrap(c); }

  static String mix(Unplugged u) { return "unplugged"; }
  static String mix(Holder<String> h) { return "holder"; }
  static String viaBoth(Both b) { return mix(b); }

  static String tag(Socket s) { return "socket"; }
  static String tag(Object o) { return "object"; }
  static String viaMarked(Marked m) { return tag(m); }

  static String rest(Plate p) { return "plate"; }
  static String rest(Object o) { return "object"; }
  static String viaMarkedPlate(MarkedPlate p) { return rest(p); }

  static String pick(Rival.Port p) { return "rival"; }
  static String pick(Object o) { return "object"; }
  static String viaRival(PortImpl p) { return pick(p); }

  static String aim(Elsewhere.Port p) { return "elsewhere"; }
  static String aim(Object o) { return "object"; }
  static String viaElsewhere(PortImpl p) { return aim(p); }
  static String viaPortToElsewhere(Outer.Port p) { return aim(p); }

  static String bet(Vendor.Port p) { return "vendor"; }
  static String bet(Object o) { return "object"; }
  static String viaVendor(PortImpl p) { return bet(p); }
  static String viaPortToVendor(Outer.Port p) { return bet(p); }

  static String viaVendorImpl(VendorPortImpl v) { return wear(v); }
  static String viaVendorPort(Vendor.Port p) { return wear(p); }
  static String viaPortToWear(Outer.Port p) { return wear(p); }
}
"""

VALIDATE = """package com.acme;

import java.util.function.Supplier;

public final class Validate {
  static <T extends CharSequence> T notEmpty(T s) { return s; }
  static <T extends CharSequence> T notEmpty(T s, String msg, Object... values) { return s; }
  static void isTrue(boolean b) {}
  static void isTrue(boolean b, Supplier<String> message) {}
  static void isTrue(boolean b, String message, Object... values) {}
  static void emit(String value) {}
  static void emit(String value, Object... rest) {}
  static void pick(Object value) {}
  static void pick(String... values) {}
  static void numbers(String s, int... values) {}
  static void numbers(String s, String... values) {}
}
"""

USE = """package com.acme;

public class Use {
  static final String MSG = "bad %d of %d";
  String one(String s) { return Validate.notEmpty(s); }
  String two(String s) { return Validate.notEmpty(s, "empty"); }
  void plain(int x) { Validate.isTrue(x > 0, "bad"); }
  void formatted(int x) { Validate.isTrue(x > 0, "bad %d", x); }
  void several(int x, int y) { Validate.isTrue(x > y, MSG, x, y); }
  void array(int x) { Validate.isTrue(x > 0, "bad %d", new Object[]{x}); }
  void nullable() { Validate.isTrue(true, "bad", null); }
  void hidden(int x) { Validate.emit("value " + x); }
  void fixed() { Validate.pick("one"); }
  void spread() { Validate.pick(); }
  void packed(String[] items) { Validate.pick(items); }
  void typed() { Validate.numbers("name", 1, 2, 3); }
}
"""

FILES = {
    "Names.java": NAMES,
    "Ext.java": EXT,
    "Hier.java": HIER,
    "Base3.java": BASE3,
    "Canvas.java": CANVAS,
    "FancyPainter.java": OVERRIDE,
    "Specific.java": SPECIFIC,
    "Iface.java": IFACE,
    "Prim.java": PRIM,
    "Proven.java": PROVEN,
    "TypeName.java": TYPE_NAME,
    "ArrayTypeName.java": ARRAY_TYPE_NAME,
    "Twins.java": TWINS,
    "Varargs.java": VARARGS,
    "Validate.java": VALIDATE,
    "Use.java": USE,
    "Generic.java": GENERIC,
    "Faults.java": FAULTS,
    "ArrayCast.java": ARRAY_CAST,
    "ListBase.java": LIST_BASE,
    "ListChild.java": LIST_CHILD,
    "ImpBase.java": IMP_BASE,
    "ImpChild.java": IMP_CHILD,
    "ImpUser.java": IMP_USER,
    "OneAwt.java": ONE_AWT,
    "Plugin.java": PLUGIN,
    "Plugins.java": PLUGINS,
    "GenericArrays.java": GENERIC_ARRAYS,
    "Outer.java": OUTER,
    "Elsewhere.java": ELSEWHERE,
    "Scoped.java": SCOPED,
}

ACME = f"{PROJECT}.com.acme"
GET_GENERIC_ARRAY = (
    "ArrayTypeName.ArrayTypeName.get(GenericArrayType,Map<Type, TypeName>)"
)


def _write(root: Path) -> Path:
    package = root / "com" / "acme"
    package.mkdir(parents=True)
    for name, body in FILES.items():
        (package / name).write_text(body, encoding="utf-8")
    return root


def _indexed(root: Path, package: str) -> dict[str, dict[str, str]]:
    # caller suffix (`Names.viaCast(Shape)`) -> {callee suffix: resolution}.
    ingestor = MagicMock()
    create_and_run_updater(root, ingestor, skip_if_missing="java")
    edges: dict[str, dict[str, str]] = {}
    for c in ingestor.ensure_relationship_batch.call_args_list:
        if c.args[1] != cs.RelationshipType.CALLS:
            continue
        props = (
            c.kwargs.get("properties") or (c.args[3] if len(c.args) > 3 else {}) or {}
        )
        caller = str(c.args[0][2]).removeprefix(f"{package}.")
        callee = str(c.args[2][2]).removeprefix(f"{package}.")
        edges.setdefault(caller, {})[callee] = str(props.get(cs.KEY_RESOLUTION))
    return edges


@pytest.fixture(scope="module")
def calls(tmp_path_factory: pytest.TempPathFactory) -> dict[str, dict[str, str]]:
    return _indexed(_write(tmp_path_factory.mktemp("jover") / PROJECT), ACME)


def _callees(calls: dict[str, dict[str, str]], caller: str) -> dict[str, str]:
    return calls.get(caller, {})


# --- cast, hierarchy, scoped, generic, JDK, and negative overload tests -----


def test_cast_arguments_select_cast_type_overload(
    calls: dict[str, dict[str, str]],
) -> None:
    expected_square = {"Names.Names.name(Square,int)": cs.EdgeResolution.EXACT}
    assert _callees(calls, "Names.Names.viaCast(Shape)") == expected_square
    assert _callees(calls, "Names.Names.viaParenCast(Shape)") == expected_square
    assert _callees(calls, "Names.Names.viaVarCast(Shape)") == expected_square
    assert _callees(calls, "Prim.Prim.viaPrimitiveCast(double)") == {
        "Prim.Prim.take(int)": cs.EdgeResolution.EXACT
    }
    assert _callees(calls, "ArrayCast.ArrayCast.viaGenericArrayCast(Object)") == {
        "ArrayCast.ArrayCast.m(Object[])": cs.EdgeResolution.EXACT
    }


def test_library_and_project_hierarchy_overloads(
    calls: dict[str, dict[str, str]],
) -> None:
    # Library subtypes keep other arguments deciding and beat Object.
    assert _callees(calls, "Ext.Ext.viaParamExt(Set<String>)") == {
        "Ext.Ext.get(Set<String>,Map<Integer, String>)": cs.EdgeResolution.EXACT
    }
    assert _callees(calls, "Ext.Ext.viaLibrarySubtype()") == {
        "Ext.Ext.put(Map<String, Integer>)": cs.EdgeResolution.EXACT
    }
    # Inherited overloads (same file and cross-file) are weighed against receiver's own.
    assert _callees(calls, "Hier.Hier.use(Square)") == {
        "Hier.Base2.conv(Shape,int)": cs.EdgeResolution.EXACT
    }
    expected_draw = {"Base3.Base3.draw(Shape)": cs.EdgeResolution.EXACT}
    assert _callees(calls, "Canvas.Canvas.paint(Square)") == expected_draw
    assert _callees(calls, "Canvas.Canvas.paintOn(Canvas,Square)") == expected_draw
    # Project superclass, nearest superclass, and interface specificity.
    assert _callees(calls, "Specific.Specific.viaSubclass(Square)") == {
        "Specific.Specific.take(Shape)": cs.EdgeResolution.EXACT
    }
    assert _callees(calls, "Specific.Specific.viaNearest(Tile)") == {
        "Specific.Specific.fit(Square)": cs.EdgeResolution.EXACT
    }
    assert _callees(calls, "Iface.Iface.viaImpl(Impl)") == {
        "Iface.Iface.accept(Api)": cs.EdgeResolution.EXACT
    }


def test_scoped_interface_and_superclass_overloads(
    calls: dict[str, dict[str, str]],
) -> None:
    for caller, expected in (
        ("Scoped.Scoped.viaPort(PortImpl)", "Scoped.Scoped.plug(Outer.Port)"),
        ("Scoped.Scoped.viaPortOrObject(PortImpl)", "Scoped.Scoped.wear(Outer.Port)"),
        (
            "Scoped.Scoped.viaEntry(EntryImpl)",
            "Scoped.Scoped.hold(Map.Entry<String, Integer>)",
        ),
        ("Scoped.Scoped.viaFrame(FrameChild)", "Scoped.Scoped.fit(Outer.Frame)"),
        (
            "Scoped.Scoped.viaFrameOrObject(FrameChild)",
            "Scoped.Scoped.wrap(Outer.Frame)",
        ),
        ("Scoped.Scoped.viaPortToWear(Outer.Port)", "Scoped.Scoped.wear(Outer.Port)"),
        ("Scoped.Scoped.viaBoth(Both)", "Scoped.Scoped.mix(Holder<String>)"),
    ):
        assert _callees(calls, caller) == {expected: cs.EdgeResolution.EXACT}, caller


def test_scoped_unproven_and_same_named_supertype_overloads(
    calls: dict[str, dict[str, str]],
) -> None:
    # Unreadable annotated supertypes never rule out their overload.
    for caller, applicable in (
        ("Scoped.Scoped.viaMarked(Marked)", "Scoped.Scoped.tag(Socket)"),
        ("Scoped.Scoped.viaMarkedPlate(MarkedPlate)", "Scoped.Scoped.rest(Plate)"),
    ):
        assert _callees(calls, caller) == {
            applicable: cs.EdgeResolution.OVERLOAD,
            f"{applicable.split('(', 1)[0]}(Object)": cs.EdgeResolution.OVERLOAD,
        }
    # Same-named supertype of a different enclosing type is no match.
    for caller, expected in (
        ("Scoped.Scoped.viaRival(PortImpl)", "Scoped.Scoped.pick(Object)"),
        ("Scoped.Scoped.viaElsewhere(PortImpl)", "Scoped.Scoped.aim(Object)"),
    ):
        assert _callees(calls, caller) == {expected: cs.EdgeResolution.EXACT}
    # Same-named type that nothing identifies stays an overload tie, never exact.
    for caller, contender in (
        ("Scoped.Scoped.viaVendor(PortImpl)", "Scoped.Scoped.bet(Vendor.Port)"),
        ("Scoped.Scoped.viaPortToVendor(Outer.Port)", "Scoped.Scoped.bet(Vendor.Port)"),
        (
            "Scoped.Scoped.viaPortToElsewhere(Outer.Port)",
            "Scoped.Scoped.aim(Elsewhere.Port)",
        ),
        (
            "Scoped.Scoped.viaVendorImpl(VendorPortImpl)",
            "Scoped.Scoped.wear(Outer.Port)",
        ),
        ("Scoped.Scoped.viaVendorPort(Vendor.Port)", "Scoped.Scoped.wear(Outer.Port)"),
    ):
        method = contender.split("(", 1)[0]
        assert _callees(calls, caller) == {
            contender: cs.EdgeResolution.OVERLOAD,
            f"{method}(Object)": cs.EdgeResolution.OVERLOAD,
        }


def test_javapoet_generic_array_and_varargs_overloads(
    calls: dict[str, dict[str, str]],
) -> None:
    assert _callees(calls, "TypeName.TypeName.get(Type,Map<Type, TypeName>)") == {
        GET_GENERIC_ARRAY: cs.EdgeResolution.EXACT
    }
    assert _callees(calls, "ArrayTypeName.ArrayTypeName.get(GenericArrayType)") == {
        GET_GENERIC_ARRAY: cs.EdgeResolution.EXACT
    }
    assert _callees(calls, "Names.Names.viaUnknown(Supplier<Square>)") == {
        "Names.Names.name(Circle,int)": cs.EdgeResolution.OVERLOAD,
        "Names.Names.name(Square,int)": cs.EdgeResolution.OVERLOAD,
    }
    assert _callees(calls, "Varargs.Varargs.forward(String...)") == {
        "Varargs.Varargs.mods(String...)": cs.EdgeResolution.EXACT
    }
    assert _callees(calls, "Varargs.Varargs.viaSet(Set<String>)") == {
        "Varargs.Varargs.mods(Iterable<String>)": cs.EdgeResolution.EXACT
    }


def test_type_variable_and_generic_array_overloads(
    calls: dict[str, dict[str, str]],
) -> None:
    assert _callees(calls, "Generic.Generic.viaUnknown(Supplier<String>)") == {
        "Generic.Generic.f(T)": cs.EdgeResolution.OVERLOAD,
        "Generic.Generic.f(String)": cs.EdgeResolution.OVERLOAD,
    }
    assert _callees(calls, "Generic.Generic.viaBounded(String)") == {
        "Generic.Generic.g(T)": cs.EdgeResolution.OVERLOAD,
        "Generic.Generic.g(Object)": cs.EdgeResolution.OVERLOAD,
    }
    assert _callees(calls, "Generic.BoxUser.viaInteger(Box<Integer>,Integer)") == {
        "Generic.Box.put(T)": cs.EdgeResolution.OVERLOAD,
        "Generic.Box.put(Object)": cs.EdgeResolution.OVERLOAD,
    }
    assert _callees(calls, "Generic.Generic.viaString(String)") == {
        "Generic.Generic.f(String)": cs.EdgeResolution.EXACT
    }
    assert _callees(calls, "Generic.Generic.viaTypeVariableArgument()") == {
        "Generic.Generic.put(int,T)": cs.EdgeResolution.EXACT
    }
    assert _callees(calls, "GenericArrays.GenericArrays.viaInts(int[])") == {
        "GenericArrays.GenericArrays.f(Object)": cs.EdgeResolution.EXACT
    }
    for caller in (
        "GenericArrays.GenericArrays.viaIntegers(Integer[])",
        "GenericArrays.GenericArrays.viaIntGrid(int[][])",
    ):
        assert _callees(calls, caller) == {
            "GenericArrays.GenericArrays.f(T[])": cs.EdgeResolution.OVERLOAD,
            "GenericArrays.GenericArrays.f(Object)": cs.EdgeResolution.OVERLOAD,
        }


def test_unindexed_jdk_and_external_interface_overloads(
    calls: dict[str, dict[str, str]],
) -> None:
    for caller in (
        "Faults.Faults.viaIo(IOException)",
        "Faults.Faults.viaAppError(AppError)",
    ):
        assert _callees(calls, caller) == {
            "Faults.Faults.handle(Throwable)": cs.EdgeResolution.OVERLOAD,
            "Faults.Faults.handle(Object)": cs.EdgeResolution.OVERLOAD,
        }
    assert _callees(calls, "Faults.FaultChild.viaIo(IOException)") == {
        "Faults.FaultChild.report(Throwable)": cs.EdgeResolution.OVERLOAD,
        "Faults.FaultBase.report(Object)": cs.EdgeResolution.OVERLOAD,
    }
    assert _callees(calls, "Proven.Proven.viaUnindexedJdkSupertype(Instant)") == {
        "Proven.Proven.keep(Temporal)": cs.EdgeResolution.OVERLOAD,
        "Proven.Proven.keep(Object)": cs.EdgeResolution.OVERLOAD,
    }
    assert _callees(calls, "Plugins.Plugins.viaVendor(VendorPlugin)") == {
        "Plugins.Plugins.handle(Plugin)": cs.EdgeResolution.OVERLOAD,
        "Plugins.Plugins.handle(Object)": cs.EdgeResolution.OVERLOAD,
    }
    assert _callees(calls, "Proven.Proven.viaUnrelated(Instant)") == {
        "Proven.Proven.hold(Object)": cs.EdgeResolution.EXACT
    }


def test_same_simple_name_across_packages_and_imports(
    calls: dict[str, dict[str, str]],
) -> None:
    assert _callees(
        calls, "Twins.Twins.viaReflect(java.lang.reflect.TypeVariable<?>)"
    ) == {
        "Twins.Twins.of(java.lang.reflect.TypeVariable<?>,int)": cs.EdgeResolution.EXACT
    }
    assert _callees(calls, "ListChild.ListChild.viaUtil(java.util.List<String>)") == {
        "ListBase.ListBase.m(java.util.List<String>)": cs.EdgeResolution.EXACT
    }
    assert _callees(calls, "ImpUser.ImpUser.viaChild(ImpChild,List<String>)") == {
        "ImpBase.ImpBase.m(List<String>)": cs.EdgeResolution.EXACT
    }
    callees = _callees(calls, "OneAwt.OneAwt.viaUtil(java.util.List<String>)")
    assert callees.get("OneAwt.OneAwt.m(Object)") is not None
    assert cs.EdgeResolution.EXACT not in callees.values()


def test_exact_override_and_negative_overload_guards(
    calls: dict[str, dict[str, str]],
) -> None:
    assert _callees(calls, "Names.Names.viaParam(Square)") == {
        "Names.Names.name(Square,int)": cs.EdgeResolution.EXACT
    }
    assert _callees(
        calls, "Ext.Ext.viaParamExt2(Set<String>,Map<Integer, String>)"
    ) == {"Ext.Ext.get(Set<String>,Map<Integer, String>)": cs.EdgeResolution.EXACT}
    assert _callees(calls, "Hier.Hier.useCircle(Circle)") == {
        "Hier.Hier.conv(Circle,int)": cs.EdgeResolution.EXACT
    }
    assert _callees(calls, "FancyPainter.FancyPainter.run(Square)") == {
        "FancyPainter.FancyPainter.paint(Shape)": cs.EdgeResolution.EXACT
    }
    all_callees = {callee for edges in calls.values() for callee in edges}
    assert "Hier.Stranger.conv(Square,int)" not in all_callees
    assert _callees(calls, "Varargs.Varargs.viaBuilder(StringBuilder)") == {
        "Varargs.Varargs.put(CharSequence)": cs.EdgeResolution.EXACT
    }


@pytest.mark.parametrize(
    ("caller", "target"),
    [
        ("one(String)", "notEmpty(T)"),
        ("two(String)", "notEmpty(T,String,Object...)"),
        ("plain(int)", "isTrue(boolean,String,Object...)"),
        ("formatted(int)", "isTrue(boolean,String,Object...)"),
        ("several(int,int)", "isTrue(boolean,String,Object...)"),
        ("array(int)", "isTrue(boolean,String,Object...)"),
        ("nullable()", "isTrue(boolean,String,Object...)"),
        ("hidden(int)", "emit(String)"),
        ("fixed()", "pick(Object)"),
        ("spread()", "pick(String...)"),
        ("packed(String[])", "pick(String...)"),
        ("typed()", "numbers(String,int...)"),
    ],
)
def test_varargs_overload_arity(
    calls: dict[str, dict[str, str]],
    caller: str,
    target: str,
) -> None:
    assert _callees(calls, f"Use.Use.{caller}") == {
        f"Validate.Validate.{target}": cs.EdgeResolution.EXACT
    }


def _overloads(root: Path, source: str) -> dict[str, dict[str, str]]:
    project = root / PROJECT
    project.mkdir()
    (project / "A.java").write_text(source, encoding="utf-8")
    return _indexed(project, f"{PROJECT}.A.A")


def test_an_empty_tail_is_decided_by_what_it_would_hold(tmp_path: Path) -> None:
    calls = _overloads(
        tmp_path,
        """class Animal {} class Dog extends Animal {}
class A {
  static void f(int a, Object... s) {} static void f(int a, String... s) {}
  static void g(Animal... s) {} static void g(Dog... s) {}
  static void h(long... s) {} static void h(int... s) {}
  void one() { f(1); } void two() { f(1, 2); }
  void none() { g(); } void primitive() { h(); }
}
""",
    )
    assert calls == {
        "one()": {"f(int,String...)": cs.EdgeResolution.EXACT},
        "two()": {"f(int,Object...)": cs.EdgeResolution.EXACT},
        "none()": {"g(Dog...)": cs.EdgeResolution.EXACT},
        "primitive()": {"h(int...)": cs.EdgeResolution.EXACT},
    }


def test_a_last_argument_competes_as_the_spread_array_only_when_it_may_be_one(
    tmp_path: Path,
) -> None:
    both = cs.EdgeResolution.OVERLOAD
    calls = _overloads(
        tmp_path,
        """import java.util.function.Supplier;
class A {
  static void f(Object a, Object b) {} static void f(String a, Object... b) {}
  static <T> void t(T... xs) {} static void t(Object x) {}
  static void m(int a) {} static void m(String a) {}
  void unknown(Supplier<Integer> s) { f("x", s.get()); }
  void scalar(Object o) { f("x", o); }
  void array(Object[] o) { f("x", o); }
  void nothing() { f("x", null); }
  void generic(String[] s) { t(s); }
  void element(String s) { t(s); }
  void primitives(int[] s) { t(s); }
  void reference() { m(null); }
}
""",
    )
    assert calls == {
        "unknown(Supplier<Integer>)": {
            "f(Object,Object)": both,
            "f(String,Object...)": both,
        },
        "scalar(Object)": {"f(Object,Object)": cs.EdgeResolution.EXACT},
        "array(Object[])": {"f(String,Object...)": cs.EdgeResolution.EXACT},
        "nothing()": {"f(String,Object...)": cs.EdgeResolution.EXACT},
        "generic(String[])": {"t(T...)": both, "t(Object)": both},
        "element(String)": {"t(Object)": cs.EdgeResolution.EXACT},
        "primitives(int[])": {"t(Object)": cs.EdgeResolution.EXACT},
        "reference()": {"m(String)": cs.EdgeResolution.EXACT},
    }
