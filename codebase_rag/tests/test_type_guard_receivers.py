"""An explicitly tested type belongs to the branch or arm that matched it."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.tests.conftest import create_and_run_updater, get_relationships


def _calls(
    root: Path, language: str, files: dict[str, str]
) -> set[tuple[int, str, str]]:
    for path, source in files.items():
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(source, encoding="utf-8")
    mock = MagicMock()
    create_and_run_updater(root, mock, skip_if_missing=language)
    sites: set[tuple[int, str, str]] = set()
    for edge in get_relationships(mock, cs.RelationshipType.CALLS):
        props = edge.args[3] if len(edge.args) > 3 else edge.kwargs["properties"]
        target = edge.args[2][2].rsplit(".", 2)
        if target[-1].lower().removesuffix("()") in {"area", "unit", "dispose"}:
            sites.add(
                (props[cs.KEY_LINE], ".".join(target[-2:]), props[cs.KEY_RESOLUTION])
            )
    return sites


def test_java_record_components_and_switch_scope(temp_repo: Path) -> None:
    files = {
        "Cases.java": """interface Shape {}
record Circle(double r) implements Shape { double area() { return r * r; } }
record Square(double a) implements Shape {
  double area() { return a * a; }
  boolean unit() { return a == 1; }
}
record Box(Shape item) {}
class Cases {
  double match(Object s) {
    if (s instanceof Box(Circle x)) return x.area();
    if (s instanceof Square x && x.unit()) return x.area();
    if (!(s instanceof Circle x)) return 0;
    return x.area();
  }
  double expression(Shape s) {
    return switch (s) {
      case Circle x -> x.area();
      case Square x when x.unit() -> x.area();
      default -> 0;
    };
  }
  double statement(Shape s) {
    switch (s) {
      case Circle x: return x.area();
      case Square x: return x.area();
      default: return 0;
    }
  }
  double destructure(Object o) {
    return switch (o) {
      case Box(Square x) -> x.area();
      case Circle(double r) -> r;
      default -> 0;
    };
  }
}
"""
    }
    assert _calls(temp_repo, "java", files) == {
        (10, "Circle.area()", "exact"),
        (11, "Square.unit()", "exact"),
        (11, "Square.area()", "exact"),
        (13, "Circle.area()", "exact"),
        (17, "Circle.area()", "exact"),
        (18, "Square.unit()", "exact"),
        (18, "Square.area()", "exact"),
        (24, "Circle.area()", "exact"),
        (25, "Square.area()", "exact"),
        (31, "Square.area()", "exact"),
    }


def test_dart_pattern_promotion_and_cast(temp_repo: Path) -> None:
    files = {
        "lib/areas.dart": """abstract class Shape {}
class Circle implements Shape { int area() => 1; }
class Square implements Shape { int area() => 2; bool unit() => true; }
int viaIs(Shape s) => s is Circle ? s.area() : 0;
int viaAs(Shape s) => (s as Square).area();
int viaCase(Shape s) {
  if (s case Circle c) return c.area();
  return 0;
}
int viaExpr(Shape s) => switch (s) {
  Circle x => x.area(),
  Square x when x.unit() => x.area(),
  _ => 0,
};
int viaSwitch(Shape s) {
  switch (s) {
    case Circle x: return x.area();
    case Square x: return x.area();
    default: return 0;
  }
}
"""
    }
    assert _calls(temp_repo, "dart", files) == {
        (4, "Circle.area", "exact"),
        (5, "Square.area", "exact"),
        (7, "Circle.area", "exact"),
        (11, "Circle.area", "exact"),
        (12, "Square.unit", "exact"),
        (12, "Square.area", "exact"),
        (17, "Circle.area", "exact"),
        (18, "Square.area", "exact"),
    }


@pytest.mark.parametrize(
    ("language", "ext"), [("javascript", "js"), ("typescript", "ts")]
)
def test_instanceof_flow(temp_repo: Path, language: str, ext: str) -> None:
    files = {
        f"shapes.{ext}": """export class Circle { area() { return 1 } }
export class Square { area() { return 2 } unit() { return true } }
""",
        f"client.{ext}": """import { Circle, Square as Tile } from './shapes'
export function guarded(x) {
  if (x instanceof Tile && x.unit()) return x.area()
  if (!(x instanceof Circle)) throw Error()
  return x.area()
}
export function viaCatch(f) {
  try { return f() } catch (e) {
    return e instanceof Tile ? e.area() : 0
  }
}
export function branches(v) {
  if (v instanceof Circle) v.area()
  if (v instanceof Tile) v.area()
  return v.area()
}
""",
    }
    assert _calls(temp_repo, language, files) == {
        (3, "Square.unit", "exact"),
        (3, "Square.area", "exact"),
        (5, "Circle.area", "exact"),
        (9, "Square.area", "exact"),
        (13, "Circle.area", "exact"),
        (14, "Square.area", "exact"),
    }


def test_csharp_pattern_arms_keep_their_own_type(temp_repo: Path) -> None:
    files = {
        "Shapes.cs": """interface I {}
class Circle: I {public int Area()=>0; }
class Square: I {public int Area()=>1; public bool Unit()=>true; }
class Cases {
  public int ViaIs(I x) => x is Circle c ? c.Area() : 0;
  public int ViaSwitch(I s) => s switch {
    Circle x => x.Area(),
    Square x when x.Unit() => x.Area(),
    _ => 0
  };
  public int Statement(I s) {
    switch(s) {
      case Circle x: return x.Area();
      case Square x: return x.Area();
      default: return 0;
    }
  }
}
"""
    }
    assert _calls(temp_repo, "c_sharp", files) == {
        (5, "Circle.Area", "exact"),
        (7, "Circle.Area", "exact"),
        (8, "Square.Unit", "exact"),
        (8, "Square.Area", "exact"),
        (13, "Circle.Area", "exact"),
        (14, "Square.Area", "exact"),
    }


def test_external_disposable_does_not_call_its_container(temp_repo: Path) -> None:
    files = {
        "Container.cs": """using System;
class Container : IDisposable {
  object source = new object();
  public void Dispose() {
    if (source is IDisposable d) d.Dispose();
  }
}
"""
    }
    assert not _calls(temp_repo, "c_sharp", files)


def test_dart_promotion_stops_at_a_write(temp_repo: Path) -> None:
    files = {
        "guard.dart": """class Circle { int area() => 1; }
class Square { int area() => 2; }
int negative(Object s) { if (s is! Square) return 0; return s.area(); }
void run(dynamic s) {
  if (s is Circle) {
    s.area();
    s = Square();
    s.area();
  }
}
"""
    }
    sites = _calls(temp_repo, "dart", files)
    assert (3, "Square.area", "exact") in sites
    assert (6, "Circle.area", "exact") in sites
    assert not any(line == 8 and target == "Circle.area" for line, target, _ in sites)


def test_instanceof_cannot_outlive_a_write_or_cross_a_shadow(temp_repo: Path) -> None:
    files = {
        "guard.ts": """class Circle { area() {return 1} }
class Square { area() {return 2} }
export function run(x: any) {
  if (x instanceof Circle) {
    [new Square()].forEach(x => x.area())
    x.area()
    x = new Square()
    x.area()
  }
}
export function either(x: any) {
  if (x instanceof Square || Math.random()) x.area()
}
"""
    }
    sites = _calls(temp_repo, "typescript", files)
    assert (6, "Circle.area", "exact") in sites
    assert (8, "Square.area", "exact") in sites
    assert not any(line == 5 and target == "Circle.area" for line, target, _ in sites)
    assert not any(line == 12 for line, _, _ in sites)


@pytest.mark.parametrize(
    ("language", "ext"), [("javascript", "js"), ("typescript", "ts")]
)
def test_condition_write_ends_narrowing(
    temp_repo: Path, language: str, ext: str
) -> None:
    files = {
        f"guard.{ext}": """class Circle { area() {return 1} }
class Square { area() {return 2} }
export function run(x) {
  if (x instanceof Circle && (x = new Square())) x.area()
  if (x instanceof Circle && x.area()) x.area()
}
"""
    }
    sites = _calls(temp_repo, language, files)
    assert not any(line == 4 and target == "Circle.area" for line, target, _ in sites)
    assert (5, "Circle.area", "exact") in sites


def test_java_pattern_reassignment(temp_repo: Path) -> None:
    files = {
        "Cases.java": """class Circle { int area() {return 1;} }
class SpecialCircle extends Circle { int area() {return 2;} }
class Cases {
  void run(Object o) {
    if (o instanceof Circle c) {
      c.area();
      c = new SpecialCircle();
      c.area();
    }
    if (o instanceof Circle c) c.area();
  }
}
"""
    }
    assert _calls(temp_repo, "java", files) == {
        (6, "Circle.area()", "exact"),
        (8, "SpecialCircle.area()", "exact"),
        (10, "Circle.area()", "exact"),
    }


@pytest.mark.parametrize(
    ("language", "ext"), [("javascript", "js"), ("typescript", "ts")]
)
def test_instanceof_reads_its_class_as_a_value(
    temp_repo: Path, language: str, ext: str
) -> None:
    files = {
        f"guard.{ext}": """class Circle { area() {return 1} }
class Square { area() {return 2} }
export function handed(Circle, x) {
  if (x instanceof Circle) x.area()
}
export function local(x) {
  class Circle { area() {return 3} }
  if (x instanceof Circle) x.area()
}
export function own(x) {
  if (x instanceof Circle) x.area()
}
export function rebound(x) {
  const Circle = pick()
  if (x instanceof Circle) x.area()
}
"""
    }
    sites = _calls(temp_repo, language, files)
    module_class = [
        line
        for line, target, how in sites
        if target == "Circle.area" and how == "exact" and line in (4, 11, 15)
    ]
    assert module_class == [11]
    assert any(
        line == 8 and target.endswith("Circle.area") for line, target, _ in sites
    )
