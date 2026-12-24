"""A receiver's nearest type parameter supplies its upper bound (#3052)."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.tests.conftest import create_and_run_updater, get_relationships


def _area_calls(
    root: Path, store: MagicMock, language: cs.SupportedLanguage, files: dict[str, str]
) -> set[tuple[str, str, str]]:
    project = root / "shapes"
    project.mkdir()
    for path, source in files.items():
        (project / path).write_text(source, encoding="utf-8")
    create_and_run_updater(project, store, skip_if_missing=language)
    return {
        (
            call.args[0][2].split("(")[0].rsplit(".", 1)[1],
            call.args[2][2].rsplit(".", 2)[1],
            call.kwargs["properties"][cs.KEY_RESOLUTION],
        )
        for call in get_relationships(store, cs.RelationshipType.CALLS)
        if call.args[2][2].rsplit(".", 1)[-1].split("(")[0].lower() == "area"
    }


def test_java_extends_and_leftmost_intersection_bound(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    calls = _area_calls(
        tmp_path,
        mock_ingestor,
        cs.SupportedLanguage.JAVA,
        {
            "Box.java": """class Sq { double area() { return 1; } }
class Circle { double area() { return 2; } }
interface Shape { double area(); }
interface Marker {}
class Box<T extends Sq> {
    double plain(Sq t) { return t.area(); }
    double total(T t) { return t.area(); }
    static <U extends Sq> double use(U t) { return t.area(); }
    <T extends Circle> double inner(T t) { return t.area(); }
    <T extends Shape & Marker> double both(T t) { return t.area(); }
    <T> String unbounded(T t) { return t.toString(); }
}
"""
        },
    )
    assert calls == {
        ("plain", "Sq", "exact"),
        ("total", "Sq", "exact"),
        ("use", "Sq", "exact"),
        ("inner", "Circle", "exact"),
        ("both", "Shape", "exact"),
    }


def test_dart_extends_on_functions_and_classes(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    calls = _area_calls(
        tmp_path,
        mock_ingestor,
        cs.SupportedLanguage.DART,
        {
            "shapes.dart": """class Sq { double area() => 1; }
class Circle { double area() => 2; }
abstract class Shape { double area(); }
double plain(Sq t) => t.area();
double use<T extends Sq>(T t) => t.area();
class Box<T extends Sq> {
    double total(T t) => t.area();
    double inner<T extends Circle>(T t) => t.area();
    double via<U extends Shape>(U t) => t.area();
}
"""
        },
    )
    assert calls == {
        ("plain", "Sq", "exact"),
        ("total", "Sq", "exact"),
        ("use", "Sq", "exact"),
        ("inner", "Circle", "exact"),
        ("via", "Shape", "exact"),
    }


def test_csharp_where_on_methods_and_classes(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    calls = _area_calls(
        tmp_path,
        mock_ingestor,
        cs.SupportedLanguage.CSHARP,
        {
            "Shapes.cs": """class Sq { public double Area() => 1; }
class Circle { public double Area() => 2; }
interface IShape { double Area(); }
class Box<T> where T : Sq {
    double Plain(Sq t) => t.Area();
    double Total(T t) => t.Area();
    static double Use<U>(U t) where U : Sq => t.Area();
    double Inner<T>(T t) where T : Circle => t.Area();
    double Via<U>(U t) where U : IShape => t.Area();
}
"""
        },
    )
    assert calls == {
        ("Plain", "Sq", "exact"),
        ("Total", "Sq", "exact"),
        ("Use", "Sq", "exact"),
        ("Inner", "Circle", "exact"),
        ("Via", "IShape", "exact"),
    }


def test_python_typevar_and_inline_bounds(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    calls = _area_calls(
        tmp_path,
        mock_ingestor,
        cs.SupportedLanguage.PYTHON,
        {
            "shapes.py": """from typing import Generic, TypeVar
import typing as typ
class Sq:
    def area(self): return 1
class Circle:
    def area(self): return 2
T = TypeVar("T", bound=Sq)
U = typ.TypeVar("U", bound="Circle")
C = TypeVar("C", Sq, Circle)
def plain(t: Sq): return t.area()
def use(t: T): return t.area()
def quoted(t: U): return t.area()
def choices(t: C): return t.area()
class Box(Generic[T]):
    def total(self, t: T): return t.area()
class Inner[T: Circle]:
    def outer(self, t: T): return t.area()
    def inner[T: Sq](self, t: T): return t.area()
    def unbounded[T](self, t: T): return t.area()
"""
        },
    )
    assert calls == {
        ("plain", "Sq", "exact"),
        ("total", "Sq", "exact"),
        ("use", "Sq", "exact"),
        ("quoted", "Circle", "exact"),
        ("outer", "Circle", "exact"),
        ("inner", "Sq", "exact"),
    }


def test_typevar_uses_its_declaring_module_and_requires_a_unique_assignment(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    assert _area_calls(
        tmp_path,
        mock_ingestor,
        cs.SupportedLanguage.PYTHON,
        {
            "base.py": """from typing import TypeVar as TV
class Square:
    def area(self): return 1
T = TV("T", bound=Square)
""",
            "usage.py": """from base import T as Shape
from typing import TypeVar
class Other:
    def area(self): return 2
class Square(Other): pass
def use(t: Shape): return t.area()
T = TypeVar("T", bound=Other)
T = TypeVar("T")
def rebound(t: T): return t.area()
def make(name, bound): return None
S = make("S", bound=Other)
def unrelated(t: S): return t.area()
U = TypeVar("U", bound="Missing")
def unknown(t: U): return t.area()
""",
            "unrelated.py": """class Missing:
    def area(self): return 3
""",
        },
    ) == {("use", "Square", "exact")}


def test_unbounded_parameters_shadow_an_outer_bound(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    for language, name, source in (
        (
            cs.SupportedLanguage.JAVA,
            "Box.java",
            """class Sq { int area() { return 1; } }
class Circle { int area() { return 2; } }
class Box<T extends Sq> {
    <T> int missing(T t) { return t.area(); }
}
""",
        ),
        (
            cs.SupportedLanguage.DART,
            "box.dart",
            """class Sq { int area() => 1; }
class Circle { int area() => 2; }
class Box<T extends Sq> {
    int missing<T>(T t) => t.area();
}
""",
        ),
    ):
        root = tmp_path / language
        root.mkdir()
        mock_ingestor.reset_mock()
        assert not _area_calls(root, mock_ingestor, language, {name: source})


def test_java_bound_uses_declaring_scope(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    _area_calls(
        tmp_path,
        mock_ingestor,
        cs.SupportedLanguage.JAVA,
        {
            "Outer.java": """class Sq { int area() { return 1; } }
class Outer<T extends Sq> {
    class Inner {
        class Sq { int area() { return 2; } }
        int use(T t) { return t.area(); }
    }
}
"""
        },
    )
    targets = [
        call.args[2][2]
        for call in get_relationships(mock_ingestor, cs.RelationshipType.CALLS)
        if ".use(" in call.args[0][2] and call.args[2][2].endswith(".area()")
    ]
    assert len(targets) == 1
    assert targets[0].endswith(".Sq.area()")
    assert ".Inner." not in targets[0]


@pytest.mark.parametrize(
    "source",
    [
        """T = TypeVar("T", bound=Sq)
class Box:
    T = Circle
    def use(self, t: T): return t.area()
""",
        """T = TypeVar("T", bound=Sq[int] | Circle)
def use(t: T): return t.area()
""",
        """def TypeVar(name, *, bound): return Circle
T = TypeVar("T", bound=Sq)
def use(t: T): return t.area()
""",
        """T = TypeVar("T", bound=Sq)
if enabled:
    T = Circle
def use(t: T): return t.area()
""",
    ],
)
def test_ambiguous_or_replaced_typevars(
    tmp_path: Path, mock_ingestor: MagicMock, source: str
) -> None:
    calls = _area_calls(
        tmp_path,
        mock_ingestor,
        cs.SupportedLanguage.PYTHON,
        {
            "shapes.py": """from typing import TypeVar
class Sq:
    def area(self): return 1
class Circle:
    def area(self): return 2
"""
            + source
        },
    )
    assert ("use", "Sq", "exact") not in calls
