from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers


def _index_single_file(project_path: Path, filename: str, content: str) -> MagicMock:
    project_path.mkdir()
    (project_path / "__init__.py").write_text(encoding="utf-8", data="")
    (project_path / filename).write_text(encoding="utf-8", data=content)
    parsers, queries = load_parsers()
    ingestor = MagicMock()
    GraphUpdater(
        ingestor=ingestor,
        repo_path=project_path,
        parsers=parsers,
        queries=queries,
    ).run()
    return ingestor


def _rels(ingestor: MagicMock, rel_type: str) -> list[tuple[tuple, tuple]]:
    return [
        (call[0][0], call[0][2])
        for call in ingestor.ensure_relationship_batch.call_args_list
        if len(call[0]) >= 3 and call[0][1] == rel_type
    ]


@pytest.fixture(scope="module")
def indexed_inheritance(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[str, MagicMock]:
    project_path = tmp_path_factory.mktemp("inheritance") / "inheritance_test"
    ingestor = _index_single_file(
        project_path,
        "inheritance.py",
        '''"""Module with various inheritance patterns."""

from abc import ABC, abstractmethod
from typing import Protocol

class Animal:
    def __init__(self, name: str) -> None:
        self.name = name

    def speak(self) -> str:
        return "Some generic animal sound"

    def eat(self) -> str:
        return f"{self.name} is eating"

class Mammal(Animal):
    def __init__(self, name: str, fur_color: str) -> None:
        super().__init__(name)
        self.fur_color = fur_color

    def speak(self) -> str:
        return f"{self.name} makes mammal sounds"

    def give_birth(self) -> str:
        return f"{self.name} gives birth"

class Flyable(Protocol):
    def fly(self) -> str: ...

class Bird(Animal):
    def __init__(self, name: str, wingspan: float) -> None:
        super().__init__(name)
        self.wingspan = wingspan

    def speak(self) -> str:
        return f"{self.name} chirps"

    def fly(self) -> str:
        return f"{self.name} flies with {self.wingspan}m wingspan"

class Bat(Mammal, Flyable):
    def __init__(self, name: str, fur_color: str, wing_membrane: str) -> None:
        super().__init__(name, fur_color)
        self.wing_membrane = wing_membrane

    def speak(self) -> str:
        return f"{self.name} screeches"

    def fly(self) -> str:
        return f"{self.name} flies using {self.wing_membrane} wings"

    def echolocate(self) -> str:
        return f"{self.name} uses echolocation"

class Dog(Mammal):
    def speak(self) -> str:
        return f"{self.name} barks"

    def fetch(self) -> str:
        return f"{self.name} fetches the ball"

class Poodle(Dog):
    def __init__(self, name: str, fur_color: str, cut_style: str) -> None:
        super().__init__(name, fur_color)
        self.cut_style = cut_style

    def speak(self) -> str:
        return f"{self.name} yips elegantly"

    def get_groomed(self) -> str:
        return f"{self.name} gets a {self.cut_style} cut"

class Vehicle(ABC):
    def __init__(self, brand: str) -> None:
        self.brand = brand

    @abstractmethod
    def start_engine(self) -> str:
        pass

    def honk(self) -> str:
        return f"{self.brand} vehicle honks"

class Car(Vehicle):
    def start_engine(self) -> str:
        return f"{self.brand} car engine starts"

    def drive(self) -> str:
        return f"Driving the {self.brand} car"

class SmartCar(Car):
    def __init__(self, brand: str, ai_level: int) -> None:
        super().__init__(brand)
        self.ai_level = ai_level

    def start_engine(self) -> str:
        base_start = super().start_engine()
        return f"{base_start} with AI level {self.ai_level}"

    def autonomous_drive(self) -> str:
        return f"{self.brand} drives itself (AI level {self.ai_level})"

def use_inheritance() -> None:
    dog = Dog("Buddy", "brown")
    print(dog.speak())
    print(dog.eat())

    poodle = Poodle("Fifi", "white", "poodle cut")
    print(poodle.speak())
    print(poodle.give_birth())

    bat = Bat("Bruce", "black", "leather")
    print(bat.fly())
    print(bat.speak())

    smart_car = SmartCar("Tesla", 5)
    print(smart_car.start_engine())
''',
    )
    return project_path.name, ingestor


def test_inheritance_relationships_and_method_overrides(
    indexed_inheritance: tuple[str, MagicMock],
) -> None:
    """Verify single, multiple, and deep INHERITS edges plus OVERRIDES detection."""
    project_name, ingestor = indexed_inheritance
    mod = f"{project_name}.inheritance"

    inherits = _rels(ingestor, "INHERITS")
    for child, parent in [
        ("Mammal", "Animal"),
        ("Bird", "Animal"),
        ("Dog", "Mammal"),
        ("Poodle", "Dog"),
        ("Car", "Vehicle"),
        ("SmartCar", "Car"),
        ("Bat", "Mammal"),
        ("Bat", "Flyable"),
    ]:
        expected = (
            ("Class", "qualified_name", f"{mod}.{child}"),
            ("Class", "qualified_name", f"{mod}.{parent}"),
        )
        assert expected in inherits, f"Missing INHERITS: {child} -> {parent}"

    overrides = {(src[2], dst[2]) for src, dst in _rels(ingestor, "OVERRIDES")}
    for child_m, parent_m in [
        ("Mammal.speak", "Animal.speak"),
        ("Bird.speak", "Animal.speak"),
        ("Dog.speak", "Mammal.speak"),
        ("Poodle.speak", "Dog.speak"),
        ("Bat.speak", "Mammal.speak"),
        ("Car.start_engine", "Vehicle.start_engine"),
        ("SmartCar.start_engine", "Car.start_engine"),
    ]:
        assert (f"{mod}.{child_m}", f"{mod}.{parent_m}") in overrides, (
            f"Missing OVERRIDES: {child_m} -> {parent_m}"
        )


def test_super_and_inherited_method_calls_are_tracked(
    indexed_inheritance: tuple[str, MagicMock],
) -> None:
    """Verify super() calls and calls to inherited methods emit CALLS edges."""
    project_name, ingestor = indexed_inheritance
    mod = f"{project_name}.inheritance"

    calls = {(src[2], dst[2]) for src, dst in _rels(ingestor, "CALLS")}
    for caller, callee in [
        ("Mammal.__init__", "Animal.__init__"),
        ("Bird.__init__", "Animal.__init__"),
        ("Bat.__init__", "Mammal.__init__"),
        ("Poodle.__init__", "Mammal.__init__"),
        ("SmartCar.__init__", "Vehicle.__init__"),
        ("SmartCar.start_engine", "Car.start_engine"),
        ("use_inheritance", "Animal.eat"),
        ("use_inheritance", "Mammal.give_birth"),
    ]:
        assert (f"{mod}.{caller}", f"{mod}.{callee}") in calls, (
            f"Missing CALLS: {caller} -> {callee}"
        )


def test_diamond_mro_overrides_and_nearest_selection(tmp_path: Path) -> None:
    """Verify basic, complex, deep, asymmetric diamond MRO and nearest override selection."""
    project_path = tmp_path / "mro_test"
    ingestor = _index_single_file(
        project_path,
        "diamond_mro.py",
        '''"""Diamond inheritance patterns for MRO testing."""

class A:
    def method(self) -> str:
        return "A.method"
    def base_only(self) -> str:
        return "A.base_only"
    def deep_method(self) -> str:
        return "A.deep_method"
    def asym_method(self) -> str:
        return "A.asym_method"

class B(A):
    def method(self) -> str:
        return "B.method"
    def left_only(self) -> str:
        return "B.left_only"

class C(A):
    def method(self) -> str:
        return "C.method"
    def right_only(self) -> str:
        return "C.right_only"

class D(B, C):
    def diamond_method(self) -> str:
        return "D.diamond_method"

class E(B, C):
    def method(self) -> str:
        return "E.method"

class F:
    def f_method(self) -> str:
        return "F.f_method"
    def shared_method(self) -> str:
        return "F.shared_method"

class G(A, F):
    def shared_method(self) -> str:
        return "G.shared_method"

class H(B, F):
    def shared_method(self) -> str:
        return "H.shared_method"

class I(G, H):
    def complex_method(self) -> str:
        return "I.complex_method"

class J(A):
    def deep_method(self) -> str:
        return "J.deep_method"

class K(J):
    def deep_method(self) -> str:
        return "K.deep_method"

class L(A):
    def deep_method(self) -> str:
        return "L.deep_method"

class M(K, L):
    def final_method(self) -> str:
        return "M.final_method"

class N(A):
    def asym_method(self) -> str:
        return "N.asym_method"

class O(B):
    def asym_method(self) -> str:
        return "O.asym_method"

class P(N, O):
    def asym_final(self) -> str:
        return "P.asym_final"
''',
    )
    mod = f"{project_path.name}.diamond_mro"
    overrides = [(src[2], dst[2]) for src, dst in _rels(ingestor, "OVERRIDES")]
    override_set = set(overrides)

    for child_m, parent_m in [
        ("B.method", "A.method"),
        ("C.method", "A.method"),
        ("E.method", "B.method"),
        ("G.shared_method", "F.shared_method"),
        ("H.shared_method", "F.shared_method"),
        ("J.deep_method", "A.deep_method"),
        ("K.deep_method", "J.deep_method"),
        ("L.deep_method", "A.deep_method"),
        ("N.asym_method", "A.asym_method"),
        ("O.asym_method", "A.asym_method"),
    ]:
        assert (f"{mod}.{child_m}", f"{mod}.{parent_m}") in override_set, (
            f"Missing OVERRIDES: {child_m} -> {parent_m}"
        )

    # Non-overriding diamond points must not emit spurious OVERRIDES edges.
    for absent in ("D.method", "I.shared_method", "M.deep_method", "P.asym_method"):
        assert not [o for o in overrides if o[0] == f"{mod}.{absent}"], absent

    # E.method overrides only B.method (nearest parent in MRO), never A.method directly.
    e_overrides = [o for o in overrides if o[0] == f"{mod}.E.method"]
    assert e_overrides == [(f"{mod}.E.method", f"{mod}.B.method")], e_overrides
