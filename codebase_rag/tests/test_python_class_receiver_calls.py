"""Calling the bound class constructs it, calling an instance uses __call__ (#2679)."""

from pathlib import Path
from unittest.mock import MagicMock

from codebase_rag.tests.test_rename_op import _index, _write


def _edges(root: Path, source: str) -> set[tuple[str, str, str, str, int]]:
    _write(root, "m.py", source)
    graph = _index(root, MagicMock())
    prefix = f"{graph.project}.m."
    return {
        (
            src.removeprefix(prefix),
            rel,
            dst.removeprefix(prefix),
            props["resolution"],
            props["line"],
        )
        for src, rel, dst, props in graph.edges
        if rel in {"CALLS", "INSTANTIATES"}
    }


def test_factory_and_callable_instance_reach_different_methods(tmp_path: Path) -> None:
    edges = _edges(
        tmp_path,
        """class Config:
    def __init__(self, name): self.name = name
    def __call__(self, suffix): return self.name + suffix
    @classmethod
    def from_dict(cls, data):
        return cls(data["name"])
def test_config():
    return Config.from_dict({"name": "x"})
def test_instance():
    config = Config("x")
    return config("!")
""",
    )
    assert edges == {
        ("Config.from_dict", "INSTANTIATES", "Config", "exact", 6),
        ("Config.from_dict", "CALLS", "Config.__init__", "exact", 6),
        ("test_config", "CALLS", "Config.from_dict", "exact", 8),
        ("test_instance", "INSTANTIATES", "Config", "exact", 10),
        ("test_instance", "CALLS", "Config.__init__", "exact", 10),
        ("test_instance", "CALLS", "Config.__call__", "exact", 11),
    }


def test_inherited_constructor_and_concrete_overrides(tmp_path: Path) -> None:
    edges = _edges(
        tmp_path,
        """class Root:
    def __init__(self, n): self.n = n
class Base(Root):
    @classmethod
    def make(owner): return owner(1)
class Child(Base):
    def __init__(self, n): self.child = n
class Leaf(Child): pass
class Other(Root):
    def __init__(self, n): self.other = n
""",
    )
    assert edges == {
        ("Base.make", "INSTANTIATES", "Base", "exact", 5),
        ("Base.make", "CALLS", "Root.__init__", "overload", 5),
        ("Base.make", "CALLS", "Child.__init__", "overload", 5),
    }


def test_only_a_visible_bound_class_receiver_constructs(tmp_path: Path) -> None:
    edges = _edges(
        tmp_path,
        """class A:
    @classmethod
    def make(cls, f):
        before = cls()
        cls = f
        return cls()
    @staticmethod
    def static(cls): return cls()
    def plain(self, cls): return cls()
    @classmethod
    def loop(cls, items):
        for cls in items:
            cls()
    @classmethod
    def nested(cls, items):
        def captured(): return cls()
        def shadow(cls): return cls()
        callback = lambda cls: cls()
        return [cls() for cls in items]
    @classmethod
    def alias(cls, f):
        cls = f
        def late(): return cls()
        return late
def free(cls): return cls()
""",
    )
    assert {edge for edge in edges if edge[1] == "INSTANTIATES"} == {
        ("A.make", "INSTANTIATES", "A", "exact", 4),
        ("A.nested.captured", "INSTANTIATES", "A", "exact", 16),
    }


def test_reassigned_owner_and_mixin_initializer(tmp_path: Path) -> None:
    edges = _edges(
        tmp_path,
        """class Base:
    def __init__(self): pass
    @classmethod
    def make(owner): return owner()
    @classmethod
    def alias(owner, callback):
        owner = callback
        def late(): return owner()
        return late
class Mixin:
    def __init__(self): pass
class Child(Mixin, Base): pass
""",
    )
    assert not any(
        src == "Base.alias.late" and rel == "INSTANTIATES" for src, rel, *_ in edges
    )
    assert {
        dst for src, rel, dst, *_ in edges if src == "Base.make" and rel == "CALLS"
    } == {"Base.__init__", "Mixin.__init__"}


def test_a_closure_reads_the_nearest_binding_of_the_receivers_name(
    tmp_path: Path,
) -> None:
    edges = _edges(
        tmp_path,
        """class Base:
    def __init__(self): pass
    @classmethod
    def between(owner, callback):
        def middle():
            owner = callback
            def late(): return owner()
            return late
        return middle
    @classmethod
    def shared(owner, callback):
        def write():
            nonlocal owner
            owner = callback
        def read(): return owner()
        return write, read
    @classmethod
    def kept(owner):
        def fine(): return owner()
        return fine
""",
    )
    assert {src for src, rel, *_ in edges if rel == "INSTANTIATES"} == {
        "Base.kept.fine"
    }


def test_a_typedef_of_another_language_renames_no_python_class(tmp_path: Path) -> None:
    """A C++ `typedef Engine Motor;` beside them made every Python `Motor` an
    `Engine`."""
    _write(tmp_path, "engine.cpp", "class Engine {};\ntypedef Engine Motor;\n")
    edges = _edges(
        tmp_path,
        """class Engine:
    def run(self): ...
class Motor:
    def run(self): ...
def go(given: Motor):
    given.run()
""",
    )

    assert edges == {("go", "CALLS", "Motor.run", "exact", 6)}
