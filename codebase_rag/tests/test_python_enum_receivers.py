"""Python enum instances carry their declaring type through member reads (#3160)."""

from contextlib import ExitStack
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.tests.test_go_engine_incremental import Synced
from codebase_rag.tests.test_rename_op import _index, _write


def _calls(tmp_path: Path, definitions: str, source: str) -> dict[str, tuple[str, str]]:
    root = tmp_path / "project"
    _write(root, "colors.py", definitions)
    _write(
        root,
        "app.py",
        """class Archive:
    def describe(self): return "archive"
"""
        + source,
    )
    graph = _index(root, MagicMock())
    return {
        a.split(".")[-1]: (b.removeprefix(graph.project + "."), p["resolution"])
        for a, rel, b, p in graph.edges
        if rel == "CALLS" and b.endswith(".describe")
    }


@pytest.mark.parametrize("base", ["Enum", "IntEnum", "StrEnum", "Flag", "IntFlag"])
def test_named_and_indexed_enum_members(tmp_path: Path, base: str) -> None:
    value = '"red"' if base == "StrEnum" else "1"
    calls = _calls(
        tmp_path,
        "",
        f"""import enum
class Color(enum.{base}):
    RED={value}
    def describe(self): return self.name
def member(): return Color.RED.describe()
def lookup(): return Color["RED"].describe()
def dynamic(key): return Color[key].describe()
def local():
    c = Color.RED
    return c.describe()
def lookup_local():
    c = Color["RED"]
    return c.describe()
def annotated(c: Color): return c.describe()
def by_value(): return Color({value}).describe()
""",
    )
    assert calls == {
        name: ("app.Color.describe", "exact")
        for name in (
            "member",
            "lookup",
            "dynamic",
            "local",
            "lookup_local",
            "annotated",
            "by_value",
        )
    }


def test_imported_subclass_uses_inherited_enum_method(tmp_path: Path) -> None:
    calls = _calls(
        tmp_path,
        """from enum import Enum as Base
class Mixin(Base):
    def describe(self): return self.name
class Color(Mixin):
    red = 1
""",
        """import colors
from colors import Color as C
def alias(): return C.red.describe()
def dotted(): return colors.Color.red.describe()
def local():
    value = C.red
    return value.describe()
""",
    )
    assert calls == {
        name: ("colors.Mixin.describe", "exact")
        for name in ("alias", "dotted", "local")
    }


@pytest.mark.parametrize("base", ["TextChoices", "IntegerChoices", "Choices"])
def test_django_choice_subclasses(tmp_path: Path, base: str) -> None:
    calls = _calls(
        tmp_path,
        f"""from django.db import models
class Status(models.{base}):
    PENDING = 1
    def describe(self): return self.label
""",
        """from colors import Status
def display(): return Status.PENDING.describe()
""",
    )
    assert calls == {"display": ("colors.Status.describe", "exact")}


def test_nonmembers_do_not_bind_to_an_unrelated_class(tmp_path: Path) -> None:
    calls = _calls(
        tmp_path,
        """from enum import Enum, nonmember
class Color(Enum):
    RED = 1
    OTHER = nonmember(2)
    def describe(self): return self.name
""",
        """from colors import Color
def missing(): return Color.MISSING.describe()
def ignored(): return Color.OTHER.describe()
""",
    )
    assert not calls


def test_iteration_and_shadowed_class_name(tmp_path: Path) -> None:
    calls = _calls(
        tmp_path,
        "",
        """from enum import Enum
class Color(Enum):
    RED = 1
    def describe(self): return self.name
def each():
    for c in Color:
        c.describe()
def shadowed(Color): return Color.RED.describe()
""",
    )
    assert calls.get("each") == ("app.Color.describe", "exact"), calls
    assert calls.get("shadowed") != ("app.Color.describe", "exact")


def test_nested_enum_and_nested_class_on_enum(tmp_path: Path) -> None:
    calls = _calls(
        tmp_path,
        """from django.db import models
from enum import Enum, nonmember

class Order:
    class Status(models.TextChoices):
        OK = "ok"
        def describe(self): return self.label

class Color(Enum):
    RED = 1
    @nonmember
    class Helper:
        @staticmethod
        def describe(): return "helper"
    def describe(self): return self.name
""",
        """from colors import Color, Order
def nested_enum(): return Order.Status.OK.describe()
def nested_missing(): return Order.Status.MISSING.describe()
def nested_helper(): return Color.Helper.describe()
""",
    )
    assert calls == {
        "nested_enum": ("colors.Order.Status.describe", "exact"),
        "nested_helper": ("colors.Color.Helper.describe", "exact"),
    }


def test_comprehension_target_shadows_enum_only_inside_comprehension(
    tmp_path: Path,
) -> None:
    root = tmp_path / "project"
    _write(
        root,
        "colors.py",
        """from enum import Enum
class Color(Enum):
    RED = 1
    def describe(self): return self.name
""",
    )
    _write(
        root,
        "app.py",
        """from colors import Color
def render_shadowed(items):
    Color.RED.describe()
    return [Color.RED.describe() for Color in items]
def outer_only(items):
    _ = [Color for Color in items]
    return Color.RED.describe()
def inner_only(items):
    _ = Color
    return [Color.RED.describe() for Color in items]
""",
    )
    graph = _index(root, MagicMock())
    edges = [
        (a.split(".")[-1], b.removeprefix(graph.project + "."), p["resolution"])
        for a, rel, b, p in graph.edges
        if rel == "CALLS" and b.endswith(".describe")
    ]
    assert ("outer_only", "colors.Color.describe", "exact") in edges
    assert ("inner_only", "colors.Color.describe", "exact") not in edges
    assert edges.count(("render_shadowed", "colors.Color.describe", "exact")) == 1


@pytest.mark.index_engine("python=python")
def test_clear_python_inference_caches_clears_enum_members(tmp_path: Path) -> None:
    root = tmp_path / "project"
    _write(
        root,
        "app.py",
        """from enum import Enum
class Color(Enum):
    RED = 1
    def describe(self): return self.name
def use(): return Color.RED.describe()
""",
    )
    parsers, queries = load_parsers()
    updater = GraphUpdater(
        ingestor=MagicMock(), repo_path=root, parsers=parsers, queries=queries
    )
    updater.run(force=True)
    py_engine = updater.factory.type_inference._python_type_inference
    assert py_engine is not None
    assert py_engine._enum_members
    updater._clear_python_inference_caches()
    assert not py_engine._enum_members


def test_a_held_updater_reads_an_edited_enum_again(tmp_path: Path) -> None:
    members = "from enum import Enum\nclass Color(Enum):\n    RED = 1\n"
    describe = "    def describe(self): return self.name\n"
    root = tmp_path / "project"
    _write(root, "colors.py", members + describe)
    _write(
        root,
        "app.py",
        "from colors import Color\n"
        "def red(): return Color.RED.describe()\n"
        "def blue(): return Color.BLUE.describe()\n",
    )

    def exact(synced: Synced) -> set[str]:
        return {
            caller
            for caller in ("red", "blue")
            if any(
                f'.app.{caller}"' in line and "colors.Color.describe" in line
                for line in synced.graph
                if '"exact"' in line
            )
        }

    with ExitStack() as held_open:
        synced = Synced(root, tmp_path / "scratch", held_open)
        assert exact(synced) == {"red"}

        _write(root, "colors.py", members.replace("RED", "BLUE") + describe)
        synced.reingest(["colors.py"], [])

        assert exact(synced) == {"blue"}


def test_class_body_comprehension_iterable_respects_class_local_shadowing(
    tmp_path: Path,
) -> None:
    calls = _calls(
        tmp_path,
        """from enum import Enum
class Color(Enum):
    RED = 1
    def describe(self): return self.name
""",
        """from colors import Color
class Other:
    RED = object()
class Holder:
    Color = Other
    values = [x for x in Color.RED.describe()]
""",
    )
    assert calls.get("Holder") != ("colors.Color.describe", "exact"), calls


def test_subclass_nonmember_hides_base_nested_helper_class(tmp_path: Path) -> None:
    calls = _calls(
        tmp_path,
        """from enum import Enum, nonmember
class Other:
    @staticmethod
    def describe(): return "other"
class BaseColor(Enum):
    @nonmember
    class Helper:
        @staticmethod
        def describe(): return "base"
class InheritedColor(BaseColor):
    RED = 1
class OverriddenColor(BaseColor):
    RED = 1
    Helper = nonmember(Other)
""",
        """from colors import InheritedColor, OverriddenColor
def inherited(): return InheritedColor.Helper.describe()
def overridden(): return OverriddenColor.Helper.describe()
""",
    )
    assert calls.get("inherited") == ("colors.BaseColor.Helper.describe", "exact")
    assert calls.get("overridden") != ("colors.BaseColor.Helper.describe", "exact")


@pytest.mark.index_engine("python=python")
def test_the_enum_cache_holds_no_tree_the_ast_cache_evicted(tmp_path: Path) -> None:
    parsers, queries = load_parsers()
    for name in ("one", "two", "three"):
        (tmp_path / f"{name}.py").write_text(
            f"""from enum import Enum
class Color{name}(Enum):
    RED = 1
    def describe(self): return self.name
def use(): return Color{name}.RED.describe()
def again(): return Color{name}.MISSING.describe()
"""
        )
    updater = GraphUpdater(
        ingestor=MagicMock(), repo_path=tmp_path, parsers=parsers, queries=queries
    )
    updater.ast_cache.max_entries = 1
    updater.run()
    engine = updater.factory.type_inference.python_type_inference
    assert {
        qn.rpartition(".")[2]: names for qn, names in engine._enum_members.items()
    } == {f"Color{name}": frozenset({"RED"}) for name in ("one", "two", "three")}
