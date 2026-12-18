"""Python enum instances carry their declaring type through member reads (#3160)."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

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
