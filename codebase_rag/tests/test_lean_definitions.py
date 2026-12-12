"""What a Lean 4 file's declarations are in the graph (issue #3838).

`def`, `theorem`, `lemma`, `abbrev`, `instance`, `opaque` and `axiom` are
Functions; `structure` is a Class, `class` an Interface and `inductive` an
Enum, with their fields and constructors. A declaration's qualified name is
its module, the namespaces open where it stands, and its own dotted name.
Lean has no methods: `Point.add` is a function in the namespace `Point`.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from loguru import logger

from codebase_rag import constants as cs
from codebase_rag.capture import resolve_capture
from codebase_rag.tests.conftest import (
    create_and_run_updater,
    get_node_names,
    get_nodes,
    get_relationships,
    run_updater,
)
from codebase_rag.types_defs import NodeType

SKIP = "lean"
PARAMETERS = ("+parameters",)
MEMBERS = ("+fields", "+enum_variants")
PROJECT = "lean_defs"
MODULE = f"{PROJECT}.Geometry.Basic"

GEOMETRY = """/-
Copyright (c) 2026 Someone. All rights reserved.
-/
import Init.Data.Nat.Basic

/-!
# Plane geometry

Points, shapes and their areas.
-/

namespace Geometry

/-- A point in the plane. -/
structure Point where
  x : Nat
  y : Nat := 0
  deriving Repr

inductive Shape where
  | circle (r : Nat)
  | square (side : Nat)
  deriving Repr

/-- Things with an area. -/
class Area (α : Type) where
  area : α → Nat

class inductive Proven where
  | intro

/-- Adds two points. -/
@[simp, inline] def Point.add (p q : Point) : Point :=
  { x := p.x + q.x, y := p.y + q.y }

private theorem add_zero' (p : Point) : Point.add p ⟨0, 0⟩ = p := by
  simp [Point.add]

lemma add_idem : True := trivial

protected noncomputable abbrev Origin : Point := ⟨0, 0⟩

opaque secret : Nat

axiom choice' : True

instance : Add Point where
  add := Point.add

instance instShow : ToString Point := ⟨fun p => toString p.x⟩

end Geometry

def main : IO Unit := pure ()
"""


@pytest.fixture
def lean_project(temp_repo: Path) -> Path:
    project = temp_repo / PROJECT
    (project / "Geometry").mkdir(parents=True)
    return project


def _index(
    project: Path,
    mock_ingestor: MagicMock,
    source: str = GEOMETRY,
    capture: tuple[str, ...] = (),
) -> None:
    (project / "Geometry" / "Basic.lean").write_text(source, encoding="utf-8")
    if not capture:
        run_updater(project, mock_ingestor, skip_if_missing=SKIP)
        return
    create_and_run_updater(
        project, mock_ingestor, SKIP, capture=resolve_capture(capture)
    )


def _unreadable_reports(index: Callable[[], None]) -> list[str]:
    messages: list[str] = []
    sink = logger.add(messages.append, level="WARNING", format="{message}")
    try:
        index()
    finally:
        logger.remove(sink)
    return [m.strip() for m in messages if "Lean declaration" in m]


def _line_of(text: str, source: str = GEOMETRY) -> int:
    (line,) = [
        number
        for number, content in enumerate(source.splitlines(), 1)
        if text in content
    ]
    return line


def _props(mock_ingestor: MagicMock, label: str, qualified_name: str) -> dict:
    found = [
        call[0][1]
        for call in get_nodes(mock_ingestor, label)
        if call[0][1]["qualified_name"] == qualified_name
    ]
    assert len(found) == 1, (
        f"{len(found)} {label} named {qualified_name}; "
        f"have {sorted(get_node_names(mock_ingestor, label))}"
    )
    return found[0]


def _edges(mock_ingestor: MagicMock, rel_type: str) -> list[tuple[str, str]]:
    return [
        (call.args[0][2], call.args[2][2])
        for call in get_relationships(mock_ingestor, rel_type)
    ]


class TestFunctions:
    def test_every_declaration_keyword_is_a_function(
        self, lean_project: Path, mock_ingestor: MagicMock
    ) -> None:
        _index(lean_project, mock_ingestor)
        assert get_node_names(mock_ingestor, NodeType.FUNCTION) == {
            f"{MODULE}.Geometry.Point.add",
            f"{MODULE}.Geometry.add_zero'",
            f"{MODULE}.Geometry.add_idem",
            f"{MODULE}.Geometry.Origin",
            f"{MODULE}.Geometry.secret",
            f"{MODULE}.Geometry.choice'",
            f"{MODULE}.Geometry.instAddPoint",
            f"{MODULE}.Geometry.instShow",
            f"{MODULE}.main",
        }
        assert get_nodes(mock_ingestor, NodeType.METHOD) == []
        assert _edges(mock_ingestor, cs.RelationshipType.DEFINES_METHOD) == []
        assert (MODULE, f"{MODULE}.Geometry.Point.add") in _edges(
            mock_ingestor, cs.RelationshipType.DEFINES
        )
        add = _props(mock_ingestor, NodeType.FUNCTION, f"{MODULE}.Geometry.Point.add")
        line = _line_of("def Point.add")
        assert add["name"] == "add"
        assert (add["start_line"], add["end_line"]) == (line, line + 1)
        assert (add["name_start_line"], add["name_start_col"]) == (line, 20)
        assert add["decorators"] == ["simp", "inline"]
        assert add["docstring"] == "Adds two points."
        assert add["is_exported"] is True
        for name, modifiers in (
            ("Point.add", []),
            ("add_zero'", ["private", "theorem"]),
            ("add_idem", ["lemma"]),
            ("Origin", ["protected", "noncomputable", "abbrev"]),
            ("secret", ["opaque"]),
            ("choice'", ["axiom"]),
            ("instAddPoint", ["instance"]),
        ):
            props = _props(
                mock_ingestor, NodeType.FUNCTION, f"{MODULE}.Geometry.{name}"
            )
            assert props["modifiers"] == modifiers
        assert (
            _props(mock_ingestor, NodeType.FUNCTION, f"{MODULE}.Geometry.add_zero'")[
                "is_exported"
            ]
            is False
        )

    def test_attributes_and_docstrings_on_preceding_lines(
        self, lean_project: Path, mock_ingestor: MagicMock
    ) -> None:
        source = (
            "/-- Fast helper. -/\n"
            '@[extern "lean_fast", inline]\n'
            "def fast (n : Nat) : Nat := n\n\n"
            "-- Ordinary comment\n"
            "@[simp] def same_line := 1\n"
        )
        _index(lean_project, mock_ingestor, source)
        fast = _props(mock_ingestor, NodeType.FUNCTION, f"{MODULE}.fast")
        assert fast["decorators"] == ['extern "lean_fast"', "inline"]
        assert (fast["start_line"], fast["decorated_start_line"]) == (3, 2)
        assert fast["docstring"] == "Fast helper."
        same = _props(mock_ingestor, NodeType.FUNCTION, f"{MODULE}.same_line")
        assert "decorated_start_line" not in same
        assert same.get("docstring") is None

    def test_declarations_after_a_command_the_grammar_cannot_read_are_indexed(
        self, lean_project: Path, mock_ingestor: MagicMock
    ) -> None:
        source = (
            "namespace N\n\n"
            "@[simp, grind =] theorem first : True := trivial\n\n"
            "def countdown (n : Nat) : Nat :=\n"
            "  if n = 0 then 0 else countdown (n - 1)\n"
            "termination_by n\n\n"
            "instance : Foo Bar where\n\n"
            "theorem last : True := trivial\n\n"
            "end N\n"
        )
        _index(lean_project, mock_ingestor, source)
        assert get_node_names(mock_ingestor, NodeType.FUNCTION) == {
            f"{MODULE}.N.first",
            f"{MODULE}.N.countdown",
            f"{MODULE}.N.instFooBar",
            f"{MODULE}.N.last",
        }
        first = _props(mock_ingestor, NodeType.FUNCTION, f"{MODULE}.N.first")
        assert first["decorators"] == ["simp", "grind"]
        assert first["start_line"] == 3


class TestUnreadableDeclarations:
    def test_an_unreadable_declaration_is_reported_by_file_and_count(
        self, lean_project: Path, mock_ingestor: MagicMock
    ) -> None:
        source = "def whole := 1\n\ndef\n\ntheorem\n\ndef after := 2\n"
        reports = _unreadable_reports(
            lambda: _index(lean_project, mock_ingestor, source)
        )
        assert reports == [
            "Geometry/Basic.lean: 2 Lean declaration(s) could not be parsed and "
            "are not in the graph (tree-sitter-lean4 reads a subset of Lean's "
            "syntax)"
        ]
        assert get_node_names(mock_ingestor, NodeType.FUNCTION) == {
            f"{MODULE}.whole",
            f"{MODULE}.after",
        }


class TestWhatIsNotAFunction:
    def test_non_declarations_are_not_indexed(
        self, lean_project: Path, mock_ingestor: MagicMock
    ) -> None:
        source = (
            "example : 1 + 1 = 2 := rfl\n"
            "/- def commented := 1 -/\n"
            "-- theorem also_commented : True := trivial\n"
            "def outer (n : Nat) : Nat :=\n"
            "  let inner (m : Nat) := m + 1\n"
            '  let s := "def in_string := 1"\n'
            "  inner n\n"
            "instance : Monad Box where\n  pure x := x\n"
        )
        _index(lean_project, mock_ingestor, source)
        assert get_node_names(mock_ingestor, NodeType.FUNCTION) == {
            f"{MODULE}.outer",
            f"{MODULE}.instMonadBox",
        }


class TestParameters:
    SOURCE = (
        "def f (a b : Nat) {α : Type} [inst : Monad m] (xs : List α := [])\n"
        "    (h₁ : a = b) : Nat := a\n"
    )

    def test_each_bound_name_is_a_parameter_in_order(
        self, lean_project: Path, mock_ingestor: MagicMock
    ) -> None:
        _index(lean_project, mock_ingestor, self.SOURCE, PARAMETERS)
        parameters = sorted(
            (call[0][1] for call in get_nodes(mock_ingestor, cs.NodeLabel.PARAMETER)),
            key=lambda props: props["index"],
        )
        assert [(p["name"], p["index"], p.get("type_name")) for p in parameters] == [
            ("a", 0, "Nat"),
            ("b", 1, "Nat"),
            ("α", 2, "Type"),
            ("inst", 3, "Monad m"),
            ("xs", 4, "List α"),
            ("h₁", 5, "a = b"),
        ]
        assert [p["has_default"] for p in parameters] == [
            False,
            False,
            False,
            False,
            True,
            False,
        ]
        assert {
            owner
            for owner, _ in _edges(mock_ingestor, cs.RelationshipType.HAS_PARAMETER)
        } == {f"{MODULE}.f"}

    def test_parameters_are_recorded_only_when_asked_for(
        self, lean_project: Path, mock_ingestor: MagicMock
    ) -> None:
        _index(lean_project, mock_ingestor, self.SOURCE)
        assert get_nodes(mock_ingestor, cs.NodeLabel.PARAMETER) == []


class TestTypes:
    def test_structures_classes_and_inductives_have_their_kinds_and_members(
        self, lean_project: Path, mock_ingestor: MagicMock
    ) -> None:
        _index(lean_project, mock_ingestor, capture=MEMBERS)
        assert get_node_names(mock_ingestor, NodeType.CLASS) == {
            f"{MODULE}.Geometry.Point"
        }
        assert get_node_names(mock_ingestor, NodeType.ENUM) == {
            f"{MODULE}.Geometry.Shape"
        }
        assert get_node_names(mock_ingestor, NodeType.INTERFACE) == {
            f"{MODULE}.Geometry.Area",
            f"{MODULE}.Geometry.Proven",
        }
        point = _props(mock_ingestor, NodeType.CLASS, f"{MODULE}.Geometry.Point")
        assert point["name"] == "Point"
        assert point["docstring"] == "A point in the plane."
        assert point["is_exported"] is True
        fields = {
            call[0][1]["qualified_name"]: call[0][1].get("type_name")
            for call in get_nodes(mock_ingestor, cs.NodeLabel.FIELD)
        }
        assert fields == {
            f"{MODULE}.Geometry.Point.x": "Nat",
            f"{MODULE}.Geometry.Point.y": "Nat",
            f"{MODULE}.Geometry.Area.area": "α → Nat",
        }
        variants = sorted(
            (
                call[0][1]
                for call in get_nodes(mock_ingestor, cs.NodeLabel.ENUM_VARIANT)
            ),
            key=lambda props: props["index"],
        )
        assert [(v["qualified_name"], v["name"], v["index"]) for v in variants] == [
            (f"{MODULE}.Geometry.Shape.circle", "circle", 0),
            (f"{MODULE}.Geometry.Shape.square", "square", 1),
        ]


class TestModule:
    def test_the_module_note_is_the_modules_docstring(
        self, lean_project: Path, mock_ingestor: MagicMock
    ) -> None:
        (lean_project / "Main.lean").write_text("def main := 1\n", encoding="utf-8")
        _index(lean_project, mock_ingestor)
        module = _props(mock_ingestor, NodeType.MODULE, MODULE)
        assert module["docstring"] == (
            "# Plane geometry\n\nPoints, shapes and their areas."
        )
        assert get_node_names(mock_ingestor, NodeType.MODULE) == {
            MODULE,
            f"{PROJECT}.Main",
        }
        assert get_nodes(mock_ingestor, NodeType.PACKAGE) == []

    def test_a_lakefile_makes_its_directory_a_package(
        self, lean_project: Path, mock_ingestor: MagicMock
    ) -> None:
        (lean_project / "Geometry" / "lakefile.toml").write_text(
            'name = "geometry"\n', encoding="utf-8"
        )
        _index(lean_project, mock_ingestor)
        assert f"{PROJECT}.Geometry" in get_node_names(mock_ingestor, NodeType.PACKAGE)
