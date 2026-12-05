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
    # Parameters, fields and variants are opt-in capture groups.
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

    def test_lean_has_no_methods(
        self, lean_project: Path, mock_ingestor: MagicMock
    ) -> None:
        # `Point.add` is a function in the namespace `Point`, defined by its
        # module, not a member of the structure.
        _index(lean_project, mock_ingestor)
        assert get_nodes(mock_ingestor, NodeType.METHOD) == []
        assert _edges(mock_ingestor, cs.RelationshipType.DEFINES_METHOD) == []
        assert (MODULE, f"{MODULE}.Geometry.Point.add") in _edges(
            mock_ingestor, cs.RelationshipType.DEFINES
        )

    def test_a_function_is_named_by_its_last_part(
        self, lean_project: Path, mock_ingestor: MagicMock
    ) -> None:
        _index(lean_project, mock_ingestor)
        add = _props(mock_ingestor, NodeType.FUNCTION, f"{MODULE}.Geometry.Point.add")
        line = _line_of("def Point.add")
        assert add["name"] == "add"
        assert add["start_line"] == line
        assert add["end_line"] == line + 1
        assert (add["name_start_line"], add["name_start_col"]) == (line, 20)
        assert add["path"] == "Geometry/Basic.lean"

    @pytest.mark.parametrize(
        ("name", "modifiers"),
        [
            ("Point.add", []),
            ("add_zero'", ["private", "theorem"]),
            ("add_idem", ["lemma"]),
            ("Origin", ["protected", "noncomputable", "abbrev"]),
            ("secret", ["opaque"]),
            ("choice'", ["axiom"]),
            ("instAddPoint", ["instance"]),
            ("instShow", ["instance"]),
        ],
    )
    def test_modifiers_are_the_keywords_before_the_name(
        self,
        lean_project: Path,
        mock_ingestor: MagicMock,
        name: str,
        modifiers: list[str],
    ) -> None:
        # A plain `def` says nothing more than "function"; every other
        # keyword says what kind of declaration this is.
        _index(lean_project, mock_ingestor)
        props = _props(mock_ingestor, NodeType.FUNCTION, f"{MODULE}.Geometry.{name}")
        assert props["modifiers"] == modifiers

    def test_attributes_are_decorators(
        self, lean_project: Path, mock_ingestor: MagicMock
    ) -> None:
        _index(lean_project, mock_ingestor)
        add = _props(mock_ingestor, NodeType.FUNCTION, f"{MODULE}.Geometry.Point.add")
        assert add["decorators"] == ["simp", "inline"]
        bare = _props(mock_ingestor, NodeType.FUNCTION, f"{MODULE}.Geometry.add_idem")
        assert bare["decorators"] == []

    def test_an_attribute_on_the_line_above_starts_the_decorated_source(
        self, lean_project: Path, mock_ingestor: MagicMock
    ) -> None:
        source = (
            '@[extern "lean_fast", inline]\n'
            "def fast (n : Nat) : Nat := n\n"
            "\n"
            "@[simp] def same_line := 1\n"
        )
        _index(lean_project, mock_ingestor, source)
        fast = _props(mock_ingestor, NodeType.FUNCTION, f"{MODULE}.fast")
        assert fast["decorators"] == ['extern "lean_fast"', "inline"]
        assert (fast["start_line"], fast["decorated_start_line"]) == (2, 1)
        same = _props(mock_ingestor, NodeType.FUNCTION, f"{MODULE}.same_line")
        assert "decorated_start_line" not in same

    def test_a_doc_comment_is_the_docstring(
        self, lean_project: Path, mock_ingestor: MagicMock
    ) -> None:
        _index(lean_project, mock_ingestor)
        add = _props(mock_ingestor, NodeType.FUNCTION, f"{MODULE}.Geometry.Point.add")
        assert add["docstring"] == "Adds two points."

    def test_a_doc_comment_above_modifiers_is_still_the_docstring(
        self, lean_project: Path, mock_ingestor: MagicMock
    ) -> None:
        source = (
            "/-- First line.\n\nSecond paragraph. -/\n"
            "private noncomputable def hidden := 1\n"
        )
        _index(lean_project, mock_ingestor, source)
        hidden = _props(mock_ingestor, NodeType.FUNCTION, f"{MODULE}.hidden")
        assert hidden["docstring"] == "First line.\n\nSecond paragraph."

    def test_a_declaration_written_in_a_doc_comment_is_not_one(
        self, lean_project: Path, mock_ingestor: MagicMock
    ) -> None:
        # Negative: Lean's comments nest, doc comments too, so `fake` is
        # documentation, not a declaration; the grammar ends the doc comment
        # at the inner `-/`.
        source = "/-- Docs. Example:\n/- nested -/\ndef fake := 1\n-/\ndef real := 2\n"
        _index(lean_project, mock_ingestor, source)
        assert get_node_names(mock_ingestor, NodeType.FUNCTION) == {f"{MODULE}.real"}
        real = _props(mock_ingestor, NodeType.FUNCTION, f"{MODULE}.real")
        assert real["docstring"].startswith("Docs. Example:")
        assert "def fake := 1" in real["docstring"]

    def test_a_doc_comment_holding_a_nested_comment_is_the_docstring(
        self, lean_project: Path, mock_ingestor: MagicMock
    ) -> None:
        source = "/-- Doc with /- a remark -/ in it. -/\ndef x := 1\n"
        _index(lean_project, mock_ingestor, source)
        x = _props(mock_ingestor, NodeType.FUNCTION, f"{MODULE}.x")
        assert x["docstring"].startswith("Doc with")
        assert x["docstring"].endswith("in it.")
        assert "a remark" in x["docstring"]

    @pytest.mark.parametrize(
        "comment",
        [
            "-- just a remark",
            "/- a block comment, not documentation -/",
            "/-! a module note, about the file -/",
        ],
    )
    def test_an_ordinary_comment_is_not_a_docstring(
        self, lean_project: Path, mock_ingestor: MagicMock, comment: str
    ) -> None:
        _index(lean_project, mock_ingestor, f"{comment}\ndef plain := 1\n")
        plain = _props(mock_ingestor, NodeType.FUNCTION, f"{MODULE}.plain")
        assert plain["docstring"] is None

    @pytest.mark.parametrize(
        "source",
        [
            "open Batteries in\n/-- Under the open. -/\n@[inline]\ndef heap := 1\n",
            "open A in\nopen B in\n/-- Under the open. -/\ndef heap := 1\n",
            "/-- Under the open. -/\nopen Batteries in\ndef heap := 1\n",
        ],
    )
    def test_a_doc_comment_under_or_above_open_in_is_the_docstring(
        self, lean_project: Path, mock_ingestor: MagicMock, source: str
    ) -> None:
        _index(lean_project, mock_ingestor, "end X\n\n" + source)
        heap = _props(mock_ingestor, NodeType.FUNCTION, f"{MODULE}.heap")
        assert heap["docstring"] == "Under the open."

    @pytest.mark.parametrize(
        "comment",
        ["-- just a remark", "/- a block comment, not documentation -/"],
    )
    def test_an_ordinary_comment_under_open_in_is_not_a_docstring(
        self, lean_project: Path, mock_ingestor: MagicMock, comment: str
    ) -> None:
        source = f"/-- About `first`. -/\ndef first := 1\n\nopen B in\n{comment}\ndef heap := 1\n"
        _index(lean_project, mock_ingestor, source)
        heap = _props(mock_ingestor, NodeType.FUNCTION, f"{MODULE}.heap")
        assert heap["docstring"] is None

    @pytest.mark.parametrize(
        "declaration",
        ["def b := 1", "@[simp] def b := 1", "private theorem b : True := trivial"],
    )
    def test_a_doc_comment_the_grammar_gives_to_the_declaration_above_is_found(
        self, lean_project: Path, mock_ingestor: MagicMock, declaration: str
    ) -> None:
        # `v₀` is an error to the grammar; ending `a` with one makes it take
        # the doc comment under it for its own last child.
        source = (
            f"def a (v₀ : Nat) : Nat :=\n  f v₀\n\n/-- Doc of b. -/\n{declaration}\n"
        )
        _index(lean_project, mock_ingestor, source)
        b = _props(mock_ingestor, NodeType.FUNCTION, f"{MODULE}.b")
        assert b["docstring"] == "Doc of b."
        a = _props(mock_ingestor, NodeType.FUNCTION, f"{MODULE}.a")
        assert a["docstring"] is None

    @pytest.mark.parametrize(
        "between",
        [
            "-- a remark\n",
            "/- a block comment -/\n",
            # A doc comment with a line between documents nothing below.
            "/-- Detached. -/\n\n",
        ],
    )
    def test_what_the_grammar_gives_to_the_declaration_above_is_not_always_a_doc(
        self, lean_project: Path, mock_ingestor: MagicMock, between: str
    ) -> None:
        source = f"def a (v₀ : Nat) : Nat :=\n  f v₀\n\n{between}def b := 1\n"
        _index(lean_project, mock_ingestor, source)
        b = _props(mock_ingestor, NodeType.FUNCTION, f"{MODULE}.b")
        assert b["docstring"] is None

    def test_a_doc_comment_documents_only_what_is_under_it(
        self, lean_project: Path, mock_ingestor: MagicMock
    ) -> None:
        source = "/-- About `first`. -/\ndef first := 1\n\ndef second := 2\n"
        _index(lean_project, mock_ingestor, source)
        second = _props(mock_ingestor, NodeType.FUNCTION, f"{MODULE}.second")
        assert second["docstring"] is None

    def test_everything_is_exported_but_what_is_private(
        self, lean_project: Path, mock_ingestor: MagicMock
    ) -> None:
        _index(lean_project, mock_ingestor)
        exported = {
            call[0][1]["qualified_name"]: call[0][1]["is_exported"]
            for call in get_nodes(mock_ingestor, NodeType.FUNCTION)
        }
        assert exported.pop(f"{MODULE}.Geometry.add_zero'") is False
        assert set(exported.values()) == {True}

    def test_names_keep_what_the_grammar_cannot_lex(
        self, lean_project: Path, mock_ingestor: MagicMock
    ) -> None:
        source = (
            "theorem beq_nil₁ : True := trivial\n"
            "theorem beq_nil₂ : True := trivial\n"
            "def «my def» := 1\n"
        )
        _index(lean_project, mock_ingestor, source)
        assert get_node_names(mock_ingestor, NodeType.FUNCTION) == {
            f"{MODULE}.beq_nil₁",
            f"{MODULE}.beq_nil₂",
            f"{MODULE}.«my def»",
        }

    def test_two_anonymous_instances_named_alike_stay_two(
        self, lean_project: Path, mock_ingestor: MagicMock
    ) -> None:
        source = (
            "instance [A a] : Foo (Bar a) where\n  x := 1\n\n"
            "instance [B a] : Foo (Bar a) where\n  x := 2\n"
        )
        _index(lean_project, mock_ingestor, source)
        names = get_node_names(mock_ingestor, NodeType.FUNCTION)
        assert len(names) == 2
        assert f"{MODULE}.instFooBar" in names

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
    """A declaration no parse can read is missing from the graph: the sync
    names the file and says how many, as it does for SQL (#3180)."""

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
        # What stands around them is indexed all the same.
        assert get_node_names(mock_ingestor, NodeType.FUNCTION) == {
            f"{MODULE}.whole",
            f"{MODULE}.after",
        }

    def test_a_declaration_recovered_command_by_command_is_not_reported(
        self, lean_project: Path, mock_ingestor: MagicMock
    ) -> None:
        # Negative: the whole-file parse loses `last`, the recovery finds it.
        source = (
            "@[simp, grind =] theorem first : True := trivial\n\n"
            "def countdown (n : Nat) : Nat :=\n"
            "  if n = 0 then 0 else countdown (n - 1)\n"
            "termination_by n\n\n"
            "theorem last : True := trivial\n"
        )
        reports = _unreadable_reports(
            lambda: _index(lean_project, mock_ingestor, source)
        )
        assert reports == []
        assert f"{MODULE}.last" in get_node_names(mock_ingestor, NodeType.FUNCTION)

    def test_a_file_that_parses_is_not_reported(
        self, lean_project: Path, mock_ingestor: MagicMock
    ) -> None:
        assert _unreadable_reports(lambda: _index(lean_project, mock_ingestor)) == []

    @pytest.mark.parametrize(
        "source",
        [
            "",
            "#include <stdio.h>\nint main(void) {\n  return 0;\n}\n",
            # Named as far as it was written, so it is in the graph.
            "def whole := 1\n\ndef cut :=\n",
            # Not a declaration at all: nothing to lose.
            "/- def commented -/\n-- theorem\n#eval 1 +\n",
        ],
    )
    def test_what_opens_no_declaration_is_not_reported(
        self, lean_project: Path, mock_ingestor: MagicMock, source: str
    ) -> None:
        reports = _unreadable_reports(
            lambda: _index(lean_project, mock_ingestor, source)
        )
        assert reports == []

    def test_another_languages_broken_file_is_not_reported_as_lean(
        self, lean_project: Path, mock_ingestor: MagicMock
    ) -> None:
        (lean_project / "broken.py").write_text("def\n\ndef\n", encoding="utf-8")
        assert _unreadable_reports(lambda: _index(lean_project, mock_ingestor)) == []


class TestWhatIsNotAFunction:
    def test_an_example_is_not_indexed(
        self, lean_project: Path, mock_ingestor: MagicMock
    ) -> None:
        _index(lean_project, mock_ingestor, "example : 1 + 1 = 2 := rfl\n")
        assert get_nodes(mock_ingestor, NodeType.FUNCTION) == []

    def test_a_declaration_with_no_name_is_not_indexed(
        self, lean_project: Path, mock_ingestor: MagicMock
    ) -> None:
        source = "def whole := 1\n\ntheorem : True := trivial\n\ninstance := 2\n"
        _index(lean_project, mock_ingestor, source)
        assert get_node_names(mock_ingestor, NodeType.FUNCTION) == {f"{MODULE}.whole"}

    def test_fields_of_a_where_body_are_not_functions(
        self, lean_project: Path, mock_ingestor: MagicMock
    ) -> None:
        source = "instance : Monad Box where\n  pure x := x\n  bind b f := f b\n"
        _index(lean_project, mock_ingestor, source)
        assert get_node_names(mock_ingestor, NodeType.FUNCTION) == {
            f"{MODULE}.instMonadBox"
        }

    def test_local_bindings_are_not_functions(
        self, lean_project: Path, mock_ingestor: MagicMock
    ) -> None:
        source = (
            "def outer (n : Nat) : Nat :=\n"
            "  let inner (m : Nat) := m + 1\n"
            "  let f := fun x => x + n\n"
            "  inner (f n)\n"
        )
        _index(lean_project, mock_ingestor, source)
        assert get_node_names(mock_ingestor, NodeType.FUNCTION) == {f"{MODULE}.outer"}

    def test_a_declaration_in_a_comment_or_a_string_is_not_indexed(
        self, lean_project: Path, mock_ingestor: MagicMock
    ) -> None:
        source = (
            "/- def commented := 1 -/\n"
            "-- theorem also_commented : True := trivial\n"
            "/- Commented out, nested comment and all:\n"
            "/-- Its doc. -/\n"
            "def nested_out := 1\n"
            "-/\n"
            'def real := "def in_string := 1"\n'
        )
        _index(lean_project, mock_ingestor, source)
        assert get_node_names(mock_ingestor, NodeType.FUNCTION) == {f"{MODULE}.real"}

    def test_a_file_that_is_not_lean_defines_nothing(
        self, lean_project: Path, mock_ingestor: MagicMock
    ) -> None:
        source = "#include <stdio.h>\nint main(void) {\n  return 0;\n}\n"
        _index(lean_project, mock_ingestor, source)
        assert get_nodes(mock_ingestor, NodeType.FUNCTION) == []
        assert get_nodes(mock_ingestor, NodeType.CLASS) == []
        assert get_node_names(mock_ingestor, NodeType.MODULE) == {MODULE}

    def test_an_empty_file_is_a_module_with_nothing_in_it(
        self, lean_project: Path, mock_ingestor: MagicMock
    ) -> None:
        _index(lean_project, mock_ingestor, "")
        assert get_node_names(mock_ingestor, NodeType.MODULE) == {MODULE}
        assert get_nodes(mock_ingestor, NodeType.FUNCTION) == []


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
        assert all(
            p["qualified_name"] == f"{MODULE}.f.{p['index']}" for p in parameters
        )

    def test_a_parameter_belongs_to_its_function(
        self, lean_project: Path, mock_ingestor: MagicMock
    ) -> None:
        _index(lean_project, mock_ingestor, self.SOURCE, PARAMETERS)
        owners = {
            owner
            for owner, _ in _edges(mock_ingestor, cs.RelationshipType.HAS_PARAMETER)
        }
        assert owners == {f"{MODULE}.f"}

    def test_an_anonymous_instance_binder_binds_no_name(
        self, lean_project: Path, mock_ingestor: MagicMock
    ) -> None:
        source = "def g [Monad m] (x : Nat) : Nat := x\n"
        _index(lean_project, mock_ingestor, source, PARAMETERS)
        names = [
            (call[0][1]["name"], call[0][1]["index"])
            for call in get_nodes(mock_ingestor, cs.NodeLabel.PARAMETER)
        ]
        # `[Monad m]` takes a place and binds nothing; `x` is second.
        assert names == [("x", 1)]

    def test_a_declaration_without_binders_has_no_parameters(
        self, lean_project: Path, mock_ingestor: MagicMock
    ) -> None:
        source = "theorem t : True := trivial\n"
        _index(lean_project, mock_ingestor, source, PARAMETERS)
        assert get_nodes(mock_ingestor, cs.NodeLabel.PARAMETER) == []

    def test_parameters_are_recorded_only_when_asked_for(
        self, lean_project: Path, mock_ingestor: MagicMock
    ) -> None:
        _index(lean_project, mock_ingestor, self.SOURCE)
        assert get_nodes(mock_ingestor, cs.NodeLabel.PARAMETER) == []


class TestTypes:
    def test_structures_classes_and_inductives_have_their_kinds(
        self, lean_project: Path, mock_ingestor: MagicMock
    ) -> None:
        _index(lean_project, mock_ingestor)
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

    def test_a_type_is_named_by_its_last_part(
        self, lean_project: Path, mock_ingestor: MagicMock
    ) -> None:
        _index(lean_project, mock_ingestor)
        point = _props(mock_ingestor, NodeType.CLASS, f"{MODULE}.Geometry.Point")
        assert point["name"] == "Point"
        assert point["docstring"] == "A point in the plane."
        assert point["is_exported"] is True
        line = _line_of("structure Point where")
        assert (point["start_line"], point["end_line"]) == (line, line + 3)
        area = _props(mock_ingestor, NodeType.INTERFACE, f"{MODULE}.Geometry.Area")
        assert area["name"] == "Area"
        assert area["docstring"] == "Things with an area."

    def test_a_private_type_is_not_exported_and_keeps_its_attributes(
        self, lean_project: Path, mock_ingestor: MagicMock
    ) -> None:
        source = "@[ext] private structure Hidden where\n  n : Nat\n"
        _index(lean_project, mock_ingestor, source)
        hidden = _props(mock_ingestor, NodeType.CLASS, f"{MODULE}.Hidden")
        assert hidden["is_exported"] is False
        assert hidden["decorators"] == ["ext"]
        assert hidden["modifiers"] == ["private"]

    def test_a_modules_types_are_defined_by_the_module(
        self, lean_project: Path, mock_ingestor: MagicMock
    ) -> None:
        _index(lean_project, mock_ingestor)
        defines = _edges(mock_ingestor, cs.RelationshipType.DEFINES)
        for name in ("Point", "Shape", "Area", "Proven"):
            assert (MODULE, f"{MODULE}.Geometry.{name}") in defines

    def test_structure_fields_are_fields(
        self, lean_project: Path, mock_ingestor: MagicMock
    ) -> None:
        _index(lean_project, mock_ingestor, capture=MEMBERS)
        fields = {
            call[0][1]["qualified_name"]: call[0][1].get("type_name")
            for call in get_nodes(mock_ingestor, cs.NodeLabel.FIELD)
        }
        assert fields == {
            f"{MODULE}.Geometry.Point.x": "Nat",
            f"{MODULE}.Geometry.Point.y": "Nat",
            f"{MODULE}.Geometry.Area.area": "α → Nat",
        }
        assert set(_edges(mock_ingestor, cs.RelationshipType.HAS_FIELD)) == {
            (f"{MODULE}.Geometry.Point", f"{MODULE}.Geometry.Point.x"),
            (f"{MODULE}.Geometry.Point", f"{MODULE}.Geometry.Point.y"),
            (f"{MODULE}.Geometry.Area", f"{MODULE}.Geometry.Area.area"),
        }

    def test_constructors_are_the_variants_in_order(
        self, lean_project: Path, mock_ingestor: MagicMock
    ) -> None:
        _index(lean_project, mock_ingestor, capture=MEMBERS)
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
        assert set(_edges(mock_ingestor, cs.RelationshipType.HAS_VARIANT)) == {
            (f"{MODULE}.Geometry.Shape", f"{MODULE}.Geometry.Shape.circle"),
            (f"{MODULE}.Geometry.Shape", f"{MODULE}.Geometry.Shape.square"),
        }

    def test_an_inductive_without_constructors_has_no_variants(
        self, lean_project: Path, mock_ingestor: MagicMock
    ) -> None:
        _index(lean_project, mock_ingestor, "inductive Empty' where\n", MEMBERS)
        assert get_node_names(mock_ingestor, NodeType.ENUM) == {f"{MODULE}.Empty'"}
        assert get_nodes(mock_ingestor, cs.NodeLabel.ENUM_VARIANT) == []

    def test_a_structure_value_is_not_a_type(
        self, lean_project: Path, mock_ingestor: MagicMock
    ) -> None:
        source = (
            "def origin : Point := { x := 0, y := 0 }\n"
            "instance : Inhabited Point where\n  default := origin\n"
        )
        _index(lean_project, mock_ingestor, source, MEMBERS)
        assert get_nodes(mock_ingestor, NodeType.CLASS) == []
        assert get_nodes(mock_ingestor, cs.NodeLabel.FIELD) == []


class TestModule:
    def test_the_module_note_is_the_modules_docstring(
        self, lean_project: Path, mock_ingestor: MagicMock
    ) -> None:
        # Below the copyright comment and the imports, where Lean files keep
        # it; the copyright comment is not documentation.
        _index(lean_project, mock_ingestor)
        module = _props(mock_ingestor, NodeType.MODULE, MODULE)
        assert module["docstring"] == (
            "# Plane geometry\n\nPoints, shapes and their areas."
        )

    @pytest.mark.parametrize(
        "source",
        [
            "/- Copyright (c) 2026. -/\ndef a := 1\n",
            "-- a remark\ndef a := 1\n",
            "/-- Documents `a`, not the file. -/\ndef a := 1\n",
            "def a := 1\n",
        ],
    )
    def test_a_file_without_a_module_note_has_no_docstring(
        self, lean_project: Path, mock_ingestor: MagicMock, source: str
    ) -> None:
        _index(lean_project, mock_ingestor, source)
        assert _props(mock_ingestor, NodeType.MODULE, MODULE).get("docstring") is None

    def test_a_module_is_named_by_its_path(
        self, lean_project: Path, mock_ingestor: MagicMock
    ) -> None:
        (lean_project / "Main.lean").write_text("def main := 1\n", encoding="utf-8")
        _index(lean_project, mock_ingestor)
        assert get_node_names(mock_ingestor, NodeType.MODULE) == {
            MODULE,
            f"{PROJECT}.Main",
        }

    @pytest.mark.parametrize("lakefile", ["lakefile.toml", "lakefile.lean"])
    def test_a_lakefile_makes_its_directory_a_package(
        self, lean_project: Path, mock_ingestor: MagicMock, lakefile: str
    ) -> None:
        (lean_project / "Geometry" / lakefile).write_text(
            'name = "geometry"\n' if lakefile.endswith(".toml") else "",
            encoding="utf-8",
        )
        _index(lean_project, mock_ingestor)
        assert f"{PROJECT}.Geometry" in get_node_names(mock_ingestor, NodeType.PACKAGE)

    def test_a_directory_without_a_lakefile_is_not_a_package(
        self, lean_project: Path, mock_ingestor: MagicMock
    ) -> None:
        _index(lean_project, mock_ingestor)
        assert get_nodes(mock_ingestor, NodeType.PACKAGE) == []
