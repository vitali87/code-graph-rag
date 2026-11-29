"""Which Lean 4 declarations use which (issue #3838).

Lean has no call syntax of its own: `f x` applies `f`, `exact f h` and
`simp [f]` use it as a proof, and `:= f` is it. Every use of a project
function inside a declaration is a CALLS edge from that declaration, found
by Lean's rule for names: the namespaces open where it is written (the
declaration's own included), then what `open` brought in. A name a binder,
a `let`, a `fun` or a pattern binds is that local, whatever the project
declares under the same name.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, _Call

import pytest

from codebase_rag import constants as cs
from codebase_rag.tests.conftest import get_relationships, run_updater

SKIP = "lean"
PROJECT = "lean_calls"


@pytest.fixture
def project(temp_repo: Path) -> Path:
    root = temp_repo / PROJECT
    root.mkdir()
    return root


def _index(root: Path, mock_ingestor: MagicMock, files: dict[str, str] | str) -> None:
    if isinstance(files, str):
        files = {"Main.lean": files}
    for relative, source in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")
    run_updater(root, mock_ingestor, skip_if_missing=SKIP)


def _qn(*parts: str) -> str:
    return ".".join((PROJECT, *parts))


def _properties(call: _Call) -> dict:
    return call.args[3] if len(call.args) > 3 else call.kwargs.get("properties", {})


def _calls(mock_ingestor: MagicMock) -> set[tuple[str, str]]:
    return {
        (call.args[0][2], call.args[2][2])
        for call in get_relationships(mock_ingestor, cs.RelationshipType.CALLS)
    }


def _sites(mock_ingestor: MagicMock, caller: str, callee: str) -> list[dict]:
    return sorted(
        (
            _properties(call)
            for call in get_relationships(mock_ingestor, cs.RelationshipType.CALLS)
            if (call.args[0][2], call.args[2][2]) == (caller, callee)
        ),
        key=lambda props: (props["line"], props["col"]),
    )


class TestUses:
    def test_an_application_is_a_call(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        _index(project, mock_ingestor, "def f (n : Nat) := n\n\ndef g := f 1\n")
        assert _calls(mock_ingestor) == {(_qn("Main", "g"), _qn("Main", "f"))}
        (edge,) = get_relationships(mock_ingestor, cs.RelationshipType.CALLS)
        assert str(edge.args[0][0]) == "Function"
        assert str(edge.args[2][0]) == "Function"

    def test_a_site_says_where_and_with_how_many_arguments(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        source = "def f (a b c : Nat) := a\n\ndef g :=\n  f 1 2 3\n"
        _index(project, mock_ingestor, source)
        (site,) = _sites(mock_ingestor, _qn("Main", "g"), _qn("Main", "f"))
        assert (site["line"], site["col"]) == (4, 2)
        assert (site["end_line"], site["end_col"]) == (4, 3)
        assert site["arg_count"] == 3
        assert site["resolution"] == cs.EdgeResolution.EXACT

    def test_a_bare_name_is_a_use_with_no_arguments(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        _index(project, mock_ingestor, "def f := 1\n\ndef g := f\n")
        (site,) = _sites(mock_ingestor, _qn("Main", "g"), _qn("Main", "f"))
        assert "arg_count" not in site
        assert (site["line"], site["col"]) == (3, 9)

    def test_arguments_that_are_functions_are_uses_too(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        source = (
            "def f (n : Nat) := n\ndef h (n : Nat) := n\n"
            "def apply' (k : Nat → Nat) (n : Nat) := k n\n\n"
            "def g := apply' f (h 2)\n"
        )
        _index(project, mock_ingestor, source)
        caller = _qn("Main", "g")
        assert {callee for who, callee in _calls(mock_ingestor) if who == caller} == {
            _qn("Main", "apply'"),
            _qn("Main", "f"),
            _qn("Main", "h"),
        }
        (applied,) = _sites(mock_ingestor, caller, _qn("Main", "apply'"))
        assert applied["arg_count"] == 2

    def test_a_theorems_statement_and_proof_use_what_they_name(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        source = (
            "def f (n : Nat) := n\n"
            "theorem f_eq (n : Nat) : f n = n := rfl\n"
            "theorem helper : True := trivial\n\n"
            "theorem t (n : Nat) : f (f n) = n := by\n"
            "  simp [f_eq, helper]\n"
            "  exact f_eq n\n"
        )
        _index(project, mock_ingestor, source)
        caller = _qn("Main", "t")
        assert {callee for who, callee in _calls(mock_ingestor) if who == caller} == {
            _qn("Main", "f"),
            _qn("Main", "f_eq"),
            _qn("Main", "helper"),
        }
        # Twice in the statement; once in `simp`, once applied in `exact`.
        assert len(_sites(mock_ingestor, caller, _qn("Main", "f"))) == 2
        lemma = _sites(mock_ingestor, caller, _qn("Main", "f_eq"))
        assert [site["line"] for site in lemma] == [6, 7]
        assert [site.get("arg_count") for site in lemma] == [None, 1]
        # A use in a statement belongs to the theorem, never to the file.
        assert not any(who == _qn("Main") for who, _ in _calls(mock_ingestor))

    def test_recursion_is_a_call_to_itself(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        source = (
            "def fib : Nat → Nat\n  | 0 => 0\n  | 1 => 1\n"
            "  | n + 2 => fib n + fib (n + 1)\n"
        )
        _index(project, mock_ingestor, source)
        assert _calls(mock_ingestor) == {(_qn("Main", "fib"), _qn("Main", "fib"))}
        assert len(_sites(mock_ingestor, _qn("Main", "fib"), _qn("Main", "fib"))) == 2

    def test_do_notation_pipelines_and_lambdas_are_read(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        source = (
            "def load (n : Nat) : IO Nat := pure n\n"
            "def show' (n : Nat) : IO Unit := pure ()\n"
            "def twice (n : Nat) := n + n\n"
            "def neg (n : Nat) := n\n\n"
            "def main : IO Unit := do\n"
            "  let n ← load 1\n"
            "  let m := n |> twice\n"
            "  let k := neg <| twice m\n"
            "  let xs := [1, 2].map fun x => twice x\n"
            "  show' (k + xs.length)\n"
        )
        _index(project, mock_ingestor, source)
        caller = _qn("Main", "main")
        assert {callee for who, callee in _calls(mock_ingestor) if who == caller} == {
            _qn("Main", name) for name in ("load", "show'", "twice", "neg")
        }

    def test_a_where_body_belongs_to_its_instance(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        source = (
            "def helper (n : Nat) := n\n"
            "class Area (α : Type) where\n  area : α → Nat\n"
            "inductive Shape where\n  | square (side : Nat)\n\n"
            "instance : Area Shape where\n"
            "  area\n    | .square s => helper s\n"
        )
        _index(project, mock_ingestor, source)
        assert _calls(mock_ingestor) == {
            (_qn("Main", "instAreaShape"), _qn("Main", "helper"))
        }

    def test_a_name_keeps_its_subscript(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        source = "def f₁ := 1\ndef f₂ := 2\n\ndef g := f₂ + 1\n"
        _index(project, mock_ingestor, source)
        assert _calls(mock_ingestor) == {(_qn("Main", "g"), _qn("Main", "f₂"))}

    def test_a_use_outside_any_declaration_is_the_files(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        source = "def f (n : Nat) := n\n\n#eval f 1\n\nexample : f 2 = 2 := rfl\n"
        _index(project, mock_ingestor, source)
        assert _calls(mock_ingestor) == {(_qn("Main"), _qn("Main", "f"))}
        edges = get_relationships(mock_ingestor, cs.RelationshipType.CALLS)
        assert {str(edge.args[0][0]) for edge in edges} == {"Module"}
        assert sorted(_properties(edge)["line"] for edge in edges) == [3, 5]

    def test_uses_after_a_command_the_grammar_cannot_read_keep_their_caller(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        source = (
            "def f (n : Nat) := n\n\n"
            "@[simp, grind =] theorem first : f 1 = 1 := rfl\n\n"
            "def countdown (n : Nat) : Nat :=\n"
            "  if n = 0 then f 0 else countdown (n - 1)\n"
            "termination_by n\n\n"
            "theorem last : f 2 = 2 := rfl\n"
        )
        _index(project, mock_ingestor, source)
        assert _calls(mock_ingestor) == {
            (_qn("Main", "first"), _qn("Main", "f")),
            (_qn("Main", "countdown"), _qn("Main", "f")),
            (_qn("Main", "countdown"), _qn("Main", "countdown")),
            (_qn("Main", "last"), _qn("Main", "f")),
        }


class TestScopes:
    def test_a_name_is_completed_by_the_namespace_it_is_written_in(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        source = (
            "def top := 0\n"
            "namespace A\ndef b := 1\n"
            "namespace C\ndef d := b + top\nend C\n"
            "def e := C.d\nend A\n\n"
            "def outside := A.C.d + A.b\n"
        )
        _index(project, mock_ingestor, source)
        assert _calls(mock_ingestor) == {
            (_qn("Main", "A", "C", "d"), _qn("Main", "A", "b")),
            (_qn("Main", "A", "C", "d"), _qn("Main", "top")),
            (_qn("Main", "A", "e"), _qn("Main", "A", "C", "d")),
            (_qn("Main", "outside"), _qn("Main", "A", "C", "d")),
            (_qn("Main", "outside"), _qn("Main", "A", "b")),
        }

    def test_the_innermost_namespace_wins(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        source = (
            "def x := 0\nnamespace A\ndef x := 1\ndef use := x\n"
            "def root := _root_.x\nend A\n"
        )
        _index(project, mock_ingestor, source)
        assert _calls(mock_ingestor) == {
            (_qn("Main", "A", "use"), _qn("Main", "A", "x")),
            (_qn("Main", "A", "root"), _qn("Main", "x")),
        }

    def test_a_declarations_own_namespace_is_open_inside_it(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        # Inside `Point.double`, `add` is `Point.add`.
        source = (
            "structure Point where\n  x : Nat\n\n"
            "def Point.add (p q : Point) : Point := p\n"
            "def Point.double (p : Point) : Point := add p p\n"
        )
        _index(project, mock_ingestor, source)
        assert _calls(mock_ingestor) == {
            (_qn("Main", "Point", "double"), _qn("Main", "Point", "add"))
        }

    def test_open_brings_names_in(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        source = (
            "namespace A\ndef b := 1\ndef c := 2\nend A\n"
            "namespace B\ndef d := 3\nend B\n\n"
            "def before := 0\n"
            "open A\ndef whole := b + c\n"
            "open B (d) in\ndef listed := d\n"
            "def after := b\n"
        )
        _index(project, mock_ingestor, source)
        assert _calls(mock_ingestor) == {
            (_qn("Main", "whole"), _qn("Main", "A", "b")),
            (_qn("Main", "whole"), _qn("Main", "A", "c")),
            (_qn("Main", "listed"), _qn("Main", "B", "d")),
            (_qn("Main", "after"), _qn("Main", "A", "b")),
        }

    @pytest.mark.parametrize(
        "before",
        [
            "",
            # An empty `where` loses a declaration as written, so the file
            # is read from the command-by-command copy.
            "instance : Foo Bar where\n\n\ninstance : Baz Qux where\n  y := 1\n\n",
        ],
    )
    def test_a_mutual_block_keeps_the_section_open_around_it(
        self, project: Path, mock_ingestor: MagicMock, before: str
    ) -> None:
        source = before + (
            "namespace A\ndef x := 1\nend A\n\n"
            "section\nopen A\n"
            "mutual\n"
            "  def even : Nat → Bool\n    | 0 => true\n    | n + 1 => odd n\n"
            "  def odd : Nat → Bool\n    | 0 => false\n    | n + 1 => even n\n"
            "end\n"
            "def h := x\n"
            "end\n"
        )
        _index(project, mock_ingestor, source)
        assert (_qn("Main", "h"), _qn("Main", "A", "x")) in _calls(mock_ingestor)
        assert (_qn("Main", "even"), _qn("Main", "odd")) in _calls(mock_ingestor)

    @pytest.mark.parametrize(
        ("header", "b_imports_a", "reaches"),
        [
            # In a module file a plain import is the file's own: C, which
            # imports B, does not see A, so `dup` is D's alone.
            ("module\n\n", "import A\n", "D"),
            ("module\n\n", "meta import A\n", "D"),
            # `public import` passes A on, and outside the module system
            # every import is passed on: two `dup`s, so neither is chosen.
            ("module\n\n", "public import A\n", None),
            ("module\n\n", "public meta import A\n", None),
            ("", "import A\n", None),
        ],
    )
    def test_only_what_an_import_passes_on_is_reached_through_it(
        self,
        project: Path,
        mock_ingestor: MagicMock,
        header: str,
        b_imports_a: str,
        reaches: str | None,
    ) -> None:
        _index(
            project,
            mock_ingestor,
            {
                "A.lean": f"{header}def dup := 1\n",
                "D.lean": f"{header}def dup := 2\n",
                "B.lean": f"{header}{b_imports_a}",
                "C.lean": f"{header}import B\nimport D\n\ndef use := dup\n",
            },
        )
        callees = {
            callee
            for caller, callee in _calls(mock_ingestor)
            if caller == _qn("C", "use")
        }
        assert callees == (set() if reaches is None else {_qn(reaches, "dup")})

    def test_a_files_own_imports_are_all_its_own(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        # Negative: a plain import hides A from what imports C, not from C.
        _index(
            project,
            mock_ingestor,
            {
                "A.lean": "module\n\ndef only := 1\n",
                "C.lean": "module\n\nimport A\n\ndef use := only\n",
            },
        )
        (site,) = _sites(mock_ingestor, _qn("C", "use"), _qn("A", "only"))
        assert site["resolution"] == cs.EdgeResolution.EXACT

    def test_a_visible_function_wins_over_an_unimported_one_nearer_in_scope(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        _index(
            project,
            mock_ingestor,
            {
                "Lib.lean": "def f (n : Nat) := n\n",
                "Unused.lean": "namespace A\ndef f (n : Nat) := n\nend A\n",
                "Main.lean": "import Lib\n\nnamespace A\ndef g := f 0\nend A\n",
            },
        )
        callees = {b for a, b in _calls(mock_ingestor) if a == _qn("Main", "A", "g")}
        assert callees == {_qn("Lib", "f")}

    def test_a_restricted_open_inside_a_namespace_names_the_nested_one(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        # Inside `namespace A`, `open B (f)` is `A.B.f` when that is declared.
        source = (
            "namespace A\nnamespace B\ndef f (n : Nat) := n\nend B\n"
            "open B (f)\ndef g := f 0\nend A\n"
        )
        _index(project, mock_ingestor, source)
        assert (_qn("Main", "A", "g"), _qn("Main", "A", "B", "f")) in _calls(
            mock_ingestor
        )

    def test_a_restricted_open_names_what_it_named_where_it_was_written(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        # `open B (f)` is `B.f`; the `open A` after it does not make it `A.B.f`.
        source = (
            "namespace B\ndef f (n : Nat) := n\nend B\n"
            "namespace A\nnamespace B\ndef f (n : Nat) := n\nend B\nend A\n"
            "open B (f)\nopen A\ndef g := f 0\n"
        )
        _index(project, mock_ingestor, source)
        callees = {b for a, b in _calls(mock_ingestor) if a == _qn("Main", "g")}
        assert callees == {_qn("Main", "B", "f")}

    def test_a_restricted_open_is_not_read_again_in_a_nested_namespace(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        # Lean resolves `open B (f)` under `namespace A` to `A.B.f` when the
        # open runs; a use inside `namespace C` with its own `B.f` is still it.
        source = (
            "namespace A\nnamespace B\ndef f : Nat := 1\nend B\n"
            "open B (f)\n"
            "namespace C\nnamespace B\ndef f : Nat := 2\nend B\n"
            "def g : Nat := f\nend C\nend A\n"
        )
        _index(project, mock_ingestor, source)
        callees = {
            b for a, b in _calls(mock_ingestor) if a == _qn("Main", "A", "C", "g")
        }
        assert callees == {_qn("Main", "A", "B", "f")}

    def test_a_whole_open_names_what_it_named_where_it_was_written(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        # `open B` at the root opens the root `B`. Inside `namespace A`, with
        # an `A.B.f` declared too, `f` is still `B.f`: Lean finds `B` when
        # the open runs, not again at each use.
        source = (
            "namespace B\ndef f : Nat := 1\nend B\n"
            "namespace A\nnamespace B\ndef f : Nat := 2\nend B\nend A\n"
            "open B\n"
            "namespace A\ndef g : Nat := f\nend A\n"
        )
        _index(project, mock_ingestor, source)
        callees = {b for a, b in _calls(mock_ingestor) if a == _qn("Main", "A", "g")}
        assert callees == {_qn("Main", "B", "f")}

    def test_a_whole_open_is_not_read_again_in_a_nested_namespace(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        # Negative: `open B` under `namespace A` is `A.B`; a use inside
        # `namespace C`, which has a `B.f` of its own, does not reach it.
        source = (
            "namespace A\nnamespace B\ndef f : Nat := 1\nend B\n"
            "open B\n"
            "namespace C\nnamespace B\ndef f : Nat := 2\nend B\n"
            "def g : Nat := f\nend C\nend A\n"
        )
        _index(project, mock_ingestor, source)
        callees = {
            b for a, b in _calls(mock_ingestor) if a == _qn("Main", "A", "C", "g")
        }
        assert callees == {_qn("Main", "A", "B", "f")}

    def test_a_restricted_open_inside_another_open_in_is_read_through_it(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        # `open A in open B (f) in`: `B` is `A.B` there.
        source = (
            "namespace A\nnamespace B\ndef f (n : Nat) := n\nend B\nend A\n"
            "open A in\nopen B (f) in\ndef g := f 0\n"
        )
        _index(project, mock_ingestor, source)
        assert (_qn("Main", "g"), _qn("Main", "A", "B", "f")) in _calls(mock_ingestor)

    def test_a_namespace_an_earlier_open_brought_in_opens_its_own(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        # `open A B` opens `A.B` through the `A` just opened.
        source = (
            "namespace A\nnamespace B\ndef f (n : Nat) := n\nend B\nend A\n"
            "open A B\ndef g := f 0\n"
        )
        _index(project, mock_ingestor, source)
        assert (_qn("Main", "g"), _qn("Main", "A", "B", "f")) in _calls(mock_ingestor)

    def test_a_root_namespace_opened_by_its_full_name_is_still_found(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        # Negative: the plain case keeps working.
        source = (
            "namespace A\nnamespace B\ndef f (n : Nat) := n\nend B\nend A\n"
            "open A.B (f)\ndef g := f 0\n"
        )
        _index(project, mock_ingestor, source)
        assert (_qn("Main", "g"), _qn("Main", "A", "B", "f")) in _calls(mock_ingestor)

    def test_what_open_does_not_cover_is_not_found(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        source = (
            "namespace A\ndef b := 1\ndef c := 2\nend A\n\n"
            "def unopened := b\n"
            "section\nopen A hiding c\ndef hidden := c\nend\n"
            "def closed := b\n"
            "open A (b) in\ndef one := c\n"
        )
        _index(project, mock_ingestor, source)
        assert _calls(mock_ingestor) == set()

    def test_a_name_in_another_file_is_found_through_its_import(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        _index(
            project,
            mock_ingestor,
            {
                "Lib/Util.lean": "namespace Util\ndef double (n : Nat) := n + n\nend Util\n",
                "Lib/Mid.lean": "import Lib.Util\n",
                "Main.lean": (
                    "import Lib.Mid\nopen Util\n\n"
                    "def a := Util.double 1\ndef b := double 2\n"
                ),
            },
        )
        target = _qn("Lib", "Util", "Util", "double")
        assert _calls(mock_ingestor) == {
            (_qn("Main", "a"), target),
            (_qn("Main", "b"), target),
        }
        # Reached through an import of an import, as Lean reaches it.
        for site in _sites(mock_ingestor, _qn("Main", "a"), target):
            assert site["resolution"] == cs.EdgeResolution.EXACT

    def test_a_name_no_import_reaches_is_a_guess(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        _index(
            project,
            mock_ingestor,
            {
                "Lib/Util.lean": "def double (n : Nat) := n + n\n",
                "Main.lean": "def a := double 1\n",
            },
        )
        (site,) = _sites(mock_ingestor, _qn("Main", "a"), _qn("Lib", "Util", "double"))
        assert site["resolution"] == cs.EdgeResolution.HEURISTIC

    def test_two_files_declaring_the_name_with_no_import_give_no_edge(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        _index(
            project,
            mock_ingestor,
            {
                "One.lean": "def double (n : Nat) := n + n\n",
                "Two.lean": "def double (n : Nat) := 2 * n\n",
                "Main.lean": "def a := double 1\n",
            },
        )
        assert _calls(mock_ingestor) == set()

    def test_the_imported_one_of_two_is_the_one(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        _index(
            project,
            mock_ingestor,
            {
                "One.lean": "def double (n : Nat) := n + n\n",
                "Two.lean": "def double (n : Nat) := 2 * n\n",
                "Main.lean": "import Two\n\ndef a := double 1\n",
            },
        )
        assert _calls(mock_ingestor) == {(_qn("Main", "a"), _qn("Two", "double"))}

    def test_another_files_private_declaration_is_out_of_reach(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        _index(
            project,
            mock_ingestor,
            {
                "Lib.lean": ("private def secret := 1\ndef opened := secret\n"),
                "Main.lean": "import Lib\n\ndef a := secret\n",
            },
        )
        assert _calls(mock_ingestor) == {(_qn("Lib", "opened"), _qn("Lib", "secret"))}


class TestDotNotation:
    POINT = (
        "structure Point where\n  x : Nat\n\n"
        "def Point.add (p q : Point) : Point := p\n"
        "def Point.norm (p : Point) : Nat := p.x\n"
    )

    def test_a_typed_locals_member_is_the_function_in_its_types_namespace(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        source = self.POINT + "\ndef use (p q : Point) : Nat := (p.add q).x + p.norm\n"
        _index(project, mock_ingestor, source)
        caller = _qn("Main", "use")
        assert {callee for who, callee in _calls(mock_ingestor) if who == caller} == {
            _qn("Main", "Point", "add"),
            _qn("Main", "Point", "norm"),
        }
        (site,) = _sites(mock_ingestor, caller, _qn("Main", "Point", "add"))
        # The receiver is the first argument; `q` is the second.
        assert site["arg_count"] == 2
        assert site["resolution"] == cs.EdgeResolution.EXACT

    def test_a_member_is_found_in_what_the_type_extends(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        source = (
            self.POINT
            + "\nstructure Point3 extends Point where\n  z : Nat\n"
            + "\ndef use (p : Point3) : Nat := p.norm\n"
        )
        _index(project, mock_ingestor, source)
        assert (_qn("Main", "use"), _qn("Main", "Point", "norm")) in _calls(
            mock_ingestor
        )

    def test_a_section_variables_member_is_the_function_in_its_types_namespace(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        # `variable (p : Point)` binds `p` in every declaration after it.
        source = (
            self.POINT
            + "\nsection\nvariable (p : Point) {q : Point}\n"
            + "def use : Nat := p.norm\n"
            + "def both : Point := p.add q\nend\n"
        )
        _index(project, mock_ingestor, source)
        calls = _calls(mock_ingestor)
        assert (_qn("Main", "use"), _qn("Main", "Point", "norm")) in calls
        assert (_qn("Main", "both"), _qn("Main", "Point", "add")) in calls

    # A root `Point` and an `N.Point`, each with its own `norm`.
    TWO_POINTS = (
        "structure Point where\n  x : Nat\n\n"
        "def Point.norm (p : Point) : Nat := p.x\n\n"
        "namespace N\nstructure Point where\n  y : Nat\n\n"
        "def Point.norm (p : Point) : Nat := p.y\nend N\n"
    )

    def test_a_section_variables_type_is_read_where_the_variable_is_written(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        # `variable (p : Point)` at the root is the root `Point`; inside
        # `namespace N`, which has a `Point` of its own, `p` keeps it.
        source = (
            self.TWO_POINTS
            + "\nvariable (p : Point)\n"
            + "namespace N\ndef use : Nat := p.norm\nend N\n"
        )
        _index(project, mock_ingestor, source)
        callees = {b for a, b in _calls(mock_ingestor) if a == _qn("Main", "N", "use")}
        assert callees == {_qn("Main", "Point", "norm")}

    def test_a_section_variable_written_in_a_namespace_reads_its_type_there(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        # Negative: written inside `namespace N`, `Point` is `N.Point`, not
        # the root one.
        source = (
            self.TWO_POINTS
            + "\nnamespace N\nvariable (q : Point)\n"
            + "def use : Nat := q.norm\nend N\n"
        )
        _index(project, mock_ingestor, source)
        callees = {b for a, b in _calls(mock_ingestor) if a == _qn("Main", "N", "use")}
        assert callees == {_qn("Main", "N", "Point", "norm")}

    def test_a_section_variable_ends_with_its_section(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        # Negative: after `end`, `p` is no longer the variable, so `p.norm`
        # is a name the project does not declare.
        source = (
            self.POINT
            + "\nsection\nvariable (p : Point)\nend\n"
            + "def after : Nat := p.norm\n"
        )
        _index(project, mock_ingestor, source)
        assert not any(who == _qn("Main", "after") for who, _ in _calls(mock_ingestor))

    def test_a_section_variable_is_not_a_project_name(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        # Negative: the variable `p`, not the declaration `p.norm` beside it.
        source = (
            self.POINT
            + "\ndef p.norm : Nat := 0\n"
            + "\nvariable (p : Point)\ndef use : Nat := p.norm\n"
        )
        _index(project, mock_ingestor, source)
        callees = {b for a, b in _calls(mock_ingestor) if a == _qn("Main", "use")}
        assert callees == {_qn("Main", "Point", "norm")}

    def test_a_parameter_named_as_a_section_variable_is_the_parameter(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        # Negative: a declaration's own `(p : Other)` is nearer than the
        # section's `p`.
        source = (
            self.POINT
            + "\nstructure Other where\n  y : Nat\n"
            + "\ndef Other.norm (o : Other) : Nat := o.y\n"
            + "\nvariable (p : Point)\ndef use (p : Other) : Nat := p.norm\n"
        )
        _index(project, mock_ingestor, source)
        callees = {b for a, b in _calls(mock_ingestor) if a == _qn("Main", "use")}
        assert callees == {_qn("Main", "Other", "norm")}

    def test_an_untyped_section_variables_member_is_not_guessed(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        # Negative: `variable (p)` gives `p` no type to find `norm` in.
        source = self.POINT + "\nvariable (p)\ndef use : Nat := p.norm\n"
        _index(project, mock_ingestor, source)
        assert not any(who == _qn("Main", "use") for who, _ in _calls(mock_ingestor))

    def test_a_field_is_not_a_function(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        source = self.POINT + "\ndef use (p : Point) : Nat := p.x\n"
        _index(project, mock_ingestor, source)
        assert not any(who == _qn("Main", "use") for who, _ in _calls(mock_ingestor))

    def test_an_untyped_locals_member_is_not_guessed(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        source = self.POINT + "\ndef use (p) := p.norm\n"
        _index(project, mock_ingestor, source)
        assert not any(who == _qn("Main", "use") for who, _ in _calls(mock_ingestor))

    def test_a_dotted_argument_is_one_name(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        # The grammar reads `apply' Point.norm p` as `(apply' Point).norm p`.
        source = (
            self.POINT
            + "\ndef apply' (k : Point → Nat) (p : Point) := k p\n"
            + "\ndef use (p : Point) := apply' Point.norm p\n"
        )
        _index(project, mock_ingestor, source)
        caller = _qn("Main", "use")
        assert {callee for who, callee in _calls(mock_ingestor) if who == caller} == {
            _qn("Main", "apply'"),
            _qn("Main", "Point", "norm"),
        }
        (applied,) = _sites(mock_ingestor, caller, _qn("Main", "apply'"))
        assert applied["arg_count"] == 2

    def test_a_projection_of_a_functions_result_uses_the_function(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        source = self.POINT + "\ndef origin : Point := ⟨0⟩\n\ndef use := origin.x\n"
        _index(project, mock_ingestor, source)
        assert (_qn("Main", "use"), _qn("Main", "origin")) in _calls(mock_ingestor)


class TestWhatIsNotAUse:
    def test_a_parameter_shadows_a_declaration(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        source = "def n := 5\ndef k := 6\n\ndef f (n : Nat) {k : Nat} : Nat := n + k\n"
        _index(project, mock_ingestor, source)
        assert _calls(mock_ingestor) == set()

    def test_what_a_let_a_fun_or_a_pattern_binds_is_local(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        source = (
            "def a := 1\ndef b := 2\ndef c := 3\ndef d := 4\ndef e := 5\n\n"
            "def f (xs : List Nat) : Nat :=\n"
            "  let a := 10\n"
            "  let g := fun b => b + a\n"
            "  match xs with\n"
            "  | c :: _ => g c\n"
            "  | [] => 0\n\n"
            "def g : IO Nat := do\n"
            "  let d ← pure 1\n"
            "  for e in [1, 2] do\n"
            "    pure ()\n"
            "  return d\n"
        )
        _index(project, mock_ingestor, source)
        assert _calls(mock_ingestor) == set()

    def test_a_hypothesis_a_tactic_introduces_is_local(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        source = (
            "theorem h : True := trivial\ntheorem hx : True := trivial\n\n"
            "theorem t (p : Prop) : p → p := by\n"
            "  intro h\n"
            "  have hx : p := h\n"
            "  exact hx\n"
        )
        _index(project, mock_ingestor, source)
        assert _calls(mock_ingestor) == set()

    def test_field_names_and_named_arguments_are_not_uses(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        source = (
            "def x := 1\ndef depth := 2\n"
            "structure Point where\n  x : Nat\n\n"
            "def make (depth : Nat := 0) : Point := { x := 3 }\n"
            "def use := make (depth := 4)\n"
        )
        _index(project, mock_ingestor, source)
        assert _calls(mock_ingestor) == {(_qn("Main", "use"), _qn("Main", "make"))}

    def test_attribute_and_tactic_names_are_not_uses(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        source = (
            "def simp := 1\ndef exact := 2\ndef inline := 3\n\n"
            "@[inline] theorem t : True := by\n  simp\n  exact trivial\n"
        )
        _index(project, mock_ingestor, source)
        assert _calls(mock_ingestor) == set()

    def test_a_declarations_own_name_is_not_a_use_of_itself(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        source = "namespace A\ndef b := 1\ntheorem b_eq : b = 1 := rfl\nend A\n"
        _index(project, mock_ingestor, source)
        assert _calls(mock_ingestor) == {
            (_qn("Main", "A", "b_eq"), _qn("Main", "A", "b"))
        }

    @pytest.mark.parametrize(
        "source",
        [
            # `Arbitrary` in its own signature is the class: the instance
            # named `Sum.Arbitrary` does not exist until it is declared.
            "class Arbitrary (α : Type) where\n  arbitrary : Nat\n\n"
            "instance Sum.Arbitrary [Arbitrary α] : Arbitrary (Sum α β) where\n"
            "  arbitrary := 1\n",
            "def Point.size (size : Nat) : Nat := size\n",
            "theorem Nat.le_refl' : ∀ n, Nat.le_refl' n = n := sorry\n",
        ],
    )
    def test_a_declarations_signature_never_uses_the_declaration(
        self, project: Path, mock_ingestor: MagicMock, source: str
    ) -> None:
        _index(project, mock_ingestor, source)
        assert not [edge for edge in _calls(mock_ingestor) if edge[0] == edge[1]]

    def test_its_body_still_can(self, project: Path, mock_ingestor: MagicMock) -> None:
        # Negative: past the signature the name is the declaration itself.
        source = (
            "instance Nat.Arbitrary : Arbitrary Nat where\n"
            "  arbitrary := Nat.Arbitrary.arbitrary\n\n"
            "def Point.size (n : Nat) : Nat := match n with\n"
            "  | 0 => 0\n"
            "  | k + 1 => size k\n"
        )
        _index(project, mock_ingestor, source)
        assert (_qn("Main", "Point.size"), _qn("Main", "Point.size")) in _calls(
            mock_ingestor
        )

    def test_a_constructors_parameters_are_not_uses(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        # The grammar cannot read `(«meta» : Meta)` there, and reads what
        # follows as terms: `run` would be a use of `Cmd.run`. What the
        # default value of a parameter uses is still a use.
        source = (
            "def Cmd.run (c : Nat) := c\n"
            "def Cmd.«meta» (c : Nat) := c\n"
            "def Cmd.optStr (s : String) := s\n\n"
            "open Cmd in\n"
            "inductive Cmd\n"
            "  | init\n"
            "    («meta»     : Meta)\n"
            "    (run        : Parsed → IO UInt32)\n"
            '    (msg : String := optStr "x")\n'
            "  deriving Inhabited\n"
        )
        _index(project, mock_ingestor, source)
        assert _calls(mock_ingestor) == {(_qn("Main"), _qn("Main", "Cmd.optStr"))}

    def test_an_ascription_in_a_body_is_still_a_use(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        # Negative: outside a constructor, `(f : T)` is `f`, said to be a T.
        source = "def run (c : Nat) := c\n\ndef g := (run : Nat → Nat)\n"
        _index(project, mock_ingestor, source)
        assert _calls(mock_ingestor) == {(_qn("Main", "g"), _qn("Main", "run"))}

    def test_a_parameter_after_one_the_grammar_cannot_read_is_no_use(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        # The grammar cannot read `(«meta» : Meta)`, and reads the parameters
        # after it as terms (leanprover/lean4-cli's `Cmd.mk'`).
        source = (
            "namespace Cmd\n"
            "def run (c : Nat) := c\n"
            "def subCmds (c : Nat) := c\n\n"
            "partial def mk'\n"
            "  («meta»     : Meta)\n"
            "  (run        : Parsed → IO UInt32)\n"
            "  (subCmds    : Array Cmd        := #[])\n"
            "  : Cmd :=\n"
            "    init «meta» run subCmds\n"
            "end Cmd\n"
        )
        _index(project, mock_ingestor, source)
        assert not [
            edge
            for edge in _calls(mock_ingestor)
            if edge[0] == _qn("Main", "Cmd", "mk'")
        ]

    @pytest.mark.parametrize("default", ["(f : Nat)", "(f 0 : Nat)"])
    def test_a_name_in_a_parameters_default_is_a_use(
        self, project: Path, mock_ingestor: MagicMock, default: str
    ) -> None:
        # `(f : Nat)` inside a default value is `f`, said to be a Nat, not a
        # parameter: binding it would hide every use of `f` in `g`.
        source = (
            "def f (n : Nat := 0) : Nat := n\n\n"
            f"def g (x : Nat := {default}) : Nat := f + x\n"
        )
        _index(project, mock_ingestor, source)
        sites = _sites(mock_ingestor, _qn("Main", "g"), _qn("Main", "f"))
        assert len(sites) == 2

    def test_an_ascription_in_a_statement_is_still_a_use(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        # Negative: after a declaration's colon, `(f 0 : Nat)` is `f` applied.
        source = "def f (n : Nat) := n\n\ntheorem t : (f 0 : Nat) = 0 := rfl\n"
        _index(project, mock_ingestor, source)
        assert (_qn("Main", "t"), _qn("Main", "f")) in _calls(mock_ingestor)

    _TWO_TYPES = (
        "structure Point where\n  x : Nat\n"
        "structure Other where\n  y : Nat\n\n"
        "def Point.norm (p : Point) := p.x\n"
        "def Other.norm (o : Other) := o.y\n\n"
    )

    def _norms(self, mock_ingestor: MagicMock) -> dict[str, list[int]]:
        return {
            kind: sorted(
                site["line"]
                for site in _sites(
                    mock_ingestor, _qn("Main", "f"), _qn("Main", f"{kind}.norm")
                )
            )
            for kind in ("Point", "Other")
        }

    def test_a_name_bound_again_inside_a_fun_is_the_inner_one_there(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        source = self._TWO_TYPES + (
            "def f (p : Point) (o : Other) : Nat :=\n"
            "  p.norm +\n"
            "  (fun (p : Other) => p.norm) o\n"
        )
        _index(project, mock_ingestor, source)
        assert self._norms(mock_ingestor) == {"Point": [10], "Other": [11]}

    def test_a_let_binds_its_name_in_its_body_alone(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        # `p` in the let's own value is still the parameter.
        source = self._TWO_TYPES + (
            "def f (p : Point) : Nat :=\n  let p : Other := ⟨p.norm⟩\n  p.norm\n"
        )
        _index(project, mock_ingestor, source)
        assert self._norms(mock_ingestor) == {"Point": [10], "Other": [11]}

    def test_a_match_arm_binds_its_pattern_in_its_body(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        source = self._TWO_TYPES + (
            "def f (p : Point) (o : Other) : Nat :=\n"
            "  match o with\n"
            "  | (p : Other) => p.norm\n"
        )
        _index(project, mock_ingestor, source)
        assert self._norms(mock_ingestor) == {"Point": [], "Other": [11]}

    def test_a_name_a_tactic_binds_again_is_of_no_type_after_it(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        # Negative: `intro p` has no written type and no end a tree shows,
        # so from there on `p` is of none; before it, the parameter.
        source = self._TWO_TYPES + (
            "def f (p : Point) : Nat → Nat := by\n"
            "  have h := p.norm\n"
            "  intro p\n"
            "  exact p.norm\n"
        )
        _index(project, mock_ingestor, source)
        assert self._norms(mock_ingestor) == {"Point": [10], "Other": []}

    def test_a_parameter_is_bound_in_the_type_after_it(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        # An `example` declares nothing, and its parameters still reach its
        # type as well as its body.
        source = self._TWO_TYPES + "example (p : Point) : p.norm = p.norm := rfl\n"
        _index(project, mock_ingestor, source)
        sites = _sites(mock_ingestor, _qn("Main"), _qn("Main", "Point.norm"))
        assert len(sites) == 2

    def test_a_tactic_alternatives_names_outlive_its_arm(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        # Negative: `cases o with | mk p => ?_` reads as a match arm, but its
        # `p` is the one the tactics after it see.
        source = self._TWO_TYPES + (
            "theorem f {p : Point} (eq : p.norm = 1) :\n"
            "    p.norm = 1 := by\n"
            "  cases o with cases eq | mk p => ?_\n"
            "  have : (p.norm + 1) = 2 :=\n"
            "    rfl\n"
            "  exact this\n"
        )
        _index(project, mock_ingestor, source)
        assert self._norms(mock_ingestor) == {"Point": [9, 10], "Other": []}

    def test_a_caught_error_is_bound_in_its_handler_alone(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        source = self._TWO_TYPES + (
            "def f (p : Point) : IO Nat := do\n"
            "  try\n"
            "    pure p.norm\n"
            "  catch p =>\n"
            "    pure 0\n"
        )
        _index(project, mock_ingestor, source)
        assert self._norms(mock_ingestor) == {"Point": [11], "Other": []}

    def test_a_do_let_binds_its_name_in_the_rest_of_its_block(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        # `p` in the let's own value is the parameter; after it, the let's.
        # A `let` with a fallback makes the block's lets do-lets, which hold
        # no body: the rest of the block is their scope.
        source = self._TWO_TYPES + (
            "def f (p : Point) (o : Option Nat) : Id Nat := do\n"
            "  let p : Other := ⟨p.norm⟩\n"
            "  let some q := o\n"
            "    | return 0\n"
            "  pure p.norm\n"
        )
        _index(project, mock_ingestor, source)
        assert self._norms(mock_ingestor) == {"Point": [10], "Other": [13]}

    def test_a_do_let_does_not_reach_past_its_block(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        # Negative: the inner `do`'s `p` ends with it.
        source = self._TWO_TYPES + (
            "def f (p : Point) (o : Option Nat) : Id Nat := do\n"
            "  let n ← (do\n"
            "    let p : Other := ⟨1⟩\n"
            "    let some q := o\n"
            "      | return 0\n"
            "    pure p.norm)\n"
            "  let some r := o\n"
            "    | return 0\n"
            "  pure (n + p.norm)\n"
        )
        _index(project, mock_ingestor, source)
        assert self._norms(mock_ingestor) == {"Point": [17], "Other": [14]}

    def test_a_tactic_have_binds_its_name_in_the_tactics_after_it(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        source = self._TWO_TYPES + (
            "theorem f (p : Point) : True := by\n"
            "  have p : Other := ⟨p.norm⟩\n"
            "  have : p.norm = p.norm := rfl\n"
            "  trivial\n"
        )
        _index(project, mock_ingestor, source)
        assert self._norms(mock_ingestor) == {"Point": [10], "Other": [11, 11]}

    def test_a_let_parameter_the_tree_cannot_place_names_no_type(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        # Negative: the grammar reads `if let some (p : Other) := o then` as
        # `let some (p : Other) := o`, whose `p` would be bound in `o` alone;
        # in Lean it is the `then` branch's. Neither use is told apart.
        source = self._TWO_TYPES + (
            "def f (p : Point) (o : Option Other) : Nat :=\n"
            "  if let some (p : Other) := o then p.norm else p.norm\n"
        )
        _index(project, mock_ingestor, source)
        assert self._norms(mock_ingestor) == {"Point": [], "Other": []}

    def test_a_name_bound_only_in_a_fun_is_no_binding_outside_it(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        # Negative: the `p` after the `fun` is not its parameter. It names
        # the project's `p`, which a per-command reading still hides.
        source = self._TWO_TYPES + (
            "def p : Other := ⟨1⟩\n\n"
            "def f (o : Other) : Nat :=\n"
            "  (fun (p : Point) => p.norm) ⟨1⟩ +\n"
            "  p.norm\n"
        )
        _index(project, mock_ingestor, source)
        assert self._norms(mock_ingestor) == {"Point": [12], "Other": []}

    def test_a_name_bound_twice_with_one_type_keeps_it(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        # Negative.
        source = (
            "structure Point where\n  x : Nat\n\n"
            "def Point.norm (p : Point) := p.x\n\n"
            "def f (p : Point) : Nat :=\n"
            "  p.norm + (fun (p : Point) => p.norm) p\n"
        )
        _index(project, mock_ingestor, source)
        assert (_qn("Main", "f"), _qn("Main", "Point.norm")) in _calls(mock_ingestor)

    def test_names_in_comments_strings_and_name_literals_are_not_uses(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        source = (
            "def f := 1\n\n"
            "/-- Uses `f`. -/\n"
            'def g : String := "f f f" -- f\n'
            "def h := `f\n"
        )
        _index(project, mock_ingestor, source)
        assert _calls(mock_ingestor) == set()

    def test_a_name_the_project_does_not_declare_is_no_edge(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        source = "def g (xs : List Nat) := List.map Nat.succ xs |>.length\n"
        _index(project, mock_ingestor, source)
        assert get_relationships(mock_ingestor, cs.RelationshipType.CALLS) == []

    def test_naming_a_type_is_neither_a_call_nor_an_instantiation(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        source = (
            "structure Point where\n  x : Nat\n"
            "inductive Shape where\n  | dot\n"
            "class Area (α : Type) where\n  area : α → Nat\n\n"
            "def f [Area Shape] (p : Point) (s : Shape) : Point := p\n"
        )
        _index(project, mock_ingestor, source)
        assert get_relationships(mock_ingestor, cs.RelationshipType.CALLS) == []
        assert get_relationships(mock_ingestor, cs.RelationshipType.INSTANTIATES) == []

    def test_a_file_with_nothing_to_call_records_nothing(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        _index(project, mock_ingestor, "-- nothing here\n")
        assert get_relationships(mock_ingestor, cs.RelationshipType.CALLS) == []
