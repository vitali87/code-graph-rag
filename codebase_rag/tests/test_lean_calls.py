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
    def test_application_bare_use_and_higher_order_args(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        source = (
            "def f (a b c : Nat) := a\n"
            "def h (n : Nat) := n\n"
            "def apply' (k : Nat → Nat) (n : Nat) := k n\n\n"
            "def g :=\n"
            "  f 1 2 3 + apply' h (h 2)\n"
        )
        _index(project, mock_ingestor, source)
        caller = _qn("Main", "g")
        assert {callee for who, callee in _calls(mock_ingestor) if who == caller} == {
            _qn("Main", "f"),
            _qn("Main", "apply'"),
            _qn("Main", "h"),
        }
        (site,) = _sites(mock_ingestor, caller, _qn("Main", "f"))
        assert (site["line"], site["col"]) == (6, 2)
        assert site["arg_count"] == 3
        assert site["resolution"] == cs.EdgeResolution.EXACT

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
        lemma = _sites(mock_ingestor, caller, _qn("Main", "f_eq"))
        assert [site["line"] for site in lemma] == [6, 7]
        assert [site.get("arg_count") for site in lemma] == [None, 1]

    def test_do_notation_pipelines_lambdas_and_recursion(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        source = (
            "def load (n : Nat) : IO Nat := pure n\n"
            "def show' (n : Nat) : IO Unit := pure ()\n"
            "def twice (n : Nat) := n + n\n"
            "def neg (n : Nat) := n\n"
            "def fib : Nat → Nat\n  | 0 => 0\n  | 1 => 1\n"
            "  | n + 2 => fib n + fib (n + 1)\n\n"
            "def main : IO Unit := do\n"
            "  let n ← load 1\n"
            "  let m := n |> twice\n"
            "  let k := neg <| twice m\n"
            "  let xs := [1, 2].map fun x => twice x\n"
            "  show' (k + xs.length + fib 3)\n"
        )
        _index(project, mock_ingestor, source)
        caller = _qn("Main", "main")
        assert {callee for who, callee in _calls(mock_ingestor) if who == caller} == {
            _qn("Main", name) for name in ("load", "show'", "twice", "neg", "fib")
        }
        assert (_qn("Main", "fib"), _qn("Main", "fib")) in _calls(mock_ingestor)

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
    def test_namespace_and_open_resolution(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        source = (
            "def top := 0\n"
            "namespace A\ndef b := 1\ndef top := 2\n"
            "namespace C\ndef d := b + top + _root_.top\nend C\n"
            "def e := C.d\nend A\n"
            "namespace B\ndef k := 3\nend B\n"
            "open A\nopen B (k) in\ndef use := b + k\n"
            "def after := b\n"
        )
        _index(project, mock_ingestor, source)
        calls = _calls(mock_ingestor)
        assert (_qn("Main", "A", "C", "d"), _qn("Main", "A", "b")) in calls
        assert (_qn("Main", "A", "C", "d"), _qn("Main", "A", "top")) in calls
        assert (_qn("Main", "A", "C", "d"), _qn("Main", "top")) in calls
        assert (_qn("Main", "use"), _qn("Main", "A", "b")) in calls
        assert (_qn("Main", "use"), _qn("Main", "B", "k")) in calls
        assert (_qn("Main", "after"), _qn("Main", "A", "b")) in calls

    def test_cross_file_transitive_imports_and_private_visibility(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        _index(
            project,
            mock_ingestor,
            {
                "Lib/Util.lean": (
                    "namespace Util\n"
                    "private def secret := 1\n"
                    "def double (n : Nat) := n + n + secret\n"
                    "end Util\n"
                ),
                "Lib/Mid.lean": "import Lib.Util\n",
                "Main.lean": (
                    "import Lib.Mid\nopen Util\n\n"
                    "def a := Util.double 1\n"
                    "def b := double 2 + secret\n"
                ),
            },
        )
        target = _qn("Lib", "Util", "Util", "double")
        secret = _qn("Lib", "Util", "Util", "secret")
        assert _calls(mock_ingestor) == {
            (target, secret),
            (_qn("Main", "a"), target),
            (_qn("Main", "b"), target),
        }
        for site in _sites(mock_ingestor, _qn("Main", "a"), target):
            assert site["resolution"] == cs.EdgeResolution.EXACT

    def test_module_import_privacy_controls_transitivity(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        _index(
            project,
            mock_ingestor,
            {
                "A.lean": "module\n\ndef dup := 1\n",
                "D.lean": "module\n\ndef dup := 2\n",
                "B.lean": "module\n\nimport A\n",
                "C.lean": "module\n\nimport B\nimport D\n\ndef use := dup\n",
            },
        )
        callees = {
            callee
            for caller, callee in _calls(mock_ingestor)
            if caller == _qn("C", "use")
        }
        assert callees == {_qn("D", "dup")}


class TestDotNotation:
    def test_typed_receiver_extends_and_section_variable_dot_calls(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        source = (
            "structure Point where\n  x : Nat\n\n"
            "def Point.add (p q : Point) : Point := p\n"
            "def Point.norm (p : Point) : Nat := p.x\n"
            "structure Point3 extends Point where\n  z : Nat\n\n"
            "def use (p q : Point) (r : Point3) : Nat :=\n"
            "  (p.add q).x + p.norm + r.norm\n\n"
            "section\nvariable (v : Point)\ndef useVar : Nat := v.norm\nend\n"
            "def untyped (u) := u.norm\n"
        )
        _index(project, mock_ingestor, source)
        calls = _calls(mock_ingestor)
        assert (_qn("Main", "use"), _qn("Main", "Point", "add")) in calls
        assert (_qn("Main", "use"), _qn("Main", "Point", "norm")) in calls
        assert (_qn("Main", "useVar"), _qn("Main", "Point", "norm")) in calls
        assert not any(who == _qn("Main", "untyped") for who, _ in calls)
        (site,) = _sites(mock_ingestor, _qn("Main", "use"), _qn("Main", "Point", "add"))
        assert site["arg_count"] == 2
        assert site["resolution"] == cs.EdgeResolution.EXACT


class TestWhatIsNotAUse:
    def test_locals_patterns_comments_and_strings_are_not_uses(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        source = (
            "def n := 5\ndef k := 6\ndef x := 7\n\n"
            "def f (n : Nat) {k : Nat} : Nat :=\n"
            "  let x := n + k\n"
            "  let g := fun n => n + x\n"
            '  -- n k x\n  let s := "n k x"\n'
            "  g x\n"
        )
        _index(project, mock_ingestor, source)
        assert _calls(mock_ingestor) == set()
