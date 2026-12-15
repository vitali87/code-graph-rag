"""The names Lean declarations are given, and the scopes they stand in.

A Lean file is one flat run of commands: `namespace` and `end` are siblings
of the declarations between them, so a declaration's full name is its own
dotted name under whatever namespaces are open where it stands. These hold
that reading, on trees parsed with the grammar the crate compiles in.
"""

from __future__ import annotations

import pytest
from tree_sitter import Node, Parser

from codebase_rag import constants as cs
from codebase_rag.crate_grammars import crate_language
from codebase_rag.parsers.lean import utils as lean_utils
from codebase_rag.parsers.lean.names import lean_candidates

DECLARATIONS = frozenset(
    {*cs.LEAN_FUNCTION_DEFINITION_TYPES, *cs.LEAN_TYPE_DEFINITION_TYPES}
)


def _written(scope: lean_utils.LeanScope) -> tuple[str, ...]:
    return tuple(opened.name for opened in scope.opened)


@pytest.fixture(scope="module")
def parser() -> Parser:
    language = crate_language(cs.SupportedLanguage.LEAN)
    assert language is not None, "cgr_graph_rs compiles no Lean; rebuild the crate"
    return Parser(language)


def _declarations(root: Node) -> list[Node]:
    found: list[Node] = []
    stack = [root]
    while stack:
        node = stack.pop()
        if node.is_named and node.type in DECLARATIONS:
            found.append(node)
        stack.extend(reversed(node.children))
    return found


def _names(parser: Parser, source: str) -> list[str | None]:
    root = parser.parse(source.encode()).root_node
    return [lean_utils.lean_declaration_name(node) for node in _declarations(root)]


class TestDeclarationNames:
    def test_every_declaration_keyword_names_what_it_declares(
        self, parser: Parser
    ) -> None:
        source = (
            "def d := 1\n"
            "theorem t : True := trivial\n"
            "lemma l : True := trivial\n"
            "abbrev a := Nat\n"
            "opaque o : Nat\n"
            "axiom x : True\n"
            "structure S where\n  f : Nat\n"
            "class C (α : Type) where\n  m : α\n"
            "inductive I where\n  | mk\n"
            "class inductive CI where\n  | mk\n"
            "def Point.add (p q : Point) : Point := p\n"
            "def «my def».x := 1\n"
            "theorem beq_nil₁ : True := trivial\n"
            "def h₁foo.bar₂ := 1\n"
        )
        assert _names(parser, source) == [
            "d",
            "t",
            "l",
            "a",
            "o",
            "x",
            "S",
            "C",
            "I",
            "CI",
            "Point.add",
            "«my def».x",
            "beq_nil₁",
            "h₁foo.bar₂",
        ]

    def test_a_namespace_prefixes_what_it_holds(self, parser: Parser) -> None:
        source = (
            "def before := 0\n"
            "namespace Geometry.Plane\n"
            "section Helpers\n"
            "@[simp] private theorem t : True := trivial\n"
            "def Point.add := 1\n"
            "def _root_.B.c := 1\n"
            "end Helpers\n"
            "structure Point where\n  x : Nat\n"
            "end Geometry.Plane\n"
            "def after := 2\n"
        )
        assert _names(parser, source) == [
            "before",
            "Geometry.Plane.t",
            "Geometry.Plane.Point.add",
            "B.c",
            "Geometry.Plane.Point",
            "after",
        ]
        # Non-declarations and examples have no name.
        root = parser.parse(
            b"example : 1 + 1 = 2 := rfl\nnamespace A\nend A\n"
        ).root_node
        assert _declarations(root) == []
        assert all(
            lean_utils.lean_declaration_name(c) is None for c in root.named_children
        )


class TestInstanceNames:
    def test_an_anonymous_instance_is_named_after_its_type(
        self, parser: Parser
    ) -> None:
        assert _names(
            parser, 'instance instShow : ToString Point := ⟨fun _ => "p"⟩\n'
        ) == ["instShow"]
        for header, name in (
            ("instance : Add Point", "instAddPoint"),
            ("instance : ToString (Option α)", "instToStringOption"),
            ("instance [Monad m] : Foo (StateT σ m)", "instFooStateT"),
            ("instance : Inhabited Geometry.Point", "instInhabitedPoint"),
            ("instance : Coe Nat Int", "instCoeNatInt"),
        ):
            assert _names(parser, f"{header} where\n  x := 1\n") == [name]
        assert _names(
            parser, "namespace Geo\ninstance : Add Point where\n  add := f\nend Geo\n"
        ) == ["Geo.instAddPoint"]


class TestDottedNames:
    def test_a_dotted_argument_is_one_name(self, parser: Parser) -> None:
        root = parser.parse(b"def d := f A.b c\n").root_node
        assert [name for _, name in lean_utils.lean_names_in(root)] == [
            "d",
            "f",
            "A.b",
            "c",
        ]
        for source, expected in (
            ("def d := (f x).y\n", ["d", "f", "x"]),
            ("def d : A := .inl x\n", ["d", "A", "x"]),
            ('def d := "f x" -- g y\n/- h z -/\n', ["d"]),
            ("", []),
        ):
            r = parser.parse(source.encode()).root_node
            assert [name for _, name in lean_utils.lean_names_in(r)] == expected


class TestImportVisibility:
    def test_only_a_module_files_plain_import_is_its_own(self, parser: Parser) -> None:
        cases = (
            (b"module\n\nimport A\n", True),
            (b"module\n\nmeta import A\n", True),
            (b"module\n\nimport all A\n", True),
            (b"module\n\npublic import A\n", False),
            (b"module\n\npublic meta import A\n", False),
            (b"import A\n", False),
            (b"-- module\nimport A\n", False),
            (b"/- module -/\nimport A\n", False),
        )
        for source, private in cases:
            root = parser.parse(source).root_node
            (statement,) = [
                node for node in root.named_children if node.type == cs.TS_LEAN_IMPORT
            ]
            assert lean_utils.lean_import_is_private(statement) is private


class TestScopeEnds:
    def test_ending_an_outer_namespace_closes_the_inner_ones(
        self, parser: Parser
    ) -> None:
        assert _names(
            parser, "namespace A\nnamespace B\ndef d := 1\nend A\ndef e := 2\n"
        ) == ["A.B.d", "e"]
        assert _names(
            parser, "namespace A.B\ndef d := 1\nend B\ndef e := 2\nend A\ndef f := 3\n"
        ) == ["A.B.d", "A.e", "f"]
        assert _names(
            parser, "namespace A\nend Wrong\nend\ndef d := 1\nend A\ndef e := 2\n"
        ) == ["A.d", "e"]
        # Per-tree scope cache does not bleed across same-shape trees.
        assert _names(parser, "namespace A\ndef d := 1\nend A\n") == ["A.d"]
        assert _names(parser, "namespace B\ndef d := 1\nend B\n") == ["B.d"]


class TestOpenNamespaces:
    def _scope(self, parser: Parser, source: str, marker: str) -> lean_utils.LeanScope:
        encoded = source.encode()
        root = parser.parse(encoded).root_node
        node = root.descendant_for_byte_range(
            encoded.index(marker.encode()), encoded.index(marker.encode()) + 1
        )
        assert node is not None
        return lean_utils.lean_scope_at(node)

    def test_open_brings_namespaces_into_scope_from_there_on(
        self, parser: Parser
    ) -> None:
        source = (
            "section\nopen Foo Bar.Baz\n"
            "mutual\n  def even := 1\n  def odd := 2\nend\n"
            "def inside := 1\nend\n"
            "open Quux in\ndef wrapped := 2\n"
            "open Alpha (a b)\nopen Beta hiding c\ndef here := 3\n"
        )
        assert _written(self._scope(parser, source, "even")) == ("Foo", "Bar.Baz")
        assert _written(self._scope(parser, source, "inside")) == ("Foo", "Bar.Baz")
        assert _written(self._scope(parser, source, "wrapped")) == ("Quux",)
        here = self._scope(parser, source, "here")
        assert _written(here) == ("Beta",)
        assert {k: v.target for k, v in here.opened_names.items()} == {
            "a": "Alpha.a",
            "b": "Alpha.b",
        }
        assert here.hidden == {"Beta": frozenset({"c"})}


class TestCandidates:
    @staticmethod
    def _scope(
        opened: tuple[str, ...] = (),
        namespace: tuple[str, ...] = (),
        opened_names: dict[str, lean_utils.LeanAlias] | None = None,
    ) -> lean_utils.LeanScope:
        scope = lean_utils.LeanScope(namespace, (), opened_names or {}, {})
        for name in opened:
            scope = scope._replace(
                opened=(*scope.opened, lean_utils.lean_open(name, scope))
            )
        return scope

    def test_each_open_reaches_through_the_ones_before_it(self) -> None:
        found = lean_candidates("Point", self._scope(("A", "B", "C")))
        assert "A.B.C.Point" in found
        assert "A.B.Point" in found
        assert "C.B.Point" not in found

        # Lexical capture: open written at root is not redirected by inner namespace.
        written = lean_utils.LeanScope((), (), {}, {})
        opened = lean_utils.lean_open("B", written)
        scope = lean_utils.LeanScope(("N",), (opened,), {}, {})
        assert "B.f" in lean_candidates("f", scope)
        assert "N.B.f" not in lean_candidates("f", scope)

        # `_root_` bypasses open scopes; long open runs stay bounded.
        assert lean_candidates("_root_.f", self._scope(("A",), namespace=("N",))) == [
            "f"
        ]
        many = tuple(f"N{i}" for i in range(30))
        bounded = lean_candidates("f", self._scope(many, namespace=("Top",)))
        assert len(bounded) <= 2 + len(many) * cs.LEAN_OPEN_FORMS_LIMIT
