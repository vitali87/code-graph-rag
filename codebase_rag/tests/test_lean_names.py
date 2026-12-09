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
    # The namespaces opened whole, as written.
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
        # A keyword token has its keyword as its type, so `structure` is both
        # the declaration and the word that opens it; only the first is named.
        if node.is_named and node.type in DECLARATIONS:
            found.append(node)
        stack.extend(reversed(node.children))
    return found


def _names(parser: Parser, source: str) -> list[str | None]:
    root = parser.parse(source.encode()).root_node
    return [lean_utils.lean_declaration_name(node) for node in _declarations(root)]


class TestDeclarationNames:
    def test_a_plain_definition_is_its_name(self, parser: Parser) -> None:
        assert _names(parser, "def add (a b : Nat) : Nat := a + b\n") == ["add"]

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
        ]

    def test_a_dotted_name_is_kept_whole(self, parser: Parser) -> None:
        assert _names(parser, "def Point.add (p q : Point) : Point := p\n") == [
            "Point.add"
        ]

    def test_a_namespace_prefixes_what_it_holds(self, parser: Parser) -> None:
        source = (
            "def before := 0\n"
            "namespace Geometry.Plane\n"
            "def Point.add := 1\n"
            "structure Point where\n  x : Nat\n"
            "end Geometry.Plane\n"
            "def after := 2\n"
        )
        assert _names(parser, source) == [
            "before",
            "Geometry.Plane.Point.add",
            "Geometry.Plane.Point",
            "after",
        ]

    def test_namespaces_nest(self, parser: Parser) -> None:
        source = (
            "namespace A\n"
            "def one := 1\n"
            "namespace B\n"
            "def two := 2\n"
            "end B\n"
            "def three := 3\n"
            "end A\n"
            "def four := 4\n"
        )
        assert _names(parser, source) == ["A.one", "A.B.two", "A.three", "four"]

    def test_a_section_names_nothing(self, parser: Parser) -> None:
        source = (
            "namespace A\n"
            "section Helpers\n"
            "def one := 1\n"
            "end Helpers\n"
            "section\n"
            "def two := 2\n"
            "end\n"
            "def three := 3\n"
            "end A\n"
        )
        assert _names(parser, source) == ["A.one", "A.two", "A.three"]

    def test_root_is_absolute_inside_a_namespace(self, parser: Parser) -> None:
        source = "namespace A\ndef _root_.B.c := 1\ndef d := 2\nend A\n"
        assert _names(parser, source) == ["B.c", "A.d"]

    def test_a_name_keeps_the_characters_the_grammar_cannot_lex(
        self, parser: Parser
    ) -> None:
        # The grammar's identifier has no subscripts, so it reads `beq_nil`
        # and an error. The declaration is `beq_nil₂`, and a different one
        # from `beq_nil₁`.
        source = (
            "theorem beq_nil₁ : True := trivial\n"
            "theorem beq_nil₂ : True := trivial\n"
            "def h₁foo.bar₂ := 1\n"
            "def 𝒜x := 1\n"
        )
        assert _names(parser, source) == [
            "beq_nil₁",
            "beq_nil₂",
            "h₁foo.bar₂",
            "𝒜x",
        ]

    def test_an_escaped_name_keeps_its_guillemets(self, parser: Parser) -> None:
        assert _names(parser, "def «my def».x := 1\n") == ["«my def».x"]

    def test_attributes_and_modifiers_are_no_part_of_the_name(
        self, parser: Parser
    ) -> None:
        source = (
            "namespace N\n"
            "@[simp] private theorem t : True := trivial\n"
            "protected noncomputable def d := 1\n"
            "end N\n"
        )
        assert _names(parser, source) == ["N.t", "N.d"]


class TestInstanceNames:
    def test_a_named_instance_is_its_name(self, parser: Parser) -> None:
        source = 'instance instShow : ToString Point := ⟨fun _ => "p"⟩\n'
        assert _names(parser, source) == ["instShow"]

    @pytest.mark.parametrize(
        ("header", "name"),
        [
            ("instance : Add Point", "instAddPoint"),
            ("instance : ToString (Option α)", "instToStringOption"),
            ("instance [Monad m] : Foo (StateT σ m)", "instFooStateT"),
            ("instance : Inhabited Geometry.Point", "instInhabitedPoint"),
            ("instance : Coe Nat Int", "instCoeNatInt"),
        ],
    )
    def test_an_anonymous_instance_is_named_after_its_type(
        self, parser: Parser, header: str, name: str
    ) -> None:
        assert _names(parser, f"{header} where\n  x := 1\n") == [name]

    def test_an_anonymous_instance_stands_in_its_namespace(
        self, parser: Parser
    ) -> None:
        source = "namespace Geo\ninstance : Add Point where\n  add := f\nend Geo\n"
        assert _names(parser, source) == ["Geo.instAddPoint"]


class TestDottedNames:
    """A dotted name is one name wherever the grammar puts its dot."""

    def _names_in(self, parser: Parser, source: str) -> list[str]:
        root = parser.parse(source.encode()).root_node
        return [name for _, name in lean_utils.lean_names_in(root)]

    def test_a_dotted_argument_is_one_name(self, parser: Parser) -> None:
        # The grammar reads `f A.b` as `(f A).b`; Lean reads `f (A.b)`.
        assert self._names_in(parser, "def d := f A.b c\n") == ["d", "f", "A.b", "c"]

    def test_a_member_of_an_expression_is_no_name(self, parser: Parser) -> None:
        # `(f x).y` and `.inl` name a member of something that is not a name.
        assert self._names_in(parser, "def d := (f x).y\n") == ["d", "f", "x"]
        assert self._names_in(parser, "def d : A := .inl x\n") == ["d", "A", "x"]

    def test_names_come_in_source_order_with_their_place(self, parser: Parser) -> None:
        source = "def q := g (h₁ x) Nat.succ"
        root = parser.parse(source.encode()).root_node
        found = lean_utils.lean_names_in(root)
        assert [name for _, name in found] == ["q", "g", "h₁", "x", "Nat.succ"]
        encoded = source.encode()
        assert [start for start, _ in found] == [
            encoded.index(name.encode()) for _, name in found
        ]

    def test_a_string_or_a_comment_holds_no_name(self, parser: Parser) -> None:
        source = 'def d := "f x" -- g y\n/- h z -/\n'
        assert self._names_in(parser, source) == ["d"]

    def test_a_tree_without_names_gives_none(self, parser: Parser) -> None:
        assert self._names_in(parser, "") == []
        assert self._names_in(parser, "-- only a comment\n") == []


class TestWhatHasNoName:
    def test_an_example_declares_nothing(self, parser: Parser) -> None:
        root = parser.parse(b"example : 1 + 1 = 2 := rfl\n").root_node
        assert _declarations(root) == []
        assert lean_utils.lean_declaration_name(root.named_children[0]) is None

    def test_a_node_that_is_no_declaration_has_no_name(self, parser: Parser) -> None:
        root = parser.parse(b"namespace A\nopen B\nend A\n").root_node
        assert lean_utils.lean_declaration_name(root) is None
        for child in root.named_children:
            assert lean_utils.lean_declaration_name(child) is None

    def test_a_declaration_cut_off_before_its_name_has_none(
        self, parser: Parser
    ) -> None:
        root = parser.parse(b"def\n").root_node
        assert all(
            lean_utils.lean_declaration_name(node) is None
            for node in _declarations(root)
        )

    def test_an_instance_with_no_type_has_no_name(self, parser: Parser) -> None:
        root = parser.parse(b"instance := 1\n").root_node
        assert [
            lean_utils.lean_declaration_name(node) for node in _declarations(root)
        ] == [None] * len(_declarations(root))


class TestImportVisibility:
    @pytest.mark.parametrize(
        ("source", "private"),
        [
            (b"module\n\nimport A\n", True),
            (b"module\n\nmeta import A\n", True),
            (b"module\n\nimport all A\n", True),
            (b"module\n\npublic import A\n", False),
            (b"module\n\npublic meta import A\n", False),
            # Outside the module system every import is passed on.
            (b"import A\n", False),
            (b"-- module\nimport A\n", False),
            (b"/- module -/\nimport A\n", False),
        ],
    )
    def test_only_a_module_files_plain_import_is_its_own(
        self, parser: Parser, source: bytes, private: bool
    ) -> None:
        root = parser.parse(source).root_node
        (statement,) = [
            node for node in root.named_children if node.type == cs.TS_LEAN_IMPORT
        ]
        assert lean_utils.lean_import_is_private(statement) is private


class TestScopeEnds:
    """`end` closes what it names, and nothing else."""

    def test_an_end_that_names_nothing_open_closes_nothing(
        self, parser: Parser
    ) -> None:
        source = "namespace A\nend Wrong\ndef d := 1\nend A\ndef e := 2\n"
        assert _names(parser, source) == ["A.d", "e"]

    def test_a_bare_end_does_not_close_a_namespace(self, parser: Parser) -> None:
        # A bare `end` closes an anonymous section (or a `mutual` block the
        # grammar does not know); a namespace is closed by name.
        source = "namespace A\nend\ndef d := 1\nend A\ndef e := 2\n"
        assert _names(parser, source) == ["A.d", "e"]

    def test_an_end_with_nothing_open_is_ignored(self, parser: Parser) -> None:
        assert _names(parser, "end A\nend\ndef d := 1\n") == ["d"]

    def test_ending_an_outer_namespace_closes_the_inner_ones(
        self, parser: Parser
    ) -> None:
        source = "namespace A\nnamespace B\ndef d := 1\nend A\ndef e := 2\n"
        assert _names(parser, source) == ["A.B.d", "e"]

    def test_a_namespace_left_open_runs_to_the_end_of_the_file(
        self, parser: Parser
    ) -> None:
        assert _names(parser, "namespace A\ndef d := 1\ndef e := 2\n") == [
            "A.d",
            "A.e",
        ]

    def test_a_dotted_end_closes_the_namespaces_it_names(self, parser: Parser) -> None:
        source = "namespace A\nnamespace B\ndef d := 1\nend A.B\ndef after := 2\n"
        assert _names(parser, source) == ["A.B.d", "after"]

    def test_ending_the_last_part_of_a_dotted_namespace_leaves_the_rest_open(
        self, parser: Parser
    ) -> None:
        # `namespace A.B` opens `A`, then `B` in it.
        source = "namespace A.B\ndef d := 1\nend B\ndef e := 2\nend A\ndef f := 3\n"
        assert _names(parser, source) == ["A.B.d", "A.e", "f"]

    def test_a_dotted_namespace_is_closed_by_its_whole_name(
        self, parser: Parser
    ) -> None:
        # Negative: the common case keeps working.
        source = "namespace A.B\ndef d := 1\nend A.B\ndef e := 2\n"
        assert _names(parser, source) == ["A.B.d", "e"]

    def test_an_end_naming_no_suffix_of_the_open_scopes_closes_by_its_name(
        self, parser: Parser
    ) -> None:
        # Negative: `end B` with `A` innermost does not close `A`.
        source = "namespace B\nnamespace A\ndef d := 1\nend B\ndef e := 2\n"
        assert _names(parser, source) == ["B.A.d", "e"]

    def test_scopes_are_read_per_tree(self, parser: Parser) -> None:
        # Two files of the same shape and length: the second is not answered
        # from the first.
        first = "namespace A\ndef d := 1\nend A\n"
        second = "namespace B\ndef d := 1\nend B\n"
        assert _names(parser, first) == ["A.d"]
        assert _names(parser, second) == ["B.d"]
        assert _names(parser, first) == ["A.d"]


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
        source = "def first := 1\nopen Foo Bar.Baz\ndef second := 2\n"
        assert _written(self._scope(parser, source, "first")) == ()
        assert _written(self._scope(parser, source, "second")) == ("Foo", "Bar.Baz")

    def test_an_open_ends_with_the_scope_it_was_made_in(self, parser: Parser) -> None:
        source = (
            "section\nopen Foo\ndef inside := 1\nend\n"
            "namespace N\nopen Bar\ndef within := 2\nend N\n"
            "def outside := 3\n"
        )
        assert _written(self._scope(parser, source, "inside")) == ("Foo",)
        assert _written(self._scope(parser, source, "within")) == ("Bar",)
        assert self._scope(parser, source, "within").namespace == ("N",)
        assert _written(self._scope(parser, source, "outside")) == ()
        assert self._scope(parser, source, "outside").namespace == ()

    MUTUAL_IN_SECTION = (
        "section\nopen A\n"
        "mutual\n"
        "  def even : Nat → Bool\n    | 0 => true\n    | n + 1 => odd n\n"
        "  def odd : Nat → Bool\n    | 0 => false\n    | n + 1 => even n\n"
        "end\n"
        "def after_mutual := 1\n"
        "end\n"
        "def outside := 2\n"
    )

    def test_the_end_of_a_mutual_block_closes_only_the_block(
        self, parser: Parser
    ) -> None:
        # The grammar knows no `mutual`: the `end` that closes one must not
        # close the section around it, nor take its `open` away.
        source = self.MUTUAL_IN_SECTION
        assert _written(self._scope(parser, source, "after_mutual")) == ("A",)
        assert _written(self._scope(parser, source, "outside")) == ()

    def test_mutual_is_no_namespace_an_open_brings_in(self, parser: Parser) -> None:
        # `open A` on the line above `mutual` reads, to the grammar, as
        # `open A mutual`.
        source = self.MUTUAL_IN_SECTION
        assert _written(self._scope(parser, source, "even")) == ("A",)

    @pytest.mark.parametrize(
        "source",
        [
            # In a namespace: the namespace stays open after the block.
            "namespace N\nmutual\n  def f := 1\nend\ndef g := 2\nend N\n",
            # Indented, inside an indented namespace.
            "namespace N\n  mutual\n    def f := 1\n  end\n  def g := 2\nend N\n",
        ],
    )
    def test_a_mutual_block_in_a_namespace_leaves_it_open(
        self, parser: Parser, source: str
    ) -> None:
        assert self._scope(parser, source, "def g").namespace == ("N",)

    def test_a_mutual_line_with_a_comment_after_it_opens_a_block(
        self, parser: Parser
    ) -> None:
        source = self.MUTUAL_IN_SECTION.replace("mutual\n", "mutual -- even and odd\n")
        assert _written(self._scope(parser, source, "after_mutual")) == ("A",)
        assert _written(self._scope(parser, source, "outside")) == ()

    def test_a_mutual_line_a_macro_quotes_opens_no_block(self, parser: Parser) -> None:
        # Negative: what a syntax quotation holds is the macro's text.
        source = "section\nopen A\ndef emit := `(\nmutual\n)\nend\ndef after := 1\n"
        assert _written(self._scope(parser, source, "def after")) == ()

    @pytest.mark.parametrize(
        "source",
        [
            "section\nopen X\n-- mutual\ndef f := 1\nend\ndef g := 2\n",
            'section\nopen X\ndef s := "\nmutual\n"\nend\ndef g := 2\n',
            "section\nopen X\ndef mutual' := 1\nend\ndef g := 2\n",
        ],
    )
    def test_mutual_in_a_comment_a_string_or_a_name_opens_no_block(
        self, parser: Parser, source: str
    ) -> None:
        # Negative: the section's own `end` still closes it, open and all.
        assert _written(self._scope(parser, source, "def g")) == ()

    def test_open_in_covers_the_one_command_it_wraps(self, parser: Parser) -> None:
        source = "open Foo in\ndef covered := 1\ndef bare := 2\n"
        assert _written(self._scope(parser, source, "covered")) == ("Foo",)
        assert _written(self._scope(parser, source, "bare")) == ()

    def test_open_only_names_what_it_lists(self, parser: Parser) -> None:
        source = "open Foo (a b)\nopen Bar hiding c\ndef here := 1\n"
        scope = self._scope(parser, source, "here")
        # `open Foo (a b)` brings in `a` and `b` alone; `hiding` everything
        # but what it lists.
        assert _written(scope) == ("Bar",)
        assert {name: alias.target for name, alias in scope.opened_names.items()} == {
            "a": "Foo.a",
            "b": "Foo.b",
        }
        assert scope.hidden == {"Bar": frozenset({"c"})}


class TestCandidates:
    """The full names a written name is tried as, from `lean_candidates`."""

    @staticmethod
    def _scope(
        opened: tuple[str, ...] = (),
        namespace: tuple[str, ...] = (),
        opened_names: dict[str, lean_utils.LeanAlias] | None = None,
    ) -> lean_utils.LeanScope:
        # Each open as if written here, after the ones before it.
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
        # Negative: an open does not reach through one opened after it.
        assert "C.B.Point" not in found
        assert "B.A.Point" not in found

    def test_a_restricted_open_is_read_where_it_was_written(self) -> None:
        # `open A` then `open B (Point)`: `B` may be `A.B` there.
        written_in = self._scope(("A",))
        alias = lean_utils.LeanAlias("B.Point", written_in)
        found = lean_candidates("Point", self._scope(opened_names={"Point": alias}))
        assert "A.B.Point" in found
        assert "B.Point" in found

    def test_what_is_open_at_the_use_does_not_redirect_a_restricted_open(
        self,
    ) -> None:
        # Negative: `open B (Point)` written at the root, used after `open A`
        # inside `namespace N`, is never `A.B.Point` or `N.B.Point`.
        alias = lean_utils.LeanAlias("B.Point", self._scope())
        scope = self._scope(("A",), namespace=("N",), opened_names={"Point": alias})
        found = lean_candidates("Point", scope)
        assert "B.Point" in found
        assert "A.B.Point" not in found
        assert "N.B.Point" not in found

    def test_the_open_scopes_record_each_restricted_open_where_written(
        self, parser: Parser
    ) -> None:
        source = "namespace A\nopen B (f)\nnamespace C\nopen D\ndef here := 1\n"
        root = parser.parse(source.encode()).root_node
        node = next(n for n in _declarations(root))
        alias = lean_utils.lean_scope_at(node).opened_names["f"]
        assert alias.target == "B.f"
        assert alias.scope.namespace == ("A",)
        # Negative: what came after the open is not in its scope.
        assert _written(alias.scope) == ()

    def test_the_open_scopes_record_each_whole_open_where_written(
        self, parser: Parser
    ) -> None:
        source = "open B\nnamespace A\nopen C\ndef here := 1\n"
        root = parser.parse(source.encode()).root_node
        node = next(n for n in _declarations(root))
        root_open, inner_open = lean_utils.lean_scope_at(node).opened
        # `B`, opened at the root, is the root `B` alone.
        assert root_open.forms == ("B",)
        # Negative: the namespace written after it does not make it `A.B`.
        assert "A.B" not in root_open.forms
        # `C`, opened inside `A`, is `A.C`, or `B.C` through the earlier open.
        assert inner_open.forms == ("A.C", "B.C", "C")

    def test_what_is_open_at_the_use_does_not_redirect_a_whole_open(self) -> None:
        # Negative: `open B` written at the root, used inside `namespace N`,
        # is never `N.B`.
        written = lean_utils.LeanScope((), (), {}, {})
        opened = lean_utils.lean_open("B", written)
        scope = lean_utils.LeanScope(("N",), (opened,), {}, {})
        found = lean_candidates("f", scope)
        assert "B.f" in found
        assert "N.B.f" not in found

    def test_a_long_run_of_opens_is_tried_a_bounded_number_of_ways(self) -> None:
        opened = tuple(f"N{index}" for index in range(30))
        found = lean_candidates("f", self._scope(opened, namespace=("Top",)))
        assert len(found) <= 2 + len(opened) * cs.LEAN_OPEN_FORMS_LIMIT
        # Every open is still tried as written, and under the namespace.
        for name in opened:
            assert f"{name}.f" in found
            assert f"Top.{name}.f" in found

    def test_a_root_name_is_only_itself(self) -> None:
        # Negative: `_root_.f` is never completed by what is open.
        found = lean_candidates("_root_.f", self._scope(("A",), namespace=("N",)))
        assert found == ["f"]
