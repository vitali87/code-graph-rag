"""A Lean file is parsed so that one command the grammar cannot read costs
only that command (issue #3838).

Lean's syntax is extensible and tree-sitter-lean4 0.3.0 reads a subset of
it. After an error the grammar's layout scanner stops closing blocks, so the
declaration that failed runs on over the declarations after it: they are in
the tree as arguments of the first, and in no graph. `recover_lean` parses
each top-level command on its own, keeps the nearest form of it that stands
alone, and parses the file again from a copy of the same length and lines.
"""

from __future__ import annotations

import pytest
from tree_sitter import Node, Parser

from codebase_rag import constants as cs
from codebase_rag.crate_grammars import crate_language
from codebase_rag.parsers.cpp.preproc_recovery import parse_with_preproc_recovery
from codebase_rag.parsers.lean import recovery
from codebase_rag.parsers.lean import utils as lean_utils
from codebase_rag.parsers.lean.recovery import (
    code_mask,
    commands,
    lost_lean_declarations,
    parse_lean,
    recover_lean,
)

DECLARATIONS = frozenset(
    {*cs.LEAN_FUNCTION_DEFINITION_TYPES, *cs.LEAN_TYPE_DEFINITION_TYPES}
)

# An `instance ... where` with nothing under it: the grammar wants a field,
# takes the next command's `instance` for one, and the two become one.
EMPTY_WHERE = (
    "instance : Foo Bar where\n"
    "\n"
    "\n"
    "instance : Baz Qux where\n"
    "  x := 1\n"
    "\n"
    "def after := 1\n"
)
# `grind =` is an attribute argument the grammar has no rule for.
ODD_ATTRIBUTE = (
    "@[simp, grind =] theorem first : True := trivial\n"
    "\n"
    "theorem second : True := trivial\n"
)
TERMINATION = (
    "def countdown (n : Nat) : Nat :=\n"
    "  if n = 0 then 0 else countdown (n - 1)\n"
    "termination_by n\n"
    "decreasing_by omega\n"
    "\n"
    "def after := 1\n"
)
MUTUAL = (
    "mutual\n"
    "  def even : Nat → Bool\n"
    "    | 0 => true\n"
    "    | n + 1 => odd n\n"
    "  def odd : Nat → Bool\n"
    "    | 0 => false\n"
    "    | n + 1 => even n\n"
    "end\n"
    "\n"
    "def after := 1\n"
)
# A line that looks blank and holds spaces: the grammar's layout scanner
# measures it as an indented line, so the block above it runs on.
SPACED = (
    "def a : IO Unit := do\n  logInfo 1\n  \n/-- Doc of b. -/\n@[simp] def b := 1\n"
)
# Blanking what the grammar cannot read here leaves a `←` with nothing after
# it, which takes the next command's first word for its operand.
DANGLING = (
    "def printSamples (g : Nat) : IO PUnit := do\n"
    "  let xs := List.range 10\n"
    "  for x in xs do\n"
    "    try\n"
    "      let y ← run g x\n"
    '      IO.println s!"{repr y}"\n'
    "    catch\n"
    "      | .userError msg => IO.println msg\n"
    "      | e => throw e\n"
    "\n"
    "/-- Runs until done. -/\n"
    "partial def runUntil (x : Nat) : Nat := x\n"
    "\n"
    "@[simp] theorem after : True := trivial\n"
)

# Two proofs whose leftovers (`=ₛ`, an operator the grammar has no rule
# for) keep the second running on over the definition below them
# (batteries' BatteriesTest/case.lean).
PROOFS_THAT_RUN_ON = (
    "example (x y z : α) (h : x = y) (h' : y = z) : x = z := by\n"
    "  apply Eq.trans\n"
    "  case _ : id α := y\n"
    "  -- Note: `case` inserts a `let_fun` since `id α` and `α` differ\n"
    "  · guard_target =ₛ x = show id α from y\n"
    "    exact h\n"
    "  · guard_target = y = z\n"
    "    exact h'\n"
    "\n"
    "example (x y z : α) (h : x = y) (h' : y = z) : x = z := by\n"
    "  apply Eq.trans\n"
    "  case _ : α := y\n"
    "  -- Note: `case` detects defeq with reducible transparency\n"
    "  · guard_target =ₛ x = y\n"
    "    exact h\n"
    "  · guard_target = y = z\n"
    "    exact h'\n"
    "\n"
    "def Injective (f : α → β) : Prop := ∀ ⦃a₁ a₂⦄, f a₁ = f a₂ → a₁ = a₂\n"
    "\n"
    "theorem after : True := trivial\n"
)
# A declaration written inside a syntax quotation is a template the macro
# fills in, not a declaration of the file (batteries' LibraryNote.lean).
QUOTED_TEMPLATE = (
    'elab "library_note " name:ident : command => do\n'
    "  let stx ← `(\n"
    "    meta def $(mkIdent name.getId) : Nat :=\n"
    "      default)\n"
    "  elabCommandTopLevel stx\n"
    "\n"
    "@[simp] private theorem $after : True := trivial\n"
    "\n"
    "def real := 1\n"
)

# Indented scopes with a declaration the grammar cannot read inside the
# first: what is dropped of `parse` must not take `end ParseM` and
# `namespace Cmd` with it (leanprover/lean4-cli's Cli/Basic.lean).
INDENTED_SCOPES = (
    "section Parsing\n"
    "  namespace ParseM\n"
    "    private def parse (c : Cmd) (args : List String) : Except E (Cmd × P) :=\n"
    "      parse' args.toArray |>.run' {\n"
    "        idx                  := 0\n"
    "        cmd                  := c\n"
    "      }\n"
    "    where\n"
    "      parse' : ParseM (Cmd × P) := do\n"
    "        parseArgs\n"
    '        if parsed.hasFlag "help" ∨ parsed.cmd.meta.hasVersion then\n'
    "          return (← cmd, parsed)\n"
    "        return (← cmd, parsed)\n"
    "  end ParseM\n"
    "\n"
    "  namespace Cmd\n"
    "    def process (c : Cmd) : Nat := 1\n"
    "  end Cmd\n"
    "end Parsing\n"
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
        if node.is_named and node.type in DECLARATIONS:
            found.append(node)
        stack.extend(reversed(node.children))
    return found


def _names(root: Node) -> list[str | None]:
    return [lean_utils.lean_declaration_name(node) for node in _declarations(root)]


def _top_level_names(root: Node) -> list[str | None]:
    # The declarations that are commands of the file, not parts of another.
    return [
        lean_utils.lean_declaration_name(node)
        for node in _declarations(root)
        if not any(
            ancestor.is_named and ancestor.type in DECLARATIONS
            for ancestor in _ancestors(node)
        )
    ]


def _ancestors(node: Node) -> list[Node]:
    found: list[Node] = []
    current = node.parent
    while current is not None:
        found.append(current)
        current = current.parent
    return found


def _places(data: bytes) -> dict[int, tuple[int, int]]:
    # Each byte that is not white space: where it is, and on which line and
    # column that puts it.
    places: dict[int, tuple[int, int]] = {}
    row = line_start = 0
    for index, byte in enumerate(data):
        if byte == 0x0A:
            row, line_start = row + 1, index + 1
        elif byte not in b" \t\r":
            places[index] = (row, index - line_start)
    return places


def _keeps_places(parsed: bytes, source: bytes) -> bool:
    """Whether the copy has the file's length and lines, and all that is
    written in it stands on the line and column it has in the file. White
    space is free to stand elsewhere: it holds no position anything reads."""
    written = _places(parsed)
    lines = {index: _line_and_column(source, index) for index in written}
    return (
        len(parsed) == len(source)
        and parsed.count(b"\n") == source.count(b"\n")
        and parsed.count(b"\r") == source.count(b"\r")
        and written == lines
    )


def _line_and_column(data: bytes, index: int) -> tuple[int, int]:
    return data.count(b"\n", 0, index), index - (data.rfind(b"\n", 0, index) + 1)


class TestWhatTheGrammarLoses:
    """The failure recovery is for, shown on the plain parse."""

    @pytest.mark.parametrize(
        ("source", "lost"),
        [
            (EMPTY_WHERE, "instBazQux"),
            (ODD_ATTRIBUTE, "second"),
            (TERMINATION, "after"),
            (MUTUAL, "odd"),
        ],
    )
    def test_a_plain_parse_drops_what_follows_an_error(
        self, parser: Parser, source: str, lost: str
    ) -> None:
        plain = parser.parse(source.encode()).root_node
        assert plain.has_error
        assert lost not in _top_level_names(plain)


class TestRecoveredDeclarations:
    def test_a_command_after_an_empty_where_is_kept(self, parser: Parser) -> None:
        root = recover_lean(parser, EMPTY_WHERE.encode()).tree.root_node
        assert _top_level_names(root) == ["instFooBar", "instBazQux", "after"]

    def test_a_command_after_an_attribute_the_grammar_lacks_is_kept(
        self, parser: Parser
    ) -> None:
        root = recover_lean(parser, ODD_ATTRIBUTE.encode()).tree.root_node
        assert _top_level_names(root) == ["first", "second"]

    def test_an_attribute_keeps_the_names_the_grammar_can_read(
        self, parser: Parser
    ) -> None:
        # `grind =` loses its `=`, not the declaration its type or `simp`.
        parsed = recover_lean(parser, ODD_ATTRIBUTE.encode()).parsed.decode()
        assert parsed.splitlines()[0] == (
            "@[simp, grind  ] theorem first : True := trivial"
        )

    def test_a_termination_clause_costs_only_itself(self, parser: Parser) -> None:
        recovered = recover_lean(parser, TERMINATION.encode())
        assert _top_level_names(recovered.tree.root_node) == ["countdown", "after"]
        lines = recovered.parsed.decode().splitlines()
        # The body, and so the recursive call in it, is still there. The
        # spaces the clauses were blanked to stand at the end of its last
        # line, where the grammar's layout does not read them.
        assert [line.rstrip() for line in lines[:2]] == TERMINATION.splitlines()[:2]
        assert lines[2] == ""
        assert lines[3] == ""

    def test_declarations_inside_a_mutual_block_are_each_kept(
        self, parser: Parser
    ) -> None:
        root = recover_lean(parser, MUTUAL.encode()).tree.root_node
        assert _top_level_names(root) == ["even", "odd", "after"]

    def test_namespaces_still_hold_what_comes_after_a_broken_command(
        self, parser: Parser
    ) -> None:
        source = "namespace Geo\n\n" + EMPTY_WHERE + "\nend Geo\n\ndef outside := 0\n"
        root = recover_lean(parser, source.encode()).tree.root_node
        assert _top_level_names(root) == [
            "Geo.instFooBar",
            "Geo.instBazQux",
            "Geo.after",
            "outside",
        ]

    def test_a_readable_declaration_is_not_given_up_for_an_unreadable_one(
        self, parser: Parser
    ) -> None:
        # The whole file reads `structure _root_` and loses `survivor`; the
        # copy loses the structure, which no form of it reads, and keeps
        # `survivor`. As many lost either way, the copy is the one to keep.
        source = (
            "namespace Demo\n\nstructure _root_.Demo.Broken where\n  x : Nat\n\n"
            "/-- Still here. -/\ndef survivor (n : Nat) : Nat := n + 1\n\nend Demo\n"
        )
        recovered = recover_lean(parser, source.encode())
        root = recovered.tree.root_node
        assert _top_level_names(root) == ["Demo.survivor"]
        # Negative: what no form reads is still counted lost, for the warning.
        assert lost_lean_declarations(source.encode(), root) == 1

    def test_a_declaration_whose_body_cannot_be_read_keeps_its_header(
        self, parser: Parser
    ) -> None:
        source = (
            "def broken (x : Nat) : Nat :=\n"
            "  x %%% [| nonsense |] ⟪⟫ @@ 3\n"
            "\n"
            "protected def after (y : Nat) : Nat := y\n"
        )
        recovered = recover_lean(parser, source.encode())
        root = recovered.tree.root_node
        assert _top_level_names(root) == ["broken", "after"]
        broken = _declarations(root)[0]
        # Its parameters are still read from the source, and it still ends
        # on the line its body ended on.
        assert broken.child_by_field_name("binders") is not None
        assert broken.start_point[0] == 0
        assert broken.end_point[0] == 1

    def test_a_declaration_whose_header_cannot_be_read_keeps_its_name(
        self, parser: Parser
    ) -> None:
        source = (
            "theorem odd_header ⟪x y⟫ %% : True := trivial\n"
            "\n"
            "@[simp] theorem after : True := trivial\n"
        )
        root = recover_lean(parser, source.encode()).tree.root_node
        assert _top_level_names(root) == ["odd_header", "after"]

    def test_a_name_keeps_its_subscripts_through_recovery(self, parser: Parser) -> None:
        source = (
            "@[grind =] theorem step₁ (h₁ : P) : True := trivial\n"
            "\n"
            "theorem step₂ : True := trivial\n"
        )
        root = recover_lean(parser, source.encode()).tree.root_node
        assert _top_level_names(root) == ["step₁", "step₂"]

    def test_a_doc_comment_survives_the_command_it_documents(
        self, parser: Parser
    ) -> None:
        source = "/-- What `first` is for. -/\n" + ODD_ATTRIBUTE
        recovered = recover_lean(parser, source.encode())
        comments = [
            child.text
            for child in recovered.tree.root_node.named_children
            if child.type == "comment"
        ]
        assert comments == [b"/-- What `first` is for. -/"]

    def test_open_in_stays_with_the_command_it_wraps(self, parser: Parser) -> None:
        source = "open Foo in\n" + ODD_ATTRIBUTE
        recovered = recover_lean(parser, source.encode())
        root = recovered.tree.root_node
        assert _names(root) == ["first", "second"]
        first, second = _declarations(root)
        assert _written(lean_utils.lean_scope_at(first)) == ("Foo",)
        assert _written(lean_utils.lean_scope_at(second)) == ()


class TestPositions:
    """A recovered tree points at the file's own lines and columns."""

    @pytest.mark.parametrize(
        "source", [EMPTY_WHERE, ODD_ATTRIBUTE, TERMINATION, MUTUAL]
    )
    def test_the_parsed_copy_has_the_files_length_and_lines(
        self, parser: Parser, source: str
    ) -> None:
        encoded = source.encode()
        recovered = recover_lean(parser, encoded)
        assert recovered.parsed != encoded
        assert len(recovered.parsed) == len(encoded)
        assert _keeps_places(recovered.parsed, encoded)

    @pytest.mark.parametrize(
        "source", [EMPTY_WHERE, ODD_ATTRIBUTE, TERMINATION, MUTUAL]
    )
    def test_every_declaration_starts_where_its_keyword_is(
        self, parser: Parser, source: str
    ) -> None:
        encoded = source.encode()
        root = recover_lean(parser, encoded).tree.root_node
        declarations = _declarations(root)
        assert declarations
        for node in declarations:
            keyword = encoded[node.start_byte :].split()[0]
            assert keyword in (b"def", b"theorem", b"instance"), keyword

    def test_carriage_returns_are_kept(self, parser: Parser) -> None:
        source = EMPTY_WHERE.replace("\n", "\r\n").encode()
        recovered = recover_lean(parser, source)
        assert len(recovered.parsed) == len(source)
        assert _keeps_places(recovered.parsed, source)
        assert _top_level_names(recovered.tree.root_node) == [
            "instFooBar",
            "instBazQux",
            "after",
        ]


def _top_level(root: Node) -> list[tuple[str, int, int]]:
    return [
        (child.type, child.start_point[0], child.end_point[0])
        for child in root.children
        if child.is_named
    ]


class TestBlankLinesThatHoldSpaces:
    def test_the_grammar_runs_a_block_on_over_such_a_line(self, parser: Parser) -> None:
        # What is being worked around: with no error, the `do` block takes
        # the next declaration's doc comment and attribute for its own.
        root = parser.parse(SPACED.encode()).root_node
        assert not root.has_error
        assert _top_level(root) == [("definition", 0, 4), ("definition", 4, 4)]

    def test_a_block_ends_before_a_blank_line_that_holds_spaces(
        self, parser: Parser
    ) -> None:
        encoded = SPACED.encode()
        recovered = recover_lean(parser, encoded)
        assert _top_level(recovered.tree.root_node) == [
            ("definition", 0, 1),
            ("comment", 3, 3),
            ("declaration", 4, 4),
        ]
        assert lost_lean_declarations(encoded, recovered.tree.root_node) == 0

    @pytest.mark.parametrize(
        ("source", "first_ends_on"),
        [
            ("theorem c : True := by\n  trivial\n    \n\n/-- D. -/\ndef d := 2\n", 1),
            ("def a : IO Unit := do\n  f 1\n\t\n/-- D. -/\n@[simp] def b := 1\n", 1),
            ("def a : IO Unit := do\n  f 1\n  \n   \n/-- D. -/\ndef b := 1\n", 1),
            ("instance : Foo Bar where\n  x := 1\n  \n/-- D. -/\ndef b := 1\n", 1),
            ("structure P where\n  x : Nat\n  \n/-- D. -/\n@[simp] def b := 1\n", 1),
            ("def a : IO Unit := do\r\n  f 1\r\n  \r\n/-- D. -/\r\ndef b := 1\r\n", 1),
        ],
    )
    def test_every_kind_of_block_ends_there(
        self, parser: Parser, source: str, first_ends_on: int
    ) -> None:
        encoded = source.encode()
        recovered = recover_lean(parser, encoded)
        root = recovered.tree.root_node
        assert not root.has_error
        first, comment, *_ = _top_level(root)
        assert first[2] == first_ends_on
        # The doc comment is the file's, above the declaration it documents.
        assert comment[0] == "comment"
        assert _top_level_names(root)[-1] in ("b", "d")

    def test_nothing_but_white_space_is_moved(self, parser: Parser) -> None:
        for source in (SPACED, SPACED.replace("\n", "\r\n"), EMPTY_WHERE + SPACED):
            encoded = source.encode()
            parsed = recover_lean(parser, encoded).parsed
            assert _keeps_places(parsed, encoded)
            if EMPTY_WHERE not in source:
                # Nothing was blanked: every byte written is still written.
                assert _places(parsed) == _places(encoded)

    def test_a_statement_after_such_a_line_stays_in_its_block(
        self, parser: Parser
    ) -> None:
        source = b"def a : IO Unit := do\n  f 1\n      \n  f 2\n\ndef b := 1\n"
        root = recover_lean(parser, source).tree.root_node
        assert _top_level(root) == [("definition", 0, 3), ("definition", 5, 5)]

    @pytest.mark.parametrize(
        "source",
        [
            # In a comment and in a string the spaces are text, not layout.
            b"/-- First.\n  \nSecond. -/\ndef a := 1\n",
            b'def a := "one\n  \ntwo"\n',
            # Spaces at the end of a line of code never were the problem.
            b"def a : IO Unit := do\n  f 1  \n\ndef b := 1\n",
            # The last line, with no line break after it.
            b"def a := 1\n  ",
            b"def a := 1\n\n\ndef b := 2\n",
        ],
    )
    def test_a_file_with_no_such_line_in_its_code_is_parsed_as_written(
        self, parser: Parser, source: bytes
    ) -> None:
        assert recover_lean(parser, source).parsed is source


class TestWhatIsLeftAlone:
    def test_a_file_that_parses_is_returned_as_parsed(self, parser: Parser) -> None:
        source = (
            b"namespace A\n\ndef one := 1\n\ntheorem t : True := trivial\n\nend A\n"
        )
        recovered = recover_lean(parser, source)
        assert recovered.parsed is source
        assert not recovered.tree.root_node.has_error

    def test_an_error_that_loses_no_declaration_changes_nothing(
        self, parser: Parser
    ) -> None:
        # `h₁` is an error to the grammar and a name to Lean; both theorems
        # are found, so the file is parsed as written and `h₁` stays `h₁`.
        source = (
            "theorem a (h₁ : P) : True := by\n  exact foo h₁\n\n"
            "@[simp] theorem b : True := trivial\n"
        ).encode()
        assert parser.parse(source).root_node.has_error
        recovered = recover_lean(parser, source)
        assert recovered.parsed is source
        assert _top_level_names(recovered.tree.root_node) == ["a", "b"]

    def test_a_comment_is_never_blanked(self, parser: Parser) -> None:
        source = (
            "/-! Module notes: `def fake := 1` is prose. -/\n\n"
            "-- a line comment\n" + EMPTY_WHERE + "/- trailing\ncomment -/\n"
        ).encode()
        parsed = recover_lean(parser, source).parsed
        assert b"/-! Module notes: `def fake := 1` is prose. -/" in parsed
        assert b"-- a line comment" in parsed
        assert b"/- trailing\ncomment -/" in parsed

    def test_an_empty_file_is_an_empty_module(self, parser: Parser) -> None:
        recovered = recover_lean(parser, b"")
        assert recovered.parsed == b""
        assert recovered.tree.root_node.named_child_count == 0


class TestWhatIsNotACommand:
    """A keyword in prose or in a string declares nothing."""

    def test_a_declaration_in_a_comment_is_not_a_command(self) -> None:
        source = (
            b"/-\ndef inside_block := 1\n-/\n"
            b"-- def inside_line := 1\n"
            b"/-- \ntheorem inside_doc : True := trivial\n-/\n"
            b"def real := 1\n"
        )
        found = commands(source, code_mask(source))
        declaring = [command for command in found if command.keyword is not None]
        assert len(declaring) == 1
        (command,) = declaring
        assert source[command.start + command.keyword :].startswith(b"def real")

    def test_block_comments_nest(self) -> None:
        source = b"/- outer /- inner -/\ndef still_comment := 1\n-/\ndef real := 2\n"
        mask = code_mask(source)
        assert mask[source.index(b"def still_comment")] == recovery.COMMENT
        assert mask[source.index(b"def real")] == recovery.CODE
        found = commands(source, mask)
        assert [c.keyword is not None for c in found].count(True) == 1

    def test_a_declaration_in_a_string_is_not_a_command(self) -> None:
        source = b'def text := "\ndef inside_string := 1\n"\ndef real := 2\n'
        mask = code_mask(source)
        assert mask[source.index(b"def inside_string")] == recovery.STRING
        found = commands(source, mask)
        starts = [
            source[c.start + c.keyword :].split(b" ")[1]
            for c in found
            if c.keyword is not None
        ]
        assert starts == [b"text", b"real"]

    def test_a_prime_is_not_a_character_literal(self) -> None:
        # `x'` is a name; a quote after it must not open a literal that
        # swallows the code up to the next quote.
        source = b"def x' := 1\ndef y' := x' + 1\n"
        assert set(code_mask(source)) == {recovery.CODE}

    def test_a_quote_in_a_character_literal_opens_no_string(self) -> None:
        source = b"def q := '\"'\ndef real := 2\n"
        mask = code_mask(source)
        assert mask[source.index(b"def real")] == recovery.CODE

    def test_a_keyword_inside_a_name_is_not_a_declaration(self) -> None:
        source = b"definitely := 1\nstructureOf x\ninstance.foo\n"
        found = commands(source, code_mask(source))
        assert all(command.keyword is None for command in found)

    def test_a_continuation_line_starts_no_command(self) -> None:
        source = (
            b"def f : Nat -> Nat\n| 0 => 0\n| n + 1 => f n\n"
            b"termination_by n => n\nwhere\n  helper := 1\n"
        )
        found = commands(source, code_mask(source))
        assert len(found) == 1


class TestWhatCannotBeRecovered:
    def test_source_that_is_not_lean_declares_nothing(self, parser: Parser) -> None:
        source = b"#include <stdio.h>\nint main(void) {\n  return 0;\n}\n"
        recovered = recover_lean(parser, source)
        assert _declarations(recovered.tree.root_node) == []
        assert len(recovered.parsed) == len(source)
        assert lost_lean_declarations(source, recovered.tree.root_node) == 0

    def test_a_declaration_cut_off_after_its_name_is_still_that_declaration(
        self, parser: Parser
    ) -> None:
        # The source opens `cut` and stops. It is named in the graph as far
        # as it was written, and nothing else is made of it.
        source = b"def whole := 1\n\ndef cut :=\n"
        recovered = recover_lean(parser, source)
        assert _top_level_names(recovered.tree.root_node) == ["whole", "cut"]
        assert lost_lean_declarations(source, recovered.tree.root_node) == 0

    def test_a_keyword_with_nothing_after_it_declares_nothing(
        self, parser: Parser
    ) -> None:
        source = b"def whole := 1\n\ndef\n"
        recovered = recover_lean(parser, source)
        assert _top_level_names(recovered.tree.root_node) == ["whole"]
        assert lost_lean_declarations(source, recovered.tree.root_node) == 1

    @pytest.mark.parametrize(
        ("source", "lost"),
        [
            (b"def whole := 1\n\ndef\n\ndef after := 2\n", 1),
            (b"def whole := 1\n\ndef\n\ntheorem\n\ndef after := 2\n", 2),
            (b"def whole := 1\n\ntheorem\n\n/-- Doc. -/\ndef after := 2\n", 1),
            (b"def whole := 1\n\ninstance\n\nprivate def after := 2\n", 1),
        ],
    )
    def test_a_bare_keyword_does_not_take_the_next_declaration_for_its_own(
        self, parser: Parser, source: bytes, lost: int
    ) -> None:
        # The grammar reads a keyword as a name: `def` then `def after := 2`
        # parses, with no error, as a definition named `def` that binds
        # `after`. A declaration read past where the next command begins has
        # taken that command for its own, and is no declaration of the file.
        plain = parser.parse(source).root_node
        assert "after" not in _top_level_names(plain)

        recovered = recover_lean(parser, source)
        assert _top_level_names(recovered.tree.root_node) == ["whole", "after"]
        assert lost_lean_declarations(source, recovered.tree.root_node) == lost
        assert len(recovered.parsed) == len(source)
        assert _keeps_places(recovered.parsed, source)

    @pytest.mark.parametrize(
        "source",
        [
            # Names that only begin like a keyword.
            b"def definition := 1\n\ndef theorem' := 2\n\ndef instances := 3\n",
            # A keyword that is one part of a dotted name.
            b"def Parser.end := 1\n\ndef x := Parser.end\n",
            # A declaration that ends where the next one's doc comment begins.
            b"def a := 1\n/-- Doc. -/\ndef b := 2\n-- trailing\n",
            # Indented commands, as under an indented namespace.
            b"namespace N\n  def a := 1\n\n  def b := a\nend N\n",
        ],
    )
    def test_a_file_whose_declarations_end_where_they_should_is_parsed_as_written(
        self, parser: Parser, source: bytes
    ) -> None:
        # Negative: nothing is read past its command, so nothing is re-parsed.
        recovered = recover_lean(parser, source)
        assert recovered.parsed is source
        assert lost_lean_declarations(source, recovered.tree.root_node) == 0

    def test_a_declaration_with_no_name_is_not_invented(self, parser: Parser) -> None:
        source = b"def whole := 1\n\ntheorem : True := trivial\n\ndef after := 2\n"
        root = recover_lean(parser, source).tree.root_node
        # The nameless theorem is given no name; the indexer registers
        # nothing for it (test_lean_definitions.py).
        assert _top_level_names(root) == ["whole", None, "after"]

    def test_bytes_that_are_not_utf8_do_not_raise(self, parser: Parser) -> None:
        source = b"def a := 1\n\xff\xfe\x00 where where\n\ndef b := 2\n\x80\x81"
        recovered = recover_lean(parser, source)
        assert len(recovered.parsed) == len(source)
        assert _keeps_places(recovered.parsed, source)
        assert "a" in _top_level_names(recovered.tree.root_node)

    @pytest.mark.parametrize(
        "source",
        [
            b"/- never closed\ndef a := 1\n",
            b'def a := "never closed\ndef b := 2\n',
            b"\n\n\n",
            b"def",
            b"@[",
            b"instance : where",
            b"mutual\nend\n",
            b"((((((((((((((((",
            "«never closed\ndef a := 1\n".encode(),
        ],
    )
    def test_ragged_input_keeps_its_length_and_lines(
        self, parser: Parser, source: bytes
    ) -> None:
        recovered = recover_lean(parser, source)
        assert len(recovered.parsed) == len(source)
        assert _keeps_places(recovered.parsed, source)

    def test_a_copy_that_finds_no_more_is_not_used(self, parser: Parser) -> None:
        # Nothing here is a declaration, so there is nothing to win back and
        # the file is parsed as written, errors and all.
        source = b'macro "x" : tactic => `(tactic| skip)\n\nnamespace A\nend A\n'
        recovered = recover_lean(parser, source)
        assert recovered.parsed is source


class TestTheNextCommandIsLeftWhole:
    def test_a_dangling_operator_does_not_take_the_next_commands_first_word(
        self, parser: Parser
    ) -> None:
        encoded = DANGLING.encode()
        root = recover_lean(parser, encoded).tree.root_node
        assert _top_level_names(root) == ["printSamples", "runUntil", "after"]
        by_name = {
            lean_utils.lean_declaration_name(node): node for node in _declarations(root)
        }
        # `printSamples` ends in its own lines, `partial` is still the
        # modifier of `runUntil`, and `@[simp]` still the attribute of `after`.
        assert by_name["printSamples"].end_point[0] <= 8
        assert lean_utils.lean_modifiers(by_name["runUntil"]) == ["partial"]
        assert lean_utils.lean_decorators(by_name["after"]) == ["simp"]
        assert lost_lean_declarations(encoded, root) == 0

    def test_a_symbol_alone_is_an_error_and_not_the_tail_of_a_name(
        self, parser: Parser
    ) -> None:
        # `←` is three bytes and no part of any name. Left where the body
        # was blanked around it, it is an error like any other, so the body
        # goes and the declaration keeps its header.
        parsed = recover_lean(parser, DANGLING.encode()).parsed.decode()
        assert "←" not in parsed
        assert parsed.splitlines()[0].startswith(
            "def printSamples (g : Nat) : IO PUnit :="
        )

    def test_a_name_the_grammar_cannot_lex_survives_a_strict_pass(
        self, parser: Parser
    ) -> None:
        # Negative: the bare `def` makes the commands around it parse
        # strictly. `h₁`, `ℕ'` and `step₁` are names, and their theorem keeps
        # its body.
        source = (
            "def\n\n"
            "theorem step₁ (h₁ : ℕ') : True := by\n"
            "  exact foo h₁\n\n"
            "def after := 2\n"
        ).encode()
        recovered = recover_lean(parser, source)
        assert _top_level_names(recovered.tree.root_node) == ["step₁", "after"]
        assert "exact foo h₁" in recovered.parsed.decode()
        assert "(h₁ : ℕ')" in recovered.parsed.decode()

    def test_a_declaration_that_keeps_to_itself_keeps_its_body(
        self, parser: Parser
    ) -> None:
        # Negative: nothing dangles, so the body is read, not hollowed out.
        source = (
            b"def printSamples (g : Nat) : IO PUnit := do\n"
            b"  let xs := List.range 10\n"
            b"  IO.println xs\n"
            b"\n"
            b"partial def runUntil (x : Nat) : Nat := x\n"
        )
        recovered = recover_lean(parser, source)
        assert recovered.parsed is source
        assert b"List.range" in (recovered.tree.root_node.text or b"")


class TestCommandsThatDeclareNothing:
    def test_a_proof_that_runs_on_is_dropped_before_the_definition_it_hides(
        self, parser: Parser
    ) -> None:
        encoded = PROOFS_THAT_RUN_ON.encode()
        root = recover_lean(parser, encoded).tree.root_node
        assert _top_level_names(root) == ["Injective", "after"]
        assert lost_lean_declarations(encoded, root) == 0

    def test_an_example_that_hides_nothing_keeps_what_it_uses(
        self, parser: Parser
    ) -> None:
        # Negative: the example's leftover is an error, but nothing after
        # it is lost, so it is not blanked and its uses stay readable.
        source = (
            "def helper := 1\n\n"
            "example : helper =ₛ 1 := rfl\n\n"
            "theorem after : True := trivial\n"
        ).encode()
        recovered = recover_lean(parser, source)
        assert b"example : helper" in recovered.parsed
        assert _top_level_names(recovered.tree.root_node) == ["helper", "after"]


class TestQuotedTemplates:
    def test_a_template_in_a_quotation_is_not_a_declaration_of_the_file(
        self, parser: Parser
    ) -> None:
        encoded = QUOTED_TEMPLATE.encode()
        found = commands(encoded, code_mask(encoded))
        # The quotation does not split the `elab` it is written in.
        assert [encoded[c.start : c.end].split()[0] for c in found] == [
            b"elab",
            b"@[simp]",
            b"def",
        ]
        assert [c.keyword is not None for c in found] == [False, False, True]
        root = recover_lean(parser, encoded).tree.root_node
        assert lost_lean_declarations(encoded, root) == 0
        assert "real" in _top_level_names(root)

    @pytest.mark.parametrize(
        "source",
        [
            b"def $name := 1\n",
            b"  theorem $(mkIdent n) : True := trivial\n",
            b"@[simp] protected def $x $args* := 1\n",
        ],
    )
    def test_a_header_named_by_an_antiquotation_declares_nothing(
        self, source: bytes
    ) -> None:
        found = commands(source, code_mask(source))
        assert all(command.keyword is None for command in found)

    @pytest.mark.parametrize(
        "source",
        [
            b"def dollars := 1\n",
            "def «$weird» := 1\n".encode(),
            b"def a := $b\n",
        ],
    )
    def test_a_name_that_only_holds_a_dollar_is_still_declared(
        self, source: bytes
    ) -> None:
        # Negative: only a name that is an antiquotation is passed over.
        found = commands(source, code_mask(source))
        assert [command.keyword for command in found] == [0]


class TestNestedComments:
    # Lean's block comments nest; the grammar's end at the first `-/`.
    COMMENTED_OUT = (
        b"/- Failing on nightly\n/-- Its doc. -/\ndef hidden := 1\n-/\ndef shown := 1\n"
    )

    def test_the_grammar_ends_a_comment_at_the_first_close(
        self, parser: Parser
    ) -> None:
        root = parser.parse(self.COMMENTED_OUT).root_node
        assert root.has_error
        assert "hidden" in _top_level_names(root)

    def test_a_declaration_in_a_commented_out_block_is_not_one(
        self, parser: Parser
    ) -> None:
        recovered = recover_lean(parser, self.COMMENTED_OUT)
        root = recovered.tree.root_node
        assert not root.has_error
        assert _top_level_names(root) == ["shown"]
        assert lost_lean_declarations(self.COMMENTED_OUT, root) == 0
        assert _keeps_places(recovered.parsed, self.COMMENTED_OUT)

    def test_only_the_marks_of_the_inner_comments_are_blanked(
        self, parser: Parser
    ) -> None:
        source = b"/- a /- b -/ c -/\ndef x := 1\n"
        parsed = recover_lean(parser, source).parsed
        assert parsed == b"/- a    b    c -/\ndef x := 1\n"

    @pytest.mark.parametrize(
        ("source", "parsed"),
        [
            (
                b"/-- Doc with /- a remark -/ in it. -/\ndef x := 1\n",
                b"/-- Doc with    a remark    in it. -/\ndef x := 1\n",
            ),
            (
                b"/-! Notes /- nested -/ here. -/\ndef x := 1\n",
                b"/-! Notes    nested    here. -/\ndef x := 1\n",
            ),
        ],
    )
    def test_a_comment_nested_in_a_doc_comment_loses_its_marks(
        self, parser: Parser, source: bytes, parsed: bytes
    ) -> None:
        # Lean's doc comments nest as its other block comments do.
        recovered = recover_lean(parser, source)
        assert recovered.parsed == parsed
        assert not recovered.tree.root_node.has_error
        assert _top_level_names(recovered.tree.root_node) == ["x"]

    @pytest.mark.parametrize(
        "source",
        [
            # One comment after another is no nesting.
            b"/- a -/ /- b -/\ndef x := 1\n",
            b"/-- Doc. -/\ndef x := 1\n-- /- not a comment opening\n",
            # A doc comment with no comment in it.
            b"/-- Doc with a remark in it. -/\ndef x := 1\n",
            b"/-! Notes here. -/\ndef x := 1\n",
            # In a string, the marks are text.
            b'def x := "/- not -/ a comment"\n',
        ],
    )
    def test_what_holds_no_nested_comment_is_left_as_written(
        self, parser: Parser, source: bytes
    ) -> None:
        recovered = recover_lean(parser, source)
        assert (
            recovered.parsed[: source.index(b"\n")] == (source[: source.index(b"\n")])
        )


class TestCommandsOnTheLineOfAnIn:
    @pytest.mark.parametrize(
        ("source", "keyword"),
        [
            (b"#guard_msgs in def foo (n : Nat) := n\n", b"def"),
            (b"set_option linter.x false in theorem t : True := trivial\n", b"theorem"),
            (b"open Foo in @[simp] private def bar := 1\n", b"def"),
            (b"open A in open B in instance : Foo Bar := {}\n", b"instance"),
        ],
    )
    def test_the_declaration_after_an_in_is_the_commands(
        self, source: bytes, keyword: bytes
    ) -> None:
        (command,) = commands(source, code_mask(source))
        assert command.keyword is not None
        assert source[command.keyword :].split()[0] == keyword

    @pytest.mark.parametrize(
        "source",
        [
            b'#eval "in def x"\n',
            b"#check foo -- in def bar\n",
            b"#eval x.within def\n",
            b"#eval join in definitely\n",
        ],
    )
    def test_an_in_that_opens_no_declaration_declares_nothing(
        self, source: bytes
    ) -> None:
        (command,) = commands(source, code_mask(source))
        assert command.keyword is None

    def test_such_a_declaration_survives_recovery(self, parser: Parser) -> None:
        source = (
            b"#guard_msgs in def foo (n : Nat) := n\n\n"
            b"def countdown (n : Nat) : Nat :=\n"
            b"  if n = 0 then 0 else countdown (n - 1)\n"
            b"termination_by n\n\n"
            b"def after := foo 1\n"
        )
        recovered = recover_lean(parser, source)
        assert _top_level_names(recovered.tree.root_node) == [
            "foo",
            "countdown",
            "after",
        ]
        assert lost_lean_declarations(source, recovered.tree.root_node) == 0


class TestIndentedScopes:
    def test_an_indented_scope_command_is_a_command_of_its_own(self) -> None:
        encoded = INDENTED_SCOPES.encode()
        found = commands(encoded, code_mask(encoded))
        assert [encoded[c.start : c.end].split()[0] for c in found] == [
            b"section",
            b"namespace",
            b"private",
            b"end",
            b"namespace",
            b"def",
            b"end",
            b"end",
        ]

    def test_a_dropped_body_keeps_the_scopes_after_it(self, parser: Parser) -> None:
        encoded = INDENTED_SCOPES.encode()
        recovered = recover_lean(parser, encoded)
        assert b"  end ParseM\n" in recovered.parsed
        assert b"  namespace Cmd\n" in recovered.parsed
        root = recovered.tree.root_node
        process = next(
            node
            for node in _declarations(root)
            if lean_utils.lean_declaration_name(node) == "Cmd.process"
        )
        assert lean_utils.lean_scope_at(process).namespace == ("Cmd",)

    def test_a_declaration_keeps_its_span_when_its_body_goes(
        self, parser: Parser
    ) -> None:
        # `parse` runs to its `where` clause's last line, whatever form of
        # it the grammar is given.
        encoded = INDENTED_SCOPES.encode()
        root = recover_lean(parser, encoded).tree.root_node
        parse = next(
            node
            for node in _declarations(root)
            if lean_utils.lean_declaration_name(node) == "ParseM.parse"
        )
        assert (parse.start_point[0], parse.end_point[0]) == (2, 12)

    def test_an_open_in_inside_a_proof_is_no_command(self) -> None:
        # Negative: `open ... in` is also a term and a tactic.
        source = (
            b"theorem t : True := by\n"
            b"  open Classical in\n"
            b"  exact trivial\n\n"
            b"def f := open Nat in succ 1\n"
        )
        found = commands(source, code_mask(source))
        assert [source[c.start : c.end].split()[0] for c in found] == [
            b"theorem",
            b"def",
        ]

    @pytest.mark.parametrize(
        "line",
        [b"  ending := 1\n", b"  namespaced x\n", b"  section_count\n"],
    )
    def test_a_name_that_starts_like_a_scope_command_is_no_command(
        self, line: bytes
    ) -> None:
        source = b"def f : Nat :=\n" + line
        found = commands(source, code_mask(source))
        assert len(found) == 1


class TestQuotedNames:
    @pytest.mark.parametrize(
        "name",
        ["«a/-b»", "«a--b»", '«a"b»', "«it's»"],
    )
    def test_what_a_quoted_name_holds_is_code(self, name: str) -> None:
        # Lean allows `/-`, `--` and quotes between guillemets: none of them
        # opens a comment or a literal there.
        source = f"def {name} := 1\n\ndef after := 2\n".encode()
        mask = code_mask(source)
        assert all(byte == recovery.CODE for byte in mask[: source.index(b":=")])
        assert len(commands(source, mask)) == 2

    def test_a_comment_after_a_quoted_name_is_still_one(self) -> None:
        # Negative.
        source = "def «a» := 1 -- /- note\n\ndef after := 2\n".encode()
        mask = code_mask(source)
        assert mask[source.index(b"--")] == recovery.COMMENT
        assert len(commands(source, mask)) == 2


class TestQuotations:
    # A macro that writes a whole section out (batteries' ProofWanted.lean).
    QUOTED_SECTION = (
        b"def emit (name : Ident) : CommandElabM Unit := do\n"
        b"  elabCommand <| \xe2\x86\x90 `(\n"
        b"    section\n"
        b"    set_option linter.unusedVariables false\n"
        b"    @[reducible] private noncomputable def $name $args* : Foo :=\n"
        b"      body\n"
        b"    end)\n"
        b"\n"
        b"def after := 1\n"
    )

    def test_nothing_in_a_quotation_starts_a_command(self) -> None:
        source = self.QUOTED_SECTION
        found = commands(source, code_mask(source))
        assert [source[c.start : c.end].split()[1] for c in found] == [
            b"emit",
            b"after",
        ]

    def test_a_quoted_declaration_is_in_no_tree(self, parser: Parser) -> None:
        recovered = recover_lean(parser, self.QUOTED_SECTION)
        assert _names(recovered.tree.root_node) == ["emit", "after"]

    @pytest.mark.parametrize(
        "source",
        [
            b"def f := `(term| g (h x))\n\ndef after := 1\n",
            b"def f := ``(g)\n\ndef after := 1\n",
            b'def f := `(tactic| simp [")"])\n\ndef after := 1\n',
            # A name literal is no quotation.
            b"def f := `g\n\ndef after := 1\n",
        ],
    )
    def test_a_quotation_ends_at_its_own_parenthesis(self, source: bytes) -> None:
        found = commands(source, code_mask(source))
        assert len(found) == 2
        assert source[found[1].start :].startswith(b"def after")

    def test_a_command_that_declares_nothing_still_declares_nothing(
        self, parser: Parser
    ) -> None:
        # Blanking the errors of `def $name` would leave `def  name`, a
        # declaration the file never made. EMPTY_WHERE loses a declaration
        # as written, so the file is parsed from the copy.
        source = b"set_option x false in\n@[simp] def $name $args* : Foo := 1\n\n"
        source += EMPTY_WHERE.encode()
        recovered = recover_lean(parser, source)
        assert recovered.parsed != source
        assert _names(recovered.tree.root_node) == [
            "instFooBar",
            "instBazQux",
            "after",
        ]


class TestMutualBlocks:
    # An empty `where` loses a declaration as written, so the file is parsed
    # from the copy, in which the `mutual` line, that declares nothing and
    # does not parse alone, is blanked.
    FORCED = "instance : Foo Bar where\n\n\ninstance : Baz Qux where\n  y := 1\n\n"
    BLOCK = (
        "section\nopen A\n"
        "mutual\n"
        "  def even : Nat → Bool\n    | 0 => true\n    | n + 1 => odd n\n"
        "  def odd : Nat → Bool\n    | 0 => false\n    | n + 1 => even n\n"
        "end\n"
        "def h := x\n"
        "end\n"
        "def outside := 1\n"
    )

    def _scope_of(self, root: Node, name: str) -> lean_utils.LeanScope:
        (node,) = [
            node
            for node in _declarations(root)
            if lean_utils.lean_declaration_name(node) == name
        ]
        return lean_utils.lean_scope_at(node)

    def test_a_blanked_mutual_takes_the_end_that_closes_it_along(
        self, parser: Parser
    ) -> None:
        source = (self.FORCED + self.BLOCK).encode()
        recovered = recover_lean(parser, source)
        assert recovered.parsed is not source
        lines = recovered.parsed.decode().splitlines()
        assert lines.count("end") == 1
        root = recovered.tree.root_node
        assert _written(self._scope_of(root, "h")) == ("A",)
        assert _written(self._scope_of(root, "even")) == ("A",)
        assert _written(self._scope_of(root, "outside")) == ()

    def test_an_end_that_closes_no_mutual_is_kept(self, parser: Parser) -> None:
        # Negative: the section's own `end` still closes it.
        source = (
            self.FORCED + "section\nopen A\n#eval broken (\nend\ndef outside := 1\n"
        ).encode()
        recovered = recover_lean(parser, source)
        assert "end" in recovered.parsed.decode().splitlines()
        assert _written(self._scope_of(recovered.tree.root_node, "outside")) == ()


class TestHollowedBodies:
    @pytest.mark.parametrize(
        "text",
        [
            b"def f : Nat \xe2\x86\x92 Nat\n|\n  0 => 1\n",
            b"def f : Nat \xe2\x86\x92 Nat\n|\r\n  0 => 1\r\n",
            b"def f : Nat \xe2\x86\x92 Nat\n| 0 => 1\n",
            b"def f : Nat := (\n  1\n",
        ],
    )
    def test_a_hollowed_body_keeps_every_line_break(self, text: bytes) -> None:
        # `:=` written over a `|` and the line feed after it would put every
        # later declaration of the file one line early.
        mask = code_mask(text)
        form = recovery._hollowed(text, mask, 0, True)
        assert form is None or _keeps_places(form, text)
        if form is not None:
            assert [i for i, b in enumerate(form) if b in b"\r\n"] == [
                i for i, b in enumerate(text) if b in b"\r\n"
            ]

    def test_a_pattern_opened_alone_on_its_line_keeps_the_rows_after_it(
        self, parser: Parser
    ) -> None:
        source = b"def f : Nat \xe2\x86\x92 Nat\n|\n  0 => broken (\n\ndef after := 1\n"
        recovered = recover_lean(parser, source)
        assert _keeps_places(recovered.parsed, source)
        (after,) = [
            node
            for node in _declarations(recovered.tree.root_node)
            if lean_utils.lean_declaration_name(node) == "after"
        ]
        assert after.start_point[0] == 4


class TestEveryDeclarationKeyword:
    @pytest.mark.parametrize(
        "keyword",
        [b"def", b"theorem", b"lemma", b"abbrev", b"opaque", b"axiom", b"constant"],
    )
    def test_each_keyword_the_index_records_opens_a_declaration(
        self, keyword: bytes
    ) -> None:
        # What the indexer records as a declaration, the recovery counts:
        # one it did not would be lost with no warning.
        source = keyword + b" c : Nat\n"
        (command,) = commands(source, code_mask(source))
        assert command.keyword == 0

    def test_a_swallowed_constant_is_counted_and_won_back(self, parser: Parser) -> None:
        # The empty `where` takes the command under it for a field: as
        # written, both declarations are lost, and both are counted.
        source = b"instance : Foo Bar where\n\n\nconstant c : Nat\n"
        assert lost_lean_declarations(source, parser.parse(source).root_node) == 2
        recovered = recover_lean(parser, source)
        assert "c" in _top_level_names(recovered.tree.root_node)
        assert lost_lean_declarations(source, recovered.tree.root_node) == 0

    @pytest.mark.parametrize(
        "source", [b"#eval constantly 1\n", b"constants := 1\n", b"#check constant\n"]
    )
    def test_a_word_that_only_starts_like_constant_declares_nothing(
        self, source: bytes
    ) -> None:
        (command,) = commands(source, code_mask(source))
        assert command.keyword is None


class TestModifiersTheGrammarLacks:
    def test_a_nonrec_declaration_is_kept(self, parser: Parser) -> None:
        source = (
            b"nonrec theorem Equiv.rfl : Equiv self a a := rfl\n"
            b"nonrec theorem Equiv.symm : Equiv self a b := .symm\n\n"
            b"theorem after : True := trivial\n"
        )
        assert parser.parse(source).root_node.has_error
        recovered = recover_lean(parser, source)
        assert _top_level_names(recovered.tree.root_node) == [
            "Equiv.rfl",
            "Equiv.symm",
            "after",
        ]
        assert lost_lean_declarations(source, recovered.tree.root_node) == 0
        # Only the word the grammar lacks is blanked; the rest is as written.
        assert recovered.parsed.splitlines()[0] == (
            b"       theorem Equiv.rfl : Equiv self a a := rfl"
        )

    def test_a_name_that_is_nonrec_is_left_alone(self, parser: Parser) -> None:
        # Negative: `nonrec` as a name, or in one, is no modifier.
        source = b"def nonrec := 1\n\ndef nonrecursive := nonrec\n"
        recovered = recover_lean(parser, source)
        assert recovered.parsed is source
        assert _top_level_names(recovered.tree.root_node) == [
            "nonrec",
            "nonrecursive",
        ]


class TestLostDeclarations:
    def test_a_recovered_file_has_lost_nothing(self, parser: Parser) -> None:
        for source in (EMPTY_WHERE, ODD_ATTRIBUTE, TERMINATION, MUTUAL):
            encoded = source.encode()
            root = recover_lean(parser, encoded).tree.root_node
            assert lost_lean_declarations(encoded, root) == 0

    def test_the_plain_parse_is_counted_short(self, parser: Parser) -> None:
        encoded = MUTUAL.encode()
        assert lost_lean_declarations(encoded, parser.parse(encoded).root_node) == 3

    def test_a_bare_keyword_takes_the_next_declaration_without_any_error(
        self, parser: Parser
    ) -> None:
        # What makes this worth a rule of its own: nothing in the tree says
        # anything went wrong.
        root = parser.parse(b"def\n\ndef after := 2\n").root_node
        assert not root.has_error
        assert _top_level_names(root) == ["def"]

    def test_a_declaration_read_past_its_command_is_not_counted_as_held(
        self, parser: Parser
    ) -> None:
        # The plain parse has one definition, named `def`: neither command's
        # declaration is in it.
        source = b"def\n\ndef after := 2\n"
        root = parser.parse(source).root_node
        assert not root.has_error
        assert lost_lean_declarations(source, root) == 2

    def test_a_clean_file_has_lost_nothing(self, parser: Parser) -> None:
        source = b"def a := 1\n"
        assert lost_lean_declarations(source, parser.parse(source).root_node) == 0


class TestEntryPoints:
    def test_parse_lean_is_the_recovered_tree(self, parser: Parser) -> None:
        root = parse_lean(parser, MUTUAL.encode()).root_node
        assert _top_level_names(root) == ["even", "odd", "after"]

    def test_the_indexers_parser_recovers_lean(self, parser: Parser) -> None:
        # Every pass that parses a file goes through this one function, so
        # every pass reads the same tree.
        tree = parse_with_preproc_recovery(
            parser, MUTUAL.encode(), cs.SupportedLanguage.LEAN
        )
        assert _top_level_names(tree.root_node) == ["even", "odd", "after"]

    def test_another_language_is_not_recovered_as_lean(self) -> None:
        from codebase_rag.parser_loader import load_parsers

        parsers, _ = load_parsers()
        python = parsers[cs.SupportedLanguage.PYTHON]
        source = b"mutual\n  def even(n):\n    return n\nend\n"
        tree = parse_with_preproc_recovery(python, source, cs.SupportedLanguage.PYTHON)
        assert tree.root_node.text == parser_text(python, source)


def parser_text(parser: Parser, source: bytes) -> bytes | None:
    return parser.parse(source).root_node.text
