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


def _newlines(data: bytes) -> list[int]:
    return [index for index, byte in enumerate(data) if byte in b"\r\n"]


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
        # The body, and so the recursive call in it, is still there.
        assert lines[:2] == TERMINATION.splitlines()[:2]
        assert lines[2].strip() == "" and lines[3].strip() == ""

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
        assert lean_utils.lean_scope_at(first).opened == ("Foo",)
        assert lean_utils.lean_scope_at(second).opened == ()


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
        assert _newlines(recovered.parsed) == _newlines(encoded)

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
        assert _newlines(recovered.parsed) == _newlines(source)
        assert _top_level_names(recovered.tree.root_node) == [
            "instFooBar",
            "instBazQux",
            "after",
        ]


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
        assert _newlines(recovered.parsed) == _newlines(source)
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
        assert _newlines(recovered.parsed) == _newlines(source)

    def test_a_copy_that_finds_no_more_is_not_used(self, parser: Parser) -> None:
        # Nothing here is a declaration, so there is nothing to win back and
        # the file is parsed as written, errors and all.
        source = b'macro "x" : tactic => `(tactic| skip)\n\nnamespace A\nend A\n'
        recovered = recover_lean(parser, source)
        assert recovered.parsed is source


class TestLostDeclarations:
    def test_a_recovered_file_has_lost_nothing(self, parser: Parser) -> None:
        for source in (EMPTY_WHERE, ODD_ATTRIBUTE, TERMINATION, MUTUAL):
            encoded = source.encode()
            root = recover_lean(parser, encoded).tree.root_node
            assert lost_lean_declarations(encoded, root) == 0

    def test_the_plain_parse_is_counted_short(self, parser: Parser) -> None:
        encoded = MUTUAL.encode()
        assert lost_lean_declarations(encoded, parser.parse(encoded).root_node) == 3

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
