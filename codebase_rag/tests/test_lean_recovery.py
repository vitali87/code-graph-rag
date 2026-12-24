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
from codebase_rag.parsers.lean import utils as lean_utils
from codebase_rag.parsers.lean.recovery import (
    lost_lean_declarations,
    parse_lean,
    recover_lean,
)

DECLARATIONS = frozenset(
    {*cs.LEAN_FUNCTION_DEFINITION_TYPES, *cs.LEAN_TYPE_DEFINITION_TYPES}
)

EMPTY_WHERE = (
    "instance : Foo Bar where\n\n\n"
    "instance : Baz Qux where\n  x := 1\n\n"
    "def after := 1\n"
)
ODD_ATTRIBUTE = (
    "@[simp, grind =] theorem first : True := trivial\n\n"
    "theorem second : True := trivial\n"
)
TERMINATION = (
    "def countdown (n : Nat) : Nat :=\n"
    "  if n = 0 then 0 else countdown (n - 1)\n"
    "termination_by n\ndecreasing_by omega\n\n"
    "def after := 1\n"
)
MUTUAL = (
    "mutual\n"
    "  def even : Nat → Bool\n    | 0 => true\n    | n + 1 => odd n\n"
    "  def odd : Nat → Bool\n    | 0 => false\n    | n + 1 => even n\n"
    "end\n\n"
    "def after := 1\n"
)
SPACED = (
    "def a : IO Unit := do\n  logInfo 1\n  \n/-- Doc of b. -/\n@[simp] def b := 1\n"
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


def _ancestors(node: Node) -> list[Node]:
    found: list[Node] = []
    current = node.parent
    while current is not None:
        found.append(current)
        current = current.parent
    return found


def _top_level_names(root: Node) -> list[str | None]:
    return [
        lean_utils.lean_declaration_name(node)
        for node in _declarations(root)
        if not any(
            ancestor.is_named and ancestor.type in DECLARATIONS
            for ancestor in _ancestors(node)
        )
    ]


def _places(data: bytes) -> dict[int, tuple[int, int]]:
    places: dict[int, tuple[int, int]] = {}
    row = line_start = 0
    for index, byte in enumerate(data):
        if byte == 0x0A:
            row, line_start = row + 1, index + 1
        elif byte not in b" \t\r":
            places[index] = (row, index - line_start)
    return places


def _line_and_column(data: bytes, index: int) -> tuple[int, int]:
    return data.count(b"\n", 0, index), index - (data.rfind(b"\n", 0, index) + 1)


def _keeps_places(parsed: bytes, source: bytes) -> bool:
    written = _places(parsed)
    lines = {index: _line_and_column(source, index) for index in written}
    return (
        len(parsed) == len(source)
        and parsed.count(b"\n") == source.count(b"\n")
        and parsed.count(b"\r") == source.count(b"\r")
        and written == lines
    )


def _top_level(root: Node) -> list[tuple[str, int, int]]:
    return [
        (child.type, child.start_point[0], child.end_point[0])
        for child in root.children
        if child.is_named
    ]


class TestRecoveredDeclarations:
    def test_empty_where_odd_attribute_termination_and_mutual_recover(
        self, parser: Parser
    ) -> None:
        assert _top_level_names(
            recover_lean(parser, EMPTY_WHERE.encode()).tree.root_node
        ) == [
            "instFooBar",
            "instBazQux",
            "after",
        ]
        assert _top_level_names(
            recover_lean(parser, ODD_ATTRIBUTE.encode()).tree.root_node
        ) == [
            "first",
            "second",
        ]
        assert _top_level_names(
            recover_lean(parser, TERMINATION.encode()).tree.root_node
        ) == [
            "countdown",
            "after",
        ]
        assert _top_level_names(
            recover_lean(parser, MUTUAL.encode()).tree.root_node
        ) == [
            "even",
            "odd",
            "after",
        ]

    def test_namespaces_and_unreadable_body_keep_headers_and_scopes(
        self, parser: Parser
    ) -> None:
        ns_source = (
            "namespace Geo\n\n" + EMPTY_WHERE + "\nend Geo\n\ndef outside := 0\n"
        )
        assert _top_level_names(
            recover_lean(parser, ns_source.encode()).tree.root_node
        ) == [
            "Geo.instFooBar",
            "Geo.instBazQux",
            "Geo.after",
            "outside",
        ]
        broken_body = (
            "def broken (x : Nat) : Nat :=\n"
            "  x %%% [| nonsense |] ⟪⟫ @@ 3\n\n"
            "protected def after (y : Nat) : Nat := y\n"
        )
        root = recover_lean(parser, broken_body.encode()).tree.root_node
        assert _top_level_names(root) == ["broken", "after"]
        broken = _declarations(root)[0]
        assert broken.child_by_field_name("binders") is not None
        assert (broken.start_point[0], broken.end_point[0]) == (0, 1)


class TestPositions:
    def test_recovered_copy_preserves_byte_length_lines_and_crlf(
        self, parser: Parser
    ) -> None:
        for source in (EMPTY_WHERE, ODD_ATTRIBUTE, TERMINATION, MUTUAL):
            encoded = source.encode()
            recovered = recover_lean(parser, encoded)
            assert recovered.parsed != encoded
            assert _keeps_places(recovered.parsed, encoded)
            assert lost_lean_declarations(encoded, recovered.tree.root_node) == 0
        crlf = EMPTY_WHERE.replace("\n", "\r\n").encode()
        assert _keeps_places(recover_lean(parser, crlf).parsed, crlf)


class TestBlankLinesAndNestedComments:
    def test_spaced_blank_line_closes_block_and_nested_comments_stay_commented(
        self, parser: Parser
    ) -> None:
        encoded = SPACED.encode()
        recovered = recover_lean(parser, encoded)
        assert _top_level(recovered.tree.root_node) == [
            ("definition", 0, 1),
            ("comment", 3, 3),
            ("declaration", 4, 4),
        ]
        nested = (
            "/- outer\n  /- inner -/\n  def commented_out := 1\n-/\ndef real := 2\n"
        )
        assert _top_level_names(
            recover_lean(parser, nested.encode()).tree.root_node
        ) == ["real"]


class TestEntryPoints:
    def test_parse_lean_and_preproc_recovery_entry_points(self, parser: Parser) -> None:
        assert _top_level_names(parse_lean(parser, MUTUAL.encode()).root_node) == [
            "even",
            "odd",
            "after",
        ]
        tree = parse_with_preproc_recovery(
            parser, MUTUAL.encode(), cs.SupportedLanguage.LEAN
        )
        assert _top_level_names(tree.root_node) == ["even", "odd", "after"]
        # Non-UTF8 input does not crash; lost declarations on unparseable bare keywords counted.
        recover_lean(parser, b"def \xff\xfe := 1\n")
        bare = b"def\n\ndef after := 2\n"
        assert lost_lean_declarations(bare, parser.parse(bare).root_node) == 2

    def test_another_language_is_not_recovered_as_lean(self) -> None:
        from codebase_rag.parser_loader import load_parsers

        parsers, _ = load_parsers()
        python = parsers[cs.SupportedLanguage.PYTHON]
        source = b"mutual\n  def even(n):\n    return n\nend\n"
        tree = parse_with_preproc_recovery(python, source, cs.SupportedLanguage.PYTHON)
        assert tree.root_node.text == python.parse(source).root_node.text
