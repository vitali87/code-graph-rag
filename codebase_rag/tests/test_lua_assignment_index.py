"""A file's assignments are read once, not once per name read in it.

Whether a Lua name reads a function or a value is decided by the last
assignment before the read. Each read of a file's own locals walked the whole
file to find it: half of the samples of Neovim's index.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import SupportsIndex

import pytest
from tree_sitter import Node, Parser

from codebase_rag import constants as cs
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.lua import utils as lua_utils

_FUNCTION = "function() return 1 end"


@pytest.fixture
def parser() -> Parser:
    parsers, _ = load_parsers()
    return parsers[cs.SupportedLanguage.LUA]


def _root(parser: Parser, source: str) -> Node:
    root = parser.parse(source.encode(cs.ENCODING_UTF8)).root_node
    assert not root.has_error
    return root


def _shown(root: Node) -> list[Node]:
    """The argument of every `show(...)` call, in source order."""
    found: list[Node] = []
    stack = [root]
    while stack:
        node = stack.pop()
        if node.type == cs.TS_LUA_FUNCTION_CALL:
            callee = node.child_by_field_name(cs.FIELD_NAME)
            arguments = node.child_by_field_name(cs.FIELD_ARGUMENTS)
            if callee is not None and callee.text == b"show" and arguments is not None:
                found.extend(arguments.named_children)
        stack.extend(reversed(node.named_children))
    return found


def _values(parser: Parser, source: str) -> list[bool]:
    return [lua_utils.is_local_value(node) for node in _shown(_root(parser, source))]


def _in_a_row(reads: int) -> str:
    source = 'local view = "home"\n'
    for number in range(reads):
        source += f"view = make({number})\nshow(view)\n"
    return source


def _nested(reads: int) -> str:
    block = 'do\nlocal view = "home"\nview = make()\nshow(view)\n'
    return block * reads + "end\n" * reads


def _apart(reads: int) -> str:
    return 'do\nlocal view = "home"\nview = make()\nshow(view)\nend\n' * reads


def _after_others(reads: int) -> str:
    others = 'do\nlocal view = "home"\nview = make()\nend\n' * reads
    return others + 'do\nlocal view = "home"\nshow(view)\nend\n' * reads


def _assignments_read(
    parser: Parser, source: str, monkeypatch: pytest.MonkeyPatch
) -> int:
    shown = _shown(_root(parser, source))
    pairs = lua_utils._name_value_pairs
    read = 0

    def counting(assignment: Node) -> list[tuple[Node, Node | None]]:
        nonlocal read
        read += 1
        return pairs(assignment)

    with monkeypatch.context() as patch:
        patch.setattr(lua_utils, "_name_value_pairs", counting)
        assert all(lua_utils.is_local_value(node) for node in shown)
    return read


@pytest.mark.parametrize("source", [_in_a_row, _nested])
def test_work_grows_with_the_reads_and_not_their_square(
    parser: Parser, monkeypatch: pytest.MonkeyPatch, source: Callable[[int], str]
) -> None:
    few = _assignments_read(parser, source(20), monkeypatch)
    many = _assignments_read(parser, source(80), monkeypatch)
    assert few > 0
    assert many < 5 * few


class _Counted(tuple[lua_utils.Assignment, ...]):
    """A name's assignments, counting each one a search looks at."""

    looked_at = 0

    def __getitem__(self, index: SupportsIndex) -> lua_utils.Assignment:
        type(self).looked_at += 1
        return super().__getitem__(index)


def _assignments_looked_at(
    parser: Parser, source: str, monkeypatch: pytest.MonkeyPatch
) -> int:
    root = _root(parser, source)
    counted = {
        name: _Counted(assignments)
        for name, assignments in lua_utils._assignments_in(root).items()
    }

    def listed(_: Node) -> Mapping[str, _Counted]:
        return counted

    _Counted.looked_at = 0
    with monkeypatch.context() as patch:
        patch.setattr(lua_utils, "_assignments_in", listed)
        assert all(lua_utils.is_local_value(node) for node in _shown(root))
    return _Counted.looked_at


@pytest.mark.parametrize("source", [_in_a_row, _nested, _apart, _after_others])
def test_a_read_looks_at_no_assignment_far_from_it(
    parser: Parser, monkeypatch: pytest.MonkeyPatch, source: Callable[[int], str]
) -> None:
    few = _assignments_looked_at(parser, source(20), monkeypatch)
    many = _assignments_looked_at(parser, source(80), monkeypatch)
    assert few > 0
    # Four times the reads, each a little deeper into the list: 16 times the
    # work would be every read passing every assignment on one side of it.
    assert many < 8 * few


def test_an_assignment_does_not_decide_the_name_it_starts_with(parser: Parser) -> None:
    root = _root(parser, f'local view = "a"\nview = {_FUNCTION}\nshow(view)\n')
    assigned = root.named_children[1]
    target = assigned.named_descendant_for_byte_range(
        assigned.start_byte, assigned.start_byte + len("view")
    )
    assert target is not None
    assert target.type == cs.TS_IDENTIFIER
    assert lua_utils.is_local_value(target)


def test_the_last_assignment_before_each_read_decides(parser: Parser) -> None:
    source = f"""
local view = "home"
show(view)
view = {_FUNCTION}
show(view)
view = "text"
show(view)
function view() return 2 end
show(view)
"""
    assert _values(parser, source) == [True, False, True, False]


def test_an_assignment_after_the_read_does_not_count(parser: Parser) -> None:
    assert _values(parser, f'local view = "a"\nshow(view)\nview = {_FUNCTION}\n') == [
        True
    ]


def test_an_assignment_before_the_local_does_not_count(parser: Parser) -> None:
    source = f'view = {_FUNCTION}\nlocal view = "a"\nshow(view)\n'
    assert _values(parser, source) == [True]


def test_an_assignment_to_a_nested_local_does_not_count(parser: Parser) -> None:
    source = f"""
local view = "a"
do
  local view = "b"
  view = {_FUNCTION}
  show(view)
end
show(view)
"""
    assert _values(parser, source) == [False, True]


def test_a_skipped_nested_assignment_leaves_the_one_before_it(parser: Parser) -> None:
    source = f"""
local view = "a"
view = {_FUNCTION}
local function draw(view) view = "b" end
show(view)
"""
    assert _values(parser, source) == [False]


def test_an_assignment_to_another_name_does_not_count(parser: Parser) -> None:
    source = f'local view, page = "a", "b"\npage = {_FUNCTION}\nshow(view)\nshow(page)'
    assert _values(parser, source) == [True, False]


def test_each_name_of_one_assignment_takes_its_own_value(parser: Parser) -> None:
    source = f'local a, b\na, b = {_FUNCTION}, "text"\nshow(a)\nshow(b)\n'
    assert _values(parser, source) == [False, True]


def test_an_answer_never_passes_to_another_tree(parser: Parser) -> None:
    before = _root(parser, f'local view = "a"\nview = {_FUNCTION}\nshow(view)\n')
    assert [lua_utils.is_local_value(node) for node in _shown(before)] == [False]
    # The same nodes at the same places in a re-parse of the edited file.
    text = '"' + "x" * (len(_FUNCTION) - 2) + '"'
    after = _root(parser, f'local view = "a"\nview = {text}\nshow(view)\n')
    assert [lua_utils.is_local_value(node) for node in _shown(after)] == [True]
    assert [lua_utils.is_local_value(node) for node in _shown(before)] == [False]
