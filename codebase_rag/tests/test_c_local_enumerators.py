"""The enumeration constants a C function body declares before a use of a name.

There the name is a constant, not a function of that name, so a call argument
or a stored value spelled the same references nothing.
"""

from __future__ import annotations

import sys
from collections.abc import Iterator

import pytest
from tree_sitter import Node

from codebase_rag import constants as cs
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.cpp.function_values import local_enumerator_names

SCOPES = """\
enum { FILE_WIDE };
int f(int (*before)(int)) {
  enum { TOP };
  { enum { SIBLING }; use(in_sibling); }
  if (before) {
    enum { INNER, SECOND } chosen = pick(in_declaration);
    use(in_block);
    enum { LATER };
  }
  use(after_block);
  enum { LAST };
}
int g(void) { use(in_other_function); }
int table[] = { at_file_scope };
"""


@pytest.fixture(scope="module")
def root() -> Node:
    return _parse(SCOPES)


def _parse(source: str) -> Node:
    parsers, _ = load_parsers()
    if cs.SupportedLanguage.C not in parsers:
        pytest.skip("the C grammar is not installed")
    return parsers[cs.SupportedLanguage.C].parse(source.encode()).root_node


def _identifiers(root: Node) -> Iterator[Node]:
    stack = [root]
    while stack:
        node = stack.pop()
        if node.type == cs.TS_IDENTIFIER:
            yield node
        stack.extend(node.children)


def _named(root: Node, name: str) -> Node:
    found = [n for n in _identifiers(root) if n.text == name.encode()]
    assert len(found) == 1, name
    return found[0]


@pytest.mark.parametrize(
    ("use", "declared"),
    [
        ("in_sibling", {"TOP", "SIBLING"}),
        ("in_declaration", {"TOP", "INNER", "SECOND"}),
        ("in_block", {"TOP", "INNER", "SECOND"}),
        ("after_block", {"TOP"}),
    ],
)
def test_constants_of_the_blocks_around_a_use_are_seen(
    root: Node, use: str, declared: set[str]
) -> None:
    assert local_enumerator_names(_named(root, use)) == declared


@pytest.mark.parametrize("use", ["in_other_function", "at_file_scope"])
def test_another_functions_constants_and_the_files_are_not_local(
    root: Node, use: str
) -> None:
    assert local_enumerator_names(_named(root, use)) == set()


def _calls_to_look_up_every_use(source: str, uses: int) -> int:
    nodes = [n for n in _identifiers(_parse(source)) if n.text == b"used"]
    assert len(nodes) == uses
    calls: list[str] = []
    previous = sys.getprofile()
    sys.setprofile(lambda _frame, event, _arg: calls.append(event))
    try:
        for node in nodes:
            local_enumerator_names(node)
    finally:
        sys.setprofile(previous)
    return len(calls)


@pytest.mark.parametrize(
    "source",
    [
        pytest.param("int f(void) {{ {} }}", id="in one function"),
        pytest.param("int table[] = {{ 0 }}; {}", id="at file scope"),
    ],
)
def test_work_grows_with_the_uses_and_not_their_square(source: str) -> None:
    statement = "g(used, 1 + 2 * 3);"
    few = _calls_to_look_up_every_use(source.format(statement * 50), 50)
    many = _calls_to_look_up_every_use(source.format(statement * 200), 200)
    assert many < 5 * few
