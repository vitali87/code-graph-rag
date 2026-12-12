"""What an edit of a Go file may have moved at its call sites
(`go_call_sites.py`, issue #3781).

Go has no interface fingerprint, so a sync reads an edited Go file against
what the graph kept of it: each function's anchor hash, and the functions
its code named as values. Only the calls of a function whose code moved are
read, and of their arguments only those that can name a function of the
project; a function of another file the file no longer writes may have been
a callback it handed on.
"""

from __future__ import annotations

import pytest
from tree_sitter import Node

from codebase_rag import constants as cs
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.anchor_hash import anchor_hash
from codebase_rag.parsers.go_call_sites import (
    MovedArgument,
    dropped_values,
    moved_arguments,
)

_IMPORTS = (
    'package q\n\nimport (\n\t"fmt"\n\t"strings"\n\n'
    '\t"example.com/m/p"\n\tpp "example.com/m/p"\n\t"example.com/vendor/ext"\n)\n\n'
)
_MODULE = "example.com/m/"
_SITE = _IMPORTS + "func Main() int {\n\treturn p.Apply(p.A)\n}\n"


def _root(source: str) -> Node:
    queries = load_parsers()[1]
    if cs.SupportedLanguage.GO not in queries:
        pytest.skip("go parser not available")
    parser = queries[cs.SupportedLanguage.GO][cs.KEY_PARSER]
    return parser.parse(source.encode(cs.ENCODING_UTF8)).root_node


def _hashes(source: str) -> set[str]:
    return {
        anchor_hash(node)
        for node in _root(source).named_children
        if node.type in (cs.TS_GO_FUNCTION_DECLARATION, cs.TS_GO_METHOD_DECLARATION)
    }


def _in_project(path: str) -> bool:
    return path.startswith(_MODULE)


def _moved(before: str, after: str) -> list[MovedArgument]:
    return list(moved_arguments(_root(after), _hashes(before), _in_project))


@pytest.mark.parametrize(
    "after",
    [
        _SITE + "\n// edited\n",
        _SITE.replace("func Main", "// Main hands p.B on.\nfunc Main"),
        _SITE.replace("return p.Apply(p.A)", "return p.Apply(\n\t\tp.A,\n\t)"),
        _SITE + "\nfunc Other() {}\n",
    ],
    ids=["comment", "comment_naming_another", "layout", "a_function_with_no_call"],
)
def test_a_function_whose_code_holds_hands_on_nothing_anew(after: str) -> None:
    assert _moved(_SITE, after) == []


def test_a_moved_function_hands_on_a_member_of_a_project_package() -> None:
    after = _SITE.replace("p.Apply(p.A)", "pp.Apply(pp.B)")

    assert _moved(_SITE, after) == [MovedArgument("Apply", 0, "B", False)]


def test_a_moved_function_hands_on_a_name_it_does_not_bind() -> None:
    before = _IMPORTS + "func h() int { return 1 }\n\nfunc Main() {}\n"
    after = before.replace(
        "func Main() {}", "func Main() int {\n\treturn p.Apply(h)\n}"
    )

    assert _moved(before, after) == [MovedArgument("Apply", 0, "h", True)]


@pytest.mark.parametrize(
    "body",
    [
        "func Main(h func() int) int {\n\treturn p.Apply(h)\n}\n",
        "func Main() int {\n\th := p.A\n\treturn p.Apply(h)\n}\n",
        "func Main() int {\n\tvar h = p.A\n\treturn p.Apply(h)\n}\n",
        "func Main(hs []func() int) int {\n\tfor _, h := range hs {\n"
        "\t\tp.Apply(h)\n\t}\n\treturn 0\n}\n",
        "func Main() int {\n\treturn p.Apply(server.Handle)\n}\n",
        "func Main() int {\n\tfmt.Println(p.A)\n\treturn 0\n}\n",
        "func Main() int {\n\treturn p.Apply(strings.ToUpper)\n}\n",
        "func Main() int {\n\treturn p.Apply(ext.Handle)\n}\n",
        "func Main() int {\n\treturn ext.Apply(p.A)\n}\n",
        "func Main() int {\n\treturn p.Apply(func() int { return 2 })\n}\n",
    ],
    ids=[
        "parameter",
        "local",
        "var",
        "range",
        "method_value",
        "standard_library_callee",
        "standard_library_member",
        "outside_member",
        "outside_callee",
        "literal",
    ],
)
def test_a_moved_function_hands_on_no_function_of_the_project(body: str) -> None:
    assert _moved(_SITE, _IMPORTS + body) == []


def test_a_project_package_is_the_projects_whatever_its_path() -> None:
    # A module path need not name a host (`module app`): the repository's
    # go.mod files say which imports are the project's.
    before = (
        'package q\n\nimport "app/p"\n\nfunc Main() int {\n\treturn p.Apply(p.A)\n}\n'
    )
    after = before.replace("p.Apply(p.A)", "p.Apply(p.B)")

    found = moved_arguments(
        _root(after), _hashes(before), lambda path: path.startswith("app/")
    )

    assert found == (MovedArgument("Apply", 0, "B", False),)


def test_an_argument_keeps_the_position_the_call_pass_counts() -> None:
    # A comment between arguments counts as `callable_flow_scope._arguments`
    # counts it.
    after = _SITE.replace("p.Apply(p.A)", "p.Apply(1, /* then */ p.B)")

    assert _moved(_SITE, after) == [MovedArgument("Apply", 2, "B", False)]


_VALUES = {("p/p.go", "A"), ("q/q.go", "local")}


@pytest.mark.parametrize(
    ("source", "dropped"),
    [
        ("return p.Apply(nil) + local()", {("p/p.go", "A")}),
        ("return p.Apply(nil) // was p.A", set()),
        ("return p.Apply(p.A)", set()),
    ],
    ids=["gone", "left_in_a_comment", "still_written"],
)
def test_a_function_of_another_file_no_longer_written_is_dropped(
    source: str, dropped: set[tuple[str, str]]
) -> None:
    written = f"package q\n\nfunc Main() int {{\n\t{source}\n}}\n"

    assert dropped_values("q/q.go", written.encode(), _VALUES) == dropped


def test_a_function_of_its_own_file_is_never_dropped() -> None:
    assert dropped_values("q/q.go", b"package q\n", {("q/q.go", "local")}) == set()
