"""What is in force at a place of a PHP file is read once, not for every name.

A class name is resolved with the `namespace` and the `use` imports before it.
Each name used to read all of them again, and each call on a parameter searched
the function's whole body for an assignment to it.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from functools import partial
from types import FrameType

import pytest
from tree_sitter import Node

from codebase_rag import constants as cs
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.php import class_names


def _root(source: str) -> Node:
    parsers, _queries = load_parsers()
    if cs.SupportedLanguage.PHP not in parsers:
        pytest.skip("php parser not available")
    return (
        parsers[cs.SupportedLanguage.PHP].parse(f"<?php\n{source}".encode()).root_node
    )


def _all(root: Node, kind: str) -> list[Node]:
    """The nodes of a kind, in source order."""
    found, stack = [], [root]
    while stack:
        node = stack.pop()
        if node.type == kind:
            found.append(node)
        stack.extend(reversed(node.children))
    return found


def _lines_run(work: Callable[[], None]) -> int:
    """Lines of `class_names` that `work` runs."""
    run = 0

    def count(frame: FrameType, event: str, _arg: str | None) -> Callable | None:
        nonlocal run
        if frame.f_code.co_filename != class_names.__file__:
            return None
        if event == "line":
            run += 1
        return count

    before = sys.gettrace()
    sys.settrace(count)
    try:
        work()
    finally:
        sys.settrace(before)
    return run


def _built(source: str) -> list[str | None]:
    """The class each `new` of `source` builds, in source order."""
    return [
        "\\".join(path) if path is not None else None
        for path in map(
            class_names.new_expression_class_path,
            _all(_root(source), cs.TS_PHP_OBJECT_CREATION_EXPRESSION),
        )
    ]


def _cost_of_forty_names(uses: int) -> int:
    lines = []
    for names in (10, 50):
        source = "namespace App;\n" + "\n".join(
            [f"use Lib\\C{i};" for i in range(uses)] + ["new C0();"] * names
        )
        news = _all(_root(source), cs.TS_PHP_OBJECT_CREATION_EXPRESSION)
        assert len(news) == names, "fixture guard"
        lines.append(_lines_run(partial(_resolve_all, news)))
    return lines[1] - lines[0]


def _resolve_all(news: list[Node]) -> None:
    for new in news:
        assert class_names.new_expression_class_path(new) == ("Lib", "C0")


def test_a_name_costs_no_more_among_more_imports() -> None:
    few = _cost_of_forty_names(5)
    many = _cost_of_forty_names(50)

    assert many < few * 1.2, (
        f"40 names run {few} lines among 5 imports and {many} among 50"
    )


def _cost_of_forty_reads(assignments: int) -> int:
    lines = []
    for reads in (10, 50):
        source = "function f($p) {\n" + "\n".join(
            [f"$v{i} = {i};" for i in range(assignments)]
            + ["$p->go();"] * reads
            + ["}"]
        )
        root = _root(source)
        function = _all(root, cs.TS_PHP_FUNCTION_DEFINITION)[0]
        calls = _all(root, "member_call_expression")
        assert len(calls) == reads, "fixture guard"
        lines.append(_lines_run(partial(_none_rebound, function, calls)))
    return lines[1] - lines[0]


def _none_rebound(function: Node, calls: list[Node]) -> None:
    for call in calls:
        variable = call.child_by_field_name(cs.FIELD_OBJECT)
        assert variable is not None
        assert not class_names.variable_rebound(function, variable)


def test_a_parameter_costs_no_more_among_more_assignments() -> None:
    few = _cost_of_forty_reads(5)
    many = _cost_of_forty_reads(50)

    assert many < few * 1.2, (
        f"40 reads run {few} lines among 5 assignments and {many} among 50"
    )


def test_an_import_reaches_only_what_is_after_it() -> None:
    assert _built("namespace App;\nnew Box();\nuse Lib\\Box;\nnew Box();") == [
        "App\\Box",
        "Lib\\Box",
    ]


def test_an_import_ends_with_its_namespace() -> None:
    source = (
        "namespace A;\nuse Lib\\Box;\nnew Box();\nnamespace B;\nnew Box();\n"
        "use Other\\Box;\nnew Box();"
    )

    assert _built(source) == ["Lib\\Box", "B\\Box", "Other\\Box"]


def test_an_import_does_not_leave_its_braces() -> None:
    source = (
        "namespace A { use Lib\\Box; new Box(); }\n"
        "namespace B { new Box(); }\n"
        "namespace { new Box(); }\n"
    )

    assert _built(source) == ["Lib\\Box", "B\\Box", "Box"]


def test_a_function_import_names_no_class_and_a_class_import_no_function() -> None:
    root = _root("namespace A;\nuse Lib\\{Box, function box};\nnew Box();\nbox();\n")
    new = _all(root, cs.TS_PHP_OBJECT_CREATION_EXPRESSION)[0]
    call = _all(root, cs.TS_PHP_FUNCTION_CALL_EXPRESSION)[0]

    assert class_names.new_expression_class_path(new) == ("Lib", "Box")
    assert class_names.function_paths(call) == [("Lib", "box")]
    root = _root("namespace A;\nuse Lib\\Box;\nbox();\n")
    call = _all(root, cs.TS_PHP_FUNCTION_CALL_EXPRESSION)[0]
    assert class_names.function_paths(call) == [("A", "box"), ("box",)]


def test_an_edit_that_moves_nothing_is_read_again() -> None:
    assert _built("use Lib\\Box;\nnew Box();") == ["Lib\\Box"]
    assert _built("use Bil\\Box;\nnew Box();") == ["Bil\\Box"]


@pytest.mark.parametrize(
    ("body", "rebound"),
    [
        ("$p->go();", False),
        ("$q = 1; $p->go();", False),
        ("$p = 1; $p->go();", True),
        ("foreach ($rows as $p) { $p->go(); }", True),
        # The closure's own `$p` is another variable.
        ("$f = function () { $p = 1; }; $p->go();", False),
        ("$f = function () use (&$p) { $p = 1; }; $p->go();", True),
    ],
)
def test_only_a_variable_the_body_binds_again_is_rebound(
    body: str, rebound: bool
) -> None:
    root = _root(f"function f($p, $rows) {{ {body} }}\nfunction g($p) {{ $p = 1; }}")
    call = _all(root, "member_call_expression")[0]
    variable = call.child_by_field_name(cs.FIELD_OBJECT)
    assert variable is not None

    function = _all(root, cs.TS_PHP_FUNCTION_DEFINITION)[0]
    assert class_names.variable_rebound(function, variable) is rebound
