"""Positional-parameter extraction for arity diagnosis (issue #227).

`diagnose_arity` compares CPython's "takes N positional arguments" against
what the graph recorded, so the recorded list must contain POSITIONAL
parameters and nothing else. The receiver is kept rather than dropped because
CPython counts the bound receiver in the number it reports.
"""

from __future__ import annotations

import pytest
from tree_sitter import Node

from codebase_rag import constants as cs
from codebase_rag.language_spec import LANGUAGE_SPECS
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.utils import python_positional_parameter_names

PARSERS, _ = load_parsers()


def _py(code: str) -> Node:
    language = cs.SupportedLanguage.PYTHON
    if language not in PARSERS:
        pytest.skip("python parser not available")
    root = PARSERS[language].parse(code.encode()).root_node
    function_types = set(LANGUAGE_SPECS[language].function_node_types)
    stack = [root]
    while stack:
        node = stack.pop()
        if node.type in function_types:
            return node
        stack.extend(reversed(node.named_children))
    raise AssertionError(f"no function node in: {code}")


def test_positional_parameters_are_separated_from_the_rest() -> None:
    cases = [
        ("def f(a, b): pass", ["a", "b"]),
        ("def m(self, a): pass", ["self", "a"]),
        ("def only_kw(*, a): pass", []),
        ("def f(a, *, b): pass", ["a"]),
        ("def f(a, *args, b): pass", ["a"]),
        ("def f(a, **kw): pass", ["a"]),
        ("def f(a, /, b): pass", ["a", "b"]),
        ("def f(a: int, b: str = 'x', c=1): pass", ["a", "b", "c"]),
        ("def f(): pass", []),
    ]
    for code, expected in cases:
        assert python_positional_parameter_names(_py(code)) == expected, code


def test_declared_count_matches_cpython_reported_arity() -> None:
    cases = [
        ("def f(a, b): pass", "f(1, 2, 3)"),
        ("def f(a, /, b): pass", "f(1, 2, 3)"),
        ("def only_kw(*, a): pass", "only_kw(1)"),
        ("class C:\n    def m(self, a): pass", "C().m(1, 2)"),
    ]
    for source, call in cases:
        namespace: dict[str, object] = {}
        exec(compile(source, "<fixture>", "exec"), namespace)
        try:
            exec(compile(call, "<fixture>", "exec"), namespace)
        except TypeError as exc:
            message = str(exc)
        else:
            raise AssertionError(f"{call} did not raise TypeError")

        reported = int(message.split("takes ")[1].split(" positional", maxsplit=1)[0])
        declared = python_positional_parameter_names(_py(source))
        assert len(declared) == reported, f"{message} vs {declared}"
