# Unit tests for the tree-sitter half of `change_signature` (issue #1533):
# reading a Python header, renaming a parameter in the body, binding a call
# site's arguments to the old parameters and rendering the new argument
# list. Each helper runs on a real tree-sitter parse of a small snippet.

from __future__ import annotations

import re
from collections.abc import Sequence

import pytest
import tree_sitter_python as tspython
from tree_sitter import Language, Node, Parser

from codebase_rag import constants as cs
from codebase_rag.editing.signature_bind import (
    _bind_arguments,
    _body_references,
    _definition_edits,
    _find_definition,
    _params_of,
    _render_arguments,
    _render_site,
    _take_receiver,
)
from codebase_rag.editing.signature_spec import (
    ParamSpec,
    SignatureRefused,
    SignatureSite,
    _Candidate,
    _Edit,
    _Header,
    _Source,
)

_PARSER = Parser(Language(tspython.language()))
PATH = "m.py"


def _root(code: str) -> tuple[Node, bytes]:
    source = code.encode()
    return _PARSER.parse(source).root_node, source


def _function(root: Node, name: str) -> Node:
    node = _find_definition(root, name, 1, root.end_point[0] + 1)
    assert node is not None
    return node


def _header(
    code: str, name: str = "f", label: cs.NodeLabel = cs.NodeLabel.FUNCTION
) -> _Header:
    root, source = _root(code)
    function = _function(root, name)
    params = function.child_by_field_name("parameters")
    assert params is not None
    specs = _params_of(params, source, name)
    receiver = _take_receiver(name, label, specs, function, source)
    return _Header(
        qn=f"m.{name}",
        path=PATH,
        span=(params.start_byte, params.end_byte),
        line=function.start_point[0] + 1,
        col=function.start_point[1],
        receiver=receiver,
        params=specs,
        function=function,
        source=source,
    )


def _apply(source: bytes, edits: list[_Edit]) -> str:
    out = bytearray(source)
    for edit in sorted(edits, key=lambda e: e.span[0], reverse=True):
        out[edit.span[0] : edit.span[1]] = edit.text.encode()
    return out.decode()


def _calls(root: Node) -> list[Node]:
    found: list[Node] = []
    stack = [root]
    while stack:
        node = stack.pop()
        if node.type == "call":
            found.append(node)
        stack.extend(reversed(node.children))
    return found


def _candidate(code: str, old: list[ParamSpec], nth: int = 0) -> _Candidate:
    root, source = _root(code)
    call = _calls(root)[nth]
    args = call.child_by_field_name("arguments")
    assert args is not None
    site = SignatureSite("call", PATH, call.start_point[0] + 1, 0, "m.g", "exact")
    return _Candidate(
        site,
        (args.start_byte, args.end_byte),
        source[args.start_byte : args.end_byte].decode(),
        _bind_arguments(args, source, old),
    )


def _p(name: str, default: bool = False) -> ParamSpec:
    return ParamSpec(name, f"{name}=0" if default else name, None, default)


# --- reading the header --------------------------------------------------------------


def test_params_are_read_as_plain_specs() -> None:
    header = _header("def f(a, b: int, c=1, d: str = 'x'):\n    pass\n")
    assert header.receiver is None
    assert header.params == [
        ParamSpec("a", "a", None, False),
        ParamSpec("b", "b: int", "int", False),
        ParamSpec("c", "c=1", None, True),
        ParamSpec("d", "d: str = 'x'", "str", True),
    ]


@pytest.mark.parametrize(
    ("params", "odd"),
    [
        ("a, *args", "*args"),
        ("a, **kw", "**kw"),
        ("a, *, k", "*"),
        ("a, /, b", "/"),
        ("*args: int", "*args: int"),
    ],
)
def test_non_plain_parameter_is_refused(params: str, odd: str) -> None:
    with pytest.raises(SignatureRefused, match=f"`{re.escape(odd)}` is not a plain"):
        _header(f"def f({params}):\n    pass\n")


def test_method_receiver_is_taken_off_the_params() -> None:
    code = "class C:\n    def f(self, a):\n        pass\n"
    header = _header(code, label=cs.NodeLabel.METHOD)
    assert header.receiver == "self"
    assert [p.name for p in header.params] == ["a"]


# --- the body --------------------------------------------------------------------


def test_body_references_are_the_parameter_uses() -> None:
    code = "def f(a):\n    x = a + obj.a\n    g(a=a)\n    return [v for v in a]\n"
    header = _header(code)
    spans = _body_references(header, "a", "z", ())
    renamed = _apply(header.source, [_Edit(PATH, s, "z") for s in spans])
    assert renamed == (
        "def f(a):\n    x = z + obj.a\n    g(a=z)\n    return [v for v in z]\n"
    )


def test_body_references_skip_pattern_labels() -> None:
    code = (
        "def f(a):\n"
        "    match g():\n"
        "        case Point(a=a):\n"
        "            return a\n"
        "        case Color.a:\n"
        "            return None\n"
        "        case [a, *_]:\n"
        "            return a\n"
    )
    header = _header(code)
    spans = _body_references(header, "a", "z", ())
    renamed = _apply(header.source, [_Edit(PATH, s, "z") for s in spans])
    assert renamed == (
        "def f(a):\n"
        "    match g():\n"
        "        case Point(a=z):\n"
        "            return z\n"
        "        case Color.a:\n"
        "            return None\n"
        "        case [z, *_]:\n"
        "            return z\n"
    )


# --- binding a call site ---------------------------------------------------------


OLD = [_p("a"), _p("b"), _p("c", default=True)]


def test_positional_and_keyword_arguments_bind_to_old_indexes() -> None:
    candidate = _candidate("g(1, c=3, b=2)\n", OLD)
    assert {i: (b.text, b.keyword, b.position) for i, b in candidate.bound.items()} == {
        0: ("1", False, 0),
        2: ("3", True, 1),
        1: ("2", True, 2),
    }


# --- rendering a call site -------------------------------------------------------


def _render(call: str, new: list[ParamSpec], sources: Sequence[_Source | None]) -> str:
    return _render_arguments(new, sources, _candidate(call, OLD).bound)


SWAP = [_p("b"), _p("a")]
SWAP_SOURCES = [_Source(index=1), _Source(index=0)]


@pytest.mark.parametrize(
    ("call", "rendered"),
    [
        ("g(1, 2)\n", "(2, 1)"),
        ("g(x, 'y')\n", "('y', x)"),
        ("g(-1, None)\n", "(None, -1)"),
    ],
)
def test_reordered_names_and_literals_stay_positional(call: str, rendered: str) -> None:
    assert _render(call, SWAP, SWAP_SOURCES) == rendered


@pytest.mark.parametrize(
    ("call", "rendered"),
    [
        # Positional `(second(), first())` would run `second()` first.
        ("g(first(), second())\n", "(a=first(), b=second())"),
        # `h()` could rebind `x`, so the name keeps its place too.
        ("g(x, h())\n", "(a=x, b=h())"),
        ("g(f'{x()}', 2)\n", "(a=f'{x()}', b=2)"),
        ("g(o.attr, 2)\n", "(a=o.attr, b=2)"),
    ],
)
def test_reordering_code_that_runs_keeps_the_written_order(
    call: str, rendered: str
) -> None:
    assert _render(call, SWAP, SWAP_SOURCES) == rendered


def test_values_after_an_omitted_default_go_by_keyword() -> None:
    new = [_p("a"), _p("c", default=True), _p("b")]
    sources = [_Source(index=0), _Source(index=2), _Source(index=1)]
    assert _render("g(1, 2)\n", new, sources) == "(1, b=2)"


def test_edit_nested_in_an_argument_is_folded_into_the_site() -> None:
    code = "g(a, g(1, 2))\n"
    outer = _candidate(code, OLD, nth=0)
    inner = _candidate(code, OLD, nth=1)
    new = [_p("b"), _p("a")]
    sources: list[_Source | None] = [_Source(index=1), _Source(index=0)]
    body_rename = _Edit(PATH, (2, 3), "z")
    inner_edit = _render_site(inner, new, sources, [])
    assert inner_edit is not None
    assert inner_edit.text == "(2, 1)"
    edits = [body_rename, inner_edit]
    outer_edit = _render_site(outer, new, sources, edits)
    assert outer_edit is not None
    # The outer site passes a call, so its values keep their written order.
    assert outer_edit.text == "(a=z, b=g(2, 1))"
    assert edits == []  # both folded edits left the plan


# --- the definition and its hierarchy --------------------------------------------


def test_definition_edits_rewrite_header_and_body() -> None:
    code = "class C:\n    def f(self, a: int, b=2):\n        return a + b\n"
    header = _header(code, label=cs.NodeLabel.METHOD)
    new = [ParamSpec("z", "z", None, False), header.params[1], _p("q", True)]
    edits = _definition_edits(header, new, {"b"}, [("a", "z")])
    assert _apply(header.source, edits) == (
        "class C:\n    def f(self, z, b=2, q=0):\n        return z + b\n"
    )
