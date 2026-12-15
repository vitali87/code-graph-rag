# Reading a JavaScript header for change_signature (issue #1908), on headers
# parsed with the JavaScript grammar.

from __future__ import annotations

import pytest
from tree_sitter import Node

from codebase_rag import constants as cs
from codebase_rag.editing.signature_js import (
    _check_literal,
    _find_definition,
    _params_of,
    _parser,
    _refuse_body_conflicts,
    _refuse_forward_defaults,
    _take_receiver,
)
from codebase_rag.editing.signature_spec import ParamSpec, SignatureRefused, _Header

QN = "sigjs.lib.util.helper"


def _header(source: str, name: str = "helper") -> _Header:
    data = source.encode(cs.ENCODING_UTF8)
    root = _parser().parse(data).root_node
    node = _find_definition(root, name, 1, data.count(b"\n") + 1)
    assert node is not None
    params = node.child_by_field_name(cs.FIELD_PARAMETERS)
    assert params is not None
    return _Header(
        QN,
        "lib/util.js",
        (params.start_byte, params.end_byte),
        params.start_point[0] + 1,
        params.start_point[1],
        None,
        _params_of(params, data, QN),
        node,
        data,
        cs.SupportedLanguage.JS,
    )


def _specs(*names: str) -> list[ParamSpec]:
    return [ParamSpec(name, name, None, False) for name in names]


def test_header_reading_and_receiver_validation() -> None:
    header = _header("function helper(a, b = 'x') {\n  return a + b;\n}\n")
    assert header.params == [
        ParamSpec("a", "a", None, False),
        ParamSpec("b", "b = 'x'", None, True),
    ]
    for source, name, expected in (
        (
            "class Shape {\n  area(scale) {\n    return scale;\n  }\n}\n",
            "area",
            "scale",
        ),
        ("function* helper(a) {\n  yield a;\n}\n", "helper", "a"),
    ):
        assert _header(source, name).params[0].name == expected

    arrow_data = b"const helper = (a) => a;\n"
    assert (
        _find_definition(_parser().parse(arrow_data).root_node, "helper", 1, 1) is None
    )

    for param in ("...rest", "{ a }", "[a, b]", "{ a } = {}", "\\u0061", "\\u0062 = 1"):
        with pytest.raises(
            SignatureRefused, match="is not a plain parameter"
        ) as refused:
            _header(f"function helper(x, {param}) {{\n  return x;\n}}\n")
        assert param in str(refused.value)

    with pytest.raises(SignatureRefused, match="declares parameter a more than once"):
        _header("function helper(a, a) {\n  return a;\n}\n")

    for method, reason in (
        ("constructor(a) {\n    this.a = a;\n  }", "called through `new`"),
        ("set size(a) {\n    this.a = a;\n  }", "getter or setter"),
        ("get size() {\n    return 1;\n  }", "getter or setter"),
    ):
        source = f"class Shape {{\n  {method}\n}}\n".encode(cs.ENCODING_UTF8)
        node = _find_definition(
            _parser().parse(source).root_node,
            method.split("(", 1)[0].rsplit(maxsplit=1)[-1],
            1,
            5,
        )
        assert node is not None
        with pytest.raises(SignatureRefused, match=reason):
            _take_receiver(QN, cs.NodeLabel.METHOD, [], node, source)

    method_hdr = _header(
        "class Shape {\n  area(scale) {\n    return scale;\n  }\n}\n", "area"
    )
    assert (
        _take_receiver(
            QN, cs.NodeLabel.METHOD, [], method_hdr.function, method_hdr.source
        )
        is None
    )


SOURCE = "function helper(a, b = 'x') {\n  return String(a) + b;\n}\n"


def test_body_conflicts_refuse_unsafe_and_allow_safe_changes() -> None:
    for source, new, renamed, reason in (
        (SOURCE, ["a"], [], "still uses `b`"),
        ("function helper(a, b = a) {\n  return b;\n}\n", ["b"], [], "still uses `a`"),
        (
            "function helper(a, b) {\n  ({ a } = b);\n  return b;\n}\n",
            ["b"],
            [],
            "still uses `a`",
        ),
        (
            "function helper(a, b) {\n  return \\u0061 + b;\n}\n",
            ["b"],
            [],
            "still uses `a`",
        ),
        (
            "function helper(a, b) {\n  return \\u{61} + b;\n}\n",
            ["b"],
            [],
            "still uses `a`",
        ),
        (
            "function helper(a, b) {\n  return eval('a') + b;\n}\n",
            ["b"],
            [],
            "uses `eval`",
        ),
        (
            "function helper(a) {\n  return eval('a');\n}\n",
            ["a", "n"],
            [],
            "uses `eval`",
        ),
        (SOURCE, ["a", "b", "String"], [], "already used"),
        (
            "function helper(a, b) {\n  return arguments.length;\n}\n",
            ["b", "a"],
            [],
            "reads `arguments`",
        ),
        (
            "function helper(a, b) {\n  return \\u0061rguments.length;\n}\n",
            ["b", "a"],
            [],
            "reads `arguments`",
        ),
        (SOURCE, ["count", "b"], [("a", "count")], "renaming is not supported"),
    ):
        header = _header(source)
        _arg_1 = [p.name for p in header.params]
        _arg_2 = _specs(*new)
        with pytest.raises(SignatureRefused, match=reason):
            _refuse_body_conflicts([header], _arg_1, _arg_2, renamed)

    eval_hdr = _header("function helper(a, b) {\n  return eval('a - b');\n}\n")
    _refuse_body_conflicts([eval_hdr], ["a", "b"], _specs("b", "a"), [])
    drop_hdr = _header("function helper(a, b) {\n  return a;\n}\n")
    _refuse_body_conflicts([drop_hdr], ["a", "b"], _specs("a"), [])


def _param_list(params: str) -> tuple[Node, bytes]:
    header = _header(f"function helper{params} {{\n  return 0;\n}}\n")
    node = header.function.child_by_field_name(cs.FIELD_PARAMETERS)
    assert node is not None
    return node, header.source


def test_forward_default_references_are_refused_and_earlier_ones_pass() -> None:
    for params, name, later in (
        ("(b = a, a = 1)", "b", "a"),
        ("(b = a + 1, a)", "b", "a"),
        ("(a = a)", "a", "a"),
        ("(c, b = () => a, a)", "b", "a"),
    ):
        node, source = _param_list(params)
        with pytest.raises(
            SignatureRefused, match=f"the default of {name} reads `{later}`"
        ):
            _refuse_forward_defaults(QN, node, source)

    for params in ("(a = 1, b = a)", "(a, b = a + c)", "(a, b)", "(a = String(1))"):
        node, source = _param_list(params)
        _refuse_forward_defaults(QN, node, source)


def test_mapped_literal_single_expression_validation() -> None:
    spec = ParamSpec("n", "n", None, False)
    for literal in ("1", " 'x' ", "LIMIT", "f(1, 2)", "[1, 2]", "{ a: 1 }", "a => a"):
        _check_literal(spec, literal)
    for bad in ("1, 2", "...xs", "1)(2", "1); g(", "", "1 /* note */"):
        with pytest.raises(SignatureRefused, match="not one JavaScript expression"):
            _check_literal(spec, bad)
