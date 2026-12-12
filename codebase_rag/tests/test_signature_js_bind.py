# Writing for a JavaScript definition in change_signature (issue #1908): new
# parameters, the rewritten header and call sites, parsed with the
# JavaScript grammar.

from __future__ import annotations

import pytest
from tree_sitter import Node

from codebase_rag import constants as cs
from codebase_rag.editing.signature_js import _find_definition, _params_of, _parser
from codebase_rag.editing.signature_js_bind import (
    _bind_arguments,
    _definition_edits,
    _parse_new_param,
    _render_arguments,
    _site_arguments,
)
from codebase_rag.editing.signature_spec import (
    ParamSpec,
    SignatureRefused,
    _Binding,
    _Header,
    _Source,
    _Unmapped,
)

OLD = [ParamSpec("a", "a", None, False), ParamSpec("b", "b = 0", None, True)]


def _call(text: str) -> tuple[Node, bytes]:
    data = f"{text};\n".encode(cs.ENCODING_UTF8)
    root = _parser().parse(data).root_node
    statement = root.named_children[0]
    call = statement.named_children[0]
    assert call.type == cs.TS_CALL_EXPRESSION, call.type
    return call, data


def _bound(text: str, old: list[ParamSpec] = OLD) -> dict[int, _Binding]:
    call, data = _call(text)
    header = _Header("m.helper", "a.js", (0, 0), 1, 0, None, old, call, data)
    return _bind_arguments(_site_arguments(header, call, data), data, old)


def test_argument_binding_inertness_and_unmapped_sites() -> None:
    bound = _bound("helper(x, 'y')")
    assert [(b.text, b.position, b.inert) for b in bound.values()] == [
        ("x", 0, True),
        ("'y'", 1, True),
    ]
    for value in ("f()", "-1", "x.y", "`t${x}`"):
        assert not _bound(f"helper({value})")[0].inert, value

    for text, reason in (
        ("helper(...xs)", "cannot be read positionally"),
        ("helper(a /* note */)", "cannot be read positionally"),
        ("helper(1, 2, 3)", "passes 3"),
        ("helper`x`", "cannot be read positionally"),
        ("helper.call(null, 1)", "passes the receiver"),
        ("helper.apply(null, [1])", "passes the receiver"),
    ):
        with pytest.raises(_Unmapped, match=reason):
            _bound(text)


def _render(text: str, new: list[ParamSpec], sources: list[_Source | None]) -> str:
    return _render_arguments(new, sources, _bound(text))


A, B = OLD
C = ParamSpec("c", "c = 1", None, True)


def test_argument_rendering_order_void_0_and_effectful_guards() -> None:
    assert _render("helper(x, y)", [B, A], [_Source(1), _Source(0)]) == "(y, x)"
    assert (
        _render("helper(x)", [A, B, C], [_Source(0), _Source(1), _Source(literal="5")])
        == "(x, void 0, 5)"
    )
    assert _render("helper(x)", [A, B, C], [_Source(0), _Source(1), None]) == "(x)"
    assert (
        _render("helper(f(), g())", [A, C, B], [_Source(0), None, _Source(1)])
        == "(f(), void 0, g())"
    )
    _arg_1 = [_Source(1), _Source(0)]
    with pytest.raises(_Unmapped, match="in another order"):
        _render("helper(f(), g())", [B, A], _arg_1)


SOURCE = "function helper(a, b = 'x') {\n  return String(a) + b;\n}\n"


def _header(source: str = SOURCE) -> _Header:
    data = source.encode(cs.ENCODING_UTF8)
    node = _find_definition(_parser().parse(data).root_node, "helper", 1, 3)
    assert node is not None
    params = node.child_by_field_name(cs.FIELD_PARAMETERS)
    assert params is not None
    span = (params.start_byte, params.end_byte)
    specs = _params_of(params, data, "m.helper")
    return _Header("m.helper", "a.js", span, 1, 15, None, specs, node, data)


def test_parse_new_param_and_header_edits() -> None:
    old = {"a": ParamSpec("a", "a", None, False)}
    assert _parse_new_param("n", old) == ParamSpec("n", "n", None, False)
    assert _parse_new_param(" n = 0 ", old) == ParamSpec("n", "n = 0", None, True)
    assert _parse_new_param("a", old) is old["a"]

    for bad in ("...xs", "{ a }", "a b", "a = ", "a, b", "a) {} function g(b"):
        with pytest.raises(SignatureRefused, match="one plain parameter"):
            _parse_new_param(bad, {})

    header = _header()
    edits = _definition_edits(
        header,
        [*(_parse_new_param(t, {}) for t in ("a", "n")), header.params[1]],
        {"b"},
        [],
    )
    assert [edit.text for edit in edits] == ["(a, n, b = 'x')"]
    assert edits[0].span == header.span

    _arg_1 = [header.params[0], ParamSpec("n", "n = )", None, True)]
    _arg_2 = set()
    with pytest.raises(SignatureRefused, match="not valid JavaScript"):
        _definition_edits(header, _arg_1, _arg_2, [])


def test_default_reordering_evaluation_order_rules() -> None:
    fwd_hdr = _header("function helper(a = 1, b = a) {\n  return b;\n}\n")
    with pytest.raises(SignatureRefused, match="the default of b reads `a`"):
        _definition_edits(
            fwd_hdr, [fwd_hdr.params[1], fwd_hdr.params[0]], {"a", "b"}, []
        )

    for params, new in (
        ("(a = f(), b = g())", ["b", "a"]),
        ("(a = f(), n, b = cfg.size)", ["b", "n", "a"]),
        ("(a = (state = 1), b = state)", ["b", "a"]),
    ):
        hdr = _header(f"function helper{params} {{\n  return 0;\n}}\n")
        own = {p.name: p for p in hdr.params}
        _arg_1 = [own[name] for name in new]
        _arg_2 = set(new)
        with pytest.raises(SignatureRefused, match="would run in the other order"):
            _definition_edits(hdr, _arg_1, _arg_2, [])

    for params, new in (
        ("(a = 1, b = g())", ["b", "a"]),
        ("(a = x, b = y)", ["b", "a"]),
        ("(a = f(), b = g())", ["b"]),
        ("(a = f(), b = g())", ["a", "c", "b"]),
    ):
        hdr = _header(f"function helper{params} {{\n  return 0;\n}}\n")
        own = {p.name: p for p in hdr.params}
        specs = [own.get(name) or ParamSpec(name, name, None, False) for name in new]
        assert _definition_edits(hdr, specs, set(own) & set(new), [])


def test_use_strict_directive_interaction_with_defaults() -> None:
    for body in (
        "'use strict';\n  return a;",
        "// strict\n  'a';\n  \"use strict\"\n  return a;",
        "'use strict' /* on */;\n  return a;",
    ):
        hdr = _header(f"function helper(a) {{\n  {body}\n}}\n")
        specs = [
            _parse_new_param(text, {"a": hdr.params[0]}) for text in ("a", "n = 0")
        ]
        with pytest.raises(SignatureRefused, match="'use strict' directive"):
            _definition_edits(hdr, specs, {"a"}, [])

    method_hdr = _header("class C {\n  helper(a) { 'use strict'; }\n}\n")
    _arg_1 = [method_hdr.params[0], _parse_new_param("n = 0", {})]
    with pytest.raises(SignatureRefused, match="'use strict' directive"):
        _definition_edits(method_hdr, _arg_1, {"a"}, [])

    kept_hdr = _header("function helper(a, b = 1) {\n  'use strict';\n}\n")
    with pytest.raises(SignatureRefused, match="'use strict' directive"):
        _definition_edits(
            kept_hdr, [kept_hdr.params[1], kept_hdr.params[0]], {"a", "b"}, []
        )

    for body, new in (
        ("'use strict';\n  return a;", ["a", "n"]),
        ("('use strict');\n  return a;", ["a", "n = 0"]),
        ("'use strict'.length;\n  return a;", ["a", "n = 0"]),
        ("'use\\x20strict';\n  return a;", ["a", "n = 0"]),
        ("`use strict`;\n  return a;", ["a", "n = 0"]),
        ("go();\n  'use strict';", ["a", "n = 0"]),
        ("return function () { 'use strict'; };", ["a", "n = 0"]),
    ):
        hdr = _header(f"function helper(a) {{\n  {body}\n}}\n")
        specs = [_parse_new_param(text, {"a": hdr.params[0]}) for text in new]
        assert _definition_edits(hdr, specs, {"a"}, [])
