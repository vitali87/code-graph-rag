"""Reading a JavaScript header for `change_signature` (issue #1908): the
definition, its parameters, and the body checks a dropped or added name
must pass. Writing the new header and the call sites is in
`signature_js_bind.py`.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator, Sequence

from tree_sitter import Node, Parser

from .. import constants as cs
from .signature_bind import _text
from .signature_positional import (
    check_positional_literal,
    collect_param_specs,
    find_named_definition,
    parser_for,
    refuse_positional_body_conflicts,
)
from .signature_spec import ParamSpec, SignatureRefused, _Header

_DEFINITIONS = frozenset(
    {
        cs.TS_FUNCTION_DECLARATION,
        cs.TS_GENERATOR_FUNCTION_DECLARATION,
        cs.TS_METHOD_DEFINITION,
    }
)
_FORBIDDEN_ARGS = frozenset({cs.TS_SPREAD_ELEMENT, cs.TS_COMMENT})
# `{ a }` in an object literal reads `a` as well, and `({ a } = o)` assigns it.
_READS = frozenset(
    {
        cs.TS_IDENTIFIER,
        cs.TS_SHORTHAND_PROPERTY_IDENTIFIER,
        cs.TS_SHORTHAND_PROPERTY_IDENTIFIER_PATTERN,
    }
)


_IDENTIFIER_ESCAPE = re.compile("\\\\u\\{([0-9a-fA-F]+)\\}|\\\\u([0-9a-fA-F]{4})")


def _parser() -> Parser:
    return parser_for(cs.SupportedLanguage.JS)


def _find_definition(root: Node, name: str, start: int, end: int) -> Node | None:
    """The function or method named `name` starting within lines start..end."""
    return find_named_definition(root, name, start, end, _DEFINITIONS)


def _param_spec(node: Node, source: bytes) -> ParamSpec | None:
    """A name, or a name with a default; None for a pattern, a rest or a comment.

    Also None for a name spelled with escapes, `\\u0061`: its text is not the
    name it binds, and every check here compares names.
    """
    left = (
        node.child_by_field_name(cs.FIELD_LEFT)
        if node.type == cs.TS_ASSIGNMENT_PATTERN
        else node
    )
    if left is None or left.type != cs.TS_IDENTIFIER:
        return None
    name = _text(left, source)
    if cs.JS_ESCAPE_MARK in name:
        return None
    return ParamSpec(name, _text(node, source), None, left is not node)


def _params_of(params: Node, source: bytes, qn: str) -> list[ParamSpec]:
    return collect_param_specs(params, source, qn, extract_spec=_param_spec)


def refuse_js_non_callable_method(qn: str, node: Node, source: bytes) -> None:
    """Refuse JS/TS constructors and getters/setters that have no call sites."""
    if node.type != cs.TS_METHOD_DEFINITION:
        return
    name = node.child_by_field_name(cs.FIELD_NAME)
    if name is not None and _text(name, source) == cs.KEYWORD_CONSTRUCTOR:
        raise SignatureRefused(cs.SIGNATURE_JS_CONSTRUCTOR.format(qn=qn))
    if any(child.type in cs.TS_JS_ACCESSOR_KEYWORDS for child in node.children):
        raise SignatureRefused(cs.SIGNATURE_JS_ACCESSOR.format(qn=qn))


def _take_receiver(
    qn: str, label: str, specs: list[ParamSpec], node: Node, source: bytes
) -> str | None:
    """JavaScript declares no receiver; refuse methods that are not called.

    A constructor runs through `new` and `super(...)`, and an accessor is read
    or assigned: the graph lists none of those as call sites, so changing the
    header would leave every one of them behind.

    The dialect passes the graph label and the parsed specs because Python
    takes `self` or `cls` out of them; JavaScript has no receiver to take, so
    label and specs go unused here.
    """
    _ = label, specs
    refuse_js_non_callable_method(qn, node, source)
    return None


def _check_literal(spec: ParamSpec, literal: str) -> None:
    """Refuse a mapped value that is not exactly one argument.

    JavaScript declares no parameter types to check it against, but `1, 2`
    would still parse once written into a call, as two arguments, and shift
    every value after it. The value is probed as the only argument of a call
    and must come back as that whole argument.
    """
    check_positional_literal(
        _parser(),
        spec,
        literal,
        call_probe_template=cs.SIGNATURE_JS_CALL_PROBE,
        call_node_type=cs.TS_CALL_EXPRESSION,
        language_label="JavaScript",
        forbidden_args=_FORBIDDEN_ARGS,
        single_statement=True,
    )


def _unescape(match: re.Match[str]) -> str:
    return chr(int(match.group(1) or match.group(2), 16))


def _name_of(node: Node) -> str:
    """The name an identifier spells: `\\u0061` and `\\u{61}` are both `a`."""
    text = (node.text or b"").decode(cs.ENCODING_UTF8)
    return _IDENTIFIER_ESCAPE.sub(_unescape, text)


def _reads(node: Node, name: str) -> Iterator[Node]:
    stack = [node]
    while stack:
        current = stack.pop()
        if current.type in _READS and _name_of(current) == name:
            yield current
        stack.extend(current.children)


def _uses(header: _Header, name: str) -> bool:
    """Whether the body or another parameter's default mentions `name`.

    Nested functions count too: telling a closure's own binding of the name
    from a read of the parameter takes scope analysis this check leaves out,
    so it errs towards refusing.
    """
    function = header.function
    body = function.child_by_field_name(cs.FIELD_BODY)
    params = function.child_by_field_name(cs.FIELD_PARAMETERS)
    defaults = [
        value
        for child in (params.named_children if params is not None else [])
        if (value := child.child_by_field_name(cs.FIELD_RIGHT)) is not None
    ]
    parts = [*defaults, body] if body is not None else defaults
    return any(next(_reads(part, name), None) is not None for part in parts)


def refuse_js_forward_defaults(
    qn: str,
    params: Node,
    source: bytes,
    *,
    value_field: str,
    params_of_fn: Callable[[Node, bytes, str], list[ParamSpec]],
) -> None:
    """Refuse a default that reads its own parameter or a later one.

    Parameters are bound left to right, so such a default throws
    ReferenceError whenever a call leaves its slot out. A reorder makes one
    out of a valid header, `(a = 1, b = a)` becoming `(b = a, a = 1)`, so
    the writer runs this on every parameter list it is about to write.
    """
    names = [spec.name for spec in params_of_fn(params, source, qn)]
    for index, child in enumerate(params.named_children):
        value = child.child_by_field_name(value_field)
        if value is None:
            continue
        for later in names[index:]:
            if next(_reads(value, later), None) is not None:
                raise SignatureRefused(
                    cs.SIGNATURE_JS_DEFAULT_READS_LATER.format(
                        qn=qn, name=names[index], later=later
                    )
                )


def _refuse_forward_defaults(qn: str, params: Node, source: bytes) -> None:
    refuse_js_forward_defaults(
        qn, params, source, value_field=cs.FIELD_RIGHT, params_of_fn=_params_of
    )


def refuse_js_dynamic_uses(
    headers: Sequence[_Header],
    old_names: Sequence[str],
    new: Sequence[ParamSpec],
    uses_fn: Callable[[_Header, str], bool],
) -> None:
    """Refuse `arguments` reads and `eval` calls when parameters are added/dropped."""
    for header in headers:
        if uses_fn(header, cs.JS_ARGUMENTS_NAME):
            raise SignatureRefused(cs.SIGNATURE_JS_READS_ARGUMENTS.format(qn=header.qn))
    changed_names = set(old_names) != {spec.name for spec in new}
    # A direct `eval('a')` reads `a` by a name no identifier spells, so no
    # name check below can see it; a reorder keeps every name and is safe.
    for header in headers:
        if changed_names and uses_fn(header, cs.JS_EVAL_NAME):
            raise SignatureRefused(cs.SIGNATURE_JS_CALLS_EVAL.format(qn=header.qn))


def _refuse_body_conflicts(
    headers: Sequence[_Header],
    old_names: Sequence[str],
    new: Sequence[ParamSpec],
    renamed: Sequence[tuple[str, str]],
) -> None:
    refuse_js_dynamic_uses(headers, old_names, new, _uses)
    refuse_positional_body_conflicts(
        headers,
        old_names,
        new,
        renamed,
        language_label="JavaScript",
        uses_fn=_uses,
        dropped_note=", which would then reach an outer name or throw ReferenceError",
    )
