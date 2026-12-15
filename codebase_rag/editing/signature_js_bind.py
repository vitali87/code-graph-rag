"""Writing for a JavaScript definition in `change_signature` (issue #1908):
a new parameter as the caller spells it, the rewritten header, and every
call site bound and rewritten; and the JavaScript dialect itself.

JavaScript has no keyword arguments, so a site is rewritten positionally. A
default the site skips is passed as `void 0`, which selects the default just
as leaving the argument out does (the name `undefined` would not: a caller
can bind it to anything); a site whose arguments run code is
left unmapped when the new order would run them in another order, since
there is no keyword to keep them where they were written.
"""

from __future__ import annotations

from itertools import combinations

from tree_sitter import Node

from .. import constants as cs
from .signature_bind import _text
from .signature_js import (
    _DEFINITIONS,
    _FORBIDDEN_ARGS,
    _param_spec,
    _params_of,
    _refuse_body_conflicts,
    _refuse_forward_defaults,
    _take_receiver,
)
from .signature_positional import (
    PositionalDialectSpec,
    build_positional_dialect,
)
from .signature_spec import SignatureRefused, _Header, _Unmapped

# Reading one of these runs no code, so its place among the arguments can
# move. A negative number is a unary expression and does not count.
_INERT = frozenset(
    {
        cs.TS_IDENTIFIER,
        cs.TS_JS_NUMBER,
        cs.TS_STRING,
        cs.TS_TRUE,
        cs.TS_FALSE,
        cs.TS_JS_NULL,
        cs.TS_JS_UNDEFINED,
        cs.TS_THIS,
    }
)


def _refuse_strict_defaults(header: _Header, params: Node) -> None:
    """Refuse a default in a function whose body declares 'use strict'.

    JavaScript will not load such a function: a list with a default is not
    simple, and only a simple list may stand before that directive. The new
    list is probed with an empty body, so the real body is read here.
    """
    if not any(
        child.type == cs.TS_ASSIGNMENT_PATTERN for child in params.named_children
    ):
        return
    if _declares_use_strict(header.function, header.source):
        raise SignatureRefused(cs.SIGNATURE_JS_STRICT_DEFAULTS.format(qn=header.qn))


def _declares_use_strict(function: Node, source: bytes) -> bool:
    """Whether the body's directive prologue holds `'use strict'`.

    The prologue is the run of bare string statements that opens the body,
    comments aside. Only the two exact spellings count: `('use strict')`,
    `'use strict'.length` or an escaped `'use\\x20strict'` is no directive.
    """
    body = function.child_by_field_name(cs.FIELD_BODY)
    for statement in body.named_children if body is not None else []:
        if statement.type == cs.TS_COMMENT:
            continue
        values = [
            child for child in statement.named_children if child.type != cs.TS_COMMENT
        ]
        if (
            statement.type != cs.TS_EXPRESSION_STATEMENT
            or len(values) != 1
            or values[0].type != cs.TS_STRING
        ):
            return False
        if _text(values[0], source) in cs.JS_USE_STRICT_DIRECTIVES:
            return True
    return False


def refuse_js_reordered_defaults(
    header: _Header,
    params: Node,
    source: bytes,
    *,
    name_field: str,
    value_field: str,
) -> None:
    """Refuse a new order that swaps two kept defaults one of which can tell.

    A call that leaves both slots out runs the defaults left to right. So a
    default that runs code keeps its place against any other that runs code
    or reads a name the code may change: swapping `(a = f(), b = g())` would
    call `g` first, and swapping `(a = (n = 1), b = n)` would read the old
    `n`. Two reads, or a literal, may trade places. Call sites keep the same
    rule for their arguments.
    """
    old = [spec.name for spec in header.params]
    defaults: list[tuple[str, Node]] = []
    for child in params.named_children:
        left = child.child_by_field_name(name_field)
        value = child.child_by_field_name(value_field)
        if left is not None and value is not None:
            name = _text(left, source)
            if name in old:
                defaults.append((name, value))
    for (first, early), (second, late) in combinations(defaults, 2):
        if old.index(first) > old.index(second) and _order_shows(early, late):
            raise SignatureRefused(
                cs.SIGNATURE_JS_REORDERS_DEFAULTS.format(
                    qn=header.qn, first=first, second=second
                )
            )


def _order_shows(early: Node, late: Node) -> bool:
    """Whether running these two defaults in the other order could differ."""
    runs = (early.type not in _INERT, late.type not in _INERT)
    reads = (early.type == cs.TS_IDENTIFIER, late.type == cs.TS_IDENTIFIER)
    return (runs[0] and (runs[1] or reads[1])) or (runs[1] and reads[0])


def _validate_js_header(header: _Header, params: Node, source: bytes) -> None:
    _refuse_forward_defaults(header.qn, params, source)
    refuse_js_reordered_defaults(
        header, params, source, name_field=cs.FIELD_LEFT, value_field=cs.FIELD_RIGHT
    )
    _refuse_strict_defaults(header, params)


def _site_arguments(header: _Header, call: Node, source: bytes) -> Node:
    _ = header
    args = call.child_by_field_name(cs.FIELD_ARGUMENTS)
    if args is None or args.type != cs.TS_ARGUMENTS:
        # A tagged template, `helper`x``, passes its strings and values in
        # a shape no argument list has.
        raise _Unmapped(
            cs.SIGNATURE_SITE_UNREADABLE.format(text=_text(args or call, source))
        )
    function = call.child_by_field_name(cs.FIELD_FUNCTION)
    method = (
        function.child_by_field_name(cs.FIELD_PROPERTY)
        if function is not None and function.type == cs.TS_MEMBER_EXPRESSION
        else None
    )
    if method is not None and _text(method, source) in cs.JS_RECEIVER_METHODS:
        # `helper.call(obj, a)` passes the receiver first: binding it to the
        # first parameter would shift every value one slot.
        raise _Unmapped(
            cs.SIGNATURE_SITE_EXPLICIT_RECEIVER.format(text=_text(call, source))
        )
    return args


JAVASCRIPT = build_positional_dialect(
    PositionalDialectSpec(
        language=cs.SupportedLanguage.JS,
        language_label="JavaScript",
        params_of=_params_of,
        extract_new_param=_param_spec,
        expected_param="`name` or `name = default`",
        bad_param_template="Not one plain parameter: `{text}` (expected {expected})",
        param_probe_template=cs.SIGNATURE_JS_HEADER_PROBE,
        probe_single_root_child=True,
        call_probe_template=cs.SIGNATURE_JS_CALL_PROBE,
        call_node_type=cs.TS_CALL_EXPRESSION,
        call_single_statement=True,
        forbidden_args=_FORBIDDEN_ARGS,
        inert_args=_INERT,
        definitions=_DEFINITIONS,
        refuse_body_conflicts=_refuse_body_conflicts,
        post_probe_header=_validate_js_header,
        take_receiver=_take_receiver,
        site_arguments=_site_arguments,
        skipped_argument_token=cs.JS_SKIPPED_ARGUMENT,
        defaults_last=False,
    )
)

_parse_new_param = JAVASCRIPT.parse_new_param
_definition_edits = JAVASCRIPT.definition_edits
_bind_arguments = JAVASCRIPT.bind_arguments
_render_arguments = JAVASCRIPT.render_arguments
