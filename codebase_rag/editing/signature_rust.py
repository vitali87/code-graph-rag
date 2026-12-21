"""Rust dialect for `change_signature` (issue #1908)."""

from __future__ import annotations

import re
from collections.abc import Sequence

from tree_sitter import Node

from .. import constants as cs
from .signature_bind import _text
from .signature_positional import (
    PositionalDialectSpec,
    build_positional_dialect,
    collect_param_specs,
    has_identifier,
    parser_for,
    pop_leading_receiver,
    probe_params,
)
from .signature_spec import (
    ParamSpec,
    SignatureRefused,
    _Header,
    _Unmapped,
)

_DEFINITIONS = frozenset({"function_item", "function_signature_item"})
_IDENT_TYPES = frozenset({"identifier"})
_FORBIDDEN_ARGS = frozenset({"line_comment", "block_comment"})
_INERT = frozenset(
    {
        "identifier",
        "integer_literal",
        "float_literal",
        "string_literal",
        "raw_string_literal",
        "char_literal",
        "boolean_literal",
        "self",
    }
)
_FIELD_PATTERN = "pattern"
_FIELD_TYPE = "type"
_SELF = "self"
_EXPECTED_PARAM = "`name: Type`"


def _is_self_param(node: Node) -> bool:
    if node.type == "self_parameter":
        return True
    pattern = node.child_by_field_name(_FIELD_PATTERN)
    return pattern is not None and pattern.type == _SELF


def _param_spec(node: Node, source: bytes) -> ParamSpec | None:
    if node.type != "parameter":
        return None
    pattern = node.child_by_field_name(_FIELD_PATTERN)
    type_node = node.child_by_field_name(_FIELD_TYPE)
    if pattern is None or pattern.type != "identifier" or type_node is None:
        return None
    return ParamSpec(
        _text(pattern, source),
        _text(node, source),
        _text(type_node, source),
        False,
    )


def _params_of(params: Node, source: bytes, qn: str) -> list[ParamSpec]:
    return collect_param_specs(
        params,
        source,
        qn,
        extract_spec=_param_spec,
        receiver_predicate=_is_self_param,
        receiver_name=_SELF,
    )


def _take_receiver(
    qn: str, label: str, specs: list[ParamSpec], node: Node, source: bytes
) -> str | None:
    _ = qn, label, source
    return pop_leading_receiver(specs, node, _is_self_param)


def _extract_new_param(child: Node, source: bytes) -> ParamSpec | None:
    if _is_self_param(child):
        raise SignatureRefused(
            cs.SIGNATURE_RUST_SELF_CONFLICT.format(qn=_text(child, source))
        )
    return _param_spec(child, source)


def _probe_header(header: _Header, params: str) -> tuple[Node, bytes] | None:
    code = (
        f"impl _ {{ fn _{params} {{}} }}\n"
        if header.receiver is not None
        else f"fn _{params} {{}}\n"
    )
    return probe_params(
        parser_for(cs.SupportedLanguage.RUST),
        code,
        node_type="function_item",
        single_root_child=True,
    )


_FORMAT_SPEC_PARAM = re.compile(r"([A-Za-z_]\w*)\$")


def _format_capture_names(template: str) -> set[str]:
    """Identifier names in Rust format placeholders `{x}`, `{:w$}`, `{:.p$}`."""
    found: set[str] = set()
    i, length = 0, len(template)
    while i < length:
        if template.startswith(("{{", "}}"), i):
            i += 2
            continue
        if template[i] != "{":
            i += 1
            continue
        close = template.find("}", i + 1)
        if close == -1:
            break
        arg, sep, spec = template[i + 1 : close].partition(":")
        candidate = arg.strip()
        if candidate.isidentifier():
            found.add(candidate)
        if sep:
            found.update(_FORMAT_SPEC_PARAM.findall(spec))
        i = close + 1
    return found


def _has_format_capture(body: Node, name: str) -> bool:
    """Whether any macro invocation in `body` captures `name` inside a format string."""
    stack: list[Node] = [body]
    while stack:
        node = stack.pop()
        if node.type == "macro_invocation":
            for child in node.named_children:
                if child.type == "token_tree" and _token_tree_captures(child, name):
                    return True
        stack.extend(node.children)
    return False


def _token_tree_captures(token_tree: Node, name: str) -> bool:
    for child in token_tree.named_children:
        if child.type not in ("string_literal", "raw_string_literal"):
            continue
        for piece in child.named_children:
            if piece.type == "string_content" and piece.text is not None:
                template = piece.text.decode(cs.ENCODING_UTF8, errors="replace")
                if name in _format_capture_names(template):
                    return True
    return False


def _uses(header: _Header, name: str) -> bool:
    body = header.function.child_by_field_name(cs.FIELD_BODY)
    if body is None:
        return False
    return has_identifier(body, name, _IDENT_TYPES) or _has_format_capture(body, name)


def _const_params_of(node: Node, source: bytes) -> set[str]:
    tp = node.child_by_field_name("type_parameters")
    if tp is None:
        return set()
    names: set[str] = set()
    for child in tp.named_children:
        if child.type == "const_parameter":
            ident = child.child_by_field_name(cs.FIELD_NAME)
            if ident is not None:
                names.add(_text(ident, source))
    return names


def _const_generic_names(func: Node, source: bytes) -> set[str]:
    names: set[str] = set()
    node: Node | None = func
    while node is not None:
        if node.type in (*_DEFINITIONS, "impl_item", "trait_item"):
            names.update(_const_params_of(node, source))
        node = node.parent
    return names


def _uses_for_added(header: _Header, name: str) -> bool:
    return _uses(header, name) or name in _const_generic_names(
        header.function, header.source
    )


def _refuse_self_name(
    headers: Sequence[_Header],
    old_names: Sequence[str],
    new: Sequence[ParamSpec],
) -> None:
    _ = old_names
    for spec in new:
        if spec.name == _SELF:
            raise SignatureRefused(
                cs.SIGNATURE_RUST_SELF_CONFLICT.format(qn=headers[0].qn)
            )


def _site_arguments(header: _Header, call: Node, source: bytes) -> Node:
    args = call.child_by_field_name(cs.FIELD_ARGUMENTS)
    if args is None or args.type != "arguments":
        raise _Unmapped(
            cs.SIGNATURE_SITE_UNREADABLE.format(text=_text(args or call, source))
        )
    if header.receiver is not None:
        func = call.child_by_field_name(cs.FIELD_FUNCTION)
        while func is not None and func.type == "generic_function":
            func = func.child_by_field_name(cs.FIELD_FUNCTION)
        # UFCS calls (`Type::method(&obj, a)`) pass the receiver as argument 0.
        if func is None or func.type != "field_expression":
            raise _Unmapped(
                cs.SIGNATURE_SITE_EXPLICIT_RECEIVER.format(text=_text(call, source))
            )
    return args


RUST = build_positional_dialect(
    PositionalDialectSpec(
        language=cs.SupportedLanguage.RUST,
        language_label="Rust",
        params_of=_params_of,
        extract_new_param=_extract_new_param,
        expected_param=_EXPECTED_PARAM,
        param_probe_template="fn _{params} {{}}\n",
        probe_node_type="function_item",
        probe_single_root_child=True,
        probe_header_fn=_probe_header,
        call_probe_template="fn _() {{ _({args}); }}\n",
        call_node_type="call_expression",
        forbidden_args=_FORBIDDEN_ARGS,
        inert_args=_INERT,
        definitions=_DEFINITIONS,
        uses_fn=_uses,
        added_uses_fn=_uses_for_added,
        pre_body_check=_refuse_self_name,
        take_receiver=_take_receiver,
        site_arguments=_site_arguments,
        defaults_last=True,
    )
)
