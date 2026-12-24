"""Go dialect for `change_signature` (issue #1908)."""

from __future__ import annotations

from collections.abc import Sequence

from tree_sitter import Node

from .. import constants as cs
from .signature_bind import _text
from .signature_positional import (
    PositionalDialectSpec,
    bind_positional_arguments,
    build_positional_dialect,
    site_argument_list,
)
from .signature_spec import (
    ParamSpec,
    SignatureRefused,
    _Binding,
    _Header,
    _Unmapped,
)

_DEFINITIONS = frozenset({"function_declaration", "method_declaration", "method_elem"})
_ADDED_IDENT_TYPES = frozenset({"identifier", "type_identifier"})
_FORBIDDEN_ARGS = frozenset({"variadic_argument", "comment"})
_INERT = frozenset(
    {
        "identifier",
        "int_literal",
        "float_literal",
        "imaginary_literal",
        "rune_literal",
        "interpreted_string_literal",
        "raw_string_literal",
        "true",
        "false",
        "nil",
    }
)
_FIELD_TYPE = "type"
_FIELD_RECEIVER = "receiver"
_FIELD_RESULT = "result"
_EXPECTED_PARAM = "`name type`"


def _params_of(params: Node, source: bytes, qn: str) -> list[ParamSpec]:
    specs: list[ParamSpec] = []
    for child in params.named_children:
        if child.type != "parameter_declaration":
            raise SignatureRefused(
                cs.SIGNATURE_JS_UNSUPPORTED_PARAMS.format(
                    qn=qn, text=_text(child, source)
                )
            )
        names = child.children_by_field_name(cs.FIELD_NAME)
        type_node = child.child_by_field_name(_FIELD_TYPE)
        if not names or type_node is None:
            raise SignatureRefused(
                cs.SIGNATURE_JS_UNSUPPORTED_PARAMS.format(
                    qn=qn, text=_text(child, source)
                )
            )
        type_text = _text(type_node, source)
        for ident in names:
            name = _text(ident, source)
            if any(seen.name == name for seen in specs):
                raise SignatureRefused(
                    cs.SIGNATURE_JS_DUPLICATE_PARAM.format(qn=qn, name=name)
                )
            # Expand grouped `a, b int` into explicit `a int`, `b int` so
            # reordering or dropping one never loses the other's type.
            specs.append(ParamSpec(name, f"{name} {type_text}", type_text, False))
    return specs


def _extract_new_param(child: Node, source: bytes) -> ParamSpec | None:
    if child.type != "parameter_declaration":
        return None
    names = child.children_by_field_name(cs.FIELD_NAME)
    type_node = child.child_by_field_name(_FIELD_TYPE)
    if len(names) != 1 or type_node is None:
        return None
    return ParamSpec(
        _text(names[0], source),
        _text(child, source),
        _text(type_node, source),
        False,
    )


def _decl_param_names(param_list: Node | None, source: bytes) -> set[str]:
    if param_list is None or param_list.type != "parameter_list":
        return set()
    names: set[str] = set()
    for child in param_list.named_children:
        if child.type == "parameter_declaration":
            names.update(
                _text(ident, source)
                for ident in child.children_by_field_name(cs.FIELD_NAME)
            )
    return names


def _refuse_receiver_or_result_collisions(
    headers: Sequence[_Header],
    old_names: Sequence[str],
    new: Sequence[ParamSpec],
) -> None:
    added = [spec.name for spec in new if spec.name not in old_names]
    for header in headers:
        receiver_names = _decl_param_names(
            header.function.child_by_field_name(_FIELD_RECEIVER), header.source
        )
        result_names = _decl_param_names(
            header.function.child_by_field_name(_FIELD_RESULT), header.source
        )
        for name in added:
            if name in receiver_names:
                raise SignatureRefused(
                    f"Cannot add parameter {name} to {header.qn}: its receiver is already named `{name}`"
                )
            if name in result_names:
                raise SignatureRefused(
                    f"Cannot add parameter {name} to {header.qn}: a named result is already named `{name}`"
                )


def _site_arguments(header: _Header, call: Node, source: bytes) -> Node:
    args = site_argument_list(header, call, source)
    if header.function.type == "method_declaration":
        func = call.child_by_field_name(cs.FIELD_FUNCTION)
        operand = (
            func.child_by_field_name("operand")
            if func is not None and func.type == "selector_expression"
            else None
        )
        # Method expressions like `(*S).Run(s, x)` pass the receiver explicitly.
        if operand is not None and operand.type == "parenthesized_expression":
            raise _Unmapped(
                cs.SIGNATURE_SITE_EXPLICIT_RECEIVER.format(text=_text(call, source))
            )
    return args


def _bind_arguments(
    args: Node, source: bytes, old: Sequence[ParamSpec]
) -> dict[int, _Binding]:
    children = args.named_children
    if len(old) > 1 and len(children) == 1 and children[0].type == "call_expression":
        raise _Unmapped(
            cs.SIGNATURE_SITE_UNREADABLE.format(text=_text(children[0], source))
        )
    return bind_positional_arguments(
        args, source, old, forbidden_types=_FORBIDDEN_ARGS, inert_types=_INERT
    )


GO = build_positional_dialect(
    PositionalDialectSpec(
        language=cs.SupportedLanguage.GO,
        language_label="Go",
        params_of=_params_of,
        extract_new_param=_extract_new_param,
        expected_param=_EXPECTED_PARAM,
        param_probe_template="package p\nfunc _{params} {{}}\n",
        probe_node_type="function_declaration",
        probe_unique_top_level=True,
        call_probe_template="package p\nfunc _() {{ _({args}) }}\n",
        call_node_type="call_expression",
        forbidden_args=_FORBIDDEN_ARGS,
        inert_args=_INERT,
        definitions=_DEFINITIONS,
        added_uses_fields=(cs.FIELD_BODY, _FIELD_RESULT, _FIELD_RECEIVER),
        added_ident_types=_ADDED_IDENT_TYPES,
        pre_body_check=_refuse_receiver_or_result_collisions,
        site_arguments=_site_arguments,
        bind_arguments=_bind_arguments,
        defaults_last=True,
    )
)
