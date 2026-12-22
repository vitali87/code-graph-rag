"""TypeScript and TSX dialect for `change_signature` (issue #1908)."""

from __future__ import annotations

from collections.abc import Sequence

from tree_sitter import Node

from .. import constants as cs
from .signature_bind import _text
from .signature_js import (
    _DEFINITIONS,
    _FORBIDDEN_ARGS,
    _reads,
    refuse_js_dynamic_uses,
    refuse_js_forward_defaults,
    refuse_js_non_callable_method,
)
from .signature_js_bind import (
    _INERT,
    _declares_use_strict,
    _site_arguments,
    refuse_js_reordered_defaults,
)
from .signature_positional import (
    PositionalDialectSpec,
    build_positional_dialect,
    collect_param_specs,
    pop_leading_receiver,
)
from .signature_spec import ParamSpec, SignatureDialect, SignatureRefused, _Header

_OVERLOAD_SIGNATURES = frozenset({"function_signature", "method_signature"})
_PARAM_NODES = frozenset({"required_parameter", "optional_parameter"})
_FORBIDDEN_PARAM_MODIFIERS = frozenset(
    {"accessibility_modifier", "override_modifier", "readonly"}
)
_FIELD_PATTERN = "pattern"
_FIELD_TYPE = "type"
_FIELD_VALUE = "value"
_EXPECTED_PARAM = (
    "`name`, `name: type`, `name?: type`, `name = default` or `name: type = default`"
)


def _is_this_param(node: Node) -> bool:
    if node.type != "required_parameter":
        return False
    pattern = node.child_by_field_name(_FIELD_PATTERN)
    return pattern is not None and pattern.type == cs.TS_THIS


def _param_spec(node: Node, source: bytes) -> ParamSpec | None:
    if node.type not in _PARAM_NODES:
        return None
    if any(child.type in _FORBIDDEN_PARAM_MODIFIERS for child in node.children):
        return None
    pattern = node.child_by_field_name(_FIELD_PATTERN)
    if pattern is None or pattern.type != cs.TS_IDENTIFIER:
        return None
    name = _text(pattern, source)
    if cs.JS_ESCAPE_MARK in name:
        return None
    type_node = node.child_by_field_name(_FIELD_TYPE)
    value_node = node.child_by_field_name(_FIELD_VALUE)
    annotation = (
        _text(type_node, source).lstrip(":").strip() if type_node is not None else None
    )
    has_default = node.type == "optional_parameter" or value_node is not None
    return ParamSpec(name, _text(node, source), annotation, has_default)


def _params_of(params: Node, source: bytes, qn: str) -> list[ParamSpec]:
    return collect_param_specs(
        params,
        source,
        qn,
        extract_spec=_param_spec,
        receiver_predicate=_is_this_param,
        receiver_name=cs.TS_THIS,
    )


def _has_sibling_overload(node: Node, name: bytes) -> bool:
    parent = node.parent
    if parent is None:
        return False
    container = (
        parent.parent
        if parent.type == "export_statement" and parent.parent is not None
        else parent
    )
    for sibling in container.named_children:
        target = (
            sibling.child_by_field_name("declaration")
            if sibling.type == "export_statement"
            else sibling
        )
        if target is None or target.type not in _OVERLOAD_SIGNATURES:
            continue
        ident = target.child_by_field_name(cs.FIELD_NAME)
        if ident is not None and ident.text == name:
            return True
    return False


def _take_receiver(
    qn: str, label: str, specs: list[ParamSpec], node: Node, source: bytes
) -> str | None:
    _ = label
    refuse_js_non_callable_method(qn, node, source)
    ident = node.child_by_field_name(cs.FIELD_NAME)
    if ident is not None and ident.text and _has_sibling_overload(node, ident.text):
        raise SignatureRefused(
            f"Cannot change the signature of {qn}: it has TypeScript overload declarations whose parameter lists must be updated together"
        )
    return pop_leading_receiver(specs, node, _is_this_param)


def _ts_defaults(params: Node | None) -> list[Node]:
    if params is None:
        return []
    return [
        value
        for child in params.named_children
        if (value := child.child_by_field_name(_FIELD_VALUE)) is not None
    ]


def _ts_param_types(params: Node | None) -> list[Node]:
    if params is None:
        return []
    return [
        ann
        for child in params.named_children
        if (ann := child.child_by_field_name(_FIELD_TYPE)) is not None
    ]


def _uses(header: _Header, name: str) -> bool:
    function = header.function
    params = function.child_by_field_name(cs.FIELD_PARAMETERS)
    parts = [*_ts_defaults(params), *_ts_param_types(params)]
    for field in ("return_type", cs.FIELD_BODY):
        part = function.child_by_field_name(field)
        if part is not None:
            parts.append(part)
    return any(next(_reads(part, name), None) is not None for part in parts)


def _refuse_required_after_optional(params: Node, source: bytes) -> None:
    """TypeScript forbids a required parameter after a `?` optional parameter."""
    seen_optional = False
    for child in params.named_children:
        if child.type == "optional_parameter":
            seen_optional = True
        elif (
            seen_optional
            and child.type == "required_parameter"
            and child.child_by_field_name(_FIELD_VALUE) is None
        ):
            pattern = child.child_by_field_name(_FIELD_PATTERN)
            name = (
                _text(pattern, source) if pattern is not None else _text(child, source)
            )
            raise SignatureRefused(
                cs.SIGNATURE_REQUIRED_AFTER_DEFAULT.format(name=name)
            )


def _refuse_dropped_defaults(header: _Header, new: Sequence[ParamSpec]) -> None:
    """Refuse dropping a parameter whose original default expression may run code."""
    kept = {spec.name for spec in new}
    orig_params = header.function.child_by_field_name(cs.FIELD_PARAMETERS)
    if orig_params is None:
        return
    for child in orig_params.named_children:
        pattern = child.child_by_field_name(_FIELD_PATTERN)
        value = child.child_by_field_name(_FIELD_VALUE)
        if pattern is None or value is None:
            continue
        name = _text(pattern, header.source)
        if name not in kept and value.type not in _INERT:
            raise SignatureRefused(
                f"Cannot drop parameter {name} of {header.qn}: its default `{_text(value, header.source)}` may run code when callers omit `{name}`; remove that side effect by hand first"
            )


def _validate_ts_header(header: _Header, params: Node, source: bytes) -> None:
    _refuse_required_after_optional(params, source)
    refuse_js_forward_defaults(
        header.qn, params, source, value_field=_FIELD_VALUE, params_of_fn=_params_of
    )
    refuse_js_reordered_defaults(
        header, params, source, name_field=_FIELD_PATTERN, value_field=_FIELD_VALUE
    )
    if _ts_defaults(params) and _declares_use_strict(header.function, header.source):
        raise SignatureRefused(cs.SIGNATURE_JS_STRICT_DEFAULTS.format(qn=header.qn))


def _make_ts_dialect(language: cs.SupportedLanguage) -> SignatureDialect:
    return build_positional_dialect(
        PositionalDialectSpec(
            language=language,
            language_label="TypeScript",
            params_of=_params_of,
            extract_new_param=_param_spec,
            expected_param=_EXPECTED_PARAM,
            param_probe_template=cs.SIGNATURE_JS_HEADER_PROBE,
            probe_single_root_child=True,
            call_probe_template=cs.SIGNATURE_JS_CALL_PROBE,
            call_node_type=cs.TS_CALL_EXPRESSION,
            call_single_statement=True,
            forbidden_args=_FORBIDDEN_ARGS,
            inert_args=_INERT,
            definitions=_DEFINITIONS,
            uses_fn=_uses,
            pre_body_check=lambda headers, old_names, new: refuse_js_dynamic_uses(
                headers, old_names, new, _uses
            ),
            pre_header_check=_refuse_dropped_defaults,
            post_probe_header=_validate_ts_header,
            take_receiver=_take_receiver,
            site_arguments=_site_arguments,
            skipped_argument_token=cs.JS_SKIPPED_ARGUMENT,
            defaults_last=False,
        )
    )


TYPESCRIPT = _make_ts_dialect(cs.SupportedLanguage.TS)
TSX = _make_ts_dialect(cs.SupportedLanguage.TSX)
