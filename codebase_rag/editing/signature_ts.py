"""TypeScript and TSX dialect for `change_signature` (issue #1908)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import combinations

from tree_sitter import Node, Parser

from .. import constants as cs
from ..parser_loader import load_parsers
from .signature_bind import _text
from .signature_js import _reads
from .signature_js_bind import _declares_use_strict, _order_shows, _site_arguments
from .signature_positional import (
    bind_positional_arguments,
    find_named_definition,
    format_header_params,
    refuse_positional_body_conflicts,
    render_positional_arguments,
)
from .signature_spec import (
    ParamSpec,
    SignatureDialect,
    SignatureRefused,
    _Binding,
    _Edit,
    _Header,
    _Source,
)

_DEFINITIONS = frozenset(
    {
        cs.TS_FUNCTION_DECLARATION,
        cs.TS_GENERATOR_FUNCTION_DECLARATION,
        cs.TS_METHOD_DEFINITION,
    }
)
_OVERLOAD_SIGNATURES = frozenset({"function_signature", "method_signature"})
_PARAM_NODES = frozenset({"required_parameter", "optional_parameter"})
_FORBIDDEN_PARAM_MODIFIERS = frozenset(
    {"accessibility_modifier", "override_modifier", "readonly"}
)
_FORBIDDEN_ARGS = frozenset({cs.TS_SPREAD_ELEMENT, cs.TS_COMMENT})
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
_FIELD_PATTERN = "pattern"
_FIELD_TYPE = "type"
_FIELD_VALUE = "value"
_EXPECTED_PARAM = (
    "`name`, `name: type`, `name?: type`, `name = default` or `name: type = default`"
)


def _parser_for(language: cs.SupportedLanguage) -> Parser:
    parsers, _queries = load_parsers()
    return parsers[language]


def _find_definition(root: Node, name: str, start: int, end: int) -> Node | None:
    return find_named_definition(root, name, start, end, _DEFINITIONS)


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
    specs: list[ParamSpec] = []
    for index, child in enumerate(params.named_children):
        if index == 0 and _is_this_param(child):
            specs.append(ParamSpec(cs.TS_THIS, _text(child, source), None, False))
            continue
        spec = _param_spec(child, source)
        if spec is None:
            raise SignatureRefused(
                cs.SIGNATURE_JS_UNSUPPORTED_PARAMS.format(
                    qn=qn, text=_text(child, source)
                )
            )
        if any(seen.name == spec.name for seen in specs):
            raise SignatureRefused(
                cs.SIGNATURE_JS_DUPLICATE_PARAM.format(qn=qn, name=spec.name)
            )
        specs.append(spec)
    return specs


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
    qn: str, label: object, specs: list[ParamSpec], node: Node, source: bytes
) -> str | None:
    ident = node.child_by_field_name(cs.FIELD_NAME)
    if node.type == cs.TS_METHOD_DEFINITION:
        if ident is not None and _text(ident, source) == cs.KEYWORD_CONSTRUCTOR:
            raise SignatureRefused(cs.SIGNATURE_JS_CONSTRUCTOR.format(qn=qn))
        if any(child.type in cs.TS_JS_ACCESSOR_KEYWORDS for child in node.children):
            raise SignatureRefused(cs.SIGNATURE_JS_ACCESSOR.format(qn=qn))
    if ident is not None and ident.text and _has_sibling_overload(node, ident.text):
        raise SignatureRefused(
            f"Cannot change the signature of {qn}: it has TypeScript overload declarations whose parameter lists must be updated together"
        )
    params = node.child_by_field_name(cs.FIELD_PARAMETERS)
    if (
        specs
        and params is not None
        and params.named_children
        and _is_this_param(params.named_children[0])
    ):
        return specs.pop(0).text
    return None


def _probe_params(
    params: str, language: cs.SupportedLanguage = cs.SupportedLanguage.TS
) -> tuple[Node, bytes] | None:
    probe = cs.SIGNATURE_JS_HEADER_PROBE.format(params=params).encode(cs.ENCODING_UTF8)
    root = _parser_for(language).parse(probe).root_node
    function = root.named_children[0] if root.named_child_count == 1 else None
    if root.has_error or function is None:
        return None
    node = function.child_by_field_name(cs.FIELD_PARAMETERS)
    return (node, probe) if node is not None else None


def _parse_new_param_for(
    language: cs.SupportedLanguage, text: str, old: Mapping[str, ParamSpec]
) -> ParamSpec:
    stripped = text.strip()
    if stripped in old:
        return old[stripped]
    probed = _probe_params(f"({stripped})", language)
    children = probed[0].named_children if probed is not None else []
    spec = (
        _param_spec(children[0], probed[1])
        if probed is not None and len(children) == 1
        else None
    )
    if spec is None:
        raise SignatureRefused(
            cs.SIGNATURE_DIALECT_BAD_PARAM.format(
                language="TypeScript", text=stripped, expected=_EXPECTED_PARAM
            )
        )
    return spec


def _check_literal_for(
    language: cs.SupportedLanguage, spec: ParamSpec, literal: str
) -> None:
    probe = cs.SIGNATURE_JS_CALL_PROBE.format(args=literal).encode(cs.ENCODING_UTF8)
    root = _parser_for(language).parse(probe).root_node
    statement = root.named_children[0] if root.named_child_count == 1 else None
    call = statement.named_children[0] if statement is not None else None
    args = (
        call.child_by_field_name(cs.FIELD_ARGUMENTS)
        if call is not None and call.type == cs.TS_CALL_EXPRESSION
        else None
    )
    values = args.named_children if args is not None else []
    if (
        root.has_error
        or len(values) != 1
        or values[0].type in _FORBIDDEN_ARGS
        or _text(values[0], probe) != literal.strip()
    ):
        raise SignatureRefused(
            cs.SIGNATURE_DIALECT_BAD_LITERAL.format(
                literal=literal, name=spec.name, language="TypeScript"
            )
        )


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


def _refuse_body_conflicts(
    headers: Sequence[_Header],
    old_names: Sequence[str],
    new: Sequence[ParamSpec],
    renamed: Sequence[tuple[str, str]],
) -> None:
    for header in headers:
        if _uses(header, cs.JS_ARGUMENTS_NAME):
            raise SignatureRefused(cs.SIGNATURE_JS_READS_ARGUMENTS.format(qn=header.qn))
    new_names = [spec.name for spec in new]
    changed_names = set(old_names) != set(new_names)
    for header in headers:
        if changed_names and _uses(header, cs.JS_EVAL_NAME):
            raise SignatureRefused(cs.SIGNATURE_JS_CALLS_EVAL.format(qn=header.qn))
    refuse_positional_body_conflicts(
        headers,
        old_names,
        new,
        renamed,
        language_label="TypeScript",
        uses_fn=_uses,
    )


def _refuse_forward_defaults(qn: str, params: Node, source: bytes) -> None:
    specs = _params_of(params, source, qn)
    names = [spec.name for spec in specs]
    for index, child in enumerate(params.named_children):
        value = child.child_by_field_name(_FIELD_VALUE)
        if value is None:
            continue
        for later in names[index:]:
            if next(_reads(value, later), None) is not None:
                raise SignatureRefused(
                    cs.SIGNATURE_JS_DEFAULT_READS_LATER.format(
                        qn=qn, name=names[index], later=later
                    )
                )


def _refuse_reordered_defaults(header: _Header, params: Node, source: bytes) -> None:
    old = [spec.name for spec in header.params]
    defaults: list[tuple[str, Node]] = []
    for child in params.named_children:
        pattern = child.child_by_field_name(_FIELD_PATTERN)
        value = child.child_by_field_name(_FIELD_VALUE)
        if pattern is not None and value is not None:
            name = _text(pattern, source)
            if name in old:
                defaults.append((name, value))
    for (first, early), (second, late) in combinations(defaults, 2):
        if old.index(first) > old.index(second) and _order_shows(early, late):
            raise SignatureRefused(
                cs.SIGNATURE_JS_REORDERS_DEFAULTS.format(
                    qn=header.qn, first=first, second=second
                )
            )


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


def _definition_edits_for(
    language: cs.SupportedLanguage,
    header: _Header,
    new: Sequence[ParamSpec],
    carried: set[str],
) -> list[_Edit]:
    _refuse_dropped_defaults(header, new)
    params = format_header_params(header, new, carried)
    if (probed := _probe_params(params, language)) is None:
        raise SignatureRefused(
            cs.SIGNATURE_DIALECT_INVALID_HEADER.format(
                qn=header.qn, language="TypeScript", text=params
            )
        )
    _refuse_required_after_optional(*probed)
    _refuse_forward_defaults(header.qn, *probed)
    _refuse_reordered_defaults(header, *probed)
    if _ts_defaults(probed[0]) and _declares_use_strict(header.function, header.source):
        raise SignatureRefused(cs.SIGNATURE_JS_STRICT_DEFAULTS.format(qn=header.qn))
    return [_Edit(header.path, header.span, params)]


def _bind_arguments(
    args: Node, source: bytes, old: Sequence[ParamSpec]
) -> dict[int, _Binding]:
    return bind_positional_arguments(
        args, source, old, forbidden_types=_FORBIDDEN_ARGS, inert_types=_INERT
    )


def _render_arguments(
    new: Sequence[ParamSpec],
    sources: Sequence[_Source | None],
    bound: Mapping[int, _Binding],
) -> str:
    return render_positional_arguments(
        new, sources, bound, skipped_token=cs.JS_SKIPPED_ARGUMENT
    )


def _make_ts_dialect(language: cs.SupportedLanguage) -> SignatureDialect:
    return SignatureDialect(
        find_definition=_find_definition,
        params_of=_params_of,
        take_receiver=_take_receiver,
        parse_new_param=lambda text, old: _parse_new_param_for(language, text, old),
        check_literal=lambda spec, literal: _check_literal_for(language, spec, literal),
        refuse_body_conflicts=_refuse_body_conflicts,
        definition_edits=lambda header, new, carried, _renamed: _definition_edits_for(
            language, header, new, carried
        ),
        site_arguments=_site_arguments,
        bind_arguments=_bind_arguments,
        render_arguments=_render_arguments,
        defaults_last=False,
    )


TYPESCRIPT = _make_ts_dialect(cs.SupportedLanguage.TS)
TSX = _make_ts_dialect(cs.SupportedLanguage.TSX)
