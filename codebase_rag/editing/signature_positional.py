"""Shared helpers for positional-argument `change_signature` dialects (#1908).

TypeScript/TSX, Go and Rust share positional call-site binding, effect-order
checks, definition lookup and header rendering while keeping each grammar's
parameter syntax, receiver rules and body checks in its own module.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from functools import partial
from itertools import product
from typing import NamedTuple

from tree_sitter import Node, Parser

from .. import constants as cs
from ..parser_loader import load_parsers
from .signature_bind import _order_matters, _text, _value_at_site
from .signature_spec import (
    LANGUAGES_ISSUE,
    ParamSpec,
    SignatureDialect,
    SignatureRefused,
    _Binding,
    _Edit,
    _Header,
    _Source,
    _Unmapped,
)

_DEFAULT_IDENT_TYPES = frozenset({"identifier"})


def parser_for(language: cs.SupportedLanguage) -> Parser:
    """Return the cached tree-sitter parser for `language`."""
    parsers, _queries = load_parsers()
    return parsers[language]


def find_named_definition(
    root: Node,
    name: str,
    start: int,
    end: int,
    node_types: frozenset[str],
) -> Node | None:
    """First definition node in `node_types` named `name` starting in start..end."""
    wanted = name.encode(cs.ENCODING_UTF8)
    stack: list[Node] = [root]
    while stack:
        node = stack.pop()
        if node.type in node_types and start <= node.start_point[0] + 1 <= end:
            ident = node.child_by_field_name(cs.FIELD_NAME)
            if ident is not None and ident.text == wanted:
                return node
        if node.start_point[0] < end and node.end_point[0] >= start - 1:
            stack.extend(reversed(node.children))
    return None


def find_definition_with_constructors(
    root: Node,
    name: str,
    start: int,
    end: int,
    definitions: frozenset[str],
    constructors: frozenset[str] = frozenset(),
) -> Node | None:
    """Find a constructor in `constructors` first, else a definition in `definitions`."""
    if constructors and (
        ctor := find_named_definition(root, name, start, end, constructors)
    ):
        return ctor
    return find_named_definition(root, name, start, end, definitions)


def first_node_of_type(root: Node, node_type: str) -> Node | None:
    """First descendant (including `root`) with `node.type == node_type`."""
    stack: list[Node] = [root]
    while stack:
        node = stack.pop()
        if node.type == node_type:
            return node
        stack.extend(reversed(node.children))
    return None


def uses_in_body(
    header: _Header,
    name: str,
    ident_types: frozenset[str] = _DEFAULT_IDENT_TYPES,
) -> bool:
    """Whether `header.function`'s body mentions `name`."""
    body = header.function.child_by_field_name(cs.FIELD_BODY)
    return body is not None and has_identifier(body, name, ident_types)


def uses_in_signature_or_body(
    header: _Header,
    name: str,
    fields: Sequence[str],
    ident_types: frozenset[str],
    param_type_field: str = "type",
) -> bool:
    """Whether `header.function` mentions `name` in `fields` or parameter types."""
    for field in fields:
        part = header.function.child_by_field_name(field)
        if part is not None and has_identifier(part, name, ident_types):
            return True
    params = header.function.child_by_field_name(cs.FIELD_PARAMETERS)
    if params is None:
        return False
    return any(
        (type_node := child.child_by_field_name(param_type_field)) is not None
        and has_identifier(type_node, name, ident_types)
        for child in params.named_children
    )


def has_identifier(node: Node, name: str, ident_types: frozenset[str]) -> bool:
    """Whether `node` contains a descendant in `ident_types` spelling `name`."""
    wanted = name.encode(cs.ENCODING_UTF8)
    stack: list[Node] = [node]
    while stack:
        current = stack.pop()
        if current.type in ident_types and current.text == wanted:
            return True
        stack.extend(current.children)
    return False


def format_header_params(
    header: _Header, new: Sequence[ParamSpec], carried: set[str]
) -> str:
    """Render `(...)` preserving `header.receiver` and carried spellings."""
    own = {p.name: p for p in header.params}
    texts = [own[spec.name].text if spec.name in carried else spec.text for spec in new]
    if header.receiver is not None:
        texts = [header.receiver, *texts]
    return f"({cs.SEPARATOR_COMMA_SPACE.join(texts)})"


def refuse_positional_body_conflicts(
    headers: Sequence[_Header],
    old_names: Sequence[str],
    new: Sequence[ParamSpec],
    renamed: Sequence[tuple[str, str]],
    *,
    language_label: str,
    uses_fn: Callable[[_Header, str], bool],
    added_uses_fn: Callable[[_Header, str], bool] | None = None,
    dropped_note: str = "",
) -> None:
    """Refuse renames, still-used dropped parameters, and colliding new names."""
    for old, new_name in renamed:
        raise SignatureRefused(
            f"Cannot rename parameter {old} of {headers[0].qn} to {new_name}: renaming is not supported for {language_label} yet (issue #{LANGUAGES_ISSUE})"
        )
    new_names = [spec.name for spec in new]
    dropped = [name for name in old_names if name not in new_names]
    added = [name for name in new_names if name not in old_names]
    check_added = added_uses_fn or uses_fn
    for header, name in product(headers, dropped):
        if uses_fn(header, name):
            raise SignatureRefused(
                f"Cannot drop parameter {name} of {header.qn}: its body still uses `{name}`{dropped_note}; remove that use by hand first"
            )
    for header, name in product(headers, added):
        if check_added(header, name):
            raise SignatureRefused(
                cs.SIGNATURE_NEW_NAME_TAKEN.format(name=name, qn=header.qn)
            )


def bind_positional_arguments(
    args: Node,
    source: bytes,
    old: Sequence[ParamSpec],
    *,
    forbidden_types: frozenset[str],
    inert_types: frozenset[str],
) -> dict[int, _Binding]:
    """Bind positional arguments 1-to-1 to `old`, refusing spreads/comments."""
    children = args.named_children
    bound: dict[int, _Binding] = {}
    for position, child in enumerate(children):
        if child.type in forbidden_types:
            raise _Unmapped(
                cs.SIGNATURE_SITE_UNREADABLE.format(text=_text(child, source))
            )
        if position >= len(old):
            raise _Unmapped(
                cs.SIGNATURE_SITE_TOO_MANY.format(
                    given=len(children), declared=len(old)
                )
            )
        bound[position] = _Binding(
            _text(child, source),
            False,
            position,
            (child.start_byte, child.end_byte),
            child.type in inert_types,
        )
    return bound


def no_receiver(
    qn: str, label: str, specs: list[ParamSpec], node: Node, source: bytes
) -> str | None:
    """Receiver hook for dialects whose `this` is implicit outside parameters."""
    _ = qn, label, specs, node, source
    return None


def pop_leading_receiver(
    specs: list[ParamSpec],
    node: Node,
    receiver_predicate: Callable[[Node], bool],
) -> str | None:
    """Pop and return the leading receiver parameter text when `receiver_predicate` matches."""
    params = node.child_by_field_name(cs.FIELD_PARAMETERS)
    if (
        specs
        and params is not None
        and params.named_children
        and receiver_predicate(params.named_children[0])
    ):
        return specs.pop(0).text
    return None


def typed_param_extractor(
    extract: Callable[[Node, bytes], tuple[str, str, bool] | None],
) -> Callable[[Node, bytes], ParamSpec | None]:
    """Adapt a `(name, annotation, has_default)` extractor into a `ParamSpec` extractor."""

    def _extract_spec(child: Node, source: bytes) -> ParamSpec | None:
        parsed = extract(child, source)
        if parsed is None:
            return None
        name, annotation, has_default = parsed
        return ParamSpec(name, _text(child, source), annotation, has_default)

    return _extract_spec


def collect_param_specs(
    params: Node,
    source: bytes,
    qn: str,
    *,
    extract_spec: Callable[[Node, bytes], ParamSpec | None],
    receiver_predicate: Callable[[Node], bool] | None = None,
    receiver_name: str = "",
) -> list[ParamSpec]:
    """Collect `ParamSpec` entries from `params`, with optional index-0 receiver."""
    specs: list[ParamSpec] = []
    for index, child in enumerate(params.named_children):
        if index == 0 and receiver_predicate is not None and receiver_predicate(child):
            specs.append(ParamSpec(receiver_name, _text(child, source), None, False))
            continue
        spec = extract_spec(child, source)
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


def collect_typed_params(
    params: Node,
    source: bytes,
    qn: str,
    *,
    extract: Callable[[Node, bytes], tuple[str, str, bool] | None],
) -> list[ParamSpec]:
    """Parse typed parameter children with duplicate-name and unsupported guards."""
    return collect_param_specs(
        params, source, qn, extract_spec=typed_param_extractor(extract)
    )


def probe_node(
    parser: Parser,
    code: str,
    node_type: str | None = None,
    *,
    single_root_child: bool = False,
    unique_top_level: bool = False,
) -> tuple[Node, bytes] | None:
    """Parse synthetic `code` cleanly and return `(target_node, probe_bytes)`."""
    probe = code.encode(cs.ENCODING_UTF8)
    root = parser.parse(probe).root_node
    if root.has_error or (single_root_child and root.named_child_count != 1):
        return None
    if node_type is None:
        target = root.named_children[0] if root.named_child_count == 1 else None
    elif unique_top_level:
        matches = [c for c in root.named_children if c.type == node_type]
        target = matches[0] if len(matches) == 1 else None
    else:
        target = first_node_of_type(root, node_type)
    return (target, probe) if target is not None else None


def probe_params(
    parser: Parser,
    code: str,
    *,
    node_type: str | None = None,
    single_root_child: bool = False,
    unique_top_level: bool = False,
    params_extractor: Callable[[Node], Node | None] | None = None,
) -> tuple[Node, bytes] | None:
    """Parse synthetic `code` and return `(parameters_node, probe_bytes)` or None."""
    probed = probe_node(
        parser,
        code,
        node_type,
        single_root_child=single_root_child,
        unique_top_level=unique_top_level,
    )
    if probed is None:
        return None
    target, probe = probed
    pnode = (
        params_extractor(target)
        if params_extractor is not None
        else target.child_by_field_name(cs.FIELD_PARAMETERS)
    )
    return (pnode, probe) if pnode is not None else None


def parse_probed_new_param(
    text: str,
    old: Mapping[str, ParamSpec],
    *,
    probe_fn: Callable[[str], tuple[Node, bytes] | None],
    extract_param: Callable[[Node, bytes], ParamSpec | None],
    language_label: str,
    expected_param: str,
    error_template: str = cs.SIGNATURE_DIALECT_BAD_PARAM,
) -> ParamSpec:
    """Carry an existing parameter by name, or probe and parse one new parameter."""
    stripped = text.strip()
    if stripped in old:
        return old[stripped]
    probed = probe_fn(f"({stripped})")
    children = probed[0].named_children if probed is not None else []
    spec = (
        extract_param(children[0], probed[1])
        if probed is not None and len(children) == 1
        else None
    )
    if spec is None:
        raise SignatureRefused(
            error_template.format(
                language=language_label, text=stripped, expected=expected_param
            )
        )
    return spec


def _probe_single_call_arg(
    root: Node, call_node_type: str, single_statement: bool
) -> Node | None:
    if single_statement:
        if root.named_child_count != 1:
            return None
        stmt = root.named_children[0]
        call = stmt.named_children[0] if stmt.named_children else None
        if call is None or call.type != call_node_type:
            return None
    else:
        call = first_node_of_type(root, call_node_type)
    args = call.child_by_field_name(cs.FIELD_ARGUMENTS) if call is not None else None
    if args is None or len(args.named_children) != 1:
        return None
    return args.named_children[0]


def check_positional_literal(
    parser: Parser,
    spec: ParamSpec,
    literal: str,
    *,
    call_probe_template: str,
    call_node_type: str,
    language_label: str,
    forbidden_args: frozenset[str] = frozenset(),
    single_statement: bool = False,
    validate_arg: Callable[[Node], bool] | None = None,
    error_template: str = cs.SIGNATURE_DIALECT_BAD_LITERAL,
) -> None:
    """Probe `literal` as a single call argument and refuse if invalid."""
    probe = call_probe_template.format(args=literal).encode(cs.ENCODING_UTF8)
    root = parser.parse(probe).root_node
    arg = (
        None
        if root.has_error
        else _probe_single_call_arg(root, call_node_type, single_statement)
    )
    valid = (
        arg is not None
        and arg.type not in forbidden_args
        and (validate_arg is None or validate_arg(arg))
        and _text(arg, probe) == literal.strip()
    )
    if not valid:
        raise SignatureRefused(
            error_template.format(
                literal=literal, name=spec.name, language=language_label
            )
        )


def site_argument_list(header: _Header, call: Node, source: bytes) -> Node:
    """Extract an `argument_list` child node from a call expression."""
    _ = header
    args = call.child_by_field_name(cs.FIELD_ARGUMENTS)
    if args is None or args.type != "argument_list":
        raise _Unmapped(
            cs.SIGNATURE_SITE_UNREADABLE.format(text=_text(args or call, source))
        )
    return args


def resolve_ordered_site_values(
    new: Sequence[ParamSpec],
    sources: Sequence[_Source | None],
    bound: Mapping[int, _Binding],
) -> list[tuple[str, _Binding | None] | None]:
    """Resolve call-site values in new parameter order, checking side-effect order."""
    values = [
        _value_at_site(spec, source, bound)
        for spec, source in zip(new, sources, strict=True)
    ]
    written = [found[1].position for found in values if found and found[1]]
    if _order_matters(values) and written != sorted(written):
        raise _Unmapped(
            cs.SIGNATURE_SITE_REORDERS_EFFECTS.format(
                text=cs.SEPARATOR_COMMA_SPACE.join(
                    found[0] for found in values if found
                )
            )
        )
    while values and values[-1] is None:
        values.pop()
    return values


def render_positional_arguments(
    new: Sequence[ParamSpec],
    sources: Sequence[_Source | None],
    bound: Mapping[int, _Binding],
    *,
    skipped_token: str | None = None,
) -> str:
    """Render a positional call argument list, checking side-effect order."""
    values = resolve_ordered_site_values(new, sources, bound)
    parts: list[str] = []
    for spec, found in zip(new[: len(values)], values, strict=True):
        if found is not None:
            parts.append(found[0])
        elif skipped_token is not None:
            parts.append(skipped_token)
        else:
            raise _Unmapped(cs.SIGNATURE_SITE_NO_VALUE.format(name=spec.name))
    return f"({cs.SEPARATOR_COMMA_SPACE.join(parts)})"


def render_plain_positional_arguments(
    new: Sequence[ParamSpec],
    sources: Sequence[_Source | None],
    bound: Mapping[int, _Binding],
) -> str:
    """Render a positional call argument list without skipped-argument tokens."""
    return render_positional_arguments(new, sources, bound, skipped_token=None)


class PositionalDialectSpec(NamedTuple):
    """Declarative specification for a positional-argument `SignatureDialect`."""

    language: cs.SupportedLanguage
    language_label: str
    params_of: Callable[[Node, bytes, str], list[ParamSpec]]
    extract_new_param: Callable[[Node, bytes], ParamSpec | None]
    expected_param: str
    param_probe_template: str
    call_probe_template: str
    call_node_type: str
    forbidden_args: frozenset[str] = frozenset()
    inert_args: frozenset[str] = frozenset()
    definitions: frozenset[str] = frozenset()
    constructors: frozenset[str] = frozenset()
    find_definition: Callable[[Node, str, int, int], Node | None] | None = None
    probe_node_type: str | None = None
    probe_single_root_child: bool = False
    probe_unique_top_level: bool = False
    probe_header_fn: Callable[[_Header, str], tuple[Node, bytes] | None] | None = None
    call_single_statement: bool = False
    validate_literal_arg: Callable[[Node], bool] | None = None
    bad_param_template: str = cs.SIGNATURE_DIALECT_BAD_PARAM
    bad_literal_template: str = cs.SIGNATURE_DIALECT_BAD_LITERAL
    invalid_header_template: str = cs.SIGNATURE_DIALECT_INVALID_HEADER
    uses_fn: Callable[[_Header, str], bool] | None = None
    added_uses_fn: Callable[[_Header, str], bool] | None = None
    added_uses_fields: tuple[str, ...] = ()
    added_ident_types: frozenset[str] = _DEFAULT_IDENT_TYPES
    dropped_note: str = ""
    pre_body_check: (
        Callable[[Sequence[_Header], Sequence[str], Sequence[ParamSpec]], None] | None
    ) = None
    refuse_body_conflicts: (
        Callable[
            [
                Sequence[_Header],
                Sequence[str],
                Sequence[ParamSpec],
                Sequence[tuple[str, str]],
            ],
            None,
        ]
        | None
    ) = None
    format_header: Callable[[_Header, Sequence[ParamSpec], set[str]], str] | None = None
    pre_header_check: Callable[[_Header, Sequence[ParamSpec]], None] | None = None
    post_probe_header: Callable[[_Header, Node, bytes], None] | None = None
    take_receiver: Callable[[str, str, list[ParamSpec], Node, bytes], str | None] = (
        no_receiver
    )
    site_arguments: Callable[[_Header, Node, bytes], Node] = site_argument_list
    bind_arguments: (
        Callable[[Node, bytes, Sequence[ParamSpec]], dict[int, _Binding]] | None
    ) = None
    render_arguments: (
        Callable[
            [Sequence[ParamSpec], Sequence[_Source | None], Mapping[int, _Binding]], str
        ]
        | None
    ) = None
    skipped_argument_token: str | None = None
    defaults_last: bool = True
    params_node: Callable[[Node], Node | None] | None = None
    new_qn: Callable[[_Header, str], str] | None = None


def _dialect_probe(
    spec: PositionalDialectSpec, params: str
) -> tuple[Node, bytes] | None:
    return probe_params(
        parser_for(spec.language),
        spec.param_probe_template.format(params=params),
        node_type=spec.probe_node_type,
        single_root_child=spec.probe_single_root_child,
        unique_top_level=spec.probe_unique_top_level,
        params_extractor=spec.params_node,
    )


def _resolve_added_uses(
    spec: PositionalDialectSpec,
) -> Callable[[_Header, str], bool] | None:
    if spec.added_uses_fn is not None:
        return spec.added_uses_fn
    if not spec.added_uses_fields:
        return None

    def _uses_added(header: _Header, name: str) -> bool:
        return uses_in_signature_or_body(
            header, name, spec.added_uses_fields, spec.added_ident_types
        )

    return _uses_added


def _dialect_refuse_body_conflicts(
    spec: PositionalDialectSpec,
    headers: Sequence[_Header],
    old_names: Sequence[str],
    new: Sequence[ParamSpec],
    renamed: Sequence[tuple[str, str]],
) -> None:
    if spec.refuse_body_conflicts is not None:
        spec.refuse_body_conflicts(headers, old_names, new, renamed)
        return
    if spec.pre_body_check is not None:
        spec.pre_body_check(headers, old_names, new)
    refuse_positional_body_conflicts(
        headers,
        old_names,
        new,
        renamed,
        language_label=spec.language_label,
        uses_fn=spec.uses_fn or uses_in_body,
        added_uses_fn=_resolve_added_uses(spec),
        dropped_note=spec.dropped_note,
    )


def _dialect_definition_edits(
    spec: PositionalDialectSpec,
    header: _Header,
    new: Sequence[ParamSpec],
    carried: set[str],
    renamed: Sequence[tuple[str, str]],
) -> list[_Edit]:
    _ = renamed
    if spec.pre_header_check is not None:
        spec.pre_header_check(header, new)
    params = (
        spec.format_header(header, new, carried)
        if spec.format_header is not None
        else format_header_params(header, new, carried)
    )
    probed = (
        spec.probe_header_fn(header, params)
        if spec.probe_header_fn is not None
        else _dialect_probe(spec, params)
    )
    if probed is None:
        raise SignatureRefused(
            spec.invalid_header_template.format(
                qn=header.qn, language=spec.language_label, text=params
            )
        )
    if spec.post_probe_header is not None:
        spec.post_probe_header(header, probed[0], probed[1])
    return [_Edit(header.path, header.span, params)]


def _dialect_parse_new_param(
    spec: PositionalDialectSpec, text: str, old: Mapping[str, ParamSpec]
) -> ParamSpec:
    return parse_probed_new_param(
        text,
        old,
        probe_fn=partial(_dialect_probe, spec),
        extract_param=spec.extract_new_param,
        language_label=spec.language_label,
        expected_param=spec.expected_param,
        error_template=spec.bad_param_template,
    )


def _dialect_check_literal(
    spec: PositionalDialectSpec, param_spec: ParamSpec, literal: str
) -> None:
    check_positional_literal(
        parser_for(spec.language),
        param_spec,
        literal,
        call_probe_template=spec.call_probe_template,
        call_node_type=spec.call_node_type,
        language_label=spec.language_label,
        forbidden_args=spec.forbidden_args,
        single_statement=spec.call_single_statement,
        validate_arg=spec.validate_literal_arg,
        error_template=spec.bad_literal_template,
    )


def build_positional_dialect(spec: PositionalDialectSpec) -> SignatureDialect:
    """Build a `SignatureDialect` from a declarative `PositionalDialectSpec`."""
    render_args = spec.render_arguments or (
        partial(render_positional_arguments, skipped_token=spec.skipped_argument_token)
        if spec.skipped_argument_token is not None
        else render_plain_positional_arguments
    )
    return SignatureDialect(
        find_definition=spec.find_definition
        or partial(
            find_definition_with_constructors,
            definitions=spec.definitions,
            constructors=spec.constructors,
        ),
        params_of=spec.params_of,
        take_receiver=spec.take_receiver,
        parse_new_param=partial(_dialect_parse_new_param, spec),
        check_literal=partial(_dialect_check_literal, spec),
        refuse_body_conflicts=partial(_dialect_refuse_body_conflicts, spec),
        definition_edits=partial(_dialect_definition_edits, spec),
        site_arguments=spec.site_arguments,
        bind_arguments=spec.bind_arguments
        or partial(
            bind_positional_arguments,
            forbidden_types=spec.forbidden_args,
            inert_types=spec.inert_args,
        ),
        render_arguments=render_args,
        defaults_last=spec.defaults_last,
        params_node=spec.params_node,
        new_qn=spec.new_qn,
    )
