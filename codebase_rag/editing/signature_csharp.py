"""C# dialect for `change_signature` (issue #1908)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from tree_sitter import Node, Parser

from .. import constants as cs
from ..parser_loader import load_parsers
from ..parsers.csharp import utils as csharp_utils
from .signature_bind import _order_matters, _text, _value_at_site
from .signature_positional import (
    find_named_definition,
    format_header_params,
    has_identifier,
    refuse_positional_body_conflicts,
)
from .signature_spec import (
    ParamSpec,
    SignatureDialect,
    SignatureRefused,
    _Binding,
    _Edit,
    _Header,
    _Source,
    _Unmapped,
)

_DEFINITIONS = frozenset({"method_declaration", "local_function_statement"})
_CONSTRUCTORS = frozenset({"constructor_declaration"})
_IDENT_TYPES = frozenset({"identifier"})
_FORBIDDEN_PARAM_MODIFIERS = frozenset({"ref", "out", "in", "this", "params", "scoped"})
_FORBIDDEN_ARG_KEYWORDS = frozenset({"ref", "out", "in"})
_FORBIDDEN_ARG_TYPES = frozenset({"comment"})
_INERT = frozenset(
    {
        "integer_literal",
        "real_literal",
        "character_literal",
        "string_literal",
        "verbatim_string_literal",
        "raw_string_literal",
        "boolean_literal",
        "null_literal",
        "default_expression",
        "this",
    }
)
_FIELD_TYPE = "type"
_FIELD_RETURNS = "returns"
_FIELD_TYPE_PARAMETERS = "type_parameters"
_EXPECTED_PARAM = "`Type name` or `Type name = default`"


def _parser() -> Parser:
    parsers, _queries = load_parsers()
    return parsers[cs.SupportedLanguage.CSHARP]


def _find_definition(root: Node, name: str, start: int, end: int) -> Node | None:
    if ctor := find_named_definition(root, name, start, end, _CONSTRUCTORS):
        return ctor
    return find_named_definition(root, name, start, end, _DEFINITIONS)


def _has_forbidden_modifier(param: Node, source: bytes) -> bool:
    return any(
        child.type == "modifier" and _text(child, source) in _FORBIDDEN_PARAM_MODIFIERS
        for child in param.children
    )


def _has_default(param: Node) -> bool:
    return any(child.type == "=" for child in param.children)


def _params_of(params: Node, source: bytes, qn: str) -> list[ParamSpec]:
    if params.parent is not None and params.parent.type in _CONSTRUCTORS:
        raise SignatureRefused(cs.SIGNATURE_JS_CONSTRUCTOR.format(qn=qn))
    specs: list[ParamSpec] = []
    for child in params.named_children:
        if child.type != "parameter" or _has_forbidden_modifier(child, source):
            raise SignatureRefused(
                cs.SIGNATURE_JS_UNSUPPORTED_PARAMS.format(
                    qn=qn, text=_text(child, source)
                )
            )
        name_node = child.child_by_field_name(cs.FIELD_NAME)
        type_node = child.child_by_field_name(_FIELD_TYPE)
        if name_node is None or type_node is None:
            raise SignatureRefused(
                cs.SIGNATURE_JS_UNSUPPORTED_PARAMS.format(
                    qn=qn, text=_text(child, source)
                )
            )
        name = _text(name_node, source)
        if any(seen.name == name for seen in specs):
            raise SignatureRefused(
                cs.SIGNATURE_JS_DUPLICATE_PARAM.format(qn=qn, name=name)
            )
        specs.append(
            ParamSpec(
                name,
                _text(child, source),
                _text(type_node, source),
                _has_default(child),
            )
        )
    return specs


def _take_receiver(
    qn: str, label: str, specs: list[ParamSpec], node: Node, source: bytes
) -> str | None:
    # C# binds `this` implicitly; extension-method `this` parameters are
    # refused in `_params_of`.
    _ = qn, label, specs, node, source
    return None


def _first_node_of_type(root: Node, node_type: str) -> Node | None:
    stack: list[Node] = [root]
    while stack:
        node = stack.pop()
        if node.type == node_type:
            return node
        stack.extend(reversed(node.children))
    return None


def _probe_method(method_name: str, params: str) -> tuple[Node, bytes] | None:
    probe = f"class _ {{ void {method_name}{params} {{}} }}\n".encode(cs.ENCODING_UTF8)
    root = _parser().parse(probe).root_node
    if root.has_error:
        return None
    method = _first_node_of_type(root, "method_declaration")
    return (method, probe) if method is not None else None


def _parse_new_param(text: str, old: Mapping[str, ParamSpec]) -> ParamSpec:
    stripped = text.strip()
    if stripped in old:
        return old[stripped]
    probed = _probe_method("_", f"({stripped})")
    params = (
        probed[0].child_by_field_name(cs.FIELD_PARAMETERS)
        if probed is not None
        else None
    )
    children = params.named_children if params is not None else []
    if (
        probed is None
        or len(children) != 1
        or children[0].type != "parameter"
        or _has_forbidden_modifier(children[0], probed[1])
    ):
        raise SignatureRefused(
            cs.SIGNATURE_DIALECT_BAD_PARAM.format(
                language="C#", text=stripped, expected=_EXPECTED_PARAM
            )
        )
    name_node = children[0].child_by_field_name(cs.FIELD_NAME)
    type_node = children[0].child_by_field_name(_FIELD_TYPE)
    if name_node is None or type_node is None:
        raise SignatureRefused(
            cs.SIGNATURE_DIALECT_BAD_PARAM.format(
                language="C#", text=stripped, expected=_EXPECTED_PARAM
            )
        )
    return ParamSpec(
        _text(name_node, probed[1]),
        _text(children[0], probed[1]),
        _text(type_node, probed[1]),
        _has_default(children[0]),
    )


def _check_literal(spec: ParamSpec, literal: str) -> None:
    probe = f"class _ {{ void _() {{ _({literal}); }} }}\n".encode(cs.ENCODING_UTF8)
    root = _parser().parse(probe).root_node
    call = _first_node_of_type(root, "invocation_expression")
    args = call.child_by_field_name(cs.FIELD_ARGUMENTS) if call is not None else None
    values = args.named_children if args is not None else []
    arg = values[0] if len(values) == 1 and values[0].type == "argument" else None
    if (
        root.has_error
        or arg is None
        or arg.child_by_field_name(cs.FIELD_NAME) is not None
        or _arg_has_ref_modifier(arg)
        or _text(arg, probe) != literal.strip()
    ):
        raise SignatureRefused(
            cs.SIGNATURE_DIALECT_BAD_LITERAL.format(
                literal=literal, name=spec.name, language="C#"
            )
        )


def _arg_has_ref_modifier(arg: Node) -> bool:
    return any(child.type in _FORBIDDEN_ARG_KEYWORDS for child in arg.children)


def _uses(header: _Header, name: str) -> bool:
    body = header.function.child_by_field_name(cs.FIELD_BODY)
    return body is not None and has_identifier(body, name, _IDENT_TYPES)


def _uses_type_or_value(header: _Header, name: str) -> bool:
    for field in (cs.FIELD_BODY, _FIELD_RETURNS, _FIELD_TYPE, _FIELD_TYPE_PARAMETERS):
        part = header.function.child_by_field_name(field)
        if part is not None and has_identifier(part, name, _IDENT_TYPES):
            return True
    params = header.function.child_by_field_name(cs.FIELD_PARAMETERS)
    if params is not None:
        for child in params.named_children:
            type_node = child.child_by_field_name(_FIELD_TYPE)
            if type_node is not None and has_identifier(type_node, name, _IDENT_TYPES):
                return True
    return False


def _refuse_body_conflicts(
    headers: Sequence[_Header],
    old_names: Sequence[str],
    new: Sequence[ParamSpec],
    renamed: Sequence[tuple[str, str]],
) -> None:
    refuse_positional_body_conflicts(
        headers,
        old_names,
        new,
        renamed,
        language_label="C#",
        uses_fn=_uses,
        added_uses_fn=_uses_type_or_value,
    )


def _definition_edits(
    header: _Header,
    new: Sequence[ParamSpec],
    carried: set[str],
    renamed: Sequence[tuple[str, str]],
) -> list[_Edit]:
    _ = renamed
    params = format_header_params(header, new, carried)
    if _probe_method("_", params) is None:
        raise SignatureRefused(
            cs.SIGNATURE_DIALECT_INVALID_HEADER.format(
                qn=header.qn, language="C#", text=params
            )
        )
    return [_Edit(header.path, header.span, params)]


def _site_arguments(header: _Header, call: Node, source: bytes) -> Node:
    _ = header
    args = call.child_by_field_name(cs.FIELD_ARGUMENTS)
    if args is None or args.type != "argument_list":
        raise _Unmapped(
            cs.SIGNATURE_SITE_UNREADABLE.format(text=_text(args or call, source))
        )
    return args


def _arg_value_node(arg: Node) -> Node | None:
    name_node = arg.child_by_field_name(cs.FIELD_NAME)
    exprs = [c for c in arg.named_children if name_node is None or c != name_node]
    return exprs[0] if len(exprs) == 1 else None


def _validate_arg_value(child: Node, source: bytes) -> Node:
    if (
        child.type in _FORBIDDEN_ARG_TYPES
        or child.type != "argument"
        or _arg_has_ref_modifier(child)
    ):
        raise _Unmapped(cs.SIGNATURE_SITE_UNREADABLE.format(text=_text(child, source)))
    value = _arg_value_node(child)
    if value is None:
        raise _Unmapped(cs.SIGNATURE_SITE_UNREADABLE.format(text=_text(child, source)))
    return value


def _bind_positional_slot(
    child: Node,
    source: bytes,
    position: int,
    out_of_order_named: bool,
    old: Sequence[ParamSpec],
    bound: Mapping[int, _Binding],
) -> int:
    if out_of_order_named:
        raise _Unmapped(cs.SIGNATURE_SITE_UNREADABLE.format(text=_text(child, source)))
    if position >= len(old):
        raise _Unmapped(
            cs.SIGNATURE_SITE_TOO_MANY.format(given=position + 1, declared=len(old))
        )
    if position in bound:
        raise _Unmapped(cs.SIGNATURE_SITE_DUPLICATE.format(name=old[position].name))
    return position


def _bind_arguments(
    args: Node, source: bytes, old: Sequence[ParamSpec]
) -> dict[int, _Binding]:
    by_name = {spec.name: index for index, spec in enumerate(old)}
    bound: dict[int, _Binding] = {}
    out_of_order_named = False
    for position, child in enumerate(args.named_children):
        value = _validate_arg_value(child, source)
        name_node = child.child_by_field_name(cs.FIELD_NAME)
        if name_node is not None:
            target = _bind_named_slot(name_node, source, by_name, bound)
            out_of_order_named = out_of_order_named or target != position
            is_named = True
        else:
            target = _bind_positional_slot(
                child, source, position, out_of_order_named, old, bound
            )
            is_named = False
        bound[target] = _Binding(
            _text(value, source),
            is_named,
            position,
            (value.start_byte, value.end_byte),
            value.type in _INERT,
        )
    return bound


def _bind_named_slot(
    name_node: Node,
    source: bytes,
    by_name: Mapping[str, int],
    bound: Mapping[int, _Binding],
) -> int:
    name = _text(name_node, source)
    if name not in by_name:
        raise _Unmapped(cs.SIGNATURE_SITE_UNKNOWN_KEYWORD.format(name=name))
    slot = by_name[name]
    if slot in bound:
        raise _Unmapped(cs.SIGNATURE_SITE_DUPLICATE.format(name=name))
    return slot


def _format_rendered_args(
    new: Sequence[ParamSpec],
    values: Sequence[tuple[str, _Binding | None] | None],
) -> list[str]:
    parts: list[str] = []
    skipped_any = False
    for spec, found in zip(new[: len(values)], values, strict=True):
        if found is None:
            if not spec.has_default:
                raise _Unmapped(cs.SIGNATURE_SITE_NO_VALUE.format(name=spec.name))
            skipped_any = True
            continue
        text, origin = found
        if skipped_any or (origin is not None and origin.keyword):
            parts.append(f"{spec.name}: {text}")
            skipped_any = True
        else:
            parts.append(text)
    return parts


def _render_arguments(
    new: Sequence[ParamSpec],
    sources: Sequence[_Source | None],
    bound: Mapping[int, _Binding],
) -> str:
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
    parts = _format_rendered_args(new, values)
    return f"({cs.SEPARATOR_COMMA_SPACE.join(parts)})"


def _find_method_at_offset(root: Node, start_byte: int) -> Node | None:
    stack: list[Node] = [root]
    while stack:
        node = stack.pop()
        if node.type == "method_declaration" and node.start_byte == start_byte:
            return node
        if node.start_byte <= start_byte < node.end_byte:
            stack.extend(reversed(node.named_children))
    return None


def _new_qn(header: _Header, params_text: str) -> str:
    if header.function.type != "method_declaration":
        return header.qn
    name_node = header.function.child_by_field_name(cs.FIELD_NAME)
    if name_node is None:
        return header.qn
    method_name = _text(name_node, header.source)
    old_leaf = csharp_utils.member_qn_leaf(header.function) or method_name
    suffix = f"{cs.SEPARATOR_DOT}{old_leaf}"
    parent = (
        header.qn[: -len(suffix)]
        if header.qn.endswith(suffix)
        else _csharp_parent_qn(header.qn, method_name)
    )
    if parent is None:
        return header.qn
    patched = (
        header.source[: header.span[0]]
        + params_text.encode(cs.ENCODING_UTF8)
        + header.source[header.span[1] :]
    )
    edited = _find_method_at_offset(
        _parser().parse(patched).root_node, header.function.start_byte
    )
    if edited is None:
        probed = _probe_method(method_name, params_text)
        if probed is None:
            return header.qn
        edited = probed[0]
    leaf = csharp_utils.member_qn_leaf(edited) or method_name
    return f"{parent}{cs.SEPARATOR_DOT}{leaf}"


def _csharp_parent_qn(qn: str, method_name: str) -> str | None:
    if qn.endswith(")"):
        marker = f"{cs.SEPARATOR_DOT}{method_name}("
        idx = qn.rfind(marker)
        return qn[:idx] if idx >= 0 else None
    suffix = f"{cs.SEPARATOR_DOT}{method_name}"
    if qn.endswith(suffix):
        return qn[: -len(suffix)]
    return None


CSHARP = SignatureDialect(
    find_definition=_find_definition,
    params_of=_params_of,
    take_receiver=_take_receiver,
    parse_new_param=_parse_new_param,
    check_literal=_check_literal,
    refuse_body_conflicts=_refuse_body_conflicts,
    definition_edits=_definition_edits,
    site_arguments=_site_arguments,
    bind_arguments=_bind_arguments,
    render_arguments=_render_arguments,
    defaults_last=True,
    new_qn=_new_qn,
)
