"""Rust dialect for `change_signature` (issue #1908)."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

from tree_sitter import Node, Parser

from .. import constants as cs
from ..parser_loader import load_parsers
from .signature_bind import _text
from .signature_positional import (
    bind_positional_arguments,
    find_named_definition,
    format_header_params,
    has_identifier,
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


def _parser() -> Parser:
    parsers, _queries = load_parsers()
    return parsers[cs.SupportedLanguage.RUST]


def _find_definition(root: Node, name: str, start: int, end: int) -> Node | None:
    return find_named_definition(root, name, start, end, _DEFINITIONS)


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
    specs: list[ParamSpec] = []
    for index, child in enumerate(params.named_children):
        if index == 0 and _is_self_param(child):
            specs.append(ParamSpec(_SELF, _text(child, source), None, False))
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


def _take_receiver(
    qn: str, label: object, specs: list[ParamSpec], node: Node, source: bytes
) -> str | None:
    params = node.child_by_field_name(cs.FIELD_PARAMETERS)
    if (
        specs
        and params is not None
        and params.named_children
        and _is_self_param(params.named_children[0])
    ):
        return specs.pop(0).text
    return None


def _probe_params(params: str, *, in_impl: bool = False) -> tuple[Node, bytes] | None:
    code = f"impl _ {{ fn _{params} {{}} }}\n" if in_impl else f"fn _{params} {{}}\n"
    probe = code.encode(cs.ENCODING_UTF8)
    root = _parser().parse(probe).root_node
    if root.has_error or root.named_child_count != 1:
        return None
    func = _first_function_item(root)
    if func is None:
        return None
    node = func.child_by_field_name(cs.FIELD_PARAMETERS)
    return (node, probe) if node is not None else None


def _first_function_item(root: Node) -> Node | None:
    stack: list[Node] = [root]
    while stack:
        node = stack.pop()
        if node.type == "function_item":
            return node
        stack.extend(reversed(node.children))
    return None


def _is_self_param(node: Node) -> bool:
    if node.type == "self_parameter":
        return True
    pattern = node.child_by_field_name(_FIELD_PATTERN)
    return pattern is not None and pattern.type == _SELF


def _parse_new_param(text: str, old: Mapping[str, ParamSpec]) -> ParamSpec:
    stripped = text.strip()
    if stripped in old:
        return old[stripped]
    probed = _probe_params(f"({stripped})")
    children = probed[0].named_children if probed is not None else []
    if len(children) == 1 and _is_self_param(children[0]):
        raise SignatureRefused(cs.SIGNATURE_RUST_SELF_CONFLICT.format(qn=stripped))
    spec = (
        _param_spec(children[0], probed[1])
        if probed is not None and len(children) == 1
        else None
    )
    if spec is None:
        raise SignatureRefused(
            cs.SIGNATURE_DIALECT_BAD_PARAM.format(
                language="Rust", text=stripped, expected=_EXPECTED_PARAM
            )
        )
    return spec


def _check_literal(spec: ParamSpec, literal: str) -> None:
    probe = f"fn _() {{ _({literal}); }}\n".encode(cs.ENCODING_UTF8)
    root = _parser().parse(probe).root_node
    call = _first_call(root)
    args = call.child_by_field_name(cs.FIELD_ARGUMENTS) if call is not None else None
    values = args.named_children if args is not None else []
    if (
        root.has_error
        or len(values) != 1
        or values[0].type in _FORBIDDEN_ARGS
        or _text(values[0], probe) != literal.strip()
    ):
        raise SignatureRefused(
            cs.SIGNATURE_DIALECT_BAD_LITERAL.format(
                literal=literal, name=spec.name, language="Rust"
            )
        )


def _first_call(root: Node) -> Node | None:
    stack: list[Node] = [root]
    while stack:
        node = stack.pop()
        if node.type == "call_expression":
            return node
        stack.extend(reversed(node.children))
    return None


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


def _refuse_body_conflicts(
    headers: Sequence[_Header],
    old_names: Sequence[str],
    new: Sequence[ParamSpec],
    renamed: Sequence[tuple[str, str]],
) -> None:
    for spec in new:
        if spec.name == _SELF:
            raise SignatureRefused(
                cs.SIGNATURE_RUST_SELF_CONFLICT.format(qn=headers[0].qn)
            )
    refuse_positional_body_conflicts(
        headers,
        old_names,
        new,
        renamed,
        language_label="Rust",
        uses_fn=_uses,
        added_uses_fn=_uses_for_added,
    )


def _definition_edits(
    header: _Header,
    new: Sequence[ParamSpec],
    carried: set[str],
    renamed: Sequence[tuple[str, str]],
) -> list[_Edit]:
    params = format_header_params(header, new, carried)
    if _probe_params(params, in_impl=header.receiver is not None) is None:
        raise SignatureRefused(
            cs.SIGNATURE_DIALECT_INVALID_HEADER.format(
                qn=header.qn, language="Rust", text=params
            )
        )
    return [_Edit(header.path, header.span, params)]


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
    return render_positional_arguments(new, sources, bound, skipped_token=None)


RUST = SignatureDialect(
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
)
