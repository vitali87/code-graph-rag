"""C dialect and shared C/C++ declarator helpers for `change_signature` (issue #1908)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from tree_sitter import Node, Parser

from .. import constants as cs
from ..parser_loader import load_parsers
from .signature_bind import _text
from .signature_positional import (
    bind_positional_arguments,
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

_IDENT_TYPES = frozenset({"identifier"})
_ADDED_IDENT_TYPES = frozenset({"identifier", "type_identifier", "field_identifier"})
_FORBIDDEN_ARGS = frozenset({"comment"})
_INERT = frozenset(
    {
        "identifier",
        "number_literal",
        "char_literal",
        "string_literal",
        "concatenated_string",
        "true",
        "false",
        "null",
    }
)
_WRAPPING_DECLARATORS = frozenset(
    {
        "pointer_declarator",
        "reference_declarator",
        "array_declarator",
        "parenthesized_declarator",
        "attributed_declarator",
    }
)
_FIELD_DECLARATOR = "declarator"
_FIELD_TYPE = "type"
_EXPECTED_PARAM = "`type name`"


def _parser() -> Parser:
    parsers, _queries = load_parsers()
    return parsers[cs.SupportedLanguage.C]


def unwrap_function_declarator(func_node: Node) -> Node | None:
    """Walk pointer/reference/attributed declarators to `function_declarator`."""
    current = func_node.child_by_field_name(_FIELD_DECLARATOR)
    while current is not None:
        if current.type == "function_declarator":
            return current
        if current.type not in _WRAPPING_DECLARATORS:
            return None
        inner = current.child_by_field_name(_FIELD_DECLARATOR)
        if inner is None:
            inner = next(
                (c for c in current.named_children if c.type != "type_qualifier"),
                None,
            )
        current = inner
    return None


def declarator_name_node(func_decl: Node) -> Node | None:
    """Return the leaf identifier node naming a `function_declarator`."""
    inner = func_decl.child_by_field_name(_FIELD_DECLARATOR)
    while inner is not None:
        if inner.type in (
            "identifier",
            "field_identifier",
            "destructor_name",
            "operator_name",
        ):
            return inner
        if inner.type == "qualified_identifier":
            inner = inner.child_by_field_name(cs.FIELD_NAME)
        elif inner.type == "parenthesized_declarator":
            inner = inner.named_children[0] if inner.named_children else None
        else:
            return None
    return None


def param_declarator_name(param_decl: Node) -> Node | None:
    """Extract the identifier node from a C/C++ parameter declarator."""
    current = param_decl.child_by_field_name(_FIELD_DECLARATOR)
    while current is not None:
        if current.type == "identifier":
            return current
        if current.type not in _WRAPPING_DECLARATORS:
            return None
        inner = current.child_by_field_name(_FIELD_DECLARATOR)
        if inner is None:
            # `reference_declarator` stores its inner declarator as a named child.
            inner = next(
                (c for c in current.named_children if c.type != "type_qualifier"),
                None,
            )
        current = inner
    return None


def params_node(func_node: Node) -> Node | None:
    """Return the `parameter_list` inside a C/C++ `function_definition`."""
    decl = unwrap_function_declarator(func_node)
    return decl.child_by_field_name(cs.FIELD_PARAMETERS) if decl is not None else None


def find_c_definition(root: Node, name: str, start: int, end: int) -> Node | None:
    """Find a C/C++ `function_definition` named `name` starting in start..end."""
    wanted = name.encode(cs.ENCODING_UTF8)
    stack: list[Node] = [root]
    while stack:
        node = stack.pop()
        if (
            node.type == "function_definition"
            and start <= node.start_point[0] + 1 <= end
        ):
            decl = unwrap_function_declarator(node)
            ident = declarator_name_node(decl) if decl is not None else None
            if ident is not None and ident.text == wanted:
                return node
        if node.start_point[0] < end and node.end_point[0] >= start - 1:
            stack.extend(reversed(node.children))
    return None


def is_void_only_params(params: Node, source: bytes) -> bool:
    children = params.named_children
    if len(children) != 1 or children[0].type != "parameter_declaration":
        return False
    return (
        children[0].child_by_field_name(_FIELD_DECLARATOR) is None
        and _text(children[0], source) == "void"
    )


def _params_of(params: Node, source: bytes, qn: str) -> list[ParamSpec]:
    if is_void_only_params(params, source):
        return []
    specs: list[ParamSpec] = []
    for child in params.named_children:
        if child.type != "parameter_declaration":
            raise SignatureRefused(
                cs.SIGNATURE_JS_UNSUPPORTED_PARAMS.format(
                    qn=qn, text=_text(child, source)
                )
            )
        ident = param_declarator_name(child)
        type_node = child.child_by_field_name(_FIELD_TYPE)
        if ident is None or type_node is None:
            raise SignatureRefused(
                cs.SIGNATURE_JS_UNSUPPORTED_PARAMS.format(
                    qn=qn, text=_text(child, source)
                )
            )
        name = _text(ident, source)
        if any(seen.name == name for seen in specs):
            raise SignatureRefused(
                cs.SIGNATURE_JS_DUPLICATE_PARAM.format(qn=qn, name=name)
            )
        specs.append(
            ParamSpec(name, _text(child, source), _text(type_node, source), False)
        )
    return specs


def _take_receiver(
    qn: str, label: str, specs: list[ParamSpec], node: Node, source: bytes
) -> str | None:
    _ = qn, label, specs, node, source
    return None


def _probe_params(params: str) -> tuple[Node, bytes] | None:
    probe = f"void _{params} {{}}\n".encode(cs.ENCODING_UTF8)
    root = _parser().parse(probe).root_node
    if root.has_error:
        return None
    funcs = [c for c in root.named_children if c.type == "function_definition"]
    if len(funcs) != 1:
        return None
    node = params_node(funcs[0])
    return (node, probe) if node is not None else None


def _parse_new_param(text: str, old: Mapping[str, ParamSpec]) -> ParamSpec:
    stripped = text.strip()
    if stripped in old:
        return old[stripped]
    probed = _probe_params(f"({stripped})")
    children = probed[0].named_children if probed is not None else []
    if (
        probed is None
        or len(children) != 1
        or children[0].type != "parameter_declaration"
        or is_void_only_params(probed[0], probed[1])
    ):
        raise SignatureRefused(
            cs.SIGNATURE_DIALECT_BAD_PARAM.format(
                language="C", text=stripped, expected=_EXPECTED_PARAM
            )
        )
    ident = param_declarator_name(children[0])
    type_node = children[0].child_by_field_name(_FIELD_TYPE)
    if ident is None or type_node is None:
        raise SignatureRefused(
            cs.SIGNATURE_DIALECT_BAD_PARAM.format(
                language="C", text=stripped, expected=_EXPECTED_PARAM
            )
        )
    return ParamSpec(
        _text(ident, probed[1]),
        _text(children[0], probed[1]),
        _text(type_node, probed[1]),
        False,
    )


def _first_call(root: Node) -> Node | None:
    stack: list[Node] = [root]
    while stack:
        node = stack.pop()
        if node.type == "call_expression":
            return node
        stack.extend(reversed(node.children))
    return None


def _check_literal(spec: ParamSpec, literal: str) -> None:
    probe = f"void _(void) {{ _({literal}); }}\n".encode(cs.ENCODING_UTF8)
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
                literal=literal, name=spec.name, language="C"
            )
        )


def _uses(header: _Header, name: str) -> bool:
    body = header.function.child_by_field_name(cs.FIELD_BODY)
    return body is not None and has_identifier(body, name, _IDENT_TYPES)


def _uses_type_or_value(header: _Header, name: str) -> bool:
    for field in (cs.FIELD_BODY, _FIELD_TYPE):
        part = header.function.child_by_field_name(field)
        if part is not None and has_identifier(part, name, _ADDED_IDENT_TYPES):
            return True
    pnode = params_node(header.function)
    if pnode is not None:
        for child in pnode.named_children:
            type_node = child.child_by_field_name(_FIELD_TYPE)
            if type_node is not None and has_identifier(
                type_node, name, _ADDED_IDENT_TYPES
            ):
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
        language_label="C",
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
    pnode = params_node(header.function)
    if not new and pnode is not None and is_void_only_params(pnode, header.source):
        params = "(void)"
    else:
        params = format_header_params(header, new, carried)
    if _probe_params(params) is None:
        raise SignatureRefused(
            cs.SIGNATURE_DIALECT_INVALID_HEADER.format(
                qn=header.qn, language="C", text=params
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


C = SignatureDialect(
    find_definition=find_c_definition,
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
    params_node=params_node,
)
