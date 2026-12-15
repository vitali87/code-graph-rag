"""Go dialect for `change_signature` (issue #1908)."""

from __future__ import annotations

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

_DEFINITIONS = frozenset({"function_declaration", "method_declaration", "method_elem"})
_IDENT_TYPES = frozenset({"identifier"})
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


def _parser() -> Parser:
    parsers, _queries = load_parsers()
    return parsers[cs.SupportedLanguage.GO]


def _find_definition(root: Node, name: str, start: int, end: int) -> Node | None:
    return find_named_definition(root, name, start, end, _DEFINITIONS)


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


def _take_receiver(
    qn: str, label: object, specs: list[ParamSpec], node: Node, source: bytes
) -> str | None:
    # Go writes the receiver outside `parameters` (`func (s *S) Run(...)`), so
    # nothing is popped from `specs` or prepended inside `parameters`.
    return None


def _probe_params(params: str) -> tuple[Node, bytes] | None:
    probe = f"package p\nfunc _{params} {{}}\n".encode(cs.ENCODING_UTF8)
    root = _parser().parse(probe).root_node
    if root.has_error:
        return None
    funcs = [c for c in root.named_children if c.type == "function_declaration"]
    if len(funcs) != 1:
        return None
    node = funcs[0].child_by_field_name(cs.FIELD_PARAMETERS)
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
    ):
        raise SignatureRefused(
            cs.SIGNATURE_DIALECT_BAD_PARAM.format(
                language="Go", text=stripped, expected=_EXPECTED_PARAM
            )
        )
    names = children[0].children_by_field_name(cs.FIELD_NAME)
    type_node = children[0].child_by_field_name(_FIELD_TYPE)
    if len(names) != 1 or type_node is None:
        raise SignatureRefused(
            cs.SIGNATURE_DIALECT_BAD_PARAM.format(
                language="Go", text=stripped, expected=_EXPECTED_PARAM
            )
        )
    name = _text(names[0], probed[1])
    type_text = _text(type_node, probed[1])
    return ParamSpec(name, _text(children[0], probed[1]), type_text, False)


def _check_literal(spec: ParamSpec, literal: str) -> None:
    probe = f"package p\nfunc _() {{ _({literal}) }}\n".encode(cs.ENCODING_UTF8)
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
                literal=literal, name=spec.name, language="Go"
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


def _uses(header: _Header, name: str) -> bool:
    body = header.function.child_by_field_name(cs.FIELD_BODY)
    return body is not None and has_identifier(body, name, _IDENT_TYPES)


def _uses_type_or_value(header: _Header, name: str) -> bool:
    """Detect value or type names a newly added Go parameter would shadow."""
    for field in (cs.FIELD_BODY, _FIELD_RESULT, _FIELD_RECEIVER):
        part = header.function.child_by_field_name(field)
        if part is not None and has_identifier(part, name, _ADDED_IDENT_TYPES):
            return True
    params = header.function.child_by_field_name(cs.FIELD_PARAMETERS)
    if params is not None:
        for child in params.named_children:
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
    refuse_positional_body_conflicts(
        headers,
        old_names,
        new,
        renamed,
        language_label="Go",
        uses_fn=_uses,
        added_uses_fn=_uses_type_or_value,
    )


def _definition_edits(
    header: _Header,
    new: Sequence[ParamSpec],
    carried: set[str],
    renamed: Sequence[tuple[str, str]],
) -> list[_Edit]:
    params = format_header_params(header, new, carried)
    if _probe_params(params) is None:
        raise SignatureRefused(
            cs.SIGNATURE_DIALECT_INVALID_HEADER.format(
                qn=header.qn, language="Go", text=params
            )
        )
    return [_Edit(header.path, header.span, params)]


def _site_arguments(header: _Header, call: Node, source: bytes) -> Node:
    args = call.child_by_field_name(cs.FIELD_ARGUMENTS)
    if args is None or args.type != "argument_list":
        raise _Unmapped(
            cs.SIGNATURE_SITE_UNREADABLE.format(text=_text(args or call, source))
        )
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


def _render_arguments(
    new: Sequence[ParamSpec],
    sources: Sequence[_Source | None],
    bound: Mapping[int, _Binding],
) -> str:
    return render_positional_arguments(new, sources, bound, skipped_token=None)


GO = SignatureDialect(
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
