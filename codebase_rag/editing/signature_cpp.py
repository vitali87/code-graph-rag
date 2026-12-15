"""C++ dialect for `change_signature` (issue #1908)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from tree_sitter import Node, Parser

from .. import constants as cs
from ..parser_loader import load_parsers
from .signature_c import (
    c_like_definition_edits,
    check_c_like_literal,
    declarator_name_node,
    extract_c_like_params,
    find_c_definition,
    params_node,
    parse_c_like_new_param,
    refuse_c_like_body_conflicts,
    unwrap_function_declarator,
)
from .signature_positional import (
    bind_positional_arguments,
    no_receiver,
    render_plain_positional_arguments,
    site_argument_list,
)
from .signature_spec import (
    ParamSpec,
    SignatureDialect,
    SignatureRefused,
    _Binding,
    _Edit,
    _Header,
)

_FORBIDDEN_ARGS = frozenset({"parameter_pack_expansion", "comment"})
_INERT = frozenset(
    {
        "identifier",
        "number_literal",
        "char_literal",
        "string_literal",
        "raw_string_literal",
        "concatenated_string",
        "true",
        "false",
        "null",
        "nullptr",
        "this",
    }
)
_PARAM_TYPES = frozenset({"parameter_declaration", "optional_parameter_declaration"})
_FIELD_TYPE = "type"
_EXPECTED_PARAM = "`type name` or `type name = default`"


def _parser() -> Parser:
    parsers, _queries = load_parsers()
    return parsers[cs.SupportedLanguage.CPP]


def _check_supported_function(params: Node, qn: str) -> None:
    func = params.parent
    while func is not None and func.type not in (
        "function_definition",
        "declaration",
        "field_declaration",
    ):
        func = func.parent
    if func is None:
        return
    decl = unwrap_function_declarator(func)
    ident = declarator_name_node(decl) if decl is not None else None
    if ident is not None and ident.type == "operator_name":
        raise SignatureRefused(
            f"Cannot change the signature of {qn}: an operator overload has fixed arity"
        )
    if func.child_by_field_name(_FIELD_TYPE) is None or (
        ident is not None and ident.type == "destructor_name"
    ):
        raise SignatureRefused(cs.SIGNATURE_JS_CONSTRUCTOR.format(qn=qn))


def _params_of(params: Node, source: bytes, qn: str) -> list[ParamSpec]:
    _check_supported_function(params, qn)
    return extract_c_like_params(params, source, qn, _PARAM_TYPES)


def _parse_new_param(text: str, old: Mapping[str, ParamSpec]) -> ParamSpec:
    return parse_c_like_new_param(
        _parser(),
        text,
        old,
        param_types=_PARAM_TYPES,
        language="C++",
        expected=_EXPECTED_PARAM,
    )


def _check_literal(spec: ParamSpec, literal: str) -> None:
    check_c_like_literal(
        _parser(), spec, literal, forbidden_args=_FORBIDDEN_ARGS, language="C++"
    )


def _refuse_body_conflicts(
    headers: Sequence[_Header],
    old_names: Sequence[str],
    new: Sequence[ParamSpec],
    renamed: Sequence[tuple[str, str]],
) -> None:
    refuse_c_like_body_conflicts(headers, old_names, new, renamed, language="C++")


def _definition_edits(
    header: _Header,
    new: Sequence[ParamSpec],
    carried: set[str],
    renamed: Sequence[tuple[str, str]],
) -> list[_Edit]:
    _ = renamed
    return c_like_definition_edits(_parser(), header, new, carried, language="C++")


def _bind_arguments(
    args: Node, source: bytes, old: Sequence[ParamSpec]
) -> dict[int, _Binding]:
    return bind_positional_arguments(
        args, source, old, forbidden_types=_FORBIDDEN_ARGS, inert_types=_INERT
    )


CPP = SignatureDialect(
    find_definition=find_c_definition,
    params_of=_params_of,
    take_receiver=no_receiver,
    parse_new_param=_parse_new_param,
    check_literal=_check_literal,
    refuse_body_conflicts=_refuse_body_conflicts,
    definition_edits=_definition_edits,
    site_arguments=site_argument_list,
    bind_arguments=_bind_arguments,
    render_arguments=render_plain_positional_arguments,
    defaults_last=True,
    params_node=params_node,
)
