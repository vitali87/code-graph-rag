"""C++ dialect for `change_signature` (issue #1908)."""

from __future__ import annotations

from tree_sitter import Node

from .. import constants as cs
from .signature_c import (
    _INERT as _C_INERT,
)
from .signature_c import (
    build_c_like_dialect,
    declarator_name_node,
    extract_c_like_params,
    unwrap_function_declarator,
)
from .signature_spec import ParamSpec, SignatureRefused

_INERT = _C_INERT | frozenset({"raw_string_literal", "nullptr", "this"})
_PARAM_TYPES = frozenset({"parameter_declaration", "optional_parameter_declaration"})
_FIELD_TYPE = "type"
_EXPECTED_PARAM = "`type name` or `type name = default`"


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


CPP = build_c_like_dialect(
    language=cs.SupportedLanguage.CPP,
    language_label="C++",
    param_types=_PARAM_TYPES,
    expected_param=_EXPECTED_PARAM,
    inert_args=_INERT,
    params_of=_params_of,
)
