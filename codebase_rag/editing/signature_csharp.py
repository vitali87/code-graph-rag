"""C# dialect for `change_signature` (issue #1908)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import NamedTuple

from tree_sitter import Node

from .. import constants as cs
from ..parsers.csharp import utils as csharp_utils
from .signature_bind import _text
from .signature_positional import (
    PositionalDialectSpec,
    build_positional_dialect,
    collect_typed_params,
    parser_for,
    probe_node,
    resolve_ordered_site_values,
    typed_param_extractor,
)
from .signature_spec import (
    ParamSpec,
    SignatureRefused,
    _Binding,
    _Header,
    _Source,
    _Unmapped,
)

_METHOD_DECL = "method_declaration"
_DEFINITIONS = frozenset({_METHOD_DECL, "local_function_statement"})
_CONSTRUCTORS = frozenset({"constructor_declaration"})
_FORBIDDEN_PARAM_MODIFIERS = frozenset({"ref", "out", "in", "this", "params", "scoped"})
_FORBIDDEN_ARG_KEYWORDS = frozenset({"ref", "out", "in"})
_FORBIDDEN_ARG_TYPES = frozenset({cs.TS_COMMENT, cs.TS_DOCUMENTATION_COMMENT})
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


def _has_forbidden_modifier(param: Node, source: bytes) -> bool:
    return any(
        child.type == "modifier" and _text(child, source) in _FORBIDDEN_PARAM_MODIFIERS
        for child in param.children
    )


def _has_default(param: Node) -> bool:
    return any(child.type == "=" for child in param.children)


def _extract_csharp_param(child: Node, source: bytes) -> tuple[str, str, bool] | None:
    if child.type != "parameter" or _has_forbidden_modifier(child, source):
        return None
    name_node = child.child_by_field_name(cs.FIELD_NAME)
    type_node = child.child_by_field_name(_FIELD_TYPE)
    if name_node is None or type_node is None:
        return None
    return _text(name_node, source), _text(type_node, source), _has_default(child)


def _params_of(params: Node, source: bytes, qn: str) -> list[ParamSpec]:
    if params.parent is not None and params.parent.type in _CONSTRUCTORS:
        raise SignatureRefused(cs.SIGNATURE_JS_CONSTRUCTOR.format(qn=qn))
    return collect_typed_params(params, source, qn, extract=_extract_csharp_param)


def _probe_method(method_name: str, params: str) -> tuple[Node, bytes] | None:
    return probe_node(
        parser_for(cs.SupportedLanguage.CSHARP),
        f"class _ {{ void {method_name}{params} {{}} }}\n",
        _METHOD_DECL,
    )


def _arg_has_ref_modifier(arg: Node) -> bool:
    return any(child.type in _FORBIDDEN_ARG_KEYWORDS for child in arg.children)


def _is_plain_csharp_arg(arg: Node) -> bool:
    return (
        arg.type == "argument"
        and arg.child_by_field_name(cs.FIELD_NAME) is None
        and not _arg_has_ref_modifier(arg)
    )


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
    values = resolve_ordered_site_values(new, sources, bound)
    parts = _format_rendered_args(new, values)
    return f"({cs.SEPARATOR_COMMA_SPACE.join(parts)})"


_CSHARP_STRING = "string"
_CSHARP_OBJECT = "object"
_ARRAY_SUFFIX = "[]"
_CSHARP_TYPE_ALIASES: dict[str, str] = {
    "SByte": "sbyte",
    "Byte": "byte",
    "Int16": "short",
    "UInt16": "ushort",
    "Int32": "int",
    "UInt32": "uint",
    "Int64": "long",
    "UInt64": "ulong",
    "IntPtr": "nint",
    "UIntPtr": "nuint",
    "Char": "char",
    "Single": "float",
    "Double": "double",
    "Decimal": "decimal",
    "Boolean": "bool",
    "String": _CSHARP_STRING,
    "Object": _CSHARP_OBJECT,
}
_CSHARP_NUMERIC_TYPES = frozenset(
    {
        "sbyte",
        "byte",
        "short",
        "ushort",
        "int",
        "uint",
        "long",
        "ulong",
        "nint",
        "nuint",
        "char",
        "float",
        "double",
        "decimal",
    }
)
_CSHARP_PRIMITIVE_TYPES = _CSHARP_NUMERIC_TYPES | frozenset({"bool"})
_CSHARP_ANY_SUPERTYPES = frozenset({_CSHARP_OBJECT, "dynamic", "ValueType"})
_CSHARP_BYREF_MODIFIERS = frozenset({"ref", "out"})


class _CSharpParamSig(NamedTuple):
    types: tuple[str, ...]
    min_arity: int
    is_params: bool
    has_ref_out: bool


def _normalize_csharp_type(raw: str) -> str:
    text = raw.strip()
    if text.startswith("global::"):
        text = text[len("global::") :]
    if text.endswith("?"):
        text = text[:-1].strip()
    suffix = ""
    while text.endswith(_ARRAY_SUFFIX):
        suffix += _ARRAY_SUFFIX
        text = text[:-2].strip()
    angle = text.find("<")
    if angle >= 0:
        text = text[:angle].strip()
    leaf = text.rsplit(cs.SEPARATOR_DOT, 1)[-1]
    if text in (leaf, f"System.{leaf}") and leaf in _CSHARP_TYPE_ALIASES:
        text = _CSHARP_TYPE_ALIASES[leaf]
    return f"{text}{suffix}"


def _csharp_types_could_overlap(a: str, b: str) -> bool:
    if a == b or a in _CSHARP_ANY_SUPERTYPES or b in _CSHARP_ANY_SUPERTYPES:
        return True
    if a in _CSHARP_NUMERIC_TYPES and b in _CSHARP_NUMERIC_TYPES:
        return True
    if a in _CSHARP_PRIMITIVE_TYPES and b in _CSHARP_PRIMITIVE_TYPES:
        return False
    if a in _CSHARP_PRIMITIVE_TYPES or b in _CSHARP_PRIMITIVE_TYPES:
        other = b if a in _CSHARP_PRIMITIVE_TYPES else a
        # A generic type parameter or interface/user type with implicit
        # conversion could still accept a primitive; `string` and arrays cannot.
        return other != _CSHARP_STRING and not other.endswith(_ARRAY_SUFFIX)
    if a.endswith(_ARRAY_SUFFIX) != b.endswith(_ARRAY_SUFFIX):
        other = b if a.endswith(_ARRAY_SUFFIX) else a
        return other != _CSHARP_STRING
    return True


def _csharp_method_param_sig(method: Node, source: bytes) -> _CSharpParamSig | None:
    params = method.child_by_field_name(cs.FIELD_PARAMETERS)
    if params is None:
        return None
    types: list[str] = []
    min_arity = 0
    is_params = False
    has_ref_out = False
    for child in params.named_children:
        if child.type != "parameter":
            continue
        mods = {
            _text(sub, source)
            for sub in child.children
            if sub.type == "modifier" or not sub.is_named
        }
        if mods & _CSHARP_BYREF_MODIFIERS:
            has_ref_out = True
        if "params" in mods:
            is_params = True
        type_node = child.child_by_field_name(_FIELD_TYPE)
        types.append(
            _normalize_csharp_type(_text(type_node, source))
            if type_node is not None
            else _CSHARP_OBJECT
        )
        if not _has_default(child) and "params" not in mods:
            min_arity += 1
    return _CSharpParamSig(tuple(types), min_arity, is_params, has_ref_out)


def _csharp_params_sig_accepts(args: Sequence[str], callee: _CSharpParamSig) -> bool:
    fixed = callee.types[:-1]
    if len(args) < callee.min_arity:
        return False
    if not all(
        _csharp_types_could_overlap(a, p) for a, p in zip(args, fixed, strict=False)
    ):
        return False
    tail = args[len(fixed) :]
    arr_type = callee.types[-1]
    elem = arr_type[:-2] if arr_type.endswith(_ARRAY_SUFFIX) else arr_type
    if len(tail) == 1 and _csharp_types_could_overlap(tail[0], arr_type):
        return True
    return all(_csharp_types_could_overlap(a, elem) for a in tail)


def _csharp_sig_accepts(args: Sequence[str], callee: _CSharpParamSig) -> bool:
    if callee.has_ref_out:
        return False
    if callee.is_params and callee.types:
        return _csharp_params_sig_accepts(args, callee)
    if not (callee.min_arity <= len(args) <= len(callee.types)):
        return False
    return all(
        _csharp_types_could_overlap(a, p)
        for a, p in zip(args, callee.types, strict=False)
    )


def _csharp_any_prefix_captured(
    arg_types: Sequence[str], min_arity: int, callee: _CSharpParamSig
) -> bool:
    return any(
        _csharp_sig_accepts(arg_types[:arity], callee)
        for arity in range(min_arity, len(arg_types) + 1)
    )


def _csharp_call_arg_types(
    header: _Header, edited: Node, patched_source: bytes
) -> tuple[_CSharpParamSig, tuple[str, ...]] | None:
    params_node = edited.child_by_field_name(cs.FIELD_PARAMETERS)
    if params_node is None:
        return None
    new_specs = _params_of(params_node, patched_source, header.qn)
    old_types = tuple(_normalize_csharp_type(p.annotation or "") for p in header.params)
    new_types = tuple(_normalize_csharp_type(p.annotation or "") for p in new_specs)
    old_min = sum(1 for p in header.params if not p.has_default)
    new_min = sum(1 for p in new_specs if not p.has_default)
    new_sig = _CSharpParamSig(new_types, new_min, False, False)
    if new_types == old_types and new_min == old_min:
        return None
    old_by_name = {
        p.name: norm for p, norm in zip(header.params, old_types, strict=True)
    }
    call_args = tuple(
        old_by_name.get(spec.name, norm)
        for spec, norm in zip(new_specs, new_types, strict=True)
    )
    return new_sig, call_args


def _check_csharp_sibling(
    header: _Header,
    parent: str,
    method_name: str,
    sibling: Node,
    new_sig: _CSharpParamSig,
    call_args: tuple[str, ...],
) -> None:
    if sibling.type != _METHOD_DECL or sibling.id == header.function.id:
        return
    if csharp_utils.explicit_interface_name(
        sibling
    ) != csharp_utils.explicit_interface_name(header.function):
        return
    sib_name = sibling.child_by_field_name(cs.FIELD_NAME)
    if sib_name is None or _text(sib_name, header.source) != method_name:
        return
    sib_sig = _csharp_method_param_sig(sibling, header.source)
    if sib_sig is None:
        return
    sib_leaf = csharp_utils.member_qn_leaf(sibling) or method_name
    sibling_qn = f"{parent}{cs.SEPARATOR_DOT}{sib_leaf}"
    if not sib_sig.has_ref_out and sib_sig.types == new_sig.types:
        raise SignatureRefused(
            cs.SIGNATURE_OVERLOAD_COLLISION.format(qn=header.qn, target=sibling_qn)
        )
    if (
        _csharp_any_prefix_captured(call_args, new_sig.min_arity, sib_sig)
        or _csharp_any_prefix_captured(new_sig.types, new_sig.min_arity, sib_sig)
        or (
            not sib_sig.has_ref_out
            and _csharp_any_prefix_captured(sib_sig.types, sib_sig.min_arity, new_sig)
        )
    ):
        raise SignatureRefused(
            cs.SIGNATURE_OVERLOAD_AMBIGUOUS.format(qn=header.qn, sibling=sibling_qn)
        )


def _check_csharp_overload_ambiguity(
    header: _Header,
    edited: Node,
    patched_source: bytes,
    parent: str,
    method_name: str,
) -> None:
    container = header.function.parent
    if container is None:
        return
    changed = _csharp_call_arg_types(header, edited, patched_source)
    if changed is None:
        return
    new_sig, call_args = changed
    for sibling in container.named_children:
        _check_csharp_sibling(header, parent, method_name, sibling, new_sig, call_args)


def _find_method_at_offset(root: Node, start_byte: int) -> Node | None:
    stack: list[Node] = [root]
    while stack:
        node = stack.pop()
        if node.type == _METHOD_DECL and node.start_byte == start_byte:
            return node
        if node.start_byte <= start_byte < node.end_byte:
            stack.extend(reversed(node.named_children))
    return None


def _new_qn(header: _Header, params_text: str) -> str:
    if header.function.type != _METHOD_DECL:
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
        parser_for(cs.SupportedLanguage.CSHARP).parse(patched).root_node,
        header.function.start_byte,
    )
    edited_source = patched
    if edited is None:
        probed = _probe_method(method_name, params_text)
        if probed is None:
            return header.qn
        edited, edited_source = probed
    _check_csharp_overload_ambiguity(header, edited, edited_source, parent, method_name)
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


CSHARP = build_positional_dialect(
    PositionalDialectSpec(
        language=cs.SupportedLanguage.CSHARP,
        language_label="C#",
        params_of=_params_of,
        extract_new_param=typed_param_extractor(_extract_csharp_param),
        expected_param=_EXPECTED_PARAM,
        param_probe_template="class _ {{ void _{params} {{}} }}\n",
        probe_node_type=_METHOD_DECL,
        call_probe_template="class _ {{ void _() {{ _({args}); }} }}\n",
        call_node_type="invocation_expression",
        validate_literal_arg=_is_plain_csharp_arg,
        definitions=_DEFINITIONS,
        constructors=_CONSTRUCTORS,
        added_uses_fields=(
            cs.FIELD_BODY,
            _FIELD_RETURNS,
            _FIELD_TYPE,
            _FIELD_TYPE_PARAMETERS,
        ),
        bind_arguments=_bind_arguments,
        render_arguments=_render_arguments,
        defaults_last=True,
        new_qn=_new_qn,
    )
)
