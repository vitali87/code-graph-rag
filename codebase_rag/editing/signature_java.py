"""Java dialect for `change_signature` (issue #1908)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from tree_sitter import Node, Parser

from .. import constants as cs
from ..parser_loader import load_parsers
from ..parsers.java import utils as java_utils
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

_DEFINITIONS = frozenset({"method_declaration"})
_CONSTRUCTORS = frozenset(
    {"constructor_declaration", "compact_constructor_declaration"}
)
_IDENT_TYPES = frozenset({"identifier"})
_ADDED_IDENT_TYPES = frozenset({"identifier", "type_identifier"})
_FORBIDDEN_ARGS = frozenset({"line_comment", "block_comment"})
_INERT = frozenset(
    {
        "identifier",
        "decimal_integer_literal",
        "hex_integer_literal",
        "octal_integer_literal",
        "binary_integer_literal",
        "decimal_floating_point_literal",
        "hex_floating_point_literal",
        "character_literal",
        "string_literal",
        "text_block",
        "true",
        "false",
        "null_literal",
        "this",
    }
)
_FIELD_TYPE = "type"
_FIELD_TYPE_PARAMETERS = "type_parameters"
_EXPECTED_PARAM = "`Type name`"


def _parser() -> Parser:
    parsers, _queries = load_parsers()
    return parsers[cs.SupportedLanguage.JAVA]


def _find_definition(root: Node, name: str, start: int, end: int) -> Node | None:
    if ctor := find_named_definition(root, name, start, end, _CONSTRUCTORS):
        return ctor
    return find_named_definition(root, name, start, end, _DEFINITIONS)


def _params_of(params: Node, source: bytes, qn: str) -> list[ParamSpec]:
    if params.parent is not None and params.parent.type in _CONSTRUCTORS:
        raise SignatureRefused(cs.SIGNATURE_JS_CONSTRUCTOR.format(qn=qn))
    specs: list[ParamSpec] = []
    for child in params.named_children:
        if child.type != "formal_parameter":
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
            ParamSpec(name, _text(child, source), _text(type_node, source), False)
        )
    return specs


def _take_receiver(
    qn: str, label: str, specs: list[ParamSpec], node: Node, source: bytes
) -> str | None:
    # Java binds `this` implicitly outside `formal_parameters` (explicit
    # `receiver_parameter` is rejected in `_params_of`).
    _ = qn, label, specs, node, source
    return None


def _probe_method(method_name: str, params: str) -> tuple[Node, bytes] | None:
    # `_` is a reserved keyword in Java 9+, so use an ordinary identifier.
    probe = f"class __CgrProbe {{ void {method_name}{params} {{}} }}\n".encode(
        cs.ENCODING_UTF8
    )
    root = _parser().parse(probe).root_node
    if root.has_error:
        return None
    method = _first_node_of_type(root, "method_declaration")
    return (method, probe) if method is not None else None


def _first_node_of_type(root: Node, node_type: str) -> Node | None:
    stack: list[Node] = [root]
    while stack:
        node = stack.pop()
        if node.type == node_type:
            return node
        stack.extend(reversed(node.children))
    return None


def _parse_new_param(text: str, old: Mapping[str, ParamSpec]) -> ParamSpec:
    stripped = text.strip()
    if stripped in old:
        return old[stripped]
    probed = _probe_method("__cgr_probe", f"({stripped})")
    params = (
        probed[0].child_by_field_name(cs.FIELD_PARAMETERS)
        if probed is not None
        else None
    )
    children = params.named_children if params is not None else []
    if probed is None or len(children) != 1 or children[0].type != "formal_parameter":
        raise SignatureRefused(
            cs.SIGNATURE_DIALECT_BAD_PARAM.format(
                language="Java", text=stripped, expected=_EXPECTED_PARAM
            )
        )
    name_node = children[0].child_by_field_name(cs.FIELD_NAME)
    type_node = children[0].child_by_field_name(_FIELD_TYPE)
    if name_node is None or type_node is None:
        raise SignatureRefused(
            cs.SIGNATURE_DIALECT_BAD_PARAM.format(
                language="Java", text=stripped, expected=_EXPECTED_PARAM
            )
        )
    return ParamSpec(
        _text(name_node, probed[1]),
        _text(children[0], probed[1]),
        _text(type_node, probed[1]),
        False,
    )


def _check_literal(spec: ParamSpec, literal: str) -> None:
    probe = (
        f"class __CgrProbe {{ void __cgr_probe() {{ __cgr_call({literal}); }} }}\n"
    ).encode(cs.ENCODING_UTF8)
    root = _parser().parse(probe).root_node
    call = _first_node_of_type(root, cs.TS_JAVA_METHOD_INVOCATION)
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
                literal=literal, name=spec.name, language="Java"
            )
        )


def _uses(header: _Header, name: str) -> bool:
    body = header.function.child_by_field_name(cs.FIELD_BODY)
    return body is not None and has_identifier(body, name, _IDENT_TYPES)


def _uses_type_or_value(header: _Header, name: str) -> bool:
    for field in (cs.FIELD_BODY, _FIELD_TYPE, _FIELD_TYPE_PARAMETERS):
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
    refuse_positional_body_conflicts(
        headers,
        old_names,
        new,
        renamed,
        language_label="Java",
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
    if _probe_method("__cgr_probe", params) is None:
        raise SignatureRefused(
            cs.SIGNATURE_DIALECT_INVALID_HEADER.format(
                qn=header.qn, language="Java", text=params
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


_JAVA_TYPE_PARAM_OWNERS = frozenset(
    {
        "class_declaration",
        "interface_declaration",
        "record_declaration",
        "method_declaration",
    }
)


def _strip_java_generics(type_text: str) -> str:
    """Erase generic `<...>` arguments from a Java parameter type."""
    out: list[str] = []
    depth = 0
    for ch in type_text:
        if ch == "<":
            depth += 1
        elif ch == ">" and depth:
            depth -= 1
        elif depth == 0:
            out.append(ch)
    return "".join(out).strip()


def _own_type_var_bounds(node: Node, source: bytes) -> dict[str, str]:
    bounds: dict[str, str] = {}
    for child in node.named_children:
        if child.type != "type_parameters":
            continue
        for param in child.named_children:
            if param.type != "type_parameter":
                continue
            ident = next(
                (c for c in param.named_children if c.type == "type_identifier"),
                None,
            )
            if ident is None:
                continue
            bound_node = next(
                (c for c in param.named_children if c.type == "type_bound"), None
            )
            leftmost = (
                _text(bound_node.named_children[0], source)
                if bound_node is not None and bound_node.named_children
                else "Object"
            )
            bounds[_text(ident, source)] = leftmost
    return bounds


_JAVA_NUMERIC_PRIMITIVES = frozenset(
    {"byte", "short", "char", "int", "long", "float", "double"}
)
_JAVA_BOXED_BY_PRIMITIVE: dict[str, frozenset[str]] = {
    "byte": frozenset({"Byte", "Number", "Comparable", "Serializable", "Object"}),
    "short": frozenset({"Short", "Number", "Comparable", "Serializable", "Object"}),
    "char": frozenset({"Character", "Comparable", "Serializable", "Object"}),
    "int": frozenset({"Integer", "Number", "Comparable", "Serializable", "Object"}),
    "long": frozenset({"Long", "Number", "Comparable", "Serializable", "Object"}),
    "float": frozenset({"Float", "Number", "Comparable", "Serializable", "Object"}),
    "double": frozenset({"Double", "Number", "Comparable", "Serializable", "Object"}),
    "boolean": frozenset({"Boolean", "Comparable", "Serializable", "Object"}),
}
_JAVA_ARRAY_SUPERTYPES = frozenset({"Object", "Cloneable", "Serializable"})


def _type_var_scopes(node: Node, source: bytes) -> tuple[dict[str, str], ...]:
    """Return lexical `(innermost, ..., outermost)` type-variable bound scopes at `node`."""
    scopes: list[dict[str, str]] = []
    cur: Node | None = node
    while cur is not None:
        if cur.type in _JAVA_TYPE_PARAM_OWNERS:
            if own := _own_type_var_bounds(cur, source):
                scopes.append(own)
        cur = cur.parent
    return tuple(scopes)


def _erase_java_type(type_text: str, scopes: Sequence[Mapping[str, str]]) -> str:
    """Erase generic arguments and resolve type variables in their declaring scope."""
    stripped = _strip_java_generics(type_text)
    suffix = ""
    base = stripped
    if base.endswith("..."):
        suffix = "..."
        base = base[:-3].strip()
    while base.endswith("[]"):
        suffix = "[]" + suffix
        base = base[:-2].strip()
    seen: set[tuple[int, str]] = set()
    scope_idx = 0
    while True:
        found_idx = next(
            (i for i in range(scope_idx, len(scopes)) if base in scopes[i]),
            None,
        )
        if found_idx is None or (found_idx, base) in seen:
            break
        seen.add((found_idx, base))
        base = _strip_java_generics(scopes[found_idx][base])
        scope_idx = found_idx
    return base + suffix


def _java_types_could_overlap(arg_type: str, param_type: str) -> bool:
    """Whether an expression of `arg_type` could match a sibling overload's `param_type`."""
    if arg_type == param_type:
        return True
    arg_is_prim = arg_type in _JAVA_BOXED_BY_PRIMITIVE
    param_is_prim = param_type in _JAVA_BOXED_BY_PRIMITIVE
    if arg_is_prim and param_is_prim:
        return (
            arg_type in _JAVA_NUMERIC_PRIMITIVES
            and param_type in _JAVA_NUMERIC_PRIMITIVES
        )
    if arg_is_prim:
        simple = param_type.rsplit(cs.SEPARATOR_DOT, 1)[-1]
        return simple in _JAVA_BOXED_BY_PRIMITIVE[arg_type]
    if param_is_prim:
        simple = arg_type.rsplit(cs.SEPARATOR_DOT, 1)[-1]
        return simple in _JAVA_BOXED_BY_PRIMITIVE[param_type]
    arg_is_arr = arg_type.endswith("[]")
    param_is_arr = param_type.endswith("[]")
    if arg_is_arr != param_is_arr:
        other = param_type if arg_is_arr else arg_type
        return other.rsplit(cs.SEPARATOR_DOT, 1)[-1] in _JAVA_ARRAY_SUPERTYPES
    return True


def _sibling_could_capture_calls(
    call_arg_types: Sequence[str], sib_erased: Sequence[str]
) -> bool:
    if sib_erased and sib_erased[-1].endswith("..."):
        fixed = sib_erased[:-1]
        elem = sib_erased[-1][:-3]
        if len(call_arg_types) < len(fixed):
            return False
        if not all(
            _java_types_could_overlap(a, p)
            for a, p in zip(call_arg_types, fixed, strict=False)
        ):
            return False
        tail = call_arg_types[len(fixed) :]
        if len(tail) == 1 and _java_types_could_overlap(tail[0], f"{elem}[]"):
            return True
        return all(_java_types_could_overlap(a, elem) for a in tail)
    return len(call_arg_types) == len(sib_erased) and all(
        _java_types_could_overlap(a, p)
        for a, p in zip(call_arg_types, sib_erased, strict=True)
    )


def _retype_call_arg_types(
    header: _Header,
    probed: tuple[Node, bytes],
    target_scopes: Sequence[Mapping[str, str]],
) -> tuple[str, ...] | None:
    """Erased argument types existing calls still pass when any parameter was retyped."""
    params_node = probed[0].child_by_field_name(cs.FIELD_PARAMETERS)
    if params_node is None:
        return None
    new_specs = _params_of(params_node, probed[1], header.qn)
    old_by_name = {
        p.name: _erase_java_type(p.annotation or "", target_scopes)
        for p in header.params
    }
    any_retyped = False
    arg_types: list[str] = []
    for spec in new_specs:
        new_erased = _erase_java_type(spec.annotation or "", target_scopes)
        if spec.name in old_by_name:
            old_erased = old_by_name[spec.name]
            if old_erased != new_erased:
                any_retyped = True
            arg_types.append(old_erased)
        else:
            arg_types.append(new_erased)
    return tuple(arg_types) if any_retyped else None


def _check_java_sibling_collision(
    header: _Header,
    parent_qn: str,
    method_name: str,
    sibling: Node,
    target_erased: tuple[str, ...],
    call_arg_types: tuple[str, ...] | None,
) -> None:
    if sibling.type != "method_declaration" or sibling.id == header.function.id:
        return
    info = java_utils.extract_method_info(sibling)
    if info.get(cs.FIELD_NAME) != method_name:
        return
    sib_raw = info.get(cs.KEY_PARAMETERS, [])
    sib_params = (
        [p for p in sib_raw if isinstance(p, str)] if isinstance(sib_raw, list) else []
    )
    sib_scopes = _type_var_scopes(sibling, header.source)
    sib_erased = tuple(_erase_java_type(p, sib_scopes) for p in sib_params)
    sig = f"({','.join(sib_params)})" if sib_params else cs.EMPTY_PARENS
    sibling_qn = f"{parent_qn}{cs.SEPARATOR_DOT}{method_name}{sig}"
    if sib_erased == target_erased:
        raise SignatureRefused(
            cs.SIGNATURE_OVERLOAD_COLLISION.format(qn=header.qn, target=sibling_qn)
        )
    if call_arg_types is not None and (
        _sibling_could_capture_calls(call_arg_types, sib_erased)
        or _sibling_could_capture_calls(sib_erased, target_erased)
        or _sibling_could_capture_calls(target_erased, sib_erased)
    ):
        raise SignatureRefused(
            cs.SIGNATURE_JAVA_RETYPE_OVERLOAD_AMBIGUOUS.format(
                qn=header.qn, sibling=sibling_qn
            )
        )


def _check_erasure_collision(
    header: _Header,
    parent_qn: str,
    method_name: str,
    new_param_types: Sequence[str],
    probed: tuple[Node, bytes],
) -> None:
    container = header.function.parent
    if container is None:
        return
    target_scopes = _type_var_scopes(header.function, header.source)
    target_erased = tuple(_erase_java_type(p, target_scopes) for p in new_param_types)
    call_arg_types = _retype_call_arg_types(header, probed, target_scopes)
    for sibling in container.named_children:
        _check_java_sibling_collision(
            header, parent_qn, method_name, sibling, target_erased, call_arg_types
        )


def _new_qn(header: _Header, params_text: str) -> str:
    name_node = header.function.child_by_field_name(cs.FIELD_NAME)
    if name_node is None or not header.qn.endswith(")"):
        return header.qn
    method_name = _text(name_node, header.source)
    marker = f"{cs.SEPARATOR_DOT}{method_name}("
    idx = header.qn.rfind(marker)
    if idx < 0:
        return header.qn
    probed = _probe_method(method_name, params_text)
    if probed is None:
        return header.qn
    info = java_utils.extract_method_info(probed[0])
    raw_params = info.get(cs.KEY_PARAMETERS, [])
    param_types = (
        [p for p in raw_params if isinstance(p, str)]
        if isinstance(raw_params, list)
        else []
    )
    parent_qn = header.qn[:idx]
    _check_erasure_collision(header, parent_qn, method_name, param_types, probed)
    param_sig = f"({','.join(param_types)})" if param_types else cs.EMPTY_PARENS
    return f"{parent_qn}{cs.SEPARATOR_DOT}{method_name}{param_sig}"


JAVA = SignatureDialect(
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
