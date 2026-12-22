"""C dialect and shared C/C++ declarator helpers for `change_signature` (issue #1908)."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from tree_sitter import Node

from .. import constants as cs
from .signature_bind import _text
from .signature_positional import (
    PositionalDialectSpec,
    build_positional_dialect,
    collect_typed_params,
    format_header_params,
    refuse_positional_body_conflicts,
    typed_param_extractor,
)
from .signature_spec import (
    ParamSpec,
    SignatureDialect,
    SignatureRefused,
    _Header,
)

_IDENT_TYPES = frozenset({"identifier"})
_ADDED_IDENT_TYPES = frozenset({"identifier", "type_identifier", "field_identifier"})
_FORBIDDEN_ARGS = frozenset({"comment", "parameter_pack_expansion"})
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


def _matches_c_decl(node: Node, wanted: bytes, start: int, end: int) -> bool:
    if node.type not in ("function_definition", "declaration", "field_declaration"):
        return False
    if not (start <= node.start_point[0] + 1 <= end):
        return False
    decl = unwrap_function_declarator(node)
    ident = declarator_name_node(decl) if decl is not None else None
    return ident is not None and ident.text == wanted


def find_c_definition(root: Node, name: str, start: int, end: int) -> Node | None:
    """Find a C/C++ `function_definition` (or declaration fallback) named `name`."""
    wanted = name.encode(cs.ENCODING_UTF8)
    fallback: Node | None = None
    stack: list[Node] = [root]
    while stack:
        node = stack.pop()
        if _matches_c_decl(node, wanted, start, end):
            if node.type == "function_definition":
                return node
            if fallback is None:
                fallback = node
        if node.start_point[0] < end and node.end_point[0] >= start - 1:
            stack.extend(reversed(node.children))
    return fallback


def is_void_only_params(params: Node, source: bytes) -> bool:
    children = params.named_children
    if len(children) != 1 or children[0].type != "parameter_declaration":
        return False
    return (
        children[0].child_by_field_name(_FIELD_DECLARATOR) is None
        and _text(children[0], source) == "void"
    )


_C_PARAM_TYPES = frozenset({"parameter_declaration"})


def _c_like_param_tuple(
    param_types: frozenset[str],
) -> Callable[[Node, bytes], tuple[str, str, bool] | None]:
    def _extract(child: Node, raw: bytes) -> tuple[str, str, bool] | None:
        if child.type not in param_types:
            return None
        ident = param_declarator_name(child)
        type_node = child.child_by_field_name(_FIELD_TYPE)
        if ident is None or type_node is None:
            return None
        return (
            _text(ident, raw),
            _text(type_node, raw),
            child.type == "optional_parameter_declaration",
        )

    return _extract


def extract_c_like_params(
    params: Node,
    source: bytes,
    qn: str,
    param_types: frozenset[str],
) -> list[ParamSpec]:
    if is_void_only_params(params, source):
        return []
    return collect_typed_params(
        params, source, qn, extract=_c_like_param_tuple(param_types)
    )


def has_identifier_skipping(
    root: Node,
    name: str,
    ident_types: frozenset[str],
    skip_ids: frozenset[int],
) -> bool:
    wanted = name.encode(cs.ENCODING_UTF8)
    stack: list[Node] = [root]
    while stack:
        current = stack.pop()
        if current.id in skip_ids:
            continue
        if current.type in ident_types and current.text == wanted:
            return True
        stack.extend(current.children)
    return False


def function_uses_outside_dropped(
    header: _Header,
    name: str,
    dropped_names: frozenset[str],
    ident_types: frozenset[str],
) -> bool:
    """Whether `header.function` mentions `name` outside dropped params and its own name."""
    skip: set[int] = set()
    decl = unwrap_function_declarator(header.function)
    if decl is not None:
        if (fn_ident := declarator_name_node(decl)) is not None:
            skip.add(fn_ident.id)
        pnode = decl.child_by_field_name(cs.FIELD_PARAMETERS)
        if pnode is not None:
            for child in pnode.named_children:
                pident = param_declarator_name(child)
                if pident is not None and _text(pident, header.source) in dropped_names:
                    skip.add(child.id)
    return has_identifier_skipping(header.function, name, ident_types, frozenset(skip))


def refuse_param_order_dependencies(
    qn: str,
    pnode: Node,
    source: bytes,
) -> None:
    """Refuse rendered parameter lists where a declaration references a later parameter."""
    entries: list[tuple[str | None, Node, frozenset[int]]] = []
    for child in pnode.named_children:
        pident = param_declarator_name(child)
        if pident is None:
            entries.append((None, child, frozenset()))
        else:
            entries.append((_text(pident, source), child, frozenset({pident.id})))
    for idx, (name, child, skip) in enumerate(entries):
        for later, _later_child, _later_skip in entries[idx + 1 :]:
            if later is not None and has_identifier_skipping(
                child, later, _IDENT_TYPES, skip
            ):
                raise SignatureRefused(
                    "Cannot reorder parameter `{name}` of {qn} before `{dep}`: `{name}` references `{dep}` in its declaration".format(
                        name=name or _text(child, source), dep=later, qn=qn
                    )
                )


def refuse_c_like_body_conflicts(
    headers: Sequence[_Header],
    old_names: Sequence[str],
    new: Sequence[ParamSpec],
    renamed: Sequence[tuple[str, str]],
    *,
    language: str,
) -> None:
    dropped = frozenset(old_names) - {spec.name for spec in new}
    refuse_positional_body_conflicts(
        headers,
        old_names,
        new,
        renamed,
        language_label=language,
        uses_fn=lambda header, name: function_uses_outside_dropped(
            header, name, dropped, _IDENT_TYPES
        ),
        added_uses_fn=lambda header, name: function_uses_outside_dropped(
            header, name, dropped, _ADDED_IDENT_TYPES
        ),
    )


def _format_c_like_header(
    header: _Header, new: Sequence[ParamSpec], carried: set[str]
) -> str:
    pnode = params_node(header.function)
    if not new and pnode is not None and is_void_only_params(pnode, header.source):
        return "(void)"
    return format_header_params(header, new, carried)


def build_c_like_dialect(
    *,
    language: cs.SupportedLanguage,
    language_label: str,
    param_types: frozenset[str],
    expected_param: str,
    inert_args: frozenset[str],
    params_of: Callable[[Node, bytes, str], list[ParamSpec]] | None = None,
) -> SignatureDialect:
    """Build the C or C++ `SignatureDialect` from shared declarator rules."""
    resolved_params_of = params_of or (
        lambda params, source, qn: extract_c_like_params(
            params, source, qn, param_types
        )
    )
    return build_positional_dialect(
        PositionalDialectSpec(
            language=language,
            language_label=language_label,
            params_of=resolved_params_of,
            extract_new_param=typed_param_extractor(_c_like_param_tuple(param_types)),
            expected_param=expected_param,
            param_probe_template="void _{params} {{}}\n",
            probe_node_type="function_definition",
            probe_unique_top_level=True,
            call_probe_template="void _(void) {{ _({args}); }}\n",
            call_node_type="call_expression",
            forbidden_args=_FORBIDDEN_ARGS,
            inert_args=inert_args,
            find_definition=find_c_definition,
            refuse_body_conflicts=lambda headers, old_names, new, renamed: (
                refuse_c_like_body_conflicts(
                    headers, old_names, new, renamed, language=language_label
                )
            ),
            format_header=_format_c_like_header,
            post_probe_header=lambda header, pnode, probe: (
                refuse_param_order_dependencies(header.qn, pnode, probe)
            ),
            defaults_last=True,
            params_node=params_node,
        )
    )


C = build_c_like_dialect(
    language=cs.SupportedLanguage.C,
    language_label="C",
    param_types=_C_PARAM_TYPES,
    expected_param=_EXPECTED_PARAM,
    inert_args=_INERT,
)
