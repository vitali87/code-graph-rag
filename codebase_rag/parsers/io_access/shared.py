"""Helpers shared by the I/O walk (`io_access`) and taint-flow walk (`flow_access`)."""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable

from tree_sitter import Node

from ... import constants as cs
from ..dart.utils import (
    dart_member_read_name,
    dart_parameter_names,
    dart_string_literal,
)
from ..js_ts.utils import js_ts_pattern_names
from ..utils import safe_decode_text
from .constants import DYNAMIC_TARGET, ResourceKind
from .descriptor import LanguageDescriptor
from .extract import (
    head_is_genuine_module,
    match_normalised,
    normalise,
    string_literal,
)
from .models import HandleBinding

# Dart nodes that wrap a binding RHS chain without changing the handle/value
# (`await Socket.connect(...)`).
DART_VALUE_WRAPPERS = frozenset(
    {cs.TS_DART_UNARY_EXPRESSION, cs.TS_DART_AWAIT_EXPRESSION}
)

_JS_PATTERN_NODES = frozenset(
    {
        cs.TS_OBJECT_PATTERN,
        cs.TS_ARRAY_PATTERN,
        cs.TS_REST_PATTERN,
        cs.TS_PAIR_PATTERN,
        cs.TS_ASSIGNMENT_PATTERN,
        cs.TS_OBJECT_ASSIGNMENT_PATTERN,
    }
)


def _resolve_scoped_sink[T](
    raw: str,
    import_map: dict[str, str],
    sink_by_name: dict[str, T],
    local_names: Collection[str],
    scope_separator: str,
) -> T | None:
    # Rust `::` paths are keyed under `std::...`; expand the head through imports
    # so unimported local modules (`mod fs`) never match std.
    head, _, rest = raw.partition(scope_separator)
    if head in local_names:
        return None
    base = import_map.get(head)
    if base is not None:
        raw = f"{base}{scope_separator}{rest}" if rest else base
    return sink_by_name.get(raw)


def resolve_sink[T](
    raw: str,
    import_map: dict[str, str],
    sink_by_name: dict[str, T],
    local_names: Collection[str],
    *,
    sinks_require_import: bool = False,
    scope_separator: str | None = None,
    case_insensitive: bool = False,
) -> T | None:
    """Resolve a raw callee against a sink/constructor table respecting shadowing."""
    if case_insensitive:
        raw = raw.lower()
    if scope_separator is not None:
        return _resolve_scoped_sink(
            raw, import_map, sink_by_name, local_names, scope_separator
        )
    head, sep, _ = raw.partition(cs.SEPARATOR_DOT)
    if (head if sep else raw) in local_names:
        return None
    if sinks_require_import and sep and head not in import_map:
        return None
    if (sink := match_normalised(raw, import_map, sink_by_name)) is not None:
        return sink
    if not sep or not head_is_genuine_module(import_map.get(head), head):
        return None
    return sink_by_name.get(raw)


def member_object_node(node: Node, descriptor: LanguageDescriptor) -> Node | None:
    """The object/base node of a member or subscript expression."""
    obj = node.child_by_field_name(descriptor.object_field)
    if obj is None and node.type == descriptor.subscript_type:
        # Fieldless subscript (PHP `$_ENV["K"]`): the base is the first named child.
        obj = next(
            (c for c in node.named_children if c.type != cs.TS_COMMENT),
            None,
        )
    return obj


def member_identity(node: Node, descriptor: LanguageDescriptor) -> str:
    """Accessed key of a member (`process.env.K`) or subscript (`process.env['K']`)."""
    if node.type == cs.TS_DART_SELECTOR:
        sibling = node.next_named_sibling
        return dart_index_key((sibling,)) if sibling is not None else DYNAMIC_TARGET
    if node.type == descriptor.member_expression_type:
        prop = node.child_by_field_name(descriptor.property_field)
        return safe_decode_text(prop) or DYNAMIC_TARGET
    index = node.child_by_field_name(descriptor.subscript_index_field)
    if index is None:
        # Fieldless subscript (PHP `$_GET["q"]`): key is the first string child.
        index = next(
            (c for c in node.named_children if c.type == descriptor.string_type),
            None,
        )
    if index is not None and index.type == descriptor.string_type:
        return string_literal(
            index, descriptor.string_type, descriptor.string_content_type
        )
    return DYNAMIC_TARGET


def match_member_read(
    node: Node,
    member_reads: tuple[tuple[str, ResourceKind], ...],
    descriptor: LanguageDescriptor,
    alias_kind: Callable[[Node], ResourceKind | None] | None,
    head_is_live: Callable[[str], bool],
    *,
    allow_dart: bool = False,
) -> tuple[ResourceKind, str] | None:
    """Match a catalogued member/subscript read (or env alias) to `(kind, key)`."""
    obj = member_object_node(node, descriptor)
    if (
        alias_kind is not None
        and obj is not None
        and (kind := alias_kind(obj)) is not None
    ):
        return kind, member_identity(node, descriptor)
    obj_text = (
        dart_member_read_name(node)
        if allow_dart and node.type == cs.TS_DART_SELECTOR
        else safe_decode_text(obj)
    )
    if obj_text is None:
        return None
    matched = next((kind for prefix, kind in member_reads if obj_text == prefix), None)
    if matched is None:
        return None
    if not head_is_live(obj_text.partition(cs.SEPARATOR_DOT)[0]):
        return None
    return matched, member_identity(node, descriptor)


def match_py_env_subscript(
    node: Node,
    import_map: dict[str, str],
    member_reads: tuple[tuple[str, ResourceKind], ...],
    *,
    is_shadowed: Callable[[str], bool],
) -> HandleBinding | None:
    """Match Python `os.environ["K"]` subscript against `member_reads`.

    Requires the receiver head to be imported and not shadowed by a local or
    preceding `global` rebind.
    """
    if not member_reads:
        return None
    obj_text = safe_decode_text(node.child_by_field_name(cs.FIELD_VALUE))
    if obj_text is None:
        return None
    raw_head, _, _ = obj_text.partition(cs.SEPARATOR_DOT)
    if import_map.get(raw_head) is None or is_shadowed(raw_head):
        return None
    normalised = normalise(obj_text, import_map)
    if normalised is None:
        return None
    matched = next(
        (kind for prefix, kind in member_reads if normalised == prefix), None
    )
    if matched is None:
        return None
    index = node.child_by_field_name(cs.TS_PY_FIELD_SUBSCRIPT)
    identity = (
        string_literal(index, cs.TS_PY_STRING, cs.TS_PY_STRING_CONTENT)
        if index is not None and index.type == cs.TS_PY_STRING
        else DYNAMIC_TARGET
    )
    return HandleBinding(kind=matched, identity=identity)


def stream_operator(
    node: Node,
    descriptor: LanguageDescriptor,
    *,
    include_extract: bool = False,
) -> str | None:
    """Stream operator (`<<`, and optionally `>>`) on a binary_expression, else None."""
    if descriptor.stream_sink_type is None or node.type != descriptor.stream_sink_type:
        return None
    text = safe_decode_text(node.child_by_field_name(cs.FIELD_OPERATOR))
    if text is None:
        return None
    if text == descriptor.stream_sink_operator:
        return text
    if include_extract and text == descriptor.stream_extract_operator:
        return text
    return None


def stream_chain(
    node: Node,
    descriptor: LanguageDescriptor,
    *,
    include_extract: bool = False,
) -> tuple[str, str, list[Node]] | None:
    """At the top of a left-associative stream chain (`cout << a << b`), return
    `(top_op, base_text, rhs_operands)`; None if not at chain top or broken."""
    top_op = stream_operator(node, descriptor, include_extract=include_extract)
    if top_op is None:
        return None
    parent = node.parent
    if (
        parent is not None
        and stream_operator(parent, descriptor, include_extract=include_extract)
        is not None
    ):
        return None
    operands: list[Node] = []
    base = node
    while (
        stream_operator(base, descriptor, include_extract=include_extract) is not None
    ):
        if (right := base.child_by_field_name(cs.FIELD_RIGHT)) is not None:
            operands.append(right)
        left = base.child_by_field_name(cs.FIELD_LEFT)
        if left is None:
            return None
        base = left
    base_text = safe_decode_text(base)
    return (top_op, base_text, operands) if base_text is not None else None


def dart_selector_is_call(node: Node) -> bool:
    return node.type == cs.TS_DART_SELECTOR and any(
        c.type == cs.TS_DART_ARGUMENT_PART for c in node.named_children
    )


def dart_index_key(nodes: Iterable[Node]) -> str:
    """String key inside the first trailing Dart `index_selector`, else `<dynamic>`."""
    stack = list(reversed(list(nodes)))
    while stack:
        node = stack.pop()
        if node.type == cs.TS_DART_INDEX_SELECTOR:
            literal = next(
                (c for c in node.named_children if c.type == cs.TS_DART_STRING_LITERAL),
                None,
            )
            return (
                dart_string_literal(literal, DYNAMIC_TARGET)
                if literal is not None
                else DYNAMIC_TARGET
            )
        stack.extend(reversed(node.named_children))
    return DYNAMIC_TARGET


def dart_unwrap_rhs(rhs: list[Node]) -> list[Node]:
    """Peel unary/await wrappers off a Dart RHS sibling chain."""
    while len(rhs) == 1 and rhs[0].type in DART_VALUE_WRAPPERS:
        rhs = [c for c in rhs[0].named_children if c.type != cs.TS_COMMENT]
    return rhs


def binding_pattern_names(
    node: Node, descriptor: LanguageDescriptor, out: set[str]
) -> None:
    """Collect local names bound by a parameter or declarator target."""
    node_type = node.type
    if node_type in (
        descriptor.identifier_type,
        cs.TS_SHORTHAND_PROPERTY_IDENTIFIER_PATTERN,
    ):
        if name := safe_decode_text(node):
            out.add(name)
        return
    if node_type in _JS_PATTERN_NODES:
        out |= js_ts_pattern_names(node)
        return
    for child in _non_js_pattern_children(node, descriptor):
        binding_pattern_names(child, descriptor, out)


def _non_js_pattern_children(node: Node, descriptor: LanguageDescriptor) -> list[Node]:
    node_type = node.type
    if node_type in (cs.TS_REQUIRED_PARAMETER, cs.TS_OPTIONAL_PARAMETER):
        pattern = node.child_by_field_name(cs.TS_FIELD_PATTERN)
        return [pattern] if pattern is not None else []
    if node_type in (cs.TS_GO_PARAMETER_DECLARATION, cs.TS_FORMAL_PARAMETER):
        return list(node.children_by_field_name(cs.TS_FIELD_NAME))
    if node_type == cs.TS_SPREAD_PARAMETER:
        return [
            name
            for child in node.named_children
            if child.type == descriptor.declarator_type
            for name in child.children_by_field_name(cs.TS_FIELD_NAME)
        ]
    if node_type == cs.TS_GO_EXPRESSION_LIST:
        return list(node.named_children)
    return []


def _param_targets(param: Node) -> list[Node]:
    # Unwrap TS/Rust `pattern` wrappers first so default values aren't read as
    # bindings; else `name` fields (Go/Java/C#), else the parameter node itself.
    if (pattern := param.child_by_field_name(cs.TS_FIELD_PATTERN)) is not None:
        return [pattern]
    if param.type == cs.TS_SPREAD_PARAMETER:
        return [param]
    return param.children_by_field_name(cs.TS_FIELD_NAME) or [param]


def callable_param_names(
    node: Node,
    descriptor: LanguageDescriptor,
    *,
    include_dart: bool = False,
) -> set[str]:
    """Every parameter name bound by a function, method, or inline callback."""
    names: set[str] = set()
    params = node.child_by_field_name(descriptor.params_field)
    if params is not None and params.type in (
        descriptor.identifier_type,
        cs.TS_CSHARP_IMPLICIT_PARAMETER,
    ):
        if name := safe_decode_text(params):
            names.add(name)
    elif params is not None:
        for child in params.named_children:
            for target in _param_targets(child):
                binding_pattern_names(target, descriptor, names)
    elif include_dart and node.type in cs.DART_SIGNATURE_TYPES:
        names.update(dart_parameter_names(node))
    if (single := node.child_by_field_name(cs.TS_FIELD_PARAMETER)) is not None:
        binding_pattern_names(single, descriptor, names)
    return names
