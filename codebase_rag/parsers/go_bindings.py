"""Which names a Go function binds for itself, read off py-tree-sitter's tree.

The Rust engine resolves Go's names (go_engine.py). The walks that still read
a Go tree in Python ask here instead: the I/O pass, for the declaration a
request or an address was held in, and the incremental planner's callable-flow
scan, for a returned name that is the function's own.
"""

from __future__ import annotations

from collections.abc import Mapping
from functools import lru_cache
from types import MappingProxyType

from tree_sitter import Node

from .. import constants as cs
from .utils import safe_decode_text

# Statements whose `left` (or a type switch's `alias`) list declares names:
# `a, b := ...`, `for k, v := range m`, `case v := <-ch`, `switch t := x.(type)`.
_GO_BINDING_LIST_FIELDS = {
    cs.TS_GO_SHORT_VAR_DECLARATION: cs.FIELD_LEFT,
    cs.TS_GO_RANGE_CLAUSE: cs.FIELD_LEFT,
    cs.TS_GO_RECEIVE_STATEMENT: cs.FIELD_LEFT,
    cs.TS_GO_TYPE_SWITCH_STATEMENT: cs.FIELD_GO_ALIAS,
}
# Declarations whose `name` identifiers are the names they bind.
_GO_NAMED_BINDING_TYPES = frozenset(
    {
        cs.TS_GO_VAR_SPEC,
        cs.TS_GO_CONST_SPEC,
        cs.TS_GO_PARAMETER_DECLARATION,
        cs.TS_GO_VARIADIC_PARAMETER_DECLARATION,
    }
)
_GO_PARAMETER_TYPES = frozenset(
    {cs.TS_GO_PARAMETER_DECLARATION, cs.TS_GO_VARIADIC_PARAMETER_DECLARATION}
)
_GO_FUNCTION_TYPES = frozenset(
    {
        cs.TS_GO_FUNCTION_DECLARATION,
        cs.TS_GO_METHOD_DECLARATION,
        cs.TS_GO_FUNC_LITERAL,
    }
)
# The blocks, explicit and implicit, a local declaration is scoped to: the
# innermost one around it is where its name stops being in scope.
_GO_SCOPE_TYPES = _GO_FUNCTION_TYPES | frozenset(
    {
        cs.TS_GO_BLOCK,
        cs.TS_GO_IF_STATEMENT,
        cs.TS_GO_FOR_STATEMENT,
        cs.TS_GO_EXPRESSION_SWITCH_STATEMENT,
        cs.TS_GO_TYPE_SWITCH_STATEMENT,
        cs.TS_GO_SELECT_STATEMENT,
        cs.TS_GO_EXPRESSION_CASE,
        cs.TS_GO_TYPE_CASE,
        cs.TS_GO_COMMUNICATION_CASE,
        cs.TS_GO_DEFAULT_CASE,
    }
)
# A name a function binds for itself -> each declaration of it with the byte
# span it is in scope over.
GoLocalBindings = Mapping[str, tuple[tuple[tuple[int, int], Node], ...]]
# Functions whose bindings stay walked: one caller's are read once for each
# request it sends. Small, because every entry keeps its tree alive.
_GO_BINDINGS_CACHE_SIZE = 4


@lru_cache(maxsize=_GO_BINDINGS_CACHE_SIZE)
def local_bindings(func_node: Node) -> GoLocalBindings:
    """What the function `func_node` binds for itself, each name with the
    byte spans it is in scope over and the node declaring it there: a
    parameter or variadic parameter declaration, a `var` or `const` spec, or
    a statement binding a `left` list. Keyed on the node, which tree-sitter
    compares by tree, so a re-parsed file walks its own."""
    bindings: dict[str, list[tuple[tuple[int, int], Node]]] = {}
    stack = [func_node]
    while stack:
        node = stack.pop()
        names = bound_names(node)
        if names and (span := _binding_span(node)) is not None:
            for name in names:
                bindings.setdefault(name, []).append((span, node))
        stack.extend(node.named_children)
    return MappingProxyType({name: tuple(found) for name, found in bindings.items()})


def declaration_at(bindings: GoLocalBindings, name: str, point: int) -> Node | None:
    """The declaration local `name` refers to at byte `point`: of those in
    scope there, the innermost, whose scope starts last since Go's scopes
    nest. None when no local of that name is in scope."""
    in_scope = [
        (span[0], declaration)
        for span, declaration in bindings.get(name, ())
        if span[0] <= point < span[1]
    ]
    return max(in_scope, key=lambda entry: entry[0])[1] if in_scope else None


def bound_names(node: Node) -> list[str]:
    """The names a Go declaration at `node` binds; none for any other node."""
    if (field := _GO_BINDING_LIST_FIELDS.get(node.type)) is not None:
        bound = node.child_by_field_name(field)
        children = bound.named_children if bound is not None else []
    elif node.type in _GO_NAMED_BINDING_TYPES:
        children = node.children_by_field_name(cs.FIELD_NAME)
    else:
        return []
    return [
        name
        for child in children
        if child.type == cs.TS_GO_IDENTIFIER and (name := safe_decode_text(child))
    ]


def _binding_scope(node: Node) -> Node | None:
    """The block the names a declaring node binds belong to: a parameter's
    function body (the block a body's top-level `:=` is in too), a type
    switch itself, else the innermost block around it. A `:=` naming a
    variable its block already declares assigns that variable."""
    if node.type in _GO_PARAMETER_TYPES:
        # parameter_declaration -> parameter_list -> the function; a
        # parameter of a bare function TYPE binds nothing anywhere.
        owner = node.parent.parent if node.parent is not None else None
        if owner is None or owner.type not in _GO_FUNCTION_TYPES:
            return None
        return owner.child_by_field_name(cs.FIELD_BODY)
    if node.type == cs.TS_GO_TYPE_SWITCH_STATEMENT:
        return node
    scope = node.parent
    while scope is not None and scope.type not in _GO_SCOPE_TYPES:
        scope = scope.parent
    return scope


def _binding_span(node: Node) -> tuple[int, int] | None:
    if (scope := _binding_scope(node)) is None:
        return None
    if node.type in _GO_PARAMETER_TYPES:
        return (scope.start_byte, scope.end_byte)
    if node.type == cs.TS_GO_TYPE_SWITCH_STATEMENT:
        # `switch t := x.(type) {...}`: `t` is declared in each clause, after
        # the guard is evaluated.
        guard = node.child_by_field_name(cs.FIELD_VALUE) or node.child_by_field_name(
            cs.FIELD_GO_ALIAS
        )
        start = guard.end_byte if guard is not None else node.start_byte
        return (start, node.end_byte)
    return (node.end_byte, scope.end_byte)


def is_receiver_method(node: Node) -> bool:
    return (
        node.type == cs.TS_GO_METHOD_DECLARATION
        and node.child_by_field_name(cs.FIELD_RECEIVER) is not None
    )


def extract_receiver_type_name(node: Node) -> str | None:
    receiver = node.child_by_field_name(cs.FIELD_RECEIVER)
    if receiver is None:
        return None
    for param in receiver.children:
        if param.type != cs.TS_GO_PARAMETER_DECLARATION:
            continue
        type_node = param.child_by_field_name(cs.FIELD_TYPE)
        if type_node is not None:
            return type_identifier_text(type_node)
    return None


def type_identifier_text(type_node: Node) -> str | None:
    if type_node.type == cs.TS_TYPE_IDENTIFIER and type_node.text:
        return safe_decode_text(type_node)
    # Unwrap pointer (*T) and generic (T[P]) receivers to the base name.
    for child in type_node.children:
        if name := type_identifier_text(child):
            return name
    return None


def binds_locally(node: Node, name: str) -> bool:
    # Whether `name`, used at `node`, is bound inside its function rather than
    # at package level: a parameter, receiver or named result of an enclosing
    # function or closure, or a declaration earlier in an enclosing block.
    # Go scopes a local from the end of its declaration to the end of its
    # block, so a declaration counts only when it precedes the use in a block
    # that encloses it (`NewBox := NewBox()` still calls the package's).
    child = node
    parent = node.parent
    while parent is not None and parent.type != cs.TS_GO_SOURCE_FILE:
        if parent.type in cs.TS_GO_FUNCTION_SCOPES:
            if name in _signature_names(parent):
                return True
            if parent.type != cs.TS_GO_FUNC_LITERAL:
                return False
        elif any(
            name in _declared_names(parent, sibling)
            for sibling in parent.children
            if sibling.end_byte <= child.start_byte
        ):
            return True
        child, parent = parent, parent.parent
    return False


def _signature_names(function: Node) -> set[str]:
    names: set[str] = set()
    for field in (cs.FIELD_RECEIVER, cs.FIELD_PARAMETERS, cs.FIELD_RESULT):
        params = function.child_by_field_name(field)
        if params is None or params.type != cs.TS_GO_PARAMETER_LIST:
            continue
        for param in params.named_children:
            if param.type in (
                cs.TS_GO_PARAMETER_DECLARATION,
                cs.TS_GO_VARIADIC_PARAMETER_DECLARATION,
            ):
                names.update(
                    _identifier_texts(param.children_by_field_name(cs.FIELD_NAME))
                )
    return names


def _declared_names(parent: Node, statement: Node) -> set[str]:
    if statement.type in cs.TS_GO_LEFT_BINDING_STATEMENTS:
        left = statement.child_by_field_name(cs.FIELD_LEFT)
        return _identifier_texts(left.named_children) if left is not None else set()
    if statement.type in cs.TS_GO_SPEC_DECLARATIONS:
        specs = [
            spec
            for child in statement.named_children
            for spec in (
                child.named_children
                if child.type == cs.TS_GO_VAR_SPEC_LIST
                else [child]
            )
            if spec.type in cs.TS_GO_BINDING_SPECS
        ]
        return {
            text
            for spec in specs
            for text in _identifier_texts(spec.children_by_field_name(cs.FIELD_NAME))
        }
    if statement.type == cs.TS_GO_FOR_CLAUSE:
        initializer = statement.child_by_field_name(cs.FIELD_GO_INITIALIZER)
        return _declared_names(statement, initializer) if initializer else set()
    # `switch t := x.(type)` binds `t` in its alias list, before every case.
    if parent.type == cs.TS_GO_TYPE_SWITCH_STATEMENT and statement == (
        parent.child_by_field_name(cs.FIELD_ALIAS)
    ):
        return _identifier_texts(statement.named_children)
    return set()


def _identifier_texts(nodes: list[Node]) -> set[str]:
    return {
        text
        for node in nodes
        if node.type == cs.TS_GO_IDENTIFIER and (text := safe_decode_text(node))
    }
