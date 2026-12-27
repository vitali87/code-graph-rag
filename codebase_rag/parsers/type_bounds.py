"""The shared type_parameters / type_parameter / type_bound grammar in Java and Dart."""

from tree_sitter import Node

from .. import constants as cs
from .utils import safe_decode_text


def extends_bound(node: Node, type_name: str) -> str | None:
    """Keep a concrete type, substitute the nearest bound, or stop at an unbounded T."""
    return scoped_extends_bound(node, type_name)[0]


def scoped_extends_bound(node: Node, type_name: str) -> tuple[str | None, Node]:
    """The class name and the scope in which it was written."""
    scope: Node | None = node
    while scope is not None:
        params = scope.child_by_field_name(cs.TS_FIELD_TYPE_PARAMETERS)
        if params is None and scope.type == cs.TS_DART_FUNCTION_SIGNATURE:
            # The Dart grammar leaves a function's parameters unlabelled.
            params = next(
                (
                    c
                    for c in scope.named_children
                    if c.type == cs.TS_FIELD_TYPE_PARAMETERS
                ),
                None,
            )
        if params is not None:
            for parameter in params.named_children:
                if parameter.type != cs.TS_TYPE_PARAMETER:
                    continue
                name = next(
                    (
                        c
                        for c in parameter.named_children
                        if c.type == cs.TS_TYPE_IDENTIFIER
                    ),
                    None,
                )
                if safe_decode_text(name) == type_name:
                    return _first_bound(parameter), parameter
        scope = scope.parent
    return type_name, node


def _first_bound(parameter: Node) -> str | None:
    for child in parameter.named_children:
        if child.type != cs.TS_TYPE_BOUND:
            continue
        # Java's leftmost bound determines erasure. A qualified Dart name
        # has separate identifiers for the import prefix and the class.
        names = [
            part
            for part in child.named_children
            if part.type
            in (cs.TS_TYPE_IDENTIFIER, cs.TS_GENERIC_TYPE, cs.TS_SCOPED_TYPE_IDENTIFIER)
        ]
        if names:
            if len(names) > 1 and any(
                c.type == cs.SEPARATOR_DOT for c in child.children
            ):
                return cs.SEPARATOR_DOT.join(filter(None, map(safe_decode_text, names)))
            return safe_decode_text(names[0])
    return None
