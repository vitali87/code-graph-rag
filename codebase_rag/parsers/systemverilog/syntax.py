"""Read names from the different call and scope productions in the grammar."""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING

from ... import constants as cs
from ...language_spec import systemverilog_name
from ..utils import safe_decode_text

if TYPE_CHECKING:
    from tree_sitter import Node


type Span = tuple[int, int]


def children(node: Node, kind: str) -> Iterator[Node]:
    return (child for child in node.named_children if child.type == kind)


def identifiers(node: Node) -> tuple[str, ...]:
    return tuple(
        name
        for child in node.named_children
        if child.type in cs.SV_IDENTIFIERS and (name := safe_decode_text(child))
    )


def qualifier(node: Node) -> tuple[str, ...]:
    """The left side of a static scope operator, never an arbitrary receiver."""
    if not any(c.type == cs.SEPARATOR_DOUBLE_COLON for c in node.children):
        return ()
    if node.type == cs.SV_CLASS_TYPE:
        return identifiers(node)[:-1]
    if node.type == cs.SV_PACKAGE_SCOPE:
        return identifiers(node)
    left = node.named_child(0)
    if left is None:
        return ()
    if left.type == cs.SV_CLASS_TYPE:
        return identifiers(left)
    if left.type == cs.SV_PRIMARY and (name := left.named_child(0)) is not None:
        if name.type == cs.SV_HIERARCHY:
            return identifiers(name)
    return ()


def ancestors(node: Node) -> Iterator[Node]:
    current = node.parent
    while current is not None:
        yield current
        current = current.parent


def owners(node: Node, module: str) -> tuple[str, ...]:
    parents = [
        name
        for parent in ancestors(node)
        if parent.type in cs.SV_CONTAINERS and (name := systemverilog_name(parent))
    ]
    return (module, *reversed(parents))


def scope_span(node: Node) -> Span | None:
    """The innermost scope `node` stands in; None for the file itself."""
    return next(
        (
            (parent.start_byte, parent.end_byte)
            for parent in ancestors(node)
            if parent.type in cs.SV_LEXICAL_SCOPES
        ),
        None,
    )
