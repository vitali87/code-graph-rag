"""Small shared operations on syntax trees. Walk iteratively for generated inputs."""

from __future__ import annotations

from collections.abc import Iterator

from tree_sitter import Node

from .facts import Site


def text(node: Node | None) -> str:
    return (node.text or b"").decode("utf-8", errors="replace") if node else ""


def child(node: Node | None, kind: str) -> Node | None:
    if node is None:
        return None
    return next((part for part in node.named_children if part.type == kind), None)


def walk(node: Node) -> Iterator[Node]:
    pending = [node]
    while pending:
        current = pending.pop()
        yield current
        pending.extend(reversed(current.named_children))


def site(path: str, node: Node) -> Site:
    return Site(path, node.start_point.row + 1, node.start_point.column)
