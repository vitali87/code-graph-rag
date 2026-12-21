from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping, Sequence

from tree_sitter import Node

from ... import constants as cs
from ..utils import safe_decode_with_fallback


def decode_node_stripped(node: Node) -> str:
    return safe_decode_with_fallback(node).strip() if node.text else ""


def find_child_by_type(node: Node, node_type: str) -> Node | None:
    return next((c for c in node.children if c.type == node_type), None)


def bfs_mro(class_qn: str, class_inheritance: Mapping[str, Sequence[str]]) -> list[str]:
    """BFS over the inheritance graph, self first; guards cycles."""
    seen: set[str] = set()
    order: list[str] = []
    queue: deque[str] = deque([class_qn])
    while queue:
        cur = queue.popleft()
        if cur in seen:
            continue
        seen.add(cur)
        order.append(cur)
        queue.extend(class_inheritance.get(cur, ()))
    return order


def _c3_merge(class_qn: str, sequences: list[list[str]]) -> list[str] | None:
    order = [class_qn]
    while sequences := [seq for seq in sequences if seq]:
        head = next(
            (
                seq[0]
                for seq in sequences
                if not any(seq[0] in other[1:] for other in sequences)
            ),
            None,
        )
        if head is None:
            return None
        order.append(head)
        sequences = [seq[1:] if seq[0] == head else seq for seq in sequences]
    return order


def c3_linearize(
    class_qn: str,
    bases_of: Callable[[str], list[str]],
    *,
    max_depth: int | None = None,
) -> list[str] | None:
    """Python C3 linearisation; returns None on cycles, depth limit, or inconsistent bases."""
    memo: dict[tuple[str, int], list[str]] = {}

    def linearise(cls: str, active: frozenset[str]) -> list[str] | None:
        if cls in active or (max_depth is not None and len(active) > max_depth):
            return None
        # A shorter path to a shared base must not hide a depth violation.
        key = (cls, len(active) if max_depth is not None else 0)
        if key in memo:
            return memo[key]
        bases = bases_of(cls)
        sequences: list[list[str]] = []
        for base in bases:
            if (base_order := linearise(base, active | {cls})) is None:
                return None
            sequences.append(list(base_order))
        sequences.append(bases)
        if (order := _c3_merge(cls, sequences)) is not None:
            memo[key] = order
        return order

    return linearise(class_qn, frozenset())


def csharp_has_override_modifier(method_node: Node) -> bool:
    # A C# member declares `override` via a `modifier` child that wraps
    # exactly one keyword; its stripped text IS the keyword. Its presence is
    # what separates a real base override from an explicit `new` hide (which
    # must not become OVERRIDES).
    for child in method_node.children:
        if child.type == cs.TS_CSHARP_MODIFIER and (
            decode_node_stripped(child) == cs.TS_CSHARP_MODIFIER_OVERRIDE
        ):
            return True
    return False
