from __future__ import annotations

from collections import Counter, deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from itertools import islice
from typing import NamedTuple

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


# What one linearisation may copy or compare before it gives up: far above any
# hierarchy a person writes, and a bound on what a generated one costs.
_MAX_C3_STEPS = 200_000


def _c3_merge(class_qn: str, sequences: Iterable[Sequence[str]]) -> list[str] | None:
    order = [class_qn]
    rows = [deque(sequence) for sequence in sequences if sequence]
    # How many rows still hold a class behind their head.
    waiting = Counter(name for row in rows for name in islice(row, 1, None))
    while rows:
        head = next((row[0] for row in rows if not waiting[row[0]]), None)
        if head is None:
            return None
        order.append(head)
        for row in rows:
            if row[0] == head:
                row.popleft()
                if row:
                    waiting[row[0]] -= 1
        rows = [row for row in rows if row]
    return order


class _BaseChain(NamedTuple):
    """A class with its only base, that one's only base and so on, up to a
    class with several bases, with none, or already linearised."""

    names: list[str]
    bases: list[str]
    depth: int


class _Linearisation:
    def __init__(
        self, bases_of: Callable[[str], list[str]], max_depth: int | None
    ) -> None:
        self._bases_of = bases_of
        self._max_depth = max_depth
        # A shorter path to a shared base must not hide a depth violation, so
        # a limited search keeps one order per depth.
        self._orders: dict[tuple[str, int], list[str]] = {}
        self._active: set[str] = set()
        self._steps_left = _MAX_C3_STEPS

    def order(self, class_qn: str) -> list[str] | None:
        # Visit a class again after all its parents. The explicit stack also
        # handles inheritance deeper than Python's recursion limit.
        pending: list[tuple[str, int, _BaseChain | None]] = [(class_qn, 0, None)]
        while pending:
            cls, depth, chain = pending.pop()
            if chain is not None:
                if not self._finish((cls, depth), chain):
                    return None
            elif (cls, depth) not in self._orders:
                if (chain := self._chain(cls, depth)) is None:
                    return None
                pending.append((cls, depth, chain))
                pending.extend((base, chain.depth, None) for base in chain.bases[::-1])
        return self._orders[class_qn, 0]

    def _chain(self, cls: str, depth: int) -> _BaseChain | None:
        """The single-base chain from `cls`; None on a cycle or past the depth
        limit. Walked at once, or every class of a long one would hold its
        own copy of the rest."""
        names: list[str] = []
        while (cls, depth) not in self._orders:
            if cls in self._active or (
                self._max_depth is not None and depth > self._max_depth
            ):
                return None
            self._active.add(cls)
            names.append(cls)
            bases = self._bases_of(cls)
            depth += self._max_depth is not None
            if len(bases) != 1:
                return _BaseChain(names, bases, depth)
            cls = bases[0]
        return _BaseChain(names, [cls], depth)

    def _finish(self, key: tuple[str, int], chain: _BaseChain) -> bool:
        self._active.difference_update(chain.names)
        parents = [self._orders[base, chain.depth] for base in chain.bases]
        length = len(chain.names) + sum(map(len, parents))
        self._steps_left -= length * max(1, len(parents))
        if self._steps_left < 0:
            return False
        *names, last = chain.names
        if len(parents) == 1:
            order = [last, *parents[0]]
        elif (merged := _c3_merge(last, [*parents, chain.bases])) is not None:
            order = merged
        else:
            return False
        # Several chains often end at one class: read what is above it once.
        step = self._max_depth is not None
        self._orders[last, chain.depth - step] = order
        if names:
            self._orders[key] = [*names, *order]
        return True


def c3_linearize(
    class_qn: str,
    bases_of: Callable[[str], list[str]],
    *,
    max_depth: int | None = None,
) -> list[str] | None:
    """Python C3 linearisation; None on cycles, inconsistent bases, a depth
    limit, or a hierarchy that costs more than any real one."""
    return _Linearisation(bases_of, max_depth).order(class_qn)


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
