"""Resolve analyzer targets against the graph's actual registered names."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

from tree_sitter import Node

from ... import constants as cs
from ..dart.utils import dart_call_site_start, generic_call_argument
from ..frontend_locations import LocationBindings
from ..scip.schema import Point
from ..utils import safe_decode_text

if TYPE_CHECKING:
    from ..frontends.protocol import SemanticFacts


class DartCall(NamedTuple):
    target: tuple[str, str] | None


def _names(node: Node) -> Iterator[Node]:
    if node.type == cs.TS_DART_SELECTOR:
        yield dart_call_site_start(node)
        return
    if node.type not in cs.DART_CONSTRUCTION_NODE_TYPES and node.type not in (
        cs.TS_DART_CASCADE_SECTION,
        cs.TS_DART_RELATIONAL_EXPRESSION,
    ):
        return
    # A const/new invocation includes the callee, unlike a selector.
    # Arguments contain independent call sites and must stay out of this lookup:
    # `Box<int>(build())` parses as a comparison whose last operand they are.
    argument = generic_call_argument(node)
    pending = [node]
    while pending:
        part = pending.pop()
        if part == argument:
            continue
        if part.type in (cs.TS_DART_IDENTIFIER, cs.TS_DART_TYPE_IDENTIFIER):
            yield part
        elif part.type not in (
            cs.TS_DART_ARGUMENT_PART,
            cs.TS_DART_ARGUMENTS,
            cs.TS_DART_TYPE_ARGUMENTS,
        ):
            pending.extend(part.named_children)


class DartBindings(LocationBindings):
    def __init__(self, repo: Path, paths: Mapping[str, Path]) -> None:
        super().__init__(repo, paths, cs.DART_EXTENSIONS)
        self._generated: dict[Point, str] = {}

    def prepare(self, facts: SemanticFacts | None) -> None:
        super().prepare(facts)
        self._generated.clear()
        if facts:
            for item in facts.invisible_constructs:
                if source := item.owner:
                    self._generated[item.declaration.start] = (
                        f"@{item.generator} {source.file}:{source.line}:{source.col}"
                    )

    def generator(self, module: str, node: Node) -> str | None:
        if self._generated and (file := self._key(module)):
            row, col = node.start_point
            return self._generated.get(Point(file, row + 1, col))
        return None

    def call(self, module: str, node: Node) -> DartCall | None:
        if not self.facts or not (file := self._key(module)):
            return None
        for token in _names(node):
            row, col = token.start_point
            key = file, row + 1, col, safe_decode_text(token) or ""
            if key in self.facts.external_sites:
                return DartCall(None)
            site = self.facts.resolved_call_sites.get(key)
            if site and (target := self._target(site)):
                return DartCall(target)
        return None
