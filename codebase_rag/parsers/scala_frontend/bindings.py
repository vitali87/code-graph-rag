"""Join compiler-proven Scala selectors to indexed overload variants."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import NamedTuple

from tree_sitter import Node

from ... import constants as cs
from ..frontend_locations import LocationBindings
from ..utils import safe_decode_text


class ScalaCall(NamedTuple):
    target: tuple[str, str] | None


def selector(node: Node) -> Node | None:
    if node.type == cs.TS_SCALA_INFIX_EXPRESSION:
        return node.child_by_field_name(cs.FIELD_OPERATOR)
    if node.type == cs.TS_SCALA_CALL_EXPRESSION:
        if (fn := node.child_by_field_name(cs.TS_FIELD_FUNCTION)) is None:
            return None
        node = fn
    if node.type == cs.TS_SCALA_GENERIC_FUNCTION:
        if (fn := node.child_by_field_name(cs.TS_FIELD_FUNCTION)) is None:
            return None
        node = fn
    if node.type == cs.TS_SCALA_FIELD_EXPRESSION:
        return node.child_by_field_name(cs.FIELD_FIELD)
    return node if node.type == cs.TS_SCALA_IDENTIFIER else None


class ScalaBindings(LocationBindings):
    def __init__(self, repo: Path, paths: Mapping[str, Path]) -> None:
        super().__init__(repo, paths, cs.SCALA_EXTENSIONS)

    def call(self, module: str, node: Node) -> ScalaCall | None:
        if not self.facts or not (file := self._key(module)):
            return None
        token = selector(node)
        if token is None or not (name := safe_decode_text(token)):
            return None
        row, col = token.start_point
        key = (file, row + 1, col, name)
        if key in self.facts.external_sites:
            return ScalaCall(None)
        if (site := self.facts.resolved_call_sites.get(key)) and (
            target := self._target(site)
        ):
            return ScalaCall(target)
        return None

    def receiver_type(self, module: str, node: Node) -> str | None:
        if self.facts and (token := selector(node)):
            return self.expression_type(module, token)
        return None
