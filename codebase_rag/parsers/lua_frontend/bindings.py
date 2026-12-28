"""Join method declarations by position and Lua class tables by lexical name."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import NamedTuple

from tree_sitter import Node

from ... import constants as cs
from ..frontend_locations import LocationBindings


class LuaCall(NamedTuple):
    target: tuple[str, str] | None
    # The declaration at one place, and not whichever holds the member's name.
    placed: bool = False


def selector(index: Node | None) -> Node | None:
    if index is None:
        return None
    if index.type == cs.TS_LUA_METHOD_INDEX_EXPRESSION:
        return index.child_by_field_name(cs.TS_LUA_FIELD_METHOD)
    if index.type == cs.TS_DOT_INDEX_EXPRESSION:
        return index.child_by_field_name(cs.FIELD_FIELD)
    return index if index.type == cs.TS_LUA_IDENTIFIER else None


class LuaBindings(LocationBindings):
    def __init__(self, repo: Path, paths: Mapping[str, Path]) -> None:
        super().__init__(repo, paths, cs.LUA_EXTENSIONS)

    def call(self, module: str, token: Node) -> LuaCall | None:
        if not self.facts or not (file := self._key(module)):
            return None
        row, col = token.start_point
        key = (file, row + 1, col, (token.text or b"").decode())
        if key in self.facts.external_sites:
            return LuaCall(None)
        if (site := self.facts.resolved_call_sites.get(key)) and (
            target := self._target(site)
        ):
            return LuaCall(target, placed=True)
        return None

    def expression_type(self, module: str, node: Node) -> str | None:
        if self.facts and (file := self._key(module)):
            row, col = node.start_point
            site = self.facts.expression_types.get((file, row + 1, col))
            if site and site.name and (owner := self._module(site.target_file)):
                # Lua tables are namespaces in the graph, without Class nodes.
                return f"{owner}{cs.SEPARATOR_DOT}{site.name}"
        return None
