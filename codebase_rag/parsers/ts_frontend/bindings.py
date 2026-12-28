"""Join compiler positions to the actual graph IDs, including duplicate markers."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import NamedTuple

from tree_sitter import Node

from ... import constants as cs
from ...utils.path_utils import base_module_qn
from ..frontend_locations import LocationBindings
from ..utils import safe_decode_text, unparenthesized

type _Target = tuple[str, str]


class TsCall(NamedTuple):
    target: _Target | None


def _token(node: Node) -> Node:
    if node.type in (cs.TS_NEW_EXPRESSION, cs.TS_CALL_EXPRESSION):
        field = (
            cs.FIELD_CONSTRUCTOR
            if node.type == cs.TS_NEW_EXPRESSION
            else cs.FIELD_FUNCTION
        )
        node = node.child_by_field_name(field) or node
    node = unparenthesized(node) or node
    if node.type == cs.TS_MEMBER_EXPRESSION:
        return node.child_by_field_name(cs.FIELD_PROPERTY) or node
    if node.type == cs.TS_SUBSCRIPT_EXPRESSION:
        return node.child_by_field_name(cs.TS_FIELD_INDEX) or node
    return node


class TsBindings(LocationBindings):
    def __init__(self, repo: Path, project: str, paths: Mapping[str, Path]) -> None:
        super().__init__(repo, paths, cs.TS_COMPILER_SOURCES)
        self.project = project

    def imported_module(
        self, module: str, specifier: str, require: bool
    ) -> tuple[str, bool] | None:
        if not self.facts or not (file := self._key(module)):
            return None
        key = file, specifier, require
        if key not in self.facts.module_resolutions:
            return None
        path = self.facts.module_resolutions[key]
        if path is None:
            if specifier.startswith(cs.PATH_CURRENT_DIR):
                return None
            return specifier.replace(cs.SEPARATOR_SLASH, cs.SEPARATOR_DOT), True
        return self._module(path) or base_module_qn(Path(path), self.project), False

    def call(self, module: str, node: Node) -> TsCall | None:
        if not self.facts or not (file := self._key(module)):
            return None
        name = _token(node)
        row, col = name.start_point
        key = file, row + 1, col, safe_decode_text(name) or ""
        if key in self.facts.external_sites or key in self.facts.ambiguous_sites:
            return TsCall(None)
        site = self.facts.resolved_call_sites.get(key)
        if site and (target := self._target(site)):
            return TsCall(target)
        return None

    def member_functions(self, module: str, node: Node) -> list[_Target]:
        """The functions the checker saw assigned to the member `node` calls,
        for one that a type only declares."""
        if not self.facts or not (file := self._key(module)):
            return []
        name = _token(node)
        row, col = name.start_point
        key = file, row + 1, col, safe_decode_text(name) or ""
        found = (self._target(s) for s in self.facts.member_sites.get(key, ()))
        return [target for target in dict.fromkeys(found) if target]
