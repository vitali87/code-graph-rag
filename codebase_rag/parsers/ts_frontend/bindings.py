"""Join compiler positions to the actual graph IDs, including duplicate markers."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

from tree_sitter import Node

from ... import constants as cs
from ...types_defs import DeferredInherit, FunctionLocations
from ...utils.path_utils import base_module_qn, cached_relative_path
from ..utils import safe_decode_text, unparenthesized

if TYPE_CHECKING:
    from ..frontends.protocol import ResolvedCallSite, SemanticFacts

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


class TsBindings:
    def __init__(self, repo: Path, project: str, paths: Mapping[str, Path]) -> None:
        self.repo = repo
        self.project = project
        self.paths = paths
        self.facts: SemanticFacts | None = None
        self._modules: dict[str, str] = {}
        self._types: dict[str, dict[tuple[int, int], _Target]] = {}
        self._locations: FunctionLocations | None = None

    def prepare(self, facts: SemanticFacts | None) -> None:
        self.facts = facts
        self._modules.clear()
        self._locations = None

    def drop_module(self, module: str) -> None:
        self._types.pop(module, None)

    def register_type(
        self, module: str, line: int, col: int, label: str, qn: str
    ) -> None:
        if self.facts:
            self._types.setdefault(module, {})[line, col] = label, qn

    def join(self, locations: FunctionLocations) -> None:
        if self.facts:
            self._locations = locations
            self._modules = {
                cached_relative_path(path, self.repo).as_posix(): module
                for module, path in self.paths.items()
                if path.suffix in cs.TS_COMPILER_SOURCES
            }

    def _target(self, site: ResolvedCallSite) -> _Target | None:
        module = self._modules.get(site.target_file)
        if not module:
            return None
        point = (site.target_line, site.target_col)
        if cls := self._types.get(module, {}).get(point):
            return cls
        if self._locations and (loc := self._locations.get((module, *point))):
            return loc.label, loc.qualified_name
        return None

    def _key(self, module: str) -> str | None:
        if self.facts and (path := self.paths.get(module)):
            return cached_relative_path(path, self.repo).as_posix()
        return None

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
        return self._modules.get(path) or base_module_qn(
            Path(path), self.project
        ), False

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

    def expression_type(self, module: str, node: Node) -> str | None:
        if self.facts and (file := self._key(module)):
            row, col = node.start_point
            site = self.facts.expression_types.get((file, row + 1, col))
            if site and (target := self._target(site)):
                return target[1]
        return None

    def bases(self, entry: DeferredInherit) -> list[tuple[str, bool]] | None:
        if not self.facts or not entry.site or not (file := self._key(entry.module_qn)):
            return None
        line, col, _, _ = entry.site
        sites = self.facts.base_targets.get((file, line, col))
        if sites is None:
            return None
        if not sites:
            return []
        resolved = [
            target[1]
            for site in sites
            if (target := self._target(site)) and target[1] != entry.child_qn
        ]
        return [(name, False) for name in dict.fromkeys(resolved)] or None
