"""Join compiler positions to the actual graph IDs, including duplicate markers."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

from tree_sitter import Node

from ... import constants as cs
from ...types_defs import (
    JsTsCompilerBases,
    JsTsCompilerCalls,
    JsTsCompilerImport,
    JsTsCompilerLinks,
)
from ...utils.path_utils import base_module_qn
from ..frontend_locations import LocationBindings
from ..utils import safe_decode_text, unparenthesized

if TYPE_CHECKING:
    from ..frontends.protocol import CallSiteKey, ResolvedCallSite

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
        return self._import_target(specifier, self.facts.module_resolutions[key])

    def _import_target(
        self, specifier: str, path: str | None
    ) -> tuple[str, bool] | None:
        """The module an import of `specifier` names, and whether it is a
        package's, by the file the compiler resolved it to; None to resolve
        it from the source, as for a relative one that names no file of the
        project."""
        if path is None:
            if specifier.startswith(cs.PATH_CURRENT_DIR):
                return None
            return specifier.replace(cs.SEPARATOR_SLASH, cs.SEPARATOR_DOT), True
        # Never the name a module took beside another of its stem
        # (`_module`): pass 2 reads imports before every module is named, so
        # only a process that ran before would know it, and a sync would name
        # the import otherwise than a clean index.
        return base_module_qn(Path(path), self.project), False

    def links(self) -> JsTsCompilerLinks | None:
        """What the compiler says every import and every base names, as
        `imported_module` and `bases` answer them, for the Rust engine's
        fold; None when it was not asked. A base it saw in the project that
        the graph does not hold is left out, as `bases` leaves it to the
        source."""
        if not self.facts:
            return None
        imports = [
            JsTsCompilerImport(file, specifier, require, *target)
            for (file, specifier, require), path in (
                self.facts.module_resolutions.items()
            )
            if (target := self._import_target(specifier, path))
        ]
        bases = [
            JsTsCompilerBases(file, line, col, names)
            for (file, line, col), sites in self.facts.base_targets.items()
            if (names := self._base_names(sites)) or not sites
        ]
        return JsTsCompilerLinks(imports, bases)

    def calls(self) -> JsTsCompilerCalls | None:
        """What the compiler says of the run's calls, as `expression_type`,
        `call` and `member_functions` answer it, for the Rust engine's call
        pass; None when it was not asked."""
        if not self.facts:
            return None
        types = {
            place: target[1]
            for place, site in self.facts.expression_types.items()
            if (target := self._target(site))
        }
        calls: dict[CallSiteKey, _Target | None] = {
            key: target
            for key, site in self.facts.resolved_call_sites.items()
            if (target := self._target(site))
        }
        for key in self.facts.external_sites | self.facts.ambiguous_sites:
            calls[key] = None
        members = {
            key: targets
            for key, sites in self.facts.member_sites.items()
            if (targets := self._targets(sites))
        }
        return JsTsCompilerCalls(types, calls, members)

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
        return self._targets(self.facts.member_sites.get(key, ()))

    def _targets(self, sites: Iterable[ResolvedCallSite]) -> list[_Target]:
        found = map(self._target, sites)
        return [target for target in dict.fromkeys(found) if target]
