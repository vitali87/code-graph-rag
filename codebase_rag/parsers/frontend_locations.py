"""Join compiler positions to the actual graph IDs, including duplicate markers."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING

from tree_sitter import Node

from ..types_defs import DeferredInherit, FunctionLocations
from ..utils.path_utils import cached_relative_path

if TYPE_CHECKING:
    from .frontends.protocol import ResolvedCallSite, SemanticFacts

type _Target = tuple[str, str]


class LocationBindings:
    def __init__(
        self, repo: Path, paths: Mapping[str, Path], suffixes: tuple[str, ...]
    ) -> None:
        self.repo = repo
        self.suffixes = suffixes
        self.paths = paths
        self.facts: SemanticFacts | None = None
        self._modules: dict[str, str] = {}
        self.recorded: Callable[[str], str] | None = None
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
        # Incremental loads restore unchanged types before prepare() binds
        # this run's facts. Those types remain valid call and base targets.
        self._types.setdefault(module, {})[line, col] = label, qn

    def join(
        self,
        locations: FunctionLocations,
        recorded: Callable[[str], str] | None = None,
    ) -> None:
        # `recorded` names the module of a file this run did not list, as a
        # single-file run lists only its target: the graph holds it still.
        if self.facts:
            self.recorded = recorded
            self._locations = locations
            self._modules = {
                cached_relative_path(path, self.repo).as_posix(): module
                for module, path in self.paths.items()
                if path.suffix in self.suffixes
            }

    def _module(self, file: str) -> str | None:
        module = self._modules.get(file)
        if module is None and self.recorded:
            return self.recorded(file)
        return module

    def _target(self, site: ResolvedCallSite) -> _Target | None:
        if not (module := self._module(site.target_file)):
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
        resolved = [name for name in self._base_names(sites) if name != entry.child_qn]
        return [(name, False) for name in resolved] or None

    def _base_names(self, sites: Iterable[ResolvedCallSite]) -> list[str]:
        targets = (self._target(site) for site in sites)
        return list(dict.fromkeys(target[1] for target in targets if target))
