"""Hardware design units live in a project namespace independent of file names."""

from __future__ import annotations

import posixpath
from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, NamedTuple

from ... import constants as cs
from ...language_spec import systemverilog_name
from ...types_defs import DeferredImportEdge
from ..utils import node_site_properties, safe_decode_text
from . import macros
from .syntax import ancestors, identifiers, qualifier

if TYPE_CHECKING:
    from tree_sitter import Node, Parser


class _Use(NamedTuple):
    target: str
    member: str | None
    start: int
    end: int | None
    include: bool = False


def _read(node: Node) -> _Use | None:
    scope = next((a for a in ancestors(node) if a.type in cs.SV_LEXICAL_SCOPES), None)
    end = scope.end_byte if scope is not None else None
    if node.type == cs.SV_INCLUDE:
        path = node.named_child(0)
        if path is None or path.type not in (cs.SV_QUOTED_STRING, cs.SV_SYSTEM_STRING):
            return None
        if text := safe_decode_text(path):
            return _Use(text[1:-1], None, node.start_byte, end, include=True)
        return None
    if node.type == cs.SV_IMPORT:
        names = identifiers(node)
        if not names:
            return None
        member = names[1] if len(names) > 1 else cs.IMPORTED_NAME_WILDCARD
        return _Use(names[0], member, node.start_byte, end)
    if parts := qualifier(node):
        # A qualified expression references its package without making
        # the other members visible to unqualified calls.
        return _Use(parts[0], None, node.start_byte, end)
    return None


@dataclass(slots=True)
class Project:
    packages: dict[str, list[str]] = field(default_factory=lambda: defaultdict(list))
    designs: dict[str, list[str]] = field(default_factory=lambda: defaultdict(list))
    paths: dict[str, str] = field(default_factory=dict)
    modules: dict[str, str] = field(default_factory=dict)
    uses: dict[str, list[_Use]] = field(default_factory=dict)
    directives: dict[str, list[macros.Directive]] = field(default_factory=dict)
    header_targets: set[tuple[str, str]] = field(default_factory=set)
    imports: set[tuple[str, str]] = field(default_factory=set)

    def record(
        self, module: str, path: str, root: Node, nodes: Iterable[Node], parser: Parser
    ) -> list[DeferredImportEdge]:
        if module in self.paths:
            self._forget(module)
        self.paths[module] = path
        self.modules[path] = module
        for child in root.named_children:
            if child.type == cs.SV_PACKAGE:
                table = self.packages
            elif child.type in cs.SV_DESIGN_UNITS:
                table = self.designs
            else:
                continue
            if name := systemverilog_name(child):
                table[name].append(module)
        result: list[DeferredImportEdge] = []
        self.uses[module] = []
        seen: set[tuple[int, str]] = set()
        self.directives[module] = []
        for node in sorted(nodes, key=lambda n: n.start_byte):
            if node.type in cs.SV_MACROS:
                if directive := macros.read(node, module, parser):
                    self.directives[module].append(directive)
                continue
            use = _read(node)
            if use is None or (use.start, use.target) in seen:
                continue
            seen.add((use.start, use.target))
            if use.include:
                self.header_targets.add((module, use.target))
                self.directives[module].append(macros.Include(use.target))
            elif use.member:
                self.imports.add((module, use.target))
            if use.include or use.member:
                self.uses[module].append(use)
            site = node_site_properties(node)
            if use.member:
                site[cs.KEY_IMPORTED_NAME] = use.member
            result.append(
                DeferredImportEdge(
                    module, use.target, cs.SupportedLanguage.SYSTEMVERILOG, site
                )
            )
        return result

    def _forget(self, module: str) -> None:
        self.modules.pop(self.paths.pop(module), None)
        for use in self.uses.pop(module, ()):
            self.header_targets.discard((module, use.target))
            self.imports.discard((module, use.target))
        for table in (self.packages, self.designs):
            for providers in table.values():
                if module in providers:
                    providers[:] = [item for item in providers if item != module]

    def package(self, name: str) -> str | None:
        providers = self.packages.get(name)
        return providers[0] if providers and len(providers) == 1 else None

    def design(self, name: str) -> str | None:
        providers = self.designs.get(name)
        if providers and len(providers) == 1:
            return f"{providers[0]}.{name}"
        return None

    def header(self, module: str, target: str) -> str | None:
        folder = posixpath.dirname(self.paths[module])
        for path in (
            posixpath.join(folder, target),
            target,
            posixpath.join(cs.SV_INCLUDE_DIR, target),
        ):
            # Only files already admitted to the graph are candidates.
            if found := self.modules.get(posixpath.normpath(path)):
                return found
        return None

    def import_target(self, module: str, target: str) -> tuple[str, str] | None:
        if (module, target) in self.header_targets:
            found = self.header(module, target)
        else:
            found = self.package(target)
            if not found and (
                self.packages.get(target) or (module, target) not in self.imports
            ):
                # A::B can also name a class's static member.
                return None
        if found == module:
            return None
        if found:
            return cs.NodeLabel.MODULE, found
        return cs.NodeLabel.EXTERNAL_MODULE, target

    def visible(self, module: str, offset: int | None) -> Iterator[_Use]:
        for use in self.uses.get(module, ()):
            if offset is None:
                if use.end is None:
                    yield use
            elif use.start <= offset and (use.end is None or offset < use.end):
                yield use

    def includes(self, module: str, offset: int) -> Iterator[str]:
        seen = {module}
        stack: list[tuple[str, int | None]] = [(module, offset)]
        while stack:
            path, position = stack.pop()
            for use in self.visible(path, position):
                if not use.include:
                    continue
                header = self.header(path, use.target)
                if header and header not in seen:
                    seen.add(header)
                    yield header
                    stack.append((header, None))
