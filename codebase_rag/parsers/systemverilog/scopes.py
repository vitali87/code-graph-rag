"""What each scope of a file can name: its own, included and imported members."""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass, field
from heapq import nsmallest
from typing import TYPE_CHECKING, NamedTuple

from ... import constants as cs
from ...language_spec import systemverilog_name
from ...types_defs import FunctionRegistryTrieProtocol, NodeType
from .syntax import Span, ancestors

if TYPE_CHECKING:
    from tree_sitter import Node

    from .imports import Project, Use


type Kinds = frozenset[NodeType]
type _Asked = tuple[Span | None, str, Kinds]

CLASSES: Kinds = frozenset({NodeType.CLASS})
CALLABLES: Kinds = frozenset({NodeType.METHOD, NodeType.FUNCTION})


class Block(NamedTuple):
    """A scope around a node, and the name its own declarations go under."""

    span: Span | None
    owner: str | None


class _Reached(NamedTuple):
    start: int
    # None: the name is imported from here, and nothing known has it.
    qn: str | None


@dataclass(slots=True)
class _Brought:
    """Each source of names in one scope, with where it starts to count."""

    headers: dict[str, int] = field(default_factory=dict)
    wildcards: dict[str, int] = field(default_factory=dict)
    explicit: dict[str, dict[str | None, int]] = field(default_factory=dict)


def blocks(node: Node, module: str) -> list[Block]:
    """The scopes around `node`, innermost first, the file last."""
    found: list[tuple[Span, str | None]] = [
        (
            (parent.start_byte, parent.end_byte),
            systemverilog_name(parent) if parent.type in cs.SV_CONTAINERS else None,
        )
        for parent in ancestors(node)
        if parent.type in cs.SV_LEXICAL_SCOPES
    ]
    result = [Block(None, module)]
    owner = module
    for span, name in reversed(found):
        if name:
            owner = f"{owner}{cs.SEPARATOR_DOT}{name}"
        result.append(Block(span, owner if name else None))
    result.reverse()
    return result


@dataclass(slots=True)
class Scopes:
    """The scopes of one file. Every source is read once, and every name once
    per scope: a file can hold as many imports as it holds calls."""

    project: Project
    registry: FunctionRegistryTrieProtocol
    module: str
    _brought: dict[Span | None, _Brought] = field(init=False)
    _asked: dict[_Asked, tuple[list[_Reached], ...]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._brought = {}
        for use in self.project.uses.get(self.module, ()):
            self._bring(self._brought.setdefault(use.scope, _Brought()), use)

    def _bring(self, scope: _Brought, use: Use) -> None:
        if not use.include:
            self._import(scope, use, use.start)
            return
        # An included file is read where the directive stands, so what it
        # includes and imports for itself counts from there as well.
        stack = [(self.module, use.target)]
        while stack:
            header = self.project.header(*stack.pop())
            if header in (None, self.module) or header in scope.headers:
                continue
            scope.headers[header] = use.start
            for inner in self.project.uses.get(header, ()):
                if inner.scope is not None:
                    continue
                if inner.include:
                    stack.append((header, inner.target))
                else:
                    self._import(scope, inner, use.start)

    def _import(self, scope: _Brought, use: Use, start: int) -> None:
        if use.member is None:
            return
        module = self.project.package(use.target)
        package = f"{module}{cs.SEPARATOR_DOT}{use.target}" if module else None
        if use.member != cs.IMPORTED_NAME_WILDCARD:
            scope.explicit.setdefault(use.member, {}).setdefault(package, start)
        elif package:
            scope.wildcards.setdefault(package, start)

    def find(
        self, name: str, around: list[Block], offset: int, kinds: Kinds
    ) -> str | None:
        """The one declaration `name` means at `offset`: the nearest scope that
        knows the name decides."""
        for block in around:
            if block.owner:
                local = f"{block.owner}{cs.SEPARATOR_DOT}{name}"
                if self.registry.get(local) in kinds:
                    return local
            for reached in self._sources(block.span, name, kinds):
                visible = [item.qn for item in reached if item.start <= offset]
                if visible:
                    return visible[0] if len(visible) == 1 else None
        return None

    def _sources(
        self, span: Span | None, name: str, kinds: Kinds
    ) -> tuple[list[_Reached], ...]:
        """The included, imported and wildcard-imported meanings of `name` in
        one scope, in the order they hide one another."""
        scope = self._brought.get(span)
        if scope is None:
            return ()
        key = span, name, kinds
        if (known := self._asked.get(key)) is None:
            known = self._asked[key] = (
                self._declared(scope.headers, name, kinds),
                self._explicit(scope.explicit.get(name, {}), name, kinds),
                self._declared(scope.wildcards, name, kinds),
            )
        return known

    def _explicit(
        self, packages: dict[str | None, int], name: str, kinds: Kinds
    ) -> list[_Reached]:
        return nsmallest(
            2,
            (
                _Reached(start, qn if self.registry.get(qn) in kinds else None)
                for package, start in packages.items()
                for qn in (f"{package}{cs.SEPARATOR_DOT}{name}",)
            ),
            key=lambda item: item.start,
        )

    def _declared(
        self, sources: dict[str, int], name: str, kinds: Kinds
    ) -> list[_Reached]:
        # Two are enough to know that the name is ambiguous. The shorter of
        # the two lists is walked: a scope can import thousands of packages,
        # and thousands of packages can declare one name.
        owners: Collection[str] = sources
        if len(sources) > 1:
            named = self.registry.find_ending_with(name)
            if len(named) < len(sources):
                owners = [qn.rpartition(cs.SEPARATOR_DOT)[0] for qn in named]
        return nsmallest(
            2,
            (
                _Reached(sources[owner], qn)
                for owner in owners
                for qn in (f"{owner}{cs.SEPARATOR_DOT}{name}",)
                if owner in sources and self.registry.get(qn) in kinds
            ),
            key=lambda item: item.start,
        )
