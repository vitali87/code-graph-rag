"""Join libclang call extents to definitions from the C++ parser."""

from bisect import bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import NamedTuple

from tree_sitter import Node

from .. import constants as cs
from ..types_defs import (
    CppDefinitionSpan,
    FunctionLocation,
    FunctionSpanKey,
    PropertyDict,
)

type Extent = tuple[int, int]
type Target = tuple[str, str]


class Declaration(NamedTuple):
    path: str
    line: int
    col: int


class Invocation(NamedTuple):
    path: str
    start: int
    end: int
    declaration: Declaration | None
    usr: str
    specialization: str
    constructor: bool
    conversion: bool


class Binding(NamedTuple):
    # An absent target here is positive evidence for an external call. A
    # missing join, in contrast, never gets an entry in the table.
    target: Target | None
    specialization: str
    constructor: bool
    conversion: bool

    def properties(self) -> PropertyDict:
        return (
            {cs.KEY_SPECIALIZATION: self.specialization} if self.specialization else {}
        )


type Bindings = dict[str, dict[Extent, Binding]]


class _Spans:
    """The definitions of one file, to look a position up in.

    A header can hold tens of thousands of them and be called as often, so a
    lookup starts at the last span that begins before the position and climbs
    from there through the ones around it, instead of trying every span.
    """

    __slots__ = ("_ordered", "_starts", "_around", "_found")

    def __init__(self, spans: Sequence[CppDefinitionSpan]) -> None:
        self._ordered = sorted(spans, key=lambda s: (s.start_line, s.start_col))
        self._starts = [(s.start_line, s.start_col) for s in self._ordered]
        # The nearest span before each one that it begins inside of.
        self._around: list[int] = []
        for number, start in enumerate(self._starts):
            self._around.append(self._innermost(number - 1, start))
        self._found: dict[tuple[int, int], Target | None] = {}

    def _innermost(self, number: int, position: tuple[int, int]) -> int:
        while number >= 0 and not self._ordered[number].contains(*position):
            number = self._around[number]
        return number

    def target(self, line: int, col: int) -> Target | None:
        """The one definition that begins last around a position, None where
        there is no such definition or two begin together."""
        position = (line, col)
        if position not in self._found:
            self._found[position] = self._target(position)
        return self._found[position]

    def _target(self, position: tuple[int, int]) -> Target | None:
        number = self._innermost(bisect_right(self._starts, position) - 1, position)
        if number < 0:
            return None
        # Rehydrated spans have no end column. When the next declaration
        # starts on the same line, its start ends the preceding span.
        latest = self._starts[number]
        matches: set[Target] = set()
        while number >= 0 and self._starts[number] == latest:
            span = self._ordered[number]
            matches.add((span.label, span.qualified_name))
            number = self._innermost(self._around[number], position)
        return matches.pop() if len(matches) == 1 else None


class _Definitions:
    """The definitions of each file, read the first time one is asked about."""

    def __init__(
        self,
        definitions: Mapping[str, list[CppDefinitionSpan]],
        rehydrated: Mapping[str, list[CppDefinitionSpan]],
        reparsed: set[str],
    ) -> None:
        self._fresh = definitions
        self._rehydrated = rehydrated
        self._reparsed = reparsed
        self._spans: dict[str, _Spans] = {}

    def target(self, path: str, line: int, col: int) -> Target | None:
        spans = self._spans.get(path)
        if spans is None:
            found = self._fresh.get(path)
            if found is None and path not in self._reparsed:
                found = self._rehydrated.get(path)
            spans = self._spans[path] = _Spans(found or ())
        return spans.target(line, col)


def bind(
    calls: list[Invocation],
    definitions: Mapping[str, list[CppDefinitionSpan]],
    rehydrated: Mapping[str, list[CppDefinitionSpan]],
    reparsed: set[str],
) -> Bindings:
    """Prefer fresh spans. Never guess between declarations or disagreeing TUs."""
    by_file: Bindings = {}
    ambiguous: set[tuple[str, Extent]] = set()
    known = _Definitions(definitions, rehydrated, reparsed)
    for call in calls:
        site = (call.start, call.end)
        key = (call.path, site)
        if call.path not in reparsed or key in ambiguous:
            continue
        target: Target | None = None
        if decl := call.declaration:
            target = known.target(decl.path, decl.line, decl.col)
            if target is None:
                continue
        binding = Binding(
            target, call.specialization, call.constructor, call.conversion
        )
        sites = by_file.setdefault(call.path, {})
        if sites.setdefault(site, binding) != binding:
            del sites[site]
            ambiguous.add(key)
    return by_file


def extent(node: Node) -> Extent:
    return node.start_byte, node.end_byte


class ImplicitCall(NamedTuple):
    site: Node
    caller: FunctionLocation
    binding: Binding


@dataclass
class FileCalls:
    direct: dict[Extent, Binding] = field(default_factory=dict)
    constructions: dict[Extent, Binding] = field(default_factory=dict)
    implicit: list[ImplicitCall] = field(default_factory=list)


def for_tree(
    sites: dict[Extent, Binding],
    root: Node,
    module: str,
    locations: Mapping[FunctionSpanKey, FunctionLocation],
) -> FileCalls:
    """Account for constructors and conversions which have no call expression."""
    calls = FileCalls()
    for site, binding in sites.items():
        if not (binding.constructor or binding.conversion):
            calls.direct[site] = binding
            continue
        node = root.descendant_for_byte_range(*site) if binding.target else None
        if node is None or extent(node) != site:
            continue
        if constructed := _constructed_at(node, binding):
            calls.constructions[constructed] = binding
        elif caller := _enclosing_function(node, module, locations):
            calls.implicit.append(ImplicitCall(node, caller, binding))
    return calls


def _constructed_at(node: Node, binding: Binding) -> Extent | None:
    """The span of the object this site constructs, None for a conversion."""
    if binding.constructor and node.type == cs.TS_CPP_NEW_EXPRESSION:
        return extent(node)
    parent = node.parent
    if binding.constructor and parent and parent.type == cs.TS_DECLARATION:
        declarators = parent.children_by_field_name(cs.FIELD_DECLARATOR)
        return extent(parent if len(declarators) == 1 else node)
    if node.type == cs.TS_CPP_CALL_EXPRESSION and not binding.conversion:
        # `X(1)` builds a temporary: X is constructed, and destroyed.
        return extent(node)
    return None


def _enclosing_function(
    node: Node, module: str, locations: Mapping[FunctionSpanKey, FunctionLocation]
) -> FunctionLocation | None:
    parent = node.parent
    while parent is not None:
        line, col = parent.start_point
        if caller := locations.get((module, line + 1, col)):
            return caller
        parent = parent.parent
    return None
