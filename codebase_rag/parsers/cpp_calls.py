"""Join libclang call extents to definitions from the C++ parser."""

from collections.abc import Mapping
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


def bind(
    calls: list[Invocation],
    definitions: Mapping[str, list[CppDefinitionSpan]],
    rehydrated: Mapping[str, list[CppDefinitionSpan]],
    reparsed: set[str],
) -> Bindings:
    """Prefer fresh spans. Never guess between declarations or disagreeing TUs."""
    by_file: Bindings = {}
    ambiguous: set[tuple[str, Extent]] = set()
    for call in calls:
        if call.path not in reparsed:
            continue
        site = (call.start, call.end)
        key = (call.path, site)
        if key in ambiguous:
            continue
        target: Target | None = None
        if decl := call.declaration:
            candidates = definitions.get(decl.path)
            if candidates is None and decl.path not in reparsed:
                candidates = rehydrated.get(decl.path)
            # Rehydrated spans have no end column. When the next declaration
            # starts on the same line, its start ends the preceding span.
            containing = [
                span for span in candidates or () if span.contains(decl.line, decl.col)
            ]
            if not containing:
                continue
            latest = max((span.start_line, span.start_col) for span in containing)
            matches = {
                (span.label, span.qualified_name)
                for span in containing
                if (span.start_line, span.start_col) == latest
            }
            if len(matches) != 1:
                continue
            target = matches.pop()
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
        if not binding.target:
            continue
        node = root.descendant_for_byte_range(*site)
        if node is None or extent(node) != site:
            continue
        if binding.constructor and node.type == cs.TS_CPP_NEW_EXPRESSION:
            calls.constructions[site] = binding
            continue
        parent = node.parent
        if binding.constructor and parent and parent.type == cs.TS_DECLARATION:
            declarators = parent.children_by_field_name(cs.FIELD_DECLARATOR)
            declaration = parent if len(declarators) == 1 else node
            calls.constructions[extent(declaration)] = binding
            continue
        if node.type == cs.TS_CPP_CALL_EXPRESSION and not binding.conversion:
            calls.direct[site] = binding
            continue
        while parent is not None:
            line, col = parent.start_point
            if caller := locations.get((module, line + 1, col)):
                calls.implicit.append(ImplicitCall(node, caller, binding))
                break
            parent = parent.parent
    return calls
