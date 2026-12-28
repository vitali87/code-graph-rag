"""Match LuaLS definition ranges to graph declarations in selected source files."""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple
from urllib.parse import unquote

from tree_sitter import Node

from ... import constants as cs
from ..frontends.protocol import ResolvedCallSite, SemanticFacts
from ..utils import safe_decode_text
from .bindings import selector
from .client import DEFINITION, TYPE_DEFINITION, Client, Location

_CLASS = re.compile(rb"---\s*@class\s+(?:\([^)]*\)\s+)?([^\s:<,]+)")
_ANNOTATION = re.compile(rb"---\s*@(class|param|return|type|field|alias|overload)\b")


class _Call(NamedTuple):
    file: str
    uri: str
    token: Node
    receiver: Node | None


def _nodes(root: Node) -> Iterator[Node]:
    pending = [root]
    while pending:
        node = pending.pop()
        yield node
        pending.extend(reversed(node.named_children))


def _class_table(comment: Node) -> Node | None:
    statement = comment.next_named_sibling
    while statement and statement.type == cs.TS_COMMENT:
        statement = statement.next_named_sibling
    if statement and statement.type == cs.TS_LUA_BLOCK:
        # A comment that opens a function's body stands before its block.
        statement = next(iter(statement.named_children), None)
    if statement and statement.type == cs.TS_LUA_VARIABLE_DECLARATION:
        statement = next(iter(statement.named_children), None)
    if not statement or statement.type != cs.TS_LUA_ASSIGNMENT_STATEMENT:
        return None
    variables = next(iter(statement.named_children), None)
    if variables and variables.named_child_count == 1:
        name = variables.named_child(0)
        if name.type == cs.TS_LUA_IDENTIFIER:
            return name
    return None


def _scoped_name(table: Node) -> str:
    """The name the graph gives a table's members: that of every function
    around it, then its own. Empty inside a function without a name."""
    names = [safe_decode_text(table) or ""]
    scope = table.parent
    while scope is not None:
        if scope.type == cs.TS_LUA_FUNCTION_DEFINITION:
            return ""
        if scope.type == cs.TS_LUA_FUNCTION_DECLARATION:
            names.append(
                safe_decode_text(scope.child_by_field_name(cs.FIELD_NAME)) or ""
            )
        scope = scope.parent
    return cs.SEPARATOR_DOT.join(reversed(names))


def _assigned_functions(node: Node) -> Iterator[tuple[Node, Node, str]]:
    """`M.paint = function() end` and `M = { paint = function() end }`: the
    member's name, the function and the table's name as it is written there."""
    if node.type == cs.TS_LUA_FIELD:
        pairs = [
            (
                node.child_by_field_name(cs.FIELD_NAME),
                node.child_by_field_name(cs.FIELD_VALUE),
            )
        ]
    else:
        lists = node.named_children
        pairs = list(
            zip(lists[0].named_children, lists[-1].named_children, strict=False)
        )
    for target, value in pairs:
        if value is None or value.type != cs.TS_LUA_FUNCTION_DEFINITION:
            continue
        table = target.child_by_field_name(cs.TS_LUA_FIELD_TABLE) if target else None
        member = target if node.type == cs.TS_LUA_FIELD else selector(target)
        if member is not None and (table is not None or node.type == cs.TS_LUA_FIELD):
            yield member, value, safe_decode_text(table) or ""


def _site(name: str, file: str, node: Node) -> ResolvedCallSite:
    row, col = node.start_point
    return ResolvedCallSite(name, file, row + 1, col)


@dataclass
class SourceIndex:
    annotated: set[str] = field(default_factory=set)
    classes: dict[Location, ResolvedCallSite] = field(default_factory=dict)
    owners: set[tuple[str, str]] = field(default_factory=set)
    methods: dict[Location, tuple[ResolvedCallSite, str]] = field(default_factory=dict)
    calls: list[_Call] = field(default_factory=list)

    def add(self, file: str, uri: str, root: Node) -> None:
        for node in _nodes(root):
            match node.type:
                case cs.TS_COMMENT:
                    self._add_comment(file, uri, node)
                case cs.TS_LUA_ASSIGNMENT_STATEMENT | cs.TS_LUA_FIELD:
                    for member, function, owner in _assigned_functions(node):
                        name = safe_decode_text(member) or ""
                        # LuaLS answers with both, the name and the value.
                        self._add_method(
                            uri, (member, function), _site(name, file, function), owner
                        )
                case cs.TS_LUA_FUNCTION_DECLARATION | cs.TS_LUA_FUNCTION_CALL:
                    self._add_named(file, uri, node)

    def _add_named(self, file: str, uri: str, node: Node) -> None:
        index = node.child_by_field_name(cs.FIELD_NAME)
        if not index or not (token := selector(index)):
            return
        receiver = index.child_by_field_name(cs.TS_LUA_FIELD_TABLE)
        if node.type == cs.TS_LUA_FUNCTION_CALL:
            self.calls.append(_Call(file, uri, token, selector(receiver)))
        elif receiver is not None:
            site = _site(safe_decode_text(token) or "", file, node)
            self._add_method(uri, (token,), site, safe_decode_text(receiver) or "")

    def _add_method(
        self, uri: str, places: tuple[Node, ...], site: ResolvedCallSite, owner: str
    ) -> None:
        for place in places:
            self.methods[Location(unquote(uri), *place.start_point)] = site, owner

    def _add_comment(self, file: str, uri: str, comment: Node) -> None:
        text = comment.text or b""
        if _ANNOTATION.match(text):
            self.annotated.add(file)
        if (match := _CLASS.match(text)) and (table := _class_table(comment)):
            row, col = comment.start_point
            location = Location(unquote(uri), row, col + match.start(1))
            self.classes[location] = _site(_scoped_name(table), file, table)
            self.owners.add((file, safe_decode_text(table) or ""))

    def _method(
        self, places: tuple[Location, ...], typed: bool
    ) -> ResolvedCallSite | None:
        """The one function at these places, when its owner or the receiver
        (`typed`) is an annotated class."""
        # A `---@field` line beside the function is another place of the same
        # member; two functions leave open which one runs.
        found = {self.methods[place] for place in places if place in self.methods}
        if len(found) != 1:
            return None
        site, owner = found.pop()
        return site if typed or (site.target_file, owner) in self.owners else None

    def facts(self, client: Client, meta: Path) -> SemanticFacts:
        facts = SemanticFacts(checked_files=frozenset(self.annotated))
        library = unquote(meta.as_uri()) + cs.SEPARATOR_SLASH
        for file, uri, token, receiver in self.calls:
            row, col = token.start_point
            name = (token.text or b"").decode()
            key = (file, row + 1, col, name)
            places = client.lookup(DEFINITION, uri, row, col)
            if places and all(place.uri.startswith(library) for place in places):
                if file in self.annotated:
                    facts.external_sites.add(key)
                continue
            table = self._receiver_class(client, uri, receiver)
            if receiver is not None and table is not None:
                line, column = receiver.start_point
                facts.expression_types[file, line + 1, column] = table
            site = self._method(places, table is not None)
            if site is not None and site.name == name:
                facts.resolved_call_sites[key] = site
        return facts

    def _receiver_class(
        self, client: Client, uri: str, receiver: Node | None
    ) -> ResolvedCallSite | None:
        if receiver is None:
            return None
        types = client.lookup(TYPE_DEFINITION, uri, *receiver.start_point)
        return self.classes.get(types[0]) if len(types) == 1 else None
