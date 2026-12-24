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
            if node.type == cs.TS_COMMENT:
                text = node.text or b""
                if _ANNOTATION.match(text):
                    self.annotated.add(file)
                if (match := _CLASS.match(text)) and (table := _class_table(node)):
                    name = (table.text or b"").decode()
                    row, col = node.start_point
                    location = Location(unquote(uri), row, col + match.start(1))
                    self.classes[location] = _site(name, file, table)
                    self.owners.add((file, name))
                continue
            if node.type not in (
                cs.TS_LUA_FUNCTION_DECLARATION,
                cs.TS_LUA_FUNCTION_CALL,
            ):
                continue
            index = node.child_by_field_name(cs.FIELD_NAME)
            if not index or not (token := selector(index)):
                continue
            receiver = index.child_by_field_name(cs.TS_LUA_FIELD_TABLE)
            if node.type == cs.TS_LUA_FUNCTION_CALL:
                self.calls.append(_Call(file, uri, token, selector(receiver)))
            elif receiver is not None:
                site = _site((token.text or b"").decode(), file, node)
                key = Location(unquote(uri), *token.start_point)
                self.methods[key] = site, (receiver.text or b"").decode()

    def facts(self, client: Client, meta: Path) -> SemanticFacts:
        facts = SemanticFacts(checked_files=frozenset(self.annotated))
        library = unquote(meta.as_uri()) + cs.SEPARATOR_SLASH
        for file, uri, token, receiver in self.calls:
            row, col = token.start_point
            name = (token.text or b"").decode()
            key = (file, row + 1, col, name)
            target = client.lookup(DEFINITION, uri, row, col)
            if target and target.uri.startswith(library):
                if file in self.annotated:
                    facts.external_sites.add(key)
                continue
            typed = False
            if receiver is not None:
                line, column = receiver.start_point
                decl = client.lookup(TYPE_DEFINITION, uri, line, column)
                if decl and (table := self.classes.get(decl)):
                    facts.expression_types[file, line + 1, column] = table
                    typed = True
            if target and (method := self.methods.get(target)):
                site, owner = method
                if name == site.name and (
                    typed or (site.target_file, owner) in self.owners
                ):
                    facts.resolved_call_sites[key] = site
        return facts
