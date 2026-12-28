"""A bounded multi-document YAML reader that retains source locations."""

from __future__ import annotations

from collections.abc import Iterator
from typing import NamedTuple

import yaml
from yaml.nodes import MappingNode, Node, ScalarNode, SequenceNode

from ..types_defs import JsonValue

type Document = dict[str, JsonValue]
_MAX_DEPTH = 64
_MAX_NODES = 60_000
_MAX_CHARACTERS = 4 * 1024 * 1024
_YAML = "tag:yaml.org,2002:"


class Manifest(NamedTuple):
    path: str
    data: Document
    line: int


class _Field(str):
    line: int

    def __new__(cls, value: str, line: int) -> _Field:
        result = super().__new__(cls, value)
        result.line = line
        return result


def line_of(value: JsonValue, fallback: int = 1) -> int:
    return value.line if isinstance(value, _Field) else fallback


def field_line(data: Document, key: str, fallback: int = 1) -> int:
    return next((line_of(k, fallback) for k in data if k == key), fallback)


def text(value: JsonValue) -> str:
    return value if isinstance(value, str) else ""


def mapping(value: JsonValue) -> Document:
    return value if isinstance(value, dict) else {}


def items(value: JsonValue) -> list[JsonValue]:
    return value if isinstance(value, list) else []


class _Reader:
    """Values from nodes, within a limit on alias expansion, merges included.
    Scalars keep their spelling, ON and YES as keys among them."""

    def __init__(self) -> None:
        self.nodes = _MAX_NODES
        self.characters = _MAX_CHARACTERS

    def read(self, node: Node, depth: int = 0) -> JsonValue:
        self.nodes -= 1
        if self.nodes < 0 or depth > _MAX_DEPTH:
            raise ValueError
        if isinstance(node, ScalarNode):
            return self._scalar(node)
        if isinstance(node, SequenceNode):
            return [self.read(child, depth + 1) for child in node.value]
        return self._mapping(node, depth) if isinstance(node, MappingNode) else {}

    def _scalar(self, node: ScalarNode) -> JsonValue:
        if node.tag == _YAML + "null":
            return None
        self.characters -= len(node.value)
        if self.characters < 0:
            raise ValueError
        return _Field(node.value, node.start_mark.line + 1 if node.start_mark else 1)

    def _mapping(self, node: MappingNode, depth: int) -> Document:
        result: Document = {}
        for key, value in node.value:
            name = self.read(key, depth + 1)
            if not isinstance(name, str):
                continue
            child = self.read(value, depth + 1)
            if key.tag != _YAML + "merge":
                result[name] = child
                continue
            for parent in child if isinstance(child, list) else [child]:
                for field, content in mapping(parent).items():
                    result.setdefault(field, content)
        return result


def documents(path: str, source: str) -> list[Manifest]:
    # Compose with SafeLoader before constructing values.
    reader = _Reader()
    result: list[Manifest] = []
    try:
        for node in yaml.compose_all(source, Loader=yaml.SafeLoader):
            if data := mapping(reader.read(node)):
                result.append(Manifest(path, data, node.start_mark.line + 1))
    except (yaml.YAMLError, ValueError, RecursionError):
        # A parser exception can include the line containing a secret.
        return []
    return result


def named_rows(value: JsonValue) -> Iterator[Document]:
    for entry in items(value):
        if row := mapping(entry):
            yield row
