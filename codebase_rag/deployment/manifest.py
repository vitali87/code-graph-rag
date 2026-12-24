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


def documents(path: str, source: str) -> list[Manifest]:
    # Compose with SafeLoader before constructing values. Keep scalar spellings
    # (including ON and YES as keys) and bound alias expansion, including merges.
    remaining = _MAX_NODES
    characters = 4 * 1024 * 1024

    def read(node: Node, depth: int = 0) -> JsonValue:
        nonlocal remaining, characters
        remaining -= 1
        if remaining < 0 or depth > _MAX_DEPTH:
            raise ValueError
        if isinstance(node, ScalarNode):
            if node.tag == _YAML + "null":
                return None
            characters -= len(node.value)
            if characters < 0:
                raise ValueError
            return _Field(
                node.value, node.start_mark.line + 1 if node.start_mark else 1
            )
        if isinstance(node, SequenceNode):
            return [read(child, depth + 1) for child in node.value]
        result: Document = {}
        if isinstance(node, MappingNode):
            for key, value in node.value:
                name = read(key, depth + 1)
                if not isinstance(name, str):
                    continue
                child = read(value, depth + 1)
                if key.tag == _YAML + "merge":
                    for parent in items(child) if isinstance(child, list) else [child]:
                        for field, content in mapping(parent).items():
                            result.setdefault(field, content)
                else:
                    result[name] = child
        return result

    result: list[Manifest] = []
    try:
        for node in yaml.compose_all(source, Loader=yaml.SafeLoader):
            if data := mapping(read(node)):
                result.append(Manifest(path, data, node.start_mark.line + 1))
    except (yaml.YAMLError, ValueError, RecursionError):
        # A parser exception can include the line containing a secret.
        return []
    return result


def named_rows(value: JsonValue) -> Iterator[Document]:
    for entry in items(value):
        if row := mapping(entry):
            yield row
