"""Identify Python property decorators once imports and class bodies are known."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ... import constants as cs
from ...types_defs import FunctionRegistryTrieProtocol, NodeType
from ..utils import follow_reexports

if TYPE_CHECKING:
    from ..import_processor import ImportProcessor


def _descriptor_class(
    qn: str,
    imports: ImportProcessor,
    registry: FunctionRegistryTrieProtocol,
    parents: dict[str, list[str]],
) -> bool:
    pending = [qn]
    seen: set[str] = set()
    has_get = False
    while pending:
        owner = pending.pop()
        if owner not in registry:
            owner = follow_reexports(
                owner, imports.import_mapping, registry, imports.python_star_rules
            )
        if owner in seen:
            continue
        seen.add(owner)
        if f"{owner}.{cs.PY_DUNDER_CALL}" in registry:
            return False
        if f"{owner}.{cs.PY_DUNDER_GET}" in registry or (
            owner not in registry
            and owner.rpartition(cs.SEPARATOR_DOT)[2] in cs.PROPERTY_DECORATORS
        ):
            has_get = True
        pending.extend(parents.get(owner, ()))
    return has_get


def property_decorator(
    decorator: str,
    module: str,
    imports: ImportProcessor,
    registry: FunctionRegistryTrieProtocol,
    parents: dict[str, list[str]],
) -> bool:
    name = decorator.removeprefix(cs.DECORATOR_AT).partition("(")[0].strip()
    head, dot, tail = name.partition(cs.SEPARATOR_DOT)
    mapping = imports.import_mapping
    binding = mapping.get(module, {}).get(head, f"{module}.{head}")
    target = follow_reexports(
        binding + dot + tail, mapping, registry, imports.python_star_rules
    )
    if registry.get(target) == NodeType.CLASS:
        return _descriptor_class(target, imports, registry, parents)
    if target in registry:
        return False
    return target.rpartition(cs.SEPARATOR_DOT)[2] in cs.PROPERTY_DECORATORS
