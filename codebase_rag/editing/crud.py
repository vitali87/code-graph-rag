"""Public entry points for graph-native symbol CRUD operations (issue #3867)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from ..graph_query import QueryFn
from .contract import Reingest
from .crud_types import (
    AddSymbolReport,
    CrudRefused,
    DeleteSymbolReport,
    ReplaceSymbolReport,
    SymbolUsage,
)

if TYPE_CHECKING:
    from .crud_add import SymbolAdder
    from .crud_delete import SymbolDeleter
    from .crud_replace import SymbolReplacer


def add_symbol(
    repo_root: Path,
    fetch_all: QueryFn,
    project_name: str,
    target: str,
    source: str,
    *,
    imports: Sequence[str] = (),
    allow_duplicates: bool = False,
    dry_run: bool = False,
    reingest: Reingest | None = None,
) -> AddSymbolReport:
    """Create a new function, method, or class in a module or class atomically."""
    from .crud_add import SymbolAdder

    adder = SymbolAdder(repo_root, fetch_all, project_name, reingest=reingest)
    if dry_run:
        return adder.preview(target, source, imports, allow_duplicates)
    return adder.apply(target, source, imports, allow_duplicates)


def replace_symbol(
    repo_root: Path,
    fetch_all: QueryFn,
    project_name: str,
    qualified_name: str,
    source: str,
    *,
    imports: Sequence[str] = (),
    strict: bool = False,
    dry_run: bool = False,
    reingest: Reingest | None = None,
) -> ReplaceSymbolReport:
    """Replace an existing symbol definition by qualified name atomically."""
    from .crud_replace import SymbolReplacer

    replacer = SymbolReplacer(repo_root, fetch_all, project_name, reingest=reingest)
    if dry_run:
        return replacer.preview(qualified_name, source, imports)
    return replacer.apply(qualified_name, source, imports, strict=strict)


def delete_symbol(
    repo_root: Path,
    fetch_all: QueryFn,
    project_name: str,
    qualified_name: str,
    *,
    force: bool = False,
    dry_run: bool = False,
    reingest: Reingest | None = None,
) -> DeleteSymbolReport:
    """Delete a symbol safely after verifying no live usages remain."""
    from .crud_delete import SymbolDeleter

    deleter = SymbolDeleter(repo_root, fetch_all, project_name, reingest=reingest)
    if dry_run:
        return deleter.preview(qualified_name, force=force)
    return deleter.apply(qualified_name, force=force)


def __getattr__(name: str) -> object:
    if name == "SymbolAdder":
        from .crud_add import SymbolAdder

        return SymbolAdder
    if name == "SymbolDeleter":
        from .crud_delete import SymbolDeleter

        return SymbolDeleter
    if name == "SymbolReplacer":
        from .crud_replace import SymbolReplacer

        return SymbolReplacer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "AddSymbolReport",
    "CrudRefused",
    "DeleteSymbolReport",
    "ReplaceSymbolReport",
    "SymbolAdder",
    "SymbolDeleter",
    "SymbolReplacer",
    "SymbolUsage",
    "add_symbol",
    "delete_symbol",
    "replace_symbol",
]
