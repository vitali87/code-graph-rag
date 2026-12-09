"""Result and error types for graph-native symbol CRUD operations (issue #3867)."""

from __future__ import annotations

from typing import NamedTuple, TypedDict

from .contract import Verdict


class SymbolUsage(TypedDict):
    """One live reference blocking a safe `delete_symbol`."""

    kind: str
    owner: str
    path: str | None
    line: int | None
    col: int | None
    resolution: str | None


class CrudRefused(ValueError):
    """Raised before writing when a symbol CRUD operation cannot proceed safely."""

    def __init__(self, message: str, usages: list[SymbolUsage] | None = None) -> None:
        super().__init__(message)
        self.usages: tuple[SymbolUsage, ...] = tuple(usages or ())


class AddSymbolReport(NamedTuple):
    target: str
    path: str
    added_symbols: tuple[str, ...]
    applied: bool
    transaction_id: str
    files: tuple[str, ...]
    diff: str
    message: str
    verdict: Verdict | None = None
    graph_incomplete: bool = False
    rollback_failed: bool = False


class ReplaceSymbolReport(NamedTuple):
    qualified_name: str
    path: str
    applied: bool
    transaction_id: str
    files: tuple[str, ...]
    diff: str
    message: str
    verdict: Verdict | None = None
    graph_incomplete: bool = False
    rollback_failed: bool = False


class DeleteSymbolReport(NamedTuple):
    qualified_name: str
    path: str
    removed_imports: tuple[str, ...]
    usages: tuple[SymbolUsage, ...]
    applied: bool
    transaction_id: str
    files: tuple[str, ...]
    diff: str
    message: str
    verdict: Verdict | None = None
    graph_incomplete: bool = False
    rollback_failed: bool = False
