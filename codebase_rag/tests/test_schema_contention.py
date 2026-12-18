"""A second Memgraph client can keep CREATE waiting for exclusive access."""

from __future__ import annotations

import time
from collections.abc import Iterator
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from loguru import logger

from codebase_rag import constants as cs
from codebase_rag import logs as ls
from codebase_rag.graph_dialects import MemgraphDialect
from codebase_rag.mgclient_compat import mgclient
from codebase_rag.services.graph_service import GraphUnavailableError, MemgraphIngestor
from codebase_rag.types_defs import PropertyValue


class _Database:
    def __init__(self) -> None:
        self.constraints = [
            ("unique", label, [prop])
            for label, prop in cs.NODE_UNIQUE_CONSTRAINTS.items()
        ]
        self.indexes = [
            ("label+property", label, [prop])
            for label, prop in cs.NODE_UNIQUE_CONSTRAINTS.items()
        ] + [
            ("label+property", label, prop)
            for labels, prop in (
                (cs.NODE_NAME_INDEXES, "name"),
                (cs.NODE_PATH_INDEXES, "path"),
            )
            for label in labels
        ]
        self.queries: list[str] = []
        self.blocked: set[int] = set()
        self.ddl: list[str] = []
        self.ingestor = MemgraphIngestor(
            host="localhost", port=7687, dialect=MemgraphDialect()
        )
        self.cursor = MagicMock()
        self.cursor.execute.side_effect = self.execute
        self.ingestor.conn = MagicMock()
        self.ingestor.conn.cursor.return_value = self.cursor

    def execute(self, query: str, params: dict[str, PropertyValue]) -> None:
        self.queries.append(query)
        self.cursor.description = None
        if query.startswith("CREATE"):
            self.ddl.append(query)
            if len(self.ddl) in self.blocked:
                raise mgclient.TransientError("Cannot get unique access to the storage")
        elif query == "SHOW CONSTRAINT INFO;":
            self.cursor.description = [
                SimpleNamespace(name=k)
                for k in ("constraint type", "label", "properties")
            ]
            self.cursor.fetchall.return_value = self.constraints
        elif query == "SHOW INDEX INFO;":
            self.cursor.description = [
                SimpleNamespace(name=k) for k in ("index type", "label", "property")
            ]
            self.cursor.fetchall.return_value = self.indexes


@pytest.fixture
def messages(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    monkeypatch.setattr(time, "sleep", lambda _: None)
    output: list[str] = []
    sink = logger.add(output.append, format="{level} {message}")
    try:
        yield output
    finally:
        logger.remove(sink)


def test_complete_schema_avoids_exclusive_access(messages: list[str]) -> None:
    db = _Database()
    db.blocked = set(range(1, 1000))
    assert db.ingestor.ensure_constraints() == 0
    assert db.ddl == []
    assert db.queries.count("SHOW CONSTRAINT INFO;") == 1
    assert db.queries.count("SHOW INDEX INFO;") == 1
    assert not any(line.startswith(("ERROR", "WARNING")) for line in messages)


def test_only_missing_schema_is_retried(messages: list[str]) -> None:
    db = _Database()
    db.constraints.remove(("unique", "Project", ["name"]))
    db.constraints.append(("exists", "Project", ["name"]))
    db.indexes.remove(("label+property", "Module", "path"))
    db.indexes.extend(
        [
            ("edge-type+property", "Module", "path"),
            ("label+property", "Module", ["path", "name"]),
        ]
    )
    db.blocked = {2}
    assert db.ingestor.ensure_constraints() == 0
    assert db.ddl == [
        "CREATE CONSTRAINT ON (n:Project) ASSERT n.name IS UNIQUE;",
        "CREATE INDEX ON :Module(path);",
        "CREATE INDEX ON :Module(path);",
    ]
    assert not any(line.startswith(("ERROR", "WARNING")) for line in messages)


def test_missing_uniqueness_blocks_ingestion_once(messages: list[str]) -> None:
    db = _Database()
    db.constraints.clear()
    db.indexes.clear()
    db.blocked = set(range(1, 1000))
    with pytest.raises(GraphUnavailableError, match="Project.name"):
        db.ingestor.ensure_constraints()
    assert len(db.ddl) == cs.MG_TRANSIENT_RETRY_ATTEMPTS
    assert len(set(db.ddl)) == 1
    assert not any(line.startswith("ERROR") for line in messages)
    assert not any(
        ls.MG_CONSTRAINTS_DONE in line or ls.MG_INDEXES_DONE in line
        for line in messages
    )


def test_only_missing_indexes_warn_once(messages: list[str]) -> None:
    db = _Database()
    db.indexes.clear()
    db.blocked = set(range(1, 1000))
    assert db.ingestor.ensure_constraints() == 0
    assert len(db.ddl) == cs.MG_TRANSIENT_RETRY_ATTEMPTS
    [warning] = [line for line in messages if line.startswith(("ERROR", "WARNING"))]
    assert (
        warning.startswith("WARNING")
        and "Module.path" in warning
        and "Project.name" in warning
    )
    assert not any(ls.MG_INDEXES_DONE in line for line in messages)


def test_transient_retry_budget_spans_constraints_and_indexes(
    messages: list[str],
) -> None:
    db = _Database()
    db.constraints.remove(("unique", "Project", ["name"]))
    db.indexes.remove(("label+property", "Module", "path"))
    db.blocked = {1, *range(3, 100)}
    assert db.ingestor.ensure_constraints() == 0
    assert len(db.ddl) == cs.MG_TRANSIENT_RETRY_ATTEMPTS + 1
    assert sum(q.startswith("CREATE CONSTRAINT") for q in db.ddl) == 2
    [warning] = [line for line in messages if line.startswith(("ERROR", "WARNING"))]
    assert "Module.path" in warning and "Project.name" not in warning
