"""A class field holding an arrow is referenced as the Method it was written as.

`static create = (...) => ...` and `add = (...) => ...` are registered and
written as Method nodes, but the module's REFERENCES to each field's arrow
named its target a Function, so the writer found no such node and dropped
the edge: 37 of them in zod's index (`v3/ZodError.ts`, `v3/types.ts`).
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag.graph_dialects import DIALECT_SQLITE, get_dialect
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.call_processor import CallProcessor
from codebase_rag.services.graph_service import MemgraphIngestor

_PROJECT = "tiny"
_ISSUES = f"{_PROJECT}.issues"
_SOURCE = """export class Issues {
  items: string[] = [];
  static create = (items: string[]): Issues => {
    const issues = new Issues();
    issues.items = items;
    return issues;
  };
  add = (item: string): void => {
    this.items = [...this.items, item];
  };
}
export const make = Issues.create;
export function helper(): Issues {
  return Issues.create([]);
}
"""


@pytest.fixture
def indexed(tmp_path: Path) -> Iterator[tuple[MemgraphIngestor, CallProcessor]]:
    root = tmp_path / _PROJECT
    root.mkdir()
    (root / "issues.ts").write_text(_SOURCE, encoding="utf-8")
    parsers, queries = load_parsers()
    # The embedded store, as `cgr` writes: it drops a relationship whose
    # endpoint has another label, which is how these edges went missing.
    with MemgraphIngestor(
        host="unused",
        port=0,
        dialect=get_dialect(DIALECT_SQLITE),
        sqlite_path=str(tmp_path / "graph.sqlite"),
    ) as ingestor:
        ingestor.ensure_constraints()
        updater = GraphUpdater(
            ingestor=ingestor,
            repo_path=root,
            parsers=parsers,
            queries=queries,
            skip_embeddings=True,
            project_name=_PROJECT,
        )
        updater.run(force=True)
        yield ingestor, updater.factory.call_processor


def test_module_references_reach_static_and_instance_field_arrows(
    indexed: tuple[MemgraphIngestor, CallProcessor],
) -> None:
    graph, _processor = indexed
    rows = graph.fetch_all(
        "MATCH (m:Module)-[r:REFERENCES]->(t:Method) "
        "WHERE t.qualified_name STARTS WITH $prefix "
        "RETURN m.qualified_name AS module, t.qualified_name AS target, "
        "r.line AS line",
        {"prefix": f"{_ISSUES}.Issues."},
    )

    edges = {(str(r["module"]), str(r["target"]), r["line"]) for r in rows}
    assert edges == {
        # Each field's own arrow, at its definition.
        (_ISSUES, f"{_ISSUES}.Issues.create", 3),
        (_ISSUES, f"{_ISSUES}.Issues.add", 8),
        # The module-level read of the static field.
        (_ISSUES, f"{_ISSUES}.Issues.create", 12),
    }


def test_registered_candidates_are_referenced_under_their_own_label(
    indexed: tuple[MemgraphIngestor, CallProcessor],
) -> None:
    _graph, processor = indexed
    source = (cs.NodeLabel.MODULE, cs.KEY_QUALIFIED_NAME, _ISSUES)
    written: list[tuple[str, str, str]] = []

    def record(
        _source: tuple[str, str, str],
        _rel: cs.RelationshipType,
        target: tuple[str, str, str],
    ) -> None:
        written.append(target)

    processor._reference_registered(
        source,
        [
            f"{_ISSUES}.Issues.add",
            f"{_ISSUES}.helper",
            # A class and a name nothing registered: neither is a callable
            # node an edge could reach.
            f"{_ISSUES}.Issues",
            f"{_ISSUES}.missing",
        ],
        record,
        cs.RelationshipType.REFERENCES,
    )

    assert written == [
        (cs.NodeLabel.METHOD, cs.KEY_QUALIFIED_NAME, f"{_ISSUES}.Issues.add"),
        (cs.NodeLabel.FUNCTION, cs.KEY_QUALIFIED_NAME, f"{_ISSUES}.helper"),
    ]
