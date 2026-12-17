# Inline arrow functions that escape via array literals or augmented assignments
# (`??=`, `||=`) must receive REFERENCES/CALLS edges so dead-code keeps them live,
# while immediately-discarded arrows receive none.
from __future__ import annotations

from pathlib import Path

from codebase_rag import constants as cs
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.types_defs import PropertyDict, PropertyValue, ResultRow

PROJECT = "p"

SRC = (
    "\n".join(
        [
            "export function reachable() {",  # row 0
            "  obj.list = [() => { arrLit(); }];",  # row 1
            "  obj.when ??= (p) => { augWhen(); };",  # row 2
            "  obj.or ||= (p) => { augOr(); };",  # row 3
            "  callFoo([() => { arrArg(); }]);",  # row 4
            "  callFoo({ items: [() => { nested(); }] });",  # row 5
            "  const local = { list: [() => { objArr(); }] };",  # row 6
            "  (() => { discarded(); });",  # row 7
            "}",
        ]
    )
    + "\n"
)

ESCAPING_ROWS = {
    "arrLit": 1,
    "augWhen": 2,
    "augOr": 3,
    "arrArg": 4,
    "nested": 5,
    "objArr": 6,
}
DISCARDED_ROW = 7


class _Capture:
    def __init__(self) -> None:
        self.rels: list[tuple[PropertyValue, str, PropertyValue]] = []

    def ensure_node_batch(self, label: str, properties: PropertyDict) -> None:
        return None

    def ensure_relationship_batch(
        self,
        from_spec: tuple[str, str, PropertyValue],
        rel_type: str,
        to_spec: tuple[str, str, PropertyValue],
        properties: PropertyDict | None = None,
    ) -> None:
        self.rels.append((from_spec[2], str(rel_type), to_spec[2]))

    def flush_all(self) -> None:
        return None

    def fetch_all(
        self, query: str, params: PropertyDict | None = None
    ) -> list[ResultRow]:
        return []

    def execute_write(self, query: str, params: PropertyDict | None = None) -> None:
        return None


def test_escaping_inline_arrows_are_referenced_and_discarded_stays_dead(
    tmp_path: Path,
) -> None:
    (tmp_path / "m.ts").write_text(SRC)
    parsers, queries = load_parsers()
    cap = _Capture()
    GraphUpdater(
        ingestor=cap,
        repo_path=tmp_path,
        parsers=parsers,
        queries=queries,
        project_name=PROJECT,
    ).run(force=True)
    ref_rels = {str(cs.RelationshipType.REFERENCES), str(cs.RelationshipType.CALLS)}
    rows: set[int] = set()
    for _frm, rel, to in cap.rels:
        leaf = str(to).rsplit(".", 1)[-1]
        if rel in ref_rels and cs.PREFIX_ANONYMOUS in leaf:
            row_col = leaf[len(cs.PREFIX_ANONYMOUS) :]
            if "_" in row_col and row_col.split("_", 1)[0].isdigit():
                rows.add(int(row_col.split("_", 1)[0]))

    for label, row in ESCAPING_ROWS.items():
        assert row in rows, (label, row, sorted(rows))
    assert DISCARDED_ROW not in rows, sorted(rows)
