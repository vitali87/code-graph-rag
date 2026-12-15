# Real-database check of issue #2665: one directory indexed under two project
# names shares its Folder and File nodes (they are keyed by absolute_path), so
# the containment walk from either Project reached the other's packages.
# `delete-project OLD` then wiped `shop` as well, and `stats -n` counted both.
# Only a real database proves the ownership Cypher parses and filters, and it
# runs on Memgraph and on the embedded engine, the default backend: written
# with path variables, the walk ran on Memgraph alone.
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from codebase_rag import cypher_queries as cq
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.types_defs import ResultRow

if TYPE_CHECKING:
    from codebase_rag.services.graph_service import MemgraphIngestor

pytestmark = [pytest.mark.integration]


@pytest.fixture(params=["memgraph_ingestor", "sqlite_ingestor"])
def ingestor(request: pytest.FixtureRequest) -> MemgraphIngestor:
    return request.getfixturevalue(request.param)


CART = "def price(x):\n    return x * 2\n\n\ndef total(xs):\n    return sum(price(x) for x in xs)\n"
LEGACY = "def old_price(x):\n    return x * 3\n"
README = "# Shop\n\nA tiny shop.\n\n## Usage\n\nCall `total`.\n"

_KEY = "coalesce(n.qualified_name, n.absolute_path, n.name, '')"
_NODES = (
    f"MATCH (n) WHERE NOT n:IncompleteRun RETURN labels(n) AS labels, {_KEY} AS key"
)
_RELS = (
    "MATCH (a)-[r]->(b) RETURN type(r) AS type, "
    "coalesce(a.qualified_name, a.absolute_path, a.name, '') AS src, "
    "coalesce(b.qualified_name, b.absolute_path, b.name, '') AS dst"
)

Snapshot = tuple[list[tuple[str, ...]], list[tuple[str, ...]]]


def _repo(root: Path, legacy: bool = False) -> Path:
    repo = root / "shop-demo"
    pkg = repo / "src" / "shop"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "cart.py").write_text(CART, encoding="utf-8")
    (repo / "README.md").write_text(README, encoding="utf-8")
    if legacy:
        (pkg / "legacy.py").write_text(LEGACY, encoding="utf-8")
    return repo


def _index(ingestor: MemgraphIngestor, repo: Path, project: str) -> None:
    parsers, queries = load_parsers()
    GraphUpdater(
        ingestor=ingestor,
        repo_path=repo,
        parsers=parsers,
        queries=queries,
        project_name=project,
    ).run(force=True)
    ingestor.flush_all()


def _node_row(row: ResultRow) -> tuple[str, ...]:
    labels = row["labels"]
    names = [str(label) for label in labels] if isinstance(labels, list) else []
    return (*sorted(names), str(row["key"]))


def _snapshot(ingestor: MemgraphIngestor) -> Snapshot:
    nodes = sorted(_node_row(row) for row in ingestor.fetch_all(_NODES))
    rels = sorted(
        (str(row["type"]), str(row["src"]), str(row["dst"]))
        for row in ingestor.fetch_all(_RELS)
    )
    return nodes, rels


def _wipe(ingestor: MemgraphIngestor) -> None:
    ingestor._execute_query("MATCH (n) DETACH DELETE n")


def _counts(rows: list[ResultRow], key: str) -> dict[str, int]:
    counted: dict[str, int] = {}
    for row in rows:
        raw = row[key]
        label = str(raw[0]) if isinstance(raw, list) else str(raw)
        counted[label] = counted.get(label, 0) + int(row["count"])
    return counted


def _scoped(
    ingestor: MemgraphIngestor, project: str
) -> tuple[dict[str, int], dict[str, int]]:
    params = {"project_names": [project]}
    return (
        _counts(
            ingestor.fetch_all(cq.CYPHER_STATS_PROJECT_NODE_COUNTS, params), "labels"
        ),
        _counts(
            ingestor.fetch_all(cq.CYPHER_STATS_PROJECT_RELATIONSHIP_COUNTS, params),
            "type",
        ),
    )


def _alone(ingestor: MemgraphIngestor, repo: Path, project: str) -> Snapshot:
    _index(ingestor, repo, project)
    snapshot = _snapshot(ingestor)
    _wipe(ingestor)
    return snapshot


def test_deleting_one_name_leaves_the_other_exactly_as_if_alone(
    ingestor: MemgraphIngestor, tmp_path: Path
) -> None:
    repo = _repo(tmp_path)
    expected = _alone(ingestor, repo, "shop")
    _index(ingestor, repo, "old")
    _index(ingestor, repo, "shop")

    ingestor.delete_project("old")

    assert _snapshot(ingestor) == expected


def test_a_file_only_the_deleted_name_indexed_goes_with_it(
    ingestor: MemgraphIngestor, tmp_path: Path
) -> None:
    repo = _repo(tmp_path, legacy=True)
    (repo / "src" / "shop" / "legacy.py").unlink()
    expected = _alone(ingestor, repo, "shop")
    (repo / "src" / "shop" / "legacy.py").write_text(LEGACY, encoding="utf-8")
    _index(ingestor, repo, "old")
    (repo / "src" / "shop" / "legacy.py").unlink()
    _index(ingestor, repo, "shop")

    ingestor.delete_project("old")

    assert _snapshot(ingestor) == expected


def test_scoped_stats_and_per_project_breakdown_count_each_name_once(
    ingestor: MemgraphIngestor, tmp_path: Path
) -> None:
    repo = _repo(tmp_path)
    _index(ingestor, repo, "shop")
    alone = _scoped(ingestor, "shop")
    (alone_row,) = ingestor.fetch_all(cq.CYPHER_STATS_PER_PROJECT)
    _index(ingestor, repo, "old")

    assert _scoped(ingestor, "shop") == alone
    assert _scoped(ingestor, "old") == alone
    rows = {
        str(row["project"]): (row["nodes"], row["relationships"])
        for row in ingestor.fetch_all(cq.CYPHER_STATS_PER_PROJECT)
    }
    expected = (alone_row["nodes"], alone_row["relationships"])
    assert rows == {"old": expected, "shop": expected}


def test_a_later_sync_keeps_shared_and_nested_root_nodes(
    ingestor: MemgraphIngestor, tmp_path: Path
) -> None:
    repo = _repo(tmp_path)
    _index(ingestor, repo, "old")
    _index(ingestor, repo, "shop")
    _index(ingestor, repo / "src", "svc")
    before = _snapshot(ingestor)

    ingestor.ensure_constraints()

    assert _snapshot(ingestor) == before


def test_a_sync_reads_each_root_against_the_shared_node(
    ingestor: MemgraphIngestor,
) -> None:
    cases = (
        ("/w/a", "/w/b", "/w/a/app/lib", True),
        ("C:\\w\\a", "C:\\w\\a\\app", "C:/w/a/app/lib", False),
        ("/", "/w/a", "/w/a/lib", False),
        ("C:\\", "C:\\w\\a", "C:/w/a/lib", False),
    )
    for first, second, node, damaged in cases:
        _wipe(ingestor)
        ingestor._execute_query(
            "CREATE (a:Project {name: 'a', root_path: $first}), "
            "(b:Project {name: 'b', root_path: $second}), "
            "(n:Folder {absolute_path: $node}), "
            "(a)-[:CONTAINS_FOLDER]->(n), (b)-[:CONTAINS_FOLDER]->(n)",
            {"first": first, "second": second, "node": node},
        )
        ingestor.ensure_constraints()
        (row,) = ingestor.fetch_all("MATCH (n:Folder) RETURN count(n) AS c")
        assert row["c"] == (0 if damaged else 1), (first, second, node)


def test_a_tree_already_cut_off_from_its_project_goes_with_it(
    ingestor: MemgraphIngestor, tmp_path: Path
) -> None:
    repo = _repo(tmp_path)
    expected = _alone(ingestor, repo, "shop")
    _index(ingestor, repo, "old")
    _index(ingestor, repo, "shop")
    ingestor._execute_query("MATCH (:Project {name: 'old'})-[r]->() DELETE r")

    ingestor.delete_project("old")

    assert _snapshot(ingestor) == expected
