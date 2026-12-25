"""A Gloss dies with a project delete but survives a rebuild (issue #1828).

`CYPHER_DELETE_PROJECT` reaches nodes through containment and then
DEFINES/DEFINES_METHOD. `ANNOTATES` is in neither list, so deleting a project
removed the symbol a gloss describes and left the gloss behind, detached and
unreachable; re-indexing then built fresh symbols the orphan was not attached
to.

The two requirements pull apart, which is why this is a separate sweep rather
than an extra relationship in that traversal:

* a gloss MUST survive index/update/reingest -- its truth lives only in the
  graph and is never rebuilt from source;
* a gloss MUST NOT survive deletion of the project it describes.

A traversal-based delete cannot separate those, because a rebuild deletes and
recreates the same symbols. Asking whether the SUBJECT still exists can: that
is false only after a real deletion -- and, since stage four of #1808, for a
note graded LOST or AMBIGUOUS, which is unattached by design. So the sweep
also asks whether the note was written about the project just deleted.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from codebase_rag import constants as cs
from codebase_rag.graph_dialects import DIALECT_SQLITE, get_dialect
from codebase_rag.services.gloss_cleanup import (
    CYPHER_DELETE_ORPHANED_GLOSSES,
    prune_orphaned_glosses,
)
from codebase_rag.services.graph_service import MemgraphIngestor


def test_the_project_delete_does_not_reach_a_gloss() -> None:
    """The leak itself, asserted against the query that causes it.

    If `ANNOTATES` is ever added to this traversal the sweep becomes
    redundant AND harmful -- a rebuild would then delete glosses with the
    symbols it recreates -- so this pins the separation the design depends on.
    """
    from codebase_rag import cypher_queries as cq

    assert cs.RelationshipType.ANNOTATES.value not in cq.CYPHER_DELETE_PROJECT, (
        "ANNOTATES was added to the project-delete traversal; a gloss would "
        "then be destroyed by every rebuild, which deletes and recreates the "
        "symbols it annotates"
    )


def test_the_sweep_deletes_only_glosses_with_no_subject() -> None:
    """The predicate is 'the subject is gone', not 'a gloss exists'."""
    assert f"MATCH (g:{cs.NodeLabel.GLOSS.value})" in CYPHER_DELETE_ORPHANED_GLOSSES
    assert cs.RelationshipType.ANNOTATES.value in CYPHER_DELETE_ORPHANED_GLOSSES
    assert "subjects = 0" in CYPHER_DELETE_ORPHANED_GLOSSES, (
        "the sweep must delete only glosses whose subject count is zero; "
        "without that condition it deletes every gloss on every call"
    )


def test_the_sweep_is_scoped_to_the_deleted_project() -> None:
    """An unattached gloss is no longer proof of garbage (stage four of #1808).

    A note graded LOST or AMBIGUOUS is unattached BY DESIGN: its definition's
    name is gone and nothing carries its hash, or several do, and it stays
    readable on the old name so the orphaning is visible. An unscoped sweep
    would destroy every such note in every project the moment any one project
    was deleted. The predicate is therefore 'this gloss has no subject AND it
    was written about the project just deleted', read off the note's own
    `target_qn`, which starts with the project name.

    The cost is the earlier retry story: a sweep that fails once is retried
    only by deleting the same project name again. The orphans it leaves read
    as LOST notes on a project that no longer exists -- visible, not wrong.
    """
    q = CYPHER_DELETE_ORPHANED_GLOSSES
    assert "WHERE (g.project = $project_name" in q, (
        "the sweep is unscoped again; deleting one project would destroy the "
        "LOST and AMBIGUOUS notes of every other project"
    )
    # The scope is applied to the gloss before the subject count, so it can
    # never widen the delete: an attached note is still never touched.
    where, _ = q.split("OPTIONAL MATCH", 1)
    assert "$project_name" in where
    assert "subjects = 0" in q


def test_the_deliberate_delete_runs_the_sweep() -> None:
    """Wiring, not just existence.

    A correct sweep that nothing calls fixes nothing -- the same shape as a
    deduplicating appender with no callers.
    """
    import inspect

    from codebase_rag.mcp import tools

    source = inspect.getsource(tools.MCPToolsRegistry._delete_project_sync)
    assert "prune_orphaned_glosses" in source, (
        "the deliberate project delete does not run the gloss sweep, so the "
        "orphan survives the deletion it should die with"
    )


def test_the_index_path_does_not_sweep_glosses() -> None:
    """Stated against the index path directly, not inferred from the above.

    The previous test pins where the sweep is NOT; this pins that the
    rebuild path never reaches it by some other route.
    """
    import inspect

    from codebase_rag.mcp import tools

    source = inspect.getsource(tools.MCPToolsRegistry._index_repository_sync)
    assert "prune_orphaned_glosses" not in source, (
        "the reindex path sweeps glosses; the rebuild recreates symbols "
        "after the delete, so every gloss is momentarily an orphan and "
        "would be destroyed"
    )


def test_the_sweep_leaves_a_nested_projects_legacy_note(tmp_path: Path) -> None:
    """A note with no recorded `project` belongs to its longest project.

    `foo.` prefixes `foo.bar`'s names too, so deleting `foo` swept the
    unattached legacy notes of the `foo.bar` still in the graph.
    """
    with MemgraphIngestor(
        host="unused",
        port=0,
        dialect=get_dialect(DIALECT_SQLITE),
        sqlite_path=str(tmp_path / "graph.sqlite"),
    ) as store:
        store.execute_write(
            """CREATE (:Project {name: 'foo.bar'}),
       (:Gloss {qualified_name: 'gloss:foo', target_qn: 'foo.m.f'}),
       (:Gloss {qualified_name: 'gloss:gone', target_qn: 'foo.old.m.f'}),
       (:Gloss {qualified_name: 'gloss:nested', target_qn: 'foo.bar.m.f'}),
       (:Gloss {qualified_name: 'gloss:sibling', target_qn: 'foo.barn.m.f'})"""
        )

        assert prune_orphaned_glosses(store, "foo")

        left = {
            row["qn"]
            for row in store.fetch_all("MATCH (g:Gloss) RETURN g.qualified_name AS qn")
        }
    assert left == {"gloss:nested"}


def test_the_sweep_deletes_nothing_when_the_projects_cannot_be_read() -> None:
    """Without the list, a nested project's notes cannot be told apart."""
    ingestor = MagicMock()
    ingestor.fetch_all.side_effect = RuntimeError("connection reset")

    assert not prune_orphaned_glosses(ingestor, "foo")

    ingestor.execute_write.assert_not_called()
