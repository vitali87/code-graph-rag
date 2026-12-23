"""Dispatch caller lookup preserves the old qualified-name match exactly."""

from pathlib import Path

from codebase_rag import constants as cs
from codebase_rag.dispatch_dependents import dispatch_caller_rows
from codebase_rag.tests.test_handoff import _embedded_graph


def test_dispatch_caller_rows_exact_duplicate_and_scope(tmp_path: Path) -> None:
    with _embedded_graph(tmp_path / "graph.sqlite") as store:
        pairs = (
            ("proj.base.run", "proj.A.get", "base.py", cs.RelationshipType.CALLS),
            (
                "proj.variant.run",
                "proj.A.get@12",
                "variant.py",
                cs.RelationshipType.CALLS,
            ),
            (
                "proj.nested.run",
                "proj.A@5.B.get@8_2",
                "nested.py",
                cs.RelationshipType.CALLS,
            ),
            ("proj.decoy.run", "proj.A.getaway", "decoy.py", cs.RelationshipType.CALLS),
            (
                "proj.excluded.run",
                "proj.A.get",
                "changed.py",
                cs.RelationshipType.CALLS,
            ),
            (
                "other.foreign.run",
                "proj.A.get",
                "foreign.py",
                cs.RelationshipType.CALLS,
            ),
            (
                "proj.foreign.run",
                "other.A.get",
                "other_target.py",
                cs.RelationshipType.CALLS,
            ),
            ("proj.ref.run", "proj.A.get", "ref.py", cs.RelationshipType.REFERENCES),
        )
        for caller, target, path, rel in pairs:
            store.ensure_node_batch(
                cs.NodeLabel.FUNCTION,
                {cs.KEY_QUALIFIED_NAME: caller, cs.KEY_PATH: path},
            )
            store.ensure_node_batch(
                cs.NodeLabel.METHOD,
                {cs.KEY_QUALIFIED_NAME: target, cs.KEY_PATH: "target.py"},
            )
            store.ensure_relationship_batch(
                (cs.NodeLabel.FUNCTION, cs.KEY_QUALIFIED_NAME, caller),
                rel,
                (cs.NodeLabel.METHOD, cs.KEY_QUALIFIED_NAME, target),
            )
        store.flush_all()
        # The old `ANY` predicate matched both exact names and any @ suffix.
        targets = {"proj.A.get", "proj.A@5.B.get", "other.A.get"}
        rows = dispatch_caller_rows(store.fetch_all, "proj.", ["changed.py"], targets)
        assert {row[cs.KEY_CALLER_PATH] for row in rows} == {
            "base.py",
            "variant.py",
            "nested.py",
        }
        assert not dispatch_caller_rows(store.fetch_all, "proj.", [], {"proj.A.g"})
