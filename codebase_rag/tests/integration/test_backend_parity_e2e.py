"""The same graph, built and read back on each engine (issue #1590).

Unit tests pin the statements the dialects emit; only a real server shows
that those statements are ACCEPTED and mean the same thing. Each test
takes the ingestor fixture by name and runs identical assertions, so a
divergence shows up as one engine failing a test the other passes.

The Neo4j and ArcadeDB fixtures need the optional `neo4j` driver and Docker.
"""

from __future__ import annotations

import pytest

from codebase_rag.constants import NODE_UNIQUE_CONSTRAINTS
from codebase_rag.exceptions import ReadOnlyQueryError
from codebase_rag.graph_dialects import DIALECT_ARCADEDB, DIALECT_NEO4J
from codebase_rag.services.graph_service import MemgraphIngestor

pytestmark = pytest.mark.integration

BACKENDS = ("memgraph_ingestor", "neo4j_ingestor", "arcadedb_ingestor")


@pytest.fixture
def ingestor(request: pytest.FixtureRequest) -> MemgraphIngestor:
    """Resolve whichever engine's ingestor this parametrisation names."""
    return request.getfixturevalue(request.param)


@pytest.mark.parametrize("ingestor", BACKENDS, indirect=True)
class TestSchemaSetup:
    def test_the_constraints_actually_exist_afterwards(
        self, ingestor: MemgraphIngestor
    ) -> None:
        """The DDL must be ACCEPTED, not merely issued.

        `ensure_constraints` wraps every statement in `except Exception:
        pass`, so wrong-dialect DDL fails silently and the graph is built
        with nothing enforced. Counting nodes cannot detect that -- MERGE
        deduplicates on its own whether or not a constraint exists, which
        is why an earlier version of this test passed against a
        deliberately broken dialect. Read the server's own constraint
        catalogue back instead.
        """
        ingestor.ensure_constraints()
        # `_execute_query`, not `fetch_all`: the latter appends Memgraph's
        # QUERY MEMORY LIMIT, which SHOW CONSTRAINT INFO rejects. This is
        # the same path `_migrate_legacy_path_keys` uses in production.
        rows = ingestor._execute_query(ingestor._dialect.show_constraints())
        assert rows, "no constraints were created"
        matched = [
            (label, prop)
            for label, prop in NODE_UNIQUE_CONSTRAINTS.items()
            if any(
                ingestor._dialect.constraint_row_matches(row, label, prop)
                for row in rows
            )
        ]
        assert len(matched) == len(NODE_UNIQUE_CONSTRAINTS)

    def test_a_duplicate_unique_key_is_rejected(
        self, ingestor: MemgraphIngestor
    ) -> None:
        # The parallel MERGE flush relies on the constraint for
        # correctness, so prove the server enforces it rather than
        # trusting that the DDL was accepted.
        ingestor.ensure_constraints()
        ingestor.execute_write("CREATE (n:Project {name: 'dup', path: '/a'})")
        with pytest.raises(Exception, match="(?i)constraint|already exists"):
            ingestor.execute_write("CREATE (n:Project {name: 'dup', path: '/b'})")

    def test_running_it_twice_is_idempotent(self, ingestor: MemgraphIngestor) -> None:
        ingestor.ensure_constraints()
        ingestor.ensure_constraints()

    def test_a_legacy_constraint_under_another_name_is_dropped(
        self, ingestor: MemgraphIngestor
    ) -> None:
        """The migration must drop the constraint that actually exists.

        Neo4j addresses constraints by name only, so detecting a legacy
        one by label and property but dropping a name derived here would
        leave the obsolete key enforced -- and `ensure_constraints`
        swallows DDL errors, so it would fail silently. The constraint is
        created under a name this code would never derive.
        """
        legacy = ingestor._dialect.create_constraint("Folder", "path")
        if ingestor._dialect.name in (DIALECT_NEO4J, DIALECT_ARCADEDB):
            # Punctuation on purpose: an unquoted DROP of this name is a
            # CypherSyntaxError, and `ensure_constraints` would swallow it.
            legacy = (
                "CREATE CONSTRAINT `someone-elses folder.path` IF NOT EXISTS "
                "FOR (n:Folder) REQUIRE n.path IS UNIQUE"
            )
        ingestor._execute_query(legacy)

        ingestor.ensure_constraints()

        rows = ingestor._execute_query(ingestor._dialect.show_constraints())
        assert not [
            row
            for row in rows
            if ingestor._dialect.constraint_row_matches(row, "Folder", "path")
        ]


@pytest.mark.parametrize("ingestor", BACKENDS, indirect=True)
class TestNodesAndRelationships:
    def test_a_node_round_trips_and_merge_does_not_duplicate(
        self, ingestor: MemgraphIngestor
    ) -> None:
        ingestor.ensure_constraints()
        for _ in range(3):
            ingestor.ensure_node_batch(
                "Module", {"qualified_name": "a.b", "name": "b", "path": "a/b.py"}
            )
        ingestor.flush_all()
        rows = ingestor.fetch_all(
            "MATCH (m:Module {qualified_name: 'a.b'}) "
            "RETURN m.name AS name, m.path AS path"
        )
        assert rows == [{"name": "b", "path": "a/b.py"}]

    def test_a_relationship_links_two_nodes_with_properties(
        self, ingestor: MemgraphIngestor
    ) -> None:
        ingestor.ensure_constraints()
        ingestor.ensure_node_batch("Module", {"qualified_name": "a", "name": "a"})
        ingestor.ensure_node_batch("Module", {"qualified_name": "b", "name": "b"})
        ingestor.flush_all()
        ingestor.ensure_relationship_batch(
            ("Module", "qualified_name", "a"),
            "IMPORTS",
            ("Module", "qualified_name", "b"),
            {"line": 12},
        )
        ingestor.flush_all()
        rows = ingestor.fetch_all(
            "MATCH (:Module {qualified_name: 'a'})-[r:IMPORTS]->"
            "(:Module {qualified_name: 'b'}) RETURN r.line AS line"
        )
        assert rows == [{"line": 12}]

    def test_a_batch_larger_than_batch_size_is_written_whole(
        self, ingestor: MemgraphIngestor
    ) -> None:
        # Exercises the UNWIND $batch path and the mid-run auto-flush.
        ingestor.ensure_constraints()
        for i in range(250):
            ingestor.ensure_node_batch(
                "Module", {"qualified_name": f"m{i}", "name": f"m{i}"}
            )
        ingestor.flush_all()
        rows = ingestor.fetch_all("MATCH (m:Module) RETURN count(m) AS c")
        assert rows[0]["c"] == 250


@pytest.mark.parametrize("ingestor", BACKENDS, indirect=True)
class TestReadPath:
    def test_fetch_all_columns_empty_params_and_write(
        self, ingestor: MemgraphIngestor
    ) -> None:
        assert ingestor.fetch_all("RETURN 1 AS one, 2 AS two") == [{"one": 1, "two": 2}]
        assert ingestor.fetch_all("MATCH (n:NothingHere) RETURN n") == []
        assert ingestor.fetch_all("RETURN $value AS v", {"value": 7}) == [{"v": 7}]
        ingestor.execute_write("CREATE (n:Marker {id: $id})", {"id": "x"})
        assert ingestor.fetch_all("MATCH (n:Marker) RETURN n.id AS id") == [{"id": "x"}]


@pytest.mark.parametrize("ingestor", BACKENDS, indirect=True)
class TestProjectLifecycle:
    def test_project_list_export_delete_and_clean(
        self, ingestor: MemgraphIngestor
    ) -> None:
        ingestor.ensure_constraints()
        ingestor.ensure_node_batch("Project", {"name": "proj", "path": "/p"})
        ingestor.ensure_node_batch("Module", {"qualified_name": "a", "name": "a"})
        ingestor.flush_all()
        assert "proj" in ingestor.list_projects()
        exported = ingestor.export_graph_to_dict()
        assert exported["metadata"]["total_nodes"] == 2
        ingestor.delete_project("proj")
        assert "proj" not in ingestor.list_projects()
        ingestor.clean_database()
        assert ingestor.fetch_all("MATCH (n) RETURN count(n) AS c")[0]["c"] == 0


def test_arcadedb_read_plan_tracks_the_real_server(
    arcadedb_ingestor: MemgraphIngestor,
) -> None:
    graph = arcadedb_ingestor
    graph.execute_write("CREATE (:Function {qualified_name: 'app.start'})")
    assert graph.fetch_read_only(
        "MATCH (f:Function) RETURN f.qualified_name AS name LIMIT 5"
    ) == [{"name": "app.start"}]
    with pytest.raises(ReadOnlyQueryError):
        graph.fetch_read_only("MATCH (f:Function) DELETE f")
    assert graph.fetch_all("MATCH (f:Function) RETURN count(f) AS n") == [{"n": 1}]
