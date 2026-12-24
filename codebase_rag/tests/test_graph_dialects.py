"""Per-engine Cypher differences (issue #1590).

Two properties matter more than the literal strings: the Memgraph output
must be exactly what the project emitted before the dialect seam existed
(or every current install regresses), and no engine's syntax may leak
into another's statements.
"""

from __future__ import annotations

import pytest

from codebase_rag.constants import (
    KEY_NAME,
    LEGACY_NODE_CONSTRAINTS,
    NODE_NAME_INDEXES,
    NODE_UNIQUE_CONSTRAINTS,
)
from codebase_rag.graph_dialects import (
    DIALECT_ARCADEDB,
    DIALECT_MEMGRAPH,
    DIALECT_NEO4J,
    DIALECT_SQLITE,
    GraphDialect,
    MemgraphDialect,
    Neo4jDialect,
    available_dialects,
    get_dialect,
)

# Every (label, prop) pair the ingestor actually builds DDL for.
REAL_PAIRS = (
    list(NODE_UNIQUE_CONSTRAINTS.items())
    + [(label, KEY_NAME) for label in NODE_NAME_INDEXES]
    + list(LEGACY_NODE_CONSTRAINTS)
)


class TestRegistry:
    def test_registered_dialects_lookup_and_protocol(self) -> None:
        assert available_dialects() == (
            DIALECT_ARCADEDB,
            DIALECT_MEMGRAPH,
            DIALECT_NEO4J,
            DIALECT_SQLITE,
        )
        assert get_dialect("  NEO4J ").name == DIALECT_NEO4J
        for name in available_dialects():
            assert isinstance(get_dialect(name), GraphDialect)

    def test_unknown_engine_is_rejected_with_valid_names(self) -> None:
        with pytest.raises(ValueError, match=r"Unknown graph backend.*memgraph, neo4j"):
            get_dialect("postgres")


class TestMemgraphIsUnchanged:
    """The exact statements this project emitted before the seam existed."""

    def test_ddl_statements_for_all_real_pairs(self) -> None:
        d = MemgraphDialect()
        assert d.show_constraints() == "SHOW CONSTRAINT INFO;"
        for label, prop in REAL_PAIRS:
            assert (
                d.create_constraint(label, prop)
                == f"CREATE CONSTRAINT ON (n:{label}) ASSERT n.{prop} IS UNIQUE;"
            )
            assert (
                d.drop_constraint(label, prop)
                == f"DROP CONSTRAINT ON (n:{label}) ASSERT n.{prop} IS UNIQUE;"
            )
            assert d.create_index(label, prop) == f"CREATE INDEX ON :{label}({prop});"

    def test_memory_limit_and_constraint_row_matching(self) -> None:
        d = MemgraphDialect()
        once = d.apply_memory_limit("MATCH (n) RETURN n;", 4096)
        assert once == "MATCH (n) RETURN n QUERY MEMORY LIMIT 4096 MB;"
        assert d.apply_memory_limit(once, 4096) == once
        assert d.constraint_row_matches(
            {"label": "Folder", "properties": ["path"]}, "Folder", "path"
        )
        assert not d.constraint_row_matches(
            {"label": "File", "properties": ["path"]}, "Folder", "path"
        )


class TestNeo4j:
    def test_ddl_memory_limit_and_constraint_row_matching(self) -> None:
        d = Neo4jDialect()
        assert d.create_constraint("Folder", "path") == (
            "CREATE CONSTRAINT cgr_folder_path IF NOT EXISTS "
            "FOR (n:Folder) REQUIRE n.path IS UNIQUE"
        )
        assert (
            d.drop_constraint("Folder", "path")
            == "DROP CONSTRAINT `cgr_folder_path` IF EXISTS"
        )
        assert d.create_index("Class", "name") == (
            "CREATE INDEX cgr_class_name IF NOT EXISTS FOR (n:Class) ON (n.name)"
        )
        assert d.show_constraints() == "SHOW CONSTRAINTS"
        assert (
            d.apply_memory_limit("MATCH (n) RETURN n;", 4096) == "MATCH (n) RETURN n;"
        )
        assert d.constraint_row_matches(
            {"labelsOrTypes": ["Folder"], "properties": ["path"], "name": "x"},
            "Folder",
            "path",
        )
        assert not d.constraint_row_matches(
            {"label": "Folder", "properties": ["path"]}, "Folder", "path"
        )
        assert not d.constraint_row_matches(
            {"labelsOrTypes": ["Folder"], "properties": ["name"]}, "Folder", "path"
        )


class TestNoCrossDialectLeakage:
    def test_no_dialect_emits_another_dialects_syntax_and_names_are_unique(
        self,
    ) -> None:
        neo = Neo4jDialect()
        mg = MemgraphDialect()
        for label, prop in REAL_PAIRS:
            for statement in (
                neo.create_constraint(label, prop),
                neo.drop_constraint(label, prop),
                neo.create_index(label, prop),
                neo.show_constraints(),
            ):
                assert "ASSERT" not in statement
                assert "CONSTRAINT INFO" not in statement
                assert "QUERY MEMORY LIMIT" not in statement
            for statement in (
                mg.create_constraint(label, prop),
                mg.drop_constraint(label, prop),
                mg.create_index(label, prop),
            ):
                assert "REQUIRE" not in statement
                assert "IF NOT EXISTS" not in statement
        names = {neo.create_constraint(label, prop) for label, prop in REAL_PAIRS}
        assert len(names) == len(set(REAL_PAIRS))


class TestLegacyConstraintDropAndQuoting:
    def test_neo4j_discovers_quotes_and_drops_real_constraint_names(self) -> None:
        d = Neo4jDialect()
        row = {
            "name": "legacy_folder_path_uc",
            "labelsOrTypes": ["Folder"],
            "properties": ["path"],
        }
        assert d.constraint_row_name(row) == "legacy_folder_path_uc"
        assert (
            d.constraint_row_name({"labelsOrTypes": ["Folder"], "properties": ["path"]})
            is None
        )
        assert (
            d.constraint_row_name(
                {"name": "", "labelsOrTypes": ["Folder"], "properties": ["path"]}
            )
            is None
        )
        assert (
            d.drop_constraint("Folder", "path", "legacy_folder_path_uc")
            == "DROP CONSTRAINT `legacy_folder_path_uc` IF EXISTS"
        )
        assert (
            d.drop_constraint("Folder", "path", None)
            == "DROP CONSTRAINT `cgr_folder_path` IF EXISTS"
        )
        assert (
            d.drop_constraint("Folder", "path", "legacy-folder path.uc")
            == "DROP CONSTRAINT `legacy-folder path.uc` IF EXISTS"
        )
        assert (
            d.drop_constraint("Folder", "path", "weird`name")
            == "DROP CONSTRAINT `weird``name` IF EXISTS"
        )

    def test_memgraph_ignores_constraint_names_and_does_not_quote(self) -> None:
        d = MemgraphDialect()
        assert d.constraint_row_name({"label": "Folder"}) is None
        assert d.drop_constraint("Folder", "path", "anything") == d.drop_constraint(
            "Folder", "path", None
        )
        assert "`" not in d.drop_constraint("Folder", "path")
