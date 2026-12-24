from __future__ import annotations

from unittest.mock import MagicMock, patch

from codebase_rag.constants import (
    _NODE_LABEL_UNIQUE_KEYS,
    KEY_NAME,
    KEY_QUALIFIED_NAME,
    LANGUAGE_METADATA,
    MERGE_KEY_PROPS_BY_REL,
    NODE_NAME_INDEXES,
    NODE_UNIQUE_CONSTRAINTS,
    NodeLabel,
    RelationshipType,
    SupportedLanguage,
    UniqueKeyType,
)
from codebase_rag.language_spec import LANGUAGE_SPECS, get_language_for_extension
from codebase_rag.services.graph_service import MemgraphIngestor
from codebase_rag.types_defs import NodeType


def test_all_node_labels_and_types_have_valid_constraints() -> None:
    assert set(NodeLabel) == set(_NODE_LABEL_UNIQUE_KEYS.keys())
    expected = {
        label.value: key.value for label, key in _NODE_LABEL_UNIQUE_KEYS.items()
    }
    assert NODE_UNIQUE_CONSTRAINTS == expected
    assert {t.value for t in NodeType} <= {label.value for label in NodeLabel}
    valid_keys = set(UniqueKeyType)
    assert all(key in valid_keys for key in _NODE_LABEL_UNIQUE_KEYS.values())
    for rel_type in RelationshipType:
        assert rel_type.name == rel_type.value == rel_type.value.upper()


def test_all_supported_languages_have_specs_metadata_and_extensions() -> None:
    for lang in SupportedLanguage:
        assert lang in LANGUAGE_METADATA
        assert LANGUAGE_METADATA[lang].status is not None
        spec = LANGUAGE_SPECS.get(lang)
        assert spec is not None, f"Missing spec/exts for {lang}"
        assert spec.file_extensions, f"Missing spec/exts for {lang}"
        assert spec.function_node_types is not None
        assert spec.class_node_types is not None
        assert spec.module_node_types is not None
        assert spec.call_node_types is not None
        for ext in spec.file_extensions:
            mapped = get_language_for_extension(ext)
            assert mapped is not None, f"Unmapped extension {ext}"


def test_all_node_labels_flush_and_missing_unique_key_skips_safely() -> None:
    for label in NodeLabel:
        ingestor = MemgraphIngestor(host="localhost", port=7687, batch_size=10)
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.cursor.return_value = mock_cursor
        ingestor.conn = mock_conn

        unique_key = NODE_UNIQUE_CONSTRAINTS[label.value]
        ingestor.node_buffer.append(
            (label.value, {unique_key: f"test_{label.value}_id", KEY_NAME: "test"})
        )
        ingestor.flush_nodes()
        mock_cursor.execute.assert_called_once()
        assert ingestor.node_buffer == []

        ingestor.node_buffer.append((label.value, {KEY_NAME: "without_unique_key"}))
        ingestor.flush_nodes()
        assert ingestor.node_buffer == []


def test_all_relationship_types_flush_including_siteless_two_query_path() -> None:
    for rel_type in RelationshipType:
        ingestor = MemgraphIngestor(host="localhost", port=7687, batch_size=10)
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.cursor.return_value = mock_cursor
        mock_cursor.fetchall.return_value = [(1,)]
        col = MagicMock()
        col.name = "created"
        mock_cursor.description = [col]
        ingestor.conn = mock_conn

        ingestor.ensure_relationship_batch(
            (NodeLabel.MODULE.value, KEY_QUALIFIED_NAME, "module.test"),
            rel_type.value,
            (NodeLabel.FUNCTION.value, KEY_QUALIFIED_NAME, "module.test.func"),
            {key: 1 for key in MERGE_KEY_PROPS_BY_REL.get(rel_type.value, ())},
        )
        ingestor.flush_relationships()
        mock_cursor.execute.assert_called_once()
        assert ingestor._rel_count == 0

    for rel_type_name in sorted(MERGE_KEY_PROPS_BY_REL):
        ingestor = MemgraphIngestor(host="localhost", port=7687, batch_size=10)
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.cursor.return_value = mock_cursor
        mock_cursor.fetchall.side_effect = [[], [(0,)]]
        col = MagicMock()
        col.name = "row_index"
        mock_cursor.description = [col]
        ingestor.conn = mock_conn

        ingestor.ensure_relationship_batch(
            (NodeLabel.MODULE.value, KEY_QUALIFIED_NAME, "module.test"),
            rel_type_name,
            (NodeLabel.FUNCTION.value, KEY_QUALIFIED_NAME, "module.test.func"),
        )
        ingestor.flush_relationships()
        queries = [c.args[0] for c in mock_cursor.execute.call_args_list]
        assert len(queries) == 2, queries
        assert not any("MERGE" in q for q in queries), queries
        assert "IS NULL" in queries[0], queries
        assert "CREATE" in queries[1], queries
        assert ingestor._rel_count == 0


def test_ensure_constraints_creates_all_constraints_and_indexes() -> None:
    ingestor = MemgraphIngestor(host="localhost", port=7687)
    executed_queries: list[str] = []

    with patch.object(
        MemgraphIngestor,
        "_execute_query",
        side_effect=lambda query, params=None, *, schema=False: (
            executed_queries.append(query) or []
        ),
    ):
        ingestor.ensure_constraints()

    for label in NodeLabel:
        prop = NODE_UNIQUE_CONSTRAINTS[label.value]
        assert (
            f"CREATE CONSTRAINT ON (n:{label.value}) ASSERT n.{prop} IS UNIQUE;"
            in executed_queries
        )
        assert f"CREATE INDEX ON :{label.value}({prop});" in executed_queries
    for label in NODE_NAME_INDEXES:
        assert f"CREATE INDEX ON :{label}({KEY_NAME});" in executed_queries
