from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.types_defs import ResultRow, ResultValue


@pytest.fixture
def graph_updater(temp_repo: Path, mock_ingestor: MagicMock) -> GraphUpdater:
    parsers, queries = load_parsers()
    return GraphUpdater(
        ingestor=mock_ingestor,
        repo_path=temp_repo,
        parsers=parsers,
        queries=queries,
    )


class TestParseEmbeddingResult:
    def test_valid_input_all_fields(self, graph_updater: GraphUpdater) -> None:
        row: ResultRow = {
            cs.KEY_NODE_ID: 42,
            cs.KEY_QUALIFIED_NAME: "myproject.module.func",
            cs.KEY_LABEL: cs.NodeLabel.FUNCTION,
            cs.KEY_START_LINE: 10,
            cs.KEY_END_LINE: 20,
            cs.KEY_PATH: "src/module.py",
        }

        result = graph_updater._parse_embedding_result(row)

        assert result is not None
        assert result[cs.KEY_NODE_ID] == 42
        assert result[cs.KEY_QUALIFIED_NAME] == "myproject.module.func"
        assert result[cs.KEY_LABEL] == cs.NodeLabel.FUNCTION
        assert result[cs.KEY_START_LINE] == 10
        assert result[cs.KEY_END_LINE] == 20
        assert result[cs.KEY_PATH] == "src/module.py"

    def test_valid_input_required_fields_only(
        self, graph_updater: GraphUpdater
    ) -> None:
        row: ResultRow = {
            cs.KEY_NODE_ID: 1,
            cs.KEY_QUALIFIED_NAME: "pkg.func",
            cs.KEY_LABEL: cs.NodeLabel.FUNCTION,
        }

        result = graph_updater._parse_embedding_result(row)

        assert result is not None
        assert result[cs.KEY_NODE_ID] == 1
        assert result[cs.KEY_QUALIFIED_NAME] == "pkg.func"
        assert result[cs.KEY_START_LINE] is None
        assert result[cs.KEY_END_LINE] is None
        assert result[cs.KEY_PATH] is None

    def test_missing_node_id_returns_none(self, graph_updater: GraphUpdater) -> None:
        row: ResultRow = {
            cs.KEY_QUALIFIED_NAME: "pkg.func",
            cs.KEY_LABEL: cs.NodeLabel.FUNCTION,
            cs.KEY_START_LINE: 5,
        }

        result = graph_updater._parse_embedding_result(row)

        assert result is None

    @pytest.mark.parametrize(
        "label", [cs.NodeLabel.CLASS.value, "Unknown", ["Function"], 7]
    )
    def test_label_of_no_embedded_kind_returns_none(
        self, graph_updater: GraphUpdater, label: ResultValue
    ) -> None:
        row: ResultRow = {
            cs.KEY_NODE_ID: 42,
            cs.KEY_QUALIFIED_NAME: "pkg.func",
            cs.KEY_LABEL: label,
        }

        result = graph_updater._parse_embedding_result(row)

        assert result is None

    def test_start_line_not_int_becomes_none(self, graph_updater: GraphUpdater) -> None:
        row: ResultRow = {
            cs.KEY_NODE_ID: 42,
            cs.KEY_QUALIFIED_NAME: "pkg.func",
            cs.KEY_LABEL: cs.NodeLabel.FUNCTION,
            cs.KEY_START_LINE: "ten",
            cs.KEY_END_LINE: 20,
        }

        result = graph_updater._parse_embedding_result(row)

        assert result is not None
        assert result[cs.KEY_START_LINE] is None
        assert result[cs.KEY_END_LINE] == 20
