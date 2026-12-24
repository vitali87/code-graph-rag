from collections.abc import Generator
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from loguru import logger

from codebase_rag import constants as cs
from codebase_rag.config import settings
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.services.graph_service import MemgraphIngestor
from codebase_rag.types_defs import EmbeddingSymbol, ResultRow

MOCK_EMBEDDING = [0.1] * 768


def _fake_embed_batch(snippets: list[str], **_kwargs: object) -> list[list[float]]:
    return [MOCK_EMBEDDING for _ in snippets]


_PATCH_DEPS = patch(
    "codebase_rag.graph_updater.has_semantic_dependencies", return_value=True
)
_PATCH_EMBED_BATCH = patch(
    "codebase_rag.embedder.embed_code_batch", side_effect=_fake_embed_batch
)
_PATCH_STORE_BATCH = patch(
    "codebase_rag.vector_store.store_embedding_batch",
    side_effect=lambda _project, points: len(points),
)
_PATCH_RECONCILE = patch(
    "codebase_rag.vector_store.verify_stored_ids",
    side_effect=lambda _project, expected: set(expected),
)


@pytest.fixture(autouse=True)
def _no_stale_pruning() -> Generator[MagicMock, None, None]:
    # The pass also prunes the project's stale vectors; these tests are about
    # what it embeds, so the store is not opened for that.
    with patch(
        "codebase_rag.vector_store.delete_stale_embeddings", return_value=0
    ) as prune:
        yield prune


@pytest.fixture
def query_ingestor() -> MagicMock:
    mock = MagicMock(spec=MemgraphIngestor)
    mock.fetch_all = MagicMock(return_value=[])
    mock.execute_write = MagicMock()
    return mock


@pytest.fixture
def updater_with_query(temp_repo: Path, query_ingestor: MagicMock) -> GraphUpdater:
    parsers, queries = load_parsers()
    return GraphUpdater(
        ingestor=query_ingestor,
        repo_path=temp_repo,
        parsers=parsers,
        queries=queries,
    )


class TestGenerateSemanticEmbeddings:
    @patch("codebase_rag.graph_updater.has_semantic_dependencies", return_value=False)
    def test_skips_when_no_semantic_dependencies(
        self,
        _mock_deps: MagicMock,
        updater_with_query: GraphUpdater,
        query_ingestor: MagicMock,
    ) -> None:
        query_ingestor.fetch_all.reset_mock()  # Discard the project settings lookup.
        updater_with_query._generate_semantic_embeddings()
        query_ingestor.fetch_all.assert_not_called()

    @_PATCH_DEPS
    @_PATCH_EMBED_BATCH
    @_PATCH_STORE_BATCH
    @_PATCH_RECONCILE
    def test_returns_early_on_empty_results(
        self,
        _mock_reconcile: MagicMock,
        mock_store_batch: MagicMock,
        _mock_embed_batch: MagicMock,
        _mock_deps: MagicMock,
        updater_with_query: GraphUpdater,
        query_ingestor: MagicMock,
    ) -> None:
        query_ingestor.fetch_all.return_value = []
        updater_with_query._generate_semantic_embeddings()
        mock_store_batch.assert_not_called()

    @_PATCH_DEPS
    @_PATCH_EMBED_BATCH
    @_PATCH_STORE_BATCH
    @_PATCH_RECONCILE
    def test_embeds_valid_function_with_source(
        self,
        _mock_reconcile: MagicMock,
        mock_store_batch: MagicMock,
        mock_embed_batch: MagicMock,
        _mock_deps: MagicMock,
        updater_with_query: GraphUpdater,
        query_ingestor: MagicMock,
        temp_repo: Path,
    ) -> None:
        (temp_repo / "module.py").write_text("def hello():\n    return 42\n")
        row: ResultRow = {
            cs.KEY_NODE_ID: 1,
            cs.KEY_QUALIFIED_NAME: "myproject.module.hello",
            cs.KEY_LABEL: cs.NodeLabel.FUNCTION,
            cs.KEY_START_LINE: 1,
            cs.KEY_END_LINE: 2,
            cs.KEY_PATH: "module.py",
        }
        query_ingestor.fetch_all.return_value = [row]

        updater_with_query._generate_semantic_embeddings()

        mock_embed_batch.assert_called_once()
        snippets_arg = mock_embed_batch.call_args[0][0]
        assert len(snippets_arg) == 1
        assert "def hello()" in snippets_arg[0]
        mock_store_batch.assert_called_once()
        batch_arg = mock_store_batch.call_args[0][1]
        assert len(batch_arg) == 1
        assert batch_arg[0] == (
            1,
            MOCK_EMBEDDING,
            EmbeddingSymbol(cs.NodeLabel.FUNCTION, "myproject.module.hello"),
        )

    @patch("codebase_rag.graph_updater.has_semantic_dependencies", return_value=True)
    @patch(
        "codebase_rag.embedder.embed_code_batch",
        side_effect=RuntimeError("model error"),
    )
    @_PATCH_STORE_BATCH
    @_PATCH_RECONCILE
    def test_handles_embed_failure_gracefully(
        self,
        _mock_reconcile: MagicMock,
        mock_store_batch: MagicMock,
        _mock_embed_batch: MagicMock,
        _mock_deps: MagicMock,
        updater_with_query: GraphUpdater,
        query_ingestor: MagicMock,
        temp_repo: Path,
    ) -> None:
        (temp_repo / "module.py").write_text("def hello():\n    return 42\n")
        row: ResultRow = {
            cs.KEY_NODE_ID: 1,
            cs.KEY_QUALIFIED_NAME: "myproject.module.hello",
            cs.KEY_LABEL: cs.NodeLabel.FUNCTION,
            cs.KEY_START_LINE: 1,
            cs.KEY_END_LINE: 2,
            cs.KEY_PATH: "module.py",
        }
        query_ingestor.fetch_all.return_value = [row]

        updater_with_query._generate_semantic_embeddings()

        mock_store_batch.assert_not_called()

    @_PATCH_DEPS
    @_PATCH_EMBED_BATCH
    @_PATCH_STORE_BATCH
    @_PATCH_RECONCILE
    def test_a_function_and_a_method_sharing_a_name_are_two_symbols(
        self,
        mock_reconcile: MagicMock,
        mock_store_batch: MagicMock,
        _mock_embed_batch: MagicMock,
        _mock_deps: MagicMock,
        updater_with_query: GraphUpdater,
        query_ingestor: MagicMock,
        temp_repo: Path,
    ) -> None:
        (temp_repo / "clock.cpp").write_text(
            "struct Clock { static long now() { return 1; } };\n"
            "namespace Clock { long now() { return 2; } }\n"
        )
        rows: list[ResultRow] = [
            {
                cs.KEY_NODE_ID: node_id,
                cs.KEY_QUALIFIED_NAME: "proj.clock.Clock.now",
                cs.KEY_LABEL: label,
                cs.KEY_START_LINE: line,
                cs.KEY_END_LINE: line,
                cs.KEY_PATH: "clock.cpp",
            }
            for node_id, label, line in (
                (1, cs.NodeLabel.METHOD, 1),
                (2, cs.NodeLabel.FUNCTION, 2),
            )
        ]
        query_ingestor.fetch_all.return_value = rows

        updater_with_query._generate_semantic_embeddings()

        method = EmbeddingSymbol(cs.NodeLabel.METHOD, "proj.clock.Clock.now")
        function = EmbeddingSymbol(cs.NodeLabel.FUNCTION, "proj.clock.Clock.now")
        batch_arg = mock_store_batch.call_args[0][1]
        assert [(node_id, symbol) for node_id, _emb, symbol in batch_arg] == [
            (1, method),
            (2, function),
        ]
        assert mock_reconcile.call_args[0][1] == {1: method, 2: function}


class TestBatchedEmbeddingDispatch:
    @_PATCH_DEPS
    @_PATCH_EMBED_BATCH
    @_PATCH_STORE_BATCH
    @_PATCH_RECONCILE
    def test_dispatches_single_batch_call_for_multiple_snippets(
        self,
        _mock_reconcile: MagicMock,
        _mock_store_batch: MagicMock,
        mock_embed_batch: MagicMock,
        _mock_deps: MagicMock,
        updater_with_query: GraphUpdater,
        query_ingestor: MagicMock,
        temp_repo: Path,
    ) -> None:
        (temp_repo / "a.py").write_text("def f1():\n    return 1\n")
        (temp_repo / "b.py").write_text("def f2():\n    return 2\n")
        (temp_repo / "c.py").write_text("def f3():\n    return 3\n")
        rows: list[ResultRow] = [
            {
                cs.KEY_NODE_ID: i + 1,
                cs.KEY_QUALIFIED_NAME: f"proj.{name}.f{i + 1}",
                cs.KEY_LABEL: cs.NodeLabel.FUNCTION,
                cs.KEY_START_LINE: 1,
                cs.KEY_END_LINE: 2,
                cs.KEY_PATH: f"{name}.py",
            }
            for i, name in enumerate(("a", "b", "c"))
        ]
        query_ingestor.fetch_all.return_value = rows

        updater_with_query._generate_semantic_embeddings()

        assert mock_embed_batch.call_count == 1
        snippets_arg = mock_embed_batch.call_args[0][0]
        assert len(snippets_arg) == 3


@pytest.fixture
def info_messages() -> Generator[list[str], None, None]:
    messages: list[str] = []
    sink = logger.add(
        lambda line: messages.append(line.strip()), level="INFO", format="{message}"
    )
    try:
        yield messages
    finally:
        logger.remove(sink)


def _embedding_rows(count: int) -> list[ResultRow]:
    return [
        {
            cs.KEY_NODE_ID: i,
            cs.KEY_QUALIFIED_NAME: f"proj.source.f{i}",
            cs.KEY_LABEL: cs.NodeLabel.FUNCTION,
            cs.KEY_START_LINE: 1,
            cs.KEY_END_LINE: 2,
            cs.KEY_PATH: "source.py",
        }
        for i in range(1, count + 1)
    ]


def test_progress_counts_scanned_rows_separately_from_saved_vectors(
    updater_with_query: GraphUpdater,
    query_ingestor: MagicMock,
    temp_repo: Path,
    info_messages: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (temp_repo / "source.py").write_text("def f():\n    return 1\n")
    rows = _embedding_rows(11)
    rows[0][cs.KEY_PATH] = "gone.py"
    query_ingestor.fetch_all.return_value = rows
    monkeypatch.setattr(settings, "QDRANT_BATCH_SIZE", 3)
    monkeypatch.setattr(settings, "EMBEDDING_PROGRESS_INTERVAL", 4)
    with (
        _PATCH_DEPS,
        _PATCH_EMBED_BATCH,
        _PATCH_STORE_BATCH as store,
        _PATCH_RECONCILE,
        patch("codebase_rag.graph_updater.time") as clock,
    ):
        store.side_effect = [0, 3, 3, 1]
        clock.monotonic.side_effect = [100, 108, 120, 130]
        updater_with_query._generate_semantic_embeddings()

    assert [line for line in info_messages if "ETA" in line] == [
        "Embedding progress 4/11 processed, 0 saved, ETA 0:00:14",
        "Embedding progress 10/11 processed, 6 saved, ETA 0:00:02",
    ]
    assert "Successfully generated 7 semantic embeddings" in info_messages


@pytest.mark.parametrize(
    ("provider", "device", "hint"),
    [
        (cs.EmbeddingProvider.UNIXCODER, cs.EmbeddingDevice.CPU, True),
        (cs.EmbeddingProvider.UNIXCODER, cs.EmbeddingDevice.MPS, False),
        (cs.EmbeddingProvider.UNIXCODER, cs.EmbeddingDevice.CUDA, False),
        (cs.EmbeddingProvider.OPENAI, cs.EmbeddingDevice.CPU, False),
    ],
)
def test_fast_batches_limit_info_and_only_local_cpu_gets_the_hint(
    updater_with_query: GraphUpdater,
    query_ingestor: MagicMock,
    temp_repo: Path,
    info_messages: list[str],
    monkeypatch: pytest.MonkeyPatch,
    provider: cs.EmbeddingProvider,
    device: cs.EmbeddingDevice,
    hint: bool,
) -> None:
    (temp_repo / "source.py").write_text("def f():\n    return 1\n")
    query_ingestor.fetch_all.return_value = _embedding_rows(12)
    monkeypatch.setattr(settings, "QDRANT_BATCH_SIZE", 3)
    monkeypatch.setattr(settings, "EMBEDDING_PROGRESS_INTERVAL", 2)
    monkeypatch.setattr(settings, "EMBEDDING_PROVIDER", provider)
    with (
        _PATCH_DEPS,
        _PATCH_EMBED_BATCH,
        _PATCH_STORE_BATCH,
        _PATCH_RECONCILE,
        patch("codebase_rag.embedder.has_torch", return_value=True),
        patch("codebase_rag.embedder.has_transformers", return_value=True),
        patch(
            "codebase_rag.embedder._select_device", create=True, return_value=device
        ) as select,
        patch("codebase_rag.graph_updater.time") as clock,
    ):
        clock.monotonic.side_effect = [100, 101, 102, 103]
        updater_with_query._generate_semantic_embeddings()

    assert [line for line in info_messages if "ETA" in line] == [
        "Embedding progress 3/12 processed, 3 saved, ETA 0:00:03"
    ]
    assert sum(
        "CPU" in line and "--no-embeddings" in line for line in info_messages
    ) == int(hint)
    if provider == cs.EmbeddingProvider.OPENAI:
        select.assert_not_called()
    assert "Successfully generated 12 semantic embeddings" in info_messages
