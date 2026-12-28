# MPS command-buffer hygiene (issue #689): on Apple Silicon the embedding
# pass wedges inside Metal's waitUntilCompleted when command buffers pile
# up across thousands of batches, so the embedder must synchronize and
# release cached Metal memory after every batch it runs on MPS.

from __future__ import annotations

from collections.abc import Generator
from unittest.mock import MagicMock, patch

import pytest

from codebase_rag import constants as cs
from codebase_rag.embedder import clear_embedding_cache
from codebase_rag.utils.dependencies import has_torch, has_transformers


def _has_semantic_deps() -> bool:
    return has_torch() and has_transformers()


pytestmark = pytest.mark.skipif(
    not _has_semantic_deps(), reason="torch/transformers not installed"
)


@pytest.fixture(autouse=True)
def reset_cache() -> Generator[None, None, None]:
    clear_embedding_cache()
    yield
    clear_embedding_cache()


@pytest.fixture
def mock_unixcoder() -> MagicMock:
    mock_model = MagicMock()
    mock_model.eval.return_value = mock_model

    mock_param = MagicMock()
    mock_param.device = "cpu"
    mock_model.parameters.return_value = iter([mock_param])
    mock_model.config.pad_token_id = 1

    return mock_model


@pytest.fixture(autouse=True)
def reset_batch_counter(monkeypatch: pytest.MonkeyPatch) -> None:
    from codebase_rag import embedder

    monkeypatch.setattr(embedder, "_batches_since_cache_drop", 0)


class TestSyncAfterBatch:
    def test_cache_dropped_once_per_interval(self) -> None:
        from codebase_rag.embedder import _sync_after_batch

        with (
            patch("codebase_rag.embedder.torch.mps.synchronize") as mock_sync,
            patch("codebase_rag.embedder.torch.mps.empty_cache") as mock_empty,
        ):
            for _ in range(cs.EMBEDDING_MPS_CACHE_DROP_INTERVAL + 1):
                _sync_after_batch(cs.EmbeddingDevice.MPS)

        assert mock_sync.call_count == cs.EMBEDDING_MPS_CACHE_DROP_INTERVAL + 1
        mock_empty.assert_called_once()


class TestEmbedCallsSync:
    def test_embed_code_batch_syncs_once_per_chunk(
        self, mock_unixcoder: MagicMock
    ) -> None:
        import torch

        from codebase_rag.embedder import embed_code_batch

        snippets = [f"def f{i}(): pass" for i in range(5)]
        mock_unixcoder.tokenize.side_effect = lambda batch, **_kw: (
            [[1, 2, 3]] * len(batch)
        )
        mock_unixcoder.side_effect = lambda tensor: (
            torch.zeros(tensor.shape[0], 5, 768),
            torch.zeros(tensor.shape[0], 768),
        )

        with (
            patch("codebase_rag.embedder.get_model", return_value=mock_unixcoder),
            patch("codebase_rag.embedder._sync_after_batch") as mock_sync,
        ):
            embed_code_batch(snippets, batch_size=2)

        assert mock_sync.call_count == 3


class TestModelLoadDrain:
    """The weight upload is drained before the first batch (issue #2218)."""

    @pytest.mark.parametrize(
        ("device", "moved", "drained"),
        [
            (cs.EmbeddingDevice.MPS, True, True),
            (cs.EmbeddingDevice.CUDA, True, False),
            (cs.EmbeddingDevice.CPU, False, False),
        ],
    )
    def test_only_an_mps_load_drains_the_stream(
        self,
        mock_unixcoder: MagicMock,
        device: cs.EmbeddingDevice,
        moved: bool,
        drained: bool,
    ) -> None:
        from codebase_rag import embedder

        events: list[str] = []
        mock_unixcoder.to.side_effect = lambda _device: (
            events.append("to") or mock_unixcoder
        )

        embedder.get_model.cache_clear()
        with (
            patch("codebase_rag.embedder.UniXcoder", return_value=mock_unixcoder),
            patch("codebase_rag.embedder._select_device", return_value=device),
            patch(
                "codebase_rag.embedder.torch.mps.synchronize",
                side_effect=lambda: events.append("sync"),
            ),
            patch("codebase_rag.embedder.torch.mps.empty_cache") as mock_empty,
        ):
            assert embedder.get_model() is mock_unixcoder

        expected = (["to"] if moved else []) + (["sync"] if drained else [])
        assert events == expected
        mock_empty.assert_not_called()
        # The load drain is not a batch: it must not advance the cache-drop
        # interval that `_sync_after_batch` counts.
        assert embedder._batches_since_cache_drop == 0
        embedder.get_model.cache_clear()
