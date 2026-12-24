from __future__ import annotations

import tempfile
from collections.abc import Generator
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from codebase_rag.embedder import EmbeddingCache, clear_embedding_cache
from codebase_rag.utils.dependencies import (
    has_torch,
    has_transformers,
)

# These embed for real. Gating on the weights being on disk keeps the unit
# suite off the network: a HuggingFace outage or 429 used to fail PRs for
# reasons unrelated to the change under test (issue #1092). CI populates the
# hub cache in an explicit step, so there the tests still run and still fail
# hard.


def _has_semantic_deps() -> bool:
    return has_torch() and has_transformers()


@pytest.fixture
def mock_unixcoder() -> MagicMock:
    mock_model = MagicMock()
    mock_model.eval.return_value = mock_model
    mock_model.cuda.return_value = mock_model

    mock_param = MagicMock()
    mock_param.device = "cpu"
    mock_model.parameters.return_value = iter([mock_param])

    mock_model.tokenize.return_value = [[1, 2, 3, 4, 5]]
    mock_model.config.pad_token_id = 1

    return mock_model


@pytest.fixture
def reset_model_cache() -> Generator[None, None, None]:
    if _has_semantic_deps():
        from codebase_rag.embedder import (
            get_model,  # ty: ignore[possibly-missing-import]
        )

        get_model.cache_clear()
    yield
    if _has_semantic_deps():
        from codebase_rag.embedder import (
            get_model,  # ty: ignore[possibly-missing-import]
        )

        get_model.cache_clear()


@pytest.fixture(autouse=True)
def reset_cache() -> Generator[None, None, None]:
    clear_embedding_cache()
    yield
    clear_embedding_cache()


@pytest.mark.skipif(not _has_semantic_deps(), reason="torch/transformers not installed")
def test_embed_code_returns_768_dimensional_vector(
    mock_unixcoder: MagicMock, reset_model_cache: None
) -> None:
    import torch

    mock_embedding = torch.zeros(1, 768)
    mock_unixcoder.return_value = (torch.zeros(1, 5, 768), mock_embedding)

    with patch("codebase_rag.embedder.get_model", return_value=mock_unixcoder):
        from codebase_rag.embedder import embed_code

        result = embed_code("def hello(): pass")

    assert isinstance(result, list)
    assert len(result) == 768


@pytest.mark.skipif(not _has_semantic_deps(), reason="torch/transformers not installed")
def test_get_model_is_cached(reset_model_cache: None) -> None:
    from codebase_rag.embedder import get_model  # ty: ignore[possibly-missing-import]

    with patch("codebase_rag.embedder.UniXcoder") as mock_unixcoder_class:
        mock_instance = MagicMock()
        mock_instance.eval.return_value = mock_instance
        mock_unixcoder_class.return_value = mock_instance

        with patch("codebase_rag.embedder.torch.cuda.is_available", return_value=False):
            model1 = get_model()
            model2 = get_model()

    assert model1 is model2
    mock_unixcoder_class.assert_called_once()


@pytest.mark.skipif(not _has_semantic_deps(), reason="torch/transformers not installed")
def test_select_device_prefers_cuda() -> None:
    from codebase_rag.embedder import (
        _select_device,  # ty: ignore[possibly-missing-import]
    )

    with patch("codebase_rag.embedder.torch.cuda.is_available", return_value=True):
        with patch(
            "codebase_rag.embedder.torch.backends.mps.is_available", return_value=True
        ):
            assert _select_device() == "cuda"


@pytest.mark.skipif(not _has_semantic_deps(), reason="torch/transformers not installed")
def test_select_device_uses_mps_when_cuda_unavailable() -> None:
    from codebase_rag.embedder import (
        _select_device,  # ty: ignore[possibly-missing-import]
    )

    with patch("codebase_rag.embedder.torch.cuda.is_available", return_value=False):
        with patch(
            "codebase_rag.embedder.torch.backends.mps.is_available", return_value=True
        ):
            assert _select_device() == "mps"


@pytest.mark.skipif(not _has_semantic_deps(), reason="torch/transformers not installed")
def test_select_device_falls_back_to_cpu() -> None:
    from codebase_rag.embedder import (
        _select_device,  # ty: ignore[possibly-missing-import]
    )

    with patch("codebase_rag.embedder.torch.cuda.is_available", return_value=False):
        with patch(
            "codebase_rag.embedder.torch.backends.mps.is_available", return_value=False
        ):
            assert _select_device() == "cpu"


def test_embed_code_raises_without_dependencies() -> None:
    if _has_semantic_deps():
        pytest.skip("Dependencies are installed")

    from codebase_rag.embedder import embed_code

    with pytest.raises(RuntimeError, match="Semantic search requires"):
        embed_code("x = 1")


def test_embedding_cache_put_and_get() -> None:
    cache = EmbeddingCache()
    embedding = [0.1, 0.2, 0.3]
    cache.put("def foo(): pass", embedding)
    assert cache.get("def foo(): pass") == embedding


def test_embedding_cache_load_corrupt_file() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        cache_path = Path(tmpdir) / "corrupt.json"
        cache_path.write_text("not valid json data", encoding="utf-8")
        cache = EmbeddingCache(path=cache_path)
        cache.load()
        assert len(cache) == 0


@pytest.mark.skipif(not _has_semantic_deps(), reason="torch/transformers not installed")
def test_embed_code_uses_cache(
    mock_unixcoder: MagicMock, reset_model_cache: None
) -> None:
    import torch

    from codebase_rag.embedder import embed_code, get_embedding_cache

    mock_embedding = torch.zeros(1, 768)
    mock_unixcoder.return_value = (torch.zeros(1, 5, 768), mock_embedding)

    cache = get_embedding_cache()
    cache.put("cached_code", [0.42] * 768)

    with patch("codebase_rag.embedder.get_model", return_value=mock_unixcoder):
        result = embed_code("cached_code")

    assert result == [0.42] * 768
    mock_unixcoder.tokenize.assert_not_called()


@pytest.mark.skipif(not _has_semantic_deps(), reason="torch/transformers not installed")
def test_embed_code_batch_partial_cache(
    mock_unixcoder: MagicMock, reset_model_cache: None
) -> None:
    import torch

    from codebase_rag.embedder import embed_code_batch, get_embedding_cache

    cache = get_embedding_cache()
    cache.put("a", [1.0] * 768)

    mock_unixcoder.tokenize.return_value = [[1, 2, 3]]
    mock_embedding = torch.full((1, 768), 3.0)
    mock_unixcoder.return_value = (torch.zeros(1, 5, 768), mock_embedding)

    with patch("codebase_rag.embedder.get_model", return_value=mock_unixcoder):
        results = embed_code_batch(["a", "b"])

    assert results[0] == [1.0] * 768
    assert results[1] == [3.0] * 768
    mock_unixcoder.tokenize.assert_called_once_with(["b"], max_length=512)


@pytest.mark.skipif(not _has_semantic_deps(), reason="torch/transformers not installed")
def test_embed_code_batch_respects_batch_size(
    mock_unixcoder: MagicMock, reset_model_cache: None
) -> None:
    import torch

    from codebase_rag.embedder import embed_code_batch

    snippets = [f"def f{i}(): pass" for i in range(5)]

    def side_effect_tokenize(batch: list[str], **kwargs: int | bool) -> list[list[int]]:
        return [[1, 2, 3]] * len(batch)

    mock_unixcoder.tokenize.side_effect = side_effect_tokenize

    def side_effect_forward(tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n = tensor.shape[0]
        return torch.zeros(n, 5, 768), torch.zeros(n, 768)

    mock_unixcoder.side_effect = side_effect_forward

    with patch("codebase_rag.embedder.get_model", return_value=mock_unixcoder):
        results = embed_code_batch(snippets, batch_size=2)

    assert len(results) == 5
    batches = [call.args[0] for call in mock_unixcoder.call_args_list]
    assert [batch.shape[0] for batch in batches] == [2, 2, 1]
    # Token ids index the embedding table, so the padding must be one of them.
    assert not any(batch.is_floating_point() for batch in batches)


PAD = 1


def _embed_recording_batches(
    model: MagicMock, lengths: list[int], **kwargs: int
) -> tuple[list[list[float]], list[list[list[int]]]]:
    """Embed one snippet of each token length on a fake model that answers a
    row with its token count and first token; the batches the model was given
    come back beside the vectors."""
    import torch

    from codebase_rag.embedder import embed_code_batch

    snippets = [f"{index}:{length}" for index, length in enumerate(lengths)]
    batches: list[list[list[int]]] = []

    def tokenize(
        inputs: list[str], max_length: int = 512, padding: bool = False
    ) -> list[list[int]]:
        rows = []
        for snippet in inputs:
            index, length = map(int, snippet.split(":"))
            row = [100 + index] * min(length, max_length)
            rows.append(row + [PAD] * (max_length - len(row)) if padding else row)
        return rows

    def forward(ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batches.append(ids.tolist())
        return ids, torch.stack([ids.ne(PAD).sum(1), ids[:, 0]], dim=1).float()

    model.config.pad_token_id = PAD
    model.tokenize.side_effect = tokenize
    model.side_effect = forward
    with patch("codebase_rag.embedder.get_model", return_value=model):
        return embed_code_batch(snippets, **kwargs), batches


@pytest.mark.skipif(not _has_semantic_deps(), reason="torch/transformers not installed")
def test_a_short_snippet_is_not_run_at_a_long_ones_width(
    mock_unixcoder: MagicMock,
) -> None:
    _, batches = _embed_recording_batches(mock_unixcoder, [10, 500, 12, 70])
    widths = {len(row): len(batch) for batch in batches for row in batch}
    assert widths == {64: 2, 128: 1, 512: 1}


@pytest.mark.skipif(not _has_semantic_deps(), reason="torch/transformers not installed")
@pytest.mark.parametrize(
    ("length", "width"),
    [(1, 64), (64, 64), (65, 128), (448, 448), (449, 500), (500, 500), (900, 500)],
)
def test_a_batch_is_never_wider_than_the_limit_nor_narrower_than_its_rows(
    length: int, width: int, mock_unixcoder: MagicMock
) -> None:
    ((kept, _),), ((row,),) = _embed_recording_batches(
        mock_unixcoder, [length], max_length=500
    )
    assert len(row) == width
    # Nothing but padding was added, and nothing under the limit was cut.
    assert kept == min(length, 500)


@pytest.mark.skipif(not _has_semantic_deps(), reason="torch/transformers not installed")
def test_vectors_come_back_in_the_order_of_their_snippets(
    mock_unixcoder: MagicMock,
) -> None:
    lengths = [300, 5, 130, 64, 65, 300, 7, 512, 5]
    vectors, batches = _embed_recording_batches(mock_unixcoder, lengths, batch_size=2)
    assert vectors == [
        [float(length), 100.0 + index] for index, length in enumerate(lengths)
    ]
    # The control: grouping did reorder the rows, and kept to the batch size.
    assert [row[0] - 100 for batch in batches for row in batch] != list(range(9))
    assert max(map(len, batches)) == 2


def test_embedding_cache_persistence_roundtrip() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        cache_path = Path(tmpdir) / "subdir" / "cache.json"

        cache1 = EmbeddingCache(path=cache_path)
        cache1.put("fn_a", [0.1, 0.2])
        cache1.put("fn_b", [0.3, 0.4])
        cache1.save()

        cache2 = EmbeddingCache(path=cache_path)
        cache2.load()
        assert cache2.get("fn_a") == [0.1, 0.2]
        assert cache2.get("fn_b") == [0.3, 0.4]
        assert cache2.get("fn_c") is None
        assert len(cache2) == 2


@pytest.mark.skipif(not _has_semantic_deps(), reason="torch/transformers not installed")
def test_lazy_numpy_export_resolves() -> None:
    import numpy as np

    from codebase_rag import embedder

    assert embedder.np is np
