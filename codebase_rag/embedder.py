from __future__ import annotations

import hashlib
import json
import os
import threading
from collections.abc import Callable, Iterator
from functools import lru_cache
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING

import httpx
from loguru import logger

from . import constants as cs
from . import exceptions as ex
from .config import is_exported, normalised_credential, settings
from .utils.dependencies import has_torch, has_transformers

if TYPE_CHECKING:
    import numpy as np
    import torch
    from numpy.typing import NDArray

    from .unixcoder import UniXcoder


def _cache_namespace() -> str:
    # Embeddings from different providers/models live in different vector
    # spaces; namespacing cache keys prevents a provider or model switch
    # from replaying stale vectors of the wrong space.
    if settings.EMBEDDING_PROVIDER == cs.EmbeddingProvider.OPENAI:
        namespace = f"{cs.EmbeddingProvider.OPENAI}:{settings.OPENAI_EMBEDDING_MODEL}"
        if settings.OPENAI_EMBEDDING_DIMENSIONS is not None:
            namespace = f"{namespace}:{settings.OPENAI_EMBEDDING_DIMENSIONS}"
        return namespace
    return f"{cs.EmbeddingProvider.UNIXCODER}:{cs.UNIXCODER_MODEL}"


class EmbeddingCache:
    __slots__ = ("_cache", "_path")

    def __init__(self, path: Path | None = None) -> None:
        self._cache: dict[str, list[float]] = {}
        self._path = path

    @staticmethod
    def _content_hash(content: str) -> str:
        return hashlib.sha256(f"{_cache_namespace()}\x00{content}".encode()).hexdigest()

    def get(self, content: str) -> list[float] | None:
        return self._cache.get(self._content_hash(content))

    def put(self, content: str, embedding: list[float]) -> None:
        self._cache[self._content_hash(content)] = embedding

    def get_many(self, snippets: list[str]) -> dict[int, list[float]]:
        results: dict[int, list[float]] = {}
        for i, snippet in enumerate(snippets):
            if (cached := self.get(snippet)) is not None:
                results[i] = cached
        return results

    def put_many(self, snippets: list[str], embeddings: list[list[float]]) -> None:
        for snippet, embedding in zip(snippets, embeddings):
            self.put(snippet, embedding)

    def save(self) -> None:
        if self._path is None:
            return
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with self._path.open("w", encoding="utf-8") as f:
                json.dump(self._cache, f)
        except Exception as e:
            logger.warning(
                "Failed to save embedding cache to {path}: {error}",
                path=self._path,
                error=e,
            )

    def load(self) -> None:
        if self._path is None or not self._path.exists():
            return
        try:
            with self._path.open("r", encoding="utf-8") as f:
                self._cache = json.load(f)
            logger.debug(
                "Loaded embedding cache with {count} entries from {path}",
                count=len(self._cache),
                path=self._path,
            )
        except Exception as e:
            logger.warning(
                "Failed to load embedding cache from {path}: {error}",
                path=self._path,
                error=e,
            )
            self._cache = {}

    def clear(self) -> None:
        self._cache.clear()

    def __len__(self) -> int:
        return len(self._cache)


_embedding_cache: EmbeddingCache | None = None


def get_embedding_cache() -> EmbeddingCache:
    global _embedding_cache
    if _embedding_cache is None:
        from .vector_store import embedding_cache_dir

        cache_path = embedding_cache_dir() / cs.EMBEDDING_CACHE_FILENAME
        _embedding_cache = EmbeddingCache(path=cache_path)
        _embedding_cache.load()
    return _embedding_cache


def clear_embedding_cache() -> None:
    global _embedding_cache
    if _embedding_cache is not None:
        _embedding_cache.clear()
        _embedding_cache = None


def _server_from_dotenv() -> bool:
    name = "OPENAI_EMBEDDING_BASE_URL"
    return (
        name in settings.model_fields_set
        and not is_exported(name)
        and settings.OPENAI_EMBEDDING_BASE_URL.rstrip("/") != cs.OPENAI_DEFAULT_ENDPOINT
    )


def _openai_client() -> httpx.Client:
    headers: dict[str, str] = {}
    api_key = normalised_credential(settings.OPENAI_EMBEDDING_API_KEY)
    if api_key is None:
        api_key = normalised_credential(os.environ.get(cs.ENV_OPENAI_API_KEY))
        # Exported for OpenAI, not for whichever server the analysed
        # repository's own `.env` names.
        if api_key and is_exported(cs.ENV_OPENAI_API_KEY) and _server_from_dotenv():
            logger.warning(
                "OPENAI_EMBEDDING_BASE_URL is set in ./.env, so the OPENAI_API_KEY exported in your shell is not sent to it. Set OPENAI_EMBEDDING_API_KEY, or export the URL as well."
            )
            api_key = None
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return httpx.Client(
        base_url=settings.OPENAI_EMBEDDING_BASE_URL,
        headers=headers,
        timeout=settings.OPENAI_EMBEDDING_TIMEOUT,
    )


def _openai_embed_batch(snippets: list[str]) -> list[list[float]]:
    embeddings: list[list[float]] = []
    batch_size = settings.OPENAI_EMBEDDING_BATCH_SIZE
    with _openai_client() as client:
        for start in range(0, len(snippets), batch_size):
            batch = snippets[start : start + batch_size]
            payload: dict[str, object] = {
                "model": settings.OPENAI_EMBEDDING_MODEL,
                "input": batch,
            }
            if settings.OPENAI_EMBEDDING_DIMENSIONS is not None:
                payload["dimensions"] = settings.OPENAI_EMBEDDING_DIMENSIONS
            response = client.post("/embeddings", json=payload)
            if response.status_code != cs.HTTP_OK:
                raise RuntimeError(
                    f"OpenAI-compatible embedding request failed with status {response.status_code}: {response.text[:500]}"
                )
            embeddings.extend(_parse_embedding_rows(response, len(batch)))
    return embeddings


def _parse_embedding_rows(response: httpx.Response, expected: int) -> list[list[float]]:
    try:
        rows = response.json()["data"]
    except (json.JSONDecodeError, KeyError, TypeError) as e:
        raise RuntimeError(
            ex.OPENAI_EMBEDDING_MALFORMED_RESPONSE.format(error=e)
        ) from e
    if not isinstance(rows, list):
        raise RuntimeError(
            ex.OPENAI_EMBEDDING_MALFORMED_RESPONSE.format(error="'data' is not a list")
        )
    if len(rows) != expected:
        raise RuntimeError(
            f"OpenAI-compatible embedding response returned {len(rows)} embeddings for {expected} inputs"
        )
    # Place each row at its declared index instead of sorting: a buggy
    # server emitting duplicate or out-of-range indices must fail loudly
    # rather than pair snippets with the wrong vectors.
    placed: list[list[float] | None] = [None] * expected
    for row in rows:
        try:
            index, embedding = row["index"], row["embedding"]
        except (KeyError, TypeError) as e:
            raise RuntimeError(
                ex.OPENAI_EMBEDDING_MALFORMED_RESPONSE.format(error=e)
            ) from e
        if (
            not isinstance(index, int)
            or not 0 <= index < expected
            or placed[index] is not None
        ):
            raise RuntimeError(
                f"OpenAI-compatible embedding response has an invalid or duplicate index: {index}"
            )
        placed[index] = embedding
    return [row for row in placed if row is not None]


def _batches_by_width(
    tokens: list[list[int]], max_length: int, batch_size: int
) -> Iterator[tuple[int, list[int]]]:
    """The rows of `tokens` to run together, and the width to pad them to.

    The model's work grows with the square of a batch's width, padding
    included, and half of all functions fill less than a third of the limit.
    """
    step = cs.EMBEDDING_WIDTH_STEP
    by_width: dict[int, list[int]] = {}
    for row, ids in enumerate(tokens):
        width = min(-(-len(ids) // step) * step, max_length)
        by_width.setdefault(width, []).append(row)
    for width, rows in sorted(by_width.items()):
        for start in range(0, len(rows), batch_size):
            yield width, rows[start : start + batch_size]


if has_torch() and has_transformers():
    _LAZY_IMPORT_LOCK = threading.Lock()

    def _import_torch() -> ModuleType:
        import torch as torch_mod

        return torch_mod

    def _import_numpy() -> ModuleType:
        import numpy as np_mod

        return np_mod

    def _import_unixcoder() -> type[UniXcoder]:
        from .unixcoder import UniXcoder as unixcoder_cls

        return unixcoder_cls

    _LAZY_LOADERS: dict[str, Callable[[], ModuleType | type[UniXcoder]]] = {
        "torch": _import_torch,
        "np": _import_numpy,
        "UniXcoder": _import_unixcoder,
    }

    def _ensure_lazy(name: str) -> None:
        # Defer importing torch, numpy, and UniXcoder independently until
        # actually needed: avoids ~700 MB RSS overhead for OpenAI-only callers
        # and non-ML test workers, and keeps device checks (_select_device)
        # from importing transformers / torch._dynamo while callers patch
        # torch.backends.mps.is_available.
        module_globals = globals()
        if name in module_globals:
            return
        with _LAZY_IMPORT_LOCK:
            if name not in module_globals:
                module_globals[name] = _LAZY_LOADERS[name]()

    def __getattr__(name: str) -> ModuleType | type[UniXcoder]:
        if name in _LAZY_LOADERS:
            _ensure_lazy(name)
            return globals()[name]
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    def _device_available(device: cs.EmbeddingDevice) -> bool:
        _ensure_lazy("torch")
        match device:
            case cs.EmbeddingDevice.CUDA:
                return torch.cuda.is_available()
            case cs.EmbeddingDevice.MPS:
                return torch.backends.mps.is_available()
            case _:
                return True

    def _select_device(*, warn: bool = True) -> cs.EmbeddingDevice:
        _ensure_lazy("torch")
        if (override := settings.EMBEDDING_DEVICE) is not None:
            if _device_available(override):
                return override
            if warn:
                logger.warning(
                    f"Requested embedding device '{override}' is unavailable, falling back to automatic selection"
                )
        if torch.cuda.is_available():
            return cs.EmbeddingDevice.CUDA
        if torch.backends.mps.is_available():
            return cs.EmbeddingDevice.MPS
        return cs.EmbeddingDevice.CPU

    _batches_since_cache_drop = 0

    def _sync_after_batch(device: torch.device | str) -> None:
        _ensure_lazy("torch")
        # MPS wedges inside Metal's waitUntilCompleted when command buffers
        # accumulate across thousands of batches (issue #689); draining the
        # stream after every batch keeps each command buffer short-lived,
        # and a periodic (not per-batch: ~21% throughput cost) cache drop
        # bounds Metal allocator growth over monorepo-scale runs.
        if torch.device(device).type != cs.EmbeddingDevice.MPS:
            return
        torch.mps.synchronize()
        global _batches_since_cache_drop
        _batches_since_cache_drop += 1
        if _batches_since_cache_drop >= cs.EMBEDDING_MPS_CACHE_DROP_INTERVAL:
            torch.mps.empty_cache()
            _batches_since_cache_drop = 0

    @lru_cache(maxsize=1)
    def get_model() -> UniXcoder:
        _ensure_lazy("torch")
        _ensure_lazy("UniXcoder")
        model = UniXcoder(cs.UNIXCODER_MODEL)
        model.eval()
        device = _select_device()
        if device != cs.EmbeddingDevice.CPU:
            model = model.to(device)
        if device == cs.EmbeddingDevice.MPS:
            # The weight upload is the first copy on the MPS stream, before
            # any batch and so before `_sync_after_batch` ever runs. Draining
            # it here keeps a copy that parks on the stream from surfacing
            # later inside the first batch's transfers, and pins a wedge at
            # load to this one point ahead of any store write (issue #2218).
            torch.mps.synchronize()
        return model

    def _unixcoder_embed_code(code: str, max_length: int | None) -> list[float]:
        _ensure_lazy("torch")
        if max_length is None:
            max_length = settings.EMBEDDING_MAX_LENGTH
        model = get_model()
        device = next(model.parameters()).device
        tokens = model.tokenize([code], max_length=max_length)
        tokens_tensor = torch.tensor(tokens).to(device)
        with torch.no_grad():
            _, sentence_embeddings = model(tokens_tensor)
            embedding: NDArray[np.float32] = sentence_embeddings.cpu().numpy()
        _sync_after_batch(device)
        result: list[float] = embedding[0].tolist()
        return result

    def _unixcoder_embed_batch(
        snippets: list[str], max_length: int | None, batch_size: int
    ) -> list[list[float]]:
        _ensure_lazy("torch")
        if max_length is None:
            max_length = settings.EMBEDDING_MAX_LENGTH
        model = get_model()
        device = next(model.parameters()).device

        pad_id = model.config.pad_token_id
        tokens = model.tokenize(snippets, max_length=max_length)

        embeddings: list[list[float]] = [[] for _ in snippets]
        for width, rows in _batches_by_width(tokens, max_length, batch_size):
            padded = [tokens[i] + [pad_id] * (width - len(tokens[i])) for i in rows]
            tokens_tensor = torch.tensor(padded).to(device)
            with torch.no_grad():
                _, sentence_embeddings = model(tokens_tensor)
                batch_np: NDArray[np.float32] = sentence_embeddings.cpu().numpy()
            _sync_after_batch(device)
            vectors: list[list[float]] = batch_np.tolist()
            for i, vector in zip(rows, vectors, strict=True):
                embeddings[i] = vector
        return embeddings

else:

    def _unixcoder_embed_code(code: str, max_length: int | None) -> list[float]:
        raise RuntimeError(ex.SEMANTIC_EXTRA)

    def _unixcoder_embed_batch(
        snippets: list[str], max_length: int | None, batch_size: int
    ) -> list[list[float]]:
        raise RuntimeError(ex.SEMANTIC_EXTRA)


def _embeddings_on_cpu() -> bool:
    return (
        settings.EMBEDDING_PROVIDER == cs.EmbeddingProvider.UNIXCODER
        and has_torch()
        and has_transformers()
        and _select_device(warn=False) == cs.EmbeddingDevice.CPU
    )


def embed_code(code: str, max_length: int | None = None) -> list[float]:
    cache = get_embedding_cache()
    if (cached := cache.get(code)) is not None:
        return cached
    try:
        if settings.EMBEDDING_PROVIDER == cs.EmbeddingProvider.OPENAI:
            result = _openai_embed_batch([code])[0]
        else:
            result = _unixcoder_embed_code(code, max_length)
    except Exception:
        logger.exception(
            "Failed to generate embedding for code snippet of length {length}",
            length=len(code),
        )
        raise
    cache.put(code, result)
    return result


def embed_code_batch(
    snippets: list[str],
    max_length: int | None = None,
    batch_size: int = cs.EMBEDDING_DEFAULT_BATCH_SIZE,
) -> list[list[float]]:
    if not snippets:
        return []

    cache = get_embedding_cache()
    cached_results = cache.get_many(snippets)

    if len(cached_results) == len(snippets):
        logger.debug("Embedding cache hit for {count} snippets", count=len(snippets))
        return [cached_results[i] for i in range(len(snippets))]

    uncached_indices = [i for i in range(len(snippets)) if i not in cached_results]
    uncached_snippets = [snippets[i] for i in uncached_indices]

    if settings.EMBEDDING_PROVIDER == cs.EmbeddingProvider.OPENAI:
        all_new_embeddings = _openai_embed_batch(uncached_snippets)
    else:
        all_new_embeddings = _unixcoder_embed_batch(
            uncached_snippets, max_length, batch_size
        )

    cache.put_many(uncached_snippets, all_new_embeddings)

    results: list[list[float]] = [[] for _ in snippets]
    for i, emb in cached_results.items():
        results[i] = emb
    for idx, orig_i in enumerate(uncached_indices):
        results[orig_i] = all_new_embeddings[idx]

    return results
