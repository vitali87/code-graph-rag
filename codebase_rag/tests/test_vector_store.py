from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Generator
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import MagicMock, patch

import pytest

from codebase_rag import constants as cs
from codebase_rag.constants import VectorStoreBackend
from codebase_rag.types_defs import EmbeddingSymbol
from codebase_rag.utils.dependencies import (
    has_pymilvus,
    has_qdrant_client,
    has_torch,
)

if TYPE_CHECKING:
    from qdrant_client import QdrantClient


def _fn(qualified_name: str) -> EmbeddingSymbol:
    return EmbeddingSymbol(cs.NodeLabel.FUNCTION, qualified_name)


@pytest.fixture(autouse=True)
def use_qdrant_backend() -> Generator[None, None, None]:
    import codebase_rag.vector_store as vs

    with patch.object(vs.settings, "VECTOR_STORE_BACKEND", VectorStoreBackend.QDRANT):
        yield


@pytest.fixture
def mock_qdrant_client() -> MagicMock:
    mock_client = MagicMock()
    mock_client.collection_exists.return_value = True
    return mock_client


@pytest.fixture
def reset_global_client() -> Generator[None, None, None]:
    import codebase_rag.vector_store as vs

    vs.close_vector_store_client()

    yield

    vs.close_vector_store_client()


@pytest.fixture
def temp_qdrant_path() -> Generator[Path, None, None]:
    temp_dir = tempfile.mkdtemp(prefix="qdrant_test_")
    yield Path(temp_dir)
    shutil.rmtree(temp_dir, ignore_errors=True)


@pytest.fixture
def integration_client(
    temp_qdrant_path: Path, reset_global_client: None
) -> Generator[QdrantClient, None, None]:
    if not has_qdrant_client():
        pytest.skip("qdrant-client not installed")

    from qdrant_client import QdrantClient as QC
    from qdrant_client.models import Distance, VectorParams

    import codebase_rag.vector_store as vs

    client = QC(path=str(temp_qdrant_path))
    client.create_collection(
        collection_name="code_embeddings",
        vectors_config=VectorParams(size=768, distance=Distance.COSINE),
    )
    vs._CLIENT = client
    vs._CLIENT_BACKEND = VectorStoreBackend.QDRANT

    yield client

    vs.close_vector_store_client()


def test_get_qdrant_client_uses_url_when_set(reset_global_client: None) -> None:
    import codebase_rag.vector_store as vs

    with patch.object(vs.settings, "QDRANT_URL", "http://localhost:6333"):
        with patch("codebase_rag.vector_store.QdrantClient") as mock_client_cls:
            instance = MagicMock()
            instance.collection_exists.return_value = True
            mock_client_cls.return_value = instance
            vs.get_qdrant_client()

    mock_client_cls.assert_called_once_with(url="http://localhost:6333", api_key=None)


def test_get_qdrant_client_passes_api_key_to_server(
    reset_global_client: None,
) -> None:
    import codebase_rag.vector_store as vs

    with (
        patch.object(vs.settings, "QDRANT_URL", "https://qdrant.example:6333"),
        patch.object(vs.settings, "QDRANT_API_KEY", "secret-key"),
        patch("codebase_rag.vector_store.QdrantClient") as mock_client_cls,
    ):
        mock_client_cls.return_value.collection_exists.return_value = True
        vs.get_qdrant_client()

    mock_client_cls.assert_called_once_with(
        url="https://qdrant.example:6333", api_key="secret-key"
    )


def test_get_qdrant_client_refuses_api_key_over_http(
    reset_global_client: None,
) -> None:
    import codebase_rag.vector_store as vs

    with (
        patch.object(vs.settings, "QDRANT_URL", "http://qdrant.example:6333"),
        patch.object(vs.settings, "QDRANT_API_KEY", "secret-key"),
        patch.object(vs.settings, "QDRANT_ALLOW_INSECURE_API_KEY", False),
        patch("codebase_rag.vector_store.QdrantClient") as mock_client_cls,
    ):
        with pytest.raises(ValueError, match="QDRANT_ALLOW_INSECURE_API_KEY"):
            vs.get_qdrant_client()

    mock_client_cls.assert_not_called()


def test_get_qdrant_client_uses_path_when_url_unset(
    reset_global_client: None,
) -> None:
    import codebase_rag.vector_store as vs

    with patch.object(vs.settings, "QDRANT_URL", None):
        with patch.object(vs.settings, "QDRANT_DB_PATH", "/tmp/qd"):
            with patch("codebase_rag.vector_store.QdrantClient") as mock_client_cls:
                instance = MagicMock()
                instance.collection_exists.return_value = True
                mock_client_cls.return_value = instance
                vs.get_qdrant_client()

    mock_client_cls.assert_called_once_with(path="/tmp/qd")


def _open_local_qdrant_with_existing_collection(path: Path, size: int) -> None:
    from qdrant_client import QdrantClient as QC
    from qdrant_client.models import Distance, VectorParams

    client = QC(path=str(path))
    client.create_collection(
        collection_name="code_embeddings",
        vectors_config=VectorParams(size=size, distance=Distance.COSINE),
    )
    # Embedded Qdrant allows one process-level handle per folder, so release
    # it before get_qdrant_client opens the same path.
    client.close()


@pytest.mark.skipif(not has_qdrant_client(), reason="qdrant-client not installed")
def test_get_qdrant_client_rejects_existing_collection_with_other_dim(
    temp_qdrant_path: Path, reset_global_client: None
) -> None:
    import codebase_rag.vector_store as vs

    _open_local_qdrant_with_existing_collection(temp_qdrant_path, size=1536)

    with patch.object(vs.settings, "QDRANT_URL", None):
        with patch.object(vs.settings, "QDRANT_DB_PATH", str(temp_qdrant_path)):
            with patch.object(vs.settings, "QDRANT_VECTOR_DIM", 768):
                with pytest.raises(ValueError, match="dimension 1536, expected 768"):
                    vs.get_qdrant_client()

    # A rejected collection must not leave a half-initialised cached client
    # behind for the next caller to reuse without validation.
    assert vs._CLIENT is None


@pytest.mark.skipif(not has_qdrant_client(), reason="qdrant-client not installed")
def test_clear_all_embeddings_recreates_collection_with_other_dim(
    temp_qdrant_path: Path, reset_global_client: None
) -> None:
    import codebase_rag.vector_store as vs

    _open_local_qdrant_with_existing_collection(temp_qdrant_path, size=1536)

    with patch.object(vs.settings, "QDRANT_URL", None):
        with patch.object(vs.settings, "QDRANT_DB_PATH", str(temp_qdrant_path)):
            with patch.object(vs.settings, "QDRANT_VECTOR_DIM", 768):
                vs.QdrantVectorStore().clear_all_embeddings()
                client = vs.get_qdrant_client()
                info = client.get_collection(collection_name="code_embeddings")

    assert info.config.params.vectors.size == 768


@pytest.mark.skipif(not has_qdrant_client(), reason="qdrant-client not installed")
def test_search_embeddings_filters_null_payloads(
    mock_qdrant_client: MagicMock, reset_global_client: None
) -> None:
    from codebase_rag.vector_store import search_embeddings

    mock_point1 = MagicMock()
    mock_point1.payload = {"node_id": 1}
    mock_point1.score = 0.95

    mock_point2 = MagicMock()
    mock_point2.payload = None
    mock_point2.score = 0.85

    mock_result = MagicMock()
    mock_result.points = [mock_point1, mock_point2]
    mock_qdrant_client.query_points.return_value = mock_result

    with patch(
        "codebase_rag.vector_store.get_qdrant_client",
        return_value=mock_qdrant_client,
    ):
        results = search_embeddings([0.2] * 768)

    assert results == [(1, 0.95)]


@pytest.mark.skipif(not has_qdrant_client(), reason="qdrant-client not installed")
def test_search_embeddings_handles_exception(
    mock_qdrant_client: MagicMock, reset_global_client: None
) -> None:
    from codebase_rag.vector_store import search_embeddings

    mock_qdrant_client.query_points.side_effect = Exception("Connection failed")

    with patch(
        "codebase_rag.vector_store.get_qdrant_client",
        return_value=mock_qdrant_client,
    ):
        results = search_embeddings([0.2] * 768)

    assert results == []


@pytest.mark.skipif(not has_qdrant_client(), reason="qdrant-client not installed")
def test_store_and_search_roundtrip(integration_client: QdrantClient) -> None:
    from codebase_rag.vector_store import search_embeddings, store_embedding

    embedding1 = [1.0] + [0.0] * 767
    embedding2 = [0.0, 1.0] + [0.0] * 766
    embedding3 = [0.9, 0.1] + [0.0] * 766

    store_embedding("project", 1, embedding1, _fn("project.module1.func1"))
    store_embedding("project", 2, embedding2, _fn("project.module2.func2"))
    store_embedding("project", 3, embedding3, _fn("project.module3.func3"))

    query = [0.95, 0.05] + [0.0] * 766
    results = search_embeddings(query, top_k=3)

    assert len(results) == 3
    node_ids = [r[0] for r in results]
    assert node_ids[0] in [1, 3]
    assert node_ids[1] in [1, 3]


@pytest.mark.skipif(not has_qdrant_client(), reason="qdrant-client not installed")
def test_upsert_updates_existing(integration_client: QdrantClient) -> None:
    from codebase_rag.vector_store import search_embeddings, store_embedding

    embedding_v1 = [1.0] + [0.0] * 767
    embedding_v2 = [0.0, 1.0] + [0.0] * 766

    # The same function, re-parsed under a new node id with a new body.
    store_embedding("project", 1, embedding_v1, _fn("project.func"))
    store_embedding("project", 2, embedding_v2, _fn("project.func"))

    query = [0.0, 1.0] + [0.0] * 766
    results = search_embeddings(query, top_k=5)

    assert len(results) == 1
    assert results[0][0] == 2
    assert results[0][1] > 0.99


@pytest.mark.skipif(not has_pymilvus(), reason="pymilvus not installed")
def test_get_milvus_client_uses_uri_token_and_db(reset_global_client: None) -> None:
    import codebase_rag.vector_store as vs

    mock_client = MagicMock()
    mock_client.has_collection.return_value = True
    mock_client.describe_collection.return_value = {
        "fields": [
            {"name": "node_id"},
            {"name": "qualified_name"},
            {"name": "embedding", "params": {"dim": 768}},
        ]
    }

    with (
        patch.object(vs.settings, "MILVUS_URI", "http://localhost:19530"),
        patch.object(vs.settings, "MILVUS_TOKEN", "root:Milvus"),
        patch.object(vs.settings, "MILVUS_DB_NAME", "default"),
        patch(
            "codebase_rag.vector_store.MilvusClient", return_value=mock_client
        ) as mock_client_cls,
    ):
        client = vs.get_milvus_client()

    assert client is mock_client
    mock_client_cls.assert_called_once_with(
        uri="http://localhost:19530",
        token="root:Milvus",
        db_name="default",
    )


# A server's collections stay loaded, and Milvus grants loading separately from
# searching: a user who may only search must still get a client.
@pytest.mark.skipif(not has_pymilvus(), reason="pymilvus not installed")
@pytest.mark.parametrize("uri", ["http://localhost:19530", "unix:/run/milvus.sock"])
def test_get_milvus_client_leaves_loading_to_the_server(
    uri: str, reset_global_client: None
) -> None:
    import codebase_rag.vector_store as vs

    mock_client = MagicMock()
    mock_client.has_collection.return_value = True
    mock_client.load_collection.side_effect = PermissionError("no Load privilege")
    with (
        patch.object(vs.settings, "MILVUS_URI", uri),
        patch.object(vs, "_validate_milvus_collection"),
        patch("codebase_rag.vector_store.MilvusClient", return_value=mock_client),
    ):
        client = vs.get_milvus_client()

    assert client is mock_client
    mock_client.load_collection.assert_not_called()


def _has_milvus_lite() -> bool:
    # A LOCAL Milvus uri needs the embedded milvus-lite server, which ships no
    # Windows wheels: pymilvus alone raises ConnectionConfigException there
    # (Windows CI).
    import importlib.util

    return importlib.util.find_spec("milvus_lite") is not None


@pytest.mark.skipif(not has_pymilvus(), reason="pymilvus not installed")
@pytest.mark.skipif(not _has_milvus_lite(), reason="milvus-lite not installed")
def test_milvus_store_search_verify_delete_roundtrip(
    tmp_path: Path, reset_global_client: None
) -> None:
    import codebase_rag.vector_store as vs

    collection_name = "code_embeddings_test"
    with (
        patch.object(vs.settings, "VECTOR_STORE_BACKEND", VectorStoreBackend.MILVUS),
        patch.object(vs.settings, "MILVUS_URI", str(tmp_path / "milvus.db")),
        patch.object(vs.settings, "MILVUS_COLLECTION_NAME", collection_name),
        patch.object(vs.settings, "MILVUS_VECTOR_DIM", 4),
    ):
        symbols = {
            101: _fn("pkg.auth.login"),
            102: _fn("pkg.billing.charge"),
            103: _fn("pkg.auth.refresh"),
            999: _fn("pkg.gone"),
        }
        stored = vs.store_embedding_batch(
            "pkg",
            [
                (101, [1.0, 0.0, 0.0, 0.0], symbols[101]),
                (102, [0.0, 1.0, 0.0, 0.0], symbols[102]),
                (103, [0.9, 0.1, 0.0, 0.0], symbols[103]),
            ],
        )
        vs.close_vector_store_client()
        results = vs.search_embeddings([0.95, 0.05, 0.0, 0.0], top_k=2)
        found_ids = vs.verify_stored_ids(
            "pkg", {n: symbols[n] for n in (101, 102, 999)}
        )
        vs.delete_project_embeddings("pkg", [101, 102])
        remaining_ids = vs.verify_stored_ids(
            "pkg", {n: symbols[n] for n in (101, 102, 103)}
        )

    assert stored == 3
    assert [node_id for node_id, _score in results] == [101, 103]
    assert found_ids == {101, 102}
    assert remaining_ids == {103}


@pytest.mark.skipif(not has_pymilvus(), reason="pymilvus not installed")
@pytest.mark.skipif(not _has_milvus_lite(), reason="milvus-lite not installed")
def test_milvus_clean_rebuilds_a_collection_of_the_wrong_size(
    tmp_path: Path, reset_global_client: None
) -> None:
    import codebase_rag.vector_store as vs

    # A collection left by an embedder with a different output size must be
    # repairable with --clean; validating before the drop made that fail.
    with (
        patch.object(vs.settings, "VECTOR_STORE_BACKEND", VectorStoreBackend.MILVUS),
        patch.object(vs.settings, "MILVUS_URI", str(tmp_path / "milvus.db")),
        patch.object(vs.settings, "MILVUS_COLLECTION_NAME", "code_embeddings_test"),
    ):
        # Left empty on purpose: milvus-lite indexes stored rows on a background
        # thread when it reopens the file, and dropping the collection while
        # that runs aborts the process on macOS.
        with patch.object(vs.settings, "MILVUS_VECTOR_DIM", 8):
            vs.get_milvus_client()
            vs.close_vector_store_client()
        with patch.object(vs.settings, "MILVUS_VECTOR_DIM", 4):
            with pytest.raises(ValueError, match="dimension 8"):
                vs.get_milvus_client()
            # The client that failed validation is not cached, so the check
            # runs again rather than being skipped.
            with pytest.raises(ValueError, match="dimension 8"):
                vs.get_milvus_client()
            vs.MilvusVectorStore().clear_all_embeddings()
            stored = vs.store_embedding_batch(
                "pkg", [(2, [1.0, 0.0, 0.0, 0.0], _fn("pkg.b"))]
            )
            found = vs.verify_stored_ids("pkg", {1: _fn("pkg.a"), 2: _fn("pkg.b")})

    assert stored == 1
    assert found == {2}


def _env_example_milvus_lite() -> dict[str, str]:
    # The Milvus Lite lines `.env.example` shows, uncommented as a user would.
    example = Path(__file__).resolve().parents[2] / ".env.example"
    values: dict[str, str] = {}
    for line in example.read_text(encoding=cs.ENCODING_UTF8).splitlines():
        name, _, value = line.removeprefix("# ").partition("=")
        if name == "CGR_VECTOR_STORE_BACKEND" and value == VectorStoreBackend.MILVUS:
            values[name] = value
        elif name == "MILVUS_URI" and value.endswith(".db"):
            values[name] = value
    assert set(values) == {"CGR_VECTOR_STORE_BACKEND", "MILVUS_URI"}
    return values


def _run_with_milvus_settings(
    tmp_path: Path, source: str, values: dict[str, str], script: str
) -> str:
    """The last line `script` prints, run where `values` come from `source`.

    A fresh process, because pymilvus reads MILVUS_URI once, when imported,
    and cgr merges `.env` into the environment when its config is imported.
    """
    # The developer's own Milvus settings and backend, exported or merged in
    # from the checkout's .env, must not reach the child.
    env = {
        name: value
        for name, value in os.environ.items()
        if not name.upper().startswith("MILVUS_")
        and name.upper()
        not in {"CGR_VECTOR_STORE_BACKEND", cs.ENV_PYTHON_DOTENV_DISABLED}
    }
    env[cs.ENV_CGR_HOME] = str(tmp_path / "cgr-home")
    if source == "dotenv":
        lines = "".join(f"{name}={value}\n" for name, value in values.items())
        (tmp_path / ".env").write_text(lines, encoding=cs.ENCODING_UTF8)
    else:
        env.update(values)
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        encoding=cs.ENCODING_UTF8,
        check=False,
        timeout=180,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout.strip().splitlines()[-1]


_MILVUS_LITE_ROUNDTRIP = """
import json, os
from codebase_rag import constants as cs, vector_store as vs
from codebase_rag.types_defs import EmbeddingSymbol

vector = [1.0] + [0.0] * (vs.settings.MILVUS_VECTOR_DIM - 1)
symbol = EmbeddingSymbol(cs.NodeLabel.FUNCTION, "pkg.auth.login")
stored = vs.store_embedding_batch("pkg", [(101, vector, symbol)])
hits = vs.search_embeddings(vector, top_k=1)
print(json.dumps([
    vs.settings.VECTOR_STORE_BACKEND,
    stored,
    [node_id for node_id, _score in hits],
    os.environ.get("MILVUS_URI"),
]))
"""


# Issue #3813: pymilvus reads MILVUS_URI when imported and takes only a
# server address there, so the Milvus Lite file `.env.example` shows made
# importing cgr's vector store raise, from `.env` or from the shell alike.
@pytest.mark.skipif(not has_pymilvus(), reason="pymilvus not installed")
@pytest.mark.skipif(not _has_milvus_lite(), reason="milvus-lite not installed")
@pytest.mark.parametrize("source", ["dotenv", "environment"])
def test_a_milvus_lite_file_in_milvus_uri_indexes_and_searches(
    tmp_path: Path, source: str
) -> None:
    values = _env_example_milvus_lite()

    line = _run_with_milvus_settings(tmp_path, source, values, _MILVUS_LITE_ROUNDTRIP)

    # Still in the environment afterwards, for the processes cgr starts.
    assert json.loads(line) == ["milvus", 1, [101], values["MILVUS_URI"]]
    assert (tmp_path / values["MILVUS_URI"]).exists()


_MILVUS_LITE_STORE = """
from codebase_rag import constants as cs, vector_store as vs
from codebase_rag.types_defs import EmbeddingSymbol

vector = [1.0] + [0.0] * (vs.settings.MILVUS_VECTOR_DIM - 1)
symbol = EmbeddingSymbol(cs.NodeLabel.FUNCTION, "pkg.auth.login")
print(vs.store_embedding_batch("pkg", [(101, vector, symbol)]))
"""

_MILVUS_LITE_FIND = """
import json
from codebase_rag import constants as cs, vector_store as vs
from codebase_rag.types_defs import EmbeddingSymbol

vector = [1.0] + [0.0] * (vs.settings.MILVUS_VECTOR_DIM - 1)
symbol = EmbeddingSymbol(cs.NodeLabel.FUNCTION, "pkg.auth.login")
hits = [node_id for node_id, _score in vs.search_embeddings(vector, top_k=1)]
print(json.dumps([hits, sorted(vs.verify_stored_ids("pkg", {101: symbol}))]))
"""


# Milvus Lite reopens a file with its collections released: every search from
# a later process than the one that indexed came back empty, and the check of
# stored ids raised.
@pytest.mark.skipif(not has_pymilvus(), reason="pymilvus not installed")
@pytest.mark.skipif(not _has_milvus_lite(), reason="milvus-lite not installed")
def test_a_later_process_finds_what_a_milvus_lite_file_holds(tmp_path: Path) -> None:
    values = _env_example_milvus_lite()

    stored = _run_with_milvus_settings(
        tmp_path, "environment", values, _MILVUS_LITE_STORE
    )
    found = _run_with_milvus_settings(
        tmp_path, "environment", values, _MILVUS_LITE_FIND
    )

    assert stored == "1"
    assert json.loads(found) == [[101], [101]]


# faiss, which Milvus Lite imports, and torch each bring an OpenMP library of
# their own on macOS, and the process died as soon as both were used: on
# torch's first parallel work after the file was opened, and on the index
# faiss builds of a flushed file after torch had worked. The child exits
# non-zero then, which `_run_with_milvus_settings` reports.
_MILVUS_LITE_BESIDE_TORCH = """
from codebase_rag import constants as cs, vector_store as vs
from codebase_rag.types_defs import EmbeddingSymbol

def work():
    # Not at the top: importing torch before faiss hides the first crash.
    import torch
    return int(torch.ones((1024, 1024), dtype=torch.uint8).tril().sum())

if {torch_first}:
    work()
dim = vs.settings.MILVUS_VECTOR_DIM
vectors = [[float(i == j) for j in range(dim)] for i in range(300)]
points = [
    (i, vector, EmbeddingSymbol(cs.NodeLabel.FUNCTION, f"pkg.f{{i}}"))
    for i, vector in enumerate(vectors)
]
for _ in range(2):
    # Closing flushes the rows to a file, and opening indexes that file.
    vs.store_embedding_batch("pkg", points)
    vs.close_vector_store_client()
hits = vs.search_embeddings(vectors[7], top_k=1)
print(work(), hits[0][0])
"""


@pytest.mark.skipif(not has_torch(), reason="torch not installed")
@pytest.mark.skipif(not has_pymilvus(), reason="pymilvus not installed")
@pytest.mark.skipif(not _has_milvus_lite(), reason="milvus-lite not installed")
@pytest.mark.parametrize("torch_first", [False, True])
def test_a_milvus_lite_file_and_torch_work_in_one_process(
    tmp_path: Path, torch_first: bool
) -> None:
    script = _MILVUS_LITE_BESIDE_TORCH.format(torch_first=torch_first)

    line = _run_with_milvus_settings(
        tmp_path, "environment", _env_example_milvus_lite(), script
    )

    assert line == "524800 7"


# Stand-ins for both packages, so that this process never loads the real faiss
# and the install at hand does not matter.
def test_milvus_lite_is_imported_as_if_faiss_were_not_installed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import codebase_rag.vector_store as vs

    (tmp_path / "faiss.py").write_text("", encoding=cs.ENCODING_UTF8)
    (tmp_path / "milvus_lite.py").write_text(
        "try:\n    import faiss\n    HAS_FAISS = True\n"
        "except ImportError:\n    HAS_FAISS = False\n",
        encoding=cs.ENCODING_UTF8,
    )
    monkeypatch.syspath_prepend(tmp_path)
    monkeypatch.setattr(vs, "has_torch", lambda: True)
    monkeypatch.setattr(vs.settings, "MILVUS_URI", str(tmp_path / "milvus.db"))
    monkeypatch.setattr(
        vs.settings, "EMBEDDING_PROVIDER", cs.EmbeddingProvider.UNIXCODER
    )
    monkeypatch.setattr(
        vs, "sys", SimpleNamespace(platform=cs.PLATFORM_MACOS, modules=sys.modules)
    )
    with patch.dict(sys.modules):
        for name in [*sys.modules]:
            if name.partition(".")[0] in {"faiss", "milvus_lite"}:
                del sys.modules[name]

        vs._import_milvus_lite_without_faiss_beside_torch()

        import faiss  # Free again for whoever else needs it.
        import milvus_lite

        assert milvus_lite.HAS_FAISS is False
        assert Path(faiss.__file__).parent == tmp_path


# `sys` as cgr's vector store sees it, so that the rest of the process keeps
# its real platform.
_MILVUS_LITE_ON_PLATFORM = """
import json, sys, types
from codebase_rag import constants as cs, vector_store as vs
from codebase_rag.types_defs import EmbeddingSymbol

vs.sys = types.SimpleNamespace(platform="{platform}", modules=sys.modules)
vs.has_torch = lambda: {torch}
vector = [1.0] + [0.0] * (vs.settings.MILVUS_VECTOR_DIM - 1)
symbol = EmbeddingSymbol(cs.NodeLabel.FUNCTION, "pkg.auth.login")
vs.store_embedding_batch("pkg", [(101, vector, symbol)])
hits = [node_id for node_id, _score in vs.search_embeddings(vector, top_k=1)]
print(json.dumps([hits, "faiss" in sys.modules]))
"""


@pytest.mark.skipif(not has_pymilvus(), reason="pymilvus not installed")
@pytest.mark.skipif(not _has_milvus_lite(), reason="milvus-lite not installed")
@pytest.mark.parametrize(
    ("platform", "torch", "provider", "faiss_loaded"),
    [
        (cs.PLATFORM_MACOS, True, cs.EmbeddingProvider.UNIXCODER, False),
        # Nothing brings torch's OpenMP library in, so faiss may stay.
        (cs.PLATFORM_MACOS, False, cs.EmbeddingProvider.UNIXCODER, True),
        (cs.PLATFORM_MACOS, True, cs.EmbeddingProvider.OPENAI, True),
        ("linux", True, cs.EmbeddingProvider.UNIXCODER, True),
    ],
)
def test_milvus_lite_goes_without_faiss_only_beside_torch_on_macos(
    tmp_path: Path,
    platform: str,
    torch: bool,
    provider: cs.EmbeddingProvider,
    faiss_loaded: bool,
) -> None:
    values = _env_example_milvus_lite() | {"CGR_EMBEDDING_PROVIDER": provider}
    script = _MILVUS_LITE_ON_PLATFORM.format(platform=platform, torch=torch)

    line = _run_with_milvus_settings(tmp_path, "environment", values, script)

    assert json.loads(line) == [[101], faiss_loaded]


# Emptied when unset too: the import loads a `.env` of its own, from the
# working directory or a folder above pymilvus's install, which could hold a
# Milvus Lite file cgr never reads.


def test_module_clear_all_embeddings_dispatches_to_backend() -> None:
    import codebase_rag.vector_store as vs

    store = MagicMock()
    with patch("codebase_rag.vector_store._get_vector_store", return_value=store):
        vs.clear_all_embeddings()

    store.clear_all_embeddings.assert_called_once_with()


# An embedding model whose output size differs from the collection's used to
# fail every batch with an opaque backend error that the batch wrapper
# swallowed, so a full index ran to the end and stored nothing.
@pytest.mark.parametrize(
    ("backend", "setting"),
    [
        (VectorStoreBackend.QDRANT, "QDRANT_VECTOR_DIM"),
        (VectorStoreBackend.MILVUS, "MILVUS_VECTOR_DIM"),
        (VectorStoreBackend.SQLITE, "SQLITE_VECTOR_DIM"),
    ],
)
def test_storing_vectors_of_the_wrong_size_names_the_setting_to_change(
    backend: VectorStoreBackend, setting: str
) -> None:
    import codebase_rag.vector_store as vs

    store = MagicMock()
    store.backend = backend
    batch = [(1, [0.1, 0.2, 0.3], _fn("pkg.a"))]
    with (
        patch.object(vs.settings, setting, 4),
        patch.object(vs, "_get_vector_store", return_value=store),
    ):
        with pytest.raises(ValueError, match=f"3-dimensional.*{setting}"):
            vs.store_embedding_batch("pkg", batch)

    store.store_embedding_batch.assert_not_called()
