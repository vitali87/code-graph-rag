"""An embedded Qdrant folder is data: opening one runs nothing it holds."""

from __future__ import annotations

import pickle
import sqlite3
from collections.abc import Iterator
from pathlib import Path

import pytest

import codebase_rag.vector_store as vs
from codebase_rag.constants import VectorStoreBackend
from codebase_rag.utils.dependencies import has_qdrant_client

pytestmark = pytest.mark.skipif(
    not has_qdrant_client(), reason="qdrant-client not installed"
)
_DIM = 4


class _Writes:
    """Pickles to a call that writes `path`."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def __reduce__(self) -> tuple[object, tuple[str, str]]:
        return Path.write_text, (self.path, "ran")


@pytest.fixture
def folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    vs.close_vector_store_client()
    path = tmp_path / "vectors"
    for name, value in {
        "VECTOR_STORE_BACKEND": VectorStoreBackend.QDRANT,
        "QDRANT_URL": None,
        "QDRANT_DB_PATH": str(path),
        "QDRANT_VECTOR_DIM": _DIM,
    }.items():
        monkeypatch.setattr(vs.settings, name, value)
    monkeypatch.setattr(vs, "_bundled_qdrant_url", lambda: None)
    yield path
    vs.close_vector_store_client()


def _store_a_point(point_id: int) -> None:
    from qdrant_client import models

    vs.get_qdrant_client().upsert(
        vs.settings.QDRANT_COLLECTION_NAME,
        [
            models.PointStruct(
                id=point_id,
                vector=[0.1] * _DIM,
                payload={"qualified_name": "a.b", "lines": [1, 2], "doc": None},
            )
        ],
    )
    vs.close_vector_store_client()


def _replace_points(folder: Path, value: bytes) -> None:
    databases = list(folder.rglob("*.sqlite"))
    assert databases
    for database in databases:
        with sqlite3.connect(database) as connection:
            changed = connection.execute("UPDATE points SET point = ?", (value,))
            assert changed.rowcount == 1
        connection.close()


def test_points_a_client_stored_are_read_back(folder: Path) -> None:
    _store_a_point(7)

    [record] = vs.get_qdrant_client().retrieve(
        vs.settings.QDRANT_COLLECTION_NAME, [7], with_vectors=True
    )

    assert record.payload == {"qualified_name": "a.b", "lines": [1, 2], "doc": None}
    assert len(record.vector) == _DIM


def test_a_folder_that_names_a_call_is_refused_and_runs_nothing(
    folder: Path, tmp_path: Path
) -> None:
    _store_a_point(7)
    marker = tmp_path / "marker"
    _replace_points(folder, pickle.dumps(_Writes(marker)))

    with pytest.raises(pickle.UnpicklingError, match="is no Qdrant point"):
        vs.get_qdrant_client()

    assert not marker.exists()


@pytest.mark.parametrize(
    "name", ["PointStruct.model_validate", "BaseModel", "Any", "no_such_model"]
)
def test_only_the_clients_own_models_are_built(folder: Path, name: str) -> None:
    # A dotted name walks from a class to what its attributes reach, and the
    # module also holds what it imported.
    _store_a_point(7)
    module = "qdrant_client.http.models.models"
    named = pickle.PROTO + b"\x04"
    for text in (module, name):
        named += pickle.SHORT_BINUNICODE + bytes([len(text)]) + text.encode()
    _replace_points(folder, named + pickle.STACK_GLOBAL + pickle.STOP)

    with pytest.raises(pickle.UnpicklingError, match="is no Qdrant point"):
        vs.get_qdrant_client()
