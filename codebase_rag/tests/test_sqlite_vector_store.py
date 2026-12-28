"""The `sqlite` vector store: semantic search with no server (sqlite-vec).

These run against a real sqlite-vec file. The store must answer as the Qdrant
and Milvus stores do: the same ordering and score semantics, the same project
scoping, the same failure handling, and the same refusal of a store whose
vector size differs from the configured one.
"""

from __future__ import annotations

import os
import sqlite3
import threading
from collections.abc import Generator, Iterator, Sequence
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import pytest
from loguru import logger

from codebase_rag import constants as cs
from codebase_rag import vector_store as vs
from codebase_rag.config import AppConfig
from codebase_rag.constants import VectorStoreBackend
from codebase_rag.sqlite_vectors import (
    SqliteVectorRow,
    extensions_loadable,
)
from codebase_rag.types_defs import EmbeddingPoint, EmbeddingSymbol
from codebase_rag.utils.dependencies import has_sqlite_vec

pytestmark = [
    pytest.mark.skipif(not has_sqlite_vec(), reason="sqlite-vec not installed"),
    pytest.mark.skipif(
        not extensions_loadable(),
        reason="this Python's sqlite3 cannot load extensions",
    ),
]

_DIM = 4
_PROJECT = "pkg"


def _fn(qualified_name: str) -> EmbeddingSymbol:
    return EmbeddingSymbol(cs.NodeLabel.FUNCTION, qualified_name)


def _method(qualified_name: str) -> EmbeddingSymbol:
    return EmbeddingSymbol(cs.NodeLabel.METHOD, qualified_name)


@pytest.fixture
def store_path(tmp_path: Path) -> Path:
    return tmp_path / "store" / "vectors.sqlite"


@pytest.fixture(autouse=True)
def sqlite_backend(
    store_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Generator[None, None, None]:
    monkeypatch.setattr(vs.settings, "VECTOR_STORE_BACKEND", VectorStoreBackend.SQLITE)
    monkeypatch.setattr(vs.settings, "SQLITE_VECTOR_PATH", store_path)
    monkeypatch.setattr(vs.settings, "SQLITE_VECTOR_DIM", _DIM)
    vs.close_vector_store_client()
    yield
    vs.close_vector_store_client()


def _store(project: str, points: Sequence[EmbeddingPoint]) -> int:
    return vs.store_embedding_batch(project, points)


def _rows(path: Path) -> list[tuple[str, int, str]]:
    """Every stored point as (project, node id, qualified name).

    Read with a plain connection: the payload table needs no extension.
    """
    with closing(sqlite3.connect(path)) as conn:
        rows = conn.execute(
            "SELECT project, node_id, qualified_name FROM cgr_vector_points"
        ).fetchall()
    return sorted(rows)


class TestStoreAndSearch:
    def test_search_ranks_by_cosine_similarity_nearest_first(self) -> None:
        stored = _store(
            _PROJECT,
            [
                (101, [1.0, 0.0, 0.0, 0.0], _fn("pkg.auth.login")),
                (102, [0.0, 1.0, 0.0, 0.0], _fn("pkg.billing.charge")),
                (103, [0.9, 0.1, 0.0, 0.0], _fn("pkg.auth.refresh")),
            ],
        )

        results = vs.search_embeddings([0.95, 0.05, 0.0, 0.0], top_k=3)

        assert stored == 3
        assert [node_id for node_id, _ in results] == [101, 103, 102]
        scores = [score for _, score in results]
        assert scores == sorted(scores, reverse=True)

    def test_a_zero_vector_is_stored_but_takes_no_neighbours_place(self) -> None:
        # vec0 answers a NULL distance for a vector with no direction, and
        # ranks it ahead of every real neighbour.
        symbols = {1: _fn("pkg.m.empty"), 2: _fn("pkg.m.f")}
        _store(
            _PROJECT,
            [
                (1, [0.0, 0.0, 0.0, 0.0], symbols[1]),
                (2, [1.0, 0.0, 0.0, 0.0], symbols[2]),
            ],
        )

        results = vs.search_embeddings([1.0, 0.0, 0.0, 0.0], top_k=1)

        assert [node_id for node_id, _ in results] == [2]
        assert vs.verify_stored_ids(_PROJECT, symbols) == {1, 2}

    def test_storing_a_symbol_again_replaces_its_point(self, store_path: Path) -> None:
        # The same function, re-parsed under a new node id with a new body.
        _store(_PROJECT, [(1, [1.0, 0.0, 0.0, 0.0], _fn("pkg.func"))])
        _store(_PROJECT, [(2, [0.0, 1.0, 0.0, 0.0], _fn("pkg.func"))])

        results = vs.search_embeddings([0.0, 1.0, 0.0, 0.0], top_k=5)

        assert len(results) == 1
        assert results[0][0] == 2
        assert results[0][1] > 0.99
        assert _rows(store_path) == [(_PROJECT, 2, "pkg.func")]

    def test_a_function_and_a_method_sharing_a_name_keep_a_point_each(
        self, store_path: Path
    ) -> None:
        _store(
            _PROJECT,
            [
                (1, [1.0, 0.0, 0.0, 0.0], _fn("pkg.m.Clock.now")),
                (2, [0.9, 0.1, 0.0, 0.0], _method("pkg.m.Clock.now")),
            ],
        )

        hits = vs.search_embeddings([1.0, 0.0, 0.0, 0.0], top_k=5)

        assert {node_id for node_id, _ in hits} == {1, 2}
        assert len(_rows(store_path)) == 2

    def test_the_vectors_survive_reopening_the_file(self, store_path: Path) -> None:
        _store(
            _PROJECT,
            [
                (1, [1.0, 0.0, 0.0, 0.0], _fn("pkg.m.a")),
                (2, [0.0, 1.0, 0.0, 0.0], _fn("pkg.m.b")),
            ],
        )
        vs.close_vector_store_client()

        results = vs.search_embeddings([0.0, 1.0, 0.0, 0.0], top_k=1)
        found = vs.verify_stored_ids(_PROJECT, {1: _fn("pkg.m.a"), 2: _fn("pkg.m.b")})

        assert store_path.is_file()
        assert [node_id for node_id, _ in results] == [2]
        assert found == {1, 2}

    def test_concurrent_searches_share_the_one_connection(self) -> None:
        # The MCP server searches from worker threads against one cached
        # client.
        _store(
            _PROJECT,
            [(n, [1.0, float(n), 0.0, 0.0], _fn(f"pkg.m.f{n}")) for n in range(20)],
        )
        answers: list[list[tuple[int, float]]] = []
        errors: list[BaseException] = []

        def search() -> None:
            try:
                for _ in range(20):
                    answers.append(vs.search_embeddings([1.0, 0.0, 0.0, 0.0], top_k=3))
            except BaseException as e:
                errors.append(e)

        threads = [threading.Thread(target=search) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        assert errors == []
        assert len(answers) == 160
        assert all([node_id for node_id, _ in a] == [0, 1, 2] for a in answers)


class TestProjectScope:
    def test_a_project_search_keeps_only_that_projects_hits(self) -> None:
        _store(
            "user-service",
            [
                (1, [1.0, 0.0, 0.0, 0.0], _fn("user-service.handlers.get_user")),
                (3, [0.8, 0.2, 0.0, 0.0], _fn("user-service.models.User")),
            ],
        )
        _store(
            "order-service",
            [(2, [0.95, 0.05, 0.0, 0.0], _fn("order-service.orders.create"))],
        )
        # A name that only starts with the project's is another project.
        _store(
            "user-service2",
            [(4, [0.99, 0.01, 0.0, 0.0], _fn("user-service2.handlers.get"))],
        )

        results = vs.search_embeddings(
            [1.0, 0.0, 0.0, 0.0], top_k=2, project="user-service"
        )

        assert [node_id for node_id, _ in results] == [1, 3]

    def test_the_window_widens_until_the_projects_matches_are_found(self) -> None:
        # The first over-fetch window holds only other projects' neighbours.
        noise = [
            (n, [1.0, 0.001 * n, 0.0, 0.0], _fn(f"noise.mod.f{n}")) for n in range(100)
        ]
        _store("noise", noise)
        _store(
            "wanted",
            [
                (1000, [0.5, 0.0, 1.0, 0.0], _fn("wanted.m.a")),
                (1001, [0.0, 0.0, 1.0, 0.0], _fn("wanted.m.b")),
            ],
        )

        results = vs.search_embeddings([1.0, 0.0, 0.0, 0.0], top_k=2, project="wanted")

        assert [node_id for node_id, _ in results] == [1000, 1001]


class TestVerifyStoredIds:
    def test_finds_the_nodes_whose_points_are_stored(self) -> None:
        symbols = {101: _fn("pkg.a"), 102: _fn("pkg.b"), 999: _fn("pkg.gone")}
        _store(
            _PROJECT,
            [
                (101, [1.0, 0.0, 0.0, 0.0], symbols[101]),
                (102, [0.0, 1.0, 0.0, 0.0], symbols[102]),
            ],
        )

        assert vs.verify_stored_ids(_PROJECT, symbols) == {101, 102}


class TestDeleteProjectEmbeddings:
    def test_removes_every_point_of_the_project_and_nothing_else(
        self, store_path: Path
    ) -> None:
        _store(
            _PROJECT,
            [
                (1, [1.0, 0.0, 0.0, 0.0], _fn("pkg.m.a")),
                (2, [0.0, 1.0, 0.0, 0.0], _fn("pkg.m.b")),
            ],
        )
        _store("other", [(7, [1.0, 0.0, 0.0, 0.0], _fn("other.m.a"))])
        _store("pkg2", [(8, [1.0, 0.0, 0.0, 0.0], _fn("pkg2.m.a"))])
        # A nested project keeps its points: they are stored for it.
        _store("pkg.v2", [(30, [1.0, 0.0, 0.0, 0.0], _fn("pkg.v2.m.a"))])

        # The node ids the graph still holds: whatever they are, the
        # project's points go.
        deleted = vs.delete_project_embeddings(_PROJECT, [1, 30], ["pkg.v2"])

        assert deleted is True
        assert _rows(store_path) == [
            ("other", 7, "other.m.a"),
            ("pkg.v2", 30, "pkg.v2.m.a"),
            ("pkg2", 8, "pkg2.m.a"),
        ]
        assert {n for n, _ in vs.search_embeddings([1.0, 0.0, 0.0, 0.0], 10)} == {
            7,
            8,
            30,
        }


class TestDeleteStaleEmbeddings:
    def test_deletes_what_no_longer_matches_the_graph(self, store_path: Path) -> None:
        _store(
            _PROJECT,
            [
                (1, [1.0, 0.0, 0.0, 0.0], _fn("pkg.m.kept")),
                # Re-created under node 2 since; the point names the old node.
                (9, [0.0, 1.0, 0.0, 0.0], _fn("pkg.m.moved")),
                (3, [0.0, 0.0, 1.0, 0.0], _fn("pkg.m.gone")),
            ],
        )
        _store("other", [(7, [1.0, 0.0, 0.0, 0.0], _fn("other.m.gone"))])

        removed = vs.delete_stale_embeddings(
            _PROJECT, {1: _fn("pkg.m.kept"), 2: _fn("pkg.m.moved")}
        )

        assert removed == 2
        assert _rows(store_path) == [
            ("other", 7, "other.m.gone"),
            (_PROJECT, 1, "pkg.m.kept"),
        ]


class TestFailures:
    def test_a_batch_that_fails_partway_writes_none_of_its_points(
        self, store_path: Path
    ) -> None:
        # One transaction per batch: a point whose vector vec0 refuses must
        # not leave the points before it half-stored.
        rows = [
            SqliteVectorRow("p-1", 1, "pkg.a", [1.0, 0.0, 0.0, 0.0]),
            SqliteVectorRow("p-2", 2, "pkg.b", [1.0, 0.0, 0.0]),
        ]

        client = vs.get_sqlite_vector_client()

        with pytest.raises(sqlite3.OperationalError, match="Dimension mismatch"):
            client.upsert(_PROJECT, rows)

        assert _rows(store_path) == []

    def test_a_missing_sqlite_vec_leaves_semantic_search_off(self) -> None:
        with (
            patch.object(vs, "has_sqlite_vec", return_value=False),
            patch.object(vs, "logger") as logger,
        ):
            assert vs.search_embeddings([0.2] * _DIM) == []
            assert vs.store_embedding_batch(_PROJECT, []) == 0

        logger.warning.assert_called()


class TestDeletingWithoutTheClient:
    """An install without sqlite-vec can delete a project another install
    embedded into the same CGR_HOME. It cannot delete the vectors, so it must
    not say they are gone: `cgr prune` then reported success, and with the
    project out of the graph no later prune found them."""

    @pytest.fixture(params=["not installed", "not loadable"])
    def no_client(
        self, request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        installed = request.param == "not loadable"
        monkeypatch.setattr(vs, "has_sqlite_vec", lambda: installed)
        monkeypatch.setattr(vs, "sqlite_vec_loadable", lambda: False)

    @pytest.fixture
    def stored(self) -> None:
        _store(_PROJECT, [(1, [1.0, 0.0, 0.0, 0.0], _fn("pkg.a"))])
        vs.close_vector_store_client()

    @pytest.mark.usefixtures("stored", "no_client")
    def test_vectors_left_behind_are_reported(self, store_path: Path) -> None:
        assert vs.delete_project_embeddings(_PROJECT, [1]) is False
        assert _rows(store_path) == [(_PROJECT, 1, "pkg.a")]

    @pytest.mark.usefixtures("stored", "no_client")
    def test_a_project_with_no_vectors_is_clean(self) -> None:
        assert vs.delete_project_embeddings("other", [2]) is True

    @pytest.mark.usefixtures("no_client")
    def test_an_install_that_never_embedded_is_clean(self, store_path: Path) -> None:
        assert vs.delete_project_embeddings(_PROJECT, [1]) is True
        assert not store_path.exists()

    @pytest.mark.usefixtures("no_client")
    def test_a_file_without_a_collection_is_clean(self, store_path: Path) -> None:
        store_path.parent.mkdir(parents=True)
        with closing(sqlite3.connect(store_path)) as conn:
            conn.execute("CREATE TABLE cgr_vector_meta(name TEXT, value TEXT)")

        assert vs.delete_project_embeddings(_PROJECT, [1]) is True

    @pytest.mark.usefixtures("no_client")
    def test_an_unreadable_file_is_not_called_clean(self, store_path: Path) -> None:
        store_path.parent.mkdir(parents=True)
        store_path.write_bytes(b"not a database" * 100)

        assert vs.delete_project_embeddings(_PROJECT, [1]) is False

    @pytest.mark.usefixtures("no_client")
    def test_a_path_that_cannot_be_checked_does_not_raise(
        self, store_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Patched, as the suite may run as root, which no permission stops.
        # Python 3.14's Path.is_file answers False here instead of raising.
        real_stat = Path.stat

        def stat(path: Path, *, follow_symlinks: bool = True) -> os.stat_result:
            if path == store_path:
                raise PermissionError(13, "Permission denied", str(path))
            return real_stat(path, follow_symlinks=follow_symlinks)

        monkeypatch.setattr(Path, "stat", stat)
        monkeypatch.setattr(Path, "is_file", lambda path: False)

        assert vs.delete_project_embeddings(_PROJECT, [1]) is False

    @pytest.mark.parametrize(
        ("backend", "client"),
        [
            (VectorStoreBackend.QDRANT, "has_qdrant_client"),
            (VectorStoreBackend.MILVUS, "has_pymilvus"),
        ],
    )
    def test_a_selected_server_store_is_not_called_clean(
        self, backend: VectorStoreBackend, client: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(vs.settings, "VECTOR_STORE_BACKEND", backend)
        monkeypatch.setattr(vs, client, lambda: False)

        assert vs.delete_project_embeddings(_PROJECT, [1]) is False


class TestVectorSize:
    @staticmethod
    def _make_store_of_size(dim: int, monkeypatch: pytest.MonkeyPatch) -> None:
        with monkeypatch.context() as m:
            m.setattr(vs.settings, "SQLITE_VECTOR_DIM", dim)
            vs.get_sqlite_vector_client()
            vs.close_vector_store_client()

    def test_a_store_of_another_size_is_refused_by_name(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._make_store_of_size(8, monkeypatch)

        with pytest.raises(ValueError, match="dimension 8, expected 4"):
            vs.get_sqlite_vector_client()
        # The refused client is not cached, so the check runs again rather
        # than being skipped.
        assert vs._CLIENT is None
        with pytest.raises(ValueError, match="SQLITE_VECTOR_DIM"):
            vs.get_sqlite_vector_client()

    def test_clean_rebuilds_a_store_of_the_wrong_size(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        with monkeypatch.context() as m:
            m.setattr(vs.settings, "SQLITE_VECTOR_DIM", 8)
            _store(_PROJECT, [(1, [1.0] * 8, _fn("pkg.a"))])
            vs.close_vector_store_client()

        vs.clear_all_embeddings()
        stored = _store(_PROJECT, [(2, [1.0, 0.0, 0.0, 0.0], _fn("pkg.b"))])
        found = vs.verify_stored_ids(_PROJECT, {1: _fn("pkg.a"), 2: _fn("pkg.b")})

        assert stored == 1
        assert found == {2}
        assert vs.get_sqlite_vector_client().dimension() == _DIM


class TestWhereTheFileGoes:
    def test_unset_it_sits_under_cgr_home_beside_the_graph(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setattr(vs.settings, "SQLITE_VECTOR_PATH", None)
        monkeypatch.setattr(vs.settings, "SQLITE_GRAPH_PATH", None)
        monkeypatch.setattr(vs.settings, "CGR_HOME", tmp_path / "home")

        path = vs.settings.vector_db_file

        assert path == tmp_path / "home" / cs.SQLITE_VEC_DEFAULT_DB_FILENAME
        assert path.parent == vs.settings.graph_db_file.parent


class TestTheDefaultStore:
    """The `sqlite` store is the default, as the embedded graph is: a fresh
    install stores and searches vectors with no server and no Docker. An
    install upgraded in place from when Qdrant was the default keeps its
    QDRANT_* settings and never set CGR_VECTOR_STORE_BACKEND. Its embeddings
    are still in Qdrant while cgr now opens an empty file, so it is told so,
    once."""

    @pytest.fixture
    def notes(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> Iterator[list[str]]:
        # A fresh install's: the suite exports its own SQLITE_VECTOR_PATH for
        # the children tests start, as a developer's shell may.
        for name in (
            "CGR_VECTOR_STORE_BACKEND",
            cs.SETTING_VECTOR_STORE_BACKEND,
            *cs.QDRANT_CONNECTION_SETTINGS,
            "SQLITE_VECTOR_PATH",
        ):
            monkeypatch.delenv(name, raising=False)
        # AppConfig reads `.env` from the working directory.
        monkeypatch.chdir(tmp_path)
        vs._note_qdrant_set_without_backend.cache_clear()
        messages: list[str] = []
        sink = logger.add(
            lambda message: messages.append(message.record["message"]),
            level="WARNING",
        )
        yield messages
        logger.remove(sink)
        vs._note_qdrant_set_without_backend.cache_clear()

    @staticmethod
    def _open(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        monkeypatch.setattr(vs, "settings", AppConfig(CGR_HOME=tmp_path))
        vs.close_vector_store_client()
        vs.get_sqlite_vector_client()

    def test_sqlite_is_the_default(self, notes: list[str], tmp_path: Path) -> None:
        config = AppConfig(CGR_HOME=tmp_path)
        assert config.VECTOR_STORE_BACKEND == VectorStoreBackend.SQLITE
        assert config.vector_db_file == tmp_path / "vectors.sqlite"
