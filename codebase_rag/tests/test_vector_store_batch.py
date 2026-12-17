from collections.abc import Generator
from unittest.mock import MagicMock, patch

import pytest

from codebase_rag import constants as cs
from codebase_rag.constants import VectorStoreBackend
from codebase_rag.types_defs import EmbeddingSymbol
from codebase_rag.utils.dependencies import has_qdrant_client

pytestmark = pytest.mark.skipif(
    not has_qdrant_client(), reason="qdrant-client not installed"
)

_PATCH_CLIENT = "codebase_rag.vector_store.get_qdrant_client"
_PATCH_SLEEP = "codebase_rag.vector_store.time.sleep"


def _fn(qualified_name: str) -> EmbeddingSymbol:
    return EmbeddingSymbol(cs.NodeLabel.FUNCTION, qualified_name)


def _method(qualified_name: str) -> EmbeddingSymbol:
    return EmbeddingSymbol(cs.NodeLabel.METHOD, qualified_name)


@pytest.fixture(autouse=True)
def use_qdrant_backend() -> Generator[None, None, None]:
    import codebase_rag.vector_store as vs

    with patch.object(vs.settings, "VECTOR_STORE_BACKEND", VectorStoreBackend.QDRANT):
        yield


class TestUpsertWithRetry:
    def test_retries_on_failure_then_succeeds(self) -> None:
        from codebase_rag.vector_store import _upsert_with_retry

        mock_client = MagicMock()
        mock_client.upsert.side_effect = [
            ConnectionError("timeout"),
            None,
        ]

        with (
            patch(_PATCH_CLIENT, return_value=mock_client),
            patch(_PATCH_SLEEP) as mock_sleep,
        ):
            _upsert_with_retry([MagicMock()])

        assert mock_client.upsert.call_count == 2
        mock_sleep.assert_called_once()

    def test_raises_after_exhausting_retries(self) -> None:
        from codebase_rag.vector_store import _upsert_with_retry

        mock_client = MagicMock()
        mock_client.upsert.side_effect = ConnectionError("timeout")

        points = [MagicMock()]
        with (
            patch(_PATCH_CLIENT, return_value=mock_client),
            patch(_PATCH_SLEEP),
            pytest.raises(ConnectionError, match="timeout"),
        ):
            _upsert_with_retry(points)


class TestStoreEmbeddingBatch:
    def test_returns_count_on_success(self) -> None:
        from codebase_rag.vector_store import store_embedding_batch

        mock_client = MagicMock()
        points = [
            (1, [0.1] * 768, _fn("mod.func1")),
            (2, [0.2] * 768, _fn("mod.func2")),
        ]

        with patch(_PATCH_CLIENT, return_value=mock_client):
            result = store_embedding_batch("mod", points)

        assert result == 2

    def test_returns_zero_on_failure(self) -> None:
        from codebase_rag.vector_store import store_embedding_batch

        mock_client = MagicMock()
        mock_client.upsert.side_effect = Exception("fail")

        with (
            patch(_PATCH_CLIENT, return_value=mock_client),
            patch(_PATCH_SLEEP),
        ):
            result = store_embedding_batch("mod", [(1, [0.1] * 768, _fn("mod.func"))])

        assert result == 0


class TestEmbeddingPointId:
    def test_is_a_uuid_fixed_by_project_and_name(self) -> None:
        import uuid

        from codebase_rag.vector_store import embedding_point_id

        point_id = embedding_point_id("pkg", _fn("pkg.module.fn"))

        assert str(uuid.UUID(point_id)) == point_id
        assert embedding_point_id("pkg", _fn("pkg.module.fn")) == point_id

    def test_differs_by_label(self) -> None:
        # A Function and a Method may share a qualified name (C++ spells
        # `Clock::now` both ways across an `#if`); neither may overwrite the
        # other's point (bot review).
        from codebase_rag.vector_store import embedding_point_id

        point_id = embedding_point_id("pkg", _fn("pkg.m.Clock.now"))

        assert embedding_point_id("pkg", _method("pkg.m.Clock.now")) != point_id


def _scrolling(mock_client: MagicMock, *pages: list[MagicMock]) -> None:
    # Each scroll answers one page and no further offset.
    mock_client.scroll.side_effect = [(page, None) for page in pages]


def _point(point_id: int | str, **payload: int | str) -> MagicMock:
    point = MagicMock()
    point.id = point_id
    point.payload = payload
    return point


class TestDeleteProjectEmbeddings:
    def test_deletes_given_ids_and_the_projects_stored_points(self) -> None:
        from codebase_rag.vector_store import delete_project_embeddings

        mock_client = MagicMock()
        # The project's points keyed by symbol, then the unowned ones.
        _scrolling(
            mock_client,
            [_point("a-uuid", node_id=9)],
            [
                _point(7, qualified_name="myproject.m.f"),
                _point(8, qualified_name="x.f"),
            ],
        )
        node_ids = [1, 2, 3]

        with patch(_PATCH_CLIENT, return_value=mock_client):
            delete_project_embeddings("myproject", node_ids)

        mock_client.delete.assert_called_once()
        call_kwargs = mock_client.delete.call_args[1]
        assert call_kwargs["points_selector"] == [1, 2, 3, "a-uuid", 7]

    def test_reports_a_failed_delete(self) -> None:
        # Review of PR 2497: retiring a project must know its vectors are
        # still there, or it deletes the node ids they are keyed by.
        from codebase_rag.vector_store import delete_project_embeddings

        mock_client = MagicMock()
        _scrolling(mock_client, [], [])
        mock_client.delete.side_effect = Exception("connection lost")

        with patch(_PATCH_CLIENT, return_value=mock_client):
            deleted = delete_project_embeddings("myproject", [1, 2])

        assert deleted is False


class TestDeleteStaleEmbeddings:
    def test_deletes_what_no_longer_matches_the_graph(self) -> None:
        from codebase_rag.vector_store import (
            delete_stale_embeddings,
            embedding_point_id,
        )

        current = {1: _fn("p.m.kept"), 2: _fn("p.m.moved")}
        kept = _point(embedding_point_id("p", _fn("p.m.kept")), node_id=1)
        # Re-created under node 2; the point still names the node it left.
        moved = _point(embedding_point_id("p", _fn("p.m.moved")), node_id=9)
        gone = _point(embedding_point_id("p", _fn("p.m.gone")), node_id=3)
        mock_client = MagicMock()
        _scrolling(
            mock_client,
            [kept, moved, gone],
            [_point(7, qualified_name="p.m.kept"), _point(8, qualified_name="q.m.f")],
        )

        with patch(_PATCH_CLIENT, return_value=mock_client):
            removed = delete_stale_embeddings("p", current)

        call_kwargs = mock_client.delete.call_args[1]
        assert call_kwargs["points_selector"] == [moved.id, gone.id, 7]
        # The node-id keyed point is the one-off move to the new keys, not
        # drift, so it is logged apart rather than counted.
        assert removed == 2

    def test_keeps_a_function_and_a_method_that_share_a_name(self) -> None:
        # Negative: two live nodes, two points, nothing stale.
        from codebase_rag.vector_store import (
            delete_stale_embeddings,
            embedding_point_id,
        )

        function, method = _fn("p.m.C.f"), _method("p.m.C.f")
        mock_client = MagicMock()
        _scrolling(
            mock_client,
            [
                _point(embedding_point_id("p", function), node_id=1),
                _point(embedding_point_id("p", method), node_id=2),
            ],
            [],
        )

        with patch(_PATCH_CLIENT, return_value=mock_client):
            removed = delete_stale_embeddings("p", {1: function, 2: method})

        mock_client.delete.assert_not_called()
        assert removed == 0


class TestVerifyStoredIds:
    def test_returns_found_ids(self) -> None:
        from codebase_rag.vector_store import embedding_point_id, verify_stored_ids

        mock_client = MagicMock()
        mock_client.retrieve.return_value = [
            _point(embedding_point_id("p", _fn("p.a")), node_id=1),
            _point(embedding_point_id("p", _fn("p.c")), node_id=3),
        ]

        with patch(_PATCH_CLIENT, return_value=mock_client):
            result = verify_stored_ids(
                "p", {1: _fn("p.a"), 2: _fn("p.b"), 3: _fn("p.c")}
            )

        assert result == {1, 3}

    def test_batches_large_id_sets(self) -> None:
        from codebase_rag.vector_store import _RETRIEVE_BATCH_SIZE, verify_stored_ids

        mock_client = MagicMock()
        mock_client.retrieve.return_value = []

        expected = {i: _fn(f"p.f{i}") for i in range(_RETRIEVE_BATCH_SIZE + 100)}

        with patch(_PATCH_CLIENT, return_value=mock_client):
            verify_stored_ids("p", expected)

        assert mock_client.retrieve.call_count == 2
