"""An edge's latest verdict replaces the whole explanation for the previous one."""

from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag.cypher_queries import build_trace_confirm_calls_query
from codebase_rag.services import IngestorProtocol
from codebase_rag.services.protobuf_service import ProtobufFileIngestor
from codebase_rag.tests.test_database_schema import _db
from codebase_rag.types_defs import PropertyDict
from codec import schema_pb2 as pb

_A = ("Function", "qualified_name", "app.use")
_B = ("Function", "qualified_name", "app.send")
_SITE: PropertyDict = {"line": 5, "col": 4}
_GUESS: PropertyDict = {
    **_SITE,
    "arg_count": 2,
    "resolution": "heuristic",
    "heuristic_kind": "unique_name",
    "candidates": 1,
}
_QUERY = (
    "MATCH (:Function)-[r:CALLS]->(:Function) RETURN r.arg_count AS arity, "
    "r.resolution AS resolution, r.candidates AS candidates, r.heuristic_kind AS kind"
)


def _seed(store: IngestorProtocol) -> None:
    for label, key, qn in (_A, _B):
        store.ensure_node_batch(label, {key: qn})
    store.ensure_relationship_batch(_A, "CALLS", _B, dict(_GUESS))
    store.flush_all()


@pytest.mark.parametrize(
    "resolution,kind", [("exact", None), ("heuristic", "other"), ("heuristic", None)]
)
def test_a_later_binding_does_not_reuse_a_previous_guess(
    tmp_path: Path,
    resolution: str,
    kind: str | None,
) -> None:
    props: PropertyDict = {**_SITE, "resolution": resolution}
    if kind:
        props["heuristic_kind"] = kind
    with _db(tmp_path) as db:
        _seed(db)
        db.ensure_relationship_batch(_A, "CALLS", _B, props)
        db.flush_all()
        assert db.fetch_all(_QUERY) == [
            {"resolution": resolution, "kind": kind, "candidates": None, "arity": 2}
        ]


def test_trace_confirmation_clears_the_guess(tmp_path: Path) -> None:
    with _db(tmp_path) as db:
        _seed(db)
        db.execute_write(
            build_trace_confirm_calls_query("Function", "Function"),
            {
                **dict.fromkeys(cs.TRACE_CONFIRMED_PROPS),
                "from_qn": _A[2],
                "to_qn": _B[2],
                "resolution": "trace_confirmed",
            },
        )
        assert db.fetch_all(_QUERY) == [
            {
                "resolution": "trace_confirmed",
                "kind": None,
                "candidates": None,
                "arity": 2,
            }
        ]


def test_protobuf_uses_the_same_last_binding(tmp_path: Path) -> None:
    store = ProtobufFileIngestor(str(tmp_path))
    _seed(store)
    store.ensure_relationship_batch(_A, "CALLS", _B, {**_SITE, "resolution": "exact"})
    store.flush_all()
    index = pb.GraphCodeIndex()
    index.ParseFromString((tmp_path / cs.PROTOBUF_INDEX_FILE).read_bytes())
    (edge,) = index.relationships
    assert dict(edge.properties) == {**_SITE, "resolution": "exact", "arg_count": 2}
