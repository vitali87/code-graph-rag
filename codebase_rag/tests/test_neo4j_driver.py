"""The cursor-shaped adapter over the Neo4j driver (issue #1590)."""

from __future__ import annotations

import sys
import types

import pytest

from codebase_rag.exceptions import ReadOnlyQueryError
from codebase_rag.services.neo4j_driver import Neo4jConnection, Neo4jCursor
from codebase_rag.types_defs import ConnectionProtocol, CursorProtocol


class FakeRecord:
    def __init__(self, values: tuple[object, ...]) -> None:
        self._values = values

    def values(self) -> tuple[object, ...]:
        return self._values


class FakeResult:
    def __init__(self, keys: list[str], rows: list[tuple[object, ...]]) -> None:
        self._keys, self._rows = keys, rows

    def keys(self) -> list[str]:
        return self._keys

    def __iter__(self):
        return iter(FakeRecord(r) for r in self._rows)


class FakeSession:
    def __init__(self, keys: list[str] | None = None, rows=None) -> None:
        self.calls: list[tuple[object, dict]] = []
        self.closed = False
        self._keys = keys or []
        self._rows = rows or []

    def run(self, query: object, parameters: dict) -> FakeResult:
        self.calls.append((query, parameters))
        return FakeResult(self._keys, self._rows)

    def close(self) -> None:
        self.closed = True


class _PlanSession:
    def __init__(self, plan: dict | None) -> None:
        self.calls: list[str] = []
        self._plan = plan

    def run(self, query: str, parameters: dict | None = None) -> types.SimpleNamespace:
        self.calls.append(query)
        return types.SimpleNamespace(
            consume=lambda: types.SimpleNamespace(plan=self._plan)
        )

    def close(self) -> None:
        return None


def test_cursor_protocol_buffering_parameters_and_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = FakeSession(keys=["a", "b"], rows=[(1, 2), (3, 4)])
    cur = Neo4jCursor(session)
    assert isinstance(cur, CursorProtocol)

    # Description exposes column names, rows buffered across subsequent session runs, close clears buffer.
    cur.execute("RETURN 1 AS a, 2 AS b")
    assert [d.name for d in (cur.description or [])] == ["a", "b"]
    session.run("SOMETHING ELSE", {})
    assert cur.fetchall() == [(1, 2), (3, 4)]
    cur.close()
    assert cur.fetchall() == []

    # Empty keys yields description=None; parameter forwarding, default {}, batch mapping, bare sequence rejected.
    empty_session = FakeSession()
    cur_e = Neo4jCursor(empty_session)
    cur_e.execute("RETURN 1")
    assert cur_e.description is None
    cur_e.execute("MATCH (n {x: $x}) RETURN n", {"x": 1})
    batch = [{"id": 1, "props": {}}]
    cur_e.execute("UNWIND $batch AS row", {"batch": batch})
    assert empty_session.calls == [
        ("RETURN 1", {}),
        ("MATCH (n {x: $x}) RETURN n", {"x": 1}),
        ("UNWIND $batch AS row", {"batch": batch}),
    ]
    with pytest.raises(TypeError, match="must be a mapping"):
        cur_e.execute("UNWIND $batch AS row", [{"id": 1}])

    # Timeout wraps query in neo4j.Query.
    class _FakeQuery:
        def __init__(self, text: str, timeout: float | None = None) -> None:
            self.text, self.timeout = text, timeout

    monkeypatch.setitem(sys.modules, "neo4j", types.SimpleNamespace(Query=_FakeQuery))
    t_session = FakeSession(keys=["n"], rows=[(1,)])
    Neo4jCursor(t_session).execute("MATCH (n) RETURN n", timeout_s=45.0)
    sent_q, sent_p = t_session.calls[0]
    assert sent_p == {}
    assert getattr(sent_q, "text", None) == "MATCH (n) RETURN n"
    assert getattr(sent_q, "timeout", None) == 45.0


def test_connection_protocol_autocommit_and_lifecycle() -> None:
    s1 = FakeSession()
    conn = Neo4jConnection(s1)
    assert isinstance(conn, ConnectionProtocol)
    assert isinstance(conn.cursor(), Neo4jCursor)
    conn.autocommit = True
    assert conn.autocommit is True
    conn.close()
    assert s1.closed

    s2 = FakeSession()
    with Neo4jConnection(s2):
        assert not s2.closed
    assert s2.closed


def test_explain_walks_nested_plan_and_refuses_malformed_nodes() -> None:
    plan = {
        "operatorType": "Produce",
        "args": {"Details": "n"},
        "children": [
            {"operatorType": "Scan", "args": {"Details": "n:L"}},
            {"operatorType": "Leaf", "args": None, "children": None},
        ],
    }
    session = _PlanSession(plan)
    assert sorted(Neo4jConnection(session).explain("MATCH (n:L) RETURN n")) == [
        ("Leaf", ""),
        ("Produce", "n"),
        ("Scan", "n:L"),
    ]
    assert session.calls[0].endswith("MATCH (n:L) RETURN n")
    assert Neo4jConnection(_PlanSession(None)).explain("RETURN 1") == []

    for malformed in [
        {"operatorType": "Odd", "args": "not a mapping"},
        {"operatorType": "Odd", "children": "not a list"},
        {"operatorType": "Odd", "children": ["not a node"]},
        {"operatorType": "Odd", "args": ""},
        {"operatorType": "Odd", "children": {}},
    ]:
        _target = Neo4jConnection(
            _PlanSession({"operatorType": "Produce", "children": [malformed]})
        )
        with pytest.raises(ReadOnlyQueryError):
            _target.explain("MATCH (n) RETURN n")
