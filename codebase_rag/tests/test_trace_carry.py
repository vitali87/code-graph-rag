"""Unit tests for carrying trace-derived CALLS edges across a re-parse."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from codebase_rag import constants as cs
from codebase_rag import logs as ls
from codebase_rag.cypher_queries import (
    CYPHER_TRACE_CARRY_ENDPOINTS,
    CYPHER_TRACE_CARRY_STATIC_PAIRS,
    CYPHER_TRACE_EDGES_AT_PATHS,
    build_trace_confirm_calls_query,
)
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.trace.carry import capture_trace_edges, carry_trace_edges
from codebase_rag.trace.resolution import ResolvedFrame
from codebase_rag.types_defs import (
    PropertyDict,
    PropertyParams,
    PropertyValue,
    ResultRow,
)

_PREFIX = "proj."
_CALLER = f"{_PREFIX}pkg.a.dispatch"
_CALLEE = f"{_PREFIX}pkg.b.handle"
_FUNCTION = cs.NodeLabel.FUNCTION.value
type _Spec = tuple[str, str, PropertyValue]


class _Store:
    def __init__(
        self,
        captured: list[ResultRow] | None = None,
        endpoints: list[ResultRow] | None = None,
        static_pairs: list[ResultRow] | None = None,
        fail_reads: bool = False,
    ) -> None:
        self.captured = captured or []
        self.endpoints = endpoints or []
        self.static_pairs = static_pairs or []
        self.fail_reads = fail_reads
        self.reads: list[tuple[str, PropertyParams | None]] = []
        self.writes: list[tuple[str, PropertyParams | None]] = []
        self.edges: list[tuple[_Spec, str, _Spec, PropertyDict | None]] = []
        self.flushed = 0

    def fetch_all(
        self, query: str, params: PropertyParams | None = None
    ) -> list[ResultRow]:
        self.reads.append((query, params))
        if self.fail_reads:
            raise RuntimeError("store down")
        if query == CYPHER_TRACE_EDGES_AT_PATHS:
            return self.captured
        if query == CYPHER_TRACE_CARRY_ENDPOINTS:
            wanted = (params or {}).get(cs.KEY_QNS) or []
            return [r for r in self.endpoints if r[cs.KEY_QUALIFIED_NAME] in wanted]
        if query == CYPHER_TRACE_CARRY_STATIC_PAIRS:
            return self.static_pairs
        raise AssertionError(f"unexpected query: {query}")

    def execute_write(self, query: str, params: PropertyParams | None = None) -> None:
        self.writes.append((query, params))

    def ensure_node_batch(self, label: str, properties: PropertyDict) -> None:
        raise AssertionError("the carry must not create nodes")

    def ensure_relationship_batch(
        self,
        from_spec: _Spec,
        rel_type: str,
        to_spec: _Spec,
        properties: PropertyDict | None = None,
    ) -> None:
        self.edges.append((from_spec, rel_type, to_spec, properties))

    def flush_all(self) -> None:
        self.flushed += 1


def _captured_row(
    from_hash: str | None = "ah1:caller",
    to_hash: str | None = "ah1:callee",
    **props: PropertyValue,
) -> ResultRow:
    return {
        cs.KEY_FROM_LABEL: _FUNCTION,
        cs.KEY_FROM_QN: _CALLER,
        cs.KEY_FROM_PATH: "pkg/a.py",
        cs.KEY_FROM_HASH: from_hash,
        cs.KEY_TO_LABEL: _FUNCTION,
        cs.KEY_TO_QN: _CALLEE,
        cs.KEY_TO_PATH: "pkg/b.py",
        cs.KEY_TO_HASH: to_hash,
        cs.KEY_PROPS: {
            cs.TRACE_PROP_DYNAMIC: True,
            cs.TRACE_PROP_CALL_COUNT: 3,
            cs.TRACE_PROP_WORKLOADS: ["t::one"],
            cs.TRACE_PROP_WORKLOAD_COUNT: 1,
            cs.TRACE_PROP_RECEIVER_TYPES: [],
            cs.TRACE_PROP_SAMPLED: False,
            cs.TRACE_PROP_STATIC_MISSED: True,
            cs.KEY_RESOLUTION: cs.EdgeResolution.DYNAMIC.value,
            cs.TRACE_PROP_STALE: False,
            **props,
        },
    }


def _endpoints(
    caller_hash: str | None = "ah1:caller", callee_hash: str | None = "ah1:callee"
) -> list[ResultRow]:
    return [
        {
            cs.KEY_LABEL: _FUNCTION,
            cs.KEY_QUALIFIED_NAME: _CALLER,
            cs.KEY_PATH: "pkg/a.py",
            cs.KEY_START_LINE: 1,
            cs.KEY_END_LINE: 2,
            cs.KEY_ANCHOR_HASH: caller_hash,
        },
        {
            cs.KEY_LABEL: _FUNCTION,
            cs.KEY_QUALIFIED_NAME: _CALLEE,
            cs.KEY_PATH: "pkg/b.py",
            cs.KEY_START_LINE: 1,
            cs.KEY_END_LINE: 2,
            cs.KEY_ANCHOR_HASH: callee_hash,
        },
    ]


def test_capture_scoping_folding_and_carry_classification(tmp_path: Path) -> None:
    # Scoped read, folding multiple site edges into one observation, skipping malformed rows.
    s_empty = _Store()
    capture_trace_edges(s_empty, ["pkg/a.py", "pkg/b.py"], _PREFIX)
    assert s_empty.reads == [
        (
            CYPHER_TRACE_EDGES_AT_PATHS,
            {cs.CYPHER_PARAM_PATHS: ["pkg/a.py", "pkg/b.py"], cs.KEY_PREFIX: _PREFIX},
        )
    ]

    malformed = _captured_row()
    malformed[cs.KEY_TO_QN] = None
    assert (
        capture_trace_edges(_Store(captured=[malformed]), ["pkg/a.py"], _PREFIX) == []
    )

    (edge,) = capture_trace_edges(
        _Store(
            captured=[
                _captured_row(line=3, col=4),
                _captured_row(line=7, col=4, dynamic_stale=True),
            ]
        ),
        ["pkg/a.py"],
        _PREFIX,
    )
    assert (edge.caller, edge.callee, edge.stale) == (
        ResolvedFrame(_FUNCTION, _CALLER),
        ResolvedFrame(_FUNCTION, _CALLEE),
        True,
    )
    assert (
        set(edge.observation) == set(cs.TRACE_CARRIED_PROPS)
        and edge.observation[cs.TRACE_PROP_CALL_COUNT] == 3
    )

    # Carry confirms pair that gained a static edge (no duplicate site-less batch edge).
    s_conf = _Store(
        captured=[_captured_row()],
        endpoints=_endpoints(),
        static_pairs=[{cs.KEY_FROM_QN: _CALLER, cs.KEY_TO_QN: _CALLEE}],
    )
    sum_conf = carry_trace_edges(
        s_conf, capture_trace_edges(s_conf, ["pkg/a.py"], _PREFIX), tmp_path
    )
    assert (sum_conf.carried, sum_conf.newly_stale, sum_conf.dropped) == (1, 0, 0)
    assert s_conf.edges == [] and s_conf.flushed == 1
    ((q, params),) = s_conf.writes
    assert q == build_trace_confirm_calls_query(_FUNCTION, _FUNCTION)
    assert (
        params[cs.KEY_RESOLUTION] == cs.EdgeResolution.TRACE_CONFIRMED
        and params[cs.TRACE_PROP_STATIC_MISSED] is False
    )

    # Carry keeps runtime-only edge without stale site props and logs info when fresh.
    s_dyn = _Store(
        captured=[_captured_row(line=9, col=2, dispatch_literal=True)],
        endpoints=_endpoints(),
    )
    with patch("codebase_rag.trace.carry.logger") as log:
        sum_dyn = carry_trace_edges(
            s_dyn, capture_trace_edges(s_dyn, ["pkg/a.py"], _PREFIX), tmp_path
        )
    assert sum_dyn.newly_stale == 0 and s_dyn.writes == []
    props = s_dyn.edges[0][3]
    assert (
        props is not None
        and props[cs.KEY_RESOLUTION] == cs.EdgeResolution.DYNAMIC
        and props[cs.KEY_UNLOCATABLE] is True
    )
    assert (
        cs.KEY_LINE not in props
        and cs.KEY_DISPATCH_LITERAL not in props
        and props[cs.TRACE_PROP_STALE] is False
    )
    log.warning.assert_not_called()
    log.info.assert_called_once_with(ls.TRACE_EDGES_CARRIED, carried=1)

    # Empty carry does zero reads or writes.
    s_noop = _Store()
    assert (
        carry_trace_edges(s_noop, [], tmp_path).carried == 0
        and s_noop.reads == []
        and s_noop.writes == []
    )


def test_carry_staleness_dropping_and_updater_failure_posture(tmp_path: Path) -> None:
    # Changed caller or callee anchor hash marks newly stale; already-stale stays stale; missing hash stays fresh.
    for c_hash, e_hash in [
        ("ah1:caller-edited", "ah1:callee"),
        ("ah1:caller", "ah1:callee-edited"),
    ]:
        st = _Store(captured=[_captured_row()], endpoints=_endpoints(c_hash, e_hash))
        res = carry_trace_edges(
            st, capture_trace_edges(st, ["pkg/a.py"], _PREFIX), tmp_path
        )
        assert res.newly_stale == 1 and st.edges[0][3][cs.TRACE_PROP_STALE] is True  # type: ignore[index]

    s_stale = _Store(
        captured=[_captured_row(dynamic_stale=True)], endpoints=_endpoints()
    )
    assert (
        carry_trace_edges(
            s_stale, capture_trace_edges(s_stale, ["pkg/a.py"], _PREFIX), tmp_path
        ).newly_stale
        == 0
    )
    assert s_stale.edges[0][3][cs.TRACE_PROP_STALE] is True  # type: ignore[index]

    s_nohash = _Store(
        captured=[_captured_row(from_hash=None)],
        endpoints=_endpoints(caller_hash="ah1:anything"),
    )
    carry_trace_edges(
        s_nohash, capture_trace_edges(s_nohash, ["pkg/a.py"], _PREFIX), tmp_path
    )
    assert s_nohash.edges[0][3][cs.TRACE_PROP_STALE] is False  # type: ignore[index]

    # Missing endpoint or gone_paths drops the edge and logs warning.
    s_miss = _Store(captured=[_captured_row()], endpoints=[_endpoints()[0]])
    with patch("codebase_rag.trace.carry.logger") as log:
        res_m = carry_trace_edges(
            s_miss, capture_trace_edges(s_miss, ["pkg/a.py"], _PREFIX), tmp_path
        )
    assert (res_m.carried, res_m.dropped) == (0, 1) and s_miss.edges == []
    log.warning.assert_called_once_with(
        ls.TRACE_EDGES_OUTDATED, carried=0, stale=0, dropped=1
    )

    s_gone = _Store(captured=[_captured_row()], endpoints=_endpoints())
    res_g = carry_trace_edges(
        s_gone,
        capture_trace_edges(s_gone, ["pkg/a.py"], _PREFIX),
        tmp_path,
        gone_paths=frozenset({"pkg/b.py"}),
    )
    assert (res_g.carried, res_g.dropped) == (0, 1) and s_gone.edges == []

    # GraphUpdater failure posture: incremental capture aborts; full-build capture & carry warn and continue.
    u_inc = GraphUpdater(
        ingestor=_Store(fail_reads=True), repo_path=tmp_path, parsers={}, queries={}
    )
    u_inc._is_full_build = False
    with pytest.raises(RuntimeError, match="store down"):
        u_inc._capture_trace_edges(["pkg/a.py"])

    u_full = GraphUpdater(
        ingestor=_Store(fail_reads=True), repo_path=tmp_path, parsers={}, queries={}
    )
    u_full._is_full_build = True
    with patch("codebase_rag.graph_updater.logger") as log:
        assert u_full._capture_trace_edges(["pkg/a.py"]) == []
    log.warning.assert_called_once_with(ls.TRACE_CARRY_CAPTURE_FAILED)

    captured = capture_trace_edges(
        _Store(captured=[_captured_row()]), ["pkg/a.py"], _PREFIX
    )
    with patch("codebase_rag.graph_updater.logger") as log:
        u_inc._carry_trace_edges(captured, ())
    log.warning.assert_called_once_with(
        ls.TRACE_CARRY_FAILED.format(count=1, error="store down")
    )
