"""Traceback-to-graph correlation, resolution rates, root-cause ranking, and arity diagnosis."""

from __future__ import annotations

import traceback
from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag.crash_correlation import (
    CYPHER_CRASH_CALLS,
    CYPHER_CRASH_POSITIONAL_PARAMS,
    FrameResolver,
    explain_traceback,
    parse_python_traceback,
    rank_root_causes,
)
from codebase_rag.cypher_queries import CYPHER_TRACE_CALLABLES
from codebase_rag.flow_verdict import (
    CYPHER_FLOW_COVERAGE_GAPS,
    CYPHER_FLOW_EDGES,
    CYPHER_FLOW_REMOTE_EDGES,
)

_P = "proj__cafe01"


def _callable_row(label: str, qn: str, start: int | None, end: int | None) -> dict:
    return {
        cs.KEY_LABEL: label,
        cs.KEY_QUALIFIED_NAME: qn,
        cs.KEY_PATH: "app/service.py",
        cs.KEY_START_LINE: start,
        cs.KEY_END_LINE: end,
    }


def _fetch_all_for(
    *,
    flow_edges: list[tuple[str, str]],
    gaps: list[str] | None = None,
    positional_params: dict[str, list[str]] | None = None,
):
    callables = [
        _callable_row(cs.NodeLabel.MODULE, f"{_P}.app.service", None, None),
        _callable_row(cs.NodeLabel.FUNCTION, f"{_P}.app.service.load_config", 2, 6),
        _callable_row(cs.NodeLabel.FUNCTION, f"{_P}.app.service.handle", 8, 12),
        _callable_row(cs.NodeLabel.FUNCTION, f"{_P}.app.service.dispatch", 14, 18),
        _callable_row(cs.NodeLabel.FUNCTION, f"{_P}.app.service.main", 20, 24),
    ]
    calls = [
        {"from_qn": f"{_P}.app.service.main", "to_qn": f"{_P}.app.service.dispatch"},
        {"from_qn": f"{_P}.app.service.dispatch", "to_qn": f"{_P}.app.service.handle"},
        {"from_qn": f"{_P}.app.service.main", "to_qn": f"{_P}.app.service.load_config"},
    ]

    def fetch_all(query: str, params: dict | None = None) -> list[dict]:
        if query == CYPHER_TRACE_CALLABLES:
            return callables
        if query == CYPHER_CRASH_CALLS:
            return calls
        if query == CYPHER_FLOW_EDGES:
            return [{"source": s, "target": t} for s, t in flow_edges]
        if query == CYPHER_FLOW_COVERAGE_GAPS:
            return [{cs.KEY_PATH: p} for p in gaps or []]
        if query == CYPHER_FLOW_REMOTE_EDGES:
            return []
        if query == CYPHER_CRASH_POSITIONAL_PARAMS:
            return [
                {"qn": qn, "positional_params": d}
                for qn, d in (positional_params or {}).items()
            ]
        raise AssertionError(f"unexpected query: {query}")

    return fetch_all


def _crash_text(repo: Path) -> str:
    src = (repo / "app" / "service.py").as_posix()
    return (
        "Traceback (most recent call last):\n"
        f'  File "{src}", line 22, in main\n    dispatch(cfg)\n'
        f'  File "{src}", line 16, in dispatch\n    return handle(cfg)\n'
        f'  File "{src}", line 10, in handle\n    return cfg.timeout\n'
        "AttributeError: 'NoneType' object has no attribute 'timeout'\n"
    )


def _arity_crash_text(repo: Path, message: str) -> str:
    src = (repo / "app" / "service.py").as_posix()
    return (
        "Traceback (most recent call last):\n"
        f'  File "{src}", line 22, in main\n    dispatch(cfg)\n'
        f'  File "{src}", line 16, in dispatch\n    return handle(cfg, extra)\n'
        f"TypeError: {message}\n"
    )


def test_parse_python_traceback_chained_bare_unicode_and_exception_group() -> None:
    class _Svc:
        def handle(self) -> None:
            try:
                {}["missing"]
            except KeyError as e:
                raise ValueError("wrapped failure") from e

    try:
        _Svc().handle()
    except ValueError:
        chained = parse_python_traceback(traceback.format_exc())
    assert (chained.exception_type, chained.exception_message) == (
        "ValueError",
        "wrapped failure",
    )
    assert [f.qualname for f in chained.frames][-1] == "handle" and all(
        f.line > 0 for f in chained.frames
    )

    bare = parse_python_traceback(
        'Traceback (most recent call last):\n  File "/app/main.py", line 3, in <module>\n    run()\nKeyboardInterrupt\n'
    )
    assert (bare.exception_type, bare.exception_message, bare.frames[0].qualname) == (
        "KeyboardInterrupt",
        "",
        "<module>",
    )

    uni = parse_python_traceback(
        'Traceback (most recent call last):\n  File "/app/main.py", line 3, in <module>\n    run()\nÉchecRéseau: connexion perdue\n'
    )
    assert (uni.exception_type, uni.exception_message) == (
        "ÉchecRéseau",
        "connexion perdue",
    )

    def _leaf_a() -> None:
        raise ValueError("a failed")

    def _gather() -> None:
        errs = []
        try:
            _leaf_a()
        except Exception as e:
            errs.append(e)
        raise ExceptionGroup("parallel failures", errs)

    try:
        _gather()
    except BaseException:
        grp = parse_python_traceback(traceback.format_exc())
    assert (
        grp.exception_type == "ExceptionGroup" and grp.frames[-1].qualname == "_gather"
    )
    (member,) = grp.members
    assert (member.exception_type, member.exception_message) == (
        "ValueError",
        "a failed",
    )
    assert [f.qualname for f in member.frames] == ["_gather", "_leaf_a"]


def test_explain_traceback_neighbourhood_and_resolution_rates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Full resolution with callers, callees, and flow_sources attached.
    fetch_all = _fetch_all_for(
        flow_edges=[(f"{_P}.app.service.load_config", f"{_P}.app.service.handle")]
    )
    rep = explain_traceback(fetch_all, _P, tmp_path, _crash_text(tmp_path))
    assert rep.exception_type == "AttributeError" and (
        rep.resolution.resolved,
        rep.resolution.total,
        rep.resolution.rate,
    ) == (3, 3, 1.0)
    assert [f.qualified_name for f in rep.frames] == [
        f"{_P}.app.service.main",
        f"{_P}.app.service.dispatch",
        f"{_P}.app.service.handle",
    ]
    assert rep.frames[-1].callers == (f"{_P}.app.service.dispatch",)
    assert rep.frames[-1].flow_sources == (f"{_P}.app.service.load_config",)
    assert rep.frames[0].callees == (
        f"{_P}.app.service.dispatch",
        f"{_P}.app.service.load_config",
    )
    assert rep.flow_gaps == ()

    # Partial resolution (2/5 = 0.4), frameless (0/0 = 0.0), and unresolvable (0/1 = 0.0).
    src = (tmp_path / "app" / "service.py").as_posix()
    partial = explain_traceback(
        _fetch_all_for(flow_edges=[]),
        _P,
        tmp_path,
        "Traceback (most recent call last):\n"
        '  File "/usr/lib/python3.12/site-packages/lib.py", line 5, in call\n'
        '  File "/usr/lib/python3.12/json/decoder.py", line 9, in decode\n'
        '  File "/usr/lib/python3.12/json/__init__.py", line 3, in loads\n'
        f'  File "{src}", line 16, in dispatch\n  File "{src}", line 10, in handle\nAttributeError: boom\n',
    )
    assert (
        partial.resolution.resolved,
        partial.resolution.total,
        partial.resolution.rate,
    ) == (2, 5, 0.4)
    assert (
        partial.frames[0].unresolved_reason
        == cs.TraceUnresolvedReason.OUTSIDE_REPO.value
    )

    frameless = explain_traceback(
        _fetch_all_for(flow_edges=[]),
        _P,
        tmp_path,
        "Traceback (most recent call last):\nRuntimeError: boom\n",
    )
    assert (
        frameless.resolution.resolved,
        frameless.resolution.total,
        frameless.resolution.rate,
    ) == (0, 0, 0.0)

    none_res = explain_traceback(
        _fetch_all_for(flow_edges=[]),
        _P,
        tmp_path,
        'Traceback (most recent call last):\n  File "/usr/lib/python3.12/site-packages/lib.py", line 5, in call\nRuntimeError: boom\n',
    )
    assert (
        none_res.resolution.resolved,
        none_res.resolution.total,
        none_res.resolution.rate,
    ) == (0, 1, 0.0)

    # Resolution counts `qualified_name is not None`, even if a resolver forgets to record a reason.
    real_resolve = FrameResolver.resolve
    monkeypatch.setattr(
        FrameResolver,
        "resolve",
        lambda self, frame, stats: (
            m := real_resolve(self, frame, stats),
            stats.unresolved.clear() if m is None else None,
            m,
        )[2],
    )
    missing_reason = explain_traceback(
        _fetch_all_for(flow_edges=[]),
        _P,
        tmp_path,
        'Traceback (most recent call last):\n  File "/usr/lib/python3.12/site-packages/lib.py", line 5, in call\n'
        f'  File "{src}", line 10, in handle\nAttributeError: boom\n',
    )
    assert (
        missing_reason.frames[0].qualified_name is None
        and missing_reason.frames[0].unresolved_reason is None
    )
    assert (
        missing_reason.resolution.resolved,
        missing_reason.resolution.total,
        missing_reason.resolution.rate,
    ) == (1, 2, 0.5)


def test_rank_root_causes_scoring_gaps_anchor_and_diamonds(tmp_path: Path) -> None:
    # With FLOWS_TO: dispatch (0.7) > load_config (0.6) > main (0.5).
    with_flow = rank_root_causes(
        _fetch_all_for(
            flow_edges=[(f"{_P}.app.service.load_config", f"{_P}.app.service.handle")]
        ),
        _P,
        tmp_path,
        _crash_text(tmp_path),
    )
    assert (
        with_flow.failing == f"{_P}.app.service.handle"
        and with_flow.flow_used is True
        and with_flow.anchor_is_crash_site is True
    )
    assert [(c.qualified_name, c.score) for c in with_flow.candidates] == [
        (f"{_P}.app.service.dispatch", 0.7),
        (f"{_P}.app.service.load_config", 0.6),
        (f"{_P}.app.service.main", 0.5),
    ]
    assert (
        with_flow.candidates[1].path == "app/service.py"
        and with_flow.candidates[1].line == 2
    )
    assert any("FLOWS_TO" in r for r in with_flow.candidates[1].reasons)

    # Without flow & with unrelated flow: gaps stay disclosed.
    no_flow = rank_root_causes(
        _fetch_all_for(flow_edges=[], gaps=["app/service.py"]),
        _P,
        tmp_path,
        _crash_text(tmp_path),
    )
    assert no_flow.flow_used is False and no_flow.flow_gaps == ("app/service.py",)
    assert [c.qualified_name for c in no_flow.candidates] == [
        f"{_P}.app.service.dispatch",
        f"{_P}.app.service.main",
    ]

    unrelated_flow = rank_root_causes(
        _fetch_all_for(
            flow_edges=[(f"{_P}.other.writer", f"{_P}.other.reader")],
            gaps=["app/service.py"],
        ),
        _P,
        tmp_path,
        _crash_text(tmp_path),
    )
    assert unrelated_flow.flow_used is True and unrelated_flow.flow_gaps == (
        "app/service.py",
    )

    # Anchors on innermost resolved frame when crash finishes in library; empty when nothing resolves.
    src = (tmp_path / "app" / "service.py").as_posix()
    lib_crash = rank_root_causes(
        _fetch_all_for(flow_edges=[]),
        _P,
        tmp_path,
        f'Traceback (most recent call last):\n  File "{src}", line 16, in dispatch\n  File "{src}", line 10, in handle\n'
        '  File "/usr/lib/python3.12/site-packages/lib.py", line 5, in parse\nAttributeError: boom\n',
    )
    assert (
        lib_crash.failing == f"{_P}.app.service.handle"
        and lib_crash.anchor_is_crash_site is False
    )

    empty = rank_root_causes(
        _fetch_all_for(flow_edges=[]),
        _P,
        tmp_path,
        'Traceback (most recent call last):\n  File "/elsewhere/x.py", line 5, in run\nRuntimeError: nope\n',
    )
    assert (
        empty.failing is None
        and empty.candidates == ()
        and empty.exception_type == "RuntimeError"
    )

    # Deterministic shortest path over diamond regardless of row order.
    diamond_nodes = [
        _callable_row(cs.NodeLabel.FUNCTION, f"{_P}.app.service.handle", 8, 12),
        _callable_row(cs.NodeLabel.FUNCTION, f"{_P}.app.service.branch_a", 14, 16),
        _callable_row(cs.NodeLabel.FUNCTION, f"{_P}.app.service.branch_b", 18, 20),
        _callable_row(cs.NodeLabel.FUNCTION, f"{_P}.app.service.main", 22, 26),
    ]
    diamond_calls = [
        {"from_qn": f"{_P}.app.service.branch_b", "to_qn": f"{_P}.app.service.handle"},
        {"from_qn": f"{_P}.app.service.branch_a", "to_qn": f"{_P}.app.service.handle"},
        {"from_qn": f"{_P}.app.service.main", "to_qn": f"{_P}.app.service.branch_b"},
        {"from_qn": f"{_P}.app.service.main", "to_qn": f"{_P}.app.service.branch_a"},
    ]
    d_rep = rank_root_causes(
        lambda q, _p=None: (
            diamond_nodes
            if q == CYPHER_TRACE_CALLABLES
            else (diamond_calls if q == CYPHER_CRASH_CALLS else [])
        ),
        _P,
        tmp_path,
        f'Traceback (most recent call last):\n  File "{src}", line 10, in handle\nRuntimeError: boom\n',
    )
    main_cand = next(
        c for c in d_rep.candidates if c.qualified_name == f"{_P}.app.service.main"
    )
    assert main_cand.call_path == (
        f"{_P}.app.service.main",
        f"{_P}.app.service.branch_a",
        f"{_P}.app.service.handle",
    )


def test_arity_diagnosis_reaches_explain_traceback(tmp_path: Path) -> None:
    # Confirmed mismatch, nested <locals> callee, disagreeing signature, no stored params, missing required arg.
    for msg, params, exp_qn, exp_confirmed, exp_declared in [
        (
            "handle() takes 1 positional argument but 2 were given",
            {f"{_P}.app.service.handle": ["cfg"]},
            f"{_P}.app.service.handle",
            True,
            1,
        ),
        (
            "dispatch.<locals>.handle() takes 1 positional argument but 2 were given",
            {f"{_P}.app.service.handle": ["cfg"]},
            f"{_P}.app.service.handle",
            True,
            1,
        ),
        (
            "handle() takes 1 positional argument but 2 were given",
            {f"{_P}.app.service.handle": ["cfg", "mode"]},
            f"{_P}.app.service.handle",
            False,
            2,
        ),
        (
            "handle() takes 1 positional argument but 2 were given",
            {},
            f"{_P}.app.service.handle",
            False,
            -1,
        ),
        (
            "handle() missing 1 required positional argument: 'mode'",
            {f"{_P}.app.service.handle": ["cfg", "mode"]},
            f"{_P}.app.service.handle",
            True,
            2,
        ),
    ]:
        rep = explain_traceback(
            _fetch_all_for(flow_edges=[], positional_params=params),
            _P,
            tmp_path,
            _arity_crash_text(tmp_path, msg),
        )
        assert rep.arity is not None and rep.arity.callee_qualified_name == exp_qn
        assert (
            rep.arity.verdict is not None
            and rep.arity.verdict.confirmed is exp_confirmed
        )
        assert rep.arity.verdict.declared_count == exp_declared

    # Unknown callee yields no verdict; non-arity TypeError & non-TypeError yield no arity finding.
    unk = explain_traceback(
        _fetch_all_for(flow_edges=[]),
        _P,
        tmp_path,
        _arity_crash_text(
            tmp_path, "nowhere() takes 1 positional argument but 2 were given"
        ),
    )
    assert (
        unk.arity is not None
        and unk.arity.callee_qualified_name is None
        and unk.arity.verdict is None
    )

    non_arity = explain_traceback(
        _fetch_all_for(flow_edges=[]),
        _P,
        tmp_path,
        _arity_crash_text(tmp_path, "unsupported operand type(s) for +: 'int'"),
    )
    assert non_arity.arity is None

    plain = explain_traceback(
        _fetch_all_for(flow_edges=[]), _P, tmp_path, _crash_text(tmp_path)
    )
    assert plain.arity is None and plain.resolution.resolved == 3
