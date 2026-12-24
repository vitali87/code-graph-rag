# Unit tests for the postcondition contract of an applied `change_signature`
# (issues #1531, #1533): `enforce_contract` measures the change through a
# stubbed structural delta and keeps it, undoes it, or reports why it could
# do neither. The transaction log and the re-ingest are stubbed; `verify`
# runs for real.

from __future__ import annotations

from pathlib import Path
from typing import cast

import pytest

from codebase_rag import constants as cs
from codebase_rag.editing import signature_contract
from codebase_rag.editing.signature_contract import enforce_contract
from codebase_rag.editing.signature_spec import (
    SignatureReport,
    SignatureSite,
    UnmappedSite,
)
from codebase_rag.editing.transaction import TransactionConflict
from codebase_rag.graph_updater import ReingestAborted
from codebase_rag.structural_delta import (
    CallSite,
    Definition,
    Snapshot,
    StructuralDelta,
)
from codebase_rag.types_defs import ReingestReport

ROOT = Path("/repo")
TXN = "txn-1"


def _delta(arity_findings: list[dict[str, object]] | None = None) -> StructuralDelta:
    delta: dict[str, object] = {
        "paths": ["pkg/util.py"],
        "reparsed": ["pkg/util.py"],
        "affected": [],
        "removed_files": [],
        "symbols": {"added": [], "removed": [], "renamed": [], "changed": []},
        "dangling_callers": [],
        "signature_changes": [],
        "arity_findings": arity_findings or [],
        "new_duplicates": [],
        "new_import_cycles": [],
        "stale_importers": [],
        "tests_reaching": [],
        "call_sites": {"before": 2, "after": 2},
        "reingest_ms": 1.0,
        "delta_ms": 1.0,
    }
    return cast(StructuralDelta, delta)


def _finding(path: str, line: int, col: int) -> dict[str, object]:
    return {
        "caller": "p.pkg.app.run",
        "path": path,
        "line": line,
        "col": col,
        "target": "p.pkg.util.helper",
        "verdict": cs.DELTA_ARITY_TOO_MANY,
    }


def _report(
    resolution: str = "exact",
    unmapped: tuple[UnmappedSite, ...] = (),
) -> SignatureReport:
    return SignatureReport(
        qualified_name="p.pkg.util.helper",
        old_params=("a",),
        new_params=("a", "b=1"),
        applied=True,
        transaction_id=TXN,
        files=("pkg/util.py", "pkg/app.py"),
        sites=(
            SignatureSite("definition", "pkg/util.py", 1, 0, "p.pkg.util.helper", None),
            SignatureSite("call", "pkg/app.py", 5, 11, "p.pkg.app.run", resolution),
        ),
        unmapped=unmapped,
        hierarchy=(),
        diff="",
        message="applied",
    )


class _Harness:
    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.delta: StructuralDelta | Exception = _delta()
        self.undo_error: Exception | None = None
        self.reingest_error: Exception | None = None
        self.undone: list[tuple[Path, str]] = []
        self.reingested: list[list[str]] = []
        self.measured: list[tuple[str, ...]] = []
        monkeypatch.setattr(signature_contract, "measure", self._measure)
        monkeypatch.setattr(signature_contract, "undo_transaction", self._undo)

    def _measure(self, fetch_all, project, repo_root, files, reingest):  # noqa: ANN001, ANN202
        assert (project, repo_root) == ("p", ROOT)
        self.measured.append(tuple(files))
        if isinstance(self.delta, Exception):
            raise self.delta
        return self.delta

    def _undo(self, repo_root: Path, transaction_id: str) -> None:
        if self.undo_error is not None:
            raise self.undo_error
        self.undone.append((repo_root, transaction_id))

    def reingest(self, paths: list[str]) -> ReingestReport:
        if self.reingest_error is not None:
            raise self.reingest_error
        self.reingested.append(paths)
        return ReingestReport(tuple(paths), (), (), (), 1.0)

    def run(self, report: SignatureReport, allow_heuristic: bool = False):  # noqa: ANN201
        return enforce_contract(
            report,
            allow_heuristic,
            fetch_all=lambda *_a, **_k: [],
            project="p",
            repo_root=ROOT,
            reingest=self.reingest,
        )


@pytest.fixture
def harness(monkeypatch: pytest.MonkeyPatch) -> _Harness:
    return _Harness(monkeypatch)


def test_enforce_contract_pass_unmapped_and_heuristic_rules(
    harness: _Harness,
) -> None:
    # 1. Passing change is kept with its verdict.
    ok_res = harness.run(_report())
    assert harness.measured == [("pkg/util.py", "pkg/app.py")]
    assert ok_res.applied
    assert ok_res.verdict is not None
    assert ok_res.verdict.ok
    assert ok_res.message == "applied"
    assert harness.undone == []

    # 2. Listed unmapped site is keyed by column; unkeyed site never excuses one.
    harness.delta = _delta(
        [_finding("pkg/app.py", 7, 4), _finding("pkg/app.py", 7, 20)]
    )
    listed = (
        UnmappedSite("p.pkg.app.run", "pkg/app.py", 7, 4, "why"),
        UnmappedSite("p.pkg.app.run", "pkg/app.py", None, None, "no location"),
    )
    fail_unmapped = harness.run(_report(unmapped=listed))
    assert fail_unmapped.verdict is not None
    assert not fail_unmapped.verdict.ok
    assert fail_unmapped.verdict.failures == (
        cs.CONTRACT_SITES_UNMAPPED.format(sites="pkg/app.py:7:20 (too_many)"),
    )
    assert not fail_unmapped.applied
    assert harness.undone == [(ROOT, TXN)]

    harness.undone.clear()
    harness.delta = _delta([_finding("pkg/app.py", 7, 4)])
    kept_unmapped = harness.run(_report(unmapped=listed))
    assert kept_unmapped.applied
    assert kept_unmapped.verdict is not None
    assert kept_unmapped.verdict.ok
    assert harness.undone == []

    # 3. Heuristic rewrite is undone by default, kept when allow_heuristic=True.
    harness.delta = _delta()
    harness.reingested.clear()
    reasons = cs.CONTRACT_HEURISTIC_REWRITTEN.format(sites="pkg/app.py:5:11")
    heur_fail = harness.run(_report(resolution="heuristic"))
    assert harness.undone == [(ROOT, TXN)]
    assert harness.reingested == [["pkg/util.py", "pkg/app.py"]]
    assert not heur_fail.applied
    assert not heur_fail.graph_incomplete
    assert heur_fail.message == cs.SIGNATURE_CONTRACT_FAILED.format(reasons=reasons)

    harness.undone.clear()
    heur_ok = harness.run(_report(resolution="heuristic"), allow_heuristic=True)
    assert heur_ok.applied
    assert heur_ok.verdict is not None
    assert heur_ok.verdict.ok
    assert harness.undone == []


def test_enforce_contract_rollback_and_measurement_failures(
    harness: _Harness,
) -> None:
    reasons = cs.CONTRACT_HEURISTIC_REWRITTEN.format(sites="pkg/app.py:5:11")

    # 1. Rollback refused by TransactionConflict keeps change without reingest.
    harness.undo_error = TransactionConflict("stacked")
    conflict_res = harness.run(_report(resolution="heuristic"))
    assert conflict_res.applied
    assert conflict_res.verdict is not None
    assert not conflict_res.verdict.ok
    assert conflict_res.message == cs.SIGNATURE_ROLLBACK_REFUSED.format(reasons=reasons)
    assert harness.reingested == []

    # 2. Rollback raising OSError keeps change and flags graph incomplete.
    harness.undo_error = OSError("disk full")
    err_res = harness.run(_report(resolution="heuristic"))
    assert err_res.applied
    assert err_res.verdict is not None
    assert not err_res.verdict.ok
    assert err_res.graph_incomplete
    assert err_res.message == cs.SIGNATURE_ROLLBACK_FAILED.format(
        reasons=reasons, error="disk full"
    )
    assert harness.reingested == []

    # 3. Rollback whose reingest fails marks change unapplied and graph incomplete.
    harness.undo_error = None
    harness.reingest_error = RuntimeError("db gone")
    reingest_res = harness.run(_report(resolution="heuristic"))
    assert harness.undone == [(ROOT, TXN)]
    assert not reingest_res.applied
    assert reingest_res.graph_incomplete
    assert reingest_res.message == cs.SIGNATURE_ROLLBACK_UNMEASURED.format(
        reasons=reasons, error="db gone"
    )

    # 4. Unmeasurable changes are reported, not raised, with accurate graph_incomplete.
    harness.reingest_error = None
    harness.undone.clear()
    for error, incomplete in (
        (ValueError("bad path"), False),
        (ReingestAborted("read failed"), False),
        (RuntimeError("mid-write"), True),
    ):
        harness.delta = error
        res = harness.run(_report())
        assert res.applied
        assert res.verdict is None
        assert res.graph_incomplete is incomplete
        assert res.message == cs.SIGNATURE_CONTRACT_UNMEASURED.format(error=error)
        assert harness.undone == []


def _growth_snapshot(*sites: CallSite) -> Snapshot:
    definitions = {
        name: Definition(
            "Function", name, name, "pkg/util.py", 1, 2, (), "", 0, frozenset()
        )
        for name in ("helper", "other", "new", "extra")
    }
    return Snapshot(
        frozenset(("pkg/util.py", "pkg/app.py")),
        definitions,
        {},
        sites,
        {},
        {},
        {},
    )


def _growth_site(callee: str, col: int = 12) -> CallSite:
    return CallSite(
        caller="run",
        caller_path="pkg/app.py",
        rel=cs.RelationshipType.CALLS,
        resolution=cs.EdgeResolution.EXACT,
        spread_args=False,
        call_qualifier=None,
        callee=callee,
        callee_path="pkg/util.py",
        line=4,
        col=col,
        arg_count=1,
        kwarg_names=(),
        star_args=False,
    )


def test_link_growth_requires_preserved_old_pairs_and_exact_staged_additions() -> None:
    spans = (("pkg/app.py", 4, 8, 4, 40),)
    targets = frozenset(("helper",))
    helper, other, new, extra = (
        _growth_site("helper", 12),
        _growth_site("other", 2),
        _growth_site("new", 20),
        _growth_site("extra", 30),
    )
    before = _growth_snapshot(helper, other)
    prove = signature_contract._staged_link_growth
    assert prove(before, _growth_snapshot(helper, other, new), spans, targets)
    # A larger aggregate count must not mask losing a previous link.
    assert not prove(before, _growth_snapshot(helper, new, extra), spans, targets)
    assert not prove(before, _growth_snapshot(other, new, extra), spans, targets)
    assert not prove(
        before, _growth_snapshot(helper, other, new._replace(col=45)), spans, targets
    )
    assert not prove(
        before,
        _growth_snapshot(
            helper, other, new._replace(resolution=cs.EdgeResolution.HEURISTIC)
        ),
        spans,
        targets,
    )
    assert not prove(
        before,
        _growth_snapshot(
            helper, other, new._replace(rel=cs.RelationshipType.REFERENCES)
        ),
        spans,
        targets,
    )
    assert not prove(
        before, _growth_snapshot(helper, other, helper._replace(col=24)), spans, targets
    )
    assert not prove(
        before,
        _growth_snapshot(
            helper, other, new._replace(caller="another", callee="helper")
        ),
        spans,
        targets,
    )
