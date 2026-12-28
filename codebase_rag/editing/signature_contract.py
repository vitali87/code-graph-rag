"""The postcondition contract of an applied `change_signature` (issues #1531,
#1533): measure the change through the structural delta and undo it when a
site reads as neither mapped nor listed. Split from `signature.py`.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from functools import partial
from pathlib import Path

from .. import constants as cs
from ..graph_query import QueryFn
from ..structural_delta import CallSite, Snapshot, StructuralDelta
from .contract import (
    Expectation,
    PostconditionContext,
    PostconditionHooks,
    PostconditionMessages,
    Reingest,
    RewrittenSite,
    Verdict,
    change_signature_expectation,
    enforce_postcondition,
    measure,
    verify,
)
from .signature_spec import _CALL, SignatureReport
from .transaction import undo_transaction


def _site_key(path: str, line: int | None, col: int | None) -> str:
    """The identity the contract checks a call under: two calls can share a line."""
    return cs.CHAR_COLON.join((path, str(line), str(col)))


def _inbound_sites(snapshot: Snapshot) -> tuple[CallSite, ...]:
    return tuple(
        site
        for site in snapshot.sites
        if site.rel in (cs.RelationshipType.CALLS, cs.RelationshipType.REFERENCES)
        and site.callee in snapshot.definitions
    )


def _inside_edit(
    site: CallSite, spans: tuple[tuple[str, int, int, int, int], ...]
) -> bool:
    if site.line is None or site.col is None:
        return False
    return any(
        site.caller_path == path
        and (start_line, start_col) <= (site.line, site.col) < (end_line, end_col)
        for path, start_line, start_col, end_line, end_col in spans
    )


def _staged_link_growth(
    before: Snapshot,
    after: Snapshot,
    spans: tuple[tuple[str, int, int, int, int], ...],
    targets: frozenset[str],
) -> bool:
    """A mapped argument may add an exact call to another definition.

    Require every old caller/target pair to retain its multiplicity. Only
    wholly new, exact call pairs inside the staged change qualify. An
    ambiguous extra link or a lost/rebound old pair cannot excuse growth.
    """
    old = Counter((site.caller, site.callee) for site in _inbound_sites(before))
    fresh = _inbound_sites(after)
    new = Counter((site.caller, site.callee) for site in fresh)
    if new.total() <= old.total() or any(
        new[pair] != count for pair, count in old.items()
    ):
        return False
    return all(
        site.callee not in targets
        and site.rel == cs.RelationshipType.CALLS
        and site.resolution == cs.EdgeResolution.EXACT
        and _inside_edit(site, spans)
        for site in fresh
        if (site.caller, site.callee) not in old
    )


def enforce_contract(
    report: SignatureReport,
    allow_heuristic: bool,
    *,
    fetch_all: QueryFn,
    project: str,
    repo_root: Path,
    reingest: Reingest,
    expected_renames: Iterable[tuple[str, str]] = (),
    edited_spans: Iterable[tuple[str, int, int, int, int]] = (),
) -> SignatureReport:
    """Measure an applied change and undo it when its postcondition fails."""
    renames = tuple(sorted(set(expected_renames)))
    spans = tuple(edited_spans)
    targets = frozenset((report.qualified_name, *report.hierarchy))
    staged_growth = False

    def inspect(before: Snapshot, after: Snapshot) -> None:
        nonlocal staged_growth
        staged_growth = _staged_link_growth(before, after, spans, targets)

    def verify_signature(
        expectation: Expectation,
        delta: StructuralDelta,
        rewritten: Iterable[tuple[str, str | None] | RewrittenSite] = (),
        parse_failures: Iterable[str] = (),
        *,
        verified_added: Iterable[str] = (),
    ) -> Verdict:
        if staged_growth:
            expectation = expectation._replace(caller_count_unchanged=False)
        return verify(
            expectation, delta, rewritten, parse_failures, verified_added=verified_added
        )

    outcome = enforce_postcondition(
        PostconditionContext(
            files=report.files,
            transaction_id=report.transaction_id,
            message=report.message,
            fetch_all=fetch_all,
            project=project,
            repo_root=repo_root,
            reingest=reingest,
            messages=PostconditionMessages(
                contract_failed=cs.SIGNATURE_CONTRACT_FAILED,
                contract_unmeasured=cs.SIGNATURE_CONTRACT_UNMEASURED,
                rollback_unmeasured=cs.SIGNATURE_ROLLBACK_UNMEASURED,
                rollback_refused=cs.SIGNATURE_ROLLBACK_REFUSED,
                rollback_failed=cs.SIGNATURE_ROLLBACK_FAILED,
            ),
            expectation=change_signature_expectation(
                [
                    _site_key(site.path, site.line, site.col)
                    for site in report.unmapped
                    if site.line is not None
                ],
                heuristic_allowed=allow_heuristic,
                renames=renames,
                affected_callers=(*report.hierarchy, *(new for _, new in renames)),
                edited_spans=spans,
            ),
            rewritten=[
                (_site_key(site.path, site.line, site.col), site.resolution)
                for site in report.sites
                if site.kind == _CALL
            ],
            declared_renames=renames,
            reshaped_renames=renames,
            rollback_refused_applied=True,
        ),
        PostconditionHooks(
            measure_fn=partial(measure, snapshot_observer=inspect)
            if spans and not renames
            else measure,
            verify_fn=verify_signature,
            undo_fn=undo_transaction,
        ),
    )
    return report._replace(
        applied=outcome.applied,
        verdict=outcome.verdict,
        graph_incomplete=outcome.graph_incomplete,
        message=outcome.message,
    )
