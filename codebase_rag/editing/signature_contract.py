"""The postcondition contract of an applied `change_signature` (issues #1531,
#1533): measure the change through the structural delta and undo it when a
site reads as neither mapped nor listed. Split from `signature.py`.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from .. import constants as cs
from ..graph_query import QueryFn
from .contract import (
    PostconditionContext,
    PostconditionHooks,
    PostconditionMessages,
    Reingest,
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
                edited_spans=edited_spans,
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
            measure_fn=measure,
            verify_fn=verify,
            undo_fn=undo_transaction,
        ),
    )
    return report._replace(
        applied=outcome.applied,
        verdict=outcome.verdict,
        graph_incomplete=outcome.graph_incomplete,
        message=outcome.message,
    )
