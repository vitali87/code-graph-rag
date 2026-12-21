"""Transaction and postcondition helpers for extract/inline edits."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

from .. import constants as cs
from ..graph_query import QueryFn
from .contract import (
    Expectation,
    PostconditionContext,
    PostconditionHooks,
    PostconditionMessages,
    Reingest,
    Verdict,
    enforce_postcondition,
    measure,
    verify,
)
from .patcher import Patcher
from .transaction import (
    EditTransaction,
    StagedTree,
    TransactionOutcome,
    VerificationResult,
    undo_transaction,
)


def _commit(
    patcher: Patcher,
    repo_root: Path,
    verifier: Callable[[StagedTree], VerificationResult | bool | None] | None,
    project: str | None = None,
    *,
    check_unchanged: bool = False,
) -> tuple[TransactionOutcome | None, list[str]]:
    tx = EditTransaction(repo_root, project=project)
    results = patcher.stage_into(tx, check_unchanged=check_unchanged)
    broken = [key for key, result in results.items() if result.parses is False]
    if broken:
        tx.rollback()
        return None, broken
    return tx.commit(verifier), []


class Enforced(NamedTuple):
    """What the postcondition decided for an applied extract or inline."""

    applied: bool
    message: str
    verdict: Verdict | None
    graph_incomplete: bool = False


def _enforce(
    files: tuple[str, ...],
    transaction_id: str,
    message: str,
    expectation: Expectation,
    fetch_all: QueryFn,
    project: str,
    repo_root: Path,
    reingest: Reingest,
    failure: str,
) -> Enforced:
    outcome = enforce_postcondition(
        PostconditionContext(
            files=files,
            transaction_id=transaction_id,
            message=message,
            fetch_all=fetch_all,
            project=project,
            repo_root=repo_root,
            reingest=reingest,
            messages=PostconditionMessages(
                contract_failed=failure,
                contract_unmeasured=cs.EDIT_CONTRACT_UNMEASURED,
                rollback_unmeasured=cs.EDIT_ROLLBACK_UNMEASURED,
            ),
            expectation=expectation,
        ),
        PostconditionHooks(
            measure_fn=measure,
            verify_fn=verify,
            undo_fn=undo_transaction,
        ),
    )
    return Enforced(
        outcome.applied, outcome.message, outcome.verdict, outcome.graph_incomplete
    )
