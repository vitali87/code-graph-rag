"""Confidence checks shared by graph walks and guarded edits."""

from __future__ import annotations

from . import constants as cs
from .types_defs import ResultRow, ResultValue


def unique_name(
    resolution: ResultValue, candidates: ResultValue, kind: ResultValue
) -> bool:
    # Legacy edges and other kinds of guessing do not supply this evidence.
    return (
        resolution == cs.EdgeResolution.HEURISTIC
        and kind == cs.HeuristicKind.UNIQUE_NAME
        and type(candidates) is int
        and candidates == 1
    )


def passes_resolution(row: ResultRow, minimum: str | None) -> bool:
    if minimum is None:
        return True
    return resolution_at_least(
        row.get(cs.KEY_RESOLUTION),
        minimum,
        candidates=row.get(cs.KEY_CANDIDATES),
        heuristic_kind=row.get(cs.KEY_HEURISTIC_KIND),
    )


def resolution_at_least(
    resolution: ResultValue | None,
    minimum: str | None,
    *,
    candidates: ResultValue = None,
    heuristic_kind: ResultValue = None,
) -> bool:
    """Whether an edge's confidence meets `--min-resolution` (issue #1526).

    An edge without the label predates the label (or was emitted by a pass
    that binds exactly) and ranks as exact; an unknown label never passes.
    """
    if minimum is None:
        return True
    if minimum == cs.ResolutionFloor.UNIQUE_NAME:
        if unique_name(resolution, candidates, heuristic_kind):
            return True
        minimum = cs.EdgeResolution.OVERLOAD
    floor = cs.RESOLUTION_RANK.get(minimum, 0)
    label = str(resolution) if isinstance(resolution, str) else cs.EdgeResolution.EXACT
    return cs.RESOLUTION_RANK.get(label, 0) >= floor
