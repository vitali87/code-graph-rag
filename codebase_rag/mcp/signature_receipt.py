"""Bound signature receipts without omitting failures or the undo handle."""

from __future__ import annotations

import json
from collections.abc import Sequence

_RECEIPT_THRESHOLD = 8192
_TEXT_LIMIT = 500
_SITE_FIELD_LIMIT = 250
_FAILURE_LIMIT = 400
_SAMPLE_COUNT = 3


def _seq(value: object) -> Sequence[object]:
    return value if isinstance(value, Sequence) and not isinstance(value, str) else ()


def _compact_verdict(verdict: object) -> dict[str, object] | None:
    if not isinstance(verdict, dict):
        return None
    failures = _seq(verdict.get("failures"))
    return {
        "ok": verdict.get("ok"),
        "failure_count": len(failures),
        "failures": [str(f)[:_FAILURE_LIMIT] for f in failures[:_SAMPLE_COUNT]],
    }


def signature_receipt(
    payload: dict[str, object], *, dry_run: bool, include_details: bool | None
) -> dict[str, object]:
    if include_details is True or (
        include_details is None
        and (
            dry_run
            or len(json.dumps(payload, default=str).encode()) <= _RECEIPT_THRESHOLD
        )
    ):
        return payload

    out: dict[str, object] = {
        k: payload[k]
        for k in ("qualified_name", "applied", "transaction_id", "graph_incomplete")
        if k in payload
    }
    for k in ("message", "error"):
        if k in payload:
            out[k] = str(payload[k])[:_TEXT_LIMIT]
    unmapped = _seq(payload.get("unmapped"))
    out.update(
        compact=True,
        file_count=len(_seq(payload.get("files"))),
        site_count=len(_seq(payload.get("sites"))),
        unmapped_count=len(unmapped),
    )
    out["unmapped"] = [
        {
            k: str(site[k])[:_SITE_FIELD_LIMIT]
            for k in ("path", "line", "reason")
            if k in site
        }
        for site in unmapped[:_SAMPLE_COUNT]
        if isinstance(site, dict)
    ]
    out["verdict"] = _compact_verdict(payload.get("verdict"))
    return out
