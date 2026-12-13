"""Bound signature receipts without omitting failures or the undo handle."""

from __future__ import annotations

import json
from typing import Any


def signature_receipt(
    payload: dict[str, Any], *, dry_run: bool, include_details: bool | None
) -> dict[str, Any]:
    if include_details is True or (
        include_details is None
        and (dry_run or len(json.dumps(payload, default=str).encode()) <= 8192)
    ):
        return payload

    out = {
        k: payload[k]
        for k in ("qualified_name", "applied", "transaction_id", "graph_incomplete")
        if k in payload
    }
    for k in ("message", "error"):
        if k in payload:
            out[k] = str(payload[k])[:500]
    out.update(
        compact=True,
        file_count=len(payload.get("files", [])),
        site_count=len(payload.get("sites", [])),
        unmapped_count=len(payload.get("unmapped", [])),
    )
    unmapped = payload.get("unmapped", [])
    out["unmapped"] = [
        {k: str(site[k])[:250] for k in ("path", "line", "reason") if k in site}
        for site in unmapped[:3]
    ]
    verdict = payload.get("verdict")
    out["verdict"] = (
        {
            "ok": verdict.get("ok"),
            "failure_count": len(verdict.get("failures", [])),
            "failures": [str(f)[:400] for f in verdict.get("failures", [])[:3]],
        }
        if isinstance(verdict, dict)
        else None
    )
    return out
