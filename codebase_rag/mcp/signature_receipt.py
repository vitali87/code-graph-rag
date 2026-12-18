"""Bound signature receipts without omitting failures or the undo handle."""

from __future__ import annotations

import json
from collections.abc import Sequence

_RECEIPT_THRESHOLD = 8192
_TEXT_LIMIT = 500
_SITE_FIELD_LIMIT = 250
_FAILURE_LIMIT = 400
_TEST_LIMIT = 180
_SAMPLE_COUNT = 3
_TEST_SAMPLE_COUNT = 10


def _seq(value: object) -> Sequence[object]:
    return (
        value
        if isinstance(value, Sequence) and not isinstance(value, str | bytes)
        else ()
    )


def _test_samples(values: Sequence[object]) -> list[str]:
    samples: list[str] = []
    for item in values[:_TEST_SAMPLE_COUNT]:
        if isinstance(item, dict):
            value = item.get("qualified_name") or item.get("path", "")
        else:
            value = item
        if isinstance(value, str) and value:
            samples.append(value[:_TEST_LIMIT])
    return samples


def _bounded_text(text: str, *, keep_tail: bool) -> str:
    if len(text) <= _TEXT_LIMIT:
        return text
    if not keep_tail:
        return text[:_TEXT_LIMIT]
    half = (_TEXT_LIMIT - 5) // 2
    return f"{text[:half]} ... {text[-half:]}"


def _compact_verdict(verdict: object) -> dict[str, object] | None:
    if not isinstance(verdict, dict):
        return None
    failures = _seq(verdict.get("failures"))
    affected_tests = _seq(verdict.get("affected_tests"))
    return {
        "ok": verdict.get("ok"),
        "failure_count": len(failures),
        "failures": [str(f)[:_FAILURE_LIMIT] for f in failures[:_SAMPLE_COUNT]],
        "affected_tests": _test_samples(affected_tests),
        "affected_test_count": len(affected_tests),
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
        for k in ("qualified_name", "applied", "undone", "graph_incomplete")
        if k in payload
    }
    if payload.get("undone") is not True and (tx_id := payload.get("transaction_id")):
        out["transaction_id"] = tx_id
    keep_tail = payload.get("undone") is False
    for k in ("message", "error"):
        if k in payload:
            out[k] = _bounded_text(str(payload[k]), keep_tail=keep_tail)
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
