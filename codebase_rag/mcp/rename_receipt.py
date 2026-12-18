"""Bound large rename replies without changing the edit or its journal."""

import json
from collections.abc import Sequence

from codebase_rag import constants as cs

_RECEIPT_THRESHOLD = 8192
_SAMPLE_COUNT = 3
_TEST_SAMPLE_COUNT = 10
_SAMPLE_BYTES = 180
_TEXT_BYTES = 480
_BLOCKERS = (cs.KEY_AMBIGUOUS, cs.KEY_UNLOCATABLE, cs.KEY_UNPLANNED)


def _exceeds_threshold(payload: dict) -> bool:
    # The diff alone often exceeds the limit; do not encode it just to count.
    if isinstance(diff := payload.get("diff"), str) and len(diff) >= _RECEIPT_THRESHOLD:
        return True
    total = 0
    for part in json.JSONEncoder(indent=cs.MCP_JSON_INDENT).iterencode(payload):
        # The wire encoder uses ensure_ascii=True, so a character is one byte.
        total += len(part)
        if total >= _RECEIPT_THRESHOLD:
            return True
    return False


def _excerpt(value: str, budget: int, *, keep_tail: bool = False) -> str:
    if len(value) <= budget and len(json.dumps(value)) <= budget:
        return value
    if not keep_tail:
        prefix = value[:budget]
        while prefix and len(json.dumps(prefix + "...")) > budget:
            prefix = prefix[: len(prefix) // 2]
        return prefix + "..."
    half = max((budget - 7) // 2, 0)
    prefix, suffix = value[:half], value[-half:] if half else ""
    while (prefix or suffix) and len(json.dumps(f"{prefix} ... {suffix}")) > budget:
        prefix = prefix[: len(prefix) // 2]
        suffix = suffix[-(len(suffix) // 2) :] if len(suffix) > 1 else ""
    return f"{prefix} ... {suffix}"


def _samples(values: Sequence[object]) -> list[str]:
    samples = []
    for item in values[:_SAMPLE_COUNT]:
        value = item.get(cs.KEY_PATH, "") if isinstance(item, dict) else item
        if isinstance(value, str):
            samples.append(_excerpt(value, _SAMPLE_BYTES))
    return samples


def _test_samples(values: Sequence[object]) -> list[str]:
    samples: list[str] = []
    for item in values[:_TEST_SAMPLE_COUNT]:
        if isinstance(item, dict):
            value = item.get(cs.KEY_QUALIFIED_NAME) or item.get(cs.KEY_PATH, "")
        else:
            value = item
        if isinstance(value, str) and value:
            samples.append(_excerpt(value, _SAMPLE_BYTES))
    return samples


def _compact_verdict(verdict: object) -> dict[str, object] | None:
    if not isinstance(verdict, dict):
        return None
    failures = verdict.get("failures") or ()
    affected_tests = verdict.get("affected_tests") or ()
    return {
        "ok": verdict.get("ok"),
        "failures": _samples(failures),
        "failure_count": len(failures),
        "affected_tests": _test_samples(affected_tests),
        "affected_test_count": len(affected_tests),
    }


def _compact(payload: dict) -> dict[str, object]:
    files = payload.get("files") or ()
    applied = payload.get("applied", False)
    receipt: dict[str, object] = {
        "compact": True,
        "applied": applied,
        "undone": payload.get("undone"),
        "graph_incomplete": payload.get("graph_incomplete", False),
        "file_count": len(files),
        "files": _samples(files),
        "site_count": len(payload.get(cs.KEY_SITES) or ()),
    }
    keep_tail = payload.get("undone") is False
    for key in ("qualified_name", "old_name", "new_name", "message", cs.DICT_KEY_ERROR):
        if isinstance(value := payload.get(key), str):
            receipt[key] = _excerpt(
                value,
                _TEXT_BYTES,
                keep_tail=keep_tail and key in ("message", cs.DICT_KEY_ERROR),
            )
    if payload.get("undone") is not True and (tx_id := payload.get("transaction_id")):
        receipt["transaction_id"] = tx_id
    for key in (*_BLOCKERS, "doc_mentions"):
        entries = payload.get(key) or ()
        receipt[f"{key}_count"] = len(entries)
        if entries:
            receipt[key] = _samples(entries)
    receipt[cs.KEY_VERDICT] = _compact_verdict(payload.get(cs.KEY_VERDICT))
    return receipt


def rename_receipt(
    payload: object, *, dry_run: bool, include_details: bool | None
) -> object:
    if not isinstance(payload, dict) or include_details is True:
        return payload
    if include_details is None and (dry_run or not _exceeds_threshold(payload)):
        return payload
    return _compact(payload)
