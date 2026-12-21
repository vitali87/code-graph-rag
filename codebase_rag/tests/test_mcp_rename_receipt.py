"""Large rename replies fit inside a tool client's context."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.mcp.tools import MCPToolsRegistry

MAX_BYTES = 8192
DIFF = "+updated\n" * 9000


def _payload() -> dict:
    paths = [f"pkg/file_{i}.py" for i in range(50)]
    return {
        "qualified_name": "repo.pkg.foo",
        "old_name": "foo",
        "new_name": "bar",
        "applied": True,
        "transaction_id": "abcd1234",
        "files": paths,
        "sites": [{"path": p} for p in paths],
        "ambiguous": [],
        "unlocatable": [],
        "unplanned": [],
        "diff": DIFF,
        "message": "Renamed foo",
        "verdict": {
            "ok": True,
            "failures": [],
            "affected_tests": [],
            "delta": {"changed": paths * 100},
        },
        "undone": None,
        "graph_incomplete": False,
    }


def _registry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, payload: dict
) -> MCPToolsRegistry:
    registry = MCPToolsRegistry(
        project_root=str(tmp_path), ingestor=MagicMock(), cypher_gen=MagicMock()
    )
    monkeypatch.setattr(registry, "_run_rename", MagicMock(return_value=payload))
    monkeypatch.setattr(
        registry,
        "_graph_query",
        AsyncMock(side_effect=lambda _tool, _project, fn: fn("repo")),
    )
    return registry


def _size(reply: object) -> int:
    return len(json.dumps(reply, indent=cs.MCP_JSON_INDENT).encode())


@pytest.mark.asyncio
async def test_large_apply_defaults_to_a_bounded_receipt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = _payload()
    registry = _registry(tmp_path, monkeypatch, payload)
    reply = await registry.rename("repo.pkg.foo", "bar")
    assert isinstance(reply, dict)
    assert _size(reply) < MAX_BYTES
    assert reply["applied"]
    assert reply["verdict"]["ok"]
    assert reply["transaction_id"] == "abcd1234"
    assert reply["file_count"] == 50
    assert reply["site_count"] == 50
    assert "diff" not in reply
    assert "delta" not in reply["verdict"]
    assert payload["diff"] == DIFF


@pytest.mark.asyncio
async def test_full_preview_and_explicit_details_still_return_the_diff(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = _payload()
    registry = _registry(tmp_path, monkeypatch, payload)
    assert await registry.rename("repo.pkg.foo", "bar", dry_run=True) == payload
    assert await registry.rename("repo.pkg.foo", "bar", include_details=True) == payload
    # Explicit compact mode works even for previews.
    reply = await registry.rename(
        "repo.pkg.foo", "bar", dry_run=True, include_details=False
    )
    assert _size(reply) < MAX_BYTES
    info = registry.get_tool_schemas()
    rename = next(schema for schema in info if schema.name == cs.MCPToolName.RENAME)
    assert "include_details" in rename.inputSchema["properties"]


@pytest.mark.asyncio
async def test_compact_receipt_keeps_failures_and_undo_status(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = _payload()
    payload.update(applied=False, undone=True, graph_incomplete=True)
    payload["verdict"]["ok"] = False
    payload["verdict"]["failures"] = ["lost caller", "long " + "🐍" * 10000] * 20
    payload["error"] = "rebuild required " + "🐍" * 10000
    registry = _registry(tmp_path, monkeypatch, payload)
    reply = await registry.rename("repo.pkg.foo", "bar")
    assert isinstance(reply, dict)
    assert _size(reply) < MAX_BYTES
    assert not reply["applied"]
    assert not reply["verdict"]["ok"]
    assert reply["undone"]
    assert reply["graph_incomplete"]
    assert reply["verdict"]["failures"][0] == "lost caller"
    assert reply["verdict"]["failure_count"] == 40
    assert reply["error"].startswith("rebuild required")
    assert "transaction_id" not in reply


@pytest.mark.asyncio
async def test_large_refusal_keeps_a_reason_and_blocker_counts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = {
        "error": "Unplanned occurrences prevent the rename",
        "ambiguous": [{"path": "pkg/ambiguous.py"}],
        "unlocatable": [],
        "unplanned": [{"path": "pkg/uses.py", "source": "🐍" * 10000}] * 40,
    }
    registry = _registry(tmp_path, monkeypatch, payload)
    reply = await registry.rename("repo.pkg.foo", "bar")
    assert isinstance(reply, dict)
    assert _size(reply) < MAX_BYTES
    assert reply["error"] == payload["error"]
    assert reply["unplanned_count"] == 40
    assert reply["ambiguous_count"] == 1
    assert not reply["applied"]
    assert "pkg/uses.py" in reply["unplanned"]


@pytest.mark.asyncio
async def test_small_reply_keeps_its_shape(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = {"error": "No definition named repo.pkg.foo"}
    registry = _registry(tmp_path, monkeypatch, payload)
    assert await registry.rename("repo.pkg.foo", "bar") == payload


@pytest.mark.asyncio
async def test_compact_receipt_retains_transaction_id_when_rollback_failed_and_lists_affected_tests(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = _payload()
    payload.update(
        applied=False,
        undone=False,
        transaction_id="tx-still-on-disk",
        message=("verifier reason " * 60) + "ROLLBACK_REFUSED: newer edit stacked",
    )
    payload["verdict"]["ok"] = False
    payload["verdict"]["affected_tests"] = [
        {
            "qualified_name": f"repo.tests.test_mod.test_case_{i}",
            "path": f"tests/test_mod_{i}.py",
            "depth": 1,
            "through": "repo.pkg.foo",
        }
        for i in range(15)
    ]
    registry = _registry(tmp_path, monkeypatch, payload)
    reply = await registry.rename("repo.pkg.foo", "bar")
    assert isinstance(reply, dict)
    assert _size(reply) < MAX_BYTES
    assert not reply["applied"]
    assert reply["undone"] is False
    assert reply["transaction_id"] == "tx-still-on-disk"
    assert "ROLLBACK_REFUSED: newer edit stacked" in reply["message"]
    assert reply["verdict"]["affected_test_count"] == 15
    assert len(reply["verdict"]["affected_tests"]) == 10
    assert reply["verdict"]["affected_tests"][0] == "repo.tests.test_mod.test_case_0"
