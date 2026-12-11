"""Compaction visibility and opt-out (issue #1500)."""

from __future__ import annotations

import pytest
from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)

from codebase_rag import main as main_module
from codebase_rag.config import AppConfig
from codebase_rag.constants import cli as cli_cs
from codebase_rag.context_pruning import (
    DEFAULT_MINIMUM_RECOVERED_TOKENS,
    DEFAULT_PROTECT_RECENT_TOKENS,
    PRUNED_PLACEHOLDER,
    PruneReport,
    _content_tokens,
    _prunable_candidates,
    describe_prune,
    prune_old_tool_results,
)
from codebase_rag.models import AppContext
from codebase_rag.utils.token_utils import count_tokens


def _turn(question: str, tool_output: str) -> list[ModelRequest | ModelResponse]:
    call_id = f"call-{abs(hash(question)) % 10_000}"
    return [
        ModelRequest(parts=[UserPromptPart(content=question)]),
        ModelResponse(
            parts=[ToolCallPart(tool_name="query", args={}, tool_call_id=call_id)]
        ),
        ModelRequest(
            parts=[
                ToolReturnPart(
                    tool_name="query", content=tool_output, tool_call_id=call_id
                )
            ]
        ),
        ModelResponse(parts=[TextPart(content=f"answer to {question}")]),
    ]


def _history(turns: int, output_tokens: int) -> list[ModelRequest | ModelResponse]:
    blob = "result " * output_tokens
    messages: list[ModelRequest | ModelResponse] = []
    for index in range(turns):
        messages.extend(_turn(f"q{index}", blob))
    return messages


def _prunable_history() -> list[ModelRequest | ModelResponse]:
    messages = _history(turns=30, output_tokens=4_000)
    candidates, recoverable = _prunable_candidates(
        messages, DEFAULT_PROTECT_RECENT_TOKENS
    )
    assert candidates
    assert recoverable >= DEFAULT_MINIMUM_RECOVERED_TOKENS
    return messages


def test_prune_report_counts_parts_savings_and_decline() -> None:
    # Pruned history reports exact net token savings and placeholder count.
    messages = _prunable_history()
    before = sum(
        count_tokens(part.content)
        for msg in messages
        for part in msg.parts
        if isinstance(part, ToolReturnPart) and isinstance(part.content, str)
    )
    pruned = prune_old_tool_results(messages)
    report = describe_prune(messages, pruned)
    after = sum(
        count_tokens(part.content)
        for msg in pruned
        for part in msg.parts
        if isinstance(part, ToolReturnPart) and isinstance(part.content, str)
    )
    placeholders = sum(
        1
        for msg in pruned
        for part in msg.parts
        if getattr(part, "content", None) == PRUNED_PLACEHOLDER
    )
    assert isinstance(report, PruneReport)
    assert report.pruned is True
    assert report.dropped_parts == placeholders > 0
    assert report.recovered_tokens == before - after > 0

    # Below-floor history returns the same object and reports pruned=False.
    small = _history(turns=4, output_tokens=10)
    unchanged = prune_old_tool_results(small)
    assert unchanged is small
    declined = describe_prune(small, unchanged)
    assert (declined.pruned, declined.dropped_parts, declined.recovered_tokens) == (
        False,
        0,
        0,
    )

    # Many tiny results plus large ones never yield negative recovered_tokens.
    mixed: list[ModelRequest | ModelResponse] = []
    for index in range(5_000):
        mixed.extend(_turn(f"tiny{index}", "ok"))
    for index in range(30):
        mixed.extend(_turn(f"big{index}", "result " * 4_000))
    mixed_report = describe_prune(mixed, prune_old_tool_results(mixed))
    assert mixed_report.pruned is True
    assert mixed_report.recovered_tokens > 50_000

    # Two prunable ToolReturnParts in one message both prune and count as 2 parts.
    blob = "result " * 4_000
    pair = ModelRequest(
        parts=[
            ToolReturnPart(tool_name="query", content=blob, tool_call_id="a"),
            ToolReturnPart(tool_name="query", content=blob, tool_call_id="b"),
        ]
    )
    two_part = [pair, *_history(turns=30, output_tokens=4_000)]
    pruned_two = prune_old_tool_results(two_part)
    first_replaced = [
        p
        for p in pruned_two[0].parts
        if getattr(p, "content", None) == PRUNED_PLACEHOLDER
    ]
    assert len(first_replaced) == 2
    assert describe_prune(two_part, pruned_two).dropped_parts >= 2


def test_tiny_results_skipped_and_opt_out_returns_same_object() -> None:
    floor = count_tokens(PRUNED_PLACEHOLDER)
    assert floor > 0

    # Tiny old result stays untouched while large ones prune; candidates exceed placeholder size.
    history = [*_turn("tiny", "ok"), *_history(3, 30_000)]
    candidates, recoverable = _prunable_candidates(history, 40_000)
    assert recoverable > 0
    for msg_idx, part_idx in candidates:
        assert _content_tokens(history[msg_idx].parts[part_idx]) > floor

    pruned = prune_old_tool_results(history)
    assert pruned[2].parts[0].content == "ok"
    replaced = sum(
        1
        for msg in pruned
        for part in getattr(msg, "parts", [])
        if getattr(part, "content", None) == PRUNED_PLACEHOLDER
    )
    assert replaced >= 1

    # Opt-out returns same list untouched even when history would otherwise prune.
    prunable = _prunable_history()
    assert describe_prune(
        prunable, prune_old_tool_results(prunable, enabled=True)
    ).pruned
    disabled = prune_old_tool_results(prunable, enabled=False)
    assert disabled is prunable
    assert not any(
        getattr(p, "content", None) == PRUNED_PLACEHOLDER
        for m in disabled
        for p in m.parts
    )


def test_opt_out_env_var_and_notice_alias(monkeypatch: pytest.MonkeyPatch) -> None:
    alias = AppConfig.model_fields["CONTEXT_COMPACTION_ENABLED"].validation_alias
    assert isinstance(alias, str)
    assert alias in cli_cs.COMPACTION_NOTICE

    def _cfg(value: str | None) -> AppConfig:
        for name in (
            "CGR_CONTEXT_COMPACTION_ENABLED",
            "cgr_context_compaction_enabled",
        ):
            monkeypatch.delenv(name, raising=False)
        if value is not None:
            monkeypatch.setenv("CGR_CONTEXT_COMPACTION_ENABLED", value)
        return AppConfig(_env_file=None)

    assert _cfg(None).CONTEXT_COMPACTION_ENABLED is True
    for falsy in ("false", "False", "0", "no"):
        assert _cfg(falsy).CONTEXT_COMPACTION_ENABLED is False
    for truthy in ("true", "True", "1", "yes"):
        assert _cfg(truthy).CONTEXT_COMPACTION_ENABLED is True


def test_compact_context_if_needed_runtime_gates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    critical = cli_cs.TOKEN_THRESHOLD_CRITICAL

    def _run(
        history: list[ModelRequest | ModelResponse],
        pct: float,
        *,
        enabled: bool,
    ) -> tuple[bool, str]:
        monkeypatch.setattr(
            main_module.settings, "CONTEXT_COMPACTION_ENABLED", enabled, raising=False
        )
        ctx = AppContext()
        printed: list[str] = []
        monkeypatch.setattr(
            ctx.console, "print", lambda *a, **k: printed.append(str(a[0]))
        )
        before = [getattr(p, "content", None) for m in history for p in m.parts]
        main_module._compact_context_if_needed(history, pct, ctx)
        after = [getattr(p, "content", None) for m in history for p in m.parts]
        return any(b != a for b, a in zip(before, after, strict=True)), "\n".join(
            printed
        )

    # Below threshold: untouched and silent.
    changed, printed = _run(_prunable_history(), critical - 1, enabled=True)
    assert not changed
    assert printed == ""

    # At threshold: prunes in place and announces exact counts.
    hist = _prunable_history()
    snapshot = list(hist)
    changed, printed = _run(hist, critical, enabled=True)
    expected = describe_prune(snapshot, hist)
    assert changed
    assert expected.pruned
    assert str(expected.dropped_parts) in printed
    assert (
        f"{expected.recovered_tokens:,}" in printed
        or str(expected.recovered_tokens) in printed
    )

    # Opted out above threshold: untouched, silent, and skips pruner & describe_prune entirely.
    def _boom(*_a: object, **_kw: object) -> None:
        raise AssertionError("should not be called")

    with monkeypatch.context() as mp:
        mp.setattr(main_module, "prune_old_tool_results", _boom)
        mp.setattr(main_module, "describe_prune", _boom)
        changed_off, printed_off = _run(
            _prunable_history(), critical + 10, enabled=False
        )
    assert not changed_off
    assert printed_off == ""

    # Declined prune (below recovery floor) skips describe_prune walk completely.
    with monkeypatch.context() as mp:
        mp.setattr(main_module, "describe_prune", _boom)
        changed_small, printed_small = _run(
            _history(turns=2, output_tokens=10), critical + 10, enabled=True
        )
    assert not changed_small
    assert printed_small == ""
