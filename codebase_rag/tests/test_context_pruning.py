"""Conversation compaction, stage one: oldest-first tool result pruning (issue #1500)."""

from __future__ import annotations

import ast
from pathlib import Path

from pydantic_ai.messages import (
    LoadCapabilityReturnPart,
    ModelRequest,
    ModelResponse,
    NativeToolSearchReturnPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    ToolSearchReturnPart,
    UserPromptPart,
)

from codebase_rag.context_pruning import PRUNED_PLACEHOLDER, prune_old_tool_results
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


def _tool_contents(messages: list[ModelRequest | ModelResponse]) -> list[str]:
    return [
        str(p.content)
        for m in messages
        for p in m.parts
        if isinstance(p, ToolReturnPart)
    ]


def test_pruning_oldest_first_preserves_dialogue_ids_floor_and_idempotence() -> None:
    history = _turn("first", "OLD RESULT " * 500) + _turn("second", "NEW RESULT " * 500)
    calls_before = [
        p.tool_call_id for m in history for p in m.parts if isinstance(p, ToolCallPart)
    ]
    returns_before = [
        p.tool_call_id
        for m in history
        for p in m.parts
        if isinstance(p, ToolReturnPart)
    ]
    tokens_before = sum(count_tokens(c) for c in _tool_contents(history))

    pruned = prune_old_tool_results(
        history, protect_recent_tokens=100, minimum_recovered_tokens=1
    )
    contents = _tool_contents(pruned)
    assert contents[0] == PRUNED_PLACEHOLDER
    assert "NEW RESULT" in contents[-1]
    assert sum(count_tokens(c) for c in contents) < tokens_before

    # Dialogue, message count, and call/return pairing remain intact.
    assert len(pruned) == len(history)
    assert [
        str(p.content) for m in pruned for p in m.parts if isinstance(p, UserPromptPart)
    ] == ["first", "second"]
    assert [
        str(p.content) for m in pruned for p in m.parts if isinstance(p, TextPart)
    ] == ["answer to first", "answer to second"]
    calls_after = [
        p.tool_call_id for m in pruned for p in m.parts if isinstance(p, ToolCallPart)
    ]
    returns_after = [
        p.tool_call_id for m in pruned for p in m.parts if isinstance(p, ToolReturnPart)
    ]
    assert calls_after == calls_before
    assert returns_after == returns_before
    assert sorted(calls_after) == sorted(returns_after)

    # Idempotence: repeated passes return the exact same object without recounting placeholders.
    for _ in range(3):
        assert (
            prune_old_tool_results(
                pruned, protect_recent_tokens=100, minimum_recovered_tokens=1
            )
            is pruned
        )

    # Earlier placeholder does not consume the protected window.
    h_ph = _turn("first", "KEPT RESULT " * 200) + _turn("second", PRUNED_PLACEHOLDER)
    assert (
        "KEPT RESULT"
        in _tool_contents(
            prune_old_tool_results(
                h_ph, protect_recent_tokens=1, minimum_recovered_tokens=1
            )
        )[0]
    )

    # Below-floor history, net-vs-gross boundary, and no-tool history remain unchanged.
    tiny = _turn("first", "tiny") + _turn("second", "tiny")
    assert _tool_contents(
        prune_old_tool_results(
            tiny, protect_recent_tokens=0, minimum_recovered_tokens=20_000
        )
    ) == ["tiny", "tiny"]

    gross_h = [
        ModelRequest(parts=[UserPromptPart(content="q")]),
        ModelResponse(parts=[ToolCallPart(tool_name="t", args={}, tool_call_id="c-1")]),
        ModelRequest(
            parts=[
                ToolReturnPart(tool_name="t", content="OLD " * 40, tool_call_id="c-1")
            ]
        ),
    ]
    gross = count_tokens("OLD " * 40)
    assert gross > count_tokens(PRUNED_PLACEHOLDER)
    assert _tool_contents(
        prune_old_tool_results(
            gross_h, protect_recent_tokens=0, minimum_recovered_tokens=gross
        )
    ) == ["OLD " * 40]

    no_tools = [
        ModelRequest(parts=[UserPromptPart(content="hello")]),
        ModelResponse(parts=[TextPart(content="hi")]),
    ]
    assert len(prune_old_tool_results(no_tools, protect_recent_tokens=0)) == len(
        no_tools
    )


def test_structured_and_non_string_tool_results_preserved_while_text_prunes() -> None:
    structured_parts = [
        (
            ToolSearchReturnPart(
                tool_name="search",
                content={"discovered_tools": [], "message": "ok"},
                tool_call_id="c1",
            ),
            "discovered_tools",
        ),
        (
            NativeToolSearchReturnPart(
                tool_name="search",
                content={"discovered_tools": [], "message": "ok"},
                tool_call_id="c2",
            ),
            "discovered_tools",
        ),
        (
            LoadCapabilityReturnPart(
                tool_name="load", content={"instructions": "do it"}, tool_call_id="c3"
            ),
            "instructions",
        ),
    ]
    for part, accessor in structured_parts:
        history = [
            ModelRequest(parts=[UserPromptPart(content="q")]),
            ModelResponse(
                parts=[ToolCallPart(tool_name="t", args={}, tool_call_id="c-big")]
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name="t", content="BIG " * 5000, tool_call_id="c-big"
                    ),
                    part,
                ]
            ),
        ]
        pruned = prune_old_tool_results(
            history, protect_recent_tokens=0, minimum_recovered_tokens=1
        )
        survivor = next(p for m in pruned for p in m.parts if type(p) is type(part))
        assert survivor.content == part.content
        getattr(survivor, accessor)
        plain = next(p for m in pruned for p in m.parts if type(p) is ToolReturnPart)
        assert plain.content == PRUNED_PLACEHOLDER

    for content in (
        {"rows": [1, 2, 3], "total": 3},
        [{"path": "a.py"}, {"path": "b.py"}],
    ):
        history = [
            ModelRequest(parts=[UserPromptPart(content="q")]),
            ModelResponse(
                parts=[ToolCallPart(tool_name="t", args={}, tool_call_id="c-big")]
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name="t", content="BIG " * 5000, tool_call_id="c-big"
                    ),
                    ToolReturnPart(
                        tool_name="structured", content=content, tool_call_id="c-struct"
                    ),
                ]
            ),
        ]
        pruned = prune_old_tool_results(
            history, protect_recent_tokens=0, minimum_recovered_tokens=1
        )
        survivor = next(
            p
            for m in pruned
            for p in m.parts
            if isinstance(p, ToolReturnPart) and p.tool_call_id == "c-struct"
        )
        plain = next(
            p
            for m in pruned
            for p in m.parts
            if isinstance(p, ToolReturnPart) and p.tool_call_id == "c-big"
        )
        assert survivor.content == content
        assert plain.content == PRUNED_PLACEHOLDER


def test_the_call_site_prunes_the_callers_list_and_precedes_the_counter() -> None:
    tree = ast.parse(
        (Path(__file__).resolve().parents[1] / "main.py").read_text(encoding="utf-8")
    )
    prune_result_names = {
        node.targets[0].id
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
        and node.value.func.id == "prune_old_tool_results"
    }
    slice_assignments = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(
            isinstance(t, ast.Subscript)
            and isinstance(t.value, ast.Name)
            and t.value.id == "message_history"
            and isinstance(t.slice, ast.Slice)
            for t in node.targets
        )
        and (
            (
                isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Name)
                and node.value.func.id == "prune_old_tool_results"
            )
            or (
                isinstance(node.value, ast.Name) and node.value.id in prune_result_names
            )
        )
    ]
    spawn_lines = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_spawn_context_refresh"
        and any(
            isinstance(a, ast.Call)
            and isinstance(a.func, ast.Name)
            and a.func.id == "list"
            for a in node.args
        )
    ]
    assert slice_assignments
    assert spawn_lines
    assert min(a.lineno for a in slice_assignments) < max(spawn_lines)
