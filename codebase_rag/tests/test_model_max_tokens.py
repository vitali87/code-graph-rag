"""The model's output budget must be set explicitly and clamped for retired models (#1498)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from codebase_rag import constants as cs
from codebase_rag.config import AppConfig, settings
from codebase_rag.providers import base


def _declared_default() -> int:
    default = AppConfig.model_fields["MODEL_MAX_TOKENS"].default
    assert isinstance(default, int)
    return default


def test_setting_bounds_and_validation() -> None:
    default = _declared_default()
    assert 4096 < default <= 8192
    for bad in (0, -1):
        with pytest.raises(ValidationError, match="MODEL_MAX_TOKENS"):
            AppConfig(MODEL_MAX_TOKENS=bad)


def test_providers_carry_max_tokens_and_preserve_flags(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Anthropic raises default to 16k for modern models, keeps explicit user budget & claude-3 default, keeps cache flags.
    with monkeypatch.context() as mp:
        mp.setattr(base, "settings", AppConfig.model_construct())
        modern = base.AnthropicProvider(api_key="k").create_model("claude-x")
        assert (
            modern.settings is not None and modern.settings.get("max_tokens") == 16_000
        )
        for flag in (
            "anthropic_cache_instructions",
            "anthropic_cache_tool_definitions",
            "anthropic_cache_messages",
        ):
            assert modern.settings.get(flag) is True, flag

        c3 = base.AnthropicProvider(api_key="k").create_model(
            "claude-3-7-sonnet-latest"
        )
        assert (
            c3.settings is not None
            and c3.settings.get("max_tokens") == _declared_default()
        )

        mp.setattr(base, "settings", AppConfig.model_construct(MODEL_MAX_TOKENS=4000))
        explicit = base.AnthropicProvider(api_key="k").create_model("claude-x")
        assert (
            explicit.settings is not None
            and explicit.settings.get("max_tokens") == 4000
        )

    # Google & MiniMax Anthropic-compatible endpoints carry max_tokens; Google keeps thinking_budget.
    expected = AppConfig().MODEL_MAX_TOKENS
    g_plain = base.GoogleProvider(api_key="k").create_model("gemini-x")
    assert (
        g_plain.settings is not None and g_plain.settings.get("max_tokens") == expected
    )
    g_think = base.GoogleProvider(api_key="k", thinking_budget=512).create_model(
        "gemini-x"
    )
    assert (
        g_think.settings is not None and g_think.settings.get("max_tokens") == expected
    )
    assert g_think.settings.get("google_thinking_config") == {"thinking_budget": 512}

    mm = base.MiniMaxProvider(
        api_key="k", endpoint=f"https://api.minimax.io{cs.MINIMAX_ANTHROPIC_SDK_PATH}"
    ).create_model("MiniMax-M2")
    assert mm.settings is not None and mm.settings.get("max_tokens") == expected


def test_retired_models_clamped_and_small_budget_kept(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for model_id in ("claude-3-haiku-20240307", "anthropic:claude-3-haiku-20240307"):
        m = base.AnthropicProvider(api_key="k").create_model(model_id)
        assert (
            m.settings is not None
            and m.settings.get("max_tokens") == cs.DEFAULT_MAX_OUTPUT_TOKENS
        )

    with monkeypatch.context() as mp:
        mp.setattr(base, "settings", AppConfig.model_construct(MODEL_MAX_TOKENS=12_000))
        cur = base.AnthropicProvider(api_key="k").create_model("claude-sonnet-5")
        assert cur.settings is not None and cur.settings.get("max_tokens") == 12_000

    with monkeypatch.context() as mp:
        mp.setattr(settings, "MODEL_MAX_TOKENS", 1024, raising=False)
        assert base._output_budget("claude-3-haiku-20240307") == 1024
