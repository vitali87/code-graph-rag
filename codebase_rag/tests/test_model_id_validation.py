"""Mistyped model IDs fail at startup with suggestions; open model spaces stay ungated (#1492)."""

from __future__ import annotations

import pytest
from pydantic_ai.models import known_model_names

from codebase_rag import constants as cs
from codebase_rag.config import ModelConfig
from codebase_rag.main import _validate_provider_config
from codebase_rag.providers.base import validate_model_id


def _config(provider: str, model_id: str, **extra: object) -> ModelConfig:
    return ModelConfig(
        provider=provider, model_id=model_id, api_key="k", project_id="p", **extra
    )


def test_known_catalogues_reject_typos_with_suggestions_and_accept_valid_ids() -> None:
    # Reported typo rejected with focused near-miss suggestion regardless of provider case.
    for provider in ("anthropic", "Anthropic", "ANTHROPIC"):
        with pytest.raises(ValueError) as excinfo:
            validate_model_id(_config(provider, "opus-5"))
        msg = str(excinfo.value)
        assert "opus-5" in msg and "Did you mean" in msg and "claude-opus-5" in msg
        assert msg.count("claude-") <= 3
        validate_model_id(_config(provider, "claude-opus-5"))

    # Valid models across Anthropic, OpenAI, and split `openai-chat` catalogues pass.
    for provider, model_id in [
        (cs.Provider.ANTHROPIC, "claude-opus-5"),
        (cs.Provider.ANTHROPIC, "claude-opus-5-5"),
        (cs.Provider.ANTHROPIC, "claude-haiku-4-5"),
        (cs.Provider.OPENAI, "gpt-4o"),
        (cs.Provider.OPENAI, "gpt-4o-search-preview"),
        (cs.Provider.OPENAI, "gpt-4o-mini-search-preview"),
        (cs.Provider.OPENAI, "gpt-3.5-turbo-16k"),
    ]:
        validate_model_id(_config(provider, model_id))

    with pytest.raises(ValueError):
        validate_model_id(_config(cs.Provider.OPENAI, "gpt4o"))


def test_open_model_spaces_custom_endpoints_and_vertex_garden_not_gated() -> None:
    # Ollama catalogue is absent from pydantic-ai, so arbitrary local names pass.
    assert [n for n in known_model_names() if n.startswith("ollama")] == []
    for model_id in ("llama3", "qwen2.5-coder:7b", "some-locally-pulled-model"):
        validate_model_id(_config(cs.Provider.OLLAMA, model_id))

    # Custom OpenAI-compatible endpoint is open; default OpenAI endpoint stays gated.
    validate_model_id(
        _config(
            cs.Provider.OPENAI,
            "Qwen2.5-Coder-32B-Instruct",
            endpoint="http://localhost:8000/v1",
        )
    )
    with pytest.raises(ValueError):
        validate_model_id(
            _config(
                cs.Provider.OPENAI,
                "Qwen2.5-Coder-32B-Instruct",
                endpoint=cs.OPENAI_DEFAULT_ENDPOINT,
            )
        )

    # Vertex Model Garden ids pass; Google GLA remains gated.
    for model_id in (
        "meta/llama-3.3-70b-instruct-maas",
        "publishers/anthropic/models/claude-sonnet-4-5",
    ):
        validate_model_id(
            _config(
                cs.Provider.GOOGLE, model_id, provider_type=cs.GoogleProviderType.VERTEX
            )
        )
    with pytest.raises(ValueError):
        validate_model_id(
            _config(
                cs.Provider.GOOGLE,
                "gemini-not-a-real-model",
                provider_type=cs.GoogleProviderType.GLA,
            )
        )


def test_startup_wiring_validates_model_id() -> None:
    with pytest.raises(ValueError, match="opus-5"):
        _validate_provider_config(
            cs.ModelRole.ORCHESTRATOR, _config(cs.Provider.ANTHROPIC, "opus-5")
        )
    _validate_provider_config(
        cs.ModelRole.ORCHESTRATOR, _config(cs.Provider.ANTHROPIC, "claude-opus-5")
    )
