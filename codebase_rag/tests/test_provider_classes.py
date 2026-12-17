from __future__ import annotations

from unittest.mock import MagicMock, patch

import httpx
import pytest
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.models.google import GoogleModel

from codebase_rag.config import ModelConfig, settings
from codebase_rag.constants import (
    ENV_MINIMAX_API_KEY,
    MODEL_CONTEXT_WINDOWS,
    GoogleProviderType,
    Provider,
)
from codebase_rag.providers.base import (
    AnthropicProvider,
    AzureOpenAIProvider,
    GoogleProvider,
    MiniMaxProvider,
    ModelProvider,
    OllamaProvider,
    OpenAIProvider,
    check_litellm_proxy_running,
    get_provider,
    get_provider_from_config,
    list_providers,
    register_provider,
    strip_v1_suffix,
)
from codebase_rag.providers.litellm import LiteLLMProvider


def test_provider_registry_and_custom_registration() -> None:
    assert {
        Provider.GOOGLE,
        Provider.OPENAI,
        Provider.OLLAMA,
        Provider.ANTHROPIC,
        Provider.AZURE,
        Provider.LITELLM_PROXY,
        Provider.MINIMAX,
    } <= set(list_providers())

    assert isinstance(
        get_provider(
            Provider.GOOGLE, api_key="k", provider_type=GoogleProviderType.GLA
        ),
        GoogleProvider,
    )
    assert isinstance(get_provider(Provider.OPENAI, api_key="k"), OpenAIProvider)
    assert isinstance(
        get_provider(Provider.OLLAMA, endpoint="http://localhost:11434/v1"),
        OllamaProvider,
    )
    assert isinstance(get_provider(Provider.ANTHROPIC, api_key="k"), AnthropicProvider)
    assert isinstance(
        get_provider(
            Provider.AZURE, api_key="k", endpoint="https://r.openai.azure.com"
        ),
        AzureOpenAIProvider,
    )
    assert isinstance(get_provider(Provider.MINIMAX, api_key="k"), MiniMaxProvider)
    assert isinstance(
        get_provider(
            Provider.LITELLM_PROXY, api_key="k", endpoint="http://localhost:4000/v1"
        ),
        LiteLLMProvider,
    )

    with pytest.raises(ValueError, match="Unknown provider 'invalid_provider'"):
        get_provider("invalid_provider")

    class CustomProvider(ModelProvider):
        @property
        def provider_name(self) -> Provider:
            return Provider.GOOGLE

        def validate_config(self) -> None:
            pass

        def create_model(self, model_id: str, **kwargs: str | int | None):
            return MagicMock(spec=GoogleModel)

    register_provider("custom", CustomProvider)
    assert isinstance(get_provider("custom"), CustomProvider)


def test_google_provider_validation_precedence_and_model_creation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "env-key")
    gla = GoogleProvider(
        api_key="explicit-key",
        provider_type=GoogleProviderType.GLA,
        thinking_budget=5000,
    )
    assert gla.api_key == "explicit-key"
    assert gla.thinking_budget == 5000
    gla.validate_config()

    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    _target = GoogleProvider(provider_type=GoogleProviderType.GLA)
    with pytest.raises(ValueError, match="Gemini GLA provider requires api_key"):
        _target.validate_config()
    _target = GoogleProvider(provider_type=GoogleProviderType.VERTEX)
    with pytest.raises(ValueError, match="Gemini Vertex provider requires project_id"):
        _target.validate_config()

    with (
        patch("pydantic_ai.providers.google.GoogleProvider"),
        patch("pydantic_ai.models.google.GoogleModel") as mock_gm,
    ):
        GoogleProvider(api_key="k", provider_type=GoogleProviderType.GLA).create_model(
            "gemini-2.5-pro"
        )
        s = mock_gm.call_args.kwargs["settings"]
        assert s["max_tokens"] == settings.MODEL_MAX_TOKENS
        assert "google_thinking_config" not in s

    with (
        patch("pydantic_ai.providers.google.GoogleProvider"),
        patch("pydantic_ai.models.google.GoogleModel") as mock_gm,
        patch("pydantic_ai.models.google.GoogleModelSettings") as mock_ms,
    ):
        gla.create_model("gemini-2.0-flash-thinking-exp")
        mock_ms.assert_called_once_with(max_tokens=settings.MODEL_MAX_TOKENS)
        mock_ms.return_value.__setitem__.assert_called_once_with(
            "google_thinking_config", {"thinking_budget": 5000}
        )

    with (
        patch("pydantic_ai.providers.google_cloud.GoogleCloudProvider") as mock_cloud,
        patch("pydantic_ai.models.google.GoogleModel") as mock_gm,
    ):
        vertex = GoogleProvider(
            provider_type=GoogleProviderType.VERTEX,
            project_id="p",
            region="us-central1",
        )
        vertex.validate_config()
        vertex.create_model("gemini-2.5-pro")
        mock_cloud.assert_called_once_with(
            project="p", location="us-central1", credentials=None
        )
        mock_gm.assert_called_once_with(
            "gemini-2.5-pro",
            provider=mock_cloud.return_value,
            settings={"max_tokens": settings.MODEL_MAX_TOKENS},
        )


def test_openai_and_azure_providers() -> None:
    with pytest.raises(ValueError, match="OpenAI provider requires api_key"):
        OpenAIProvider().validate_config()
    with (
        patch("pydantic_ai.providers.openai.OpenAIProvider") as mock_op,
        patch("pydantic_ai.models.openai.OpenAIResponsesModel") as mock_om,
    ):
        p = OpenAIProvider(api_key="sk-test")
        p.validate_config()
        p.create_model("gpt-4o")
        mock_op.assert_called_once_with(
            api_key="sk-test", base_url="https://api.openai.com/v1"
        )
        mock_om.assert_called_once_with("gpt-4o", provider=mock_op.return_value)

    _target = AzureOpenAIProvider(endpoint="https://r.openai.azure.com")
    with pytest.raises(ValueError, match="Azure OpenAI provider requires api_key"):
        _target.validate_config()
    _target = AzureOpenAIProvider(api_key="k")
    with pytest.raises(ValueError, match="Azure OpenAI provider requires endpoint"):
        _target.validate_config()
    with patch.dict(
        "os.environ",
        {"AZURE_API_KEY": "ek", "AZURE_OPENAI_ENDPOINT": "https://e.openai.azure.com"},
    ):
        az = AzureOpenAIProvider()
        assert az.api_key == "ek"
        assert az.endpoint == "https://e.openai.azure.com"
    with (
        patch("pydantic_ai.providers.azure.AzureProvider") as mock_ap,
        patch("pydantic_ai.models.openai.OpenAIChatModel") as mock_cm,
    ):
        AzureOpenAIProvider(
            api_key="ak", endpoint="https://r.openai.azure.com"
        ).create_model("gpt-4o")
        mock_ap.assert_called_once_with(
            api_key="ak", azure_endpoint="https://r.openai.azure.com", api_version=None
        )
        mock_cm.assert_called_once_with("gpt-4o", provider=mock_ap.return_value)


def test_anthropic_and_minimax_providers_and_context_windows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(ENV_MINIMAX_API_KEY, raising=False)
    with pytest.raises(ValueError, match="Anthropic provider requires api_key"):
        AnthropicProvider().validate_config()
    with patch.dict("os.environ", {"ANTHROPIC_API_KEY": "ant-env"}):
        assert AnthropicProvider().api_key == "ant-env"

    with (
        patch("pydantic_ai.providers.anthropic.AnthropicProvider"),
        patch("pydantic_ai.models.anthropic.AnthropicModel") as mock_am,
    ):
        AnthropicProvider(api_key="sk-ant").create_model("claude-opus-4-7")
        s = mock_am.call_args.kwargs["settings"]
        assert s["anthropic_cache_instructions"] is True
        assert s["anthropic_cache_tool_definitions"] is True
        assert s["anthropic_cache_messages"] is True

    with pytest.raises(ValueError, match="MiniMax provider requires api_key"):
        MiniMaxProvider().validate_config()
    with patch.dict("os.environ", {ENV_MINIMAX_API_KEY: "mm-env"}):
        assert MiniMaxProvider().api_key == "mm-env"
    assert (
        MiniMaxProvider(api_key="k", endpoint=None).endpoint
        == "https://api.minimax.io/v1"
    )

    with (
        patch("pydantic_ai.providers.openai.OpenAIProvider") as mock_op,
        patch("pydantic_ai.models.openai.OpenAIChatModel") as mock_cm,
    ):
        MiniMaxProvider(api_key="mm").create_model("MiniMax-M3")
        mock_op.assert_called_once_with(
            api_key="mm", base_url="https://api.minimax.io/v1"
        )
        mock_cm.assert_called_once()

    with (
        patch("pydantic_ai.providers.anthropic.AnthropicProvider") as mock_ap,
        patch("pydantic_ai.models.anthropic.AnthropicModel") as mock_am,
    ):
        mock_am.return_value = MagicMock(spec=AnthropicModel)
        MiniMaxProvider(
            api_key="mm", endpoint="https://api.minimaxi.com/anthropic"
        ).create_model("MiniMax-M2.7")
        mock_ap.assert_called_once_with(
            api_key="mm", base_url="https://api.minimaxi.com/anthropic"
        )
        assert mock_am.call_args.kwargs["settings"]["max_tokens"] > 0

    for model_id, window in (
        ("claude-opus-5", 1_000_000),
        ("claude-sonnet-5", 1_000_000),
        ("claude-opus-4-7", 1_000_000),
        ("claude-haiku-4-5", 200_000),
        ("MiniMax-M4", 1_000_000),
        ("MiniMax-M3.1-Flash", 1_000_000),
        ("MiniMax-M3", 1_000_000),
        ("MiniMax-M2.7", 204_800),
    ):
        assert MODEL_CONTEXT_WINDOWS[model_id] == window, model_id


def test_ollama_and_litellm_validation_and_model_creation() -> None:
    p = get_provider_from_config(
        ModelConfig(provider=Provider.LITELLM_PROXY, model_id="gpt-4o")
    )
    assert isinstance(p, LiteLLMProvider)
    assert p.endpoint == "http://localhost:4000/v1"

    with patch("httpx.Client") as mock_client:
        get = mock_client.return_value.__enter__.return_value.get
        get.return_value = MagicMock(status_code=200)
        OllamaProvider().validate_config()
        LiteLLMProvider(
            api_key="sk", endpoint="http://litellm:4000/v1"
        ).validate_config()

        # LiteLLM 401 on /health falls back to /v1/models.
        get.side_effect = [MagicMock(status_code=401), MagicMock(status_code=200)]
        LiteLLMProvider(
            api_key="sk", endpoint="http://litellm:4000/v1"
        ).validate_config()

        # 404 and ConnectError fail validation.
        get.side_effect = None
        get.return_value = MagicMock(status_code=404)
        with pytest.raises(ValueError, match="Ollama server not responding"):
            OllamaProvider().validate_config()
        _target = LiteLLMProvider(endpoint="http://litellm:4000/v1")
        with pytest.raises(ValueError, match="LiteLLM proxy server not responding"):
            _target.validate_config()

        get.side_effect = httpx.ConnectError("down")
        with pytest.raises(ValueError, match="Ollama server not responding"):
            OllamaProvider().validate_config()
        _target = LiteLLMProvider(endpoint="http://litellm:4000/v1")
        with pytest.raises(ValueError, match="LiteLLM proxy server not responding"):
            _target.validate_config()

    with (
        patch("pydantic_ai.providers.openai.OpenAIProvider") as mock_op,
        patch("pydantic_ai.models.openai.OpenAIChatModel"),
        patch.object(OllamaProvider, "validate_config"),
    ):
        OllamaProvider().create_model("llama3.2")
        mock_op.assert_called_once_with(
            api_key="ollama", base_url="http://localhost:11434/v1"
        )

    with (
        patch("pydantic_ai.providers.litellm.LiteLLMProvider") as mock_lp,
        patch("pydantic_ai.models.openai.OpenAIChatModel") as mock_cm,
        patch("httpx.Client") as mock_client,
    ):
        mock_client.return_value.__enter__.return_value.get.return_value = MagicMock(
            status_code=200
        )
        LiteLLMProvider(api_key="sk", endpoint="http://litellm:4000/v1").create_model(
            "openai/gpt-4o"
        )
        mock_lp.assert_called_once_with(api_key="sk", api_base="http://litellm:4000/v1")
        mock_cm.assert_called_once_with("openai/gpt-4o", provider=mock_lp.return_value)


def test_v1_suffix_stripping_and_health_check_urls() -> None:
    cases = (
        ("http://host:4001/v1", "http://host:4001"),
        ("http://host:4000/v1", "http://host:4000"),
        ("http://llmdev/v1", "http://llmdev"),
        ("http://node1/v1", "http://node1"),
        ("http://host:4001/v1/", "http://host:4001"),
        ("http://host:4001", "http://host:4001"),
        ("http://host:4001/", "http://host:4001"),
    )
    for endpoint, expected in cases:
        assert strip_v1_suffix(endpoint) == expected
        with patch("httpx.Client") as mock_client:
            get = mock_client.return_value.__enter__.return_value.get
            get.return_value = MagicMock(status_code=200)
            OllamaProvider(endpoint=endpoint).validate_config()
            get.assert_called_once_with(f"{expected}/api/tags")

            get.reset_mock()
            LiteLLMProvider(endpoint=endpoint).validate_config()
            get.assert_called_once_with(f"{expected}/health", headers={})

            get.reset_mock()
            get.side_effect = [MagicMock(status_code=401), MagicMock(status_code=200)]
            assert check_litellm_proxy_running(endpoint, api_key="sk-test")
            headers = {"Authorization": "Bearer sk-test"}
            assert get.call_args_list == [
                ((f"{expected}/health",), {"headers": headers}),
                ((f"{expected}/v1/models",), {"headers": headers}),
            ]
