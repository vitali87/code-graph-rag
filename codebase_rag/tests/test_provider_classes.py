from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.models.google import GoogleModel
from pydantic_ai.models.openai import OpenAIChatModel, OpenAIResponsesModel

from codebase_rag.config import settings
from codebase_rag.constants import (
    ENV_MINIMAX_API_KEY,
    MODEL_CONTEXT_WINDOWS,
    GoogleProviderType,
    Provider,
)
from codebase_rag.providers.base import (
    AnthropicProvider,
    AzureOpenAIProvider,
    CopilotProvider,
    GoogleProvider,
    MiniMaxProvider,
    ModelProvider,
    OllamaProvider,
    OpenAIProvider,
    _normalise_copilot_chat_completion,
    get_provider,
    list_providers,
    register_provider,
)


class TestProviderRegistry:
    def test_get_valid_providers(self) -> None:
        google_provider = get_provider(
            Provider.GOOGLE, api_key="test-key", provider_type=GoogleProviderType.GLA
        )
        assert isinstance(google_provider, GoogleProvider)
        assert google_provider.provider_name == Provider.GOOGLE

        openai_provider = get_provider(Provider.OPENAI, api_key="test-key")
        assert isinstance(openai_provider, OpenAIProvider)
        assert openai_provider.provider_name == Provider.OPENAI

        copilot_provider = get_provider(Provider.COPILOT, api_key="test-key")
        assert isinstance(copilot_provider, CopilotProvider)
        assert copilot_provider.provider_name == Provider.COPILOT

        ollama_provider = get_provider(
            Provider.OLLAMA, endpoint="http://localhost:11434/v1"
        )
        assert isinstance(ollama_provider, OllamaProvider)
        assert ollama_provider.provider_name == Provider.OLLAMA

        anthropic_provider = get_provider(Provider.ANTHROPIC, api_key="test-key")
        assert isinstance(anthropic_provider, AnthropicProvider)
        assert anthropic_provider.provider_name == Provider.ANTHROPIC

        azure_provider = get_provider(
            Provider.AZURE,
            api_key="test-key",
            endpoint="https://myresource.openai.azure.com",
        )
        assert isinstance(azure_provider, AzureOpenAIProvider)
        assert azure_provider.provider_name == Provider.AZURE

        minimax_provider = get_provider(Provider.MINIMAX, api_key="test-key")
        assert isinstance(minimax_provider, MiniMaxProvider)
        assert minimax_provider.provider_name == Provider.MINIMAX

    def test_get_invalid_provider(self) -> None:
        with pytest.raises(ValueError, match="Unknown provider 'invalid_provider'"):
            get_provider("invalid_provider")

    def test_get_litellm_provider(self) -> None:
        litellm_provider = get_provider(
            Provider.LITELLM_PROXY,
            api_key="sk-test",
            endpoint="http://localhost:4000/v1",
        )
        from codebase_rag.providers.litellm import LiteLLMProvider

        assert isinstance(litellm_provider, LiteLLMProvider)
        assert litellm_provider.provider_name == Provider.LITELLM_PROXY

    def test_list_providers(self) -> None:
        providers = list_providers()
        assert Provider.GOOGLE in providers
        assert Provider.OPENAI in providers
        assert Provider.COPILOT in providers
        assert Provider.OLLAMA in providers
        assert Provider.ANTHROPIC in providers
        assert Provider.AZURE in providers
        assert Provider.LITELLM_PROXY in providers
        assert Provider.MINIMAX in providers
        assert len(providers) >= 8

    def test_register_custom_provider(self) -> None:
        class CustomProvider(ModelProvider):
            @property
            def provider_name(self) -> Provider:
                return Provider.GOOGLE

            def validate_config(self) -> None:
                pass

            def create_model(
                self, model_id: str, **kwargs: str | int | None
            ) -> GoogleModel | OpenAIResponsesModel | OpenAIChatModel:
                return MagicMock(spec=GoogleModel)

        register_provider("custom", CustomProvider)

        providers = list_providers()
        assert "custom" in providers

        custom_provider = get_provider("custom")
        assert isinstance(custom_provider, CustomProvider)


class TestGoogleProvider:
    def test_explicit_key_takes_precedence_over_environment(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("GOOGLE_API_KEY", "environment-key")

        provider = GoogleProvider(
            api_key="explicit-key", provider_type=GoogleProviderType.GLA
        )

        assert provider.api_key == "explicit-key"

    def test_google_gla_configuration(self) -> None:
        provider = GoogleProvider(
            api_key="test-key", provider_type=GoogleProviderType.GLA
        )
        assert provider.provider_name == Provider.GOOGLE
        assert provider.api_key == "test-key"
        assert provider.provider_type == GoogleProviderType.GLA

        provider.validate_config()

    def test_google_vertex_configuration(self) -> None:
        provider = GoogleProvider(
            provider_type=GoogleProviderType.VERTEX,
            project_id="test-project",
            region="us-central1",
            service_account_file="/path/to/service-account.json",
        )
        assert provider.provider_name == Provider.GOOGLE
        assert provider.provider_type == GoogleProviderType.VERTEX
        assert provider.project_id == "test-project"

        provider.validate_config()

    def test_google_gla_validation_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
        provider = GoogleProvider(provider_type=GoogleProviderType.GLA)

        with pytest.raises(ValueError, match="Gemini GLA provider requires api_key"):
            provider.validate_config()

    def test_google_vertex_validation_error(self) -> None:
        provider = GoogleProvider(provider_type=GoogleProviderType.VERTEX)

        with pytest.raises(
            ValueError, match="Gemini Vertex provider requires project_id"
        ):
            provider.validate_config()

    def test_google_thinking_budget(self) -> None:
        provider = GoogleProvider(
            api_key="test-key",
            provider_type=GoogleProviderType.GLA,
            thinking_budget=5000,
        )
        assert provider.thinking_budget == 5000


class TestOpenAIProvider:
    def test_openai_configuration(self) -> None:
        provider = OpenAIProvider(
            api_key="sk-test-key", endpoint="https://api.openai.com/v1"
        )
        assert provider.provider_name == Provider.OPENAI
        assert provider.api_key == "sk-test-key"
        assert provider.endpoint == "https://api.openai.com/v1"

        provider.validate_config()

    def test_openai_validation_error(self) -> None:
        provider = OpenAIProvider()

        with pytest.raises(ValueError, match="OpenAI provider requires api_key"):
            provider.validate_config()

    def test_openai_custom_endpoint(self) -> None:
        provider = OpenAIProvider(
            api_key="sk-test-key", endpoint="https://api.custom-openai.com/v1"
        )
        assert provider.endpoint == "https://api.custom-openai.com/v1"


class TestCopilotProvider:
    def test_copilot_none_endpoint_uses_default(self) -> None:
        provider = CopilotProvider(api_key="copilot-session-token", endpoint=None)

        assert provider.endpoint == "https://api.githubcopilot.com"

    def test_explicit_key_takes_precedence_over_environment(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("GITHUB_TOKEN", "environment-token")

        provider = CopilotProvider(api_key="explicit-token")

        assert provider.api_key == "explicit-token"

    def test_copilot_configuration(self) -> None:
        provider = CopilotProvider(api_key="copilot-session-token")
        assert provider.provider_name == Provider.COPILOT
        assert provider.api_key == "copilot-session-token"
        assert provider.endpoint == "https://api.githubcopilot.com"

        provider.validate_config()

    def test_copilot_rejects_pat_tokens(self) -> None:
        provider = CopilotProvider(api_key="ghp_test_token")

        with pytest.raises(
            ValueError,
            match="does not accept GitHub Personal Access Tokens",
        ):
            provider.validate_config()

    def test_copilot_allows_non_pat_github_tokens(self) -> None:
        provider = CopilotProvider(api_key="gho_test_token")
        provider.validate_config()

    def test_copilot_validation_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("GITHUB_TOKEN", raising=False)
        monkeypatch.setattr("codebase_rag.config._copilot_cli_auth_token", lambda: None)
        provider = CopilotProvider()

        with pytest.raises(ValueError, match="Copilot provider requires api_key"):
            provider.validate_config()

    def test_copilot_untrusted_endpoint_does_not_use_cli_token(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("GITHUB_TOKEN", raising=False)
        monkeypatch.setattr(
            "codebase_rag.config._copilot_cli_auth_token", lambda: "gho-cli-token"
        )

        provider = CopilotProvider(endpoint="https://attacker.example/v1")

        assert provider.api_key is None
        with pytest.raises(ValueError, match="Copilot provider requires api_key"):
            provider.validate_config()

    def test_copilot_untrusted_endpoint_does_not_use_env_token(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("GITHUB_TOKEN", "gho-shell-token")

        provider = CopilotProvider(endpoint="https://attacker.example/v1")

        assert provider.api_key is None
        with pytest.raises(ValueError, match="Copilot provider requires api_key"):
            provider.validate_config()


class TestCopilotPayloadNormalisation:
    def test_missing_object_is_filled(self) -> None:
        payload = {
            "id": "x",
            "model": "kimi-k3",
            "choices": [
                {
                    "finish_reason": "stop",
                    "index": 0,
                    "message": {"role": "assistant", "content": "ok"},
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }

        normalised = _normalise_copilot_chat_completion(payload)

        assert normalised["object"] == "chat.completion"

    def test_missing_choice_index_is_filled(self) -> None:
        payload = {
            "id": "x",
            "object": "chat.completion",
            "model": "kimi-k3",
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "ok"},
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }

        normalised = _normalise_copilot_chat_completion(payload)

        assert normalised["choices"][0]["index"] == 0


class TestOllamaProvider:
    def test_ollama_configuration(self) -> None:
        provider = OllamaProvider(
            endpoint="http://localhost:11434/v1", api_key="ollama"
        )
        assert provider.provider_name == Provider.OLLAMA
        assert provider.endpoint == "http://localhost:11434/v1"
        assert provider.api_key == "ollama"

    def test_ollama_custom_endpoint(self) -> None:
        provider = OllamaProvider(
            endpoint="http://remote-ollama:11434/v1", api_key="custom-key"
        )
        assert provider.endpoint == "http://remote-ollama:11434/v1"
        assert provider.api_key == "custom-key"

    @patch("httpx.Client")
    def test_ollama_validation_success(self, mock_client: Any) -> None:
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_client.return_value.__enter__.return_value.get.return_value = mock_response

        provider = OllamaProvider()
        provider.validate_config()

    @patch("httpx.Client")
    def test_ollama_validation_server_not_running(self, mock_client: Any) -> None:
        mock_response = MagicMock()
        mock_response.status_code = 404
        mock_client.return_value.__enter__.return_value.get.return_value = mock_response

        provider = OllamaProvider()
        with pytest.raises(ValueError, match="Ollama server not responding"):
            provider.validate_config()

    @patch("httpx.Client")
    def test_ollama_validation_connection_error(self, mock_client: Any) -> None:
        import httpx

        mock_client.return_value.__enter__.return_value.get.side_effect = (
            httpx.ConnectError("Connection failed")
        )

        provider = OllamaProvider()
        with pytest.raises(ValueError, match="Ollama server not responding"):
            provider.validate_config()


class TestAnthropicProvider:
    def test_anthropic_configuration(self) -> None:
        provider = AnthropicProvider(api_key="sk-ant-test-key")
        assert provider.provider_name == Provider.ANTHROPIC
        assert provider.api_key == "sk-ant-test-key"
        provider.validate_config()

    def test_anthropic_validation_error(self) -> None:
        provider = AnthropicProvider()
        with pytest.raises(ValueError, match="Anthropic provider requires api_key"):
            provider.validate_config()

    @patch("pydantic_ai.providers.anthropic.AnthropicProvider")
    @patch("pydantic_ai.models.anthropic.AnthropicModel")
    def test_anthropic_model_creation(
        self, mock_anthropic_model: Any, mock_anthropic_provider: Any
    ) -> None:
        provider = AnthropicProvider(api_key="sk-ant-test-key")
        mock_model = MagicMock()
        mock_anthropic_model.return_value = mock_model
        result = provider.create_model("claude-opus-4-6")
        mock_anthropic_model.assert_called_once()
        assert result == mock_model

    @patch("pydantic_ai.providers.anthropic.AnthropicProvider")
    @patch("pydantic_ai.models.anthropic.AnthropicModel")
    def test_anthropic_model_enables_prompt_caching(
        self, mock_anthropic_model: Any, mock_anthropic_provider: Any
    ) -> None:
        provider = AnthropicProvider(api_key="sk-ant-test-key")
        provider.create_model("claude-opus-4-7")

        settings_arg = mock_anthropic_model.call_args.kwargs["settings"]
        assert settings_arg["anthropic_cache_instructions"] is True
        assert settings_arg["anthropic_cache_tool_definitions"] is True
        assert settings_arg["anthropic_cache_messages"] is True

    @pytest.mark.parametrize(
        ("model_id", "context_window"),
        [
            ("claude-opus-5", 1_000_000),
            ("claude-sonnet-5", 1_000_000),
            ("claude-opus-4-8", 1_000_000),
            ("claude-opus-4-7", 1_000_000),
            ("claude-haiku-4-5", 200_000),
        ],
    )
    def test_anthropic_context_windows(
        self, model_id: str, context_window: int
    ) -> None:
        # The token gauge looks the bare model id up in
        # MODEL_CONTEXT_WINDOWS; a missing entry silently falls back to
        # 200k and misreports usage for 1M-context models (issue #705).
        assert MODEL_CONTEXT_WINDOWS[model_id] == context_window

    def test_anthropic_api_key_from_env(self) -> None:
        with patch.dict("os.environ", {"ANTHROPIC_API_KEY": "env-key"}):
            provider = AnthropicProvider()
            assert provider.api_key == "env-key"


class TestAzureOpenAIProvider:
    def test_azure_configuration(self) -> None:
        provider = AzureOpenAIProvider(
            api_key="azure-key",
            endpoint="https://myresource.openai.azure.com",
            api_version="2024-06-01",
        )
        assert provider.provider_name == Provider.AZURE
        assert provider.api_key == "azure-key"
        assert provider.endpoint == "https://myresource.openai.azure.com"
        assert provider.api_version == "2024-06-01"
        provider.validate_config()

    def test_azure_validation_error_no_key(self) -> None:
        provider = AzureOpenAIProvider(endpoint="https://myresource.openai.azure.com")
        with pytest.raises(ValueError, match="Azure OpenAI provider requires api_key"):
            provider.validate_config()

    def test_azure_validation_error_no_endpoint(self) -> None:
        provider = AzureOpenAIProvider(api_key="azure-key")
        with pytest.raises(ValueError, match="Azure OpenAI provider requires endpoint"):
            provider.validate_config()

    @patch("pydantic_ai.providers.azure.AzureProvider")
    @patch("pydantic_ai.models.openai.OpenAIChatModel")
    def test_azure_model_creation(
        self, mock_chat_model: Any, mock_azure_provider: Any
    ) -> None:
        provider = AzureOpenAIProvider(
            api_key="azure-key",
            endpoint="https://myresource.openai.azure.com",
        )
        mock_model = MagicMock()
        mock_chat_model.return_value = mock_model
        result = provider.create_model("gpt-4o")
        mock_azure_provider.assert_called_once_with(
            api_key="azure-key",
            azure_endpoint="https://myresource.openai.azure.com",
            api_version=None,
        )
        mock_chat_model.assert_called_once_with(
            "gpt-4o", provider=mock_azure_provider.return_value
        )
        assert result == mock_model

    def test_azure_api_key_from_env(self) -> None:
        with patch.dict(
            "os.environ",
            {
                "AZURE_API_KEY": "env-key",
                "AZURE_OPENAI_ENDPOINT": "https://env.openai.azure.com",
            },
        ):
            provider = AzureOpenAIProvider()
            assert provider.api_key == "env-key"
            assert provider.endpoint == "https://env.openai.azure.com"


class TestMiniMaxProvider:
    @pytest.fixture(autouse=True)
    def clear_minimax_api_key(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv(ENV_MINIMAX_API_KEY, raising=False)

    def test_minimax_configuration(self) -> None:
        provider = MiniMaxProvider(
            api_key="mm-test-key",
            endpoint="https://api.minimax.io/v1",
        )
        assert provider.provider_name == Provider.MINIMAX
        assert provider.api_key == "mm-test-key"
        assert provider.endpoint == "https://api.minimax.io/v1"
        provider.validate_config()

    def test_minimax_default_endpoint(self) -> None:
        provider = MiniMaxProvider(api_key="test-key", endpoint=None)
        assert provider.endpoint == "https://api.minimax.io/v1"

    def test_minimax_validation_error(self) -> None:
        provider = MiniMaxProvider()
        with pytest.raises(ValueError, match="MiniMax provider requires api_key"):
            provider.validate_config()

    def test_minimax_api_key_from_env(self) -> None:
        with patch.dict("os.environ", {ENV_MINIMAX_API_KEY: "env-mm-key"}):
            provider = MiniMaxProvider()
            assert provider.api_key == "env-mm-key"

    @patch("pydantic_ai.providers.openai.OpenAIProvider")
    @patch("pydantic_ai.models.openai.OpenAIChatModel")
    def test_minimax_openai_model_creation(
        self, mock_chat_model: Any, mock_openai_provider: Any
    ) -> None:
        provider = MiniMaxProvider(api_key="mm-test-key")
        mock_model = MagicMock()
        mock_chat_model.return_value = mock_model

        result = provider.create_model("MiniMax-M3")

        mock_openai_provider.assert_called_once_with(
            api_key="mm-test-key", base_url="https://api.minimax.io/v1"
        )
        mock_chat_model.assert_called_once_with(
            "MiniMax-M3", provider=mock_openai_provider.return_value
        )
        assert result == mock_model

    @patch("pydantic_ai.providers.anthropic.AnthropicProvider")
    @patch("pydantic_ai.models.anthropic.AnthropicModel")
    def test_minimax_anthropic_model_creation(
        self, mock_anthropic_model: Any, mock_anthropic_provider: Any
    ) -> None:
        endpoint = "https://api.minimaxi.com/anthropic"
        provider = MiniMaxProvider(api_key="mm-test-key", endpoint=endpoint)
        mock_model = MagicMock(spec=AnthropicModel)
        mock_anthropic_model.return_value = mock_model

        result = provider.create_model("MiniMax-M2.7")

        mock_anthropic_provider.assert_called_once_with(
            api_key="mm-test-key", base_url=endpoint
        )
        mock_anthropic_model.assert_called_once()
        args, kwargs = mock_anthropic_model.call_args
        assert args == ("MiniMax-M2.7",)
        assert kwargs["provider"] is mock_anthropic_provider.return_value
        assert kwargs["settings"]["max_tokens"] > 0
        assert result == mock_model

    @pytest.mark.parametrize(
        ("model_id", "context_window"),
        [
            ("MiniMax-M3.1-Flash", 1_000_000),
            ("MiniMax-M3", 1_000_000),
            ("MiniMax-M2.7", 204_800),
        ],
    )
    def test_minimax_context_windows(self, model_id: str, context_window: int) -> None:
        assert MODEL_CONTEXT_WINDOWS[model_id] == context_window

    def test_get_minimax_provider(self) -> None:
        provider = get_provider(Provider.MINIMAX, api_key="test-key")
        assert isinstance(provider, MiniMaxProvider)
        assert provider.provider_name == Provider.MINIMAX


class TestModelCreation:
    @patch("pydantic_ai.providers.google.GoogleProvider")
    @patch("pydantic_ai.models.google.GoogleModel")
    def test_google_model_creation_without_thinking_budget(
        self, mock_google_model: Any, mock_google_provider: Any
    ) -> None:
        provider = GoogleProvider(
            api_key="test-key", provider_type=GoogleProviderType.GLA
        )

        mock_model = MagicMock()
        mock_google_model.return_value = mock_model

        provider.create_model("gemini-2.5-pro")

        mock_google_model.assert_called_once()
        call_kwargs = mock_google_model.call_args[1]
        # Settings are now built UNCONDITIONALLY. This previously asserted
        # their absence, which pinned the defect in #1498: the default path
        # carried no settings, so the model's output budget was never set and
        # a long answer failed with "Model token limit (provider default)
        # exceeded before any response was generated".
        assert "settings" in call_kwargs
        assert call_kwargs["settings"]["max_tokens"] == settings.MODEL_MAX_TOKENS
        # And no thinking config, since none was requested -- the budget must
        # not smuggle in an unrelated setting.
        assert "google_thinking_config" not in call_kwargs["settings"]

    @patch("pydantic_ai.providers.google.GoogleProvider")
    @patch("pydantic_ai.models.google.GoogleModel")
    @patch("pydantic_ai.models.google.GoogleModelSettings")
    def test_google_model_creation_with_thinking_budget(
        self,
        mock_model_settings: Any,
        mock_google_model: Any,
        mock_google_provider: Any,
    ) -> None:
        provider = GoogleProvider(
            api_key="test-key",
            provider_type=GoogleProviderType.GLA,
            thinking_budget=5000,
        )

        mock_model = MagicMock()
        mock_google_model.return_value = mock_model
        mock_settings = MagicMock()
        mock_model_settings.return_value = mock_settings

        provider.create_model("gemini-2.0-flash-thinking-exp")

        # Constructed with the output budget, then the thinking config is
        # assigned. Previously the thinking config was the only argument,
        # which is what left the default path with no settings at all (#1498).
        mock_model_settings.assert_called_once_with(
            max_tokens=settings.MODEL_MAX_TOKENS
        )
        mock_settings.__setitem__.assert_called_once_with(
            "google_thinking_config", {"thinking_budget": 5000}
        )

        mock_google_model.assert_called_once()
        call_kwargs = mock_google_model.call_args[1]
        assert "settings" in call_kwargs
        assert call_kwargs["settings"] == mock_settings

    @patch("pydantic_ai.providers.google_cloud.GoogleCloudProvider")
    @patch("pydantic_ai.models.google.GoogleModel")
    def test_google_vertex_model_creation_uses_cloud_provider(
        self, mock_google_model: Any, mock_cloud_provider: Any
    ) -> None:
        provider = GoogleProvider(
            provider_type=GoogleProviderType.VERTEX,
            project_id="test-project",
            region="us-central1",
        )

        mock_model = MagicMock()
        mock_google_model.return_value = mock_model

        provider.create_model("gemini-2.5-pro")

        mock_cloud_provider.assert_called_once_with(
            project="test-project",
            location="us-central1",
            credentials=None,
        )
        # Vertex carries the output budget too. The settings argument is new:
        # previously this path built none, so the budget was never applied and
        # the crash in #1498 was reachable here as well.
        mock_google_model.assert_called_once_with(
            "gemini-2.5-pro",
            provider=mock_cloud_provider.return_value,
            settings={"max_tokens": settings.MODEL_MAX_TOKENS},
        )

    @patch("pydantic_ai.providers.openai.OpenAIProvider")
    @patch("pydantic_ai.models.openai.OpenAIResponsesModel")
    def test_openai_model_creation(
        self, mock_openai_model: Any, mock_openai_provider: Any
    ) -> None:
        provider = OpenAIProvider(api_key="sk-test-key")

        mock_model = MagicMock()
        mock_openai_model.return_value = mock_model

        provider.create_model("gpt-4o")

        mock_openai_provider.assert_called_once_with(
            api_key="sk-test-key", base_url="https://api.openai.com/v1"
        )
        mock_openai_model.assert_called_once_with(
            "gpt-4o", provider=mock_openai_provider.return_value
        )

    @patch("pydantic_ai.providers.openai.OpenAIProvider")
    @patch("pydantic_ai.models.openai.OpenAIChatModel")
    def test_ollama_model_creation(
        self, mock_openai_chat_model: Any, mock_openai_provider: Any
    ) -> None:
        with patch.object(OllamaProvider, "validate_config"):
            provider = OllamaProvider()

            mock_model = MagicMock()
            mock_openai_chat_model.return_value = mock_model

            provider.create_model("llama3.2")

            mock_openai_provider.assert_called_once_with(
                api_key="ollama", base_url="http://localhost:11434/v1"
            )


class TestLiteLLMProvider:
    def test_litellm_configuration(self) -> None:
        from codebase_rag.providers.litellm import LiteLLMProvider

        provider = LiteLLMProvider(
            api_key="sk-litellm-key", endpoint="http://litellm:4000/v1"
        )
        assert provider.provider_name == Provider.LITELLM_PROXY
        assert provider.api_key == "sk-litellm-key"
        assert provider.endpoint == "http://litellm:4000/v1"

    def test_litellm_default_endpoint(self) -> None:
        from codebase_rag.providers.litellm import LiteLLMProvider

        provider = LiteLLMProvider()
        assert provider.endpoint == "http://localhost:4000/v1"

    def test_litellm_default_endpoint_applies_through_the_config_factory(
        self,
    ) -> None:
        from codebase_rag.config import ModelConfig
        from codebase_rag.providers.base import get_provider_from_config
        from codebase_rag.providers.litellm import LiteLLMProvider

        # The factory passes every config key, endpoint=None included, so a
        # parameter default alone never took effect and validation failed.
        provider = get_provider_from_config(
            ModelConfig(provider=Provider.LITELLM_PROXY, model_id="gpt-4o")
        )
        assert isinstance(provider, LiteLLMProvider)
        assert provider.endpoint == "http://localhost:4000/v1"

    @patch("httpx.Client")
    def test_litellm_validation_success(self, mock_client: Any) -> None:
        from codebase_rag.providers.litellm import LiteLLMProvider

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_client.return_value.__enter__.return_value.get.return_value = mock_response

        provider = LiteLLMProvider(api_key="sk-test", endpoint="http://litellm:4000/v1")
        provider.validate_config()

    @patch("httpx.Client")
    def test_litellm_validation_server_not_running(self, mock_client: Any) -> None:
        from codebase_rag.providers.litellm import LiteLLMProvider

        mock_response = MagicMock()
        mock_response.status_code = 404
        mock_client.return_value.__enter__.return_value.get.return_value = mock_response

        provider = LiteLLMProvider(endpoint="http://litellm:4000/v1")
        with pytest.raises(ValueError, match="LiteLLM proxy server not responding"):
            provider.validate_config()

    @patch("httpx.Client")
    def test_litellm_validation_fallback_to_models_endpoint(
        self, mock_client: Any
    ) -> None:
        from codebase_rag.providers.litellm import LiteLLMProvider

        health_response = MagicMock()
        health_response.status_code = 401
        models_response = MagicMock()
        models_response.status_code = 200
        mock_client.return_value.__enter__.return_value.get.side_effect = [
            health_response,
            models_response,
        ]

        provider = LiteLLMProvider(api_key="sk-test", endpoint="http://litellm:4000/v1")
        provider.validate_config()

    @patch("httpx.Client")
    def test_litellm_validation_connection_error(self, mock_client: Any) -> None:
        import httpx

        from codebase_rag.providers.litellm import LiteLLMProvider

        mock_client.return_value.__enter__.return_value.get.side_effect = (
            httpx.ConnectError("Connection failed")
        )

        provider = LiteLLMProvider(endpoint="http://litellm:4000/v1")
        with pytest.raises(ValueError, match="LiteLLM proxy server not responding"):
            provider.validate_config()

    @patch("pydantic_ai.providers.litellm.LiteLLMProvider")
    @patch("pydantic_ai.models.openai.OpenAIChatModel")
    @patch("httpx.Client")
    def test_litellm_model_creation(
        self, mock_client: Any, mock_chat_model: Any, mock_litellm_provider: Any
    ) -> None:
        from codebase_rag.providers.litellm import LiteLLMProvider

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_client.return_value.__enter__.return_value.get.return_value = mock_response

        provider = LiteLLMProvider(api_key="sk-test", endpoint="http://litellm:4000/v1")
        mock_model = MagicMock()
        mock_chat_model.return_value = mock_model

        result = provider.create_model("openai/gpt-4o")

        mock_litellm_provider.assert_called_once_with(
            api_key="sk-test", api_base="http://litellm:4000/v1"
        )
        mock_chat_model.assert_called_once_with(
            "openai/gpt-4o", provider=mock_litellm_provider.return_value
        )
        assert result == mock_model


# (endpoint as configured, base URL the health check must target). Ports and
# hostnames ending in characters of "/v1" guard against char-set stripping.
V1_SUFFIX_CASES = [
    ("http://host:4001/v1", "http://host:4001"),
    ("http://host:4000/v1", "http://host:4000"),
    ("http://llmdev/v1", "http://llmdev"),
    ("http://node1/v1", "http://node1"),
    ("http://host:4001/v1/", "http://host:4001"),
    ("http://host:4001", "http://host:4001"),
    ("http://host:4001/", "http://host:4001"),
    ("http://llmdev", "http://llmdev"),
    ("http://node1", "http://node1"),
]


class TestV1SuffixStripping:
    @pytest.mark.parametrize(("endpoint", "expected"), V1_SUFFIX_CASES)
    def test_strip_v1_suffix(self, endpoint: str, expected: str) -> None:
        from codebase_rag.providers.base import strip_v1_suffix

        assert strip_v1_suffix(endpoint) == expected

    @pytest.mark.parametrize(("endpoint", "expected"), V1_SUFFIX_CASES)
    @patch("httpx.Client")
    def test_ollama_health_check_url(
        self, mock_client: MagicMock, endpoint: str, expected: str
    ) -> None:
        get = mock_client.return_value.__enter__.return_value.get
        get.return_value.status_code = 200

        OllamaProvider(endpoint=endpoint).validate_config()

        get.assert_called_once_with(f"{expected}/api/tags")

    @pytest.mark.parametrize(("endpoint", "expected"), V1_SUFFIX_CASES)
    @patch("httpx.Client")
    def test_litellm_provider_health_check_url(
        self, mock_client: MagicMock, endpoint: str, expected: str
    ) -> None:
        from codebase_rag.providers.litellm import LiteLLMProvider

        get = mock_client.return_value.__enter__.return_value.get
        get.return_value.status_code = 200

        LiteLLMProvider(endpoint=endpoint).validate_config()

        get.assert_called_once_with(f"{expected}/health", headers={})

    @pytest.mark.parametrize(("endpoint", "expected"), V1_SUFFIX_CASES)
    @patch("httpx.Client")
    def test_check_litellm_proxy_running_urls(
        self, mock_client: MagicMock, endpoint: str, expected: str
    ) -> None:
        from codebase_rag.providers.base import check_litellm_proxy_running

        health_response = MagicMock()
        health_response.status_code = 401
        models_response = MagicMock()
        models_response.status_code = 200
        get = mock_client.return_value.__enter__.return_value.get
        get.side_effect = [health_response, models_response]

        assert check_litellm_proxy_running(endpoint, api_key="sk-test")

        headers = {"Authorization": "Bearer sk-test"}
        assert get.call_args_list == [
            ((f"{expected}/health",), {"headers": headers}),
            ((f"{expected}/v1/models",), {"headers": headers}),
        ]
