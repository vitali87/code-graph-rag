import os
from unittest.mock import patch

import pytest

from codebase_rag.config import AppConfig
from codebase_rag.constants import GoogleProviderType


def test_provider_env_overrides_colons_endpoints_and_thinking_budget() -> None:
    # 1. Ollama .env configuration respected.
    with patch.dict(
        os.environ,
        {
            "ORCHESTRATOR_PROVIDER": "ollama",
            "ORCHESTRATOR_MODEL": "llama3.2",
            "ORCHESTRATOR_ENDPOINT": "http://localhost:11434/v1",
            "CYPHER_PROVIDER": "ollama",
            "CYPHER_MODEL": "codellama",
            "CYPHER_ENDPOINT": "http://localhost:11434/v1",
        },
    ):
        cfg = AppConfig()
        assert (
            cfg.active_orchestrator_config.provider,
            cfg.active_orchestrator_config.model_id,
            cfg.active_orchestrator_config.endpoint,
        ) == ("ollama", "llama3.2", "http://localhost:11434/v1")
        assert (
            cfg.active_cypher_config.provider,
            cfg.active_cypher_config.model_id,
            cfg.active_cypher_config.endpoint,
        ) == ("ollama", "codellama", "http://localhost:11434/v1")

        # CLI overrides replace active orchestrator and cypher configs.
        cfg.set_orchestrator("google", "gemini-2.5-pro", api_key="temp-key")
        cfg.set_cypher("openai", "gpt-4o-mini", api_key="temp-openai-key")
        assert (
            cfg.active_orchestrator_config.provider,
            cfg.active_orchestrator_config.model_id,
            cfg.active_orchestrator_config.api_key,
        ) == ("google", "gemini-2.5-pro", "temp-key")
        assert (
            cfg.active_cypher_config.provider,
            cfg.active_cypher_config.model_id,
            cfg.active_cypher_config.api_key,
        ) == ("openai", "gpt-4o-mini", "temp-openai-key")

    # 2. Custom model names with colons parse cleanly.
    cfg = AppConfig()
    for raw, exp_provider, exp_model in (
        ("openai:gpt-oss:20b", "openai", "gpt-oss:20b"),
        ("ollama:mistral:7b-instruct", "ollama", "mistral:7b-instruct"),
        ("google:custom:model:v1.2", "google", "custom:model:v1.2"),
        (
            "openai:ft:gpt-3.5-turbo:my-org:custom:model:id",
            "openai",
            "ft:gpt-3.5-turbo:my-org:custom:model:id",
        ),
    ):
        assert cfg.parse_model_string(raw) == (exp_provider, exp_model)

    # 3. Mixed providers, OpenAI-compatible endpoints, and thinking budget.
    with patch.dict(
        os.environ,
        {
            "ORCHESTRATOR_PROVIDER": "google",
            "ORCHESTRATOR_MODEL": "gemini-2.5-pro",
            "ORCHESTRATOR_API_KEY": "test-google-key",
            "CYPHER_PROVIDER": "ollama",
            "CYPHER_MODEL": "llama3.2:8b",
            "CYPHER_ENDPOINT": "http://localhost:11434/v1",
        },
    ):
        mixed = AppConfig()
        assert mixed.active_orchestrator_config.provider == "google"
        assert mixed.active_orchestrator_config.api_key == "test-google-key"
        assert mixed.active_cypher_config.provider == "ollama"
        assert mixed.active_cypher_config.model_id == "llama3.2:8b"

    with patch.dict(
        os.environ,
        {
            "ORCHESTRATOR_PROVIDER": "openai",
            "ORCHESTRATOR_MODEL": "meta-llama/Llama-2-70b-chat-hf",
            "ORCHESTRATOR_API_KEY": "together-api-key",
            "ORCHESTRATOR_ENDPOINT": "https://api.together.xyz/v1",
        },
    ):
        compat = AppConfig().active_orchestrator_config
        assert (compat.provider, compat.model_id, compat.api_key, compat.endpoint) == (
            "openai",
            "meta-llama/Llama-2-70b-chat-hf",
            "together-api-key",
            "https://api.together.xyz/v1",
        )

    with patch.dict(
        os.environ,
        {
            "ORCHESTRATOR_PROVIDER": "google",
            "ORCHESTRATOR_MODEL": "gemini-2.0-flash-thinking-exp",
            "ORCHESTRATOR_API_KEY": "test-key",
            "ORCHESTRATOR_THINKING_BUDGET": "15000",
        },
    ):
        thinking = AppConfig().active_orchestrator_config
        assert thinking.model_id == "gemini-2.0-flash-thinking-exp"
        assert thinking.thinking_budget == 15000


def test_vertex_and_gla_api_key_validation() -> None:
    with patch.dict(
        os.environ,
        {
            "ORCHESTRATOR_PROVIDER": "google",
            "ORCHESTRATOR_MODEL": "gemini-2.5-pro",
            "ORCHESTRATOR_PROJECT_ID": "my-enterprise-project",
            "ORCHESTRATOR_REGION": "us-central1",
            "ORCHESTRATOR_PROVIDER_TYPE": "vertex",
            "ORCHESTRATOR_SERVICE_ACCOUNT_FILE": "/path/to/service-account.json",
            "CYPHER_PROVIDER": "google",
            "CYPHER_MODEL": "gemini-2.5-flash",
            "CYPHER_PROJECT_ID": "my-enterprise-project",
            "CYPHER_REGION": "us-central1",
            "CYPHER_PROVIDER_TYPE": "vertex",
            "CYPHER_SERVICE_ACCOUNT_FILE": "/path/to/service-account.json",
            "GOOGLE_API_KEY": "stray-key-from-env",
        },
    ):
        cfg = AppConfig()
        orch = cfg.active_orchestrator_config
        assert orch.provider == "google"
        assert orch.project_id == "my-enterprise-project"
        assert orch.region == "us-central1"
        assert orch.provider_type == GoogleProviderType.VERTEX
        assert orch.service_account_file == "/path/to/service-account.json"
        orch.validate_api_key("orchestrator")
        cfg.active_cypher_config.validate_api_key("cypher")

    with patch.dict(
        os.environ,
        {
            "ORCHESTRATOR_PROVIDER": "google",
            "ORCHESTRATOR_MODEL": "gemini-2.5-pro",
            "ORCHESTRATOR_PROVIDER_TYPE": "gla",
            "ORCHESTRATOR_API_KEY": "",
        },
    ):
        with pytest.raises(ValueError, match="API Key Missing"):
            AppConfig().active_orchestrator_config.validate_api_key("orchestrator")
