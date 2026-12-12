from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic_ai import DeferredToolRequests

from codebase_rag import constants as cs
from codebase_rag import exceptions as ex
from codebase_rag.services.llm import (
    CypherGenerator,
    _clean_cypher_response,
    create_rag_orchestrator,
)


def test_clean_cypher_response_formatting() -> None:
    assert _clean_cypher_response("   MATCH (n) RETURN n") == "MATCH (n) RETURN n;"
    assert _clean_cypher_response("MATCH (n) RETURN n   ") == "MATCH (n) RETURN n;"
    assert _clean_cypher_response("MATCH (n) RETURN n;") == "MATCH (n) RETURN n;"
    assert "```" not in _clean_cypher_response("```MATCH (n) RETURN n```")
    assert (
        not _clean_cypher_response("cypher MATCH (n) RETURN n")
        .lower()
        .startswith("cypher ")
    )

    fenced = "```cypher\nMATCH (n:Function)-[:CALLS]->(m:Function)\nWHERE n.name = 'main'\nRETURN m.name\n```"
    cleaned = _clean_cypher_response(fenced)
    assert cleaned.startswith("MATCH")
    assert cleaned.endswith(";")
    assert "```" not in cleaned
    multiline = _clean_cypher_response(
        "MATCH (n)\nWHERE n.type = 'class'\nRETURN n.name"
    )
    assert multiline.endswith(";")
    assert "MATCH" in multiline


@pytest.mark.asyncio
async def test_cypher_generator_init_generate_and_errors() -> None:
    with (
        patch("codebase_rag.services.llm.settings") as mock_settings,
        patch(
            "codebase_rag.services.llm.get_provider_from_config"
        ) as mock_get_provider,
        patch("codebase_rag.services.llm.Agent") as mock_agent_cls,
    ):
        mock_settings.AGENT_RETRIES = 3
        mock_provider = MagicMock()
        mock_provider.create_model.return_value = MagicMock()
        mock_get_provider.return_value = mock_provider

        # Google + Ollama init pass system_prompt to Agent.
        for provider in (cs.Provider.GOOGLE, cs.Provider.OLLAMA):
            mock_agent_cls.reset_mock()
            cfg = MagicMock()
            cfg.provider = provider
            mock_settings.active_cypher_config = cfg
            gen = CypherGenerator()
            assert gen.agent is not None
            assert "system_prompt" in mock_agent_cls.call_args.kwargs

        # generate returns cleaned Cypher; invalid output & agent exceptions raise LLMGenerationError.
        mock_agent = MagicMock()
        mock_agent_cls.return_value = mock_agent
        mock_agent.run = AsyncMock(return_value=MagicMock(output="MATCH (n) RETURN n"))
        gen = CypherGenerator()
        assert await gen.generate("Find all nodes") == "MATCH (n) RETURN n;"

        mock_agent.run = AsyncMock(
            return_value=MagicMock(output="Invalid response with no keyword")
        )
        with pytest.raises(ex.LLMGenerationError):
            await gen.generate("Find all nodes")

        mock_agent.run = AsyncMock(side_effect=Exception("API error"))
        with pytest.raises(ex.LLMGenerationError):
            await gen.generate("Find all nodes")

        # Provider init failure raises LLMGenerationError.
        mock_get_provider.side_effect = Exception("Provider error")
        with pytest.raises(ex.LLMGenerationError):
            CypherGenerator()


def test_create_rag_orchestrator_tools_and_error() -> None:
    with (
        patch("codebase_rag.services.llm.settings") as mock_settings,
        patch(
            "codebase_rag.services.llm.get_provider_from_config"
        ) as mock_get_provider,
        patch("codebase_rag.services.llm.Agent") as mock_agent,
        patch(
            "codebase_rag.services.llm.build_rag_orchestrator_prompt",
            return_value="System prompt",
        ),
    ):
        mock_settings.active_orchestrator_config = MagicMock()
        mock_settings.AGENT_RETRIES = 3
        mock_settings.ORCHESTRATOR_OUTPUT_RETRIES = 2
        mock_get_provider.return_value.create_model.return_value = MagicMock()
        tools = [MagicMock(), MagicMock()]

        agent, prompt = create_rag_orchestrator(tools)
        orch_agent = mock_agent[None, str | DeferredToolRequests]
        orch_agent.assert_called_once()
        assert orch_agent.call_args.kwargs["tools"] == tools
        assert agent is not None
        assert prompt == "System prompt"

        mock_get_provider.side_effect = Exception("Config error")
        with pytest.raises(ex.LLMGenerationError):
            create_rag_orchestrator([])
