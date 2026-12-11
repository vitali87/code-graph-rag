from __future__ import annotations

import re
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic_ai import BinaryContent, DeferredToolRequests, DeferredToolResults
from pydantic_ai.usage import RunUsage

from codebase_rag import exceptions as ex
from codebase_rag.config import ModelConfig
from codebase_rag.main import (
    _create_model_from_string,
    _handle_model_command,
    _run_agent_response_loop,
)
from codebase_rag.models import SessionState
from codebase_rag.types_defs import CHAT_LOOP_UI, ConfirmationToolNames

if TYPE_CHECKING:
    from collections.abc import Generator


_TOOL_NAMES = ConfirmationToolNames(
    replace_code="replace",
    create_file="create",
    shell_command="shell",
    structural_replace="structural_replace",
)


@pytest.fixture
def mock_console() -> Generator[MagicMock]:
    with patch("codebase_rag.main.app_context") as mock_ctx:
        mock_ctx.console = MagicMock()
        yield mock_ctx.console


@pytest.fixture
def mock_settings() -> Generator[MagicMock]:
    with patch("codebase_rag.main.settings") as mock_s:
        mock_s.active_orchestrator_config = ModelConfig(
            provider="google", model_id="gemini-2.0-flash"
        )
        mock_s.parse_model_string.side_effect = lambda x: (
            x.split(":") if ":" in x else ("ollama", x)
        )
        yield mock_s


def _make_response(output: object) -> MagicMock:
    response = MagicMock()
    response.output = output
    response.new_messages.return_value = []
    response.usage = RunUsage(input_tokens=0, output_tokens=0)
    return response


def test_handle_model_command_show_switch_help_and_errors(
    mock_console: MagicMock, mock_settings: MagicMock
) -> None:
    # Show default when no override (with or without trailing space).
    for cmd in ("/model", "/model "):
        mock_console.print.reset_mock()
        assert _handle_model_command(cmd, None, None, None) == (None, None, None)
        assert "google:gemini-2.0-flash" in mock_console.print.call_args[0][0]

    # Show current override preserves state.
    cur_model, cur_cfg = MagicMock(), MagicMock()
    mock_console.print.reset_mock()
    assert _handle_model_command("/model", cur_model, "custom-model", cur_cfg) == (
        cur_model,
        "custom-model",
        cur_cfg,
    )
    assert "custom-model" in mock_console.print.call_args[0][0]

    # Help (case-insensitive) prints usage and preserves current model.
    for cmd in ("/model help", "/model HELP"):
        mock_console.print.reset_mock()
        assert _handle_model_command(cmd, cur_model, "current:model", cur_cfg) == (
            cur_model,
            "current:model",
            cur_cfg,
        )
        msg = mock_console.print.call_args[0][0]
        assert "Usage:" in msg or "provider:model" in msg

    # Sequential switches (including extra whitespace) and follow-up show.
    m_a, c_a = MagicMock(name="a"), MagicMock(name="ca")
    m_b, c_b = MagicMock(name="b"), MagicMock(name="cb")
    with (
        patch("codebase_rag.main.logger") as mock_logger,
        patch("codebase_rag.main._create_model_from_string") as mock_create,
    ):
        mock_create.return_value = (m_a, "openai:gpt-4o", c_a)
        model, m_str, cfg = _handle_model_command(
            "/model openai:gpt-4o", None, None, None
        )
        assert (model, m_str, cfg) == (m_a, "openai:gpt-4o", c_a)
        mock_logger.info.assert_called_once()

        mock_create.return_value = (m_b, "anthropic:claude-3-opus", c_b)
        model, m_str, cfg = _handle_model_command(
            "/model   anthropic:claude-3-opus  ", model, m_str, cfg
        )
        assert (model, m_str, cfg) == (m_b, "anthropic:claude-3-opus", c_b)

        assert _handle_model_command("/model", model, m_str, cfg) == (
            m_b,
            "anthropic:claude-3-opus",
            c_b,
        )
        assert "anthropic:claude-3-opus" in mock_console.print.call_args[0][0]

    # ValueError and AssertionError are caught, logged, and leave state untouched.
    for exc in (ValueError("Invalid model"), AssertionError("Missing API key")):
        mock_console.print.reset_mock()
        with (
            patch("codebase_rag.main.logger") as mock_logger,
            patch("codebase_rag.main._create_model_from_string", side_effect=exc),
        ):
            assert _handle_model_command("/model bad:model", None, None, None) == (
                None,
                None,
                None,
            )
            mock_logger.error.assert_called_once()
            assert str(exc) in mock_console.print.call_args[0][0]


def test_create_model_from_string_validation_and_providers(
    mock_settings: MagicMock,
) -> None:
    for raw, pattern in [
        ("modelwithoutcolon", re.escape(ex.MODEL_FORMAT_INVALID)),
        ("openai:", ex.MODEL_ID_EMPTY),
        (":gpt-4o", ex.PROVIDER_EMPTY),
    ]:
        with pytest.raises(ValueError, match=pattern):
            _create_model_from_string(raw)

    with patch(
        "codebase_rag.main.get_provider_from_config",
        side_effect=ValueError("Unknown provider"),
    ):
        with pytest.raises(ValueError, match="Unknown provider"):
            _create_model_from_string("invalid:model")

    mock_settings.ollama_endpoint = "http://localhost:11434/v1"
    with patch("codebase_rag.main.get_provider_from_config") as mock_get_provider:
        mock_provider = MagicMock()
        mock_provider.create_model.return_value = MagicMock()
        mock_get_provider.return_value = mock_provider

        _, canonical, _ = _create_model_from_string("openai : gpt-4o")
        assert canonical == "openai:gpt-4o"
        mock_provider.create_model.assert_called_with("gpt-4o")

        _, canonical_same, _ = _create_model_from_string("google:gemini-pro")
        assert canonical_same == "google:gemini-pro"

        _, canonical_ollama, _ = _create_model_from_string("ollama:llama3")
        assert canonical_ollama == "ollama:llama3"


@pytest.mark.asyncio
async def test_agent_loop_model_override() -> None:
    for override in (MagicMock(), None):
        mock_agent = MagicMock()
        mock_agent.run = AsyncMock(return_value=_make_response("Test response"))
        with (
            patch("codebase_rag.main.app_context") as mock_ctx,
            patch("codebase_rag.main.log_session_event"),
        ):
            mock_ctx.console.status.return_value.__enter__ = MagicMock()
            mock_ctx.console.status.return_value.__exit__ = MagicMock()
            mock_ctx.console.print = MagicMock()
            mock_ctx.session = SessionState()

            kwargs = {"model_override": override} if override is not None else {}
            await _run_agent_response_loop(
                mock_agent, [], "test question", CHAT_LOOP_UI, _TOOL_NAMES, **kwargs
            )
            mock_agent.run.assert_called_once()
            assert mock_agent.run.call_args[1].get("model") is override


@pytest.mark.asyncio
async def test_agent_loop_user_prompt_and_deferred_resume() -> None:
    approved = DeferredToolResults()
    multimodal = [
        "look at this image",
        BinaryContent(data=b"\x89PNG\r\n", media_type="image/png"),
    ]
    scenarios = [
        ("just a question", [_make_response("Hello")]),
        (
            "multi-step task",
            [
                _make_response(DeferredToolRequests(approvals=[])),
                _make_response(DeferredToolRequests(approvals=[])),
                _make_response("All done"),
            ],
        ),
        (
            multimodal,
            [
                _make_response(DeferredToolRequests(approvals=[])),
                _make_response("Analyzed"),
            ],
        ),
    ]
    for prompt, responses in scenarios:
        mock_agent = MagicMock()
        mock_agent.run = AsyncMock(side_effect=responses)
        with (
            patch("codebase_rag.main.app_context") as mock_ctx,
            patch("codebase_rag.main.log_session_event"),
            patch(
                "codebase_rag.main._process_tool_approvals",
                new=AsyncMock(return_value=approved),
            ),
            patch("codebase_rag.main._refresh_context_tokens", new=AsyncMock()),
            patch("codebase_rag.main._thinking_with_status_bar"),
        ):
            mock_ctx.console.print = MagicMock()
            mock_ctx.session = SessionState()
            await _run_agent_response_loop(
                mock_agent, [], prompt, CHAT_LOOP_UI, _TOOL_NAMES
            )

        assert mock_agent.run.call_count == len(responses)
        assert mock_agent.run.call_args_list[0][0][0] is prompt
        assert mock_agent.run.call_args_list[0][1].get("deferred_tool_results") is None
        for call in mock_agent.run.call_args_list[1:]:
            assert call[0][0] is None
            assert call[1].get("deferred_tool_results") is approved
