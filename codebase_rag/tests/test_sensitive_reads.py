"""Issue #3457: no approval-free read hands a credential file to the model."""

from __future__ import annotations

import asyncio
import io
import os
import shutil
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from pydantic_ai import Agent, ApprovalRequired, DeferredToolRequests
from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from codebase_rag import config as cgr_config
from codebase_rag.mcp.tools import MCPToolsRegistry
from codebase_rag.sensitive_paths import is_sensitive_path
from codebase_rag.services.llm import run_to_text_answer
from codebase_rag.tools.file_reader import FileReader, create_file_reader_tool
from codebase_rag.tools.shell_command import _is_confined_read, _noninteractive_denial

SECRET = "sk-live-0123456789abcdef0123456789abcdef"
DENIAL = "denied: nobody to approve"


def _ctx(approved: bool) -> MagicMock:
    ctx = MagicMock()
    ctx.tool_call_approved = approved
    return ctx


def test_sensitive_path_classification_symlinks_and_nul_bytes(tmp_path: Path) -> None:
    for sensitive in (
        ".env",
        "app/.env.local",
        ".env.production",
        "deploy/prod.env",
        "keys/id_rsa",
        "keys/id_ed25519",
        "certs/server.pem",
        "certs/server.key",
        "store.p12",
        ".npmrc",
        ".pypirc",
        ".netrc",
        ".git-credentials",
        ".git/config",
        "home/.aws/credentials",
        "home/.docker/config.json",
        "home/.kube/config",
        "home/.ssh/known_hosts",
        "infra/terraform.tfstate",
        "infra/terraform.tfstate.backup",
        "CERTS/SERVER.PEM",
        ".ssh",
        "home/.gnupg",
    ):
        assert is_sensitive_path(Path(sensitive)), sensitive

    for ordinary in (
        ".env.example",
        ".env.sample",
        ".env.template",
        "keys/id_rsa.pub",
        "src/config",
        "src/config.py",
        "settings.py",
        "key.py",
        "README.md",
        "docs/environment.md",
        "credentials",
    ):
        assert not is_sensitive_path(Path(ordinary)), ordinary

    (tmp_path / ".env").write_text(f"KEY={SECRET}\n", encoding="utf-8")
    os.symlink(tmp_path / ".env", tmp_path / "notes.txt")
    assert is_sensitive_path(tmp_path / "notes.txt")

    assert is_sensitive_path(tmp_path / "a\x00b") is False
    for nul_cmd in (
        "uniq \x00\x00\x00\x00\x00\x00\x00\x13lo",
        "rg \x00\x00env \x00\x00 -rg -he +",
    ):
        _noninteractive_denial(nul_cmd, tmp_path)


async def test_read_file_tool_gates_credentials_and_allows_source(
    tmp_path: Path,
) -> None:
    (tmp_path / ".env").write_text(f"KEY={SECRET}\n", encoding="utf-8")
    (tmp_path / "app.py").write_text("print('hi')\n", encoding="utf-8")
    tool = create_file_reader_tool(FileReader(str(tmp_path)))

    _arg_1 = _ctx(approved=False)
    with pytest.raises(ApprovalRequired):
        await tool.function(_arg_1, file_path=".env")
    assert SECRET in await tool.function(_ctx(approved=True), file_path=".env")
    assert "print" in await tool.function(_ctx(approved=False), file_path="app.py")


async def test_agent_noninteractive_run_enforces_denial_and_approval(
    tmp_path: Path,
) -> None:
    (tmp_path / ".env").write_text(f"KEY={SECRET}\n", encoding="utf-8")

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        returns = [
            str(part.content)
            for message in messages
            for part in message.parts
            if isinstance(part, ToolReturnPart)
        ]
        if returns:
            return ModelResponse(parts=[TextPart(f"Tool said: {returns[-1]}")])
        return ModelResponse(
            parts=[ToolCallPart("read_file", {"file_path": ".env"}, tool_call_id="c1")]
        )

    agent = Agent[None, str | DeferredToolRequests](
        FunctionModel(model),
        tools=[create_file_reader_tool(FileReader(str(tmp_path)))],
        output_type=[str, DeferredToolRequests],
    )
    denied = await run_to_text_answer(agent, "show .env", approve=False, denial=DENIAL)
    assert SECRET not in denied
    assert DENIAL in denied

    allowed = await run_to_text_answer(agent, "show .env", approve=True, denial=DENIAL)
    assert SECRET in allowed


def test_shell_confinement_blocks_credential_reads_and_allows_metadata(
    tmp_path: Path,
) -> None:
    for blocked in (
        "cat .env",
        "head -n 3 .env.local",
        "tail -- keys/id_rsa",
        "sort certs/server.pem",
        "rg KEY .env",
        "rg -i -e KEY .git/config",
        "rg -f .env notes.txt",
        "rg --hidden KEY",
        "rg -uu KEY",
        "rg -. KEY",
        "rg --unrestricted KEY",
        "cat README.md | rg -n KEY .npmrc",
    ):
        assert _noninteractive_denial(blocked, tmp_path) is not None, blocked
        assert not _is_confined_read(blocked, tmp_path), blocked

    for allowed in (
        "cat README.md",
        "head -n 5 .env.example",
        "rg .env src",
        "rg -e KEY src",
        "ls .env",
        "find . -name .env",
        "wc -l .env",
    ):
        assert _noninteractive_denial(allowed, tmp_path) is None, allowed
        assert _is_confined_read(allowed, tmp_path), allowed


def test_mcp_read_file_refuses_credentials_unless_setting_enabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / ".env").write_text(f"KEY={SECRET}\n", encoding="utf-8")
    (tmp_path / "app.py").write_text("print('hi')\n", encoding="utf-8")
    registry = MCPToolsRegistry(
        project_root=str(tmp_path), ingestor=MagicMock(), cypher_gen=MagicMock()
    )

    for kwargs in ({}, {"offset": 0, "limit": 5}):
        result = asyncio.run(registry.read_file(".env", **kwargs))
        assert SECRET not in result
        assert "CGR_ALLOW_SENSITIVE_READS" in result
    assert "print" in asyncio.run(registry.read_file("app.py"))

    monkeypatch.setattr(cgr_config.settings, "ALLOW_SENSITIVE_READS", True)
    assert SECRET in asyncio.run(registry.read_file(".env"))


@pytest.mark.skipif(shutil.which("rg") is None, reason="ripgrep not installed")
def test_recursive_ripgrep_confinement_ignores_and_config_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "certs").mkdir()
    (tmp_path / "certs" / "server.pem").write_text(f"KEY={SECRET}\n")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_text("print('hi')\n")
    (tmp_path / ".ssh").mkdir()
    (tmp_path / ".ssh" / "id_rsa").write_text(f"{SECRET}\n")

    for blocked in (
        "rg KEY",
        "rg KEY certs",
        "rg -n '' certs/",
        "rg -i KEY .",
        "rg -g='*.pem' KEY",
        "rg -ig='*.pem' KEY",
        "rg --glob='*.pem' KEY",
        "rg -e . .ssh",
    ):
        assert _noninteractive_denial(blocked, tmp_path) is not None, blocked

    for allowed in (
        "rg KEY src",
        "rg -g '*.py' KEY",
        "rg -t py KEY",
        "rg --files",
        "rg -g '=*.pem' KEY",
        "rg --no-heading -n KEY src",
    ):
        assert _noninteractive_denial(allowed, tmp_path) is None, allowed

    # Ignore rules and un-ignore flags.
    (tmp_path / ".ignore").write_text("*.pem\n")
    assert _noninteractive_denial("rg KEY", tmp_path) is None
    for unignore in (
        "rg --no-ignore KEY .",
        "rg --no-ignore-dot KEY",
        "rg --no-ignore-vcs KEY",
        "rg --no-ignore-files KEY src",
    ):
        assert _noninteractive_denial(unignore, tmp_path) is not None, unignore
    (tmp_path / ".ignore").unlink()

    # RIPGREP_CONFIG_PATH overrides.
    for config, override_cmd in (
        ("--glob=!*.pem", "rg --no-config KEY"),
        ("--glob-case-insensitive\n--glob=!*.PEM", "rg --no-glob-case-insensitive KEY"),
    ):
        (tmp_path / "ripgreprc").write_text(f"{config}\n")
        monkeypatch.setenv("RIPGREP_CONFIG_PATH", str(tmp_path / "ripgreprc"))
        assert _noninteractive_denial("rg KEY", tmp_path) is None
        assert _noninteractive_denial(override_cmd, tmp_path) is not None

    monkeypatch.delenv("RIPGREP_CONFIG_PATH", raising=False)
    real_which = shutil.which
    monkeypatch.setattr(
        shutil,
        "which",
        lambda name, *a, **k: None if name == "rg" else real_which(name, *a, **k),
    )
    assert _noninteractive_denial("rg KEY", tmp_path) is None


def test_approval_prompt_renders_markup_path_literally(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rich.console import Console

    from codebase_rag import main
    from codebase_rag.types_defs import ConfirmationToolNames

    buffer = io.StringIO()
    monkeypatch.setattr(
        main.app_context,
        "console",
        Console(file=buffer, force_terminal=False, no_color=True, width=200),
    )
    names = ConfirmationToolNames("replace_code", "create_file", "shell", "sg")
    path = "notes[/][conceal]/../.env"
    main._display_tool_call_diff("read_file", {"file_path": path}, names)
    assert path in buffer.getvalue()
