"""Issue #3457: no approval-free read hands a credential file to the model."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import config as cgr_config
from codebase_rag.mcp.tools import MCPToolsRegistry
from codebase_rag.sensitive_paths import is_sensitive_path

SECRET = "sk-live-0123456789abcdef0123456789abcdef"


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


def test_mcp_read_file_refuses_credentials_unless_setting_enabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / ".env").write_text(f"KEY={SECRET}\n", encoding="utf-8")
    (tmp_path / "app.py").write_text("print('hi')\n", encoding="utf-8")
    registry = MCPToolsRegistry(project_root=str(tmp_path), ingestor=MagicMock())

    for kwargs in ({}, {"offset": 0, "limit": 5}):
        result = asyncio.run(registry.read_file(".env", **kwargs))
        assert SECRET not in result
        assert "CGR_ALLOW_SENSITIVE_READS" in result
    assert "print" in asyncio.run(registry.read_file("app.py"))

    monkeypatch.setattr(cgr_config.settings, "ALLOW_SENSITIVE_READS", True)
    assert SECRET in asyncio.run(registry.read_file(".env"))
