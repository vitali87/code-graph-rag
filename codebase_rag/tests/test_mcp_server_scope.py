"""The MCP server serves one project and guards loopback HTTP against DNS rebinding."""

from __future__ import annotations

import asyncio
import contextlib
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
import uvicorn
from mcp.server import streamable_http_manager
from mcp.server.transport_security import (
    TransportSecurityMiddleware,
    TransportSecuritySettings,
)
from starlette.requests import Request

from codebase_rag import exceptions as ex
from codebase_rag.mcp import server as srv

PORT = 8765


def test_project_root_broad_directory_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_home = tmp_path / "users" / "me"
    (fake_home / "project").mkdir(parents=True)
    monkeypatch.setattr(srv.Path, "home", lambda: fake_home)
    monkeypatch.delenv("TARGET_REPO_PATH", raising=False)
    monkeypatch.delenv("CLAUDE_PROJECT_ROOT", raising=False)
    monkeypatch.setattr(srv.settings, "TARGET_REPO_PATH", ".")

    # Unnamed home, above-home, and disk root are refused.
    for broad in (fake_home, fake_home.parent, Path(Path.cwd().anchor)):
        monkeypatch.chdir(broad)
        with pytest.raises(ex.RepoPathError, match="TARGET_REPO_PATH"):
            srv.get_project_root()

    # Dot in TARGET_REPO_PATH names no folder; broad CLAUDE_PROJECT_ROOT is no rescue.
    monkeypatch.chdir(fake_home)
    with monkeypatch.context() as mp:
        mp.setenv("TARGET_REPO_PATH", ".")
        with pytest.raises(ex.RepoPathError):
            srv.get_project_root()

    for host_root in (fake_home, fake_home.parent):
        with monkeypatch.context() as mp:
            mp.setenv("CLAUDE_PROJECT_ROOT", str(host_root))
            with pytest.raises(ex.RepoPathError):
                srv.get_project_root()

    with monkeypatch.context() as mp:
        mp.setattr(srv.settings, "TARGET_REPO_PATH", "")
        mp.setenv("CLAUDE_PROJECT_ROOT", str(fake_home))
        with pytest.raises(ex.RepoPathError):
            srv.get_project_root()

    # Accepted paths: project under home, narrow CLAUDE_PROJECT_ROOT, narrower cwd, explicit TARGET_REPO_PATH=home.
    monkeypatch.chdir(fake_home / "project")
    assert srv.get_project_root() == (fake_home / "project").resolve()

    with monkeypatch.context() as mp:
        mp.setenv("CLAUDE_PROJECT_ROOT", str(tmp_path))
        assert srv.get_project_root() == (fake_home / "project").resolve()

    monkeypatch.chdir(fake_home)
    with monkeypatch.context() as mp:
        mp.setenv("CLAUDE_PROJECT_ROOT", str(fake_home / "project"))
        assert srv.get_project_root() == (fake_home / "project").resolve()

    with monkeypatch.context() as mp:
        mp.setenv("TARGET_REPO_PATH", str(fake_home))
        assert srv.get_project_root() == fake_home.resolve()


def test_loopback_dns_rebinding_headers() -> None:
    hosts, origins = srv._loopback_only_headers(PORT)
    middleware = TransportSecurityMiddleware(
        TransportSecuritySettings(
            enable_dns_rebinding_protection=True,
            allowed_hosts=hosts,
            allowed_origins=origins,
        )
    )

    def _status(host: str, origin: str | None = None) -> int | None:
        hdrs = [(b"host", host.encode()), (b"content-type", b"application/json")]
        if origin is not None:
            hdrs.append((b"origin", origin.encode()))
        req = Request(
            {
                "type": "http",
                "method": "POST",
                "path": "/mcp",
                "query_string": b"",
                "headers": hdrs,
            }
        )
        resp = asyncio.run(middleware.validate_request(req, is_post=True))
        return None if resp is None else resp.status_code

    for host, origin in [
        (f"127.0.0.1:{PORT}", None),
        (f"localhost:{PORT}", None),
        (f"[::1]:{PORT}", None),
        (f"localhost:{PORT}", f"http://localhost:{PORT}"),
    ]:
        assert _status(host, origin) is None

    for host, origin, expected in [
        (f"attacker.example:{PORT}", "http://attacker.example", 421),
        (f"127.0.0.1:{PORT}", "http://localhost:3000", 403),
        (f"127.0.0.1:{PORT}", "http://attacker.example", 403),
    ]:
        assert _status(host, origin) == expected

    hosts_80, origins_80 = srv._loopback_only_headers(80)
    assert "localhost" in hosts_80
    assert "http://localhost" in origins_80


def test_serve_http_security_settings_with_and_without_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}
    monkeypatch.setattr(
        streamable_http_manager,
        "StreamableHTTPSessionManager",
        lambda **kw: captured.update(kw) or MagicMock(),
    )
    monkeypatch.setattr(srv, "create_server", lambda _: (MagicMock(), MagicMock()))
    monkeypatch.setattr(srv, "_service_lifecycle", lambda _: contextlib.nullcontext())
    monkeypatch.setattr(uvicorn.Server, "serve", AsyncMock())

    monkeypatch.setattr(srv.settings, "MCP_HTTP_AUTH_TOKEN", None)
    asyncio.run(srv.serve_http(host="127.0.0.1", port=PORT))
    sec = captured["security_settings"]
    assert sec.enable_dns_rebinding_protection
    assert (sec.allowed_hosts, sec.allowed_origins) == srv._loopback_only_headers(PORT)

    captured.clear()
    monkeypatch.setattr(srv.settings, "MCP_HTTP_AUTH_TOKEN", "s3cret")
    asyncio.run(srv.serve_http(host="0.0.0.0", port=PORT))  # noqa: S104
    assert captured["security_settings"] is None
