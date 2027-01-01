"""MCP HTTP bearer auth, exposure validation, and symlink safety guards."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

import codebase_rag.mcp.server as srv
from codebase_rag.config import AppConfig
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.mcp.server import _require_bearer_auth, _validate_http_exposure
from codebase_rag.parsers.js_ts.module_paths import (
    _read_manifest,
    _read_workspace_package_name,
    discover_js_workspace_packages,
)


async def _inner_app(scope: dict, receive: Any, send: Any) -> None:
    await send({"type": "http.response.start", "status": 200, "headers": []})
    await send({"type": "http.response.body", "body": b"inner"})


def _drive(
    app: Any, headers: list[tuple[bytes, bytes]]
) -> tuple[int, list[tuple[bytes, bytes]], bytes]:
    scope = {"type": "http", "method": "POST", "headers": headers, "path": "/mcp"}
    sent: list[dict] = []

    async def receive() -> dict:
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message: dict) -> None:
        sent.append(message)

    asyncio.run(app(scope, receive, send))
    start = next(m for m in sent if m["type"] == "http.response.start")
    body = b"".join(
        m.get("body", b"") for m in sent if m["type"] == "http.response.body"
    )
    return start["status"], [(k.lower(), v) for k, v in start["headers"]], body


def test_bearer_auth_middleware_and_non_http_fail_closed() -> None:
    app = _require_bearer_auth(_inner_app, "sekrit")

    # Missing, wrong, or wrong-case token -> 401 with WWW-Authenticate: Bearer.
    for hdrs in (
        [],
        [(b"authorization", b"Bearer wrong")],
        [(b"authorization", b"Bearer SEKRIT")],
    ):
        status, resp_hdrs, _ = _drive(app, hdrs)
        assert status == 401
        assert (b"www-authenticate", b"Bearer") in resp_hdrs

    # Scheme is case-insensitive, token is case-sensitive.
    for scheme in (b"Bearer", b"bearer", b"BEARER"):
        status, _, body = _drive(app, [(b"authorization", scheme + b" sekrit")])
        assert status == 200
        assert body == b"inner"

    # Websocket and unknown ASGI scopes fail closed without invoking inner app.
    called = False

    async def _recording(scope: dict, receive: Any, send: Any) -> None:
        nonlocal called
        called = True
        await _inner_app(scope, receive, send)

    guarded = _require_bearer_auth(_recording, "sekrit")
    sent: list[dict] = []

    async def recv() -> dict:
        return {}

    async def send(msg: dict) -> None:
        sent.append(msg)

    asyncio.run(
        guarded({"type": "websocket", "path": "/mcp", "headers": []}, recv, send)
    )
    assert not called
    assert sent == [{"type": "websocket.close", "code": 1008}]
    sent.clear()
    asyncio.run(guarded({"type": "custom", "path": "/mcp", "headers": []}, recv, send))
    assert not called
    assert sent == []


def test_http_exposure_and_token_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError):
        _validate_http_exposure("0.0.0.0", None)
    for host in ("127.0.0.1", "localhost", "::1"):
        _validate_http_exposure(host, None)
    _validate_http_exposure("0.0.0.0", "sekrit")

    for bad_token in ("", "   ", " sekrit", "sekrit ", "\tsekrit\n", " padded "):
        with pytest.raises(ValidationError, match="MCP_HTTP_AUTH_TOKEN"):
            AppConfig(MCP_HTTP_AUTH_TOKEN=bad_token)
        with pytest.raises(ValueError, match="MCP_HTTP_AUTH_TOKEN"):
            _validate_http_exposure("127.0.0.1", bad_token)
        with monkeypatch.context() as mp:
            mp.setattr(srv.settings, "MCP_HTTP_AUTH_TOKEN", None)
            mp.setenv("MCP_HTTP_AUTH_TOKEN", bad_token)
            with pytest.raises(ValueError, match="MCP_HTTP_AUTH_TOKEN"):
                asyncio.run(srv.serve_http(host="127.0.0.1", port=8080))


def test_symlink_and_permission_error_rejection_in_extract_and_js_manifests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pkg_dir = tmp_path / "pkg"
    pkg_dir.mkdir()
    (pkg_dir / "package.json").write_text('{"name": "demo"}', encoding="utf-8")
    from codebase_rag.parsers.js_ts import module_paths

    with monkeypatch.context() as mp:
        mp.setattr(
            module_paths,
            "read_checkout_bytes",
            lambda *_args, **_kwargs: (_ for _ in ()).throw(PermissionError("denied")),
        )
        assert _read_workspace_package_name(pkg_dir, tmp_path.resolve()) is None

    if os.name != "nt":
        repo, outside = tmp_path / "repo", tmp_path / "outside"
        repo.mkdir()
        outside.mkdir()
        secret_py = outside / "secret.py"
        secret_py.write_text("SECRET = 'top-secret'\n", encoding="utf-8")
        (repo / "linked.py").symlink_to(secret_py)

        updater = GraphUpdater.__new__(GraphUpdater)
        updater.repo_path = repo
        updater.ast_cache = {}
        assert updater._extract_source_code("proj.linked.f", "linked.py", 1, 1) is None
        assert (
            updater._extract_source_code("proj.outside.f", "../outside/secret.py", 1, 1)
            is None
        )

        secret_pkg = outside / "package.json"
        secret_pkg.write_text('{"name": "escaped-pkg"}', encoding="utf-8")
        sub_pkg = repo / "packages" / "a"
        sub_pkg.mkdir(parents=True)
        (sub_pkg / "package.json").symlink_to(secret_pkg)
        assert discover_js_workspace_packages(repo) == []
        assert _read_manifest(sub_pkg, repo) == {}
