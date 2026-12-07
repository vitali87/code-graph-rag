# Follow-up to #808/#809: the loopback default made the unauthenticated
# StreamableHTTP endpoint safe by default, but intentional remote exposure
# still had NO auth at all. serve_http now refuses a non-loopback bind
# without a configured token, and a configured token puts bearer-auth
# middleware (constant-time compare) in front of the mount.
from __future__ import annotations

import asyncio
from typing import Any

import pytest

from codebase_rag.mcp.server import _require_bearer_auth, _validate_http_exposure


async def _inner_app(scope: dict, receive: Any, send: Any) -> None:
    await send({"type": "http.response.start", "status": 200, "headers": []})
    await send({"type": "http.response.body", "body": b"inner"})


def _drive(app: Any, headers: list[tuple[bytes, bytes]]) -> tuple[int, bytes]:
    scope = {"type": "http", "method": "POST", "headers": headers, "path": "/mcp"}
    sent: list[dict] = []

    async def receive() -> dict:
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message: dict) -> None:
        sent.append(message)

    asyncio.run(app(scope, receive, send))
    status = next(m["status"] for m in sent if m["type"] == "http.response.start")
    body = b"".join(
        m.get("body", b"") for m in sent if m["type"] == "http.response.body"
    )
    return status, body


def test_missing_bearer_is_rejected() -> None:
    app = _require_bearer_auth(_inner_app, "sekrit")
    status, _ = _drive(app, [])
    assert status == 401


def test_wrong_bearer_is_rejected() -> None:
    app = _require_bearer_auth(_inner_app, "sekrit")
    status, _ = _drive(app, [(b"authorization", b"Bearer wrong")])
    assert status == 401


def test_correct_bearer_passes_through() -> None:
    app = _require_bearer_auth(_inner_app, "sekrit")
    status, body = _drive(app, [(b"authorization", b"Bearer sekrit")])
    assert status == 200
    assert body == b"inner"


def test_scheme_is_case_insensitive() -> None:
    # RFC 7235: the auth SCHEME compares case-insensitively; the token
    # itself stays case-sensitive
    app = _require_bearer_auth(_inner_app, "sekrit")
    status, _ = _drive(app, [(b"authorization", b"bearer sekrit")])
    assert status == 200
    status, _ = _drive(app, [(b"authorization", b"BEARER sekrit")])
    assert status == 200
    status, _ = _drive(app, [(b"authorization", b"Bearer SEKRIT")])
    assert status == 401


def test_rejection_carries_www_authenticate() -> None:
    app = _require_bearer_auth(_inner_app, "sekrit")
    scope = {"type": "http", "method": "POST", "headers": [], "path": "/mcp"}
    sent: list[dict] = []

    async def receive() -> dict:
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message: dict) -> None:
        sent.append(message)

    asyncio.run(app(scope, receive, send))
    start = next(m for m in sent if m["type"] == "http.response.start")
    assert (b"www-authenticate", b"Bearer") in [
        (k.lower(), v) for k, v in start["headers"]
    ]


def test_non_loopback_bind_without_token_refuses() -> None:
    with pytest.raises(ValueError):
        _validate_http_exposure("0.0.0.0", None)


def test_loopback_bind_without_token_is_fine() -> None:
    _validate_http_exposure("127.0.0.1", None)
    _validate_http_exposure("localhost", None)
    _validate_http_exposure("::1", None)


def test_non_loopback_bind_with_token_is_fine() -> None:
    _validate_http_exposure("0.0.0.0", "sekrit")


def test_websocket_and_unknown_scopes_fail_closed() -> None:
    called = False

    async def _recording_app(scope: dict, receive: Any, send: Any) -> None:
        nonlocal called
        called = True
        await _inner_app(scope, receive, send)

    app = _require_bearer_auth(_recording_app, "sekrit")
    sent: list[dict] = []

    async def receive() -> dict:
        return {}

    async def send(message: dict) -> None:
        sent.append(message)

    asyncio.run(
        app({"type": "websocket", "path": "/mcp", "headers": []}, receive, send)
    )
    assert not called
    assert sent == [{"type": "websocket.close", "code": 1008}]

    sent.clear()
    asyncio.run(app({"type": "custom", "path": "/mcp", "headers": []}, receive, send))
    assert not called
    assert sent == []


@pytest.mark.parametrize("bad_token", ["", "   ", " sekrit", "sekrit ", "\tsekrit\n"])
def test_whitespace_or_untrimmed_auth_token_rejected(bad_token: str) -> None:
    from pydantic import ValidationError

    from codebase_rag.config import AppConfig

    with pytest.raises(ValidationError, match="MCP_HTTP_AUTH_TOKEN"):
        AppConfig(MCP_HTTP_AUTH_TOKEN=bad_token)

    with pytest.raises(ValueError, match="MCP_HTTP_AUTH_TOKEN"):
        _validate_http_exposure("127.0.0.1", bad_token)


@pytest.mark.parametrize("raw_env", ["", "   ", " padded ", "sekrit ", " sekrit"])
def test_empty_env_auth_token_rejected_before_serving(
    monkeypatch: pytest.MonkeyPatch,
    raw_env: str,
) -> None:
    import asyncio

    import codebase_rag.mcp.server as srv

    monkeypatch.setattr(srv.settings, "MCP_HTTP_AUTH_TOKEN", None)
    monkeypatch.setenv("MCP_HTTP_AUTH_TOKEN", raw_env)
    with pytest.raises(ValueError, match="MCP_HTTP_AUTH_TOKEN"):
        asyncio.run(srv.serve_http(host="127.0.0.1", port=8080))


def test_workspace_package_name_handles_permission_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    from pathlib import Path

    from codebase_rag.parsers.js_ts.module_paths import _read_workspace_package_name

    pkg_dir = Path(tmp_path) / "pkg"
    pkg_dir.mkdir()
    manifest = pkg_dir / "package.json"
    manifest.write_text('{"name": "demo"}', encoding="utf-8")

    def _boom(self: Path) -> bool:
        raise PermissionError("denied")

    monkeypatch.setattr(Path, "is_symlink", _boom)
    assert _read_workspace_package_name(pkg_dir, Path(tmp_path).resolve()) is None


@pytest.mark.skipif(__import__("os").name == "nt", reason="symlinks require POSIX")
def test_extract_source_code_and_js_manifest_reject_symlinks(
    tmp_path: Any,
) -> None:
    from pathlib import Path

    from codebase_rag.graph_updater import GraphUpdater
    from codebase_rag.parsers.js_ts.module_paths import (
        _read_manifest,
        discover_js_workspace_packages,
    )

    repo = Path(tmp_path) / "repo"
    repo.mkdir()
    outside = Path(tmp_path) / "outside"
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
    pkg_dir = repo / "packages" / "a"
    pkg_dir.mkdir(parents=True)
    (pkg_dir / "package.json").symlink_to(secret_pkg)

    assert discover_js_workspace_packages(repo) == []
    assert _read_manifest(pkg_dir, repo) == {}
