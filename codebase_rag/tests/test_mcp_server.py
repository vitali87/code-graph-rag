import contextlib
import io
import os
import sys
import threading
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from codebase_rag import constants as cs
from codebase_rag.mcp import server as srv
from codebase_rag.mcp.server import get_project_root
from codebase_rag.types_defs import MCPInputSchema, MCPToolSchema


def test_get_project_root_resolution_precedence_and_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_repo, set_repo, cwd_dir = tmp_path / "env", tmp_path / "set", tmp_path / "cwd"
    for d in (env_repo, set_repo, cwd_dir):
        d.mkdir()
    (cwd_dir / "child").mkdir()
    file_target = tmp_path / "file.txt"
    file_target.write_text("x", encoding="utf-8")

    # Env var wins over settings; relative paths & symlinks resolve cleanly.
    with (
        patch.dict(os.environ, {"TARGET_REPO_PATH": str(env_repo)}),
        patch("codebase_rag.mcp.server.settings") as mock_settings,
    ):
        mock_settings.TARGET_REPO_PATH = str(set_repo)
        assert get_project_root() == env_repo.resolve()

    monkeypatch.chdir(cwd_dir)
    with patch.dict(os.environ, {"TARGET_REPO_PATH": "./child"}):
        res = get_project_root()
        assert res == (cwd_dir / "child").resolve()
        assert res.is_absolute()

    if os.name != "nt":
        link = tmp_path / "link_repo"
        link.symlink_to(env_repo)
        with patch.dict(os.environ, {"TARGET_REPO_PATH": str(link)}):
            assert get_project_root() == env_repo.resolve()

    # Settings used when env absent; None or empty string falls back to cwd.
    monkeypatch.delenv("TARGET_REPO_PATH", raising=False)
    monkeypatch.setenv("PWD", str(cwd_dir))
    with patch("codebase_rag.mcp.server.settings") as mock_settings:
        mock_settings.TARGET_REPO_PATH = str(set_repo)
        assert get_project_root() == set_repo.resolve()
        for blank in (None, ""):
            mock_settings.TARGET_REPO_PATH = blank
            assert get_project_root() == cwd_dir.resolve()

    # Nonexistent path & file path raise ValueError.
    with (
        patch.dict(
            os.environ, {"TARGET_REPO_PATH": "/path/that/does/not/exist/at/all"}
        ),
        pytest.raises(ValueError, match="Target repository path does not exist"),
    ):
        get_project_root()
    with (
        patch.dict(os.environ, {"TARGET_REPO_PATH": str(file_target)}),
        pytest.raises(ValueError, match="Target repository path is not a directory"),
    ):
        get_project_root()


@pytest.mark.asyncio
async def test_service_lifecycle_stdio_shutdown_and_plain_schema_messages() -> None:
    # _service_lifecycle releases Qdrant on normal exit & exception.
    for raise_err in (False, True):
        mock_ing = MagicMock()
        with patch.object(srv, "close_qdrant_client") as mock_close:
            if raise_err:
                err = RuntimeError("boom")
                with pytest.raises(RuntimeError), srv._service_lifecycle(mock_ing):
                    raise err
            else:
                with srv._service_lifecycle(mock_ing):
                    mock_ing.__enter__.assert_called_once()
                    mock_close.assert_not_called()
            mock_close.assert_called_once_with()
            mock_ing.__exit__.assert_called_once()

    # serve_stdio closes Qdrant and wakes claimed stdin on exit.
    mock_server = MagicMock()
    mock_server.run = AsyncMock(return_value=None)
    mock_server.create_initialization_options.return_value = {}
    mock_raw, mock_text = MagicMock(), MagicMock()

    @contextlib.asynccontextmanager
    async def _fake_stdio(
        stdin: object = None,
    ) -> AsyncIterator[tuple[MagicMock, MagicMock]]:
        assert stdin is not None
        yield (MagicMock(), MagicMock())

    @contextlib.contextmanager
    def _fake_claim():
        yield (mock_raw, mock_text)

    with (
        patch.object(srv, "create_server", return_value=(mock_server, MagicMock())),
        patch.object(srv, "_interruptible_stdio_stdin", side_effect=_fake_claim),
        patch.object(srv, "stdio_server", side_effect=_fake_stdio),
        patch.object(srv, "close_qdrant_client") as mock_close,
    ):
        await srv.serve_stdio()
    mock_close.assert_called_once_with()
    mock_server.run.assert_awaited_once()
    mock_raw.wake.assert_called_once_with()

    # Plain schema validation messages strip StrEnum reprs (#3890).
    schema = MCPToolSchema(
        name="explain_traceback",
        description="Explain a traceback",
        inputSchema=MCPInputSchema(
            type="object",
            properties={
                cs.MCPParamName.TRACEBACK_TEXT: {
                    "type": "string",
                    "description": "Traceback text",
                },
                cs.MCPParamName.PROJECT_NAME: {
                    "type": "string",
                    "default": cs.MCPParamName.PROJECT_NAME,
                },
            },
            required=[cs.MCPParamName.TRACEBACK_TEXT],
        ),
    )
    plain = srv._plain_input_schema(schema.inputSchema)
    assert all(type(k) is str for k in plain["properties"])
    assert all(type(r) is str for r in plain["required"])
    assert type(plain["properties"]["project_name"]["default"]) is str
    tools = MagicMock()
    tools.get_tool_schemas.return_value = [schema]
    err = srv._invalid_arguments(tools, "explain_traceback", {})
    assert err is not None
    assert "'traceback_text' is a required property" in err
    assert "MCPParamName" not in err


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX pipes and PTYs only")
def test_interruptible_stdio_stdin_primitives_and_diversion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Multibyte UTF-8 lines until EOF + wake unblocking a blocked reader thread.
    r1, w1 = os.pipe()
    wr1, ww1 = os.pipe()
    raw1 = srv._InterruptibleRawStdin(r1, False, wr1, ww1)
    reader1 = srv._UnownedTextWrapper(
        io.BufferedReader(raw1), encoding="utf-8", errors="replace"
    )
    try:
        os.write(w1, '{"a": "héllo"}\npartial'.encode())
        os.close(w1)
        assert reader1.readline() == '{"a": "héllo"}\n'
        assert reader1.readline() == "partial"
        assert reader1.readline() == ""
    finally:
        reader1.close()
        raw1.release()

    r2, w2 = os.pipe()
    wr2, ww2 = os.pipe()
    raw2 = srv._InterruptibleRawStdin(r2, False, wr2, ww2)
    reader2 = srv._UnownedTextWrapper(
        io.BufferedReader(raw2), encoding="utf-8", errors="replace"
    )
    out: list[str] = []
    done = threading.Event()
    t = threading.Thread(target=lambda: (out.append(reader2.readline()), done.set()))
    t.start()
    try:
        assert not done.wait(timeout=0.05)
        raw2.wake()
        assert done.wait(timeout=2.0)
        assert out == [""]
    finally:
        t.join(timeout=2.0)
        reader2.close()
        raw2.release()
        os.close(w2)

    # 2. EINTR retry, OSError EOF, idempotent release restoring diverted fd 0.
    r3, w3 = os.pipe()
    wr3, ww3 = os.pipe()
    raw3 = srv._InterruptibleRawStdin(r3, True, wr3, ww3)
    assert raw3.readable() is True
    os.write(w3, b"ok")
    orig_read = os.read
    calls = 0

    def _flaky(fd: int, n: int) -> bytes:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise InterruptedError
        if calls == 2:
            return orig_read(fd, n)
        raise OSError("broken")

    with monkeypatch.context() as mp:
        mp.setattr(os, "read", _flaky)
        buf = bytearray(8)
        assert raw3.readinto(buf) == 2
        assert bytes(buf[:2]) == b"ok"
        os.write(w3, b"x")
        assert raw3.readinto(buf) == 0
        dup2_calls: list[tuple[int, int]] = []
        mp.setattr(os, "dup2", lambda s, d: dup2_calls.append((s, d)))
        raw3.release()
        raw3.release()
        assert dup2_calls == [(r3, 0)]
    os.close(w3)

    # 3. fd 0 detection, _dup_above_std, _divert_stdin_fd & _interruptible_stdio_stdin error/happy paths.
    with monkeypatch.context() as mp:
        mp.setattr(
            sys, "stdin", SimpleNamespace(buffer=SimpleNamespace(fileno=lambda: 0))
        )
        assert srv._stdin_is_os_fd_zero() is True
        mp.setattr(
            sys, "stdin", SimpleNamespace(buffer=SimpleNamespace(fileno=lambda: 5))
        )
        assert srv._stdin_is_os_fd_zero() is False
        mp.setattr(
            sys,
            "stdin",
            SimpleNamespace(
                buffer=SimpleNamespace(
                    fileno=lambda: (_ for _ in ()).throw(OSError("no fd"))
                )
            ),
        )
        assert srv._stdin_is_os_fd_zero() is False

    rp, wp = os.pipe()
    try:
        duped = srv._dup_above_std(rp)
        assert duped >= 3
        os.close(duped)
    finally:
        os.close(rp)
        os.close(wp)

    with monkeypatch.context() as mp:
        dup2_c: list[tuple[int, int]] = []
        closed_c: list[int] = []
        mp.setattr(srv, "_dup_above_std", lambda _fd: 42)
        mp.setattr(os, "open", lambda _p, _f: 99)
        mp.setattr(os, "dup2", lambda s, d: dup2_c.append((s, d)))
        mp.setattr(os, "close", closed_c.append)
        assert srv._divert_stdin_fd() == (42, True)
        assert dup2_c == [(99, 0)]
        assert closed_c == [99]

        mp.setattr(
            srv,
            "_dup_above_std",
            lambda _fd: (_ for _ in ()).throw(OSError("dup fail")),
        )
        assert srv._divert_stdin_fd() is None

        mp.setattr(srv, "_dup_above_std", lambda _fd: 43)
        mp.setattr(
            os, "open", lambda _p, _f: (_ for _ in ()).throw(OSError("no devnull"))
        )
        assert srv._divert_stdin_fd() == (43, False)

        mp.setattr(os, "open", lambda _p, _f: 98)
        restored: list[tuple[int, int]] = []

        def _fail_first(s: int, d: int) -> None:
            restored.append((s, d))
            if s == 98:
                raise OSError("dup2 fail")

        mp.setattr(os, "dup2", _fail_first)
        assert srv._divert_stdin_fd() == (43, False)
        assert restored == [(98, 0), (43, 0)]

    with monkeypatch.context() as mp:
        mp.setattr(srv, "_stdin_is_os_fd_zero", lambda: True)
        mp.setattr(os, "pipe", lambda: (_ for _ in ()).throw(OSError("pipe fail")))
        with srv._interruptible_stdio_stdin() as claimed:
            assert claimed is None

    with monkeypatch.context() as mp:
        mp.setattr(srv, "_stdin_is_os_fd_zero", lambda: True)
        mp.setattr(srv, "_divert_stdin_fd", lambda: None)
        with srv._interruptible_stdio_stdin() as claimed:
            assert claimed is None
        r4, w4 = os.pipe()
        mp.setattr(srv, "_divert_stdin_fd", lambda: (r4, False))
        try:
            with srv._interruptible_stdio_stdin() as claimed:
                assert claimed is not None
                raw4, text4 = claimed
                os.write(w4, b"hi\n")
                assert text4.readline() == "hi\n"
                raw4.wake()
        finally:
            os.close(w4)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX PTYs only")
def test_stdio_server_exits_on_first_sigint_on_pty(tmp_path: Path) -> None:
    import pty
    import selectors
    import signal
    import subprocess
    import time

    repo = tmp_path / "empty"
    repo.mkdir()
    env = {
        **os.environ,
        "CGR_HOME": str(tmp_path / "cgr_home"),
        "GRAPH_BACKEND": "sqlite",
        "TARGET_REPO_PATH": str(repo),
        "CGR_SKIP_EMBEDDINGS": "1",
    }
    master_fd, slave_fd = pty.openpty()
    proc = subprocess.Popen(
        [sys.executable, "-m", "codebase_rag.mcp.server"],
        stdin=slave_fd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )
    os.close(slave_fd)
    try:
        assert proc.stderr is not None
        sel = selectors.DefaultSelector()
        sel.register(proc.stderr, selectors.EVENT_READ)
        seen = b""
        # Cold-importing codebase_rag.mcp.server with all extras can exceed 20s
        # under pytest -n auto CPU contention on CI workers; EOF still exits early.
        deadline = time.monotonic() + 90.0
        try:
            while time.monotonic() < deadline and b"Server created" not in seen:
                if sel.select(timeout=0.2):
                    chunk = os.read(proc.stderr.fileno(), 4096)
                    if not chunk:
                        break
                    seen += chunk
        finally:
            sel.close()
        assert b"Server created" in seen, (
            f"poll={proc.poll()} stderr={seen.decode('utf-8', errors='replace')!r}"
        )
        proc.send_signal(signal.SIGINT)
        assert proc.wait(timeout=15.0) == 0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5.0)
        os.close(master_fd)
