import contextlib
import os
import sys
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from codebase_rag.mcp import server as srv
from codebase_rag.mcp.server import get_project_root


class TestGetProjectRoot:
    """Test suite for get_project_root() function."""

    def test_uses_environment_variable_when_set(self, tmp_path: Path) -> None:
        """Test that TARGET_REPO_PATH environment variable takes priority."""
        test_path = tmp_path / "test_repo"
        test_path.mkdir()

        with patch.dict(os.environ, {"TARGET_REPO_PATH": str(test_path)}):
            result = get_project_root()

        assert result == test_path.resolve()

    def test_uses_settings_when_env_not_set(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Test that settings.TARGET_REPO_PATH is used when env var is not set."""
        test_path = tmp_path / "settings_repo"
        test_path.mkdir()

        monkeypatch.delenv("TARGET_REPO_PATH", raising=False)
        with patch("codebase_rag.mcp.server.settings") as mock_settings:
            mock_settings.TARGET_REPO_PATH = str(test_path)
            result = get_project_root()

        assert result == test_path.resolve()

    def test_defaults_to_cwd_when_not_configured(
        self, tmp_path: Path, monkeypatch: Any
    ) -> None:
        """Test that current working directory is used when TARGET_REPO_PATH is not set."""
        test_cwd = tmp_path / "current_dir"
        test_cwd.mkdir()

        monkeypatch.chdir(test_cwd)
        monkeypatch.setenv("PWD", str(test_cwd))

        if "TARGET_REPO_PATH" in os.environ:
            monkeypatch.delenv("TARGET_REPO_PATH")

        with patch("codebase_rag.mcp.server.settings") as mock_settings:
            mock_settings.TARGET_REPO_PATH = None
            result = get_project_root()

        assert result == test_cwd.resolve()

    def test_defaults_to_cwd_when_empty_string(
        self, tmp_path: Path, monkeypatch: Any
    ) -> None:
        """Test that empty string in settings falls back to cwd."""
        test_cwd = tmp_path / "current_dir"
        test_cwd.mkdir()

        monkeypatch.chdir(test_cwd)
        monkeypatch.setenv("PWD", str(test_cwd))

        if "TARGET_REPO_PATH" in os.environ:
            monkeypatch.delenv("TARGET_REPO_PATH")

        with patch("codebase_rag.mcp.server.settings") as mock_settings:
            mock_settings.TARGET_REPO_PATH = ""
            result = get_project_root()

        assert result == test_cwd.resolve()

    def test_env_var_takes_priority_over_settings(self, tmp_path: Path) -> None:
        """Test that environment variable takes priority over settings."""
        env_path = tmp_path / "env_repo"
        settings_path = tmp_path / "settings_repo"
        env_path.mkdir()
        settings_path.mkdir()

        with patch.dict(os.environ, {"TARGET_REPO_PATH": str(env_path)}):
            with patch("codebase_rag.mcp.server.settings") as mock_settings:
                mock_settings.TARGET_REPO_PATH = str(settings_path)
                result = get_project_root()

        assert result == env_path.resolve()

    def test_raises_error_when_path_does_not_exist(self) -> None:
        """Test that ValueError is raised when the path does not exist."""
        nonexistent_path = "/path/that/does/not/exist/at/all"

        with patch.dict(os.environ, {"TARGET_REPO_PATH": nonexistent_path}):
            with pytest.raises(
                ValueError, match="Target repository path does not exist"
            ):
                get_project_root()

    def test_raises_error_when_path_is_file(self, tmp_path: Path) -> None:
        """Test that ValueError is raised when the path is a file, not a directory."""
        test_file = tmp_path / "test_file.txt"
        test_file.write_text(encoding="utf-8", data="test content")

        with patch.dict(os.environ, {"TARGET_REPO_PATH": str(test_file)}):
            with pytest.raises(
                ValueError, match="Target repository path is not a directory"
            ):
                get_project_root()

    def test_resolves_relative_paths(self, tmp_path: Path, monkeypatch: Any) -> None:
        """Test that relative paths are resolved to absolute paths."""
        parent = tmp_path / "parent"
        child = parent / "child"
        child.mkdir(parents=True)

        monkeypatch.chdir(parent)

        with patch.dict(os.environ, {"TARGET_REPO_PATH": "./child"}):
            result = get_project_root()

        assert result == child.resolve()
        assert result.is_absolute()

    @pytest.mark.skipif(
        os.name == "nt", reason="Symlinks require special privileges on Windows"
    )
    def test_handles_symlinks(self, tmp_path: Path) -> None:
        """Test that symlinks are resolved correctly."""
        real_path = tmp_path / "real_repo"
        real_path.mkdir()
        symlink_path = tmp_path / "symlink_repo"
        symlink_path.symlink_to(real_path)

        with patch.dict(os.environ, {"TARGET_REPO_PATH": str(symlink_path)}):
            result = get_project_root()

        assert result == real_path.resolve()

    def test_defaults_to_cwd_without_error(
        self, tmp_path: Path, monkeypatch: Any
    ) -> None:
        """Test that defaulting to cwd works correctly without raising errors."""
        test_cwd = tmp_path / "current_dir"
        test_cwd.mkdir()
        monkeypatch.chdir(test_cwd)
        monkeypatch.setenv("PWD", str(test_cwd))

        if "TARGET_REPO_PATH" in os.environ:
            monkeypatch.delenv("TARGET_REPO_PATH")

        with patch("codebase_rag.mcp.server.settings") as mock_settings:
            mock_settings.TARGET_REPO_PATH = None
            result = get_project_root()

        assert result == test_cwd.resolve()
        assert result.exists()
        assert result.is_dir()

    def test_works_with_actual_cwd(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Integration test: verify it works with the actual current working directory."""
        actual_cwd = Path.cwd()

        monkeypatch.delenv("TARGET_REPO_PATH", raising=False)
        with patch("codebase_rag.mcp.server.settings") as mock_settings:
            mock_settings.TARGET_REPO_PATH = None
            result = get_project_root()

        assert result == actual_cwd.resolve()
        assert result.exists()
        assert result.is_dir()


class TestServiceLifecycle:
    """Tests that the MCP server lifecycle releases the Qdrant client."""

    def test_service_lifecycle_closes_qdrant_on_exit(self) -> None:
        mock_ingestor = MagicMock()

        with patch.object(srv, "close_qdrant_client") as mock_close:
            with srv._service_lifecycle(mock_ingestor):
                mock_ingestor.__enter__.assert_called_once()
                mock_close.assert_not_called()
            mock_close.assert_called_once_with()
            mock_ingestor.__exit__.assert_called_once()

    def test_service_lifecycle_closes_qdrant_on_exception(self) -> None:
        mock_ingestor = MagicMock()

        with patch.object(srv, "close_qdrant_client") as mock_close:
            lifecycle = srv._service_lifecycle(mock_ingestor)
            with pytest.raises(RuntimeError):
                with lifecycle:
                    raise RuntimeError("boom")
            mock_close.assert_called_once_with()
            mock_ingestor.__exit__.assert_called_once()


class TestServeStdioShutdown:
    """Tests that serve_stdio releases the Qdrant lock on shutdown."""

    async def test_serve_stdio_closes_qdrant_client_on_shutdown(self) -> None:
        mock_ingestor = MagicMock()
        mock_server = MagicMock()
        mock_server.run = AsyncMock()
        mock_server.create_initialization_options = MagicMock(return_value=MagicMock())

        @contextlib.asynccontextmanager
        async def fake_stdio() -> AsyncIterator[tuple[MagicMock, MagicMock]]:
            yield (MagicMock(), MagicMock())

        with patch.object(
            srv, "create_server", return_value=(mock_server, mock_ingestor)
        ):
            with patch.object(srv, "stdio_server", fake_stdio):
                with patch.object(srv, "close_qdrant_client") as mock_close:
                    await srv.serve_stdio()

        mock_close.assert_called_once_with()
        mock_server.run.assert_awaited_once()


class TestPlainSchemaValidationMessages:
    """Missing required parameters render plain string names, not StrEnum reprs (#3890)."""

    def test_invalid_arguments_renders_plain_required_param_name(self) -> None:
        from codebase_rag import constants as cs
        from codebase_rag.types_defs import MCPInputSchema, MCPToolSchema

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
                    cs.MCPParamName.PATHS: {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    cs.MCPParamName.PROJECT_NAME: {
                        "type": "string",
                        "default": cs.MCPParamName.PROJECT_NAME,
                    },
                    cs.MCPParamName.DEPTH: {
                        "type": "integer",
                        "minimum": 1,
                    },
                    "extra_map": {
                        "type": "object",
                        "additionalProperties": {"type": "string"},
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
class TestInterruptibleStdioStdin:
    """Tests that stdio MCP server unblocks stdin on the first Ctrl-C (#3690)."""

    def test_reads_lines_and_multibyte_utf8_until_eof(self) -> None:
        import io

        read_fd, write_fd = os.pipe()
        wake_r, wake_w = os.pipe()
        raw = srv._InterruptibleRawStdin(read_fd, False, wake_r, wake_w)
        reader = srv._UnownedTextWrapper(
            io.BufferedReader(raw), encoding="utf-8", errors="replace"
        )
        try:
            os.write(write_fd, '{"a": "héllo"}\npartial'.encode())
            os.close(write_fd)
            assert reader.readline() == '{"a": "héllo"}\n'
            assert reader.readline() == "partial"
            assert reader.readline() == ""
        finally:
            reader.close()
            raw.release()

    def test_wake_unblocks_waiting_readline_thread(self) -> None:
        import io
        import threading

        read_fd, write_fd = os.pipe()
        wake_r, wake_w = os.pipe()
        raw = srv._InterruptibleRawStdin(read_fd, False, wake_r, wake_w)
        reader = srv._UnownedTextWrapper(
            io.BufferedReader(raw), encoding="utf-8", errors="replace"
        )
        result: list[str] = []
        done = threading.Event()

        def worker() -> None:
            result.append(reader.readline())
            done.set()

        thread = threading.Thread(target=worker)
        thread.start()
        try:
            assert not done.wait(timeout=0.05)
            raw.wake()
            assert done.wait(timeout=2.0)
            assert result == [""]
        finally:
            thread.join(timeout=2.0)
            reader.close()
            raw.release()
            os.close(write_fd)

    def test_stdio_server_exits_on_first_sigint_on_pty(self, tmp_path: Path) -> None:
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
            deadline = time.monotonic() + 20.0
            try:
                while time.monotonic() < deadline and b"Server created" not in seen:
                    if sel.select(timeout=0.2):
                        chunk = os.read(proc.stderr.fileno(), 4096)
                        if not chunk:
                            break
                        seen += chunk
            finally:
                sel.close()
            assert b"Server created" in seen, seen.decode("utf-8", errors="replace")

            proc.send_signal(signal.SIGINT)
            rc = proc.wait(timeout=5.0)
            assert rc == 0
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5.0)
            os.close(master_fd)

    def test_stdin_fd_zero_and_dup_above_std(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from types import SimpleNamespace

        monkeypatch.setattr(
            sys, "stdin", SimpleNamespace(buffer=SimpleNamespace(fileno=lambda: 0))
        )
        assert srv._stdin_is_os_fd_zero() is True

        monkeypatch.setattr(
            sys, "stdin", SimpleNamespace(buffer=SimpleNamespace(fileno=lambda: 5))
        )
        assert srv._stdin_is_os_fd_zero() is False

        def _bad_fileno() -> int:
            raise OSError("not a real fd")

        monkeypatch.setattr(
            sys, "stdin", SimpleNamespace(buffer=SimpleNamespace(fileno=_bad_fileno))
        )
        assert srv._stdin_is_os_fd_zero() is False

        r_fd, w_fd = os.pipe()
        try:
            duped = srv._dup_above_std(r_fd)
            try:
                assert duped >= 3
            finally:
                os.close(duped)
        finally:
            os.close(r_fd)
            os.close(w_fd)

    def test_divert_stdin_fd_success_and_error_branches(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        dup2_calls: list[tuple[int, int]] = []
        closed: list[int] = []

        monkeypatch.setattr(srv, "_dup_above_std", lambda fd: 42)
        monkeypatch.setattr(os, "open", lambda path, flags: 99)
        monkeypatch.setattr(os, "dup2", lambda src, dst: dup2_calls.append((src, dst)))
        monkeypatch.setattr(os, "close", closed.append)
        assert srv._divert_stdin_fd() == (42, True)
        assert dup2_calls == [(99, 0)]
        assert closed == [99]

        def _fail_dup(_fd: int) -> int:
            raise OSError("dup failed")

        monkeypatch.setattr(srv, "_dup_above_std", _fail_dup)
        assert srv._divert_stdin_fd() is None

        monkeypatch.setattr(srv, "_dup_above_std", lambda fd: 43)

        def _fail_open(_path: str, _flags: int) -> int:
            raise OSError("no devnull")

        monkeypatch.setattr(os, "open", _fail_open)
        assert srv._divert_stdin_fd() == (43, False)

        monkeypatch.setattr(os, "open", lambda path, flags: 98)
        restored: list[tuple[int, int]] = []

        def _fail_first_dup2(src: int, dst: int) -> None:
            restored.append((src, dst))
            if src == 98:
                raise OSError("dup2 failed")

        monkeypatch.setattr(os, "dup2", _fail_first_dup2)
        assert srv._divert_stdin_fd() == (43, False)
        assert restored == [(98, 0), (43, 0)]

    def test_raw_stdin_retries_eintr_handles_oserror_and_releases_diverted(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        read_fd, write_fd = os.pipe()
        wake_r, wake_w = os.pipe()
        raw = srv._InterruptibleRawStdin(read_fd, True, wake_r, wake_w)
        assert raw.readable() is True

        os.write(write_fd, b"ok")
        orig_read = os.read
        calls = 0

        def _flaky_read(fd: int, n: int) -> bytes:
            nonlocal calls
            calls += 1
            if calls == 1:
                raise InterruptedError
            if calls == 2:
                return orig_read(fd, n)
            raise OSError("read broken")

        monkeypatch.setattr(os, "read", _flaky_read)
        buf = bytearray(8)
        assert raw.readinto(buf) == 2
        assert bytes(buf[:2]) == b"ok"

        os.write(write_fd, b"x")
        assert raw.readinto(buf) == 0

        dup2_calls: list[tuple[int, int]] = []
        monkeypatch.setattr(os, "dup2", lambda src, dst: dup2_calls.append((src, dst)))
        raw.release()
        raw.release()  # idempotent second call
        assert dup2_calls == [(read_fd, 0)]
        os.close(write_fd)

    def test_interruptible_stdio_stdin_context_manager_paths(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(srv, "_stdin_is_os_fd_zero", lambda: True)

        def _fail_pipe() -> tuple[int, int]:
            raise OSError("pipe failed")

        monkeypatch.setattr(os, "pipe", _fail_pipe)
        with srv._interruptible_stdio_stdin() as claimed:
            assert claimed is None

        monkeypatch.undo()
        monkeypatch.setattr(srv, "_stdin_is_os_fd_zero", lambda: True)
        monkeypatch.setattr(srv, "_divert_stdin_fd", lambda: None)
        with srv._interruptible_stdio_stdin() as claimed:
            assert claimed is None

        r_fd, w_fd = os.pipe()
        monkeypatch.setattr(srv, "_divert_stdin_fd", lambda: (r_fd, False))
        try:
            with srv._interruptible_stdio_stdin() as claimed:
                assert claimed is not None
                raw, text = claimed
                os.write(w_fd, b"hi\n")
                assert text.readline() == "hi\n"
                raw.wake()
        finally:
            os.close(w_fd)

    @pytest.mark.asyncio
    async def test_serve_stdio_wakes_claimed_stdin_on_exit(self) -> None:
        mock_server = MagicMock()
        mock_server.create_initialization_options.return_value = {}
        mock_server.run = AsyncMock(return_value=None)
        mock_ingestor = MagicMock()
        mock_raw = MagicMock()
        mock_text = MagicMock()

        @contextlib.asynccontextmanager
        async def _fake_stdio_server(stdin: object = None):  # noqa: ANN202
            assert stdin is not None
            yield (MagicMock(), MagicMock())

        @contextlib.contextmanager
        def _fake_claim():  # noqa: ANN202
            yield (mock_raw, mock_text)

        with (
            patch.object(
                srv, "create_server", return_value=(mock_server, mock_ingestor)
            ),
            patch.object(srv, "_interruptible_stdio_stdin", side_effect=_fake_claim),
            patch.object(srv, "stdio_server", side_effect=_fake_stdio_server),
            patch.object(srv, "close_qdrant_client"),
        ):
            await srv.serve_stdio()

        mock_raw.wake.assert_called_once_with()
