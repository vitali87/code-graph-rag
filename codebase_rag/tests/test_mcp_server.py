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
            [sys.executable, "-m", "codebase_rag.cli", "mcp-server"],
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
