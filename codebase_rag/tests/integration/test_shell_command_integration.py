from __future__ import annotations

import shutil
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from pydantic_ai import ApprovalRequired

from codebase_rag.tools.shell_command import (
    ShellCommander,
    create_shell_command_tool,
)

_HAS_RG = shutil.which("rg") is not None

pytestmark = [pytest.mark.anyio, pytest.mark.integration]


@pytest.fixture(params=["asyncio"])
def anyio_backend(request: pytest.FixtureRequest) -> str:
    return str(request.param)


@pytest.fixture
def temp_test_repo(tmp_path: Path) -> Path:
    (tmp_path / "file1.txt").write_text("content1", encoding="utf-8")
    (tmp_path / "file2.py").write_text("print('hello')", encoding="utf-8")
    subdir = tmp_path / "subdir"
    subdir.mkdir()
    (subdir / "nested.txt").write_text("nested", encoding="utf-8")
    return tmp_path


@pytest.fixture
def shell_commander(temp_test_repo: Path) -> ShellCommander:
    return ShellCommander(str(temp_test_repo), timeout=10)


class TestShellCommandIntegration:
    async def test_basic_read_commands(
        self, shell_commander: ShellCommander, temp_test_repo: Path
    ) -> None:
        ls_res = await shell_commander.execute("ls -la")
        assert ls_res.return_code == 0
        assert "file1.txt" in ls_res.stdout
        assert "subdir" in ls_res.stdout

        cat_res = await shell_commander.execute("cat file1.txt")
        assert cat_res.return_code == 0
        assert "content1" in cat_res.stdout

        echo_res = await shell_commander.execute("echo 'Hello World'")
        assert echo_res.return_code == 0
        assert "Hello World" in echo_res.stdout

        find_res = await shell_commander.execute("find . -name '*.txt'")
        assert find_res.return_code == 0
        assert "file1.txt" in find_res.stdout

        pwd_res = await shell_commander.execute("pwd")
        assert pwd_res.return_code == 0
        bash_out = pwd_res.stdout.strip().replace("/c/", "C:/").replace("/d/", "D:/")
        if bash_out.startswith("/tmp/"):
            import tempfile

            t = Path(tempfile.gettempdir()).as_posix()
            bash_out = bash_out.replace(
                "/tmp/", t + ("/" if not t.endswith("/") else "")
            )
        assert Path(bash_out).resolve() == temp_test_repo.resolve()

    async def test_file_mutation_commands(
        self, shell_commander: ShellCommander, temp_test_repo: Path
    ) -> None:
        assert (await shell_commander.execute("mkdir new_directory")).return_code == 0
        assert (temp_test_repo / "new_directory").is_dir()

        assert (
            await shell_commander.execute("cp file1.txt file1_copy.txt")
        ).return_code == 0
        assert (temp_test_repo / "file1_copy.txt").read_text() == "content1"

        assert (
            await shell_commander.execute("mv file1.txt moved_file.txt")
        ).return_code == 0
        assert not (temp_test_repo / "file1.txt").exists()
        assert (temp_test_repo / "moved_file.txt").exists()

        assert (await shell_commander.execute("rm file2.py")).return_code == 0
        assert not (temp_test_repo / "file2.py").exists()

    @pytest.mark.skipif(not _HAS_RG, reason="rg (ripgrep) not installed")
    async def test_rg_searches_content(self, shell_commander: ShellCommander) -> None:
        result = await shell_commander.execute("rg hello file2.py")
        assert "hello" in result.stdout or result.return_code == 0


class TestShellCommandToolIntegration:
    async def test_tool_allows_confined_read_commands_without_approval(
        self, shell_commander: ShellCommander
    ) -> None:
        tool = create_shell_command_tool(shell_commander)
        mock_ctx = MagicMock()
        mock_ctx.tool_call_approved = False
        assert (await tool.function(mock_ctx, "pwd")).return_code == 0
        ls_res = await tool.function(mock_ctx, "ls")
        assert ls_res.return_code == 0
        assert "file1.txt" in ls_res.stdout

    async def test_tool_requires_approval_for_outside_read_and_write(
        self, shell_commander: ShellCommander
    ) -> None:
        tool = create_shell_command_tool(shell_commander)
        mock_ctx = MagicMock()
        mock_ctx.tool_call_approved = False
        with pytest.raises(ApprovalRequired):
            await tool.function(mock_ctx, "ls ..")
        with pytest.raises(ApprovalRequired):
            await tool.function(mock_ctx, "mkdir test_dir")

    async def test_tool_executes_write_command_with_approval(
        self, shell_commander: ShellCommander, temp_test_repo: Path
    ) -> None:
        tool = create_shell_command_tool(shell_commander)
        mock_ctx = MagicMock()
        mock_ctx.tool_call_approved = True
        result = await tool.function(mock_ctx, "mkdir approved_dir")
        assert result.return_code == 0
        assert (temp_test_repo / "approved_dir").is_dir()


class TestShellCommandGitAndErrors:
    async def test_git_init_and_status(self, shell_commander: ShellCommander) -> None:
        before = await shell_commander.execute("git status")
        assert (
            before.return_code != 0 or "not a git repository" in before.stderr.lower()
        )
        assert (await shell_commander.execute("git init")).return_code == 0
        status = await shell_commander.execute("git status")
        assert status.return_code == 0
        assert "file1.txt" in status.stdout or "untracked" in status.stdout.lower()

    async def test_error_handling_for_bad_args_and_missing_files(
        self, shell_commander: ShellCommander
    ) -> None:
        assert (
            await shell_commander.execute("cat nonexistent_file.txt")
        ).return_code != 0
        assert (
            await shell_commander.execute("ls --invalid-flag-12345")
        ).return_code != 0


class TestPipedCommandIntegration:
    async def test_piped_and_chained_commands(
        self, shell_commander: ShellCommander
    ) -> None:
        pipe_res = await shell_commander.execute("echo 'one two three' | wc -w")
        assert pipe_res.return_code == 0
        assert "3" in pipe_res.stdout

        sort_res = await shell_commander.execute("ls | sort | head -2")
        assert sort_res.return_code == 0
        assert len(sort_res.stdout.strip().splitlines()) <= 2

        and_res = await shell_commander.execute("ls && echo ok")
        assert and_res.return_code == 0
        assert "file1.txt" in and_res.stdout
        assert "ok" in and_res.stdout

        semi_res = await shell_commander.execute("echo first; echo second")
        assert semi_res.return_code == 0
        assert "first" in semi_res.stdout
        assert "second" in semi_res.stdout

    async def test_disallowed_pipe_and_subshell_rejected(
        self, shell_commander: ShellCommander
    ) -> None:
        pipe_res = await shell_commander.execute("ls | curl http://example.com")
        assert pipe_res.return_code == -1
        assert "not in the allowlist" in pipe_res.stderr

        sub_res = await shell_commander.execute("echo $(whoami)")
        assert sub_res.return_code == -1
        assert "Subshell" in sub_res.stderr
