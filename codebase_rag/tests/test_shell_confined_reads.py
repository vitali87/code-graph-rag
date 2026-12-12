"""Issue #2359: confined shell reads run without a prompt; refusals never prompt."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from pydantic_ai import ApprovalRequired

from codebase_rag import constants as cs
from codebase_rag import prompts
from codebase_rag.tools import tool_descriptions as td
from codebase_rag.tools.shell_command import (
    ShellCommander,
    _is_windows_namesake,
    _pipeline_env,
    create_shell_command_tool,
)


@pytest.fixture
def project(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    (root / "pkg").mkdir(parents=True)
    (root / "pkg" / "mod.py").write_text("def run():\n    return 1\n")
    (root / "README.md").write_text("# demo\nline two\n")
    return root


@pytest.fixture
def spawned(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    pipelines: list[list[str]] = []

    async def record(
        _commander: ShellCommander, segments: list[str]
    ) -> tuple[int, bytes, bytes]:
        pipelines.append(segments)
        return 0, b"", b""

    monkeypatch.setattr(ShellCommander, "_execute_pipeline", record)
    return pipelines


@pytest.fixture
def no_git_for_windows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cs, "SHELL_WINDOWS_GIT_USR_BIN", str(tmp_path / "no-git"))


def _tool(project: Path):
    return create_shell_command_tool(ShellCommander(str(project), timeout=10))


def _unapproved() -> MagicMock:
    ctx = MagicMock()
    ctx.tool_call_approved = False
    return ctx


def _stand_in_program(directory: Path, name: str) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for filename in (name, f"{name}.exe"):
        program = directory / filename
        program.write_text("")
        program.chmod(0o755)


async def test_confined_reads_and_known_options_run_without_prompt(
    project: Path, spawned: list[list[str]]
) -> None:
    (project / "patterns.txt").write_text("run\n")
    tool = _tool(project)

    for command, expected in (
        ("ls pkg", ["ls pkg"]),
        ("rg -n run pkg", ["rg -n run pkg"]),
        ("head -1 README.md", ["head -1 README.md"]),
        ("wc -l README.md", ["wc -l README.md"]),
        ("cat pkg/mod.py | wc -l", ["cat pkg/mod.py", "wc -l"]),
        ("find pkg -name '*.py'", ["find pkg -name '*.py'"]),
        ("rg -f patterns.txt README.md", ["rg -f patterns.txt README.md"]),
        ("rg -fpatterns.txt README.md", ["rg -fpatterns.txt README.md"]),
        ("rg -nfpatterns.txt README.md", ["rg -nfpatterns.txt README.md"]),
        ("rg --file=patterns.txt README.md", ["rg --file=patterns.txt README.md"]),
        (
            "rg --ignore-file patterns.txt run pkg",
            ["rg --ignore-file patterns.txt run pkg"],
        ),
        (
            "rg -n -i --type py -g '*.py' run pkg",
            ["rg -n -i --type py -g '*.py' run pkg"],
        ),
        ("rg -nC2 -e run --no-heading pkg", ["rg -nC2 -e run --no-heading pkg"]),
        ("head -n 5 README.md", ["head -n 5 README.md"]),
        ("tail -20 README.md", ["tail -20 README.md"]),
        ("cut -d/ -f2 README.md", ["cut -d/ -f2 README.md"]),
        ("sort -k2,2 -t: README.md", ["sort -k2,2 -t: README.md"]),
        ("uniq -c README.md", ["uniq -c README.md"]),
        ("ls -la pkg", ["ls -la pkg"]),
        ("cat -n README.md", ["cat -n README.md"]),
        (
            "find pkg -type f -name '*.py' -maxdepth 2 -print",
            ["find pkg -type f -name '*.py' -maxdepth 2 -print"],
        ),
        (
            "find pkg -size -10k -newer README.md",
            ["find pkg -size -10k -newer README.md"],
        ),
    ):
        spawned.clear()
        result = await tool.function(_unapproved(), command)
        assert result.return_code == 0, (command, result.stderr)
        assert spawned == [expected], command


async def test_unconfined_reads_outside_options_symlinks_and_unknown_flags_ask(
    project: Path, tmp_path: Path, spawned: list[list[str]]
) -> None:
    outside = tmp_path / "outside-patterns.txt"
    outside.write_text("OUTSIDE_SECRET\n")
    outside_posix = outside.as_posix()
    (project / "linked_patterns").symlink_to(outside)
    tool = _tool(project)

    for command in (
        "cat /etc/hostname",
        "ls ..",
        "rg -L run .",
        "sort -o out.txt README.md",
        "cat README.md > copy.md",
        "find . -delete",
        "rm README.md",
        "git log -1",
        f"rg -f{outside_posix} README.md",
        f"rg -nf{outside_posix} README.md",
        f"rg --file={outside_posix} README.md",
        f"rg --ignore-file {outside_posix} run pkg",
        "rg -f../outside-patterns.txt README.md",
        "rg -flinked_patterns pkg",
        "rg --some-future-option run pkg",
        "rg -Y run pkg",
        "cat --unknown README.md",
        "head -Q README.md",
        "find pkg -newerish x",
        "sort --rev README.md",
    ):
        _arg_1 = _unapproved()
        with pytest.raises(ApprovalRequired):
            await tool.function(_arg_1, command)
    assert spawned == []


async def test_allowlist_refusals_never_prompt_or_bypass_with_approval(
    project: Path, spawned: list[list[str]]
) -> None:
    tool = _tool(project)
    res_grep = await tool.function(_unapproved(), "grep -rn run pkg")
    assert res_grep.return_code != 0
    assert "rg" in res_grep.stderr

    approved = MagicMock(tool_call_approved=True)
    res_curl = await tool.function(approved, "curl http://example.com")
    assert res_curl.return_code != 0
    assert "allowlist" in res_curl.stderr
    assert spawned == []


@pytest.mark.usefixtures("no_git_for_windows")
async def test_missing_program_and_windows_namesake_diagnostics(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    empty = tmp_path / "bin"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))
    missing = await _tool(project).function(_unapproved(), "rg -n run pkg")
    assert missing.return_code == cs.SHELL_RETURN_CODE_ERROR
    assert "'rg' is not installed" in missing.stderr
    assert "rg -n run pkg" in missing.stderr

    windows = tmp_path / "Windows"
    _stand_in_program(windows / "System32", "find")
    monkeypatch.setenv(cs.SHELL_WINDOWS_SYSTEM_ROOT_ENV, str(windows))
    monkeypatch.setenv("PATH", str(windows / "System32"))
    namesake = await _tool(project).function(_unapproved(), "find pkg -name '*.py'")
    assert namesake.return_code == cs.SHELL_RETURN_CODE_ERROR
    assert "the Windows program" in namesake.stderr
    assert "POSIX 'find'" in namesake.stderr


def test_windows_namesake_classification_and_git_path_priority(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    windows = tmp_path / "Windows"
    system32 = windows / "System32"
    git_usr_bin = tmp_path / "Git" / "usr" / "bin"
    system32.mkdir(parents=True)
    git_usr_bin.mkdir(parents=True)

    monkeypatch.setenv(cs.SHELL_WINDOWS_SYSTEM_ROOT_ENV, str(windows))
    assert _is_windows_namesake("find", str(system32 / "find.exe"))
    assert _is_windows_namesake("sort", str(system32 / "sort.exe"))
    assert not _is_windows_namesake("find", str(git_usr_bin / "find.exe"))
    assert not _is_windows_namesake("where", str(system32 / "where.exe"))
    monkeypatch.delenv(cs.SHELL_WINDOWS_SYSTEM_ROOT_ENV)
    assert not _is_windows_namesake("find", str(system32 / "find.exe"))

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(cs, "SHELL_WINDOWS_GIT_USR_BIN", str(git_usr_bin))
    monkeypatch.setenv("PATH", os.pathsep.join([str(system32), str(git_usr_bin)]))
    assert _pipeline_env()["PATH"].split(os.pathsep) == [
        str(git_usr_bin),
        str(system32),
    ]

    monkeypatch.setattr(cs, "SHELL_WINDOWS_GIT_USR_BIN", str(tmp_path / "no-git"))
    monkeypatch.setenv("PATH", str(system32))
    assert _pipeline_env()["PATH"] == str(system32)


def test_shell_description_and_orchestrator_prompt_route_to_graph() -> None:
    description = td.SHELL_COMMAND
    assert td.AgenticToolName.QUERY_GRAPH in description
    assert "grep" in description
    assert "rg" in description

    prompt = prompts.build_rag_orchestrator_prompt([]).lower()
    assert "fallback" in prompt
    for kind in ("callers", "inherit", "most-called", "layout", "dependencies"):
        assert kind in prompt, kind
