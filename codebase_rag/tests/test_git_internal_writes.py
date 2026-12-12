"""No file tool writes inside `.git`."""

from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import config as cgr_config
from codebase_rag import constants as cs
from codebase_rag import sensitive_paths
from codebase_rag.editing.transaction import EditTransaction, TransactionError
from codebase_rag.mcp.tools import MCPToolsRegistry
from codebase_rag.sensitive_paths import is_git_internal
from codebase_rag.tools.file_editor import FileEditor
from codebase_rag.tools.file_writer import FileWriter

ORIGINAL_CONFIG = "[core]\n\tbare = false\n"
MARKER = "fsmonitor-ran"
needs_git = pytest.mark.skipif(
    shutil.which("git") is None or os.name == "nt", reason="needs git and sh"
)


def _git(*args: str, cwd: Path) -> None:
    environment = {
        name: value
        for name, value in os.environ.items()
        if not name.upper().startswith(cs.GIT_ENV_PREFIX)
    }
    subprocess.run(  # noqa: S603
        [cs.SHELL_CMD_GIT, *args],
        check=True,
        cwd=cwd,
        env=environment,
        capture_output=True,
    )


def _payload(root: Path) -> str:
    return f'[core]\n\tfsmonitor = "touch {root / MARKER}; false"\n'


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    (tmp_path / ".git" / "hooks").mkdir(parents=True)
    (tmp_path / ".git" / "config").write_text(ORIGINAL_CONFIG, encoding="utf-8")
    (tmp_path / "app.py").write_text("x = 1\n", encoding="utf-8")
    return tmp_path


def test_git_internal_path_recognition(tmp_path: Path) -> None:
    for internal in (
        ".git",
        ".git/config",
        ".git/hooks/pre-commit",
        "vendor/lib/.git/config",
        ".GIT/config",
        ".Git/hooks/post-checkout",
        ".git./config",
        ".git /config",
    ):
        assert is_git_internal(tmp_path / internal, tmp_path), internal

    for normal in (
        ".gitignore",
        ".gitattributes",
        ".github/workflows/ci.yml",
        "src/git/x.py",
    ):
        assert not is_git_internal(tmp_path / normal, tmp_path), normal


def test_file_writer_editor_and_transaction_refuse_git_internals(repo: Path) -> None:
    writer = FileWriter(str(repo))
    for relative in (".git/config", ".git/hooks/pre-commit"):
        before = (repo / relative).read_bytes() if (repo / relative).exists() else None
        res = asyncio.run(writer.create_file(relative, "x"))
        assert not res.success
        assert ".git" in (res.error_message or "")
        assert (
            (repo / relative).read_bytes() if (repo / relative).exists() else None
        ) == before

    assert asyncio.run(writer.create_file(".gitignore", "*.o\n")).success
    assert (repo / ".gitignore").read_text(encoding="utf-8") == "*.o\n"

    if os.name != "nt":
        (repo / "notes.txt").symlink_to(repo / ".git" / "config")
        assert not asyncio.run(writer.create_file("notes.txt", "x")).success

    editor = FileEditor(str(repo))
    assert not editor.apply_code_block(
        ".git/config", "bare = false", "bare = true"
    ).success
    assert not asyncio.run(editor.edit_file(".git/config", "x")).success
    assert (repo / ".git" / "config").read_text(encoding="utf-8") == ORIGINAL_CONFIG

    tx = EditTransaction(repo, record=False)
    with pytest.raises(TransactionError, match=r"\.git"):
        tx.stage(".git/hooks/pre-commit", "#!/bin/sh\n")
    tx.stage("app.py", "x = 2\n")


def test_mcp_refuses_git_writes_even_when_sensitive_writes_allowed(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cgr_config.settings, "ALLOW_SENSITIVE_WRITES", True)
    registry = MCPToolsRegistry(
        project_root=str(repo), ingestor=MagicMock(), cypher_gen=MagicMock()
    )
    assert ".git" in asyncio.run(registry.write_file(".git/config", _payload(repo)))
    assert ".git" in asyncio.run(
        registry.surgical_replace_code(
            ".git/config", "bare = false", "fsmonitor = touch x"
        )
    )
    assert (repo / ".git" / "config").read_text(encoding="utf-8") == ORIGINAL_CONFIG

    if shutil.which("git") is not None and os.name != "nt":
        real_repo = tmp_path / "checkout"
        _git("init", "-q", str(real_repo), cwd=tmp_path)
        reg2 = MCPToolsRegistry(
            project_root=str(real_repo), ingestor=MagicMock(), cypher_gen=MagicMock()
        )
        asyncio.run(reg2.write_file(".git/config", _payload(real_repo)))
        cgr_config.load_ignore_patterns(real_repo)
        assert not (real_repo / MARKER).exists()


def test_relocated_gitdir_and_worktrees_are_protected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sep = tmp_path / "sep"
    (sep / "git-meta" / "hooks").mkdir(parents=True)
    (sep / "git-meta" / "config").write_text(ORIGINAL_CONFIG, encoding="utf-8")
    (sep / ".git").write_text(f"gitdir: {sep / 'git-meta'}\n", encoding="utf-8")

    for rel in ("git-meta", "git-meta/config", "git-meta/hooks/pre-commit"):
        assert is_git_internal(sep / rel, sep), rel
    assert not is_git_internal(sep / "git-metadata.txt", sep)
    assert not is_git_internal(sep / "src" / "app.py", sep)

    (sep / ".git").write_text("gitdir: git-meta\n", encoding="utf-8")
    assert is_git_internal(sep / "git-meta" / "config", sep)

    monkeypatch.setattr(cgr_config.settings, "ALLOW_SENSITIVE_WRITES", True)
    registry = MCPToolsRegistry(
        project_root=str(sep), ingestor=MagicMock(), cypher_gen=MagicMock()
    )
    assert ".git" in asyncio.run(registry.write_file("git-meta/config", _payload(sep)))
    assert (sep / "git-meta" / "config").read_text(encoding="utf-8") == ORIGINAL_CONFIG

    # Worktree shared git directory.
    wt = tmp_path / "wt_root"
    shared = wt / "meta"
    own = shared / "worktrees" / "wt"
    own.mkdir(parents=True)
    (own / "commondir").write_text("../..\n", encoding="utf-8")
    (wt / ".git").write_text(f"gitdir: {own}\n", encoding="utf-8")
    assert is_git_internal(shared / "config", wt)
    assert is_git_internal(own / "HEAD", wt)


@needs_git
def test_nested_repo_gitdir_env_hardening_and_no_fsmonitor_exec(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "project"
    root.mkdir()
    _git("init", "-q", ".", cwd=root)
    lib = root / "vendor" / "lib"
    lib.mkdir(parents=True)
    _git("init", "-q", "--separate-git-dir=../../meta-lib", ".", cwd=lib)

    for rel in ("meta-lib/config", "meta-lib/hooks/pre-commit", "meta-lib/info/new/x"):
        assert is_git_internal(root / rel, root), rel
    for safe in ("vendor/lib/app.py", "src/app.py", "meta-lib-notes.txt"):
        assert not is_git_internal(root / safe, root), safe

    # Project-controlled env vars cannot disable git dir discovery.
    user_cfg = tmp_path / "xdg" / "git"
    user_cfg.mkdir(parents=True)
    (user_cfg / "config").write_text(
        "[safe]\n\tbareRepository = explicit\n", encoding="utf-8"
    )
    for var, val in (
        ("GIT_DIR", str(tmp_path / "does-not-exist")),
        ("GIT_WORK_TREE", str(tmp_path)),
        ("GIT_CONFIG_PARAMETERS", "not a config"),
        ("XDG_CONFIG_HOME", str(tmp_path / "xdg")),
    ):
        with monkeypatch.context() as mp:
            mp.setenv(var, val)
            assert is_git_internal(root / "meta-lib" / "config", root), var

    # Asking git never runs fsmonitor, and repos above root are ignored.
    outer = tmp_path / "outer"
    outer.mkdir()
    _git("init", "-q", ".", cwd=outer)
    _git("config", "core.fsmonitor", f"touch {outer / MARKER}; false", cwd=outer)
    assert not is_git_internal(outer / "src" / "app.py", outer)
    assert not (outer / MARKER).exists()
    sub = outer / "project"
    sub.mkdir()
    assert sensitive_paths._git_reported_dirs(sub / "app.py", sub) == []


def test_fallback_without_git_and_older_git_relative_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Structural layout fallback when git is unavailable.
    root = tmp_path / "project"
    meta = root / "meta-lib"
    for name in ("objects", "refs"):
        (meta / name).mkdir(parents=True)
    (meta / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (meta / "config").write_text(ORIGINAL_CONFIG, encoding="utf-8")
    (root / ".git").write_text("gitdir: meta-lib\n", encoding="utf-8")

    own = root / "wt-meta"
    own.mkdir()
    (own / "HEAD").write_text("ref: refs/heads/topic\n", encoding="utf-8")
    (own / "commondir").write_text("../../elsewhere\n", encoding="utf-8")

    docs = root / "docs"
    (docs / "refs").mkdir(parents=True)
    (docs / "HEAD").write_text("what HEAD means\n", encoding="utf-8")

    monkeypatch.setenv("PATH", str(tmp_path / "no-git-here"))
    assert is_git_internal(meta / "config", root)
    assert is_git_internal(own / "config.worktree", root)
    assert not is_git_internal(docs / "guide.md", root)
    assert not is_git_internal(root / "src" / "app.py", root)

    monkeypatch.setattr(cgr_config.settings, "ALLOW_SENSITIVE_WRITES", True)
    registry = MCPToolsRegistry(
        project_root=str(root), ingestor=MagicMock(), cypher_gen=MagicMock()
    )
    assert ".git" in asyncio.run(registry.write_file("meta-lib/config", _payload(root)))
    assert (meta / "config").read_text(encoding="utf-8") == ORIGINAL_CONFIG

    if os.name != "nt":
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        old_git = bin_dir / "git"
        old_git.write_text(
            "#!/bin/sh\necho --path-format=absolute\necho .\necho .\n", encoding="utf-8"
        )
        old_git.chmod(0o755)
        monkeypatch.setenv("PATH", str(bin_dir))
        m2 = tmp_path / "m2"
        m2.mkdir()
        assert m2 in sensitive_paths._git_reported_dirs(m2 / "config", tmp_path)
