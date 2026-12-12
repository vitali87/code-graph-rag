from __future__ import annotations

import codecs
import os
from collections.abc import Generator, Iterator
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from loguru import logger
from typer.testing import CliRunner

from codebase_rag import config as cgr_config
from codebase_rag.cli import app
from codebase_rag.config import (
    CGRIGNORE_FILENAME,
    EMPTY_CGRIGNORE,
    GITIGNORE_FILENAME,
    load_cgrignore_patterns,
    load_ignore_patterns,
)
from codebase_rag.main import prompt_for_unignored_directories
from codebase_rag.tests.test_gitignore_patterns import _indexed_files
from codebase_rag.types_defs import CgrignorePatterns


@pytest.fixture(autouse=True)
def _decline_saving_keeps() -> Iterator[None]:
    with patch("codebase_rag.main.Confirm.ask", return_value=False):
        yield


@pytest.fixture
def mock_memgraph_connect() -> Generator[MagicMock, None, None]:
    with patch("codebase_rag.cli.connect_memgraph") as mock_connect:
        mock_ingestor = MagicMock()
        mock_connect.return_value.__enter__ = MagicMock(return_value=mock_ingestor)
        mock_connect.return_value.__exit__ = MagicMock(return_value=False)
        yield mock_connect


def test_load_cgrignore_syntax_whitespace_duplicates_and_negation(
    temp_repo: Path,
) -> None:
    assert load_cgrignore_patterns(temp_repo) == EMPTY_CGRIGNORE

    cgrignore = temp_repo / CGRIGNORE_FILENAME
    cgrignore.write_text(
        encoding="utf-8",
        data=(
            "# Comment\n"
            "\n"
            "  # Indented comment\n"
            "  vendor  \n"
            "\ttemp\t\n"
            "vendor\n"
            "t.py\\ \n"
            "!keep\\ \n"
            "  !node_modules  \n"
            "!  foo\n"
            "!   bar  \n"
        ),
    )
    result = load_cgrignore_patterns(temp_repo)
    assert isinstance(result, CgrignorePatterns)
    assert result.exclude == frozenset({"vendor", "temp", "t.py\\ "})
    assert result.unignore == frozenset({"keep\\ ", "node_modules", "foo", "bar"})


def test_bom_and_invalid_pattern_warnings(tmp_path: Path) -> None:
    bom_repo = tmp_path / "bom"
    bom_repo.mkdir()
    (bom_repo / CGRIGNORE_FILENAME).write_bytes(codecs.BOM_UTF8 + b"vendor\n!keep\n")
    res = load_cgrignore_patterns(bom_repo)
    assert res.exclude == frozenset({"vendor"})
    assert res.unignore == frozenset({"keep"})

    (bom_repo / CGRIGNORE_FILENAME).write_bytes(codecs.BOM_UTF8 + b"!vendor\n")
    res_neg = load_cgrignore_patterns(bom_repo)
    assert res_neg.unignore == frozenset({"vendor"})
    assert res_neg.exclude == frozenset()

    idx_bom = tmp_path / "idx_bom"
    idx_bom.mkdir()
    (idx_bom / CGRIGNORE_FILENAME).write_bytes(codecs.BOM_UTF8 + b"secret.py\n")
    (idx_bom / "secret.py").write_text("def s():\n    return 1\n", encoding="utf-8")
    (idx_bom / "a.py").write_text("def a():\n    return 1\n", encoding="utf-8")
    files = _indexed_files(idx_bom)
    assert "a.py" in files
    assert "secret.py" not in files

    warn_repo = tmp_path / "warn"
    warn_repo.mkdir()
    cgrignore = warn_repo / CGRIGNORE_FILENAME
    for content, expected_line in (
        ("vendor\n# note\nbad\\\n!keep\n", "line 3"),
        ("vendor\n!!\n!keep\n", "line 2"),
        ("vendor\n! !\n!keep\n", "line 2"),
    ):
        cgrignore.write_text(encoding="utf-8", data=content)
        warnings: list[str] = []
        sink = logger.add(warnings.append, level="WARNING", format="{message}")
        try:
            loaded = load_cgrignore_patterns(warn_repo)
        finally:
            logger.remove(sink)
        assert loaded.exclude == frozenset({"vendor"})
        assert loaded.unignore == frozenset({"keep"})
        assert len(warnings) == 1, warnings
        assert str(cgrignore) in warnings[0]
        assert expected_line in warnings[0]

    dbl_repo = tmp_path / "dbl"
    dbl_repo.mkdir()
    (dbl_repo / CGRIGNORE_FILENAME).write_text("secret.py\n!!\n", encoding="utf-8")
    (dbl_repo / "secret.py").write_text("def s():\n    return 1\n", encoding="utf-8")
    (dbl_repo / "a.py").write_text("def a():\n    return 1\n", encoding="utf-8")
    dbl_files = _indexed_files(dbl_repo)
    assert "a.py" in dbl_files
    assert "secret.py" not in dbl_files


def test_cgrignore_errors_symlinks_size_and_fifo_safety(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dir_repo = tmp_path / "dir_repo"
    dir_repo.mkdir()
    (dir_repo / CGRIGNORE_FILENAME).mkdir()
    assert load_cgrignore_patterns(dir_repo) == EMPTY_CGRIGNORE

    perm_repo = tmp_path / "perm_repo"
    perm_repo.mkdir()
    (perm_repo / CGRIGNORE_FILENAME).write_text(encoding="utf-8", data="vendor")
    original_open = os.open

    def mock_open(
        path: str | bytes | os.PathLike[str],
        flags: int,
        mode: int = 0o777,
        *,
        dir_fd: int | None = None,
    ) -> int:
        if Path(os.fsdecode(path)).name == CGRIGNORE_FILENAME:
            raise PermissionError("Cannot read")
        return original_open(path, flags, mode, dir_fd=dir_fd)

    with monkeypatch.context() as mp:
        mp.setattr(os, "open", mock_open)
        assert load_cgrignore_patterns(perm_repo) == EMPTY_CGRIGNORE

    size_repo = tmp_path / "size_repo"
    size_repo.mkdir()
    (size_repo / CGRIGNORE_FILENAME).write_text("vendor/\n" * 16, encoding="utf-8")
    with monkeypatch.context() as mp:
        mp.setattr(cgr_config.cs, "CGR_IGNORE_FILE_MAX_BYTES", 32)
        assert load_cgrignore_patterns(size_repo) == EMPTY_CGRIGNORE

    if os.name != "nt":
        sym_repo = tmp_path / "sym_repo"
        sym_repo.mkdir()
        outside = tmp_path / "secret_patterns.txt"
        outside.write_text("secret_dir/\n", encoding="utf-8")
        (sym_repo / CGRIGNORE_FILENAME).symlink_to(outside)
        (sym_repo / GITIGNORE_FILENAME).symlink_to(outside)
        assert load_cgrignore_patterns(sym_repo) == EMPTY_CGRIGNORE
        assert "secret_dir/" not in load_ignore_patterns(sym_repo).exclude

        fifo_repo = tmp_path / "fifo_repo"
        fifo_repo.mkdir()
        os.mkfifo(fifo_repo / CGRIGNORE_FILENAME)
        assert load_cgrignore_patterns(fifo_repo) == EMPTY_CGRIGNORE


@patch("codebase_rag.main.Prompt.ask")
@patch("codebase_rag.main.app_context")
def test_prompt_for_unignored_directories_excludes_and_negations(
    mock_context: MagicMock, mock_ask: MagicMock, tmp_path: Path
) -> None:
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    assert prompt_for_unignored_directories(empty_dir) == frozenset()
    mock_ask.assert_not_called()

    unignore_only = tmp_path / "unignore_only"
    unignore_only.mkdir()
    (unignore_only / CGRIGNORE_FILENAME).write_text(
        encoding="utf-8", data="!vendor\n!node_modules\n"
    )
    assert prompt_for_unignored_directories(unignore_only) == frozenset(
        {"vendor", "node_modules"}
    )
    mock_ask.assert_not_called()

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / ".git").mkdir()
    (repo / "node_modules").mkdir()
    (repo / CGRIGNORE_FILENAME).write_text(
        encoding="utf-8", data=".git\ncustom_exclude\n!vendor\n"
    )

    mock_ask.return_value = "all"
    res_all = prompt_for_unignored_directories(repo, cli_excludes=["from_cli"])
    assert {".git", "custom_exclude", "vendor", "from_cli"} <= res_all
    assert len([x for x in res_all if x == ".git"]) == 1

    mock_ask.return_value = "none"
    res_none = prompt_for_unignored_directories(repo)
    assert "vendor" in res_none
    assert "custom_exclude" not in res_none
    assert ".git" not in res_none

    mock_ask.return_value = "1"
    res_one = prompt_for_unignored_directories(repo)
    assert "vendor" in res_one
    assert bool(res_one & {".git", "node_modules", "custom_exclude"})

    alone = tmp_path / "alone"
    alone.mkdir()
    (alone / CGRIGNORE_FILENAME).write_text(encoding="utf-8", data="my_custom_dir\n")
    mock_ask.reset_mock()
    mock_ask.return_value = "none"
    prompt_for_unignored_directories(alone)
    mock_ask.assert_called_once()


@patch("codebase_rag.cli.prompt_for_unignored_directories")
@patch("codebase_rag.graph_updater.GraphUpdater")
@patch("codebase_rag.cli.load_parsers", return_value=({}, {}))
@patch("codebase_rag.cli.load_ignore_patterns")
def test_cli_start_and_index_load_cgrignore_without_prompting(
    mock_load_cgrignore: MagicMock,
    mock_load_parsers: MagicMock,
    mock_graph_updater: MagicMock,
    mock_prompt: MagicMock,
    mock_memgraph_connect: MagicMock,
    tmp_path: Path,
) -> None:
    runner = CliRunner()
    mock_load_cgrignore.return_value = CgrignorePatterns(
        exclude=frozenset({"vendor", "build"}),
        unignore=frozenset({"vendor/important"}),
    )

    res_start = runner.invoke(
        app,
        [
            "start",
            "--update-graph",
            "--repo-path",
            str(tmp_path),
            "--exclude",
            "from_cli",
        ],
    )
    assert res_start.exit_code == 0, res_start.output
    mock_prompt.assert_not_called()
    mock_load_cgrignore.assert_called_once_with(tmp_path)
    kwargs = mock_graph_updater.call_args.kwargs
    assert kwargs["unignore_paths"] == frozenset({"vendor/important"})
    assert {"vendor", "build", "from_cli"} <= kwargs["exclude_paths"]

    mock_load_cgrignore.reset_mock()
    mock_graph_updater.reset_mock()
    mock_load_cgrignore.return_value = CgrignorePatterns(
        exclude=frozenset({"dist"}),
        unignore=frozenset({"dist/assets"}),
    )
    with patch("codebase_rag.cli.ProtobufFileIngestor"):
        res_index = runner.invoke(
            app,
            ["index", "--repo-path", str(tmp_path), "-o", str(tmp_path / "output")],
        )
    assert res_index.exit_code == 0, res_index.output
    mock_load_cgrignore.assert_called_once_with(tmp_path)
    idx_kwargs = mock_graph_updater.call_args.kwargs
    assert idx_kwargs["unignore_paths"] == frozenset({"dist/assets"})
    assert "dist" in idx_kwargs["exclude_paths"]
