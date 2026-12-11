from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
from pydantic_ai import Tool

from codebase_rag import tool_errors as te
from codebase_rag.tools.directory_lister import (
    DirectoryLister,
    create_directory_lister_tool,
)


def test_init_safe_path_and_outside_root_rejection(tmp_path: Path) -> None:
    lister = DirectoryLister(str(tmp_path))
    assert lister.project_root == tmp_path.resolve()
    assert DirectoryLister(".").project_root == Path(".").resolve()

    assert lister._get_safe_path("subdir") == (tmp_path / "subdir").resolve()
    assert (
        lister._get_safe_path(str(tmp_path / "subdir"))
        == (tmp_path / "subdir").resolve()
    )

    for bad in ("../../../etc", "/etc/passwd"):
        with pytest.raises(PermissionError):
            lister._get_safe_path(bad)
        assert lister.list_directory_contents(
            bad
        ) == te.DIRECTORY_PATH_OUTSIDE_ROOT.format(path=bad, root=lister.project_root)


def test_list_directory_contents_sorting_nested_hidden_empty_and_errors(
    tmp_path: Path,
) -> None:
    (tmp_path / "file1.txt").write_text("content1", encoding="utf-8")
    (tmp_path / "file2.py").write_text("content2", encoding="utf-8")
    (tmp_path / "subdir1" / "nested").mkdir(parents=True)
    (tmp_path / "subdir1" / "nested" / "nested_file.txt").write_text(
        "n", encoding="utf-8"
    )
    (tmp_path / "empty").mkdir()
    (tmp_path / "special-dir_123").mkdir()
    (tmp_path / "special-dir_123" / "file with spaces.txt").write_text(
        "c", encoding="utf-8"
    )
    (tmp_path / "hidden").mkdir()
    (tmp_path / "hidden" / ".hidden_file").write_text("h", encoding="utf-8")
    (tmp_path / "hidden" / "visible_file").write_text("v", encoding="utf-8")

    lister = DirectoryLister(str(tmp_path))
    with patch(
        "codebase_rag.tools.directory_lister.os.listdir",
        return_value=["zeta.py", "alpha.py", "middle.py"],
    ):
        assert lister.list_directory_contents(".").splitlines() == [
            "alpha.py",
            "middle.py",
            "zeta.py",
        ]

    root_out = lister.list_directory_contents(".")
    assert {"file1.txt", "file2.py", "subdir1"} <= set(root_out.splitlines())
    sub_out = lister.list_directory_contents("subdir1")
    assert "nested" in sub_out
    assert "file1.txt" not in sub_out
    assert "nested_file.txt" in lister.list_directory_contents("subdir1/nested")
    assert "nested" in lister.list_directory_contents(str(tmp_path / "subdir1"))
    assert "empty" in lister.list_directory_contents("empty").lower()
    assert "not a valid directory" in lister.list_directory_contents("nonexistent")
    assert "not a valid directory" in lister.list_directory_contents("file1.txt")
    assert "file with spaces.txt" in lister.list_directory_contents("special-dir_123")
    hidden_out = lister.list_directory_contents("hidden")
    assert ".hidden_file" in hidden_out
    assert "visible_file" in hidden_out


def test_create_directory_lister_tool(tmp_path: Path) -> None:
    (tmp_path / "file1.txt").write_text("c", encoding="utf-8")
    (tmp_path / "subdir1").mkdir()
    tool = create_directory_lister_tool(DirectoryLister(str(tmp_path)))
    assert isinstance(tool, Tool)
    assert tool.description is not None
    assert "directory" in tool.description.lower()
    out = tool.function(".")
    assert "file1.txt" in out
    assert "subdir1" in out
