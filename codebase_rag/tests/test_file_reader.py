from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from pydantic_ai import Tool

from codebase_rag import constants as cs
from codebase_rag.schemas import FileReadResult
from codebase_rag.tools.file_reader import (
    FileReader,
    create_file_reader_tool,
)

pytestmark = [pytest.mark.anyio]


@pytest.fixture(params=["asyncio"])
def anyio_backend(request: pytest.FixtureRequest) -> str:
    return str(request.param)


@pytest.fixture
def temp_project_root(tmp_path: Path) -> Path:
    return tmp_path


@pytest.fixture
def file_reader(temp_project_root: Path) -> FileReader:
    return FileReader(str(temp_project_root))


@pytest.fixture
def sample_text_file(temp_project_root: Path) -> Path:
    file_path = temp_project_root / "sample.txt"
    file_path.write_text("Hello, World!\nLine 2\nLine 3", encoding="utf-8")
    return file_path


@pytest.fixture
def sample_python_file(temp_project_root: Path) -> Path:
    file_path = temp_project_root / "sample.py"
    file_path.write_text("def hello():\n    return 'Hello'", encoding="utf-8")
    return file_path


def test_file_reader_init_and_schema(temp_project_root: Path) -> None:
    assert (
        FileReader(str(temp_project_root)).project_root == temp_project_root.resolve()
    )
    assert FileReader(".").project_root == Path(".").resolve()
    assert {".pdf", ".png", ".jpg", ".jpeg"} <= cs.BINARY_EXTENSIONS

    ok = FileReadResult(file_path="test.txt", content="Hello")
    assert ok.file_path == "test.txt"
    assert ok.content == "Hello"
    assert ok.error_message is None
    err = FileReadResult(file_path="test.txt", error_message="File not found")
    assert err.content is None
    assert err.error_message == "File not found"


async def test_read_file_success_and_error_cases(
    file_reader: FileReader,
    temp_project_root: Path,
    sample_text_file: Path,
    sample_python_file: Path,
) -> None:
    res = await file_reader.read_file("sample.txt")
    assert res.content == "Hello, World!\nLine 2\nLine 3"
    assert res.error_message is None

    py = await file_reader.read_file("sample.py")
    assert "def hello():" in str(py.content)
    assert py.error_message is None

    (temp_project_root / "unicode.txt").write_text(
        "Hello 世界\nПривет мир", encoding="utf-8"
    )
    uni = await file_reader.read_file("unicode.txt")
    assert "Hello 世界" in str(uni.content)
    assert "Привет мир" in str(uni.content)

    (temp_project_root / "empty.txt").write_text("", encoding="utf-8")
    empty = await file_reader.read_file("empty.txt")
    assert empty.content == ""
    assert empty.error_message is None

    subdir = temp_project_root / "subdir"
    subdir.mkdir()
    (subdir / "nested.txt").write_text("Nested content", encoding="utf-8")
    nested = await file_reader.read_file("subdir/nested.txt")
    assert nested.content == "Nested content"
    assert nested.error_message is None

    # Errors: missing, traversal, binary files, directory
    missing = await file_reader.read_file("nonexistent.txt")
    assert missing.content is None
    assert "not found" in str(missing.error_message).lower()

    traversal = await file_reader.read_file("../../../etc/passwd")
    assert traversal.content is None
    assert "security" in str(traversal.error_message).lower()

    for fname, raw in (
        ("document.pdf", b"%PDF-1.4 binary content"),
        ("image.png", b"\x89PNG\r\n\x1a\n binary content"),
    ):
        (temp_project_root / fname).write_bytes(raw)
        bin_res = await file_reader.read_file(fname)
        assert bin_res.content is None
        assert "binary" in str(bin_res.error_message).lower()

    dir_res = await file_reader.read_file("subdir")
    assert dir_res.content is None
    assert dir_res.error_message is not None


async def test_create_file_reader_tool(
    file_reader: FileReader, sample_text_file: Path
) -> None:
    tool = create_file_reader_tool(file_reader)
    assert isinstance(tool, Tool)
    assert tool.description is not None
    assert "read" in tool.description.lower()

    ok = await tool.function(
        MagicMock(tool_call_approved=False), file_path="sample.txt"
    )
    assert "Hello, World!" in ok
    err = await tool.function(
        MagicMock(tool_call_approved=False), file_path="nonexistent.txt"
    )
    assert "Error:" in err
