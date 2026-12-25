from __future__ import annotations

from pathlib import Path

import pytest

from codebase_rag.schemas import FileCreationResult
from codebase_rag.tools.file_writer import FileWriter

pytestmark = [pytest.mark.anyio]


@pytest.fixture
def file_writer(temp_project_root: Path) -> FileWriter:
    return FileWriter(str(temp_project_root))


def test_file_writer_init_and_schema(temp_project_root: Path) -> None:
    assert (
        FileWriter(str(temp_project_root)).project_root == temp_project_root.resolve()
    )
    assert FileWriter(".").project_root == Path(".").resolve()

    ok = FileCreationResult(file_path="test.txt")
    assert ok.file_path == "test.txt"
    assert ok.success is True
    assert ok.error_message is None
    err = FileCreationResult(
        file_path="test.txt", success=False, error_message="Error occurred"
    )
    assert err.success is False
    assert err.error_message == "Error occurred"


async def test_create_file_success_and_security_rejection(
    file_writer: FileWriter, temp_project_root: Path
) -> None:
    for rel, content in (
        ("new_file.txt", "Hello, World!"),
        ("subdir/nested/file.txt", "Nested content"),
        ("unicode.txt", "Hello 世界\nПривет мир\n🎉 Emoji"),
        ("empty.txt", ""),
        ("file-with_special.chars.txt", "content"),
        ("multiline.txt", "Line 1\nLine 2\nLine 3\n"),
    ):
        res = await file_writer.create_file(rel, content)
        assert res.success is True, rel
        assert res.error_message is None, rel
        assert (temp_project_root / rel).read_text(encoding="utf-8") == content

    # Overwrite existing file.
    existing = temp_project_root / "existing.txt"
    existing.write_text("Old content", encoding="utf-8")
    over = await file_writer.create_file("existing.txt", "New content")
    assert over.success is True
    assert existing.read_text(encoding="utf-8") == "New content"

    # Reject traversal outside root.
    bad = await file_writer.create_file("../../../tmp/malicious.txt", "content")
    assert bad.success is False
    assert "security" in str(bad.error_message).lower()
