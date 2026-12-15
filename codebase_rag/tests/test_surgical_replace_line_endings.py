"""Issue #2744: `surgical_replace_code` changes the target block and nothing else.

The file was read with universal newlines and written back with `\\n`, so a
one-line edit to a CRLF file rewrote every line ending. A target that occurs
more than once was replaced at its first match while the tool reported
success; the only hint was a server-side log line no client sees.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.mcp.tools import MCPToolsRegistry, _plain_function
from codebase_rag.tools.file_editor import FileEditor, create_file_editor_tool

pytestmark = [pytest.mark.anyio]

CRLF = b"def a():\r\n    return 1\r\n\r\n\r\ndef b():\r\n    return 1\r\n"
DUP = b"def x():\n    total = 0\n    return total\n\n\ndef y():\n    total = 0\n    return total\n"


@pytest.fixture(params=["asyncio"])
def anyio_backend(request: pytest.FixtureRequest) -> str:
    return str(request.param)


def _editor(root: Path, files: dict[str, bytes]) -> FileEditor:
    for name, data in files.items():
        (root / name).write_bytes(data)
    return FileEditor(str(root))


def test_replace_preserves_line_endings_and_unmodified_regions(tmp_path: Path) -> None:
    # CRLF file with LF target, new lines, and CRLF target.
    editor = _editor(tmp_path, {"crlf.py": CRLF})
    assert (
        editor.replace_code_block(
            "crlf.py", "def b():\n    return 1", "def b():\n    return 2"
        )
        is True
    )
    assert (tmp_path / "crlf.py").read_bytes() == CRLF.replace(
        b"b():\r\n    return 1", b"b():\r\n    return 2"
    )

    (tmp_path / "crlf.py").write_bytes(CRLF)
    editor.replace_code_block(
        "crlf.py", "def b():\n    return 1", "def b():\n    value = 2\n    return value"
    )
    assert (tmp_path / "crlf.py").read_bytes() == (
        b"def a():\r\n    return 1\r\n\r\n\r\n"
        b"def b():\r\n    value = 2\r\n    return value\r\n"
    )

    (tmp_path / "crlf.py").write_bytes(CRLF)
    assert (
        editor.replace_code_block(
            "crlf.py", "def b():\r\n    return 1", "def b():\r\n    return 2"
        )
        is True
    )
    assert (tmp_path / "crlf.py").read_bytes().count(b"\r\n") == CRLF.count(b"\r\n")

    # Mixed endings outside target stay untouched.
    (tmp_path / "mixed.py").write_bytes(b"a = 1\nb = 2\r\nc = 3\n")
    editor.replace_code_block("mixed.py", "a = 1", "a = 10")
    assert (tmp_path / "mixed.py").read_bytes() == b"a = 10\nb = 2\r\nc = 3\n"

    # LF file, missing trailing newline, and self-containing replacement.
    (tmp_path / "dup.py").write_bytes(DUP)
    assert (
        editor.replace_code_block(
            "dup.py", "def y():\n    total = 0", "def y():\n    total = 5"
        )
        is True
    )
    assert (tmp_path / "dup.py").read_bytes() == DUP.replace(
        b"y():\n    total = 0", b"y():\n    total = 5"
    )

    (tmp_path / "noeol.py").write_bytes(b"a = 1\nb = 2")
    editor.replace_code_block("noeol.py", "b = 2", "b = 3")
    assert (tmp_path / "noeol.py").read_bytes() == b"a = 1\nb = 3"

    (tmp_path / "once.py").write_bytes(b"a = 1\n")
    assert editor.replace_code_block("once.py", "a = 1", "a = 1\nb = 2") is True
    assert (tmp_path / "once.py").read_bytes() == b"a = 1\nb = 2\n"


def test_replace_refuses_ambiguous_overlapping_and_missing_targets(
    tmp_path: Path,
) -> None:
    repeated = b"x = 1\nx = 1\nx = 1\n"
    editor = _editor(tmp_path, {"dup.py": DUP, "rep.py": repeated, "crlf.py": CRLF})

    assert (
        editor.replace_code_block("dup.py", "    total = 0", "    total = 10") is False
    )
    assert (tmp_path / "dup.py").read_bytes() == DUP

    assert editor.replace_code_block("rep.py", "x = 1\nx = 1", "x = 2") is False
    assert (tmp_path / "rep.py").read_bytes() == repeated

    assert editor.replace_code_block("crlf.py", "def c():", "def d():") is False
    assert (tmp_path / "crlf.py").read_bytes() == CRLF


async def test_tool_and_mcp_report_ambiguity_and_unique_success(
    tmp_path: Path,
) -> None:
    tool = _plain_function(create_file_editor_tool(_editor(tmp_path, {"dup.py": DUP})))

    ambiguous = await tool(
        file_path="dup.py", target_code="    total = 0", replacement_code="    x = 1"
    )
    assert ambiguous != cs.MSG_SURGICAL_SUCCESS.format(path="dup.py")
    assert "2 times" in ambiguous
    assert "lines 2, 7" in ambiguous

    registry = MCPToolsRegistry(
        project_root=str(tmp_path), ingestor=MagicMock(), cypher_gen=MagicMock()
    )
    mcp_res = await registry.surgical_replace_code(
        file_path="dup.py", target_code="    total = 0", replacement_code="    x = 1"
    )
    assert not mcp_res.startswith(cs.MSG_SURGICAL_SUCCESS.format(path="dup.py"))
    assert "lines 2, 7" in mcp_res
    assert (tmp_path / "dup.py").read_bytes() == DUP

    unique = await tool(
        file_path="dup.py", target_code="def x():", replacement_code="def z():"
    )
    assert unique == cs.MSG_SURGICAL_SUCCESS.format(path="dup.py")
