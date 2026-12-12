"""A Python file's declared encoding holds for every reader, not just the indexer.

#2445 taught the indexer to decode a source in the encoding its PEP 263
cookie declares, so `def café():` in a latin-1 file is indexed as `café`.
The readers still assumed UTF-8: a rename in such a module crashed with
UnicodeDecodeError or could not locate the name, `get_code_snippet` failed
and `read_file` called the file binary (issue #2901). A rename must also
write the file back in its declared encoding: re-encoding as UTF-8 would
silently turn `é` into `Ã©` under the latin-1 cookie.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag.editing.rename import RenameRefused, RenameReport, rename
from codebase_rag.tests.test_rename_op import RecordedGraph, _index
from codebase_rag.tools.code_retrieval import CodeRetriever
from codebase_rag.tools.file_reader import FileReader

_MENU = """\
# -*- coding: latin-1 -*-
\"\"\"Menu helpers.\"\"\"


def café(price):
    return price * 2


def menu():
    return café(3)
"""
_LATIN1 = "latin-1"


def _write_menu(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    path = root / "menu.py"
    path.write_bytes(_MENU.encode(_LATIN1))
    return path


def _rename(
    root: Path, graph: RecordedGraph, qn: str, new: str, dry_run: bool
) -> RenameReport:
    return rename(root, graph.fetch_all, graph.project, qn, new, dry_run=dry_run)


def _on_disk(root: Path) -> str:
    data = (root / "menu.py").read_bytes()
    # Still latin-1 bytes: the `é` is one 0xE9 byte, not UTF-8's 0xC3 0xA9.
    assert "é".encode() not in data, data
    compile(data, "menu.py", "exec")
    return data.decode(_LATIN1)


def test_renaming_ascii_non_ascii_and_unencodable_in_latin1_module(
    temp_repo: Path,
) -> None:
    # 1) ASCII rename (dry-run + write) preserves latin-1 encoding on disk.
    r1 = temp_repo / "ascii"
    _write_menu(r1)
    g1 = _index(r1, MagicMock())
    preview = _rename(r1, g1, f"{g1.project}.menu.menu", "main_menu", True)
    assert "+def main_menu():" in preview.diff, preview.diff
    _rename(r1, g1, f"{g1.project}.menu.menu", "main_menu", False)
    text = _on_disk(r1)
    assert "def main_menu():" in text
    assert "def café(price):" in text

    # 2) Non-ASCII identifier rename updates definition and call site cleanly.
    r2 = temp_repo / "non_ascii"
    _write_menu(r2)
    g2 = _index(r2, MagicMock())
    _rename(r2, g2, f"{g2.project}.menu.café", "price_twice", False)
    text = _on_disk(r2)
    assert "def price_twice(price):" in text
    assert "return price_twice(3)" in text
    assert "café" not in text

    # 3) Unencodable replacement (`ű` in latin-1) is refused without modifying disk.
    r3 = temp_repo / "refused"
    _write_menu(r3)
    g3 = _index(r3, MagicMock())
    before = (r3 / "menu.py").read_bytes()
    with pytest.raises(RenameRefused):
        _rename(r3, g3, f"{g3.project}.menu.menu", "menű", False)
    assert (r3 / "menu.py").read_bytes() == before


@pytest.mark.asyncio
async def test_get_code_snippet_reads_the_declared_encoding(tmp_path: Path) -> None:
    _write_menu(tmp_path)
    ingestor = MagicMock()
    ingestor.fetch_all.return_value = [
        {"path": "menu.py", "start": 5, "end": 6, "name": "café"}
    ]
    snippet = await CodeRetriever(str(tmp_path), ingestor).find_code_snippet(
        "menu.café"
    )
    assert snippet.found, snippet.error_message
    assert snippet.source_code.startswith("def café(price):"), snippet.source_code


@pytest.mark.asyncio
async def test_file_reader_handles_declared_undeclared_and_utf8_python(
    tmp_path: Path,
) -> None:
    _write_menu(tmp_path)
    reader = FileReader(str(tmp_path))

    declared = await reader.read_file("menu.py")
    assert declared.error_message is None, declared.error_message
    assert declared.content == _MENU

    # Without a cookie, latin-1 bytes are invalid UTF-8 and must report an error.
    (tmp_path / "raw.py").write_bytes("x = 'café'\n".encode(_LATIN1))
    raw = await reader.read_file("raw.py")
    assert raw.content is None
    assert raw.error_message is not None

    # Plain UTF-8 files continue reading unchanged.
    (tmp_path / "plain.py").write_text("x = 'café'\n", encoding="utf-8")
    plain = await reader.read_file("plain.py")
    assert plain.content == "x = 'café'\n"
