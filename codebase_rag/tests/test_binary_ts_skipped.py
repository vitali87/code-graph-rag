"""Regression tests for skipping binary files (e.g. MPEG-TS `.ts` videos) before parsing (#4293)."""

from __future__ import annotations

import codecs
from pathlib import Path
from unittest.mock import MagicMock, patch

from codebase_rag import constants as cs
from codebase_rag.tests.conftest import create_and_run_updater, get_nodes
from codebase_rag.utils.source_encoding import is_binary_source


def _mpeg_ts_bytes(packets: int = 8) -> bytes:
    """Build synthetic 188-byte MPEG-TS packets starting with 0x47 and containing NULs."""
    return b"".join(
        bytes([0x47, 0x01, 0x00, 0x10 | (i % 16)]) + (b"\xaa\x00" * 92)
        for i in range(packets)
    )


def test_is_binary_source_detects_nul_unless_wide_bom() -> None:
    assert is_binary_source(_mpeg_ts_bytes()) is True
    assert is_binary_source(b"const x = 1;\x00binary") is True
    assert is_binary_source(b"") is False
    assert is_binary_source(b"export const x = 1;\n") is False
    assert is_binary_source(codecs.BOM_UTF8 + b"export const x = 1;\n") is False
    assert is_binary_source("export const x = 1;\n".encode("utf-16")) is False
    assert (
        is_binary_source(
            codecs.BOM_UTF16_BE + "export const x = 1;\n".encode("utf-16-be")
        )
        is False
    )
    assert is_binary_source("export const x = 1;\n".encode("utf-32")) is False


def test_mpeg_ts_video_is_recorded_as_file_without_parsing(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    (root / "a.py").write_text("x = 1\n", encoding="utf-8")
    (root / "app.ts").write_text(
        "export function greet(): number { return 1; }\n", encoding="utf-8"
    )
    mpeg = _mpeg_ts_bytes(64)
    (root / "clip.ts").write_bytes(mpeg)

    seen_grammar_paths: list[str] = []
    from codebase_rag.utils import source_encoding

    real_grammar_bytes = source_encoding.grammar_bytes

    def spy_grammar_bytes(
        source: bytes, language: cs.SupportedLanguage | None, path: Path
    ) -> bytes:
        seen_grammar_paths.append(path.name)
        return real_grammar_bytes(source, language, path)

    mock = MagicMock()
    with (
        patch(
            "codebase_rag.graph_updater.grammar_bytes", side_effect=spy_grammar_bytes
        ),
        patch(
            "codebase_rag.parsers.definition_processor.grammar_bytes",
            side_effect=spy_grammar_bytes,
        ),
    ):
        create_and_run_updater(root, mock, skip_if_missing="typescript")

    file_paths = {
        p for c in get_nodes(mock, "File") if (p := c.args[1].get(cs.KEY_PATH))
    }
    module_paths = {
        p for c in get_nodes(mock, "Module") if (p := c.args[1].get(cs.KEY_PATH))
    }

    assert "clip.ts" in file_paths
    assert "clip.ts" not in module_paths
    assert "clip.ts" not in seen_grammar_paths
    assert "app.ts" in module_paths
    assert "a.py" in module_paths
