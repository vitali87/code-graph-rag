"""No parser reads a binary file, whatever its extension says (#4293).

An MPEG transport stream video is a `.ts` file too. Both engines handed its
bytes to TypeScript's grammar, which took over a minute for 2 MiB.
"""

from __future__ import annotations

import codecs
import random
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.tests.conftest import create_and_run_updater, get_node_names
from codebase_rag.tests.test_database_schema import _build, _db
from codebase_rag.tests.test_incremental_js_resolution_config import (
    _MODES,
    _ConfigChange,
    _sync_and_index_fresh,
)
from codebase_rag.utils.source_encoding import (
    SourceEncodingError,
    decode_for_read,
    grammar_bytes,
    is_binary_source,
)

_GREET = "export const greet = (): number => 1;\n"


def _video(packets: int) -> bytes:
    """A file shaped like a transport stream: packets of 188 bytes, `G` first."""
    noise = random.Random(1)
    return b"".join(
        bytes([0x47, 0x01, 0x00, 0x10 | i % 16]) + noise.randbytes(184)
        for i in range(packets)
    )


_BINARY = {
    "a-video": _video(8),
    "text-with-a-nul-and-a-byte-of-no-utf-8": b"const x = 1; // \x00\xe9\n",
}
_TEXT = {
    "nothing": b"",
    "utf-8": _GREET.encode(),
    "utf-8-with-a-mark": codecs.BOM_UTF8 + _GREET.encode(),
    # A source may hold a NUL in a string, and grammars read past it.
    "a-nul-in-a-string": b"const nul = '\x00';\n",
    "latin-1": "const caf\u00e9 = 1;\n".encode("latin-1"),
    "utf-16": _GREET.encode("utf-16"),
    "utf-16-big-endian": codecs.BOM_UTF16_BE + _GREET.encode("utf-16-be"),
    "utf-32": _GREET.encode("utf-32"),
}


@pytest.mark.parametrize("source", _BINARY.values(), ids=list(_BINARY))
def test_a_grammar_gets_nothing_of_a_binary_file(source: bytes) -> None:
    path = Path("clip.ts")
    assert is_binary_source(source)
    assert grammar_bytes(source, cs.SupportedLanguage.TS, path) == b""
    with pytest.raises(SourceEncodingError) as refused:
        decode_for_read(source, path)
    assert refused.value.is_binary


@pytest.mark.parametrize("source", _TEXT.values(), ids=list(_TEXT))
def test_a_text_file_is_read_as_before(source: bytes) -> None:
    path = Path("app.ts")
    assert not is_binary_source(source)
    assert decode_for_read(source, path) or not source
    assert bool(grammar_bytes(source, cs.SupportedLanguage.TS, path)) == bool(source)


# A file of each, whose one function a grammar finds, and the comment it takes.
_SOURCES = {
    "ts": ("export function found() { return 1; }\n", "//"),
    "js": ("export function found() { return 1; }\n", "//"),
    "vue": ("<script>\nexport function found() { return 1; }\n</script>\n", "<!--"),
    "go": ("package main\n\nfunc found() int { return 1 }\n", "//"),
    "py": ("def found():\n    return 1\n", "#"),
    "cpp": ("int found() { return 1; }\n", "//"),
    "rs": ("fn found() -> i32 { 1 }\n", "//"),
    "lua": ("function found() return 1 end\n", "--"),
}


@pytest.mark.parametrize("suffix", list(_SOURCES))
def test_a_binary_file_is_a_file_without_definitions(
    temp_repo: Path, mock_ingestor: MagicMock, suffix: str
) -> None:
    text, comment = _SOURCES[suffix]
    (temp_repo / f"text.{suffix}").write_bytes(f"{text}{comment} \0\n".encode())
    (temp_repo / f"binary.{suffix}").write_bytes(
        f"{text}{comment} \0".encode() + b"\xe9\n"
    )

    create_and_run_updater(temp_repo, mock_ingestor)

    # A component's module keeps its extension: `text.vue.found`.
    [found] = get_node_names(mock_ingestor, cs.NodeLabel.FUNCTION.value)
    assert found.startswith(f"{temp_repo.name}.text.")
    assert found.endswith(".found")
    files = {
        call[0][1][cs.KEY_PATH]
        for call in mock_ingestor.ensure_node_batch.call_args_list
        if call[0][0] == cs.NodeLabel.FILE.value
    }
    assert files == {f"text.{suffix}", f"binary.{suffix}"}


_WORKER = """import {Kafka} from "kafkajs"
import { ORDERS as topic } from "./topics"
async function work(message: string) {
    await producer.send({topic, messages: [{value: message}]})
}
"""
_BESIDE = """MATCH (found) WHERE found:Table OR found:Resource OR found:SecurityIssue
RETURN found.name AS name"""


@pytest.mark.parametrize("binary", [False, True], ids=["text", "binary"])
def test_the_passes_beside_the_graph_skip_a_binary_file(
    tmp_path: Path, binary: bool
) -> None:
    """Schema, topics and findings read the files again by themselves."""
    pytest.importorskip("tree_sitter_typescript")
    pytest.importorskip("ast_grep_py")
    end = b"// \0\xe9\n" if binary else b"// \0\n"
    root = tmp_path / "api"
    root.mkdir()
    (root / "user.ts").write_bytes(
        b'@Entity("users")\nexport class User { @Column() mail: string; }\n' + end
    )
    (root / "topics.ts").write_bytes(b'export const ORDERS = "orders"\n' + end)
    (root / "unsafe.ts").write_bytes(b"eval(name);\n" + end)

    with _db(tmp_path) as db:
        _build(root, db, capture="all", files={"worker.ts": _WORKER})
        found = {str(row["name"]) for row in db.fetch_all(_BESIDE)}

    of_text = {"users", "orders", "eval_use"}
    assert {name for name in of_text if any(name in one for one in found)} == (
        set() if binary else of_text
    ), found


# What `_write_after_cache` writes as a byte that is not UTF-8.
_NOISE = "\0\udce9"
_JS_CALLER = (
    "import { helper } from './lib';\n\nexport function run() { return helper(); }\n"
)
_JS_HELPER = "export function helper() { return 1; }\n"
_PY_CALLER = "import os\n\nfrom lib import helper\n\n\ndef run():\n    return helper(os.environ['A'])\n"
_PY_HELPER = "def helper(value):\n    return open(value)\n"
_REPLACED = {
    "ts": _ConfigChange({"app.ts": _JS_CALLER}, "lib.ts", _JS_HELPER, _NOISE),
    "py": _ConfigChange({"app.py": _PY_CALLER}, "lib.py", _PY_HELPER, _NOISE),
}


@pytest.mark.parametrize(
    ("updater_kind", "mode"), _MODES, ids=[f"{u}-{m}" for u, m in _MODES]
)
@pytest.mark.parametrize("turns", ["binary", "text"])
@pytest.mark.parametrize("change", _REPLACED.values(), ids=list(_REPLACED))
def test_a_source_that_turns_binary_or_back_syncs_as_a_fresh_index(
    temp_repo: Path, change: _ConfigChange, turns: str, updater_kind: str, mode: str
) -> None:
    if turns == "text":
        change = change._replace(before=change.after, after=change.before)
    before, synced, fresh = _sync_and_index_fresh(temp_repo, change, updater_kind, mode)
    assert before != fresh
    assert synced == fresh, sorted(synced[1] ^ fresh[1])
