"""One undecodable byte must not delete a whole file's definitions.

`node.text` is a slice of the raw file bytes, which are never validated as
UTF-8. The name extractors in `language_spec` decoded them strictly, so a
single bad byte raised `UnicodeDecodeError`; the per-file handler in
`graph_updater` caught it, logged `INCREMENTAL_FILE_FAILED` and abandoned the
file. The result was total and silent: every definition in that file vanished
from the graph, including pure-ASCII ones nowhere near the bad byte, with
nothing in the graph to say the file had been skipped (issue #1797).

The bytes sit in the file CONTENT, not in a filename, so these fixtures are
portable to the Windows runners: NTFS restricts the characters a path may
contain, not the bytes a file may hold.

What each test pins:

* `test_a_bad_byte_does_not_drop_the_rest_of_the_file` is the regression. It
  asserts on the UNTOUCHED sibling function, which is the definition the
  defect actually lost -- asserting on the damaged name instead would pass
  against a fix that dropped the file and reported nothing.
* `test_the_damaged_name_survives_as_a_replacement_char` pins the choice of
  `errors="replace"` over dropping the node, so a later switch to a silent
  skip is a red test rather than a quiet regression to invisible loss.
* `test_a_clean_file_is_unchanged_by_the_fix` is the control: it fails if the
  replacement decode has altered ordinary well-formed input.
* `test_the_io_group_still_traces_the_file` is the same rule for the I/O group:
  a write beside the bad byte is still in the graph.
* `test_a_bad_byte_in_an_attribute_does_not_drop_the_calls` is the same for the
  call pass of Python: the file's calls were lost where a property was looked
  for, a name stands for another, or a decorator is written without a call.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.capture import resolve_capture
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.language_spec import get_language_for_extension
from codebase_rag.parser_loader import load_parsers
from codebase_rag.tests.conftest import (
    create_and_run_updater,
    get_node_names,
    get_relationships,
)
from codebase_rag.types_defs import NodeType, RelationshipType

# The bad bytes precede the dot, so they land inside the node
# `_generic_get_name` decodes AS A WHOLE. That is what makes the decode raise
# rather than merely truncate: with the bytes after the dot, tree-sitter
# splits them out of the identifier token and the decode quietly succeeds on
# a shortened name. Only this placement reproduces #1797's total loss.
_BAD = (
    b"function Greeter\xff\xff.greet(n) return 1 end\n"
    b"function other() return 2 end\n"
    b"function caller() return other() end\n"
)
_CLEAN = (
    b"function Greeter.greet(n) return 1 end\n"
    b"function other() return 2 end\n"
    b"function caller() return other() end\n"
)

_UNTOUCHED_SIBLING = "proj.a.other"


def _definitions(mock_ingestor: MagicMock) -> set[str]:
    """Every Function/Method qualified name written to the graph."""
    return get_node_names(mock_ingestor, NodeType.FUNCTION.value) | get_node_names(
        mock_ingestor, NodeType.METHOD.value
    )


def _index(tmp: Path, ingestor: MagicMock, payload: bytes) -> set[str]:
    project = tmp / "proj"
    project.mkdir(parents=True, exist_ok=True)
    (project / "a.lua").write_bytes(payload)
    create_and_run_updater(project, ingestor, skip_if_missing=cs.SupportedLanguage.LUA)
    return _definitions(ingestor)


def test_a_bad_byte_does_not_drop_the_rest_of_the_file(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # The regression. `other` is pure ASCII on its own line and has nothing to
    # do with the bad byte; before the fix it was lost with the whole file.
    assert _UNTOUCHED_SIBLING in _index(temp_repo, mock_ingestor, _BAD)


def test_the_damaged_name_survives_as_a_replacement_char(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # The damaged definition is kept and visibly mangled, not silently
    # discarded: a reader sees U+FFFD and knows the source byte was invalid.
    damaged = {qn for qn in _index(temp_repo, mock_ingestor, _BAD) if "�" in qn}
    assert damaged, "the damaged definition was dropped instead of replaced"


def test_a_clean_file_is_unchanged_by_the_fix(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # Control: well-formed input must decode exactly as before, with no
    # replacement characters anywhere.
    found = _index(temp_repo, mock_ingestor, _CLEAN)
    assert found == {
        "proj.a.Greeter.greet",
        _UNTOUCHED_SIBLING,
        "proj.a.caller",
    }


def test_the_call_pass_still_links_the_file(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # The definition pass and the call pass decode names independently, so
    # fixing only `language_spec` left this pass raising and the file's CALLS
    # edges stranded. Without this, nothing in THIS module goes red for that
    # half of the fix -- only the conftest per-pass guard catches it, and a
    # guard living outside the test file is easy to silence by accident.
    _index(temp_repo, mock_ingestor, _BAD)
    edges = {
        (call.args[0][2], call.args[2][2])
        for call in get_relationships(mock_ingestor, RelationshipType.CALLS.value)
    }
    assert ("proj.a.caller", _UNTOUCHED_SIBLING) in edges


# The bad byte is in a DECORATOR, not in any name the extractors read. It
# reaches `parsers.utils.safe_decode_text`, a third pass that decodes
# independently of the two above -- and Python is the repo's primary
# language, so this is the most likely way a real repository hits #1797.
_BAD_DECORATOR = b"@deco\xffr\ndef f(): pass\ndef other(): pass\n"


@pytest.mark.parametrize(
    "line",
    [
        b"kept = [one.size for one in sel\xff.jobs]",
        b"kept = sel\xff.jobs\nkept()",
        b"kept = sel\xff.jobs if other else None\nkept()",
        b"@sel\xff.jobs\ndef decorated(): ...",
    ],
    ids=["property", "alias", "conditional_alias", "decorator"],
)
def test_a_bad_byte_in_an_attribute_does_not_drop_the_calls(
    temp_repo: Path, mock_ingestor: MagicMock, line: bytes
) -> None:
    (temp_repo / "shop.py").write_bytes(
        b"class Shop:\n    @property\n    def jobs(self): ...\n"
        b"def other(): ...\n" + line + b"\nother()\n"
    )

    create_and_run_updater(temp_repo, mock_ingestor)

    called = {
        (edge.args[0][2], edge.args[2][2])
        for edge in get_relationships(mock_ingestor, RelationshipType.CALLS)
    }
    shop = f"{temp_repo.name}.shop"
    assert (shop, f"{shop}.other") in called


def test_a_bad_byte_in_a_decorator_does_not_drop_the_file(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # Fixing only the name extractors and the call pass left this raising:
    # decorators, modifiers and import paths all go through
    # `safe_decode_text`, whose name suggests it already handled this and
    # whose cached decode was strict.
    project = temp_repo / "pyproj"
    project.mkdir(parents=True, exist_ok=True)
    (project / "a.py").write_bytes(_BAD_DECORATOR)
    create_and_run_updater(project, mock_ingestor)
    found = get_node_names(mock_ingestor, NodeType.FUNCTION.value)
    assert {"pyproj.a.f", "pyproj.a.other"} <= found


# A Latin-1 source: the bad byte sits in a string, which is where a file that
# is not UTF-8 holds one most often, beside a write that has none.
_LATIN_1_WRITES = {
    "a.py": (
        b"def save(held):\n    note = 'caf\xe9'\n"
        b"    with open('caf\xe9.txt', 'w') as out:\n        out.write(note)\n"
        b"    with open('plain.txt', 'w') as kept:\n        kept.write(held)\n"
    ),
    "a.js": (
        b"const fs = require('fs');\nconst note = 'caf\xe9';\n"
        b"function save(held) {\n  fs.writeFileSync('caf\xe9.txt', note);\n"
        b"  fs.writeFileSync('plain.txt', held);\n}\n"
    ),
    "a.go": (
        b'package main\nimport "os"\nfunc save(held []byte) {\n'
        b'\tnote := "caf\xe9"\n\tos.WriteFile("caf\xe9.txt", []byte(note), 0)\n'
        b'\tos.WriteFile("plain.txt", held, 0)\n}\n'
    ),
    "a.rs": (
        b"use std::fs;\nfn save(held: &str) {\n"
        b'  fs::write("caf\xe9.txt", "x").unwrap();\n'
        b'  fs::write("plain.txt", held).unwrap();\n}\n'
    ),
    "a.lua": (
        b"function save(held)\n  local f = io.open('caf\xe9.txt', 'w')\n"
        b"  f:write(held)\n  local g = io.open('plain.txt', 'w')\n"
        b"  g:write(held)\nend\n"
    ),
    "a.cs": (
        b"using System.IO;\nclass A {\n  void save(string held) {\n"
        b'    File.WriteAllText("caf\xe9.txt", "x");\n'
        b'    File.WriteAllText("plain.txt", held);\n  }\n}\n'
    ),
}


@pytest.mark.parametrize("name", sorted(_LATIN_1_WRITES))
def test_the_io_group_still_traces_the_file(
    name: str, tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    # The I/O, flow and route walks decoded strictly too: a caller with such a
    # string lost its reads and writes, and a file whose routes are looked for
    # ended the whole run.
    language = get_language_for_extension(Path(name).suffix)
    parsers, queries = load_parsers()
    if language is None or language not in parsers:
        pytest.skip(f"no parser for {name}")
    project = tmp_path / "proj"
    project.mkdir()
    (project / name).write_bytes(_LATIN_1_WRITES[name])

    GraphUpdater(
        ingestor=mock_ingestor,
        repo_path=project,
        parsers=parsers,
        queries=queries,
        skip_embeddings=True,
        capture=resolve_capture(["io"]),
    ).run()

    written = {
        call.args[2][2].rpartition(cs.SEPARATOR_DOUBLE_COLON)[2]
        for call in get_relationships(mock_ingestor, RelationshipType.WRITES_TO.value)
    }
    assert written == {f"caf{cs.UNICODE_REPLACEMENT_CHAR}.txt", "plain.txt"}
