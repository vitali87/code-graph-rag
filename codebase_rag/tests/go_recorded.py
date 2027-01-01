"""The repositories the Go tests index, and what cgr answered on each.

`fixtures/go_answers` holds a file for each repository: the lines of its
project index (`index.txt`) but its header, and those of its stored graph
with every capture group on, as `canonical_graph.py` writes them, but for the
folders, files and patterns, which no Go code writes. They were recorded from Python's Go code
before it was deleted, while it still ran beside the Rust engine, and hold
the engine to it (docs/reports/PHASE3_GO.md, section 6).
`sources.json` holds the Go files of the `corpus` repository: every Go source
the Go tests wrote when the answers were recorded, declarations generated
from the pieces a definition's properties are read from, and sources that are
not UTF-8. `builds.json` holds what Python's readers of build constraints and
package clauses answered on `test_engine_go.py`'s corpus.

A change that moves a graph on purpose records the answers again, and the
pull request says why the lines moved:

    CGR_RECORD_GO_ANSWERS=1 python -m pytest codebase_rag/tests/test_go_engine_recorded.py codebase_rag/tests/test_engine_go.py
"""

from __future__ import annotations

import base64
import json
from collections.abc import Mapping
from pathlib import Path

from codebase_rag import constants as cs
from codebase_rag.canonical_graph import read_graph, write_graph
from codebase_rag.tests.go_engine_corpus import ANSWERS
from codebase_rag.tests.test_go_engine_calls import CALL_CORNERS
from codebase_rag.tests.test_go_engine_definition_facts import FACTS_CORNERS
from codebase_rag.tests.test_go_engine_definition_props import PROPS_CORNERS
from codebase_rag.tests.test_go_engine_definition_rows import ROWS_CORNERS
from codebase_rag.tests.test_go_engine_incremental import SYNC_CORNERS
from codebase_rag.tests.test_go_engine_index import _GO_MOD, _MODULE, CORNERS
from codebase_rag.tests.test_go_engine_interfaces import HELD_CORNERS, LINK_CORNERS
from codebase_rag.tests.test_go_engine_io_view import IO_CORNERS

_SOURCES = ANSWERS / "sources.json"
CORPUS = "corpus"
_BYTES = "base64"


def _after(files: Mapping[str, str], edit: Mapping[str, str | None]) -> dict[str, str]:
    edited = {**files, **edit}
    return {rel: text for rel, text in edited.items() if text is not None}


REPOSITORIES: dict[str, Mapping[str, str]] = {
    **{f"index/{name}": files for name, files in CORNERS.items()},
    **{f"properties/{name}": files for name, files in PROPS_CORNERS.items()},
    **{f"facts/{name}": files for name, files in FACTS_CORNERS.items()},
    **{f"rows/{name}": files for name, files in ROWS_CORNERS.items()},
    **{f"links/{name}": files for name, files in LINK_CORNERS.items()},
    **{f"held/{name}": files for name, files in HELD_CORNERS.items()},
    **{f"calls/{name}": files for name, files in CALL_CORNERS.items()},
    **{f"io/{name}": files for name, files in IO_CORNERS.items()},
    **{f"syncs/{name}": files for name, (files, _edit) in SYNC_CORNERS.items()},
    **{
        f"synced/{name}": _after(files, edit)
        for name, (files, edit) in SYNC_CORNERS.items()
    },
}

# The corners whose calls and interface pairs the type checker settles, in a
# module of its own that needs nothing fetched.
_GO_TYPES_MODULE = "module example.com/m\n\ngo 1.22\n"
_UNFETCHED = "yaml"
_CHECKED_CALLS = (
    "chains_and_literals",
    "dispatch",
    "embedded",
    "imports",
    "type_arguments",
)
_CHECKED_LINKS = (
    "build_variants",
    "negatives",
    "other_packages",
    "promoted",
    "shapes",
    "unexported",
)


def _checked(files: Mapping[str, str]) -> dict[str, str]:
    fetched = {
        rel: "".join(
            line for line in text.splitlines(keepends=True) if _UNFETCHED not in line
        )
        for rel, text in files.items()
    }
    return {**fetched, _GO_MOD: _GO_TYPES_MODULE}


TYPE_CHECKED: dict[str, Mapping[str, str]] = {
    **{
        f"checked/calls/{name}": _checked(CALL_CORNERS[name]) for name in _CHECKED_CALLS
    },
    **{
        f"checked/links/{name}": _checked(LINK_CORNERS[name]) for name in _CHECKED_LINKS
    },
    # A module that does not type-check: its pairs are matched by name.
    "checked/links/broken": {
        **_checked(LINK_CORNERS["shapes"]),
        "shapes/broken.go": 'package shapes\n\nvar x int = "no"\n',
    },
}


def write_repository(root: Path, name: str) -> Path:
    """The repository `name` at `root`, byte for byte the recorded one: its
    text keeps its line ends on Windows too, as the hashes and spans in the
    answers are of its bytes."""
    files: Mapping[str, str | bytes] = (
        corpus_sources() if name == CORPUS else {**REPOSITORIES, **TYPE_CHECKED}[name]
    )
    for rel, source in {_GO_MOD: _MODULE, **files}.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(
            source if isinstance(source, bytes) else source.encode(cs.ENCODING_UTF8)
        )
    return root


def corpus_sources() -> dict[str, str | bytes]:
    held = json.loads(_SOURCES.read_text(encoding=cs.ENCODING_UTF8))
    return {
        rel: source if isinstance(source, str) else base64.b64decode(source[_BYTES])
        for rel, source in held.items()
    }


def recorded() -> set[str]:
    """The repositories an answer is held for."""
    return {
        path.relative_to(ANSWERS).with_suffix("").as_posix()
        for path in ANSWERS.rglob("*.txt")
    }


def answer(name: str) -> list[str]:
    return read_graph(ANSWERS / f"{name}.txt")


def record(name: str, lines: list[str]) -> None:
    path = ANSWERS / f"{name}.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    write_graph(path, lines)
