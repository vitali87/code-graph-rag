"""The repositories the Go tests index, and what cgr answered on each
(`recorded_answers.py`).

`fixtures/go_answers` was recorded from Python's Go code before it was
deleted, with every capture group on, while it still ran beside the Rust
engine, and holds the engine to it (docs/reports/PHASE3_GO.md, section 6).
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

from collections.abc import Mapping
from pathlib import Path

from codebase_rag.tests.recorded_answers import GO_ANSWERS, write_files
from codebase_rag.tests.test_go_engine_calls import CALL_CORNERS
from codebase_rag.tests.test_go_engine_definition_facts import FACTS_CORNERS
from codebase_rag.tests.test_go_engine_definition_props import PROPS_CORNERS
from codebase_rag.tests.test_go_engine_definition_rows import ROWS_CORNERS
from codebase_rag.tests.test_go_engine_incremental import SYNC_CORNERS
from codebase_rag.tests.test_go_engine_index import _GO_MOD, _MODULE, CORNERS
from codebase_rag.tests.test_go_engine_interfaces import HELD_CORNERS, LINK_CORNERS
from codebase_rag.tests.test_go_engine_io_view import IO_CORNERS

CORPUS = "corpus"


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
    """The repository `name` at `root`, byte for byte the recorded one."""
    files: Mapping[str, str | bytes] = (
        GO_ANSWERS.sources()
        if name == CORPUS
        else {**REPOSITORIES, **TYPE_CHECKED}[name]
    )
    return write_files(root, {_GO_MOD: _MODULE, **files})
