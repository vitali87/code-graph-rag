"""An untyped JS member call looks its candidates up in the file's imports at once.

`x.render()` binds to the one `render` the file can see. A repository has
hundreds of them, and each was compared with every import of the file, one
import at a time; the imports were gathered even for a name nothing defines.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.tests.conftest import create_and_run_updater, get_relationships


def _index(project: Path, ingestor: MagicMock, files: dict[str, str]) -> GraphUpdater:
    project.mkdir()
    for name, source in files.items():
        # Bytes, so the line ends are the same on Windows.
        (project / name).write_bytes(source.encode())
    return create_and_run_updater(project, ingestor, skip_if_missing="javascript")


def _view(name: str, method: str = "render") -> str:
    return f"export class {name} {{ {method}() {{ return 1; }} }}\n"


def _calls_from_run(ingestor: MagicMock) -> set[str]:
    return {
        call.args[2][2].partition(".")[2]
        for call in get_relationships(ingestor, "CALLS")
        if call.args[0][2].endswith(".main.run")
    }


def test_the_one_imported_candidate_is_called(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    files = {
        "view.js": _view("View"),
        "other.js": _view("Other"),
        "main.js": "import { View } from './view';\n"
        "export function run(x) { x.render(); }\n",
    }
    _index(temp_repo / "one", mock_ingestor, files)

    assert _calls_from_run(mock_ingestor) == {"view.View.render"}


def test_a_module_whose_name_only_starts_like_an_import_stays_out_of_view(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    files = {
        "view.js": "export const size = 1;\n",
        "viewer.js": _view("Viewer"),
        "main.js": "import { size } from './view';\nimport * as v from './view';\n"
        "export function run(x) { x.render(); }\n",
    }
    _index(temp_repo / "alike", mock_ingestor, files)

    assert _calls_from_run(mock_ingestor) == set()


def test_two_imported_candidates_bind_neither(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    files = {
        "view.js": _view("View"),
        "other.js": _view("Other"),
        "main.js": "import { View } from './view';\nimport { Other } from './other';\n"
        "export function run(x) { x.render(); }\n",
    }
    _index(temp_repo / "two", mock_ingestor, files)

    assert _calls_from_run(mock_ingestor) == set()
