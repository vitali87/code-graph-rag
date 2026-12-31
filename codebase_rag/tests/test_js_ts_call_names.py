"""What the name of a JS/TS call resolves to where Python's own reading of a
name does not hold: a class called without `new`, and an import the parser
repaired."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.tests.conftest import create_and_run_updater, get_relationships

_PROJECT = "names"


def _calls(root: Path, files: dict[str, str], extension: str) -> set[tuple[str, str]]:
    repo = root / _PROJECT
    repo.mkdir()
    for name, text in files.items():
        (repo / f"{name}{extension}").write_text(text, encoding="utf-8")
    ingestor = MagicMock()
    create_and_run_updater(repo, ingestor)
    return {
        (call.args[0][2], call.args[2][2])
        for call in get_relationships(ingestor, cs.RelationshipType.CALLS)
    }


@pytest.mark.parametrize("extension", [cs.EXT_JS, cs.EXT_TS])
def test_a_class_called_without_new_types_no_receiver(
    tmp_path: Path, extension: str
) -> None:
    # JS/TS raises on `Box()`: only Python's call of a class constructs.
    # Two classes hold `open`, so its name alone picks neither.
    files = {
        "kit": "export class Box { open() {} }\nexport class Lid { open() {} }\n",
        "use": (
            "import { Box } from './kit';\n"
            "function called() { Box().open(); }\n"
            "function made() { new Box().open(); }\n"
        ),
    }

    calls = _calls(tmp_path, files, extension)

    assert (f"{_PROJECT}.use.made", f"{_PROJECT}.kit.Box.open") in calls
    assert (f"{_PROJECT}.use.called", f"{_PROJECT}.kit.Box.open") not in calls


@pytest.mark.parametrize("extension", [cs.EXT_JS, cs.EXT_TS])
def test_an_import_with_no_local_name_keeps_the_files_calls(
    tmp_path: Path, extension: str
) -> None:
    # The parser repairs `Box as }` with a local name that is not there.
    files = {
        "kit": "export class Box {}\nexport function pack() {}\n",
        "use": (
            "import { Box as } from './kit';\n"
            "import { pack } from './kit';\n"
            "function go() {}\n"
            "function f() { go(); pack(); gone(); }\n"
        ),
    }

    calls = _calls(tmp_path, files, extension)

    caller = f"{_PROJECT}.use.f"
    assert (caller, f"{_PROJECT}.use.go") in calls
    assert (caller, f"{_PROJECT}.kit.pack") in calls
