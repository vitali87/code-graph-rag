"""A method called on a class no import names is looked up among the project's
classes of that name, in one order.

They were read from a set, which Python orders anew in each process, so what
`repo.open()` returned, and with it the calls made on that, could change from
one run to the next on the same files (found by issue #3629, whose two engines
have to agree)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from codebase_rag import constants as cs
from codebase_rag.tests.conftest import get_relationships, run_updater

_MODULES = 24
_LIBRARY = """class File{number}:
    def read(self):
        return 1


class Repo:
    def open(self):
        return File{number}()
"""
_MAIN = """def main(repo: Repo):
    opened = repo.open()
    return opened.read()
"""


def test_the_first_by_name_answers_for_classes_of_one_name(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    for number in range(_MODULES):
        (temp_repo / f"lib{number:02}.py").write_text(
            _LIBRARY.format(number=number), encoding="utf-8"
        )
    (temp_repo / "main.py").write_text(_MAIN, encoding="utf-8")
    run_updater(temp_repo, mock_ingestor)
    called = {
        call.args[2][2]
        for call in get_relationships(mock_ingestor, cs.RelationshipType.CALLS)
        if call.args[2][2].endswith(".read")
    }
    assert called == {f"{temp_repo.name}.lib00.File0.read"}
