"""An untyped JS member call looks its candidates up in the file's imports at once.

`x.render()` binds to the one `render` the file can see. A repository has
hundreds of them, and each was compared with every import of the file, one
import at a time; the imports were gathered even for a name nothing defines.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Mapping
from functools import partial
from pathlib import Path
from types import FrameType
from unittest.mock import MagicMock

import pytest

from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parsers import call_resolver
from codebase_rag.parsers.import_processor import ImportProcessor
from codebase_rag.tests.conftest import create_and_run_updater, get_relationships
from codebase_rag.types_defs import FunctionRegistryTrieProtocol

CANDIDATES = 40

# These two look inside Python's lookup, which the Rust engine never runs.
_ON_PYTHON = pytest.mark.index_engine("javascript=python,typescript=python,tsx=python")


def _index(project: Path, ingestor: MagicMock, files: dict[str, str]) -> GraphUpdater:
    project.mkdir()
    for name, source in files.items():
        # Bytes, so the line ends are the same on Windows.
        (project / name).write_bytes(source.encode())
    return create_and_run_updater(project, ingestor, skip_if_missing="javascript")


def _in_lookup(frame: FrameType) -> bool:
    code = frame.f_code
    return code.co_filename == call_resolver.__file__ and any(
        part in code.co_qualname for part in ("_js_member", "_js_prefixes_in_sight")
    )


def _lines_per_lookup(work: Callable[[], GraphUpdater]) -> float:
    """Lines each lookup of a unique visible member runs in `work`.

    Per lookup, as `--engine-mode both` indexes a repository more than once.
    """
    lookup = call_resolver.CallResolver._resolve_js_member_call_unique.__code__
    run = lookups = 0

    def count(frame: FrameType, event: str, _arg: str | None) -> Callable | None:
        nonlocal run, lookups
        if not _in_lookup(frame):
            return None
        if event == "line":
            run += 1
        elif event == "call" and frame.f_code is lookup:
            lookups += 1
        return count

    before = sys.gettrace()
    sys.settrace(count)
    try:
        work()
    finally:
        sys.settrace(before)
    assert lookups, "fixture guard: the lookup never ran"
    return run / lookups


def _view(name: str, method: str = "render") -> str:
    return f"export class {name} {{ {method}() {{ return 1; }} }}\n"


def _project(imports: int, call: str) -> dict[str, str]:
    files = {f"widget{i}.js": _view(f"Widget{i}") for i in range(CANDIDATES)}
    files |= {f"helper{i}.js": f"export const h{i} = {i};\n" for i in range(imports)}
    used = "".join(f"import {{ h{i} }} from './helper{i}';\n" for i in range(imports))
    return files | {"main.js": f"{used}export function run(x) {{ x.{call}(); }}\n"}


def _calls_from_run(ingestor: MagicMock) -> set[str]:
    return {
        call.args[2][2].partition(".")[2]
        for call in get_relationships(ingestor, "CALLS")
        if call.args[0][2].endswith(".main.run")
    }


@_ON_PYTHON
def test_each_candidate_is_not_compared_with_every_import(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    lines = {
        imports: _lines_per_lookup(
            partial(
                _index,
                temp_repo / f"imports{imports}",
                mock_ingestor,
                _project(imports, "render"),
            )
        )
        for imports in (5, 45)
    }

    assert lines[5] > CANDIDATES, "fixture guard: no candidate was looked at"
    assert lines[45] - lines[5] < 40 * 10, (
        f"{CANDIDATES} candidates run {lines[5]} lines a lookup with 5 imports "
        f"and {lines[45]} with 45"
    )


@_ON_PYTHON
def test_a_name_nothing_defines_reads_no_import(
    temp_repo: Path, mock_ingestor: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    follow = ImportProcessor.follow_js_default_import
    asked: list[str] = []

    def spy(
        self: ImportProcessor,
        qn: str,
        module_paths: Mapping[str, Path],
        function_registry: FunctionRegistryTrieProtocol,
        *,
        member: bool = False,
    ) -> str:
        if _in_lookup(sys._getframe(1)):
            asked.append(qn)
        return follow(self, qn, module_paths, function_registry, member=member)

    monkeypatch.setattr(ImportProcessor, "follow_js_default_import", spy)

    _index(temp_repo / "defined", mock_ingestor, _project(5, "render"))
    assert asked, "fixture guard: the lookup never ran"
    asked.clear()
    _index(temp_repo / "absent", mock_ingestor, _project(5, "nobodyDefinesThis"))
    assert asked == []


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


def test_the_class_a_receiver_is_declared_as_is_in_view_without_an_import(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    files = {
        "view.js": _view("View"),
        "other.js": _view("Other"),
        "main.js": "export function run(x) { x.render(); }\n",
    }
    updater = _index(temp_repo / "declared", mock_ingestor, files)
    find = updater.factory.call_processor._resolver._resolve_js_member_call_unique

    assert find("x.render", "declared.main") is None
    assert find("x.render", "declared.main", "declared.view.View") == (
        "Method",
        "declared.view.View.render",
    )
