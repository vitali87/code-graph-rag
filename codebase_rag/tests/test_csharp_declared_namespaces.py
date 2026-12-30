"""A C# call costs the same to resolve in a large repository as in a small one.

`Name.Go()` is checked against the namespaces the repository declares, since an
imported namespace may start the path. Every such call used to gather them again
from every C# file. And the names one file mentions are collected in one walk,
where each used to look for itself among all that stand beside it.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from functools import partial
from pathlib import Path
from types import FrameType
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers import call_resolver, import_processor
from codebase_rag.tests.conftest import create_and_run_updater

SKIP = "c_sharp"
_COUNTED = {call_resolver.__file__, import_processor.__file__}


def _write(project: Path, files: dict[str, str]) -> None:
    project.mkdir(exist_ok=True)
    for name, source in files.items():
        # Bytes, so the line ends are the same on Windows.
        (project / name).write_bytes(source.encode())


def _lines_run(work: Callable[[], None]) -> int:
    """Lines of the call resolver and the import processor that `work` runs."""
    run = 0

    def count(frame: FrameType, event: str, _arg: str | None) -> Callable | None:
        nonlocal run
        if frame.f_code.co_filename not in _COUNTED:
            return None
        if event == "line":
            run += 1
        return count

    before = sys.gettrace()
    sys.settrace(count)
    try:
        work()
    finally:
        sys.settrace(before)
    return run


def _app(calls: int) -> str:
    body = "\n".join(f"    string.Go{i}();" for i in range(calls))
    return (
        "using Area0;\nnamespace App;\npublic class Main {\n"
        f"  public void Run() {{\n{body}\n  }}\n}}\n"
    )


def _areas(files: int) -> dict[str, str]:
    return {
        f"Area{i}.cs": f"namespace Area{i};\npublic class Type{i} {{ }}\n"
        for i in range(files)
    }


def _cost_of_forty_calls(root: Path, ingestor: MagicMock, files: int) -> int:
    lines = []
    for calls in (10, 50):
        project = root / f"p{files}_{calls}"
        _write(project, {**_areas(files), "Main.cs": _app(calls)})
        lines.append(_lines_run(partial(_run, project, ingestor)))
    return lines[1] - lines[0]


def _run(project: Path, ingestor: MagicMock) -> None:
    create_and_run_updater(project, ingestor, skip_if_missing=SKIP)


def test_a_call_costs_no_more_among_more_files(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    few = _cost_of_forty_calls(temp_repo, mock_ingestor, 10)
    many = _cost_of_forty_calls(temp_repo, mock_ingestor, 60)

    assert few > 0, "fixture guard: no call was read"
    assert many < few * 1.2, (
        f"40 calls run {few} lines among 10 files and {many} among 60"
    )


def _identifiers(source: str) -> frozenset[str]:
    parsers, _queries = load_parsers()
    if cs.SupportedLanguage.CSHARP not in parsers:
        pytest.skip("csharp parser not available")
    tree = parsers[cs.SupportedLanguage.CSHARP].parse(source.encode())
    processor = import_processor.ImportProcessor(Path("p"), "p")
    return processor._collect_csharp_identifiers(tree.root_node)


def _collect(source: str) -> None:
    assert "I0" in _identifiers(source), "fixture guard: no name was collected"


def _bases(count: int) -> str:
    return f"class C : {', '.join(f'I{i}' for i in range(count))} {{ }}\n"


def test_twice_the_names_side_by_side_are_not_four_times_the_work() -> None:
    _identifiers(_bases(1))
    short = _lines_run(partial(_collect, _bases(150)))
    long = _lines_run(partial(_collect, _bases(300)))

    assert long < short * 2.3, (
        f"{short} lines for 150 names and {long} for 300: linear is about {short * 2}"
    )


@pytest.mark.parametrize(
    ("source", "names"),
    [
        # A type keeps its evidence although a member is called the same.
        ("class C { Widget Widget; }", {"Widget"}),
        ("class C : Base { int Base; }", {"Base"}),
        ("class C { List<Item> all; int Item; }", {"List", "Item"}),
        # A plain mention stands for the file's own declaration if there is one.
        ("class C { void Run() { Used(); } }", {"Used"}),
        ("class C { void Helper() { Helper(); } }", set()),
        ("class C { void Run() { x = Other.Name; } int Name; }", {"x", "Other"}),
        # A declaration alone is no evidence.
        ("class C { int field; }", set()),
    ],
)
def test_only_names_that_may_come_from_elsewhere_are_collected(
    source: str, names: set[str]
) -> None:
    assert _identifiers(source) == names


def _undecided(updater: GraphUpdater, module: str, path: str) -> bool:
    """Whether a search by name may still answer for `path`."""
    resolver = updater.factory.call_processor._resolver
    result, decided = resolver._resolve_csharp_qualified_call(path, module)
    assert result is None
    return not decided


def _read_again(updater: GraphUpdater, module: str, source: str) -> None:
    csharp = cs.SupportedLanguage.CSHARP
    parsers, queries = load_parsers()
    updater.factory.import_processor.parse_imports(
        parsers[csharp].parse(source.encode()).root_node, module, csharp, queries
    )


_LIB = "namespace Acme.Lib;\npublic class Real { }\n"
_MAIN = "using Lib = Acme.Lib;\nnamespace App;\npublic class Main { }\n"


def _repository(root: Path, ingestor: MagicMock, files: dict[str, str]) -> GraphUpdater:
    project = root / "p"
    _write(project, files)
    return create_and_run_updater(project, ingestor, skip_if_missing=SKIP)


def test_a_path_into_a_declared_namespace_is_decided(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # The repository declares `Acme.Lib`, and no `Missing` in it.
    updater = _repository(temp_repo, mock_ingestor, {"Lib.cs": _LIB, "Main.cs": _MAIN})

    assert not _undecided(updater, "p.Main", "Lib.Missing.Go")


def test_a_path_into_a_namespace_nobody_declares_is_left_open(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    updater = _repository(temp_repo, mock_ingestor, {"Main.cs": _MAIN})

    assert _undecided(updater, "p.Main", "Lib.Missing.Go")


def test_a_namespace_leaves_with_the_last_file_that_declares_it(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    updater = _repository(
        temp_repo,
        mock_ingestor,
        {"Lib.cs": _LIB, "Twin.cs": _LIB.replace("Real", "Twin"), "Main.cs": _MAIN},
    )
    imports = updater.factory.import_processor
    assert not _undecided(updater, "p.Main", "Lib.Missing.Go")

    imports.drop_module_import_state("p.Lib")
    assert not _undecided(updater, "p.Main", "Lib.Missing.Go")

    imports.drop_module_import_state("p.Twin")
    assert _undecided(updater, "p.Main", "Lib.Missing.Go")


def test_a_file_read_again_brings_and_takes_its_namespace(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    other = "namespace Other;\npublic class Real { }\n"
    updater = _repository(temp_repo, mock_ingestor, {"Lib.cs": other, "Main.cs": _MAIN})
    assert _undecided(updater, "p.Main", "Lib.Missing.Go")

    _read_again(updater, "p.Lib", _LIB)
    assert not _undecided(updater, "p.Main", "Lib.Missing.Go")

    _read_again(updater, "p.Lib", other)
    assert _undecided(updater, "p.Main", "Lib.Missing.Go")


def test_a_file_this_run_did_not_read_still_declares_its_namespace(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    updater = _repository(temp_repo, mock_ingestor, {"Lib.cs": _LIB, "Main.cs": _MAIN})
    imports = updater.factory.import_processor
    imports.drop_module_import_state("p.Lib")
    assert _undecided(updater, "p.Main", "Lib.Missing.Go")

    imports.recover_unparsed_csharp_state({"p.Lib": str(temp_repo / "p" / "Lib.cs")})

    assert not _undecided(updater, "p.Main", "Lib.Missing.Go")
