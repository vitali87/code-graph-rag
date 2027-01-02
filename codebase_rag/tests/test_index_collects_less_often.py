"""An index lets Python's garbage collector run less often, and puts it back.

By default a collection starts at every 700 new objects, and whatever outlives
a few of them is taken for long-lived. The syntax nodes of one file outlive
many, so the collector went through every object of the whole repository again
and again to find that nearly all are still in use.
"""

from __future__ import annotations

import gc
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import graph_updater
from codebase_rag.tests.conftest import create_and_run_updater
from codebase_rag.tests.engine_modes import not_compared
from codebase_rag.utils.collector import collects_less_often

DEFAULT = (700, 10, 10)


@pytest.fixture(autouse=True)
def default_collector() -> Iterator[None]:
    before = gc.get_threshold()
    gc.set_threshold(*DEFAULT)
    try:
        yield
    finally:
        gc.set_threshold(*before)


@collects_less_often
def _threshold_inside() -> tuple[int, int, int]:
    return gc.get_threshold()


def _project(root: Path) -> Path:
    project = root / "p"
    project.mkdir()
    for i in range(12):
        body = "\n".join(f"def f{j}(a, b):\n    return g{j}(a) + b" for j in range(40))
        (project / f"m{i}.py").write_bytes(body.encode())
    return project


@not_compared()
def test_an_index_starts_few_collections(
    temp_repo: Path, mock_ingestor: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _project(temp_repo)
    started: list[int] = []
    collections = 0

    def count(phase: str, _info: dict[str, int]) -> None:
        nonlocal collections
        collections += phase == "start"

    process = graph_updater.GraphUpdater._process_files

    def counted(self: graph_updater.GraphUpdater, force: bool = False) -> None:
        nonlocal collections
        collections = 0
        gc.callbacks.append(count)
        try:
            process(self, force=force)
        finally:
            gc.callbacks.remove(count)
            started.append(collections)

    monkeypatch.setattr(graph_updater.GraphUpdater, "_process_files", counted)
    create_and_run_updater(project, mock_ingestor)

    assert len(started) == 1
    assert started[0] < 15, f"{started[0]} collections to read 12 small files"
    assert gc.get_threshold() == DEFAULT


def test_the_collector_is_put_back_when_an_index_fails(
    temp_repo: Path, mock_ingestor: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[int] = []

    def fail(_self: graph_updater.GraphUpdater, **_options: bool) -> None:
        seen.append(gc.get_threshold()[0])
        raise OSError("disk full")

    monkeypatch.setattr(graph_updater.GraphUpdater, "_process_files", fail)
    project = _project(temp_repo)
    with pytest.raises(OSError, match="disk full"):
        create_and_run_updater(project, mock_ingestor)

    assert seen[0] > DEFAULT[0]
    assert gc.get_threshold() == DEFAULT


def test_only_the_first_threshold_is_raised() -> None:
    first, *others = _threshold_inside()

    assert first > DEFAULT[0]
    assert others == [10, 10]


@pytest.mark.parametrize("chosen", [(0, 10, 10), (1_000_000, 5, 5)])
def test_a_collector_that_runs_less_already_is_left_alone(
    chosen: tuple[int, int, int],
) -> None:
    # 0 turns automatic collection off.
    gc.set_threshold(*chosen)

    assert _threshold_inside() == chosen
    assert gc.get_threshold() == chosen


def test_an_index_inside_another_leaves_the_outer_setting() -> None:
    @collects_less_often
    def outer() -> tuple[tuple[int, int, int], tuple[int, int, int]]:
        inside = _threshold_inside()
        return inside, gc.get_threshold()

    inside, after = outer()

    assert inside == after
    assert after[0] > DEFAULT[0]
    assert gc.get_threshold() == DEFAULT


def test_an_index_that_ends_last_does_not_keep_the_setting() -> None:
    # Two at once, in two threads: the second starts while the first runs and
    # ends after it. What the second found was the first one's setting.
    @collects_less_often
    def second() -> None:
        gc.set_threshold(*DEFAULT)

    @collects_less_often
    def first() -> tuple[int, int, int]:
        second()
        return gc.get_threshold()

    assert first() == DEFAULT
