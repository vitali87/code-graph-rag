from __future__ import annotations

import os
import shutil
from collections.abc import Callable, Iterator
from pathlib import Path
from unittest.mock import MagicMock, call, patch

import pytest
from watchdog.events import (
    DirCreatedEvent,
    DirDeletedEvent,
    DirMovedEvent,
    FileDeletedEvent,
    FileMovedEvent,
)

from codebase_rag import watch
from codebase_rag.tests.conftest import create_and_run_updater
from codebase_rag.watch import CodeChangeEventHandler

# A move is a deletion of its source plus a creation of its destination, and a
# directory event stands for every file beneath it. Before these were handled
# the watcher dropped all of them: atomic saves and renames never reached the
# graph, and a deleted directory's nodes stayed in it for good.


@pytest.fixture
def handler(mock_updater: MagicMock) -> CodeChangeEventHandler:
    h = CodeChangeEventHandler(mock_updater, debounce_seconds=0)
    return h


def _write(path: Path, text: str = "x = 1\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_file_move_and_debounced_rename_events(
    handler: CodeChangeEventHandler, mock_updater: MagicMock, temp_repo: Path
) -> None:
    # Atomic save over target reingests only target.
    target = _write(temp_repo / "app.py", "x = 2\n")
    handler.dispatch(FileMovedEvent(str(temp_repo / "app.py.tmp"), str(target)))
    mock_updater.reingest.assert_called_once_with((target,))

    # Rename removes source and indexes destination.
    mock_updater.reingest.reset_mock()
    src, dest = temp_repo / "a.py", _write(temp_repo / "b.py")
    handler.dispatch(FileMovedEvent(str(src), str(dest)))
    assert mock_updater.reingest.call_args_list == [
        call((), deleted=(src,)),
        call((dest,)),
    ]

    # Move into ignored dir is deletion; move out of ignored dir is creation.
    mock_updater.reingest.reset_mock()
    ignored = _write(temp_repo / "node_modules" / "a.py")
    handler.dispatch(FileMovedEvent(str(src), str(ignored)))
    mock_updater.reingest.assert_called_once_with((), deleted=(src,))

    mock_updater.reingest.reset_mock()
    handler.dispatch(FileMovedEvent(str(ignored), str(dest)))
    mock_updater.reingest.assert_called_once_with((dest,))

    # Debounced rename processes both sides once timers fire.
    mock_updater.reingest.reset_mock()
    timers: list[MagicMock] = []

    def factory(_delay: float, fn: Callable[[str], None], args: list[str]) -> MagicMock:
        timer = MagicMock()
        timer.start.side_effect = lambda: timers.append(timer)
        timer.fire = lambda: fn(*args)
        return timer

    debounced = CodeChangeEventHandler(mock_updater, timer_factory=factory)
    debounced.dispatch(FileMovedEvent(str(src), str(dest)))
    for timer in timers:
        timer.fire()
    assert mock_updater.reingest.call_args_list == [
        call((), deleted=(src,)),
        call((dest,)),
    ]


def test_directory_move_delete_and_ignored_walk_events(
    handler: CodeChangeEventHandler, mock_updater: MagicMock, temp_repo: Path
) -> None:
    # Dir delete removes all indexed files under it.
    gone = [temp_repo / "pkg" / "a.py", temp_repo / "pkg" / "sub" / "b.py"]
    mock_updater.indexed_files_under.return_value = gone
    handler.dispatch(DirDeletedEvent(str(temp_repo / "pkg")))
    mock_updater.indexed_files_under.assert_called_once_with(temp_repo / "pkg")
    assert mock_updater.reingest.call_args_list == [
        call((), deleted=(path,)) for path in gone
    ]

    # Dir move deletes old files and indexes new ones.
    mock_updater.reingest.reset_mock()
    old, new = temp_repo / "old" / "a.py", _write(temp_repo / "new" / "a.py")
    mock_updater.indexed_files_under.return_value = [old]
    handler.dispatch(DirMovedEvent(str(temp_repo / "old"), str(temp_repo / "new")))
    assert mock_updater.reingest.call_args_list == [
        call((), deleted=(old,)),
        call((new,)),
    ]

    # Dir moved into ignored path only deletes and does not walk destination.
    mock_updater.reingest.reset_mock()
    _write(temp_repo / "node_modules" / "pkg" / "a.py")
    mock_updater.indexed_files_under.return_value = [old]
    with patch.object(watch.os, "walk") as walk:
        handler.dispatch(
            DirMovedEvent(
                str(temp_repo / "pkg"), str(temp_repo / "node_modules" / "pkg")
            )
        )
    walk.assert_not_called()
    mock_updater.reingest.assert_called_once_with((), deleted=(old,))

    # DirCreated and synthetic child moves are no-ops.
    mock_updater.reingest.reset_mock()
    mock_updater.indexed_files_under.reset_mock()
    (temp_repo / "pkg_new").mkdir()
    handler.dispatch(DirCreatedEvent(str(temp_repo / "pkg_new")))
    handler.dispatch(
        FileMovedEvent(str(temp_repo / "old" / "a.py"), str(new), is_synthetic=True)
    )
    handler.dispatch(
        DirMovedEvent(
            str(temp_repo / "old" / "sub"),
            str(temp_repo / "new" / "sub"),
            is_synthetic=True,
        )
    )
    mock_updater.reingest.assert_not_called()
    mock_updater.indexed_files_under.assert_not_called()

    # Dir move skips ignored subdirectories when walking.
    _write(temp_repo / "new" / "node_modules" / "dep" / "index.js")
    mock_updater.indexed_files_under.return_value = []
    walked: list[str] = []
    real_walk = watch.os.walk

    def recording_walk(
        top: str, *args: bool, **kwargs: bool
    ) -> Iterator[tuple[str, list[str], list[str]]]:
        for entry in real_walk(top, *args, **kwargs):
            walked.append(entry[0])
            yield entry

    with patch.object(watch.os, "walk", recording_walk):
        handler.dispatch(DirMovedEvent(str(temp_repo / "old"), str(temp_repo / "new")))
    mock_updater.reingest.assert_called_once_with((new,))
    assert walked == [str(temp_repo / "new")]

    # Dir deletion reported as FileDeletedEvent removes indexed children; plain file delete deletes that file.
    mock_updater.reingest.reset_mock()
    mock_updater.indexed_files_under.return_value = gone
    handler.dispatch(FileDeletedEvent(str(temp_repo / "pkg")))
    assert mock_updater.reingest.call_args_list == [
        call((), deleted=(path,)) for path in gone
    ]

    mock_updater.reingest.reset_mock()
    mock_updater.indexed_files_under.return_value = []
    handler.dispatch(FileDeletedEvent(str(temp_repo / "a.py")))
    mock_updater.reingest.assert_called_once_with((), deleted=(temp_repo / "a.py",))


def test_expansion_failures_trigger_full_rebuild(
    handler: CodeChangeEventHandler, mock_updater: MagicMock, temp_repo: Path
) -> None:
    mock_updater.indexed_files_under.side_effect = UnicodeDecodeError(
        "utf-8", b"\xff", 0, 1, "invalid start byte"
    )
    handler.dispatch(DirDeletedEvent(str(temp_repo / "pkg")))
    mock_updater.run.assert_called_once_with(force=True)
    mock_updater.reingest.assert_not_called()

    mock_updater.run.reset_mock()
    mock_updater.indexed_files_under.side_effect = None
    mock_updater.indexed_files_under.return_value = []
    _write(temp_repo / "new" / "a.py")
    _write(temp_repo / "new" / "locked" / "b.py")
    real_scandir = watch.os.scandir

    def scandir(path: str) -> Iterator[os.DirEntry[str]]:
        if Path(path).name == "locked":
            raise PermissionError(path)
        return real_scandir(path)

    with patch.object(watch.os, "scandir", scandir):
        handler.dispatch(DirMovedEvent(str(temp_repo / "old"), str(temp_repo / "new")))
    mock_updater.run.assert_called_once_with(force=True)
    mock_updater.reingest.assert_not_called()


def test_indexed_files_under_scopes_to_subdirectory_inside_repo(
    temp_repo: Path, mock_ingestor: MagicMock, tmp_path: Path
) -> None:
    _write(temp_repo / "pkg" / "__init__.py", "")
    _write(temp_repo / "pkg" / "a.py")
    _write(temp_repo / "pkg" / "sub" / "b.py")
    _write(temp_repo / "pkgx" / "c.py")
    _write(temp_repo / "main.py")
    updater = create_and_run_updater(temp_repo, mock_ingestor)
    shutil.rmtree(temp_repo / "pkg")
    assert updater.indexed_files_under(temp_repo / "pkg") == [
        temp_repo / "pkg" / "__init__.py",
        temp_repo / "pkg" / "a.py",
        temp_repo / "pkg" / "sub" / "b.py",
    ]
    assert updater.indexed_files_under(tmp_path / "elsewhere") == []
    assert updater.indexed_files_under(temp_repo) == []
