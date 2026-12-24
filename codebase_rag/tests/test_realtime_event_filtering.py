from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from watchdog.events import (
    FileClosedNoWriteEvent,
    FileCreatedEvent,
    FileDeletedEvent,
    FileModifiedEvent,
    FileOpenedEvent,
    FileSystemEvent,
)

from codebase_rag.watch import CodeChangeEventHandler

# The watcher decides WHICH events reach the graph; GraphUpdater.reingest
# decides what happens to them (issue #1524; see test_reingest.py for the
# delete/re-parse/File-node contract these tests used to assert inline).


@pytest.fixture
def handler(mock_updater: MagicMock) -> CodeChangeEventHandler:
    h = CodeChangeEventHandler(mock_updater, debounce_seconds=0)
    return h


def _make_event(event_type: str, src_path: str) -> FileSystemEvent:
    ev = MagicMock(spec=FileSystemEvent)
    ev.event_type = event_type
    ev.src_path = src_path
    ev.is_directory = False
    return ev


def test_watcher_filters_crud_readonly_bytes_and_non_code_events(
    handler: CodeChangeEventHandler, mock_updater: MagicMock, temp_repo: Path
) -> None:
    # Modified, created, and deleted events dispatch to reingest.
    f_mod = temp_repo / "app.py"
    f_mod.write_text("x = 1", encoding="utf-8")
    handler.dispatch(FileModifiedEvent(str(f_mod)))
    mock_updater.reingest.assert_called_once_with((f_mod,))
    mock_updater.reingest.reset_mock()

    f_new = temp_repo / "new.py"
    f_new.write_text("y = 2", encoding="utf-8")
    handler.dispatch(FileCreatedEvent(str(f_new)))
    mock_updater.reingest.assert_called_once_with((f_new,))
    mock_updater.reingest.reset_mock()

    f_gone = temp_repo / "gone.py"
    handler.dispatch(FileDeletedEvent(str(f_gone)))
    mock_updater.reingest.assert_called_once_with((), deleted=(f_gone,))
    mock_updater.reingest.reset_mock()

    # Read-only and access events are ignored.
    f_ro = temp_repo / "read_only.py"
    f_ro.touch()
    for event_cls in (FileOpenedEvent, FileClosedNoWriteEvent):
        handler.dispatch(event_cls(str(f_ro)))
    handler.dispatch(_make_event("access", str(f_ro)))
    mock_updater.reingest.assert_not_called()

    # Bytes paths are decoded and non-code files also reach reingest.
    f_raw = temp_repo / "raw.py"
    f_raw.touch()
    handler._process_change(_make_event("modified", str(f_raw).encode()))
    mock_updater.reingest.assert_called_once_with((f_raw,))
    mock_updater.reingest.reset_mock()

    for filename in ("readme.md", "config.json"):
        f_doc = temp_repo / filename
        f_doc.write_text("x", encoding="utf-8")
        handler.dispatch(FileCreatedEvent(str(f_doc)))
        mock_updater.reingest.assert_called_once_with((f_doc,))
        mock_updater.reingest.reset_mock()


def test_watcher_handles_mixed_and_multi_file_sequences(
    handler: CodeChangeEventHandler, mock_updater: MagicMock, temp_repo: Path
) -> None:
    f = temp_repo / "ephemeral.py"
    f.write_text("a = 1", encoding="utf-8")
    handler.dispatch(FileCreatedEvent(str(f)))
    f.write_text("a = 2", encoding="utf-8")
    handler.dispatch(FileModifiedEvent(str(f)))
    f.unlink()
    handler.dispatch(FileDeletedEvent(str(f)))
    assert [c.args for c in mock_updater.reingest.call_args_list] == [
        ((f,),),
        ((f,),),
        ((),),
    ]
    assert mock_updater.reingest.call_args_list[-1].kwargs == {"deleted": (f,)}
    mock_updater.reingest.reset_mock()

    f1 = temp_repo / "a.py"
    f2 = temp_repo / "b.py"
    f1.write_text("x = 1", encoding="utf-8")
    f2.write_text("y = 2", encoding="utf-8")
    handler.dispatch(FileModifiedEvent(str(f1)))
    handler.dispatch(FileModifiedEvent(str(f2)))
    assert [c.args for c in mock_updater.reingest.call_args_list] == [
        ((f1,),),
        ((f2,),),
    ]
