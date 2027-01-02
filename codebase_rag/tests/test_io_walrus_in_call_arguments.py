# A walrus among a call's arguments runs after Python has read the call's
# receiver, so `cur = conn.cursor(factory=(conn := connect(...)) and Cursor)`
# derives `cur` from the connection `conn` held before the call (#4291, from
# the #4045 review).
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from codebase_rag import constants as cs
from codebase_rag.capture import resolve_capture
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers

READS_FROM = cs.RelationshipType.READS_FROM.value
_CAPTURE_IO = resolve_capture([cs.CaptureGroup.IO.value])
OLD_DB = "resource::DATABASE::old.db"
NEW_DB = "resource::DATABASE::new.db"

SOURCE = (
    "import sqlite3\n\n"
    "class Cursor(sqlite3.Cursor):\n    pass\n\n"
    "def in_argument():\n"
    "    conn = sqlite3.connect('old.db')\n"
    "    cur = conn.cursor(factory=(conn := sqlite3.connect('new.db')) and Cursor)\n"
    "    cur.execute('SELECT * FROM t')\n\n"
    "def walrus_in_argument():\n"
    "    conn = sqlite3.connect('old.db')\n"
    "    (cur := conn.cursor(factory=(conn := sqlite3.connect('new.db')) and Cursor))\n"
    "    cur.execute('SELECT * FROM t')\n\n"
    "def in_receiver():\n"
    "    conn = sqlite3.connect('old.db')\n"
    "    cur = (conn := sqlite3.connect('new.db')).cursor()\n"
    "    cur.execute('SELECT * FROM t')\n\n"
    "def after_the_call():\n"
    "    conn = sqlite3.connect('old.db')\n"
    "    cur = conn.cursor(factory=(conn := sqlite3.connect('new.db')) and Cursor)\n"
    "    again = conn.cursor()\n"
    "    again.execute('SELECT * FROM t')\n"
)


def _reads(tmp_path: Path) -> dict[str, set[str]]:
    parsers, queries = load_parsers()
    (tmp_path / "m.py").write_text(SOURCE, encoding="utf-8")
    mock = MagicMock()
    GraphUpdater(
        ingestor=mock,
        repo_path=tmp_path,
        parsers=parsers,
        queries=queries,
        capture=_CAPTURE_IO,
    ).run()
    reads: dict[str, set[str]] = {}
    for c in mock.ensure_relationship_batch.call_args_list:
        if str(c.args[1]) == READS_FROM:
            caller = c.args[0][2].rpartition(".")[2]
            reads.setdefault(caller, set()).add(c.args[2][2])
    return reads


def test_a_walrus_in_the_arguments_leaves_the_receiver_as_it_was_read(
    tmp_path: Path,
) -> None:
    reads = _reads(tmp_path)
    assert reads.get("in_argument") == {OLD_DB}
    assert reads.get("walrus_in_argument") == {OLD_DB}


def test_the_receiver_read_early_does_not_outlive_the_call(tmp_path: Path) -> None:
    reads = _reads(tmp_path)
    # A walrus in the receiver itself runs first: never the old connection.
    assert OLD_DB not in reads.get("in_receiver", set())
    # After the call, `conn` is the new connection.
    assert reads.get("after_the_call") == {NEW_DB}
