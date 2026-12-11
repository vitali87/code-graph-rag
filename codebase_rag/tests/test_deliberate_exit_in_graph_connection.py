"""A command that ends itself on purpose inside a graph connection (#2414).

`cgr delete-project` with an unknown name, a declined or refused `--clean`,
and a refused `cgr rename` all print their own message and then raise
`typer.Exit` inside `with connect_memgraph(...)`. The connection's `__exit__`
logged every exception as a failed write, so each of those correct, safe
endings was followed by an ERROR line and a traceback that read as a crash.

The ingestor here is the real one; only the socket underneath it is faked,
because mocking the whole context manager is what hid this.
"""

from __future__ import annotations

import re
from collections.abc import Generator
from contextlib import AbstractContextManager
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple
from unittest.mock import MagicMock, patch

import click
import pytest
import typer
from loguru import logger
from typer.testing import CliRunner

from codebase_rag import constants as cs
from codebase_rag import logs as ls
from codebase_rag.cli import app
from codebase_rag.editing.rename import RenameRefused
from codebase_rag.services.graph_service import MemgraphIngestor

if TYPE_CHECKING:
    from loguru import Message

runner = CliRunner()

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")

_STORED_NAME = "click__a52330d6"
_OTHER_PROJECT = "acme"
_THIS_PROJECT = "this-repo"


class _Logged(NamedTuple):
    level: str
    message: str
    error: BaseException | None


@pytest.fixture
def logged() -> Generator[list[_Logged], None, None]:
    records: list[_Logged] = []

    def sink(message: Message) -> None:
        record = message.record
        attached = record["exception"]
        records.append(
            _Logged(
                record["level"].name,
                record["message"],
                attached.value if attached is not None else None,
            )
        )

    sink_id = logger.add(sink, level="DEBUG")
    try:
        yield records
    finally:
        logger.remove(sink_id)


@pytest.fixture
def conn() -> Generator[MagicMock, None, None]:
    connection = MagicMock()
    with patch.object(MemgraphIngestor, "_create_connection", return_value=connection):
        yield connection


def _alarming(records: list[_Logged]) -> list[_Logged]:
    # What a default (INFO) sink would show as a failure: a warning or worse,
    # or any visible line that drags a traceback along.
    return [
        r
        for r in records
        if r.level in {"WARNING", "ERROR", "CRITICAL"}
        or (r.error is not None and r.level != "DEBUG")
    ]


def _plain(text: str) -> str:
    return _ANSI_RE.sub("", text)


def _ingestor() -> MemgraphIngestor:
    return MemgraphIngestor(host="localhost", port=7687)


_DELIBERATE_EXITS: tuple[tuple[BaseException, int | None], ...] = (
    (typer.Exit(), 0),
    (typer.Exit(1), 1),
    (typer.Exit(code=3), 3),
    (SystemExit(0), 0),
    (SystemExit(4), 4),
    (typer.Abort(), None),
    (click.UsageError("no such project"), 2),
    (click.ClickException("refused"), 1),
)


def _exit_code(error: BaseException) -> int | str | None:
    match error:
        case SystemExit():
            return error.code
        case typer.Exit() | click.exceptions.Exit() | click.ClickException():
            return error.exit_code
        case _:
            return None


async def test_deliberate_exits_not_logged_as_failures_sync_async_and_cause(
    conn: MagicMock, logged: list[_Logged]
) -> None:
    for stop, code in _DELIBERATE_EXITS:
        logged.clear()
        with pytest.raises(type(stop)) as raised, _ingestor():
            raise stop
        assert _alarming(logged) == [], stop
        assert raised.value is stop
        assert _exit_code(raised.value) == code

    # `async with` behaves identically.
    logged.clear()
    cm = _ingestor()
    err = typer.Exit(1)
    with pytest.raises(typer.Exit) as raised:
        async with cm:
            raise err
    assert _alarming(logged) == []
    assert raised.value.exit_code == 1

    # Chained cause stays visible at DEBUG.
    logged.clear()
    cause = ConnectionError("marker write failed")
    with pytest.raises(typer.Exit), _ingestor():
        raise typer.Exit(1) from cause
    debug = [r for r in logged if r.level == "DEBUG" and r.error is not None]
    assert len(debug) == 1
    assert debug[0].error is not None
    assert debug[0].error.__cause__ is cause


def test_real_errors_logged_and_connection_flushed_and_closed(
    conn: MagicMock, logged: list[_Logged]
) -> None:
    for error in (
        ConnectionError("bolt connection lost"),
        ValueError("bad row"),
        RuntimeError("query failed"),
        RenameRefused("refused", [], []),
    ):
        logged.clear()
        with pytest.raises(type(error)) as raised, _ingestor():
            raise error
        assert raised.value is error
        errors = [r for r in logged if r.level == "ERROR"]
        assert [r.message for r in errors] == [ls.MG_EXCEPTION.format(error=error)]
        assert errors[0].error is error

    # Connection flushes and closes on normal exit, deliberate exit, SystemExit, and errors.
    for stop in (None, typer.Exit(1), SystemExit(2), RuntimeError("query failed")):
        conn.close.reset_mock()
        ingestor = _ingestor()
        with patch.object(MemgraphIngestor, "flush_all") as flush:
            if stop is None:
                with ingestor:
                    pass
            else:
                with pytest.raises(type(stop)), ingestor:
                    raise stop
        flush.assert_called_once_with()
        conn.close.assert_called_once_with()
        assert ingestor._executor is None

    # Flush error during deliberate exit is logged without swallowing the exit code.
    logged.clear()
    conn.close.reset_mock()
    lost = RuntimeError("write lost")
    with (
        patch.object(MemgraphIngestor, "flush_all", side_effect=lost),
        pytest.raises(typer.Exit) as raised,
        _ingestor(),
    ):
        raise typer.Exit(3)
    assert raised.value.exit_code == 3
    assert ("ERROR", ls.MG_FLUSH_ERROR.format(error=lost)) in {
        (r.level, r.message) for r in logged
    }
    conn.close.assert_called_once_with()


def _with_projects(*names: str) -> AbstractContextManager[MagicMock]:
    return patch.object(MemgraphIngestor, "list_projects", return_value=list(names))


def test_cli_delete_project_and_rename_refusal_exit_cleanly(
    conn: MagicMock, logged: list[_Logged], tmp_path: Path
) -> None:
    # Deleting unknown project exits 1 with clean message, no ERROR log.
    with (
        _with_projects(_STORED_NAME, _OTHER_PROJECT),
        patch("codebase_rag.cli.delete_project_embeddings") as embeddings,
    ):
        result = runner.invoke(app, ["delete-project", "-n", "click"])
    assert result.exit_code == 1
    assert "Project 'click' is not indexed" in _plain(result.output)
    assert _alarming(logged) == []
    embeddings.assert_not_called()
    conn.close.assert_called_once_with()

    # Real graph failure during delete-project still logs ERROR.
    logged.clear()
    conn.close.reset_mock()
    failure = ConnectionError("bolt connection lost")
    with patch.object(MemgraphIngestor, "list_projects", side_effect=failure):
        res_err = runner.invoke(app, ["delete-project", "-n", "click"])
    assert res_err.exit_code == 1
    assert "bolt connection lost" in _plain(res_err.output)
    assert ls.MG_EXCEPTION.format(error=failure) in {
        r.message for r in logged if r.level == "ERROR"
    }
    conn.close.assert_called_once_with()

    # Refused rename exits 1 cleanly without ERROR log.
    logged.clear()
    conn.close.reset_mock()
    refusal = RenameRefused("Refusing to rename proj.ov.fmt@3", [], [])
    with (
        patch("codebase_rag.cli.load_parsers", return_value=({}, {})),
        patch("codebase_rag.graph_updater.GraphUpdater"),
        patch("codebase_rag.editing.rename.rename", side_effect=refusal),
    ):
        res_ren = runner.invoke(
            app,
            [
                "rename",
                "proj.ov.fmt@3",
                "format",
                "--repo-path",
                str(tmp_path),
                "--project",
                "proj",
                "--dry-run",
            ],
        )
    assert res_ren.exit_code == 1
    assert "Refusing to rename proj.ov.fmt@3" in _plain(res_ren.output)
    assert _alarming(logged) == []
    conn.close.assert_called_once_with()


def _clean_args(repo: Path) -> list[str]:
    return [
        "start",
        "--clean",
        "--repo-path",
        str(repo),
        "--project-name",
        _THIS_PROJECT,
    ]


def test_cli_clean_declined_aborted_or_non_interactive_exits_cleanly(
    conn: MagicMock, logged: list[_Logged], tmp_path: Path
) -> None:
    with (
        _with_projects(_OTHER_PROJECT, _THIS_PROJECT),
        patch.object(MemgraphIngestor, "clean_database") as wipe,
    ):
        for interactive, user_input, expected_text in (
            (True, "n\n", cs.CLI_MSG_CLEAN_ABORTED),
            (True, "", "Aborted"),
            (False, None, "Refusing to run --clean without a terminal"),
        ):
            logged.clear()
            with patch(
                "codebase_rag.cli._stdin_is_interactive", return_value=interactive
            ):
                result = runner.invoke(app, _clean_args(tmp_path), input=user_input)
            assert result.exit_code == 1, result.output
            assert expected_text in _plain(result.output)
            assert _alarming(logged) == []
            wipe.assert_not_called()
