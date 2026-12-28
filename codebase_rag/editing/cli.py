"""The `cgr edits` command group: show or undo recorded edit transactions."""

from __future__ import annotations

import sys
import unicodedata
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import click

from .. import cli_help as ch
from .. import constants as cs
from .transaction import (
    TransactionConflict,
    TransactionError,
    entry_diff,
    entry_interrupted,
    entry_project,
    load_history,
    undo_steps,
)

if TYPE_CHECKING:
    from ..services.graph_service import MemgraphIngestor


@click.group(
    help=ch.CMD_EDITS_GROUP,
    short_help=ch.CMD_EDITS_GROUP,
    epilog=ch.EPILOG_EDITS,
    no_args_is_help=True,
)
def cli() -> None:
    """Group callback: subcommands carry the behaviour."""


def _repo_option[F: Callable[..., None]](fn: F) -> F:
    return click.option(
        "--repo-path",
        type=click.Path(exists=True, file_okay=False, path_type=Path),
        default=Path(cs.MCP_DEFAULT_DIRECTORY),
        show_default=True,
        help=ch.HELP_EDITS_REPO_PATH,
    )(fn)


def _sanitise_terminal_line(value: object) -> str:
    """Escape control, ANSI escape, and Unicode format/bidi characters on one line."""
    text = str(value)
    return "".join(
        ch
        if ch.isprintable() and unicodedata.category(ch) != "Cf"
        else cs.UI_ESCAPED_CHAR.format(code=ord(ch))
        for ch in text
    )


def _sanitise_terminal_block(text: str) -> str:
    """Escape terminal control/bidi chars while preserving ordinary newlines and tabs."""
    normalised = text.replace("\r\n", "\n")
    return "".join(
        ch
        if (
            ch in ("\n", "\t")
            or (ch.isprintable() and unicodedata.category(ch) != "Cf")
        )
        else cs.UI_ESCAPED_CHAR.format(code=ord(ch))
        for ch in normalised
    )


@cli.command(
    "show",
    help=ch.CMD_EDITS_SHOW,
    short_help=ch.CMD_EDITS_SHOW,
    epilog=ch.EXAMPLES_EDITS_SHOW,
)
@click.option(
    "-n",
    "--count",
    type=click.IntRange(min=1),
    default=5,
    show_default=True,
    help=ch.HELP_EDITS_COUNT,
)
@click.option(
    "--diff", "show_diff", is_flag=True, default=False, help=ch.HELP_EDITS_DIFF
)
@_repo_option
def show_cmd(count: int, show_diff: bool, repo_path: Path) -> None:
    entries = load_history(repo_path.resolve())
    if not entries:
        click.echo("No recorded edit transactions")
        return
    for entry in reversed(entries[-count:]):
        files = entry.get(cs.EDIT_KEY_FILES, [])
        verification = entry.get(cs.EDIT_KEY_VERIFICATION, {})
        ok_value = (
            verification.get(cs.EDIT_KEY_OK, True)
            if isinstance(verification, dict)
            else True
        )
        header = "{tx}  {at}  {count} file(s)  verification={ok}".format(
            tx=_sanitise_terminal_line(entry.get(cs.EDIT_KEY_ID, "")),
            at=_sanitise_terminal_line(entry.get(cs.EDIT_KEY_AT, "")),
            count=len(files),
            ok=_sanitise_terminal_line(ok_value),
        )
        if recorded_project := entry_project(entry):
            header += f"  project={_sanitise_terminal_line(recorded_project)}"
        if entry_interrupted(entry):
            header += "  interrupted: undo restores the files it had changed"
        click.echo(_sanitise_terminal_line(header))
        for staged in files:
            click.echo(f"  {_sanitise_terminal_line(staged.get(cs.KEY_PATH, ''))}")
        if show_diff:
            click.echo(_sanitise_terminal_block(entry_diff(entry)))


@cli.command(
    "undo",
    help=ch.CMD_EDITS_UNDO,
    short_help=ch.CMD_EDITS_UNDO,
    epilog=ch.EXAMPLES_EDITS_UNDO,
)
@click.option(
    "-n",
    "--count",
    type=click.IntRange(min=1),
    default=1,
    show_default=True,
    help=ch.HELP_EDITS_COUNT,
)
@_repo_option
@click.option("--project", "-p", default=None, help=ch.HELP_GRAPH_PROJECT)
def undo_cmd(count: int, repo_path: Path, project: str | None) -> None:
    from ..utils.path_utils import derive_project_name

    root = repo_path.resolve()
    default_project = derive_project_name(root)
    restored_by_project: dict[str, set[str]] = {}
    seen = failed = False
    try:
        for outcome in undo_steps(root, count):
            seen = True
            if outcome.applied:
                target = project or outcome.project or default_project
                restored_by_project.setdefault(target, set()).update(outcome.files)
                click.echo(
                    f"Undid transaction {_sanitise_terminal_line(outcome.transaction_id)} ({len(outcome.files)} file(s))"
                )
                for restored_path in outcome.files:
                    click.echo(f"  {_sanitise_terminal_line(restored_path)}")
            else:
                failed = True
                click.secho(
                    f"Stopped at transaction {_sanitise_terminal_line(outcome.transaction_id)}: {_sanitise_terminal_line(outcome.message)}",
                    fg="red",
                    err=True,
                )
    except (TransactionConflict, TransactionError) as error:
        failed = True
        click.secho(_sanitise_terminal_line(error), fg="red", err=True)
    finally:
        # Also when a later step stopped the run: what the earlier steps
        # restored is on disk either way, and the graph has to follow it.
        if restored_by_project:
            _resync_projects(root, project, default_project, restored_by_project)
    if failed:
        sys.exit(1)
    if not seen:
        click.echo(cs.EDIT_UNDO_NONE)


def _resync_command(
    root: Path, name: str, explicit_project: str | None, default_project: str
) -> str:
    command = f"cgr start --repo-path {root} --update-graph"
    if explicit_project is not None or name != default_project:
        command += f" --project-name {name}"
    return command


def _report_resync(
    root: Path,
    name: str,
    count: int,
    explicit_project: str | None,
    default_project: str,
    result: bool | Exception,
) -> None:
    safe_name = _sanitise_terminal_line(name)
    if isinstance(result, Exception):
        command = _resync_command(root, safe_name, explicit_project, default_project)
        message = f"The files are restored but the graph was not updated ({_sanitise_terminal_line(result)}); it still describes the undone edit. Run '{_sanitise_terminal_line(command)}' to bring it in line."
        click.secho(_sanitise_terminal_line(message), fg="yellow", err=True)
    elif result:
        message = f"Re-ingested {count} restored file(s) into the graph ({safe_name})"
        click.echo(_sanitise_terminal_line(message))
    else:
        message = f"No graph to update: project {safe_name} is not indexed (pass --project if the edit was made under another name)"
        click.echo(_sanitise_terminal_line(message), err=True)


def _resync_projects(
    root: Path,
    explicit_project: str | None,
    default_project: str,
    restored_by_project: dict[str, set[str]],
) -> None:
    """Re-ingest restored files for each project they belonged to.

    Never raises: the undo has landed, and an error here would read as a
    failed undo and invite a retry that reverses one more transaction. A
    graph that cannot follow is reported with the command that resyncs it.
    """
    from ..cli_runtime import connect_memgraph
    from ..config import settings

    results: dict[str, bool | Exception] = {}
    try:
        with connect_memgraph(batch_size=settings.resolve_batch_size(None)) as ingestor:
            known_or_err = _list_known_projects(ingestor)
            if isinstance(known_or_err, Exception):
                for name in restored_by_project:
                    results[name] = known_or_err
            else:
                for name, paths in restored_by_project.items():
                    results[name] = (
                        _reingest_restored(ingestor, root, name, sorted(paths))
                        if name in known_or_err
                        else False
                    )
    except Exception as error:
        for name in restored_by_project:
            results.setdefault(name, error)
    for name, paths in restored_by_project.items():
        _report_resync(
            root, name, len(paths), explicit_project, default_project, results[name]
        )


def _list_known_projects(ingestor: MemgraphIngestor) -> set[str] | Exception:
    try:
        return set(ingestor.list_projects())
    except Exception as error:
        return error


def _reingest_restored(
    ingestor: MemgraphIngestor, root: Path, name: str, paths: list[str]
) -> bool | Exception:
    """True once re-ingested; an Exception on failure.

    A failure is returned, not raised, because leaving the connection's
    context on an exception logs it as a crash, traceback and all.
    """
    from ..graph_updater import GraphUpdater
    from ..parser_loader import load_parsers

    try:
        parsers, queries = load_parsers()
        GraphUpdater(
            ingestor=ingestor,
            repo_path=root,
            parsers=parsers,
            queries=queries,
            project_name=name,
        ).reingest(paths)
    except Exception as error:
        return error
    return True
