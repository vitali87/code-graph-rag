"""Reports over static schema facts, including explicitly linked projects."""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path

import click

from .. import cli_help as ch
from .. import constants as cs
from ..graph_cli import _emit, _graph_options, _project_and_fetch, _unknown_project
from ..graph_query import QueryFn, capture_gap, indexed_projects
from ..services import QueryProtocol
from ..sync_guard import partial_graph_refusal
from .queries import Schema, SchemaError, Use, grouped
from .sharing import sharing_peers

_UNCAPTURED = "Project {name!r} has no schema capture. Re-index with --capture +schema."
_UNINDEXED_PEER = (
    "Project {name!r} shares a database with this one but is not indexed. "
    "Index it with --capture +schema."
)
_EMPTY = "No matches."


def _options[F: Callable[..., None]](fn: F) -> F:
    return _graph_options(
        click.option("--json", "as_json", is_flag=True, help=ch.HELP_SCHEMA_JSON)(fn)
    )


def _check_peers(
    ingestor: QueryProtocol, fetch: QueryFn, project: str, linked: set[str]
) -> None:
    """Refuse a report on a database one of whose users was not read. A
    project declared to share it has no table to be linked by until its
    schema is captured."""
    indexed = indexed_projects(fetch)
    for peer in sorted(linked | sharing_peers(project)):
        if peer not in indexed:
            raise SchemaError(_UNINDEXED_PEER.format(name=peer))
        if capture_gap(fetch, peer, cs.CAPTURE_GROUP_RELS[cs.CaptureGroup.SCHEMA]):
            raise SchemaError(_UNCAPTURED.format(name=peer))
        if error := partial_graph_refusal(ingestor, peer):
            raise SchemaError(error)


def _query[T](
    project: str | None, repo_path: Path, report: Callable[[Schema], list[T]]
) -> list[T]:
    name, fetch, ingestor = _project_and_fetch(project, repo_path)
    with ingestor:
        refusal = _unknown_project(fetch, name, project, repo_path)
        if not refusal:
            try:
                schema = Schema(fetch, name, shared=True)
                _check_peers(ingestor, fetch, name, schema.projects)
                return report(schema)
            except SchemaError as exc:
                message = str(exc)
    if refusal:
        click.secho(refusal.message, fg=cs.Color.RED, err=True)
        sys.exit(refusal.exit_code)
    raise click.UsageError(message)


def _use(use: Use) -> str:
    action = "write" if use["write"] else "read"
    handler = " ← " + ", ".join(use["handlers"]) if use["handlers"] else ""
    return f"  {action:<5} {use['caller']}  {use['path']}:{use['line']}  {use['via']}{handler}"


@click.group(help=ch.CMD_SCHEMA, no_args_is_help=True)
def cli() -> None:
    """Report schema facts without a database connection to the application."""


@cli.command(help=ch.HELP_SCHEMA_COLUMNS)
@_options
@click.option("--unused", is_flag=True, help=ch.HELP_SCHEMA_UNUSED)
@click.option("--written-only", is_flag=True, help=ch.HELP_SCHEMA_WRITTEN)
def columns(
    project: str | None,
    repo_path: Path,
    as_json: bool,
    unused: bool,
    written_only: bool,
) -> None:
    rows = _query(project, repo_path, lambda schema: schema.columns())
    if unused or written_only:
        rows = [r for r in rows if not r["reads"] and (not written_only or r["writes"])]
    if as_json:
        _emit(rows)
        return
    click.echo(
        "\n".join(
            f"{r['qualified_name']}  {r['data_type'] or '?'}  reads={r['reads']} writes={r['writes']}"
            for r in rows
        )
        or _EMPTY
    )


@cli.command(help=ch.HELP_SCHEMA_IMPACT)
@_options
@click.argument("column")
def impact(column: str, project: str | None, repo_path: Path, as_json: bool) -> None:
    groups = _query(project, repo_path, lambda schema: grouped(schema.impact(column)))
    if as_json:
        _emit(groups)
        return
    if not groups:
        click.echo(_EMPTY)
    for group in groups:
        click.echo(f"{group['project']} ({group['language']})")
        for use in group["readers"] + group["writers"]:
            click.echo(_use(use))


@cli.command(help=ch.HELP_SCHEMA_MIGRATION)
@_options
@click.argument("path")
@click.option("--strict", is_flag=True, help=ch.HELP_SCHEMA_STRICT)
def migration_check(
    path: str, project: str | None, repo_path: Path, as_json: bool, strict: bool
) -> None:
    changes = _query(project, repo_path, lambda schema: schema.migration(path))
    if as_json:
        _emit(changes)
    else:
        if not changes:
            click.echo(_EMPTY)
        for row in changes:
            new = f" → {row['to_name']}" if row["to_name"] else ""
            click.echo(
                f"{row['path']}:{row['line']}  {row['op']}  {row['table']}.{row['column']}{new}"
            )
            for use in row["uses"]:
                click.echo(_use(use))
    if strict and any(row["uses"] for row in changes):
        sys.exit(1)


@cli.command(help=ch.HELP_SCHEMA_DRIFT)
@_options
def drift(project: str | None, repo_path: Path, as_json: bool) -> None:
    rows = _query(project, repo_path, Schema.drift)
    if as_json:
        _emit(rows)
        return
    click.echo(
        "\n".join(
            f"{r['model']}  {r['table']}.{r['column']}  {r['kind']}  {r['model_type'] or '?'} / {r['column_type'] or '?'}"
            for r in rows
        )
        or _EMPTY
    )
