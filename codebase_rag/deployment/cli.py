"""Read-only configuration and service topology commands."""

import sys
from collections.abc import Callable
from pathlib import Path

import click

from .. import cli_help as ch
from .. import constants as cs
from ..graph_cli import _emit, _graph_options, _project_and_fetch, _unknown_project
from ..sync_guard import partial_graph_refusal
from .facts import Kind
from .inventory import Inventory
from .reports import DeploymentError, KeyRow, Reports
from .topology import dot, topology

_EMPTY = "No matches."
_ONE_KIND = "Select only one of --secret and --dockerfile."
_ONE_FORMAT = "Select only one of --json and --dot."
_UNMATCHED = "no indexed project"
_DYNAMIC = "Unresolved configuration names: {count}"


def _query[T](
    project: str | None,
    repo_path: Path,
    report: Callable[[Reports], T],
    *,
    network: bool = False,
) -> T:
    name, fetch, graph = _project_and_fetch(project, repo_path)
    with graph:
        if refusal := _unknown_project(fetch, name, project, repo_path):
            click.secho(refusal.message, fg=cs.Color.RED, err=True)
            sys.exit(refusal.exit_code)
        try:
            view = Reports(Inventory(fetch), name)
            projects = view.require_capture(topology=network)
            for linked in sorted(projects):
                if message := partial_graph_refusal(graph, linked):
                    raise DeploymentError(message)
            return report(view)
        except DeploymentError as exc:
            click.secho(str(exc), fg=cs.Color.RED, err=True)
            sys.exit(2)


def _options[F: Callable[..., None]](fn: F) -> F:
    return _graph_options(
        click.option("--json", "as_json", is_flag=True, help=ch.HELP_CONFIG_JSON)(fn)
    )


@click.group(help=ch.CMD_CONFIG, no_args_is_help=True)
def config() -> None:
    # Only holds the commands below, which do the work.
    pass


@config.command(help=ch.HELP_CONFIG_UNRESOLVED)
@_options
@click.option("--environment", "-e", help=ch.HELP_CONFIG_ENVIRONMENT)
@click.option("--strict", is_flag=True, help=ch.HELP_CONFIG_STRICT)
def unresolved(
    project: str | None,
    repo_path: Path,
    as_json: bool,
    environment: str | None,
    strict: bool,
) -> None:
    rows = _query(project, repo_path, lambda view: view.unresolved(environment))
    if as_json:
        _emit(rows)
    else:
        if not rows:
            click.echo(_EMPTY)
        for row in rows:
            scope = row["service"] or row["project"]
            click.echo(
                f"{row['environment'] or '-'}  {scope}  {row['key']}  {', '.join(row['readers'])}"
            )
    if strict and rows:
        sys.exit(1)


def _key(row: KeyRow) -> str:
    services = ", ".join(row["services"]) or "-"
    return f"{row['environment']}  {row['key']} ({row['kind']})  {row['path']}:{row['line']}  {services}"


@config.command(help=ch.HELP_CONFIG_UNUSED)
@_options
@click.option("--secret", "--secrets", is_flag=True, help=ch.HELP_CONFIG_SECRET)
@click.option("--dockerfile", is_flag=True, help=ch.HELP_CONFIG_DOCKERFILE)
def unused(
    project: str | None, repo_path: Path, as_json: bool, secret: bool, dockerfile: bool
) -> None:
    if secret and dockerfile:
        raise click.UsageError(_ONE_KIND)
    kind = Kind.SECRET if secret else None
    if dockerfile:
        kind = Kind.DOCKERFILE
    rows = _query(
        project, repo_path, lambda view: view.definitions(unused=True, kind=kind)
    )
    if as_json:
        _emit(rows)
    else:
        click.echo("\n".join(_key(row) for row in rows) or _EMPTY)


@config.command(help=ch.HELP_CONFIG_IMPACT)
@_options
@click.argument("key")
def impact(key: str, project: str | None, repo_path: Path, as_json: bool) -> None:
    result = _query(project, repo_path, lambda view: view.impact(key))
    if as_json:
        _emit(result)
        return
    if not any(result.values()):
        click.echo(_EMPTY)
    for definition in result["definitions"]:
        click.echo(_key(definition))
    for reader in result["readers"]:
        route = " ← " + ", ".join(reader["handlers"]) if reader["handlers"] else ""
        click.echo(
            f"  {reader['caller']} ({reader['language']})  {reader['path']}{route}"
        )


def _table(headers: tuple[str, ...], rows: list[tuple[str, ...]]) -> None:
    columns = zip(headers, *rows, strict=True)
    widths = [max(map(len, column)) for column in columns]
    for row in (headers, *rows):
        click.echo(
            "  ".join(
                cell.ljust(width) for cell, width in zip(row, widths, strict=True)
            ).rstrip()
        )


def show_topology(
    project: str | None, repo_path: Path, as_json: bool, as_dot: bool
) -> None:
    if as_json and as_dot:
        click.echo(_ONE_FORMAT, err=True)
        sys.exit(2)
    result = _query(project, repo_path, topology, network=True)
    if as_json:
        _emit(result)
    elif as_dot:
        click.echo(dot(result))
    else:
        if not result["services"]:
            click.echo(_EMPTY)
        else:
            _table(
                ("SERVICE", "ENVIRONMENT", "PROJECT"),
                [
                    (s["qualified_name"], s["environment"], s["builds"] or _UNMATCHED)
                    for s in result["services"]
                ],
            )
        if result["edges"]:
            click.echo()
            _table(
                ("CALLER", "TARGET", "STATUS", "VIA"),
                [
                    (e["caller"], e["target"], e["status"], e["via"] or "-")
                    for e in result["edges"]
                ],
            )
        if result["dynamic_keys"]:
            click.echo(_DYNAMIC.format(count=result["dynamic_keys"]))
