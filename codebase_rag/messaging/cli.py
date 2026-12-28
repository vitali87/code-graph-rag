"""Project-scoped messaging reports for the command line."""

import sys
from collections.abc import Callable
from pathlib import Path

import click

from .. import constants as cs
from ..deployment.cli import _table
from ..graph_cli import _emit, _project_and_fetch, _unknown_project
from ..services.graph_service import MemgraphIngestor
from ..sync_guard import partial_graph_refusal
from .queries import Hop, TopicError, TopicRow, Topics

_EMPTY = "No matching topics."
_CONFLICT = "Select only one of --impact and --dead."


def _counts(counts: dict[str, int]) -> str:
    return ", ".join(f"{project} ({count})" for project, count in counts.items()) or "-"


def _show_hops(hops: list[Hop]) -> None:
    _table(
        ("HOP", "VIA", "PUBLISHER", "TOPIC", "CONSUMER"),
        [
            (
                str(hop["depth"]),
                hop["via"],
                f"{hop['publisher']} ({hop['path']}:{hop['line']})",
                hop["topic"],
                f"{hop['consumer']} ({hop['consumer_path']}:{hop['consumer_line']})",
            )
            for hop in hops
        ],
    )


def _show_rows(rows: list[TopicRow]) -> None:
    _table(
        ("TOPIC", "PUBLISHERS", "CONSUMERS", "STATUS"),
        [
            (
                row["topic"],
                _counts(row["publishers"]),
                _counts(row["consumers"]),
                row["status"],
            )
            for row in rows
        ],
    )


def _show[Row](rows: list[Row], table: Callable[[list[Row]], None], json: bool) -> None:
    if json:
        _emit(rows)
    elif rows:
        table(rows)
    else:
        click.echo(_EMPTY)


def _refuse_partial(graph: MemgraphIngestor, projects: set[str]) -> None:
    for linked in sorted(projects):
        if message := partial_graph_refusal(graph, linked):
            raise TopicError(message)


def show_topics(
    project: str | None, repo_path: Path, dead: bool, impact: str | None, as_json: bool
) -> None:
    if dead and impact is not None:
        click.echo(_CONFLICT, err=True)
        sys.exit(2)
    name, fetch, graph = _project_and_fetch(project, repo_path)
    with graph:
        if refusal := _unknown_project(fetch, name, project, repo_path):
            click.secho(refusal.message, fg=cs.Color.RED, err=True)
            sys.exit(refusal.exit_code)
        try:
            index = Topics(fetch)
            index.require_capture(name)
            projects = index.related(name)
            if impact is None:
                _refuse_partial(graph, projects)
                _show(index.rows(name, dead=dead), _show_rows, as_json)
            else:
                hops = index.impact(name, impact)
                _refuse_partial(graph, projects | {h["consumer_project"] for h in hops})
                _show(hops, _show_hops, as_json)
        except TopicError as exc:
            click.secho(str(exc), fg=cs.Color.RED, err=True)
            sys.exit(2)
