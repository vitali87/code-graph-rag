"""Project-scoped messaging reports for the command line."""

import sys
from pathlib import Path

import click

from .. import constants as cs
from ..deployment.cli import _table
from ..graph_cli import _emit, _project_and_fetch, _unknown_project
from ..sync_guard import partial_graph_refusal
from .queries import TopicError, Topics

_EMPTY = "No matching topics."
_CONFLICT = "Select only one of --impact and --dead."


def _counts(counts: dict[str, int]) -> str:
    return ", ".join(f"{project} ({count})" for project, count in counts.items()) or "-"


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
            if impact is not None:
                hops = index.impact(name, impact)
                projects.update(row["consumer_project"] for row in hops)
            for linked in sorted(projects):
                if message := partial_graph_refusal(graph, linked):
                    raise TopicError(message)
            if impact is not None:
                if as_json:
                    _emit(hops)
                elif not hops:
                    click.echo(_EMPTY)
                else:
                    _table(
                        ("HOP", "VIA", "PUBLISHER", "TOPIC", "CONSUMER"),
                        [
                            (
                                str(h["depth"]),
                                h["via"],
                                h["publisher"],
                                h["topic"],
                                h["consumer"],
                            )
                            for h in hops
                        ],
                    )
                return
            rows = index.rows(name, dead=dead)
            if as_json:
                _emit(rows)
            elif not rows:
                click.echo(_EMPTY)
            else:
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
        except TopicError as exc:
            click.secho(str(exc), fg=cs.Color.RED, err=True)
            sys.exit(2)
