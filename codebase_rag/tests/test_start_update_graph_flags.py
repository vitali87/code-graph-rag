"""Issue #2478: `cgr start --update-graph` syncs and exits, so the options only
the assistant reads are refused with it instead of being dropped.

`--update-graph` took its own branch that synced and returned. `-a` was never
asked (exit 0, and `--output-format json` printed a human sync line, not
JSON), `--no-sync` was contradicted by a sync that ran anyway, and `--projects`
was ignored. The help said the command would "continue" after the sync, and
`--project-name` claimed a default (the bare directory name) that is not the
name stored.
"""

from __future__ import annotations

import re
from collections.abc import Generator
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import MagicMock, patch

import click
import pytest
from typer.testing import CliRunner

from codebase_rag import cli_help as ch
from codebase_rag import constants as cs
from codebase_rag.cli import app
from codebase_rag.utils.path_utils import derive_project_name

runner = CliRunner()


@dataclass
class _Start:
    sync: MagicMock
    stack: MagicMock


@pytest.fixture
def start() -> Generator[_Start, None, None]:
    with (
        patch("codebase_rag.cli._run_graph_sync") as sync,
        patch("codebase_rag.cli._maybe_start_stack") as stack,
    ):
        yield _Start(sync=sync, stack=stack)


def _invoke(repo: Path, *extra: str) -> tuple[int, str]:
    result = runner.invoke(app, ["start", "--repo-path", str(repo), *extra])
    return result.exit_code, " ".join(click.unstyle(result.output).split())


def test_update_graph_refuses_assistant_only_options(
    start: _Start, tmp_path: Path
) -> None:
    # Bare `cgr start` (neither --update-graph nor --clean) exits 1 with guidance.
    code, output = _invoke(tmp_path)
    assert code == 1, output
    assert cs.CLI_ERR_START_REQUIRES_ACTION in output
    assert "--update-graph" in output
    assert "--clean" in output
    assert "cgr mcp-server" in output
    start.stack.assert_not_called()
    start.sync.assert_not_called()

    # Removed interactive/assistant flags are rejected by Typer with exit 2.
    removed_flags = [
        ["--ask-agent", "What does main call?"],
        ["-a", "What does main call?"],
        ["--orchestrator", "openai:gpt-4o"],
        ["--cypher", "openai:gpt-4o"],
        ["--no-sync"],
        ["--projects", "alpha,beta"],
        ["--no-confirm"],
        ["--no-instructions"],
        ["--output-format", "json"],
    ]
    for extra in removed_flags:
        flag_code, flag_out = _invoke(tmp_path, *extra)
        assert flag_code == cs.CLI_EXIT_USAGE_ERROR, (extra, flag_out)
        start.stack.assert_not_called()
        start.sync.assert_not_called()

    # `cgr optimize` command was removed (exit 2).
    opt_res = runner.invoke(app, ["optimize", "python"])
    assert opt_res.exit_code == cs.CLI_EXIT_USAGE_ERROR, opt_res.output


def test_start_help_and_project_name_help_texts(tmp_path: Path) -> None:
    assert "continuing" not in ch.HELP_UPDATE_GRAPH
    assert "--workspace" in ch.HELP_UPDATE_GRAPH

    assert "repo directory name" not in ch.HELP_PROJECT_NAME
    assert "cgr status" in ch.HELP_PROJECT_NAME
    [example] = re.findall(r"\b\w+__[0-9a-f]+\b", ch.HELP_PROJECT_NAME)
    derived = derive_project_name(tmp_path / "myrepo")
    assert example.split(cs.PROJECT_NAME_DIGEST_MARKER)[0] == "myrepo"
    assert len(example) == len(derived)
    assert "never share one" not in ch.HELP_PROJECT_NAME
    for fragment in ("on one machine", "collision", "one graph"):
        assert fragment in ch.HELP_PROJECT_NAME

    result = runner.invoke(app, ["start", "--help"], env={"COLUMNS": "200"})
    output = " ".join(click.unstyle(result.output).replace("│", " ").split())
    assert result.exit_code == 0
    assert "before continuing" not in output
    assert "repo directory name" not in output
    assert " ".join(ch.HELP_UPDATE_GRAPH.split()) in output


def test_update_graph_and_normal_start_option_routing(
    start: _Start, tmp_path: Path
) -> None:
    # --update-graph alone syncs and exits; --no-embeddings reaches stack start.
    for flag in (False, True):
        start.sync.reset_mock()
        start.stack.reset_mock()
        extra = ["--no-embeddings"] if flag else []
        code, output = _invoke(tmp_path, "--update-graph", *extra)
        assert code == 0, output
        start.sync.assert_called_once()
        assert start.sync.call_args.kwargs["repo"] == tmp_path.resolve()
        start.stack.assert_called_once_with(skip_embeddings=flag)

    # Sync options forwarded under --update-graph.
    start.sync.reset_mock()
    out = tmp_path / "graph.json"
    code, output = _invoke(
        tmp_path,
        "--update-graph",
        "--clean",
        "--yes",
        "-o",
        str(out),
        "--project-name",
        "tsmove",
        "--exclude",
        "vendor",
        "--capture",
        "calls",
        "--no-embeddings",
        "--batch-size",
        "7",
    )
    assert code == 0, output
    kwargs = start.sync.call_args.kwargs
    assert kwargs["clean"] is True
    assert kwargs["assume_yes"] is True
    assert kwargs["output"] == str(out)
    assert kwargs["project_name"] == "tsmove"
    assert kwargs["project_named"] is True
    assert kwargs["exclude"] == ["vendor"]
    assert kwargs["capture"] == ["calls"]
    assert kwargs["skip_embeddings"] is True
    assert kwargs["batch_size"] == 7

    # --output without --update-graph still refuses under --clean.
    start.sync.reset_mock()
    code, output = _invoke(tmp_path, "--clean", "-o", str(out))
    assert code == 1
    assert cs.CLI_ERR_OUTPUT_REQUIRES_UPDATE in output
    start.sync.assert_not_called()
