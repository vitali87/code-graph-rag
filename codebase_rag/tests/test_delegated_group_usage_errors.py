"""Issue #2416: a usage mistake inside a delegated command group is a usage
message and exit 2, never a traceback.

`daemon`, `graph`, `workspace`, `language`, `trace` and `edits` are plain
click groups run by `_run_delegated_group` with `standalone_mode=False`, so
their usage errors propagate to typer. A typer that vendors click (the one
`uv tool install` resolves) only handles its own exception classes, so the
real click's `MissingParameter`/`NoSuchOption`/`NoSuchCommand` escaped as a
50-120 line traceback with exit 1. The boundary handles them itself now, so
the outcome does not depend on which typer is installed.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import click
import pytest
import typer
from typer.testing import CliRunner

from codebase_rag.cli import _run_delegated_group, app
from codebase_rag.graph_cli import cli as graph_cli
from codebase_rag.stack.cli import cli as daemon_cli
from codebase_rag.workspaces.cli import cli as workspace_cli

runner = CliRunner()


def _ctx(path: str, args: list[str]) -> MagicMock:
    ctx = MagicMock()
    ctx.args = args
    ctx.command_path = path
    return ctx


@click.group()
def _prompting() -> None:
    pass


@_prompting.command()
def ask() -> None:
    raise click.Abort


@_prompting.command()
def boom() -> None:
    raise RuntimeError("real failure")


@_prompting.command()
def fine() -> None:
    click.echo("done")


def test_run_delegated_group_handles_usage_abort_failure_and_success(
    capsys: pytest.CaptureFixture[str],
) -> None:
    usage_cases = [
        (
            graph_cli,
            "cgr graph",
            ["callers"],
            "Usage: cgr graph callers",
            "Missing argument 'QUALIFIED_NAME'",
        ),
        (
            workspace_cli,
            "cgr workspace",
            ["add", "myws", "."],
            "Usage: cgr workspace",
            "No such command 'add'",
        ),
        (
            workspace_cli,
            "cgr workspace",
            ["show"],
            "Usage: cgr workspace show",
            "Missing argument 'NAME'",
        ),
        (
            daemon_cli,
            "cgr daemon",
            ["up", "--bogus"],
            "Usage: cgr daemon up",
            "No such option",
        ),
    ]
    for group, path, args, usage, error in usage_cases:
        _arg_1 = _ctx(path, args)
        with pytest.raises(typer.Exit) as raised:
            _run_delegated_group(group, _arg_1)
        assert raised.value.exit_code == 2
        err = capsys.readouterr().err
        assert usage in err
        assert error in err
        assert "Traceback" not in err

    # Aborted prompt exits 1 with Aborted!.
    _arg_1 = _ctx("cgr prompting", ["ask"])
    with pytest.raises(typer.Exit) as raised:
        _run_delegated_group(_prompting, _arg_1)
    assert raised.value.exit_code == 1
    assert "Aborted!" in capsys.readouterr().err

    # Real failures propagate; valid commands succeed.
    _arg_1 = _ctx("cgr prompting", ["boom"])
    with pytest.raises(RuntimeError, match="real failure"):
        _run_delegated_group(_prompting, _arg_1)

    _run_delegated_group(_prompting, _ctx("cgr prompting", ["fine"]))
    assert capsys.readouterr().out == "done\n"


def test_cli_group_help_usage_error_and_typo_suggestion() -> None:
    for group in ("graph", "workspace", "daemon", "language"):
        result = runner.invoke(app, [group, "--help"])
        assert result.exit_code == 0, result.output
        assert "Usage:" in result.output

    usage_res = runner.invoke(app, ["graph", "callers"])
    assert usage_res.exit_code == 2
    assert "Missing argument" in click.unstyle(usage_res.output)

    # Issue #3935: StrEnum command names must be plain strings so typo suggestions stay clean.
    click_app = typer.main.get_command(app)
    assert isinstance(click_app, typer.core.TyperGroup)
    assert click_app.commands
    assert all(type(name) is str for name in click_app.commands)

    typo_res = runner.invoke(app, ["edit"])
    assert typo_res.exit_code == 2
    plain = click.unstyle(typo_res.output)
    assert "Did you mean 'edits'?" in plain
    assert "CLICommandName" not in plain
