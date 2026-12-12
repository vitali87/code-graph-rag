"""The GitHub Sponsors pledge: a line under `--version`, and the line a
finished command ends on in a terminal."""

from __future__ import annotations

import pytest
from typer.testing import CliRunner

from codebase_rag import cli
from codebase_rag import cli_help as ch
from codebase_rag import constants as cs
from codebase_rag.config import settings

_PLEDGE = cs.CLI_MSG_SPONSOR_PLEDGE.format(url=cs.SPONSOR_URL)


@pytest.fixture
def pledging(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "QUIET", False)
    monkeypatch.setattr(settings, "SPONSOR_PLEDGE", True)


@pytest.fixture
def on_a_terminal(monkeypatch: pytest.MonkeyPatch, pledging: None) -> None:
    # CliRunner's stderr is never a terminal, so the group is told it is one.
    real = cli.sponsor_pledge
    monkeypatch.setattr(
        cli, "sponsor_pledge", lambda command, terminal: real(command, True)
    )


@pytest.mark.usefixtures("pledging")
def test_sponsor_pledge_rules_and_env_setting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert "CGR_SPONSOR_PLEDGE=false" in _PLEDGE
    assert cli.sponsor_pledge(ch.CLICommandName.STATS, terminal=True) == _PLEDGE
    assert cli.sponsor_pledge(ch.CLICommandName.STATS, terminal=False) is None
    for command in (ch.CLICommandName.HELP, ch.CLICommandName.MCP_SERVER):
        assert cli.sponsor_pledge(command, terminal=True) is None

    with monkeypatch.context() as mp:
        mp.setattr(settings, "QUIET", True)
        assert cli.sponsor_pledge(ch.CLICommandName.STATS, terminal=True) is None

    with monkeypatch.context() as mp:
        mp.setattr(settings, "SPONSOR_PLEDGE", False)
        assert cli.sponsor_pledge(ch.CLICommandName.STATS, terminal=True) is None

    monkeypatch.setenv("CGR_SPONSOR_PLEDGE", "false")
    assert type(settings)().SPONSOR_PLEDGE is False


@pytest.mark.usefixtures("on_a_terminal")
def test_sponsor_pledge_cli_output_and_version() -> None:
    runner = CliRunner()

    ok = runner.invoke(cli.app, ["language", "list-languages"])
    assert ok.exit_code == 0, ok.output
    assert cs.SPONSOR_URL in ok.stderr
    assert cs.SPONSOR_URL not in ok.stdout

    failed = runner.invoke(cli.app, ["graph-loader", "/no/such/graph.json"])
    assert failed.exit_code != 0
    assert cs.SPONSOR_URL not in failed.output

    help_res = runner.invoke(cli.app, ["help"])
    assert help_res.exit_code == 0, help_res.output
    assert cs.SPONSOR_URL not in help_res.output

    ver = runner.invoke(cli.app, ["--version"])
    assert ver.exit_code == 0, ver.output
    assert cs.CLI_MSG_SPONSOR.format(url=cs.SPONSOR_URL) in ver.stdout
