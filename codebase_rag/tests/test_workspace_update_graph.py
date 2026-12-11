"""Issue #2418: `cgr start --workspace NAME --update-graph` syncs workspace repos and guards home/root."""

from __future__ import annotations

import inspect
import json
from collections.abc import Generator
from pathlib import Path
from unittest.mock import MagicMock, patch

import click
import pytest
import typer
from typer.testing import CliRunner

from codebase_rag import cli_help as ch
from codebase_rag import constants as cs
from codebase_rag.cli import _launch_session, _run_graph_sync, app
from codebase_rag.cli_runtime import app_context
from codebase_rag.workspaces import (
    WorkspaceRepo,
    add_repo,
    create_workspace,
    load_workspace,
)

runner = CliRunner()
_ANSWER = "main calls run"
_NOT_A_GIT_REPO = "--repo-path is not a Git repository"


@pytest.fixture(autouse=True)
def _temp_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    from codebase_rag.config import settings

    monkeypatch.setattr(settings, "CGR_HOME", tmp_path / "cgr-home")
    return tmp_path / "cgr-home"


@pytest.fixture
def sync() -> Generator[MagicMock, None, None]:
    with (
        patch("codebase_rag.cli._run_graph_sync") as run_graph_sync,
        patch("codebase_rag.cli._update_and_validate_models"),
        patch("codebase_rag.cli._maybe_start_stack"),
    ):
        yield run_graph_sync


@pytest.fixture
def session() -> Generator[MagicMock, None, None]:
    with (
        patch("codebase_rag.cli._launch_session") as launch,
        patch("codebase_rag.cli._update_and_validate_models"),
        patch("codebase_rag.cli._maybe_start_stack"),
    ):
        yield launch


@pytest.fixture
def shop(tmp_path: Path) -> tuple[Path, Path, Path]:
    backend, frontend, elsewhere = (
        tmp_path / "src" / "backend",
        tmp_path / "src" / "frontend",
        tmp_path / "home",
    )
    for path in (backend, frontend, elsewhere):
        path.mkdir(parents=True)
    create_workspace("shop")
    add_repo("shop", str(backend))
    add_repo("shop", str(frontend))
    return backend, frontend, elsewhere


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    user_home = tmp_path / "me"
    user_home.mkdir()
    monkeypatch.setenv("HOME", str(user_home))
    monkeypatch.setenv("USERPROFILE", str(user_home))
    return user_home


@pytest.fixture
def graph() -> Generator[MagicMock, None, None]:
    with (
        patch("codebase_rag.cli.connect_memgraph") as connect,
        patch("codebase_rag.graph_updater.GraphUpdater") as updater,
    ):
        connect.return_value.__enter__ = MagicMock(return_value=MagicMock())
        connect.return_value.__exit__ = MagicMock(return_value=False)
        yield updater


@pytest.fixture
def ask(sync: MagicMock) -> Generator[MagicMock, None, None]:
    def sync_done(**kwargs: object) -> None:
        app_context.console.print(
            cs.CLI_MSG_SYNC_DONE.format(project=kwargs["project_name"], elapsed=0.0)
        )

    def answer(
        repo_path: str,
        batch_size: int,
        question: str,
        active_projects: list[str] | None = None,
        output_format: cs.QueryFormat = cs.QueryFormat.TABLE,
    ) -> None:
        if output_format == cs.QueryFormat.JSON:
            print(json.dumps({"query": question, "response": _ANSWER}))
        else:
            print(_ANSWER)

    sync.side_effect = sync_done
    with patch("codebase_rag.cli.main_single_query", side_effect=answer) as query:
        yield query


def _start(cwd: Path, *extra: str) -> list[str]:
    return ["start", "--repo-path", str(cwd), "--no-start-stack", *extra]


def _words(text: str) -> str:
    return " ".join(click.unstyle(text).split())


def _launched_with(session: MagicMock) -> dict[str, object]:
    call = session.call_args
    return inspect.signature(_launch_session).bind(*call.args, **call.kwargs).arguments


def _sync_repo(repo: Path, *, assume_yes: bool = False) -> None:
    _run_graph_sync(
        repo=repo,
        project_name="p",
        project_named=False,
        batch_size=1,
        exclude=None,
        interactive_setup=False,
        assume_yes=assume_yes,
    )


def test_workspace_and_repo_update_graph_routing_and_option_guards(
    sync: MagicMock,
    session: MagicMock,
    shop: tuple[Path, Path, Path],
    tmp_path: Path,
) -> None:
    backend, frontend, elsewhere = shop

    # Workspace --update-graph syncs its repos and opens scoped assistant with no deferred sync.
    res = runner.invoke(app, _start(elsewhere, "--workspace", "shop", "--update-graph"))
    assert res.exit_code == 0, res.output
    assert [c.kwargs["repo"] for c in sync.call_args_list] == [
        backend.resolve(),
        frontend.resolve(),
    ]
    launched = _launched_with(session)
    assert launched["active_projects"] == [
        c.kwargs["project_name"] for c in sync.call_args_list
    ]
    assert launched["sync_task"] is None

    # Unknown workspace and legacy dotted project name refuse without syncing.
    sync.reset_mock()
    assert (
        runner.invoke(
            app, _start(elsewhere, "--workspace", "nope", "--update-graph")
        ).exit_code
        == 1
    )
    web = tmp_path / "web"
    web.mkdir()
    create_workspace(
        "legacy", repos=[WorkspaceRepo(path=str(web), project_name="acme.web")]
    )
    bad_name = runner.invoke(
        app, _start(tmp_path, "--workspace", "legacy", "--update-graph")
    )
    assert bad_name.exit_code == 1
    assert "acme_web" in click.unstyle(bad_name.output)
    sync.assert_not_called()

    # Workspace --update-graph refuses unsupported options and --no-sync.
    for opt, extra in [
        ("--clean", ["--clean", "--yes"]),
        ("--output", ["-o", "graph.json"]),
        ("--interactive-setup", ["--interactive-setup"]),
    ]:
        r = runner.invoke(
            app, _start(elsewhere, "--workspace", "shop", "--update-graph", *extra)
        )
        assert r.exit_code == 1
        assert opt in click.unstyle(r.output)
    no_sync = runner.invoke(
        app, _start(elsewhere, "--workspace", "shop", "--update-graph", "--no-sync")
    )
    out = _words(no_sync.output)
    assert no_sync.exit_code == 1
    assert "--no-sync cannot be combined with --workspace --update-graph" in out
    assert "exits without starting the assistant" not in out
    sync.assert_not_called()

    # Workspace --update-graph forwards assistant options (-a, json, --projects).
    for extra, expected in [
        (["-a", "where is main?"], {"ask_agent": "where is main?"}),
        (
            ["-a", "where is main?", "--output-format", "json"],
            {"ask_agent": "where is main?", "output_format": cs.QueryFormat.JSON},
        ),
        (["--projects", "alpha,beta"], {"active_projects": ["alpha", "beta"]}),
    ]:
        sync.reset_mock()
        r = runner.invoke(
            app, _start(elsewhere, "--workspace", "shop", "--update-graph", *extra)
        )
        assert r.exit_code == 0, r.output
        launched = _launched_with(session)
        assert {k: launched[k] for k in expected} == expected
        if callable(launched["sync_task"]):
            launched["sync_task"]()
        assert sync.call_count == 2

    # Repo --update-graph without workspace syncs repo, stops without session, and refuses dropped flags.
    sync.reset_mock()
    session.reset_mock()
    repo_res = runner.invoke(app, _start(tmp_path, "--update-graph"))
    assert repo_res.exit_code == 0
    assert cs.CLI_MSG_GRAPH_UPDATED in repo_res.stdout
    assert sync.call_args.kwargs["repo"] == tmp_path.resolve()
    session.assert_not_called()

    sync.reset_mock()
    for extra, option in [
        (["-a", "where is main?"], "--ask-agent"),
        (["--output-format", "json"], "--output-format json"),
        (["--projects", "alpha,beta"], "--projects"),
        (["--no-sync"], "--no-sync"),
    ]:
        r = runner.invoke(app, _start(tmp_path, "--update-graph", *extra))
        assert r.exit_code == 1
        assert f"{option} cannot be combined with --update-graph" in _words(r.output)
    sync.assert_not_called()
    session.assert_not_called()

    # Help text documents workspace vs repo flag rules accurately.
    repository, _, workspace = ch.HELP_UPDATE_GRAPH.partition("With --workspace")
    for option in ("--ask-agent", "--output-format", "--projects", "--no-sync"):
        assert option in workspace
    for option in ("--ask-agent", "--projects"):
        assert option in repository


def test_home_and_root_sync_protection_and_yes_flag(
    graph: MagicMock, session: MagicMock, home: Path, tmp_path: Path
) -> None:
    for target in (home, Path(home.anchor)):
        with pytest.raises(typer.Exit):
            _sync_repo(target)
    graph.assert_not_called()

    _sync_repo(home, assume_yes=True)
    assert graph.return_value.run.call_count == 1

    inside = home / "src" / "api"
    inside.mkdir(parents=True)
    _sync_repo(inside)
    assert graph.return_value.run.call_count == 2

    # --yes reaches workspace syncs and pre-chat sync_task.
    create_workspace("dotfiles")
    add_repo("dotfiles", str(home))
    graph.reset_mock()
    refused = runner.invoke(
        app, _start(tmp_path, "--workspace", "dotfiles", "--update-graph")
    )
    assert refused.exit_code == 1
    assert "refusing to index" in click.unstyle(refused.output)
    graph.assert_not_called()

    allowed = runner.invoke(
        app, _start(tmp_path, "--workspace", "dotfiles", "--update-graph", "--yes")
    )
    assert allowed.exit_code == 0
    graph.return_value.run.assert_called_once()

    graph.reset_mock()
    r_no = runner.invoke(app, _start(home))
    assert r_no.exit_code == 0
    task_no = _launched_with(session)["sync_task"]
    assert callable(task_no)
    with pytest.raises(typer.Exit):
        task_no()
    graph.assert_not_called()

    r_yes = runner.invoke(app, _start(home, "--yes"))
    assert r_yes.exit_code == 0
    task_yes = _launched_with(session)["sync_task"]
    assert callable(task_yes)
    task_yes()
    graph.return_value.run.assert_called_once()


def test_ask_agent_stdout_isolation_and_console_restoration(
    sync: MagicMock,
    ask: MagicMock,
    shop: tuple[Path, Path, Path],
) -> None:
    _, _, elsewhere = shop
    orig_console = app_context.console

    # Outside git + JSON answer: warning goes to stderr, stdout is pure JSON.
    res_outside = runner.invoke(
        app,
        _start(
            elsewhere,
            "--workspace",
            "shop",
            "--update-graph",
            "-a",
            "where is main?",
            "--output-format",
            "json",
        ),
    )
    assert res_outside.exit_code == 0, res_outside.output
    assert json.loads(res_outside.stdout) == {
        "query": "where is main?",
        "response": _ANSWER,
    }
    assert _NOT_A_GIT_REPO in _words(res_outside.stderr)
    assert app_context.console is orig_console

    # Inside git + console table output during query: table goes to stderr, stdout stays JSON.
    (elsewhere / ".git").mkdir()
    base_answer = ask.side_effect

    def answer_with_table(*args: object, **kwargs: object) -> None:
        app_context.console.print("| name | path |")
        base_answer(*args, **kwargs)

    ask.side_effect = answer_with_table
    res_table = runner.invoke(
        app,
        _start(
            elsewhere,
            "--workspace",
            "shop",
            "--update-graph",
            "-a",
            "where is main?",
            "--output-format",
            "json",
        ),
    )
    assert res_table.exit_code == 0
    assert json.loads(res_table.stdout) == {
        "query": "where is main?",
        "response": _ANSWER,
    }
    assert "| name | path |" in res_table.stderr

    # Text answer keeps stdout clean and progress on stderr.
    ask.side_effect = base_answer
    res_text = runner.invoke(
        app,
        _start(
            elsewhere, "--workspace", "shop", "--update-graph", "-a", "where is main?"
        ),
    )
    assert res_text.exit_code == 0
    assert res_text.stdout == f"{_ANSWER}\n"
    assert "Syncing workspace 'shop'" in res_text.stderr

    # Without -a: interactive update-graph prints progress on stdout, chat warns outside git on stdout.
    with patch("codebase_rag.cli._launch_session") as launch:
        res_interactive = runner.invoke(
            app, _start(elsewhere, "--workspace", "shop", "--update-graph")
        )
        assert res_interactive.exit_code == 0
        assert "Syncing workspace 'shop'" in res_interactive.stdout
        assert cs.CLI_MSG_GRAPH_UPDATED in res_interactive.stdout
        assert _launched_with(launch)["sync_task"] is None

        (elsewhere / ".git").rmdir()
        res_chat = runner.invoke(app, _start(elsewhere, "--workspace", "shop"))
        assert res_chat.exit_code == 0
        assert _NOT_A_GIT_REPO in _words(res_chat.stdout)


def test_empty_workspace_and_non_update_chat_scoping(
    sync: MagicMock,
    session: MagicMock,
    shop: tuple[Path, Path, Path],
    tmp_path: Path,
) -> None:
    create_workspace("empty")
    empty_cwd = tmp_path / "empty_cwd"
    empty_cwd.mkdir()

    for extra in [
        ["--update-graph"],
        ["--update-graph", "-a", "where is main?"],
        ["--update-graph", "--projects", "alpha"],
        [],
        ["--no-sync"],
        ["-a", "where is main?"],
    ]:
        res = runner.invoke(app, _start(empty_cwd, "--workspace", "empty", *extra))
        out = _words(res.output)
        assert res.exit_code == 1, out
        assert "'empty' has no repositories" in out
        assert "Graph update completed" not in out
    session.assert_not_called()
    sync.assert_not_called()

    # Empty workspace with explicit --projects (without --update-graph) opens chat on them.
    res = runner.invoke(
        app, _start(empty_cwd, "--workspace", "empty", "--projects", "alpha,beta")
    )
    assert res.exit_code == 0
    assert _launched_with(session)["active_projects"] == ["alpha", "beta"]

    # Non-update workspace chat defers sync to sync_task; non-workspace chat scopes to --project-name.
    backend, frontend, elsewhere = shop
    res_ws = runner.invoke(app, _start(elsewhere, "--workspace", "shop"))
    assert res_ws.exit_code == 0
    sync.assert_not_called()
    launched = _launched_with(session)
    assert launched["active_projects"] == load_workspace("shop").project_names()
    assert callable(launched["sync_task"])
    launched["sync_task"]()
    assert [c.kwargs["repo"] for c in sync.call_args_list] == [
        backend.resolve(),
        frontend.resolve(),
    ]

    sync.reset_mock()
    res_solo = runner.invoke(app, _start(tmp_path, "--project-name", "solo"))
    assert res_solo.exit_code == 0
    launched_solo = _launched_with(session)
    assert launched_solo["active_projects"] == ["solo"]
    assert callable(launched_solo["sync_task"])
    launched_solo["sync_task"]()
    assert sync.call_args.kwargs["repo"] == tmp_path.resolve()


def test_assistant_scope_fail_closed() -> None:
    from codebase_rag import main as main_mod

    def _scope_check(active_projects: list[str] | None) -> None:
        with patch.object(
            main_mod, "_validate_provider_config", side_effect=RuntimeError("past")
        ):
            main_mod._initialize_services_and_agent(
                "/repo", MagicMock(), active_projects=active_projects
            )

    with pytest.raises(ValueError, match="no project"):
        _scope_check([])
    for valid in (None, ["alpha"], ["alpha", "beta"]):
        with pytest.raises(RuntimeError, match="past"):
            _scope_check(valid)
