"""Issue #2418: `cgr start --workspace NAME --update-graph` syncs workspace repos and guards home/root."""

from __future__ import annotations

from collections.abc import Generator
from pathlib import Path
from unittest.mock import MagicMock, patch

import click
import pytest
import typer
from typer.testing import CliRunner

from codebase_rag import cli_help as ch
from codebase_rag import constants as cs
from codebase_rag.cli import _run_graph_sync, app
from codebase_rag.workspaces import (
    WorkspaceRepo,
    add_repo,
    create_workspace,
)

runner = CliRunner()


@pytest.fixture(autouse=True)
def _temp_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    from codebase_rag.config import settings

    monkeypatch.setattr(settings, "CGR_HOME", tmp_path / "cgr-home")
    return tmp_path / "cgr-home"


@pytest.fixture
def sync() -> Generator[MagicMock, None, None]:
    with (
        patch("codebase_rag.cli._run_graph_sync") as run_graph_sync,
        patch("codebase_rag.cli._maybe_start_stack"),
    ):
        yield run_graph_sync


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


def _start(cwd: Path, *extra: str) -> list[str]:
    return ["start", "--repo-path", str(cwd), "--no-start-stack", *extra]


def _words(text: str) -> str:
    return " ".join(click.unstyle(text).split())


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
    shop: tuple[Path, Path, Path],
    tmp_path: Path,
) -> None:
    backend, frontend, elsewhere = shop

    # Workspace --update-graph syncs all repos and exits 0 without opening any session.
    res = runner.invoke(app, _start(elsewhere, "--workspace", "shop", "--update-graph"))
    assert res.exit_code == 0, res.output
    assert "Syncing workspace 'shop'" in res.stdout
    assert cs.CLI_MSG_GRAPH_UPDATED in res.stdout
    assert [c.kwargs["repo"] for c in sync.call_args_list] == [
        backend.resolve(),
        frontend.resolve(),
    ]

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

    # Workspace --update-graph refuses single-repository options.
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
    sync.assert_not_called()

    # Repo --update-graph without workspace syncs repo and exits 0.
    repo_res = runner.invoke(app, _start(tmp_path, "--update-graph"))
    assert repo_res.exit_code == 0
    assert cs.CLI_MSG_GRAPH_UPDATED in repo_res.stdout
    assert sync.call_args.kwargs["repo"] == tmp_path.resolve()

    # Help text documents workspace sync behavior.
    assert "--workspace" in ch.HELP_UPDATE_GRAPH
    assert "sync every repository in the workspace" in ch.HELP_UPDATE_GRAPH


def test_home_and_root_sync_protection_and_yes_flag(
    graph: MagicMock, home: Path, tmp_path: Path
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

    # --yes reaches workspace and single-repo --update-graph syncs.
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
    r_no = runner.invoke(app, _start(home, "--update-graph"))
    assert r_no.exit_code == 1
    assert "refusing to index" in click.unstyle(r_no.output)
    graph.assert_not_called()

    r_yes = runner.invoke(app, _start(home, "--update-graph", "--yes"))
    assert r_yes.exit_code == 0
    graph.return_value.run.assert_called_once()


def test_empty_workspace_and_non_update_chat_scoping(
    sync: MagicMock,
    tmp_path: Path,
) -> None:
    create_workspace("empty")
    empty_cwd = tmp_path / "empty_cwd"
    empty_cwd.mkdir()

    res = runner.invoke(
        app, _start(empty_cwd, "--workspace", "empty", "--update-graph")
    )
    out = _words(res.output)
    assert res.exit_code == 1, out
    assert "'empty' has no repositories" in out
    assert "Graph update completed" not in out
    sync.assert_not_called()

    bare = runner.invoke(app, _start(empty_cwd, "--workspace", "empty"))
    assert bare.exit_code == 1
    assert cs.CLI_ERR_START_REQUIRES_ACTION in _words(bare.output)
    sync.assert_not_called()


def test_workspace_clean_without_update_graph_is_refused(
    shop: tuple[Path, Path, Path],
) -> None:
    _, _, elsewhere = shop
    create_workspace("empty")

    with (
        patch("codebase_rag.cli._maybe_start_stack") as start_stack,
        patch("codebase_rag.cli._clean_database_only") as clean_only,
        patch("codebase_rag.cli._run_graph_sync") as run_sync,
    ):
        for workspace_name in ("shop", "empty"):
            res = runner.invoke(
                app,
                [
                    "start",
                    "--repo-path",
                    str(elsewhere),
                    "--workspace",
                    workspace_name,
                    "--clean",
                    "--yes",
                ],
            )
            assert res.exit_code == 1, res.output
            assert "--clean" in click.unstyle(res.output)
            assert "--workspace" in click.unstyle(res.output)

        start_stack.assert_not_called()
        clean_only.assert_not_called()
        run_sync.assert_not_called()
