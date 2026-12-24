from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from codebase_rag.cli import app
from codebase_rag.workspaces import (
    WorkspaceError,
    add_repo,
    create_workspace,
    delete_workspace,
    list_workspaces,
    load_workspace,
    remove_repo,
    save_workspace,
)
from codebase_rag.workspaces.models import WorkspaceConfig, WorkspaceRepo

runner = CliRunner()


@pytest.fixture(autouse=True)
def _temp_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    from codebase_rag.config import settings

    monkeypatch.setattr(settings, "CGR_HOME", tmp_path / "cgr-home")
    return tmp_path / "cgr-home"


def test_workspace_storage_crud_and_windows_paths(tmp_path: Path) -> None:
    assert list_workspaces() == []
    assert WorkspaceConfig(name="x", repos=[]).project_names() == []

    # Create, load, duplicate refusal, overwrite, sorted list, delete, missing errors.
    cfg, _ = create_workspace("beta", description="first")
    assert (cfg.name, cfg.description, cfg.repos) == ("beta", "first", [])
    assert load_workspace("beta").description == "first"

    with pytest.raises(WorkspaceError):
        create_workspace("beta")
    assert (
        create_workspace("beta", description="second", overwrite=True)[0].description
        == "second"
    )

    create_workspace("alpha")
    create_workspace("gamma")
    assert list_workspaces() == ["alpha", "beta", "gamma"]

    delete_workspace("gamma")
    with pytest.raises(WorkspaceError):
        load_workspace("gamma")
    with pytest.raises(WorkspaceError):
        delete_workspace("nope")

    # Windows paths with `\x` sequences round-trip cleanly through TOML.
    for repo_path in (
        r"C:\src\x64\build",
        r"C:\Users\dev\xylophone",
        r"C:\Users\dev\repo",
    ):
        repo = WorkspaceRepo(path=repo_path, project_name="build")
        save_workspace(WorkspaceConfig(name="win", repos=[repo]))
        assert load_workspace("win").repos == [repo]

    # Add/remove repos (derived vs explicit project names, missing path, duplicate, missing remove).
    repo_a, repo_b = tmp_path / "some_repo", tmp_path / "second_repo"
    repo_a.mkdir()
    repo_b.mkdir()
    cfg_a, wr_a = add_repo("alpha", str(repo_a))
    assert wr_a.path == str(repo_a.resolve())
    assert wr_a.project_name.startswith("some_repo__")
    assert wr_a.project_named is False
    assert cfg_a.repos[0].project_name == wr_a.project_name

    _, wr_b = add_repo("alpha", str(repo_b), project_name="custom_name")
    assert wr_b.project_name == "custom_name"
    assert wr_b.project_named is True

    with pytest.raises(WorkspaceError):
        add_repo("alpha", str(tmp_path / "does_not_exist"))
    with pytest.raises(WorkspaceError):
        add_repo("alpha", str(repo_a))

    cfg_rem, _ = remove_repo("alpha", str(repo_a))
    assert [r.project_name for r in cfg_rem.repos] == ["custom_name"]
    with pytest.raises(WorkspaceError):
        remove_repo("alpha", str(repo_a))


def test_workspace_cli_commands(tmp_path: Path) -> None:
    res = runner.invoke(app, ["workspace", "list"])
    assert res.exit_code == 0
    assert "no workspaces" in res.output.lower()

    assert runner.invoke(app, ["workspace", "create", "mono"]).exit_code == 0
    assert "mono" in runner.invoke(app, ["workspace", "list"]).output
    assert "mono" in runner.invoke(app, ["workspace", "show", "mono"]).output

    repo_dir = tmp_path / "the_repo"
    repo_dir.mkdir()
    add_res = runner.invoke(app, ["workspace", "add-repo", "mono", str(repo_dir)])
    assert add_res.exit_code == 0
    assert str(repo_dir.resolve()) in add_res.output
    assert (
        str(repo_dir.resolve())
        in runner.invoke(app, ["workspace", "show", "mono"]).output
    )
    assert (
        runner.invoke(
            app, ["workspace", "remove-repo", "mono", str(repo_dir)]
        ).exit_code
        == 0
    )

    assert runner.invoke(app, ["workspace", "delete", "mono"]).exit_code == 0
    assert "no workspaces" in runner.invoke(app, ["workspace", "list"]).output.lower()


def test_start_with_workspace_scoping_and_unknown(tmp_path: Path) -> None:
    repo_a, repo_b = tmp_path / "repo_a", tmp_path / "repo_b"
    repo_a.mkdir()
    repo_b.mkdir()
    create_workspace("mono")
    _, wr_a = add_repo("mono", str(repo_a))
    add_repo("mono", str(repo_b), project_name="proj_b")

    with (
        patch("codebase_rag.cli.connect_memgraph") as mock_connect,
        patch("codebase_rag.cli._update_and_validate_models"),
        patch("codebase_rag.cli._run_graph_sync") as mock_sync,
        patch("codebase_rag.cli.main_single_query") as mock_single,
    ):
        mock_connect.return_value.__enter__ = MagicMock(return_value=MagicMock())
        mock_connect.return_value.__exit__ = MagicMock(return_value=False)
        res = runner.invoke(
            app,
            [
                "start",
                "--repo-path",
                str(repo_a),
                "--workspace",
                "mono",
                "--ask-agent",
                "hi",
            ],
        )
        assert res.exit_code == 0, res.output
        assert mock_sync.call_count == 2
        provenance = {
            c.kwargs["project_name"]: c.kwargs["project_named"]
            for c in mock_sync.call_args_list
        }
        assert provenance == {wr_a.project_name: False, "proj_b": True}
        assert mock_single.call_args.kwargs["active_projects"] == [
            wr_a.project_name,
            "proj_b",
        ]

        bad = runner.invoke(
            app,
            [
                "start",
                "--repo-path",
                str(tmp_path),
                "--workspace",
                "doesnotexist",
                "--ask-agent",
                "hi",
                "--no-sync",
            ],
        )
        assert bad.exit_code != 0
