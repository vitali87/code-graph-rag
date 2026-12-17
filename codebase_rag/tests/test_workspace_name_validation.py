from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from codebase_rag.cli import app
from codebase_rag.mcp.server import get_workspace
from codebase_rag.workspaces import (
    WorkspaceConfig,
    WorkspaceError,
    add_repo,
    create_workspace,
    delete_workspace,
    list_workspaces,
    load_workspace,
    remove_repo,
    workspaces_dir,
)
from codebase_rag.workspaces.constants import WORKSPACE_NAME_MAX_LENGTH

runner = CliRunner()

TARGET_BODY = '[project]\nname = "proj"\n'
INVALID_NAME = "Invalid workspace name"
MAX_LEN_NAME = "A" * WORKSPACE_NAME_MAX_LENGTH
TOO_LONG_NAME = "A" * (WORKSPACE_NAME_MAX_LENGTH + 1)

BAD_NAMES = [
    "",
    ".",
    "..",
    "../x",
    "a/b",
    "/abs/path",
    "a\\b",
    ".hidden",
    "name\n",
    "with space",
]
GOOD_NAMES = ["alpha", "my-ws", "my_ws", "ws.v2", "A1", "2024"]


@pytest.fixture(autouse=True)
def _temp_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    from codebase_rag.config import settings

    monkeypatch.setattr(settings, "CGR_HOME", tmp_path / "cgr-home")
    return tmp_path / "cgr-home"


@pytest.fixture
def outside_file(tmp_path: Path) -> Path:
    # The workspaces directory must exist for the kernel to resolve `..`
    # through it, exactly as it does once any workspace has been created.
    workspaces_dir().mkdir(parents=True)
    target = tmp_path / "proj" / "pyproject.toml"
    target.parent.mkdir()
    target.write_text(TARGET_BODY)
    return target


# From <tmp>/cgr-home/workspaces, two levels up is <tmp>.
TRAVERSING_NAME = "../../proj/pyproject"


def test_traversal_is_refused_across_api_cli_and_mcp(outside_file: Path) -> None:
    for fn in (
        lambda: delete_workspace(TRAVERSING_NAME),
        lambda: create_workspace(TRAVERSING_NAME, overwrite=True),
        lambda: load_workspace(TRAVERSING_NAME),
    ):
        with pytest.raises(WorkspaceError, match=INVALID_NAME):
            fn()
    assert outside_file.read_text() == TARGET_BODY

    for args in (
        ["workspace", "delete", TRAVERSING_NAME],
        ["workspace", "create", "--force", TRAVERSING_NAME],
    ):
        result = runner.invoke(app, args)
        assert result.exit_code == 1
        assert INVALID_NAME in result.output
        assert outside_file.read_text() == TARGET_BODY

    with pytest.raises(ValueError, match=INVALID_NAME):
        get_workspace(TRAVERSING_NAME)


def test_bad_names_are_refused_and_write_nothing(_temp_home: Path) -> None:
    for name in BAD_NAMES:
        with pytest.raises(WorkspaceError, match=INVALID_NAME):
            create_workspace(name)
        with pytest.raises(WorkspaceError, match=INVALID_NAME):
            delete_workspace(name)
    written = list(_temp_home.rglob("*")) if _temp_home.exists() else []
    assert [p for p in written if p.is_file()] == []

    for name in ("a/b", ""):
        result = runner.invoke(app, ["workspace", "create", name])
        assert result.exit_code == 1, result.output
    assert list_workspaces() == []


def test_hand_edited_traversing_name_in_toml_is_refused(
    tmp_path: Path, outside_file: Path
) -> None:
    (workspaces_dir() / "good.toml").write_text(
        f'[workspace]\nname = "{TRAVERSING_NAME}"\nrepos = []\n'
    )
    repo = tmp_path / "repo"
    repo.mkdir()
    with pytest.raises(WorkspaceError):
        load_workspace("good")
    with pytest.raises(WorkspaceError):
        add_repo("good", str(repo))
    assert outside_file.read_text() == TARGET_BODY


def test_ordinary_names_round_trip_and_cli_dotted_name() -> None:
    for name in GOOD_NAMES:
        _, path = create_workspace(name, description="d")
        assert path == workspaces_dir() / f"{name}.toml"
        assert load_workspace(name).name == name
        assert list_workspaces() == [name]
        delete_workspace(name)
        assert list_workspaces() == []

    with pytest.raises(WorkspaceError, match="not found"):
        delete_workspace("absent")

    res = runner.invoke(app, ["workspace", "create", "team.backend"])
    assert res.exit_code == 0, res.output
    res = runner.invoke(app, ["workspace", "delete", "team.backend"])
    assert res.exit_code == 0
    assert "Deleted workspace 'team.backend'" in res.output


class TestOverlongNameIsRefused:
    def test_name_at_max_length_round_trips(self) -> None:
        _, path = create_workspace(MAX_LEN_NAME)
        assert path == workspaces_dir() / f"{MAX_LEN_NAME}.toml"
        assert load_workspace(MAX_LEN_NAME).name == MAX_LEN_NAME
        assert list_workspaces() == [MAX_LEN_NAME]
        delete_workspace(MAX_LEN_NAME)
        assert list_workspaces() == []

    def test_storage_and_mcp_refuse_overlong_name(
        self, tmp_path: Path, _temp_home: Path
    ) -> None:
        repo = tmp_path / "repo"
        repo.mkdir()
        # Creating a valid workspace first creates workspaces/, matching the
        # state where Path.exists() would otherwise hit ENAMETOOLONG.
        create_workspace("demo")

        for call in (
            lambda: create_workspace(TOO_LONG_NAME),
            lambda: load_workspace(TOO_LONG_NAME),
            lambda: delete_workspace(TOO_LONG_NAME),
            lambda: add_repo(TOO_LONG_NAME, str(repo)),
            lambda: remove_repo(TOO_LONG_NAME, str(repo)),
        ):
            with pytest.raises(WorkspaceError, match="too long"):
                call()

        with pytest.raises(ValueError, match="too long"):
            get_workspace(TOO_LONG_NAME)

        assert list_workspaces() == ["demo"]

    @pytest.mark.parametrize(
        "build_args",
        [
            lambda _repo: ["workspace", "create", TOO_LONG_NAME],
            lambda _repo: ["workspace", "show", TOO_LONG_NAME],
            lambda repo: ["workspace", "add-repo", TOO_LONG_NAME, str(repo)],
            lambda repo: ["workspace", "remove-repo", TOO_LONG_NAME, str(repo)],
            lambda _repo: ["workspace", "delete", TOO_LONG_NAME],
            lambda repo: [
                "start",
                "--workspace",
                TOO_LONG_NAME,
                "--repo-path",
                str(repo),
                "--ask-agent",
                "hi",
                "--no-sync",
            ],
        ],
        ids=["create", "show", "add-repo", "remove-repo", "delete", "start"],
    )
    def test_cli_commands_exit_1_with_one_line_error(
        self, tmp_path: Path, build_args: Callable[[Path], list[str]]
    ) -> None:
        repo = tmp_path / "repo"
        repo.mkdir()
        (repo / ".git").mkdir()
        create_workspace("demo")

        result = runner.invoke(app, build_args(repo))

        assert result.exit_code == 1, result.output
        assert INVALID_NAME in result.output
        assert "too long" in result.output
        assert "OSError" not in result.output
        assert "Traceback" not in result.output
        assert len(result.output.strip().splitlines()) == 1

    def test_create_refuses_overlong_name_when_workspaces_dir_missing(
        self, _temp_home: Path
    ) -> None:
        result = runner.invoke(app, ["workspace", "create", TOO_LONG_NAME])
        assert result.exit_code == 1, result.output
        assert "too long" in result.output
        assert not _temp_home.exists()

    def test_model_and_hand_edited_file_refuse_overlong_name(
        self, tmp_path: Path
    ) -> None:
        with pytest.raises(ValidationError):
            WorkspaceConfig(name=TOO_LONG_NAME)

        workspaces_dir().mkdir(parents=True)
        (workspaces_dir() / "good.toml").write_text(
            f'[workspace]\nname = "{TOO_LONG_NAME}"\nrepos = []\n'
        )
        repo = tmp_path / "repo"
        repo.mkdir()

        with pytest.raises(WorkspaceError):
            load_workspace("good")
        with pytest.raises(WorkspaceError):
            add_repo("good", str(repo))
