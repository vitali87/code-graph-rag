from __future__ import annotations

import json
import re
from collections.abc import Generator
from pathlib import Path
from unittest.mock import MagicMock, call, patch

import pytest
from typer.testing import CliRunner

from codebase_rag import constants as cs
from codebase_rag.checkout_state import state_file
from codebase_rag.cli import app
from codebase_rag.services.gloss_cleanup import CYPHER_DELETE_ORPHANED_GLOSSES

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
runner = CliRunner()


def _strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text)


def _gloss_sweep(project_name: str) -> object:
    return call.execute_write(
        CYPHER_DELETE_ORPHANED_GLOSSES,
        {
            cs.KEY_PROJECT_NAME: project_name,
            cs.KEY_PROJECT_PREFIX: f"{project_name}.",
            cs.KEY_LONGER_PROJECT_PREFIXES: [],
        },
    )


@pytest.fixture
def mock_memgraph_connect() -> Generator[MagicMock, None, None]:
    with patch("codebase_rag.cli.connect_memgraph") as mock_connect:
        ing = MagicMock()
        ing.list_projects.return_value = ["platform", "other"]
        ing.list_project_roots.return_value = {
            "other": "/repos/other",
            "platform": "/repos/platform",
        }
        ing.fetch_all.return_value = [{cs.KEY_NODE_ID: 1}, {cs.KEY_NODE_ID: 2}]
        mock_connect.return_value.__enter__ = MagicMock(return_value=ing)
        mock_connect.return_value.__exit__ = MagicMock(return_value=False)
        yield mock_connect


def _ingestor(mock_connect: MagicMock) -> MagicMock:
    return mock_connect.return_value.__enter__.return_value


def test_delete_project_core_embeddings_cache_and_validation(
    mock_memgraph_connect: MagicMock, tmp_path: Path
) -> None:
    ing = _ingestor(mock_memgraph_connect)
    cache_path = state_file(tmp_path, cs.HASH_CACHE_FILENAME)
    cache_path.write_text(json.dumps({"file.py": "abc123"}))

    # Blank name fails before connecting; missing project fails without deleting or sweeping.
    with patch("codebase_rag.cli.delete_project_embeddings") as mock_emb:
        blank = runner.invoke(app, ["delete-project", "--name", "   "])
        assert blank.exit_code == 1
        assert cs.CLI_ERR_PROJECT_NAME_REQUIRED in blank.output
        mock_memgraph_connect.assert_not_called()

        ghost = runner.invoke(app, ["delete-project", "--name", "ghost"])
        assert ghost.exit_code == 1
        assert "ghost" in ghost.output
        ing.delete_project.assert_not_called()
        ing.execute_write.assert_not_called()
        mock_emb.assert_not_called()

    # Normal delete without --repo-path leaves hash cache, preserves other projects, cleans embeddings & retires runs.
    with (
        patch("codebase_rag.cli.delete_project_embeddings") as mock_emb,
        patch("codebase_rag.cli._retire_exited_runs") as retire,
    ):
        res = runner.invoke(app, ["delete-project", "--name", "platform"])
    assert res.exit_code == 0, res.output
    assert cs.CLI_MSG_PROJECT_DELETED.format(project_name="platform") in _strip_ansi(
        res.output
    )
    assert "same directory" not in _strip_ansi(res.output)
    ing.delete_project.assert_called_once_with("platform")
    ing.clean_database.assert_not_called()
    mock_emb.assert_called_once_with("platform", [1, 2], [])
    retire.assert_called_once_with(ing, "platform")
    assert cache_path.exists()

    # Nested project keeps its embeddings; --repo-path removes hash cache.
    ing.list_projects.return_value = ["platform", "platform.v2", "platform2"]
    with patch("codebase_rag.cli.delete_project_embeddings") as mock_emb:
        res_nested = runner.invoke(
            app, ["delete-project", "--name", "platform", "--repo-path", str(tmp_path)]
        )
    assert res_nested.exit_code == 0
    mock_emb.assert_called_once_with("platform", [1, 2], ["platform.v2"])
    assert not cache_path.exists()


@pytest.mark.parametrize("deleted", [True, False])
def test_delete_project_says_when_vectors_are_left(
    mock_memgraph_connect: MagicMock, deleted: bool
) -> None:
    with patch("codebase_rag.cli.delete_project_embeddings", return_value=deleted):
        res = runner.invoke(app, ["delete-project", "--name", "platform"])

    assert res.exit_code == 0, res.output
    _ingestor(mock_memgraph_connect).delete_project.assert_called_once_with("platform")
    output = " ".join(_strip_ansi(res.output).split())
    assert ("Vectors of 'platform' could not be deleted" in output) is not deleted


def test_delete_project_gloss_sweep_ordering_and_failure_modes(
    mock_memgraph_connect: MagicMock,
) -> None:
    ing = _ingestor(mock_memgraph_connect)
    sweep = _gloss_sweep("platform")

    # Successful delete sweeps glosses strictly after delete_project with no warning.
    with patch("codebase_rag.cli.delete_project_embeddings"):
        ok = runner.invoke(app, ["delete-project", "--name", "platform"])
    assert ok.exit_code == 0
    assert ing.mock_calls.count(sweep) == 1
    assert ing.mock_calls.index(call.delete_project("platform")) < ing.mock_calls.index(
        sweep
    )
    assert cs.CLI_WARN_GLOSSES_NOT_PRUNED.format(
        project_name="platform"
    ) not in " ".join(_strip_ansi(ok.output).split())

    # Failed gloss sweep warns but keeps the completed delete successful.
    ing.reset_mock()
    ing.execute_write.side_effect = RuntimeError("connection reset")
    with patch("codebase_rag.cli.delete_project_embeddings"):
        warn = runner.invoke(app, ["delete-project", "--name", "platform"])
    out_w = " ".join(_strip_ansi(warn.output).split())
    assert warn.exit_code == 0
    assert cs.CLI_WARN_GLOSSES_NOT_PRUNED.format(project_name="platform") in out_w
    assert "Project 'platform' deleted successfully." in out_w

    # Delete failing AFTER project vanished still sweeps; failing while project remains sweeps nothing.
    ing.reset_mock()
    ing.execute_write.side_effect = None
    ing.list_projects.side_effect = [["platform", "other"], ["other"]]
    ing.delete_project.side_effect = RuntimeError("prune failed")
    with patch("codebase_rag.cli.delete_project_embeddings"):
        gone_fail = runner.invoke(app, ["delete-project", "--name", "platform"])
    assert gone_fail.exit_code == 1
    assert ing.mock_calls.count(sweep) == 1

    ing.reset_mock()
    ing.list_projects.side_effect = None
    ing.list_projects.return_value = ["platform", "other"]
    ing.delete_project.side_effect = RuntimeError("connection reset")
    with patch("codebase_rag.cli.delete_project_embeddings"):
        still_fail = runner.invoke(app, ["delete-project", "--name", "platform"])
    assert still_fail.exit_code == 1
    assert sweep not in ing.mock_calls


def test_delete_project_shared_root_warning(mock_memgraph_connect: MagicMock) -> None:
    ing = _ingestor(mock_memgraph_connect)
    ing.list_project_roots.return_value = {
        "other": "/repos/other",
        "platform": "/repos/shop",
        "shop": "/repos/shop/",
        "shop-old": "/repos/shop",
    }
    with patch("codebase_rag.cli.delete_project_embeddings"):
        res = runner.invoke(app, ["delete-project", "--name", "platform"])
    assert res.exit_code == 0
    expected = cs.CLI_WARN_DELETE_PROJECT_SHARED_ROOT.format(
        projects="shop, shop-old", project_name="platform", root_path="/repos/shop"
    )
    assert expected in " ".join(_strip_ansi(res.output).split())

    # Projects without a recorded root do not count as sharing a directory.
    ing.list_project_roots.return_value = {"legacy": None, "platform": None}
    with patch("codebase_rag.cli.delete_project_embeddings"):
        res_none = runner.invoke(app, ["delete-project", "--name", "platform"])
    assert res_none.exit_code == 0
    assert "same directory" not in _strip_ansi(res_none.output)
