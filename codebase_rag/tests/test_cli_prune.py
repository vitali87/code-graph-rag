"""Regression tests for `cgr prune` (issue #2479)."""

from __future__ import annotations

import sys
from collections.abc import Callable, Generator
from pathlib import Path
from unittest.mock import ANY, MagicMock, patch

import pytest
from typer.testing import CliRunner

from codebase_rag import constants as cs
from codebase_rag import cypher_queries as cq
from codebase_rag.cli import app
from codebase_rag.config import settings
from codebase_rag.sync_guard import StrandedRun, WritingRuns
from codebase_rag.types_defs import PropertyParams, ResultRow

runner = CliRunner()
_EXITED = StrandedRun("mcp-dead", "this-host", 4242)


@pytest.fixture
def roots(tmp_path: Path) -> dict[str, str]:
    live = tmp_path / "live"
    live.mkdir()
    return {
        "live__11111111": str(live),
        "dead__22222222": str(tmp_path / "gone"),
    }


@pytest.fixture(autouse=True)
def _isolated_cgr_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "cgr-home"
    monkeypatch.setattr(settings, "CGR_HOME", home)
    return home


def _fake_fetch_all(
    residual: int | None,
) -> Callable[[str, PropertyParams | None], list[ResultRow]]:
    def fetch_all(query: str, params: PropertyParams | None = None) -> list[ResultRow]:
        if query == cs.CYPHER_QUERY_PROJECT_NODE_IDS:
            return [{cs.KEY_NODE_ID: 1}]
        if query == cq.CYPHER_COUNT_PROJECT_NODES:
            assert params is not None
            assert set(params) == {cs.KEY_PROJECT_NAME, cs.KEY_PROJECT_PREFIX}
            name = params[cs.KEY_PROJECT_NAME]
            assert isinstance(name, str)
            assert params[cs.KEY_PROJECT_PREFIX] == f"{name}{cs.SEPARATOR_DOT}"
            return [] if residual is None else [{cs.KEY_RESIDUAL_NODES: residual}]
        return []

    return fetch_all


def _make_ingestor(
    roots: dict[str, str | None], *, residual: int | None = 0
) -> MagicMock:
    ingestor = MagicMock()
    ingestor.list_project_roots.side_effect = lambda *a, **k: dict(roots)
    ingestor.delete_project.return_value = True
    ingestor.list_projects.side_effect = lambda: ["live__11111111"]
    ingestor.fetch_all.side_effect = _fake_fetch_all(residual)
    return ingestor


@pytest.fixture
def mock_memgraph_connect(
    roots: dict[str, str],
) -> Generator[MagicMock, None, None]:
    with patch("codebase_rag.cli.connect_memgraph") as mock_connect:
        mock_ingestor = _make_ingestor(dict(roots))
        mock_connect.return_value.__enter__ = MagicMock(return_value=mock_ingestor)
        mock_connect.return_value.__exit__ = MagicMock(return_value=False)
        yield mock_connect


def _ingestor(mock_connect: MagicMock) -> MagicMock:
    return mock_connect.return_value.__enter__.return_value


def test_candidate_selection_and_safety_exemptions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mock_memgraph_connect: MagicMock,
    roots: dict[str, str],
) -> None:
    ingestor = _ingestor(mock_memgraph_connect)

    # Dry-run lists dead root without deleting; markup chars rendered verbatim.
    res = runner.invoke(app, ["prune", "--dry-run"])
    assert res.exit_code == 0
    assert "dead__22222222" in res.output
    assert "would be pruned" in res.output
    ingestor.delete_project.assert_not_called()

    gone_markup = str(tmp_path / "[slug]")
    ingestor.list_project_roots.side_effect = lambda *a, **k: {
        "web__55555555": gone_markup
    }
    res = runner.invoke(app, ["prune", "--dry-run"])
    assert res.exit_code == 0
    assert gone_markup in " ".join(res.output.split())

    # Symlink loop is treated as undeterminable (live), not a candidate.
    if sys.platform != "win32":
        loop = tmp_path / "loop"
        loop.symlink_to(loop)
        ingestor.list_project_roots.side_effect = lambda *a, **k: {
            **roots,
            "loop__66666666": str(loop),
        }
        res = runner.invoke(app, ["prune", "--dry-run"])
        assert res.exit_code == 0
        assert "dead__22222222" in res.output
        assert "loop__66666666" not in res.output

    # No candidates when only live roots exist.
    ingestor.list_project_roots.side_effect = lambda *a, **k: {
        "live__11111111": roots["live__11111111"]
    }
    res = runner.invoke(app, ["prune", "--yes"])
    assert res.exit_code == 0
    assert "nothing to prune" in res.output

    # Unreadable root and undeterminable cwd prune nothing.
    ingestor.list_project_roots.side_effect = lambda *a, **k: dict(roots)
    with patch(
        "codebase_rag.utils.path_utils.os.stat",
        side_effect=PermissionError("stat blocked"),
    ):
        res = runner.invoke(app, ["prune", "--yes"])
    assert res.exit_code == 0
    assert "nothing to prune" in res.output

    with patch("codebase_rag.cli.Path.cwd", side_effect=FileNotFoundError("cwd gone")):
        res = runner.invoke(app, ["prune", "--yes"])
    assert res.exit_code == 0
    assert "nothing to prune" in res.output

    # Current checkout is never a candidate.
    monkeypatch.chdir(tmp_path)
    ingestor.list_project_roots.side_effect = lambda *a, **k: {
        "here__33333333": str(tmp_path)
    }
    res = runner.invoke(app, ["prune", "--yes"])
    assert res.exit_code == 0
    assert "nothing to prune" in res.output
    ingestor.delete_project.assert_not_called()

    # Legacy project with None root is exempted while dead root is pruned.
    ingestor.list_project_roots.side_effect = lambda *a, **k: {
        "legacy__44444444": None,
        **roots,
    }
    res = runner.invoke(app, ["prune", "--yes"])
    assert res.exit_code == 0
    ingestor.delete_project.assert_called_once_with(
        "dead__22222222", expected_root=roots["dead__22222222"], own_run_id=ANY
    )


def test_deletion_vectors_and_root_races(
    tmp_path: Path, mock_memgraph_connect: MagicMock, roots: dict[str, str]
) -> None:
    ingestor = _ingestor(mock_memgraph_connect)

    # Normal prune removes dead project and deletes embeddings.
    with patch("codebase_rag.cli.delete_project_embeddings") as mock_emb:
        res = runner.invoke(app, ["prune", "--yes"])
    assert res.exit_code == 0
    assert "Pruned project 'dead__22222222'" in res.output
    mock_emb.assert_called_once_with("dead__22222222", [1], [])

    # Nested project keeps its vectors.
    nested = tmp_path / "v2"
    nested.mkdir()
    ingestor.list_project_roots.side_effect = lambda *a, **k: {
        **roots,
        "dead__22222222.v2": str(nested),
    }
    with patch("codebase_rag.cli.delete_project_embeddings") as mock_emb:
        res = runner.invoke(app, ["prune", "--yes"])
    assert res.exit_code == 0
    mock_emb.assert_called_once_with("dead__22222222", [1], ["dead__22222222.v2"])

    # Embedding deletion failure warns but still counts prune.
    ingestor.list_project_roots.side_effect = lambda *a, **k: dict(roots)
    with patch("codebase_rag.cli.delete_project_embeddings", return_value=False):
        res = runner.invoke(app, ["prune", "--yes"])
    assert res.exit_code == 0
    assert "remain in the vector store" in res.output
    assert "Pruned project 'dead__22222222'" in res.output

    # Recreated root is skipped at loop-top re-check.
    ingestor.delete_project.reset_mock()
    with patch(
        "codebase_rag.cli.root_proven_missing", side_effect=[False, True, False]
    ):
        res = runner.invoke(app, ["prune", "--yes"])
    assert res.exit_code == 0
    assert "no longer a prune candidate" in res.output
    ingestor.delete_project.assert_not_called()

    # Repointed root (conditional delete returns False) is skipped.
    ingestor.delete_project.return_value = False
    res = runner.invoke(app, ["prune", "--yes"])
    assert res.exit_code == 0
    assert "changed while it was being pruned" in " ".join(res.output.split())
    assert "Pruned" not in res.output


def test_run_coordination_and_marker_lifecycle(
    mock_memgraph_connect: MagicMock,
) -> None:
    ingestor = _ingestor(mock_memgraph_connect)

    # Live writing run skipped without takeover or delete.
    with (
        patch(
            "codebase_rag.cli._writing_runs",
            return_value=WritingRuns(live=True, exited=[_EXITED]),
        ),
        patch("codebase_rag.cli._take_over_runs") as take_over,
    ):
        res = runner.invoke(app, ["prune", "--yes"])
    assert res.exit_code == 0
    assert "may still be writing" in " ".join(res.output.split())
    ingestor.delete_project.assert_not_called()
    take_over.assert_not_called()

    # Exited runs taken over with PRUNE_RUN_ID_PREFIX matching own_run_id; verified purge clears own marker.
    with (
        patch(
            "codebase_rag.cli._writing_runs",
            side_effect=[
                WritingRuns(live=False, exited=[_EXITED]),
                WritingRuns(live=False, exited=[]),
            ],
        ),
        patch("codebase_rag.cli._take_over_runs") as take_over,
    ):
        res = runner.invoke(app, ["prune", "--yes"])
    assert res.exit_code == 0
    (_, project, run_id, runs), _ = take_over.call_args
    assert (project, runs) == ("dead__22222222", [_EXITED])
    assert run_id.startswith(cs.PRUNE_RUN_ID_PREFIX)
    assert ingestor.delete_project.call_args.kwargs["own_run_id"] == run_id
    ingestor.execute_write.assert_any_call(
        cq.CYPHER_CLEAR_PROJECT_INCOMPLETE,
        {cs.KEY_PROJECT_NAME: "dead__22222222", cs.KEY_RUN_ID: run_id},
    )

    # Run beginning after delete fails verification & skips embeddings.
    with (
        patch(
            "codebase_rag.cli._writing_runs",
            side_effect=[
                WritingRuns(live=False, exited=[]),
                WritingRuns(live=True, exited=[]),
            ],
        ),
        patch("codebase_rag.cli.delete_project_embeddings") as emb,
    ):
        res = runner.invoke(app, ["prune", "--yes"])
    assert res.exit_code == 1
    assert "could not be verified" in res.output
    emb.assert_not_called()

    # Unreadable marker fails without deleting.
    ingestor.delete_project.reset_mock()
    with patch(
        "codebase_rag.cli._writing_runs", side_effect=RuntimeError("store down")
    ):
        res = runner.invoke(app, ["prune", "--yes"])
    assert res.exit_code == 1
    ingestor.delete_project.assert_not_called()

    # Unverified purge retains prune's own marker.
    ingestor.execute_write.reset_mock()
    ingestor.fetch_all.side_effect = _fake_fetch_all(7)
    res = runner.invoke(app, ["prune", "--yes"])
    assert res.exit_code == 1
    cleared = [
        c
        for c in ingestor.execute_write.call_args_list
        if c.args and c.args[0] == cq.CYPHER_CLEAR_PROJECT_INCOMPLETE
    ]
    assert cleared == []


def test_verification_and_aftercare(mock_memgraph_connect: MagicMock) -> None:
    assert f"AS {cs.KEY_RESIDUAL_NODES}" in cq.CYPHER_COUNT_PROJECT_NODES
    ingestor = _ingestor(mock_memgraph_connect)

    # Verified purge sweeps notes, clears markers, and deletes vectors strictly after verify.
    order: list[str] = []
    ingestor.list_projects.side_effect = lambda: (
        order.append("verify") or ["live__11111111"]
    )
    with (
        patch("codebase_rag.cli.prune_orphaned_glosses", return_value=True) as sweep,
        patch("codebase_rag.cli._clear_deleted_project_markers") as clear,
        patch(
            "codebase_rag.cli.delete_project_embeddings",
            side_effect=lambda *a: order.append("vectors") or True,
        ),
    ):
        res = runner.invoke(app, ["prune", "--yes"])
    assert res.exit_code == 0
    sweep.assert_called_once_with(ingestor, "dead__22222222")
    clear.assert_called_once_with(ingestor, "dead__22222222")
    assert order == ["verify", "vectors"]

    # Failed gloss sweep warns but prune still succeeds.
    with (
        patch("codebase_rag.cli.prune_orphaned_glosses", return_value=False),
        patch("codebase_rag.cli._clear_deleted_project_markers"),
    ):
        res = runner.invoke(app, ["prune", "--yes"])
    assert res.exit_code == 0
    assert "could not be removed" in " ".join(res.output.split())
    assert "Pruned project 'dead__22222222'" in res.output

    # Unverified states (still listed, residual=7, empty verification read=None) fail and keep notes/markers/vectors.
    for projects_after, residual in [
        (["live__11111111", "dead__22222222"], 0),
        (["live__11111111"], 7),
        (["live__11111111"], None),
    ]:
        ingestor.list_projects.side_effect = lambda p=projects_after: list(p)
        ingestor.fetch_all.side_effect = _fake_fetch_all(residual)
        with (
            patch("codebase_rag.cli.prune_orphaned_glosses") as sweep,
            patch("codebase_rag.cli._clear_deleted_project_markers") as clear,
            patch("codebase_rag.cli.delete_project_embeddings") as emb,
        ):
            res = runner.invoke(app, ["prune", "--yes"])
        assert res.exit_code == 1
        assert "could not be verified" in res.output
        assert "Pruned project" not in res.output
        sweep.assert_not_called()
        clear.assert_not_called()
        emb.assert_not_called()

    # Exception during delete fails, sweeps orphaned glosses if gone, skips embeddings.
    ingestor.list_projects.side_effect = lambda: ["live__11111111"]
    ingestor.fetch_all.side_effect = _fake_fetch_all(0)
    ingestor.delete_project.side_effect = RuntimeError("cleanup failed")
    with (
        patch("codebase_rag.cli._sweep_glosses_after_failed_delete") as fail_sweep,
        patch("codebase_rag.cli.delete_project_embeddings") as emb,
    ):
        res = runner.invoke(app, ["prune", "--yes"])
    assert res.exit_code == 1
    assert "Failed to prune project 'dead__22222222'" in res.output
    fail_sweep.assert_called_once_with(ingestor, "dead__22222222")
    emb.assert_not_called()


def test_confirmation_gates(
    mock_memgraph_connect: MagicMock, roots: dict[str, str]
) -> None:
    ingestor = _ingestor(mock_memgraph_connect)

    # Non-interactive without --yes refused.
    res = runner.invoke(app, ["prune"])
    assert res.exit_code == 1
    assert "--yes" in res.output
    ingestor.delete_project.assert_not_called()

    # Interactive decline leaves untouched; accept prunes.
    with patch("codebase_rag.cli._stdin_is_interactive", return_value=True):
        declined = runner.invoke(app, ["prune"], input="n\n")
        accepted = runner.invoke(app, ["prune"], input="y\n")
    assert declined.exit_code == 1
    assert "left untouched" in declined.output
    assert accepted.exit_code == 0
    assert "Pruned 1 project(s)" in accepted.output
    ingestor.delete_project.assert_called_once_with(
        "dead__22222222", expected_root=roots["dead__22222222"], own_run_id=ANY
    )
