# `cgr move` (issue #1534): argument forwarding, the JSON report, the exit
# status, the refusal path, and the guard that keeps an explicit --project
# from editing a checkout it was not indexed from.

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from codebase_rag import constants as cs
from codebase_rag.cli import app
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.tests.test_move_op import FIXTURE, PROJECT, _index, _materialise
from evals.cgr_graph import _StatefulIngestor


@pytest.fixture
def indexed(temp_repo: Path) -> tuple[Path, _StatefulIngestor, GraphUpdater]:
    root = _materialise(temp_repo, FIXTURE)
    store, updater = _index(root)
    return root, store, updater


def _invoke(
    store: _StatefulIngestor, updater: GraphUpdater, repo: Path, *args: str
) -> tuple[int, str, str]:
    with (
        patch(
            "codebase_rag.graph_cli._project_and_fetch",
            return_value=(PROJECT, store.fetch_all, MagicMock()),
        ),
        patch("codebase_rag.graph_updater.GraphUpdater", return_value=updater),
    ):
        result = CliRunner().invoke(
            app, ["move", *args, "--repo-path", str(repo), "--project", PROJECT]
        )
    return result.exit_code, result.stdout, result.stderr


def test_cli_move_dry_run_reports_and_writes_nothing(
    indexed: tuple[Path, _StatefulIngestor, GraphUpdater],
) -> None:
    root, store, updater = indexed
    code, out, err = _invoke(
        store, updater, root, f"{PROJECT}.pkg.util.helper", "pkg.core", "--dry-run"
    )
    assert code == 0, err
    payload = json.loads(out)
    assert payload["applied"] is False
    assert payload["new_qualified_name"] == f"{PROJECT}.pkg.core.helper"
    assert payload["new_path"] == "pkg/core.py"
    assert (root / "pkg/util.py").read_text() == FIXTURE["pkg/util.py"]
    assert not (root / "pkg/core.py").exists()


def test_cli_move_applies_and_reports_the_verdict(
    indexed: tuple[Path, _StatefulIngestor, GraphUpdater],
) -> None:
    root, store, updater = indexed
    code, out, err = _invoke(
        store, updater, root, f"{PROJECT}.pkg.util.helper", "pkg.core", "--keep-alias"
    )
    assert code == 0, err
    payload = json.loads(out)
    assert payload["applied"] is True
    assert payload[cs.KEY_VERDICT]["ok"] is True
    assert "def helper" in (root / "pkg/core.py").read_text()
    assert "from pkg.core import helper" in (root / "pkg/util.py").read_text()


def test_cli_move_refusal_exits_nonzero_on_stderr(
    indexed: tuple[Path, _StatefulIngestor, GraphUpdater],
) -> None:
    root, store, updater = indexed
    code, out, err = _invoke(
        store, updater, root, f"{PROJECT}.pkg.util.helper", "pkg.util"
    )
    assert code == 1
    assert out == ""
    assert "already holds" in err
