# The --capture flag must reach the sync path on `cgr start --update-graph`
# (PR #638 review).

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

from typer.testing import CliRunner

from codebase_rag.cli import app

runner = CliRunner()


def _invoke_update_graph(tmp_path: Path, *extra: str) -> MagicMock:
    with patch("codebase_rag.cli._run_graph_sync") as mock_sync:
        result = runner.invoke(
            app,
            [
                "start",
                "--update-graph",
                "--no-start-stack",
                "--repo-path",
                str(tmp_path),
                *extra,
            ],
        )
    assert result.exit_code == 0, result.output
    return mock_sync


def test_capture_flag_reaches_sync_on_update_graph(tmp_path: Path) -> None:
    mock_sync = _invoke_update_graph(tmp_path, "--capture", "io")
    assert mock_sync.call_args.kwargs["capture"] == ["io"]


def test_capture_defaults_to_none_without_flag(tmp_path: Path) -> None:
    mock_sync = _invoke_update_graph(tmp_path)
    assert mock_sync.call_args.kwargs["capture"] is None
