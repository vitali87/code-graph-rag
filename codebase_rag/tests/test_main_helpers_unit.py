from __future__ import annotations

import re
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.cli import export_graph_to_file


def _plain(out: str) -> str:
    return re.sub(r"\x1b\[[0-9;]*m", "", out)


def test_export_graph_to_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ingestor = MagicMock()
    ingestor.export_graph_to_dict.return_value = {
        cs.KEY_METADATA: {cs.KEY_TOTAL_NODES: 3, cs.KEY_TOTAL_RELATIONSHIPS: 2}
    }
    output = tmp_path / "nested" / "graph.json"
    assert export_graph_to_file(ingestor, str(output)) is True
    assert output.exists()
    assert "Export contains 3 nodes and 2 relationships" in _plain(
        capsys.readouterr().out
    )

    ingestor.export_graph_to_dict.side_effect = RuntimeError("boom")
    assert export_graph_to_file(ingestor, str(tmp_path / "fail.json")) is False
    assert "boom" in _plain(capsys.readouterr().out)
