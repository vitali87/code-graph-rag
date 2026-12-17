from __future__ import annotations

from collections.abc import Generator
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from codebase_rag.cli import _resolve_active_projects, app
from codebase_rag.prompts import build_rag_orchestrator_prompt

runner = CliRunner()


def test_resolve_active_projects() -> None:
    cases = [
        (None, ["default_proj"]),
        ("", ["default_proj"]),
        ("only_one", ["only_one"]),
        ("a,b,c", ["a", "b", "c"]),
        (" a , b ,c ", ["a", "b", "c"]),
        ("a,,b,", ["a", "b"]),
        (",,", ["default_proj"]),
    ]
    for raw, expected in cases:
        assert _resolve_active_projects(raw, "default_proj") == expected


def test_prompt_active_projects_block(monkeypatch: pytest.MonkeyPatch) -> None:
    prompt = build_rag_orchestrator_prompt([], active_projects=None)
    assert "list_projects" in prompt
    assert "Project Scope" in prompt

    monkeypatch.setattr("codebase_rag.prompts.settings.GRAPH_BACKEND", "neo4j")
    prompt_neo4j = build_rag_orchestrator_prompt([], active_projects=None)
    assert "This Neo4j database may contain multiple" in prompt_neo4j
    assert "Memgraph" not in prompt_neo4j

    monkeypatch.setattr("codebase_rag.prompts.settings.GRAPH_BACKEND", "memgraph")
    prompt_memgraph = build_rag_orchestrator_prompt([], active_projects=None)
    assert "This Memgraph database may contain multiple" in prompt_memgraph
    assert "Neo4j" not in prompt_memgraph

    single = build_rag_orchestrator_prompt([], active_projects=["only_one"])
    assert "only_one" in single
    assert "STARTS WITH" in single

    multi = build_rag_orchestrator_prompt([], active_projects=["a", "b", "c"])
    for name in ["a", "b", "c"]:
        assert f"`{name}`" in multi or f"'{name}." in multi
    assert "STARTS WITH 'a.'" in multi
    assert "STARTS WITH 'b.'" in multi


@pytest.fixture
def mock_memgraph_connect() -> Generator[MagicMock, None, None]:
    with patch("codebase_rag.cli.connect_memgraph") as mock_connect:
        mock_ingestor = MagicMock()
        mock_connect.return_value.__enter__ = MagicMock(return_value=mock_ingestor)
        mock_connect.return_value.__exit__ = MagicMock(return_value=False)
        yield mock_connect


@pytest.fixture
def mock_sync_path() -> Generator[MagicMock, None, None]:
    with patch("codebase_rag.cli._run_graph_sync"):
        yield


@pytest.fixture
def mock_validate_models() -> Generator[None, None, None]:
    with patch("codebase_rag.cli._update_and_validate_models"):
        yield


def test_start_passes_explicit_or_default_projects(
    mock_memgraph_connect: MagicMock,
    mock_sync_path: None,
    mock_validate_models: None,
    tmp_path: Path,
) -> None:
    with patch("codebase_rag.cli.main_single_query") as mock_single:
        result = runner.invoke(
            app,
            [
                "start",
                "--repo-path",
                str(tmp_path),
                "--projects",
                "alpha,beta",
                "--ask-agent",
                "hi",
                "--no-sync",
            ],
        )
        assert result.exit_code == 0, result.output
        assert mock_single.call_args.kwargs["active_projects"] == ["alpha", "beta"]

    with patch("codebase_rag.cli.main_single_query") as mock_single:
        result = runner.invoke(
            app,
            [
                "start",
                "--repo-path",
                str(tmp_path),
                "--ask-agent",
                "hi",
                "--no-sync",
            ],
        )
        assert result.exit_code == 0, result.output
        active = mock_single.call_args.kwargs["active_projects"]
        assert len(active) == 1
        assert "__" in active[0]
