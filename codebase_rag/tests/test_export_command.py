"""`cgr export`: project scope, deprecated options, output errors (issue #2410)."""

from __future__ import annotations

import errno
import json
import os
import sys
from collections.abc import Generator
from pathlib import Path
from unittest.mock import MagicMock, patch

import click
import pytest
import typer
from click.testing import Result
from loguru import logger
from rich.console import Console
from typer.testing import CliRunner

from codebase_rag import cli
from codebase_rag import constants as cs
from codebase_rag import cypher_queries as cq
from codebase_rag.cli import app
from codebase_rag.config import settings
from codebase_rag.services.graph_service import MemgraphIngestor
from codebase_rag.types_defs import GraphData, GraphMetadata, ResultRow
from codebase_rag.utils.path_utils import unwritable_output_reason
from codebase_rag.workspaces import WorkspaceConfig, WorkspaceRepo, save_workspace

GRAPH = GraphData(
    nodes=[{"node_id": 1, "labels": ["Project"], "properties": {"name": "alpha"}}],
    relationships=[],
    metadata=GraphMetadata(
        total_nodes=1, total_relationships=0, exported_at="2026-09-29T00:00:00+00:00"
    ),
)
INDEXED = ["alpha", "beta", "gamma"]
_TOO_LONG = "A" * 300


@pytest.fixture(autouse=True)
def _isolated_output(monkeypatch: pytest.MonkeyPatch) -> Generator[None, None, None]:
    monkeypatch.setattr(cli.app_context, "console", Console(width=1000))
    monkeypatch.setattr(settings, "QUIET", settings.QUIET)
    yield
    logger.remove()


@pytest.fixture
def connect() -> Generator[MagicMock, None, None]:
    ingestor = MagicMock()
    ingestor.list_projects.return_value = INDEXED
    ingestor.iter_export_nodes.side_effect = lambda *a, **k: iter(GRAPH["nodes"])
    ingestor.iter_export_relationships.side_effect = lambda *a, **k: iter(
        GRAPH["relationships"]
    )
    ingestor.export_graph_metadata.return_value = GRAPH["metadata"]
    with patch("codebase_rag.cli.connect_memgraph") as mock_connect:
        mock_connect.return_value.__enter__ = MagicMock(return_value=ingestor)
        mock_connect.return_value.__exit__ = MagicMock(return_value=False)
        yield mock_connect


def _ingestor(connect: MagicMock) -> MagicMock:
    return connect.return_value.__enter__.return_value


def _run(args: list[str]) -> Result:
    return CliRunner().invoke(app, args)


def _scope(connect: MagicMock) -> list[str]:
    call = _ingestor(connect).iter_export_nodes.call_args
    return (
        list(call.args[0]) if call.args else list(call.kwargs.get("project_names", []))
    )


def _lines(result: Result) -> list[str]:
    return [line for line in result.output.splitlines() if line.strip()]


def _save_workspace(home: Path, name: str, projects: list[str]) -> None:
    save_workspace(
        WorkspaceConfig(
            name=name,
            repos=[WorkspaceRepo(path=f"/src/{p}", project_name=p) for p in projects],
        ),
        home=home,
    )


def test_export_project_workspace_and_unscoped_behavior(
    connect: MagicMock, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "CGR_HOME", tmp_path)
    _save_workspace(tmp_path, "shop", ["alpha", "beta"])
    _save_workspace(tmp_path, "empty", [])

    # Unscoped export writes JSON, creates missing parent dirs, overwrites existing file.
    nested = tmp_path / "a" / "b" / "whole.json"
    res = _run(["export", "-o", str(nested)])
    assert res.exit_code == 0
    assert _scope(connect) == []
    assert "deprecated" not in res.output
    _ingestor(connect).list_projects.assert_not_called()
    assert json.loads(nested.read_text(encoding="utf-8")) == GRAPH

    nested.write_text("stale", encoding="utf-8")
    assert _run(["export", "-o", str(nested)]).exit_code == 0
    assert json.loads(nested.read_text(encoding="utf-8")) == GRAPH

    # Single, repeated/long-name, and workspace-deduplicated scopes.
    for args, expected in [
        (["-n", "alpha"], ["alpha"]),
        (["--project-name", "alpha", "-n", "gamma"], ["alpha", "gamma"]),
        (["-n", "alpha", "--workspace", "shop"], ["alpha", "beta"]),
    ]:
        out = tmp_path / "scoped.json"
        r = _run(["export", "-o", str(out), *args])
        assert r.exit_code == 0, r.output
        assert _scope(connect) == expected

    # Unknown project names indexed projects and creates no output file.
    _ingestor(connect).iter_export_nodes.reset_mock()
    missing_out = tmp_path / "nope.json"
    bad = _run(["export", "-o", str(missing_out), "-n", "nope"])
    assert bad.exit_code == 1
    assert "nope" in bad.output
    assert "alpha, beta, gamma" in bad.output
    _ingestor(connect).iter_export_nodes.assert_not_called()
    assert not missing_out.exists()

    # Unknown workspace, blank project name, and empty workspace exit 1 before connecting.
    connect.reset_mock()
    for scope in (["--workspace", "nope"], ["-n", "  "], ["--workspace", "empty"]):
        assert _run(["export", "-o", str(tmp_path / "x.json"), *scope]).exit_code == 1
    connect.assert_not_called()


def test_export_deprecated_options_and_help(connect: MagicMock, tmp_path: Path) -> None:
    out1 = tmp_path / "b.json"
    r1 = _run(["export", "-o", str(out1), "--batch-size", "5000"])
    assert r1.exit_code == 0
    assert "--batch-size" in r1.output
    assert "deprecated" in r1.output
    assert out1.exists()
    assert 5000 not in connect.call_args.args
    assert 5000 not in connect.call_args.kwargs.values()

    out2 = tmp_path / "j.json"
    r2 = _run(["export", "-o", str(out2), "--json"])
    assert r2.exit_code == 0
    assert "--json" in r2.output
    assert "deprecated" in r2.output
    assert out2.exists()

    connect.reset_mock()
    r3 = _run(["export", "-o", str(tmp_path / "x.bin"), "--no-json"])
    assert r3.exit_code == 1
    assert "--no-json" in r3.output
    assert "deprecated" in r3.output
    connect.assert_not_called()

    help_text = click.unstyle(_run(["export", "--help"]).output)
    assert "--project" in help_text
    assert "--workspace" in help_text
    for hidden in ("--project-name", "--batch-size", "--no-json"):
        assert hidden not in help_text


def test_export_output_validation_before_graph_read(
    connect: MagicMock, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    blocker = tmp_path / "notes.txt"
    blocker.write_text("x", encoding="utf-8")
    locked = tmp_path / "locked"
    locked.mkdir()
    real_access = os.access
    monkeypatch.setattr(
        os, "access", lambda p, m: Path(p) != locked and real_access(p, m)
    )

    bad_targets = [
        (tmp_path, str(tmp_path)),
        (blocker / "graph.json", str(blocker)),
        (locked / "graph.json", str(locked)),
    ]
    if sys.platform != cs.PLATFORM_WINDOWS:
        bad_targets.extend(
            [
                (tmp_path / f"{_TOO_LONG}.json", os.strerror(errno.ENAMETOOLONG)),
                (tmp_path / _TOO_LONG / "graph.json", os.strerror(errno.ENAMETOOLONG)),
            ]
        )

    for target, expected in bad_targets:
        res = _run(["-q", "export", "-o", str(target)])
        assert res.exit_code == 1
        assert len(_lines(res)) == 1
        assert expected in res.output
        assert "Traceback" not in res.output
    connect.assert_not_called()

    if sys.platform != cs.PLATFORM_WINDOWS and os.geteuid() != 0:
        sealed = tmp_path / "sealed"
        (sealed / "reports").mkdir(parents=True)
        sealed.chmod(0)
        try:
            res = _run(["-q", "export", "-o", str(sealed / "reports" / "graph.json")])
        finally:
            sealed.chmod(0o700)
        assert res.exit_code == 1
        assert len(_lines(res)) == 1
        assert os.strerror(errno.EACCES) in res.output
        connect.assert_not_called()

    # Probe surfaces non-missing stat errors even when exists()/is_dir() swallow OSError (Py 3.14).
    output = tmp_path / "graph.json"
    real_stat, real_exists, real_is_dir = Path.stat, Path.exists, Path.is_dir
    for err_code, swallow in [(errno.EIO, False), (errno.ENAMETOOLONG, True)]:
        with monkeypatch.context() as mp:
            if swallow:
                mp.setattr(
                    Path,
                    "exists",
                    lambda s, *, follow_symlinks=True: (
                        False
                        if s == output
                        else real_exists(s, follow_symlinks=follow_symlinks)
                    ),
                )
                mp.setattr(
                    Path,
                    "is_dir",
                    lambda s, *, follow_symlinks=True: (
                        False
                        if s == output
                        else real_is_dir(s, follow_symlinks=follow_symlinks)
                    ),
                )

            def _stat_fail(
                s: Path, *, follow_symlinks: bool = True, ec: int = err_code
            ) -> os.stat_result:
                if s == output:
                    raise OSError(ec, os.strerror(ec), str(s))
                return real_stat(s, follow_symlinks=follow_symlinks)

            mp.setattr(Path, "stat", _stat_fail)
            assert unwritable_output_reason(
                output
            ) == cs.CLI_ERR_OUTPUT_UNUSABLE.format(
                reason=os.strerror(err_code), path=output
            )

    # `start --update-graph -o` also validates output before indexing.
    start_targets = [tmp_path] + (
        [tmp_path / f"{_TOO_LONG}.json"] if sys.platform != cs.PLATFORM_WINDOWS else []
    )
    for bad_out in start_targets:
        with patch("codebase_rag.cli._start_update_graph") as update:
            res = _run(
                [
                    "start",
                    "--repo-path",
                    str(tmp_path),
                    "--update-graph",
                    "--no-start-stack",
                    "-o",
                    str(bad_out),
                ]
            )
        assert res.exit_code == 1
        assert "Traceback" not in res.output
        update.assert_not_called()


def test_export_failure_logging_and_sync_exit(
    connect: MagicMock, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ingestor(connect).iter_export_nodes.side_effect = RuntimeError("boom")
    res_q = _run(["-q", "export", "-o", str(tmp_path / "x.json")])
    assert res_q.exit_code == 1
    assert _lines(res_q) == ["Failed to export graph: boom"]

    records: list[tuple[str, bool]] = []
    logger.add(
        lambda m: records.append(
            (m.record["level"].name, m.record["exception"] is not None)
        ),
        level="DEBUG",
    )
    assert _run(["export", "-o", str(tmp_path / "x.json")]).exit_code == 1
    assert {lvl for lvl, has_exc in records if has_exc} == {"DEBUG"}

    # Failed export after _run_graph_sync exits outside the connect_memgraph context manager.
    monkeypatch.setattr(settings, "CGR_HOME", tmp_path / "home")
    connection = MagicMock()
    connection.__enter__.return_value = MagicMock()
    connection.__exit__.return_value = False
    with (
        patch("codebase_rag.cli.connect_memgraph", return_value=connection),
        patch("codebase_rag.graph_updater.GraphUpdater"),
        patch("codebase_rag.cli.load_parsers", return_value=({}, {})),
        patch("codebase_rag.cli.export_graph_to_file", return_value=False),
        pytest.raises(typer.Exit),
    ):
        cli._run_graph_sync(
            repo=tmp_path,
            project_name="proj",
            project_named=True,
            batch_size=10,
            exclude=None,
            interactive_setup=False,
            output=str(tmp_path / "x.json"),
        )
    assert connection.__exit__.call_args.args[0] is None


def test_ingestor_export_queries_scoped_and_unscoped() -> None:
    seen: list[tuple[str, dict | None]] = []

    def _fetch(query: str, params: dict | None = None) -> list[ResultRow]:
        seen.append((query, params))
        return []

    ingestor = MemgraphIngestor(host="localhost", port=7687)
    with patch.object(MemgraphIngestor, "fetch_all", MagicMock(side_effect=_fetch)):
        scoped = ingestor.export_graph_to_dict(["alpha", "beta"])
        assert seen == [
            (cq.CYPHER_EXPORT_PROJECT_NODES, {"project_names": ["alpha", "beta"]}),
            (
                cq.CYPHER_EXPORT_PROJECT_RELATIONSHIPS,
                {"project_names": ["alpha", "beta"]},
            ),
        ]
        assert scoped["metadata"].get("projects") == ["alpha", "beta"]

        seen.clear()
        unscoped = ingestor.export_graph_to_dict()
        assert seen == [
            (cq.CYPHER_EXPORT_NODES, None),
            (cq.CYPHER_EXPORT_RELATIONSHIPS, None),
        ]
        assert "projects" not in unscoped["metadata"]
