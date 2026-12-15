"""Issue #2642: `dead-code`, `duplicates` and `stats` keep stdout for the report.

Their precondition errors (unknown project, several projects and no `-n`, no
projects, a failed query) and status lines went through the result console,
which writes to stdout, so `cgr dead-code --format json > report.json` left
colour-coded prose in the report file and nothing on stderr.
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

from typer.testing import CliRunner

from codebase_rag import constants as cs
from codebase_rag import cypher_queries as cq
from codebase_rag.cli import app
from codebase_rag.services.graph_service import GraphUnavailableError
from codebase_rag.types_defs import PropertyValue, ResultRow

PROJECTS = ["alpha", "beta"]

_DEAD: list[ResultRow] = [
    {
        cs.KEY_LABEL: cs.NodeLabel.FUNCTION.value,
        cs.KEY_NAME: "_orphan",
        cs.KEY_QUALIFIED_NAME: "alpha.mod._orphan",
        cs.KEY_PATH: "mod.py",
        cs.KEY_START_LINE: 1,
        cs.KEY_END_LINE: 2,
    }
]


def _ingestor(projects: list[str] = PROJECTS, failing_query: bool = False) -> MagicMock:
    def _fetch(
        query: str, params: dict[str, PropertyValue] | None = None
    ) -> list[ResultRow]:
        if failing_query:
            raise RuntimeError("query exploded")
        if query == cq.CYPHER_DEAD_CODE_NODES:
            return _DEAD
        if query == cq.CYPHER_STATS_PROJECT_NODE_COUNTS:
            return [{"labels": ["Function"], "count": 1}]
        return []

    mock = MagicMock()
    mock.list_projects.return_value = projects
    mock.fetch_all.side_effect = _fetch
    mock.__enter__ = MagicMock(return_value=mock)
    mock.__exit__ = MagicMock(return_value=False)
    return mock


def _run(args: list[str], ingestor: MagicMock) -> tuple[int, str, str]:
    with patch("codebase_rag.cli.connect_memgraph", return_value=ingestor):
        result = CliRunner().invoke(app, args)
    return result.exit_code, result.stdout, result.stderr


def test_failures_unreachable_graph_and_status_go_to_stderr() -> None:
    failures = [
        (["stats", "-n", "nope"], _ingestor(), "nope"),
        (["stats", "-n", " "], _ingestor(), "--project"),
        (["stats", "-n", "alpha"], _ingestor(failing_query=True), "query exploded"),
        (["dead-code", "--format", "json"], _ingestor(), "alpha"),
        (["dead-code", "-n", "nope", "--format", "json"], _ingestor(), "nope"),
        (["dead-code", "--format", "json"], _ingestor(projects=[]), ""),
        (
            ["dead-code", "-n", "alpha", "--format", "json"],
            _ingestor(failing_query=True),
            "query exploded",
        ),
        (["duplicates", "--format", "json"], _ingestor(), "alpha"),
        (["duplicates", "-n", "nope", "--format", "json"], _ingestor(), "nope"),
        (["dead-code", "-n", "nope"], _ingestor(), "nope"),
    ]
    for args, ingestor, named in failures:
        code, stdout, stderr = _run(args, ingestor)
        assert code == 1, args
        assert stdout == "", args
        assert stderr.strip(), args
        assert named in stderr, args

    unreachable = GraphUnavailableError("graph down at 127.0.0.1:7687")
    for args in (
        ["stats", "-n", "alpha"],
        ["dead-code", "-n", "alpha", "--format", "json"],
        ["duplicates", "-n", "alpha", "--format", "json"],
    ):
        with patch("codebase_rag.cli.connect_memgraph", side_effect=unreachable):
            res = CliRunner().invoke(app, args)
        assert res.exit_code == 1
        assert res.stdout == ""
        assert "graph down" in res.stderr

    _code, stdout, stderr = _run(["stats", "-n", "alpha"], _ingestor())
    status = cs.CLI_MSG_CONNECTING_STATS.strip(". ")
    assert status in stderr
    assert status not in stdout


def test_reports_still_write_to_stdout() -> None:
    code, stdout, _stderr = _run(
        ["dead-code", "-n", "alpha", "--format", "json"], _ingestor()
    )
    assert code == 0
    assert [row[cs.KEY_QUALIFIED_NAME] for row in json.loads(stdout)] == [
        "alpha.mod._orphan"
    ]

    code, stdout, stderr = _run(["dead-code", "-n", "alpha"], _ingestor())
    assert code == 0
    assert "alpha.mod._orphan" in stdout
    assert "alpha.mod._orphan" not in stderr

    code, stdout, _stderr = _run(["stats", "-n", "alpha"], _ingestor())
    assert code == 0
    assert "Function" in stdout
