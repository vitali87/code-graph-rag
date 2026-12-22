"""Issue #3685: `dead-code -o` and `duplicates -o` check the path before the scan.

Both commands opened `--output` only after the analysis and exactly as given,
so a report path under a directory that did not exist yet, or one naming a
directory, ran the whole scan and then died with a traceback and status 1,
the status `--fail-on-found` uses. `cgr export` already created the missing
directory and refused a directory target before reading the graph (#2410).
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from codebase_rag import constants as cs
from codebase_rag import cypher_queries as cq
from codebase_rag.cli import app
from codebase_rag.types_defs import PropertyValue, ResultRow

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

_CLONES: list[ResultRow] = [
    {
        cs.KEY_LABEL: cs.NodeLabel.FUNCTION.value,
        cs.KEY_NAME: name,
        cs.KEY_QUALIFIED_NAME: f"alpha.{module}.{name}",
        cs.KEY_PATH: f"{module}.py",
        cs.KEY_START_LINE: 5,
        cs.KEY_END_LINE: 12,
        "ast_fingerprint": "f3a9c2d1e4b58607",
        "ast_fingerprint_nodes": 24,
        "ast_branch_fingerprints": ["b1", "b2", "b3"],
    }
    for module, name in (("b", "total_price"), ("s", "sum_weights"))
]

# (command, a name its report holds)
REPORTS = [("dead-code", "_orphan"), ("duplicates", "total_price")]
FORMATS = ["table", "json"]


def _ingestor() -> MagicMock:
    def _fetch(
        query: str, params: dict[str, PropertyValue] | None = None
    ) -> list[ResultRow]:
        if query == cq.CYPHER_DEAD_CODE_NODES:
            return _DEAD
        if query == cq.CYPHER_DUPLICATE_FINGERPRINTS:
            return _CLONES
        if query == cq.CYPHER_LIST_PROJECTS:
            return [{cs.KEY_NAME: "alpha", cs.KEY_ROOT_PATH: None}]
        return [{cs.KEY_SKIPPED: 0}]

    mock = MagicMock()
    mock.list_projects.return_value = ["alpha"]
    mock.fetch_all.side_effect = _fetch
    mock.__enter__ = MagicMock(return_value=mock)
    mock.__exit__ = MagicMock(return_value=False)
    return mock


def _run(args: list[str]) -> tuple[int, str, str, MagicMock]:
    with patch("codebase_rag.cli.connect_memgraph", return_value=_ingestor()) as conn:
        result = CliRunner().invoke(app, args)
    return result.exit_code, result.stdout, " ".join(result.stderr.split()), conn


@pytest.mark.parametrize("output_format", FORMATS)
@pytest.mark.parametrize(("command", "reported"), REPORTS)
def test_a_missing_report_directory_is_created(
    command: str, reported: str, output_format: str, tmp_path: Path
) -> None:
    out = tmp_path / "reports" / "nested" / "report.out"

    code, _, stderr, _ = _run([command, "--format", output_format, "-o", str(out)])

    assert (code, stderr) == (0, "")
    written = out.read_text(encoding=cs.ENCODING_UTF8)
    assert reported in written
    if output_format == "json":
        json.loads(written)


@pytest.mark.parametrize("output_format", FORMATS)
@pytest.mark.parametrize("command", [command for command, _ in REPORTS])
def test_a_directory_target_is_refused_before_the_scan(
    command: str, output_format: str, tmp_path: Path
) -> None:
    code, stdout, stderr, conn = _run(
        [command, "--format", output_format, "-o", str(tmp_path)]
    )

    assert code == 1
    assert stdout == ""
    assert "".join(stderr.split()) == "".join(
        f"Error: --output is a directory, not a file: {tmp_path}".split()
    )
    conn.assert_not_called()


@pytest.mark.parametrize("command", [command for command, _ in REPORTS])
def test_a_report_under_a_file_is_refused_before_the_scan(
    command: str, tmp_path: Path
) -> None:
    blocker = tmp_path / "reports"
    blocker.write_text("", encoding=cs.ENCODING_UTF8)

    code, stdout, stderr, conn = _run([command, "-o", str(blocker / "report.md")])

    assert code == 1
    assert stdout == ""
    assert "".join(stderr.split()) == "".join(
        f"Error: --output cannot be created, this is not a directory: {blocker}".split()
    )
    conn.assert_not_called()


@pytest.mark.parametrize("command", [command for command, _ in REPORTS])
def test_an_unknown_project_leaves_no_report_directory(
    command: str, tmp_path: Path
) -> None:
    # The directory is the writer's to create: a run refused before it has a
    # report must not leave an empty `reports/` behind.
    out = tmp_path / "reports" / "report.md"

    code, _, _, _ = _run([command, "-p", "missing", "-o", str(out)])

    assert code == 1
    assert not out.parent.exists()
