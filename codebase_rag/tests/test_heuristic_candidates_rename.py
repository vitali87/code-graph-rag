"""The narrow opt-in requires evidence for each rewritten site."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from codebase_rag import constants as cs
from codebase_rag import graph_query
from codebase_rag.cli import app
from codebase_rag.editing.contract import RewrittenSite, rename_expectation, verify
from codebase_rag.editing.rename import RenameRefused, rename
from codebase_rag.mcp.server import _invalid_arguments
from codebase_rag.mcp.tools import MCPToolsRegistry
from codebase_rag.tests.test_database_schema import _build, _db
from codebase_rag.tests.test_edit_contract import _delta
from codebase_rag.tests.test_heuristic_candidates import _SOURCES
from codebase_rag.tests.test_heuristic_candidates_queries import _RANKED, _UNIQUE
from codebase_rag.types_defs import PropertyParams, ResultRow


def test_only_the_stronger_opt_in_allows_a_ranked_name(tmp_path: Path) -> None:
    root = tmp_path / "app"
    with _db(tmp_path) as db:
        _build(root, db, "app", "", _SOURCES)
        with pytest.raises(RenameRefused) as err:
            rename(
                root, db.fetch_all, "app", _RANKED, "send", allow_unique_heuristic=True
            )
        assert [
            (s.line, s.heuristic_kind, s.candidates) for s in err.value.ambiguous
        ] == [(10, "ranked", 3), (11, "ranked", 3)]
        assert "allow_heuristic" in str(err.value)
        report = rename(
            root,
            db.fetch_all,
            "app",
            _RANKED,
            "send",
            allow_heuristic=True,
            dry_run=True,
        )
        assert "self.send()" in report.diff
        assert (root / "caller.py").read_text() == _SOURCES["caller.py"]


def test_unique_opt_in_reingests_and_checks_the_written_sites(tmp_path: Path) -> None:
    root = tmp_path / "app"
    with _db(tmp_path) as db:
        updater = _build(root, db, "app", "", _SOURCES)
        with pytest.raises(RenameRefused) as err:
            rename(root, db.fetch_all, "app", _UNIQUE, "send")
        assert [s.line for s in err.value.ambiguous] == [4, 6]
        report = rename(
            root,
            db.fetch_all,
            "app",
            _UNIQUE,
            "send",
            allow_unique_heuristic=True,
            reingest=updater.reingest,
        )
        assert report.applied and report.verdict and report.verdict.ok
        assert not report.ambiguous
        assert (root / "caller.py").read_text() == _SOURCES["caller.py"].replace(
            "release", "send"
        )
        assert not graph_query.callers(db.fetch_all, "app", _UNIQUE)
        rows = graph_query.callers(db.fetch_all, "app", "app.models.Invoice.send")
        assert [(r["line"], r.get("candidates")) for r in rows] == [
            (4, 1),
            (5, None),
            (6, 1),
        ]


@pytest.mark.parametrize(
    ("kind", "count"),
    [
        ("ranked", 2),
        ("ranked", 1),
        ("unique_name", 2),
        ("unique_name", True),
        ("unique_name", None),
        (None, None),
        (None, 1),
        ("other", 1),
    ],
)
def test_mixed_plan_reports_only_the_unapproved_site(
    tmp_path: Path, kind: str | None, count: int | None
) -> None:
    root = tmp_path / "app"
    with _db(tmp_path) as db:
        _build(root, db, "app", "", _SOURCES)

        def read(query: str, params: PropertyParams | None = None) -> list[ResultRow]:
            rows = db.fetch_all(query, params)
            for row in rows:
                if row.get("resolution") == "heuristic" and row.get("line") == 6:
                    row.update(heuristic_kind=kind, candidates=count)
            return rows

        with pytest.raises(RenameRefused) as err:
            rename(root, read, "app", _UNIQUE, "send", allow_unique_heuristic=True)
        assert [s.line for s in err.value.ambiguous] == [6]
        assert (root / "caller.py").read_text() == _SOURCES["caller.py"]


def test_contract_checks_the_exact_site_even_when_one_line_has_two_guesses() -> None:
    expectation = rename_expectation([], False, unique_heuristic_allowed=True)
    unique = RewrittenSite("caller.py:4", "heuristic", 1, "unique_name")
    assert verify(expectation, _delta(), rewritten=[unique]).ok
    for other in (
        RewrittenSite("caller.py:4", "heuristic", 2, "ranked"),
        ("caller.py:4", "overload"),
        ("caller.py:4", "dynamic"),
        ("caller.py:4", "heuristic"),
    ):
        verdict = verify(expectation, _delta(), rewritten=[unique, other])
        assert not verdict.ok and "caller.py:4" in verdict.failures[0]
    assert not verify(rename_expectation([], False), _delta(), rewritten=[unique]).ok


def test_single_wildcard_hit_is_not_a_name_count(tmp_path: Path) -> None:
    files = {
        "lib.py": "def open_box(): pass\n",
        "entry.py": "from lib import *\ndef use(): open_box()\n",
    }
    root = tmp_path / "app"
    with _db(tmp_path) as db:
        _build(root, db, "app", "", files)
        name = "app.lib.open_box"
        (row,) = graph_query.callers(db.fetch_all, "app", name)
        assert row["heuristic_kind"] == "wildcard_import"
        assert "candidates" not in row
        with pytest.raises(RenameRefused):
            rename(root, db.fetch_all, "app", name, "send", allow_unique_heuristic=True)


def test_cli_suggests_and_accepts_the_narrow_option(tmp_path: Path) -> None:
    root = tmp_path / "app"
    with _db(tmp_path) as db:
        _build(root, db, "app", "", _SOURCES)
    args = [
        "rename",
        _UNIQUE,
        "send",
        "--repo-path",
        str(root),
        "--project",
        "app",
        "--dry-run",
    ]
    with patch("codebase_rag.cli_runtime.connect_memgraph", return_value=_db(tmp_path)):
        result = CliRunner().invoke(app, args)
    assert result.exit_code != 0 and "--allow-unique-heuristic" in result.stderr
    with patch("codebase_rag.cli_runtime.connect_memgraph", return_value=_db(tmp_path)):
        result = CliRunner().invoke(app, [*args, "--allow-unique-heuristic"])
    assert result.exit_code == 0, result.output
    assert "value.send()" in result.stdout


@pytest.mark.anyio
async def test_mcp_schema_accepts_only_booleans_or_unique_name(tmp_path: Path) -> None:
    root = tmp_path / "app"
    with _db(tmp_path) as db:
        _build(root, db, "app", "", _SOURCES)
        reg = MCPToolsRegistry(
            project_root=str(root), ingestor=db, cypher_gen=MagicMock()
        )
        args = {"qualified_name": _UNIQUE, "new_name": "send"}
        for value in (True, False, "unique_name"):
            assert (
                _invalid_arguments(
                    reg, cs.MCPToolName.RENAME, {**args, "allow_heuristic": value}
                )
                is None
            )
        for value in (1, "true", "ranked"):
            assert _invalid_arguments(
                reg, cs.MCPToolName.RENAME, {**args, "allow_heuristic": value}
            )
        refusal = await reg.rename(_UNIQUE, "send", project="app", dry_run=True)
        assert 'allow_heuristic="unique_name"' in refusal["error"]
        allowed = await reg.rename(
            _UNIQUE, "send", allow_heuristic="unique_name", project="app", dry_run=True
        )
        assert "value.send()" in allowed["diff"]
        ranked = await reg.rename(
            _RANKED, "send", allow_heuristic="unique_name", project="app", dry_run=True
        )
        assert "error" in ranked and ranked["ambiguous"][0]["candidates"] == 3
        broad = await reg.rename(
            _RANKED, "send", allow_heuristic=True, project="app", dry_run=True
        )
        assert "self.send()" in broad["diff"]
