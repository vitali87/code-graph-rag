"""Issue #2415: one way to choose the project, on every command that reads one."""

from __future__ import annotations

import json
import re
from collections.abc import Generator
from pathlib import Path
from unittest.mock import MagicMock, patch

import click
import pytest
from click.testing import CliRunner as ClickRunner
from rich.console import Console
from typer.testing import CliRunner

from codebase_rag import cli
from codebase_rag import constants as cs
from codebase_rag import cypher_queries as cq
from codebase_rag.checkout_state import state_file
from codebase_rag.cli import app
from codebase_rag.graph_cli import cli as graph_cli
from codebase_rag.mcp.tools import MCPToolsRegistry
from codebase_rag.types_defs import DuplicatesReport, PropertyParams, ResultRow
from codebase_rag.utils.path_utils import derive_project_name

ACME = "acme"
COBRA = "cobra__125fa53b"
EMPTY_REPORT = DuplicatesReport(groups=[], skipped_symbols=0, truncated=False)

pytestmark = [pytest.mark.anyio]


@pytest.fixture(params=["asyncio"])
def anyio_backend(request: pytest.FixtureRequest) -> str:
    return str(request.param)


@pytest.fixture(autouse=True)
def _wide_console(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli.app_context, "console", Console(width=1000))


@pytest.fixture
def checkout(tmp_path: Path) -> Path:
    root = tmp_path / "work" / "click"
    root.mkdir(parents=True)
    return root


@pytest.fixture
def click_project(checkout: Path) -> str:
    return derive_project_name(checkout)


@pytest.fixture
def roots(checkout: Path, click_project: str) -> dict[str, str | None]:
    return {click_project: str(checkout), ACME: "/srv/acme", COBRA: "/srv/cobra"}


@pytest.fixture
def ingestor(roots: dict[str, str | None]) -> Generator[MagicMock, None, None]:
    mock = MagicMock()
    mock.list_projects.side_effect = lambda: sorted(roots)
    mock.list_project_roots.side_effect = lambda: dict(roots)

    def fetch(query: str, params: PropertyParams | None = None) -> list[ResultRow]:
        if query == cq.CYPHER_LIST_PROJECTS:
            return [
                {cs.KEY_NAME: name, cs.KEY_ROOT_PATH: root}
                for name, root in sorted(roots.items())
            ]
        return []

    mock.fetch_all.side_effect = fetch
    mock.__enter__ = MagicMock(return_value=mock)
    mock.__exit__ = MagicMock(return_value=False)
    with patch("codebase_rag.cli.connect_memgraph", return_value=mock) as connect:
        mock.connect = connect
        yield mock


@pytest.fixture
def dead_code_scan() -> Generator[MagicMock, None, None]:
    with patch(
        "codebase_rag.dead_code.collect_dead_code_with_coverage", return_value=([], 0)
    ) as scan:
        yield scan


@pytest.fixture
def duplicates_scan() -> Generator[MagicMock, None, None]:
    with patch(
        "codebase_rag.duplicates.collect_duplicates_with_coverage",
        return_value=EMPTY_REPORT,
    ) as scan:
        yield scan


@pytest.fixture
def exported() -> Generator[MagicMock, None, None]:
    with patch("codebase_rag.cli.export_graph_to_file", return_value=True) as export:
        yield export


@pytest.fixture
def embeddings() -> Generator[MagicMock, None, None]:
    with patch("codebase_rag.cli.delete_project_embeddings") as delete:
        yield delete


def _run(args: list[str]) -> tuple[int, str]:
    result = CliRunner().invoke(app, args)
    return result.exit_code, click.unstyle(result.output)


def _scanned(scan: MagicMock) -> str:
    scan.assert_called_once()
    return str(scan.call_args.args[1])


def _stats_scope(ingestor: MagicMock) -> list[str] | None:
    for call in ingestor.fetch_all.call_args_list:
        if call.args[0] == cq.CYPHER_STATS_PROJECT_NODE_COUNTS:
            return list(call.args[1][cs.KEY_PROJECT_NAMES])
    return None


def _export_scope(export: MagicMock) -> list[str]:
    export.assert_called_once()
    return list(export.call_args.args[2])


def test_cwd_and_repo_path_select_checkout_project(
    checkout: Path,
    click_project: str,
    ingestor: MagicMock,
    dead_code_scan: MagicMock,
    duplicates_scan: MagicMock,
    exported: MagicMock,
    embeddings: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.chdir(checkout)
    code, out = _run(["dead-code", "--format", "json"])
    assert code == 0, out
    assert _scanned(dead_code_scan) == click_project, out
    code, out = _run(["duplicates", "--format", "json"])
    assert code == 0, out
    assert _scanned(duplicates_scan) == click_project, out

    dead_code_scan.reset_mock()
    duplicates_scan.reset_mock()
    monkeypatch.chdir(tmp_path)

    code, out = _run(["dead-code", "--repo-path", str(checkout)])
    assert code == 0, out
    assert _scanned(dead_code_scan) == click_project, out
    code, out = _run(["duplicates", "--repo-path", str(checkout)])
    assert code == 0, out
    assert _scanned(duplicates_scan) == click_project, out
    code, out = _run(["stats", "--repo-path", str(checkout)])
    assert code == 0, out
    assert _stats_scope(ingestor) == [click_project], out
    code, out = _run(
        ["export", "-o", str(tmp_path / "g.json"), "--repo-path", str(checkout)]
    )
    assert code == 0, out
    assert _export_scope(exported) == [click_project], out

    cache = state_file(checkout, cs.HASH_CACHE_FILENAME)
    cache.write_text(json.dumps({"a.py": "abc"}))
    code, out = _run(["delete-project", "--repo-path", str(checkout)])
    assert code == 0, out
    ingestor.delete_project.assert_called_once_with(click_project)
    assert not cache.exists()


def test_project_option_across_commands_and_help_spelling(
    checkout: Path,
    ingestor: MagicMock,
    dead_code_scan: MagicMock,
    duplicates_scan: MagicMock,
    exported: MagicMock,
    embeddings: MagicMock,
    tmp_path: Path,
) -> None:
    for flag in ("-p", "--project"):
        dead_code_scan.reset_mock()
        duplicates_scan.reset_mock()
        ingestor.delete_project.reset_mock()
        code, out = _run(["dead-code", flag, COBRA])
        assert code == 0, out
        assert _scanned(dead_code_scan) == COBRA, out
        code, out = _run(["duplicates", flag, COBRA])
        assert code == 0, out
        assert _scanned(duplicates_scan) == COBRA, out
        code, out = _run(["delete-project", flag, COBRA])
        assert code == 0, out
        ingestor.delete_project.assert_called_once_with(COBRA)

    code, out = _run(["stats", "-p", ACME, "--project", COBRA])
    assert code == 0, out
    assert _stats_scope(ingestor) == [ACME, COBRA], out
    code, out = _run(
        ["export", "-o", str(tmp_path / "g.json"), "-p", ACME, "--project", COBRA]
    )
    assert code == 0, out
    assert _export_scope(exported) == [ACME, COBRA], out

    with patch("codebase_rag.cli_runtime.connect_memgraph", return_value=ingestor):
        res = ClickRunner().invoke(
            graph_cli, ["resolve", "f", "-p", ACME, "--repo-path", str(checkout)]
        )
        assert res.exit_code == 0, res.output
        assert json.loads(res.stdout) == [], res.output

    with patch("codebase_rag.cli.load_parsers", return_value=({}, {})):
        chk = CliRunner().invoke(
            app, ["check", "-p", "ghost", "--repo-path", str(checkout)]
        )
        assert chk.exit_code == 1
        assert chk.stderr == cs.CHECK_NOT_INDEXED.format(project="ghost") + "\n"

    for command in (
        ["dead-code"],
        ["duplicates"],
        ["stats"],
        ["export"],
        ["delete-project"],
        ["check"],
        ["rename"],
        ["context"],
        ["graph", "resolve"],
        ["edits", "undo"],
    ):
        code, out = _run(["help", *command])
        assert code == 0, (command, out)
        assert "--project" in out, (command, out)
        assert re.search(r"(?<![\w-])-p\b", out), (command, out)
        assert "--project-name" not in out, (command, out)
        assert "--name" not in out, (command, out)


def test_refusals_suggest_close_matches(
    tmp_path: Path,
    click_project: str,
    roots: dict[str, str | None],
    ingestor: MagicMock,
    dead_code_scan: MagicMock,
    duplicates_scan: MagicMock,
    embeddings: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    elsewhere = tmp_path / "elsewhere" / "click"
    elsewhere.mkdir(parents=True)
    monkeypatch.chdir(elsewhere)
    code, out = _run(["dead-code"])
    assert code == 1
    assert f"No project is indexed for {elsewhere.resolve()}" in out
    assert f"Did you mean: {click_project}" in out
    assert ACME not in out
    dead_code_scan.assert_not_called()

    code, out = _run(["duplicates", "-p", "click"])
    assert code == 1
    assert "Project 'click' is not indexed" in out
    assert f"Did you mean: {click_project}" in out
    assert ACME not in out
    duplicates_scan.assert_not_called()

    named = tmp_path / "shop-checkout"
    named.mkdir()
    roots["shop"] = str(named)
    code, out = _run(["delete-project", "--repo-path", str(named)])
    assert code == 1
    assert f"No project is indexed for {named.resolve()}" in out
    assert "Did you mean: shop" in out
    ingestor.delete_project.assert_not_called()
    embeddings.assert_not_called()

    typo = click_project[:-1] + ("1" if click_project[-1] != "1" else "2")
    code, out = _run(["stats", "-p", typo])
    assert code == 1
    assert f"Not indexed: {typo}." in out
    assert f"Did you mean: {click_project}" in out
    assert ACME not in out
    assert _stats_scope(ingestor) is None


def test_explicit_precedence_and_conflicting_aliases(
    tmp_path: Path,
    checkout: Path,
    ingestor: MagicMock,
    dead_code_scan: MagicMock,
    duplicates_scan: MagicMock,
    embeddings: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(checkout)
    code, out = _run(["dead-code", "-p", COBRA])
    assert code == 0, out
    assert _scanned(dead_code_scan) == COBRA, out

    code, out = _run(["delete-project", "-p", COBRA, "--repo-path", str(checkout)])
    assert code == 0, out
    ingestor.delete_project.assert_called_once_with(COBRA)

    unindexed = tmp_path / "unindexed"
    unindexed.mkdir()
    code, out = _run(["duplicates", "--repo-path", str(unindexed)])
    assert code == 1
    assert f"No project is indexed for {unindexed.resolve()}" in out
    duplicates_scan.assert_not_called()

    for command, alias in (
        (["dead-code"], "-n"),
        (["duplicates"], "--project-name"),
        (["delete-project"], "--name"),
    ):
        ingestor.connect.reset_mock()
        code, out = _run([*command, "-p", ACME, alias, COBRA])
        assert code == 1
        assert ACME in out
        assert COBRA in out
        ingestor.connect.assert_not_called()


def test_legacy_option_spellings_and_same_name_compatibility(
    ingestor: MagicMock,
    dead_code_scan: MagicMock,
    duplicates_scan: MagicMock,
    exported: MagicMock,
    embeddings: MagicMock,
    tmp_path: Path,
) -> None:
    for flag in ("-n", "--project-name"):
        dead_code_scan.reset_mock()
        duplicates_scan.reset_mock()
        assert _run(["dead-code", flag, ACME])[0] == 0
        assert _scanned(dead_code_scan) == ACME
        assert _run(["duplicates", flag, ACME])[0] == 0
        assert _scanned(duplicates_scan) == ACME

    assert _run(["stats", "-n", ACME, "--project-name", COBRA, "-p", ACME])[0] == 0
    assert _stats_scope(ingestor) == [ACME, COBRA]

    assert _run(["export", "-o", str(tmp_path / "g.json"), "-n", ACME])[0] == 0
    assert _export_scope(exported) == [ACME]

    for flag in ("-n", "--name"):
        ingestor.delete_project.reset_mock()
        assert _run(["delete-project", flag, ACME])[0] == 0
        ingestor.delete_project.assert_called_once_with(ACME)

    dead_code_scan.reset_mock()
    assert _run(["dead-code", "-p", ACME, "-n", ACME])[0] == 0
    assert _scanned(dead_code_scan) == ACME


def test_outside_any_indexed_repo_rules(
    tmp_path: Path,
    checkout: Path,
    roots: dict[str, str | None],
    ingestor: MagicMock,
    dead_code_scan: MagicMock,
    duplicates_scan: MagicMock,
    exported: MagicMock,
    embeddings: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    outside = tmp_path / "scratch"
    outside.mkdir()
    monkeypatch.chdir(outside)

    code, out = _run(["duplicates"])
    assert code == 1
    assert f"No project is indexed for {outside.resolve()}" in out
    assert ACME in out
    assert COBRA in out
    duplicates_scan.assert_not_called()

    stats_code, stats_out = _run(["stats"])
    export_code, export_out = _run(["export", "-o", str(tmp_path / "g.json")])
    assert stats_code == 0, stats_out
    assert _stats_scope(ingestor) is None, stats_out
    assert export_code == 0, export_out
    assert _export_scope(exported) == [], export_out

    roots.clear()
    code, out = _run(["dead-code"])
    assert code == 1
    assert "cgr start --update-graph" in out
    dead_code_scan.assert_not_called()

    roots[ACME] = "/srv/acme"
    code, out = _run(["dead-code", "--repo-path", str(outside)])
    assert code == 1
    dead_code_scan.assert_not_called()

    code, out = _run(["dead-code"])
    assert code == 0, out
    assert _scanned(dead_code_scan) == ACME, out

    monkeypatch.chdir(checkout)
    ingestor.connect.reset_mock()
    code, out = _run(["delete-project"])
    assert code == 1
    assert "--project" in out
    ingestor.connect.assert_not_called()
    ingestor.delete_project.assert_not_called()


async def test_mcp_scoping_unchanged(
    checkout: Path, ingestor: MagicMock, click_project: str
) -> None:
    def _prefixes() -> set[str]:
        return {
            str(call.args[1][cs.KEY_PROJECT_PREFIX])
            for call in ingestor.fetch_all.call_args_list
            if len(call.args) > 1
            and isinstance(call.args[1], dict)
            and cs.KEY_PROJECT_PREFIX in call.args[1]
        }

    with patch("codebase_rag.mcp.tools.load_parsers", return_value=({}, {})):
        registry = MCPToolsRegistry(
            project_root=str(checkout), ingestor=ingestor, cypher_gen=MagicMock()
        )
        assert await registry.resolve("f") == []
        assert _prefixes() == {f"{click_project}{cs.SEPARATOR_DOT}"}

        ingestor.fetch_all.reset_mock()
        assert await registry.resolve("f", project=ACME) == []
        assert _prefixes() == {f"{ACME}{cs.SEPARATOR_DOT}"}
