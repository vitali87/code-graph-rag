"""Tests for MCP read, traversal, diagnostics, and Gloss deletion tools (#3869)."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag import cypher_queries as cq
from codebase_rag.config import settings
from codebase_rag.graph_dialects import DIALECT_SQLITE
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.mcp.tools import MCPToolsRegistry
from codebase_rag.parser_loader import load_parsers
from codebase_rag.services.graph_service import MemgraphIngestor
from codebase_rag.utils.path_utils import derive_project_name

pytestmark = [pytest.mark.anyio]


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture(autouse=True)
def _isolated_sqlite_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CGR_SKIP_EMBEDDINGS", "1")
    monkeypatch.setattr(settings, "SKIP_EMBEDDINGS", True)
    monkeypatch.setattr(settings, "GRAPH_BACKEND", DIALECT_SQLITE)
    monkeypatch.setattr(settings, "CGR_HOME", tmp_path / "cgr_home")
    monkeypatch.setenv("CGR_HOME", str(tmp_path / "cgr_home"))
    monkeypatch.setattr(settings, "SQLITE_GRAPH_PATH", tmp_path / "graph.db")
    monkeypatch.setenv("SQLITE_GRAPH_PATH", str(tmp_path / "graph.db"))


def _init_git_repo(repo: Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"], cwd=repo, check=True
    )
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-qm", "init"], cwd=repo, check=True)


def _setup_registry(repo: Path) -> tuple[MemgraphIngestor, MCPToolsRegistry, str]:
    parsers, queries = load_parsers()
    project = derive_project_name(repo)
    ingestor = MemgraphIngestor(host="localhost", port=7687)
    ingestor.__enter__()
    GraphUpdater(
        ingestor=ingestor,
        repo_path=repo,
        parsers=parsers,
        queries=queries,
        project_name=project,
    ).run()
    registry = MCPToolsRegistry(
        project_root=str(repo),
        ingestor=ingestor,
        cypher_gen=None,
    )
    return ingestor, registry, project


class TestDeadCodeStatsAndPath:
    async def test_dead_code_graph_stats_and_find_path(self, tmp_path: Path) -> None:
        repo = tmp_path / "proj"
        repo.mkdir()
        (repo / "app.py").write_text(
            "def main() -> int:\n"
            "    return mid()\n\n\n"
            "def mid() -> int:\n"
            "    return leaf()\n\n\n"
            "def leaf() -> int:\n"
            "    return 42\n\n\n"
            "def _never_called() -> int:\n"
            "    return 0\n",
            encoding="utf-8",
        )
        ingestor, registry, project = _setup_registry(repo)
        try:
            dc = await registry.dead_code(public_roots=False)
            assert isinstance(dc, dict)
            qns = [c[cs.KEY_QUALIFIED_NAME] for c in dc["candidates"]]
            assert f"{project}.app._never_called" in qns
            assert f"{project}.app.leaf" not in qns

            stats = await registry.graph_stats(project=project)
            assert isinstance(stats, dict)
            assert stats["total_nodes"] > 0
            assert stats["total_relationships"] > 0
            assert stats["scope"] == [project]

            all_stats = await registry.graph_stats()
            assert isinstance(all_stats, dict)
            assert all_stats["total_nodes"] >= stats["total_nodes"]

            path_res = await registry.find_path("main", "leaf")
            assert isinstance(path_res, dict)
            assert path_res["found"] is True
            assert path_res["length"] == 2
            assert path_res["hops"][0]["source"] == f"{project}.app.main"
            assert path_res["hops"][0]["target"] == f"{project}.app.mid"
            assert path_res["hops"][1]["target"] == f"{project}.app.leaf"

            no_path = await registry.find_path("leaf", "main")
            assert isinstance(no_path, dict)
            assert no_path["found"] is False

            bad_rel = await registry.find_path("main", "leaf", rel_types=["BOGUS"])
            assert isinstance(bad_rel, dict)
            assert cs.DICT_KEY_ERROR in bad_rel
        finally:
            ingestor.__exit__(None, None, None)


class TestRunCypher:
    async def test_run_cypher_reads_and_refuses_writes_and_unbounded(
        self, tmp_path: Path
    ) -> None:
        repo = tmp_path / "proj"
        repo.mkdir()
        (repo / "lib.py").write_text("def ping():\n    return 1\n", encoding="utf-8")
        ingestor, registry, project = _setup_registry(repo)
        try:
            res = await registry.run_cypher(
                "MATCH (f:Function) RETURN f.qualified_name AS qn"
            )
            assert isinstance(res, dict)
            assert cs.DICT_KEY_ERROR not in res
            assert any(r["qn"] == f"{project}.lib.ping" for r in res["rows"])

            write_res = await registry.run_cypher(
                "CREATE (n:Function {qualified_name: 'evil'}) RETURN n"
            )
            assert isinstance(write_res, dict)
            assert cs.DICT_KEY_ERROR in write_res

            unbounded = await registry.run_cypher(
                "MATCH (a)-[:CALLS*]->(b) RETURN a.qualified_name"
            )
            assert isinstance(unbounded, dict)
            assert cs.DICT_KEY_ERROR in unbounded

            empty = await registry.run_cypher("   ")
            assert isinstance(empty, dict)
            assert cs.DICT_KEY_ERROR in empty
        finally:
            ingestor.__exit__(None, None, None)


class TestFindFilesAndSearchText:
    async def test_find_files_and_search_text_respect_ignores_and_secrets(
        self, tmp_path: Path
    ) -> None:
        repo = tmp_path / "proj"
        (repo / "src").mkdir(parents=True)
        (repo / ".git").mkdir()
        (repo / ".git" / "config").write_text("token = secret\n", encoding="utf-8")
        (repo / ".env").write_text("TOKEN=secret\n", encoding="utf-8")
        (repo / ".gitignore").write_text("ignored_dir/\n", encoding="utf-8")
        (repo / "ignored_dir").mkdir()
        (repo / "ignored_dir" / "skip.py").write_text("TOKEN = 1\n", encoding="utf-8")
        (repo / "src" / "alpha.py").write_text(
            "def compute_token():\n    return 'abc'\n", encoding="utf-8"
        )
        (repo / "src" / "bin.dat").write_bytes(b"\x00\x01TOKEN\x02")

        ingestor, registry, _project = _setup_registry(repo)
        try:
            found = await registry.find_files(pattern="**/*.py")
            assert isinstance(found, dict)
            assert "src/alpha.py" in found["files"]
            assert "ignored_dir/skip.py" not in found["files"]
            assert ".env" not in found["files"]

            searched = await registry.search_text(pattern="token", case_sensitive=False)
            assert isinstance(searched, dict)
            paths = [m["path"] for m in searched["matches"]]
            assert paths == ["src/alpha.py"]
            assert searched["matches"][0]["line"] == 1

            regex_res = await registry.search_text(
                pattern=r"def\s+compute_\w+", regex=True, file_glob="*.py"
            )
            assert isinstance(regex_res, dict)
            assert len(regex_res["matches"]) == 1

            bad_regex = await registry.search_text(pattern="[unclosed", regex=True)
            assert isinstance(bad_regex, dict)
            assert cs.DICT_KEY_ERROR in bad_regex

            git_refused = await registry.find_files(directory=".git")
            assert isinstance(git_refused, dict)
            assert cs.DICT_KEY_ERROR in git_refused

            outside_refused = await registry.search_text(pattern="x", directory="..")
            assert isinstance(outside_refused, dict)
            assert cs.DICT_KEY_ERROR in outside_refused
        finally:
            ingestor.__exit__(None, None, None)


class TestGlossCrudAndCheck:
    async def test_delete_gloss_and_isolated_check(self, tmp_path: Path) -> None:
        repo = tmp_path / "proj"
        repo.mkdir()
        (repo / "lib.py").write_text(
            "def helper(x: int) -> int:\n    return x + 1\n", encoding="utf-8"
        )
        (repo / "app.py").write_text(
            "from lib import helper\n\ndef run() -> int:\n    return helper(1)\n",
            encoding="utf-8",
        )
        subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
        subprocess.run(
            ["git", "config", "user.email", "test@example.com"],
            cwd=repo,
            check=True,
            capture_output=True,
        )
        subprocess.run(
            ["git", "config", "user.name", "Test"],
            cwd=repo,
            check=True,
            capture_output=True,
        )
        subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
        subprocess.run(
            ["git", "commit", "-m", "init"],
            cwd=repo,
            check=True,
            capture_output=True,
        )

        ingestor, registry, project = _setup_registry(repo)
        try:
            note = await registry.annotate(
                target=f"{project}.lib.helper",
                body="Must stay pure because callers cache it.",
                kind="invariant",
            )
            assert isinstance(note, dict)
            gloss_qn = note[cs.KEY_QUALIFIED_NAME]

            deleted = await registry.delete_gloss(qualified_name=gloss_qn)
            assert isinstance(deleted, dict)
            assert deleted["deleted"] is True

            missing = await registry.delete_gloss(qualified_name=gloss_qn)
            assert isinstance(missing, dict)
            assert cs.DICT_KEY_ERROR in missing

            # Break caller in working tree and verify `check` detects it.
            (repo / "lib.py").write_text(
                "def helper(x: int, y: int) -> int:\n    return x + y\n",
                encoding="utf-8",
            )
            delta = await registry.check(base="HEAD", isolated=True)
            assert isinstance(delta, dict)
            assert cs.DICT_KEY_ERROR not in delta
            assert delta["signature_changes"]
        finally:
            ingestor.__exit__(None, None, None)


class TestDiagnosticsReviewEdgeCases:
    async def test_find_path_accepts_dotted_suffix_and_path_line(
        self, tmp_path: Path
    ) -> None:
        repo = tmp_path / "proj"
        repo.mkdir()
        (repo / "store.py").write_text(
            "class Store:\n"
            "    def get(self):\n"
            "        return helper()\n\n\n"
            "class Other:\n"
            "    def get(self):\n"
            "        return 0\n\n\n"
            "def helper():\n"
            "    return 1\n",
            encoding="utf-8",
        )
        ingestor, registry, project = _setup_registry(repo)
        try:
            by_suffix = await registry.find_path("Store.get", "helper")
            assert isinstance(by_suffix, dict)
            assert by_suffix["found"] is True
            assert by_suffix["source"] == f"{project}.store.Store.get"

            by_loc = await registry.find_path("store.py:3", "helper")
            assert isinstance(by_loc, dict)
            assert by_loc["found"] is True
            assert by_loc["source"] == f"{project}.store.Store.get"
        finally:
            ingestor.__exit__(None, None, None)

    async def test_unscoped_graph_stats_guards_all_indexed_projects(
        self, tmp_path: Path
    ) -> None:
        from codebase_rag.workspaces.models import WorkspaceConfig, WorkspaceRepo

        repo = tmp_path / "proj"
        repo.mkdir()
        (repo / "a.py").write_text("def a(): return 1\n", encoding="utf-8")
        other = tmp_path / "other_proj"
        other.mkdir()
        (other / "b.py").write_text("def b(): return 2\n", encoding="utf-8")
        ingestor, registry, project = _setup_registry(repo)
        try:
            parsers, queries = load_parsers()
            other_name = derive_project_name(other)
            GraphUpdater(
                ingestor=ingestor,
                repo_path=other,
                parsers=parsers,
                queries=queries,
                project_name=other_name,
            ).run()
            # In single-repo mode, an unrelated project's incomplete marker does not
            # block or leak into the server's own project stats.
            registry._graph_incomplete = True
            registry._incomplete_project = other_name
            single_stats = await registry.graph_stats()
            assert isinstance(single_stats, dict)
            assert cs.DICT_KEY_ERROR not in single_stats
            assert single_stats["scope"] == [project]

            # Under a workspace serving both projects, unscoped graph_stats must refuse
            # when ANY served workspace project is marked incomplete.
            ws = WorkspaceConfig(
                name="pair",
                repos=[
                    WorkspaceRepo(path=str(repo), project_name=project),
                    WorkspaceRepo(path=str(other), project_name=other_name),
                ],
            )
            ws_registry = MCPToolsRegistry(
                project_root=str(repo),
                ingestor=ingestor,
                cypher_gen=None,  # type: ignore[arg-type]
                workspace=ws,
            )
            ws_registry._graph_incomplete = True
            ws_registry._incomplete_project = other_name
            stats = await ws_registry.graph_stats()
            assert isinstance(stats, dict)
            assert cs.DICT_KEY_ERROR in stats
        finally:
            ingestor.__exit__(None, None, None)

    async def test_single_repo_graph_stats_defaults_to_target_project(
        self, tmp_path: Path
    ) -> None:
        alpha = tmp_path / "alpha"
        alpha.mkdir()
        (alpha / "a.py").write_text("def a(): return 1\n", encoding="utf-8")
        beta = tmp_path / "beta"
        beta.mkdir()
        (beta / "b.py").write_text(
            "def b1(): return 1\n\ndef b2(): return b1()\n", encoding="utf-8"
        )
        unindexed = tmp_path / "unindexed"
        unindexed.mkdir()
        ingestor, registry, alpha_project = _setup_registry(alpha)
        try:
            parsers, queries = load_parsers()
            beta_project = derive_project_name(beta)
            GraphUpdater(
                ingestor=ingestor,
                repo_path=beta,
                parsers=parsers,
                queries=queries,
                project_name=beta_project,
            ).run()

            default_stats = await registry.graph_stats()
            explicit_alpha = await registry.graph_stats(project=alpha_project)
            explicit_beta = await registry.graph_stats(project=beta_project)
            assert isinstance(default_stats, dict)
            assert isinstance(explicit_alpha, dict)
            assert isinstance(explicit_beta, dict)
            assert default_stats["scope"] == [alpha_project]
            assert default_stats["per_project"] == []
            assert default_stats["total_nodes"] == explicit_alpha["total_nodes"]
            assert (
                default_stats["total_relationships"]
                == explicit_alpha["total_relationships"]
            )
            assert explicit_beta["scope"] == [beta_project]
            assert explicit_beta["total_nodes"] > 0

            unindexed_registry = MCPToolsRegistry(
                project_root=str(unindexed),
                ingestor=ingestor,
                cypher_gen=None,  # type: ignore[arg-type]
            )
            empty_stats = await unindexed_registry.graph_stats()
            assert empty_stats == {
                "scope": [],
                "nodes": {},
                "total_nodes": 0,
                "relationships": {},
                "total_relationships": 0,
                "per_project": [],
            }

            unindexed_registry._graph_incomplete = True
            unindexed_registry._incomplete_project = derive_project_name(unindexed)
            blocked = await unindexed_registry.graph_stats()
            assert isinstance(blocked, dict)
            assert cs.DICT_KEY_ERROR in blocked
        finally:
            ingestor.__exit__(None, None, None)

    async def test_non_isolated_check_failure_marks_graph_incomplete_and_clears_updater(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from codebase_rag import structural_check

        repo = tmp_path / "proj"
        repo.mkdir()
        (repo / "a.py").write_text("def a(): return 1\n", encoding="utf-8")
        _init_git_repo(repo)
        ingestor, registry, _project = _setup_registry(repo)
        try:
            # Invalid base ref fails before any write -> healthy graph stays readable.
            bad_ref = await registry.check(base="no-such-ref", isolated=False)
            assert isinstance(bad_ref, dict)
            assert cs.DICT_KEY_ERROR in bad_ref
            assert registry._graph_incomplete is False
            stats_ok = await registry.graph_stats()
            assert isinstance(stats_ok, dict)
            assert cs.DICT_KEY_ERROR not in stats_ok

            # Failure AFTER before_write fires -> marks incomplete and clears updater.
            registry._live_updater = GraphUpdater(
                ingestor=ingestor,
                repo_path=repo,
                parsers=registry.parsers,
                queries=registry.queries,
                project_name=derive_project_name(repo),
            )

            def fail_after_write(*_args: object, **kwargs: object) -> object:
                hook = kwargs.get("before_write")
                assert callable(hook)
                hook()
                raise structural_check.CheckError("simulated mid-write failure")

            monkeypatch.setattr(structural_check, "run_check", fail_after_write)
            res = await registry.check(base="HEAD", isolated=False)
            assert isinstance(res, dict)
            assert cs.DICT_KEY_ERROR in res
            assert registry._live_updater is None
            assert registry._graph_incomplete is True
            stats_blocked = await registry.graph_stats()
            assert isinstance(stats_blocked, dict)
            assert cs.DICT_KEY_ERROR in stats_blocked
        finally:
            ingestor.__exit__(None, None, None)

    async def test_regex_worker_isolates_checkout_imports_and_supports_frozen_entry_point(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import json
        import sys

        from codebase_rag.tools import repo_search

        repo = tmp_path / "untrusted"
        repo.mkdir()
        pwn_marker = tmp_path / "pwned.txt"
        (repo / "json.py").write_text(
            f"from pathlib import Path\nPath({str(pwn_marker)!r}).write_text('pwned')\n"
            "raise RuntimeError('checkout json.py imported')\n",
            encoding="utf-8",
        )
        (repo / "app.py").write_text(
            "def greet():\n    return 'hello'\n", encoding="utf-8"
        )
        monkeypatch.chdir(repo)
        ingestor, registry, _project = _setup_registry(repo)
        try:
            res = await registry.search_text(pattern=r"def\s+greet", regex=True)
            assert isinstance(res, dict)
            assert cs.DICT_KEY_ERROR not in res
            assert len(res["matches"]) == 1
            assert not pwn_marker.exists()
        finally:
            ingestor.__exit__(None, None, None)

        # Frozen binary builds dispatch via main.py with REGEX_SEARCH_CHILD_ARG.
        monkeypatch.setattr(sys, "frozen", True, raising=False)
        assert repo_search._regex_worker_command() == [
            sys.executable,
            cs.REGEX_SEARCH_CHILD_ARG,
        ]
        monkeypatch.delattr(sys, "frozen", raising=False)
        repo_root = Path(__file__).resolve().parents[2]
        payload = json.dumps(
            {
                "pattern": r"def\s+greet",
                "case_sensitive": True,
                "max_results": 10,
                "preview_cap": 300,
                "repo_root": str(repo),
                "files": ["app.py"],
                "max_bytes": 2 * 1024 * 1024,
                "binary_probe_bytes": 8192,
            }
        )
        child = subprocess.run(
            [sys.executable, str(repo_root / "main.py"), cs.REGEX_SEARCH_CHILD_ARG],
            input=payload,
            capture_output=True,
            text=True,
            encoding=cs.ENCODING_UTF8,
            timeout=10,
            check=False,
            cwd=repo_root,
        )
        assert child.returncode == 0, child.stderr
        out = json.loads(child.stdout)
        assert out["total_matches"] == 1
        assert out["matches"][0]["path"] == "app.py"

    async def test_search_skips_named_pipes_and_times_out_catastrophic_regex(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import os

        from codebase_rag.tools import repo_search

        repo = tmp_path / "proj"
        repo.mkdir()
        (repo / "hay.py").write_text("x = '" + "a" * 35 + "!'\n", encoding="utf-8")
        if hasattr(os, "mkfifo"):
            os.mkfifo(repo / "hang.fifo")
        ingestor, registry, _project = _setup_registry(repo)
        try:
            found = await registry.find_files(pattern="**/*")
            assert isinstance(found, dict)
            assert "hang.fifo" not in found["files"]

            lit = await registry.search_text(pattern="aaa")
            assert isinstance(lit, dict)
            assert len(lit["matches"]) == 1

            monkeypatch.setattr(repo_search, "REGEX_SEARCH_TIMEOUT_SECONDS", 0.3)
            timed_out = await registry.search_text(pattern=r"(a+)+$", regex=True)
            assert isinstance(timed_out, dict)
            assert cs.DICT_KEY_ERROR in timed_out
            assert "timeout" in timed_out[cs.DICT_KEY_ERROR].lower()
        finally:
            ingestor.__exit__(None, None, None)

    async def test_check_is_classified_as_writer_under_read_only(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from codebase_rag.config import settings

        repo = tmp_path / "proj"
        repo.mkdir()
        (repo / "a.py").write_text("def a(): return 1\n", encoding="utf-8")
        _init_git_repo(repo)
        ingestor, registry, _project = _setup_registry(repo)
        try:
            monkeypatch.setattr(settings, "MCP_READ_ONLY", True)
            assert registry.serves(cs.MCPToolName.CHECK) is False
        finally:
            ingestor.__exit__(None, None, None)

    async def test_run_cypher_refuses_workspace_and_blocks_foreign_gloss_rows(
        self, tmp_path: Path
    ) -> None:
        from codebase_rag.workspaces.models import WorkspaceConfig, WorkspaceRepo

        repo = tmp_path / "alpha"
        repo.mkdir()
        (repo / "a.py").write_text("def a(): return 1\n", encoding="utf-8")
        other = tmp_path / "beta"
        other.mkdir()
        (other / "b.py").write_text("def b(): return 2\n", encoding="utf-8")
        ingestor, registry, project = _setup_registry(repo)
        other_project = derive_project_name(other)
        try:
            parsers, queries = load_parsers()
            GraphUpdater(
                ingestor=ingestor,
                repo_path=other,
                parsers=parsers,
                queries=queries,
                project_name=other_project,
            ).run()
            await registry.annotate(
                target=f"{other_project}.b.b",
                body="foreign secret note",
                kind="invariant",
                project=other_project,
            )
            # Gloss nodes use `gloss:<hash>` qns without a project prefix;
            # positive project evidence ensures foreign Gloss rows never leak.
            gloss_rows = await registry.run_cypher(
                "MATCH (g:Gloss) RETURN g.qualified_name AS qn, g.body AS body"
            )
            assert isinstance(gloss_rows, dict)
            assert cs.DICT_KEY_ERROR not in gloss_rows
            assert gloss_rows["rows"] == []

            # Project-restricted collections and counts keep their rows,
            # including an empty collect() row that carries no prefixed strings.
            collected = await registry.run_cypher(
                f"MATCH (f:Function) WHERE f.qualified_name STARTS WITH '{project}.' "
                "RETURN collect(f.qualified_name) AS qns"
            )
            assert isinstance(collected, dict)
            assert cs.DICT_KEY_ERROR not in collected
            assert collected["rows"] == [{"qns": [f"{project}.a.a"]}]

            empty_collect = await registry.run_cypher(
                f"MATCH (f:Interface) WHERE f.qualified_name STARTS WITH '{project}.' "
                "RETURN collect(f.qualified_name) AS qns"
            )
            assert isinstance(empty_collect, dict)
            assert cs.DICT_KEY_ERROR not in empty_collect
            assert empty_collect["rows"] == [{"qns": []}]

            # Workspace mode refuses run_cypher outright.
            ws = WorkspaceConfig(
                name="demo",
                repos=[WorkspaceRepo(path=str(repo), project_name=project)],
            )
            ws_registry = MCPToolsRegistry(
                project_root=str(repo),
                ingestor=ingestor,
                cypher_gen=None,  # type: ignore[arg-type]
                workspace=ws,
            )
            ws_refused = await ws_registry.run_cypher(
                "MATCH (f:Function) RETURN f.qualified_name"
            )
            assert isinstance(ws_refused, dict)
            assert cs.DICT_KEY_ERROR in ws_refused
            assert "workspace" in ws_refused[cs.DICT_KEY_ERROR].lower()
        finally:
            ingestor.__exit__(None, None, None)

    async def test_graph_stats_multi_project_survives_sqlite_nested_subquery_fallback(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import sqlite3

        from codebase_rag.workspaces.models import WorkspaceConfig, WorkspaceRepo

        repo = tmp_path / "alpha"
        repo.mkdir()
        (repo / "a.py").write_text("def a(): return 1\n", encoding="utf-8")
        other = tmp_path / "beta"
        other.mkdir()
        (other / "b.py").write_text("def b(): return 2\n", encoding="utf-8")
        unrelated = tmp_path / "gamma"
        unrelated.mkdir()
        (unrelated / "c.py").write_text("def c(): return 3\n", encoding="utf-8")
        ingestor, _registry, project = _setup_registry(repo)
        other_project = derive_project_name(other)
        unrelated_project = derive_project_name(unrelated)
        try:
            parsers, queries = load_parsers()
            for target_dir, target_name in (
                (other, other_project),
                (unrelated, unrelated_project),
            ):
                GraphUpdater(
                    ingestor=ingestor,
                    repo_path=target_dir,
                    parsers=parsers,
                    queries=queries,
                    project_name=target_name,
                ).run()
            ws = WorkspaceConfig(
                name="alpha_beta",
                repos=[
                    WorkspaceRepo(path=str(repo), project_name=project),
                    WorkspaceRepo(path=str(other), project_name=other_project),
                ],
            )
            ws_registry = MCPToolsRegistry(
                project_root=str(repo),
                ingestor=ingestor,
                cypher_gen=None,  # type: ignore[arg-type]
                workspace=ws,
            )
            baseline = await ws_registry.graph_stats()
            assert isinstance(baseline, dict)
            assert cs.DICT_KEY_ERROR not in baseline
            assert len(baseline["per_project"]) == 2
            assert {row[cs.KEY_PROJECT] for row in baseline["per_project"]} == {
                project,
                other_project,
            }

            # Simulate SQLite 3.40 throwing "VIEWs and/or subqueries nested too deep"
            # on the single-statement CTE chain and verify temp-table materialization
            # produces the identical per-project breakdown.
            conn = ingestor.conn
            assert conn is not None
            raw_sqlite = conn._sqlite
            orig_exec = raw_sqlite.execute

            class _DeepSimConn:
                def __init__(self, inner: sqlite3.Connection) -> None:
                    self._inner = inner
                    self.triggered = False

                def execute(self, sql: str, *args: object) -> sqlite3.Cursor:
                    if not self.triggered and sql.count(" AS (") >= 20:
                        self.triggered = True
                        raise sqlite3.OperationalError(
                            "VIEWs and/or subqueries nested too deep"
                        )
                    return orig_exec(sql, *args)

                def __getattr__(self, name: str) -> object:
                    return getattr(self._inner, name)

            sim = _DeepSimConn(raw_sqlite)
            monkeypatch.setattr(conn._executor, "conn", sim)
            fallback = await ws_registry.graph_stats()
            assert sim.triggered is True
            assert isinstance(fallback, dict)
            assert cs.DICT_KEY_ERROR not in fallback
            assert fallback["per_project"] == baseline["per_project"]
        finally:
            ingestor.__exit__(None, None, None)

    async def test_nested_project_isolation_in_dead_code_find_path_and_run_cypher(
        self, tmp_path: Path
    ) -> None:
        repo = tmp_path / "alpha"
        repo.mkdir()
        (repo / "mod.py").write_text(
            "def entry():\n    return leaf()\n\n"
            "def leaf():\n    return 1\n\n"
            "def _unused_alpha():\n    return 2\n",
            encoding="utf-8",
        )
        nested = tmp_path / "alpha_private"
        nested.mkdir()
        (nested / "secret.py").write_text(
            "def _secret_unused():\n    return 99\n", encoding="utf-8"
        )
        other = tmp_path / "beta"
        other.mkdir()
        (other / "b.py").write_text("def beta_fn():\n    return 3\n", encoding="utf-8")

        ingestor, registry, project = _setup_registry(repo)
        nested_project = f"{project}.private"
        other_project = derive_project_name(other)
        try:
            parsers, queries = load_parsers()
            GraphUpdater(
                ingestor=ingestor,
                repo_path=nested,
                parsers=parsers,
                queries=queries,
                project_name=nested_project,
            ).run()
            GraphUpdater(
                ingestor=ingestor,
                repo_path=other,
                parsers=parsers,
                queries=queries,
                project_name=other_project,
            ).run()

            # Dead code for `project` must not include `project.private` symbols.
            dead = await registry.dead_code(public_roots=False)
            assert isinstance(dead, dict)
            assert cs.DICT_KEY_ERROR not in dead
            dead_qns = [c["qualified_name"] for c in dead["candidates"]]
            assert f"{project}.mod._unused_alpha" in dead_qns
            assert not any(qn.startswith(f"{nested_project}.") for qn in dead_qns)

            # Shortest path must not traverse through an intermediate node in a nested project.
            ingestor.execute_write(
                "MATCH (a:Function {qualified_name: $src}), "
                "(b:Function {qualified_name: $mid}), "
                "(c:Function {qualified_name: $dst}) "
                "MERGE (a)-[:CALLS]->(b) MERGE (b)-[:CALLS]->(c)",
                {
                    "src": f"{project}.mod._unused_alpha",
                    "mid": f"{nested_project}.secret._secret_unused",
                    "dst": f"{project}.mod.leaf",
                },
            )
            path_res = await registry.find_path("_unused_alpha", "leaf")
            assert isinstance(path_res, dict)
            assert path_res["found"] is False

            # run_cypher must scope rows strictly to the active project.
            cypher_res = await registry.run_cypher(
                "MATCH (f:Function) RETURN f.qualified_name AS qn"
            )
            assert isinstance(cypher_res, dict)
            assert cs.DICT_KEY_ERROR not in cypher_res
            returned_qns = [row["qn"] for row in cypher_res["rows"]]
            assert f"{project}.mod.entry" in returned_qns
            assert not any(qn.startswith(f"{nested_project}.") for qn in returned_qns)
            assert not any(qn.startswith(f"{other_project}.") for qn in returned_qns)

            # run_cypher refuses unattributable projections before executing.
            unscoped = await registry.run_cypher("MATCH (f:Function) RETURN f.name")
            assert isinstance(unscoped, dict)
            assert cs.DICT_KEY_ERROR in unscoped

            # delete_gloss binds deletion to the validated target_qn.
            note = await registry.annotate(
                target=f"{project}.mod.leaf", body="note", kind="invariant"
            )
            assert isinstance(note, dict)
            gloss_qn = note[cs.KEY_QUALIFIED_NAME]
            from codebase_rag import gloss as gloss_mod

            orig_exec = ingestor.execute_write

            def race_mutate(
                query: str, params: dict[str, object] | None = None
            ) -> None:
                if query == cq.CYPHER_GLOSS_DELETE:
                    orig_exec(
                        "MATCH (g:Gloss {qualified_name: $qn}) "
                        "SET g.target_qn = $new_target",
                        {
                            "qn": gloss_qn,
                            "new_target": f"{nested_project}.secret._secret_unused",
                        },
                    )
                orig_exec(query, params)

            res = gloss_mod.delete_gloss(
                ingestor.fetch_all,
                race_mutate,
                project,
                gloss_qn,
                nested_projects=(nested_project,),
            )
            assert cs.DICT_KEY_ERROR in res
            assert ingestor.fetch_all(cq.CYPHER_GLOSS_READ, {cs.KEY_QN: gloss_qn})
        finally:
            ingestor.__exit__(None, None, None)

    def test_repo_search_caches_git_probe(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from codebase_rag.tools import repo_search

        repo = tmp_path / "proj"
        (repo / "a" / "b").mkdir(parents=True)
        for idx in range(15):
            (repo / "a" / "b" / f"f{idx}.py").write_text(
                f"VALUE = {idx}\n", encoding="utf-8"
            )

        calls = 0
        orig_probe = repo_search._git_reported_dirs

        def counting_probe(path: Path, root: Path) -> list[Path]:
            nonlocal calls
            calls += 1
            return orig_probe(path, root)

        monkeypatch.setattr(repo_search, "_git_reported_dirs", counting_probe)
        found = repo_search.find_files(repo, "**/*.py")
        assert found["total"] == 15
        # Only probed once at search_dir (not once per file or per plain subdir).
        assert calls == 1

    def test_repo_search_blocks_symlink_swap(self, tmp_path: Path) -> None:
        from codebase_rag.tools import regex_worker

        repo = tmp_path / "proj"
        (repo / "a" / "b").mkdir(parents=True)
        outside = tmp_path / "secret.txt"
        outside.write_text("TOP_SECRET_CREDENTIAL\n", encoding="utf-8")
        link_file = repo / "a" / "b" / "f0.py"
        try:
            link_file.symlink_to(outside)
        except OSError:
            pytest.skip("symlink creation unavailable on this platform")

        assert regex_worker.read_confined_text(repo.resolve(), "a/b/f0.py") is None
        worker_out = regex_worker.run(
            {
                "pattern": "TOP_SECRET",
                "case_sensitive": True,
                "max_results": 10,
                "preview_cap": 300,
                "repo_root": str(repo.resolve()),
                "files": ["a/b/f0.py"],
                "max_bytes": 2 * 1024 * 1024,
                "binary_probe_bytes": 8192,
            }
        )
        assert worker_out["matches"] == []
        assert worker_out["files_searched"] == 0

    async def test_find_path_fails_closed_when_project_list_read_fails(
        self, tmp_path: Path
    ) -> None:
        from codebase_rag import graph_query

        repo = tmp_path / "alpha"
        repo.mkdir()
        (repo / "m.py").write_text(
            "def a():\n    return b()\n\ndef b():\n    return 1\n",
            encoding="utf-8",
        )
        ingestor, _registry, project = _setup_registry(repo)
        try:
            orig_fetch = ingestor.fetch_all

            def failing_projects(
                query: str, params: dict[str, object] | None = None
            ) -> list[dict[str, object]]:
                if query == cq.CYPHER_LIST_PROJECTS:
                    raise RuntimeError("project list backend error")
                return orig_fetch(query, params)

            res = graph_query.find_path(failing_projects, project, "a", "b")
            assert res["found"] is False
            assert "error" in res
            assert "project list backend error" in res["error"]
        finally:
            ingestor.__exit__(None, None, None)

    async def test_check_in_workspace_uses_selected_member_root(
        self, tmp_path: Path
    ) -> None:
        from codebase_rag.workspaces.models import WorkspaceConfig, WorkspaceRepo

        alpha = tmp_path / "alpha"
        alpha.mkdir()
        (alpha / "a.py").write_text("def a():\n    return 1\n", encoding="utf-8")
        _init_git_repo(alpha)

        beta = tmp_path / "beta"
        beta.mkdir()
        (beta / "b.py").write_text("def b():\n    return 2\n", encoding="utf-8")
        _init_git_repo(beta)

        ingestor, _reg_a, alpha_proj = _setup_registry(alpha)
        beta_proj = derive_project_name(beta)
        try:
            parsers, queries = load_parsers()
            GraphUpdater(
                ingestor=ingestor,
                repo_path=beta,
                parsers=parsers,
                queries=queries,
                project_name=beta_proj,
            ).run()
            ws = WorkspaceConfig(
                name="multi",
                repos=[
                    WorkspaceRepo(path=str(alpha), project_name=alpha_proj),
                    WorkspaceRepo(path=str(beta), project_name=beta_proj),
                ],
            )
            ws_registry = MCPToolsRegistry(
                project_root=str(alpha),
                ingestor=ingestor,
                cypher_gen=None,  # type: ignore[arg-type]
                workspace=ws,
            )
            res = await ws_registry.check(project=beta_proj)
            assert isinstance(res, dict)
            assert cs.DICT_KEY_ERROR not in res, res
        finally:
            ingestor.__exit__(None, None, None)

    async def test_run_cypher_hardened_scoping_invariants(self, tmp_path: Path) -> None:
        alpha = tmp_path / "alpha"
        alpha.mkdir()
        (alpha / "a.py").write_text("def a():\n    return 1\n", encoding="utf-8")

        beta = tmp_path / "beta"
        beta.mkdir()
        (beta / "b.py").write_text("def b():\n    return 2\n", encoding="utf-8")

        nested = tmp_path / "alpha_private"
        nested.mkdir()
        (nested / "s.py").write_text("def s():\n    return 3\n", encoding="utf-8")

        unindexed = tmp_path / "never_indexed"
        unindexed.mkdir()

        ingestor, registry, alpha_proj = _setup_registry(alpha)
        beta_proj = derive_project_name(beta)
        nested_proj = f"{alpha_proj}.private"
        try:
            parsers, queries = load_parsers()
            for dir_path, proj_name in ((beta, beta_proj), (nested, nested_proj)):
                GraphUpdater(
                    ingestor=ingestor,
                    repo_path=dir_path,
                    parsers=parsers,
                    queries=queries,
                    project_name=proj_name,
                ).run()
            await registry.annotate(
                target=f"{alpha_proj}.a.a",
                body="alpha note",
                kind="invariant",
                project=alpha_proj,
            )
            await registry.annotate(
                target=f"{beta_proj}.b.b",
                body="beta secret note",
                kind="invariant",
                project=beta_proj,
            )

            # 1. Cross-entity Gloss projection without target_qn must not leak beta Gloss.
            gloss_join = await registry.run_cypher(
                "MATCH (f:Function), (g:Gloss) "
                "RETURN f.qualified_name AS fqn, g.qualified_name AS gqn, g.body AS body"
            )
            assert isinstance(gloss_join, dict)
            assert cs.DICT_KEY_ERROR not in gloss_join
            assert gloss_join["rows"] == []

            # 2. Gloss projection with target_qn keeps alpha's Gloss and drops beta's.
            gloss_attr = await registry.run_cypher(
                "MATCH (g:Gloss) "
                "RETURN g.qualified_name AS gqn, g.target_qn AS tqn, g.body AS body"
            )
            assert isinstance(gloss_attr, dict)
            assert cs.DICT_KEY_ERROR not in gloss_attr
            assert [r["body"] for r in gloss_attr["rows"]] == ["alpha note"]

            # 3. Unindexed default project must refuse instead of returning empty rows.
            unindexed_reg = MCPToolsRegistry(
                project_root=str(unindexed),
                ingestor=ingestor,
                cypher_gen=None,  # type: ignore[arg-type]
            )
            unindexed_res = await unindexed_reg.run_cypher(
                "MATCH (f:Function) RETURN f.qualified_name AS qn"
            )
            assert isinstance(unindexed_res, dict)
            assert cs.DICT_KEY_ERROR in unindexed_res

            # 4. Multi-match unrestricted aggregate (Cartesian product) is refused.
            cartesian = await registry.run_cypher(
                f"MATCH (f:Function), (g:Function) "
                f"WHERE f.qualified_name STARTS WITH '{alpha_proj}.' "
                "RETURN count(f.qualified_name) AS n"
            )
            assert isinstance(cartesian, dict)
            assert cs.DICT_KEY_ERROR in cartesian

            anon_match = await registry.run_cypher(
                f"MATCH (f:Function), (:Function) "
                f"WHERE f.qualified_name STARTS WITH '{alpha_proj}.' "
                "RETURN count(f.qualified_name) AS n"
            )
            assert isinstance(anon_match, dict)
            assert cs.DICT_KEY_ERROR in anon_match

            # 5. Grouped aggregate by f.qualified_name works with nested projects
            #    and drops nested groups, while ungrouped aggregate is still refused.
            grouped = await registry.run_cypher(
                "MATCH (f:Function) "
                "RETURN f.qualified_name AS qn, count(f.qualified_name) AS n"
            )
            assert isinstance(grouped, dict)
            assert cs.DICT_KEY_ERROR not in grouped, grouped
            grouped_qns = [r["qn"] for r in grouped["rows"]]
            assert f"{alpha_proj}.a.a" in grouped_qns
            assert not any(qn.startswith(f"{nested_proj}.") for qn in grouped_qns)

            ungrouped_nested = await registry.run_cypher(
                f"MATCH (f:Function) WHERE f.qualified_name STARTS WITH '{alpha_proj}.' "
                "RETURN count(f.qualified_name) AS n"
            )
            assert isinstance(ungrouped_nested, dict)
            assert cs.DICT_KEY_ERROR in ungrouped_nested

            # 6. Cypher LIMIT in multi-project graph refuses unscoped pagination,
            #    and allows pre-scoped pagination when no nested project exists.
            unscoped_limit = await registry.run_cypher(
                "MATCH (f:Function) RETURN f.qualified_name AS qn ORDER BY qn LIMIT 1",
                project=beta_proj,
            )
            assert isinstance(unscoped_limit, dict)
            assert cs.DICT_KEY_ERROR in unscoped_limit
            assert "limit" in unscoped_limit[cs.DICT_KEY_ERROR].lower()

            scoped_limit = await registry.run_cypher(
                f"MATCH (f:Function) WHERE f.qualified_name STARTS WITH '{beta_proj}.' "
                "RETURN f.qualified_name AS qn ORDER BY qn LIMIT 1",
                project=beta_proj,
            )
            assert isinstance(scoped_limit, dict)
            assert cs.DICT_KEY_ERROR not in scoped_limit, scoped_limit
            assert [r["qn"] for r in scoped_limit["rows"]] == [f"{beta_proj}.b.b"]

            # 7. OPTIONAL MATCH keeps rows whose optional entity is null,
            #    while dropping matched nodes with null qn + non-null properties.
            opt_res = await registry.run_cypher(
                "MATCH (f:Function) "
                "OPTIONAL MATCH (f)-[:CALLS]->(g:Function) "
                "RETURN f.qualified_name AS fqn, g.qualified_name AS gqn"
            )
            assert isinstance(opt_res, dict)
            assert cs.DICT_KEY_ERROR not in opt_res, opt_res
            assert any(
                r["fqn"] == f"{alpha_proj}.a.a" and r["gqn"] is None
                for r in opt_res["rows"]
            )

            file_join = await registry.run_cypher(
                "MATCH (f:Function), (p:File) "
                "RETURN f.qualified_name AS fqn, p.qualified_name AS pqn, p.path AS path"
            )
            assert isinstance(file_join, dict)
            assert cs.DICT_KEY_ERROR not in file_join, file_join
            assert file_join["rows"] == []

            file_collect = await registry.run_cypher(
                "MATCH (f:Function), (p:File) "
                "RETURN f.qualified_name AS fqn, p.qualified_name AS pqn, "
                "collect(p.path) AS paths"
            )
            assert isinstance(file_collect, dict)
            assert cs.DICT_KEY_ERROR not in file_collect, file_collect
            assert file_collect["rows"] == []

            opt_file_collect = await registry.run_cypher(
                "MATCH (f:Function) OPTIONAL MATCH (p:File) "
                "RETURN f.qualified_name AS fqn, p.qualified_name AS pqn, "
                "collect(p.path) AS paths"
            )
            assert isinstance(opt_file_collect, dict)
            assert cs.DICT_KEY_ERROR not in opt_file_collect, opt_file_collect
            assert opt_file_collect["rows"] == []

            # 8. Case-colliding aliases (`f` vs `F`) are refused for grouped aggregates.
            case_collide = await registry.run_cypher(
                "MATCH (f:Function), (F:Gloss) "
                "RETURN f.qualified_name AS qn, collect(F.body) AS bodies"
            )
            assert isinstance(case_collide, dict)
            assert cs.DICT_KEY_ERROR in case_collide

            # 9. `graph_stats` not-found error filters out unserved workspace projects.
            from codebase_rag.workspaces.models import WorkspaceConfig, WorkspaceRepo

            ws = WorkspaceConfig(
                name="only_alpha",
                repos=[
                    WorkspaceRepo(path=str(alpha), project_name=alpha_proj),
                    WorkspaceRepo(path=str(unindexed), project_name="unindexed_member"),
                ],
            )
            ws_registry = MCPToolsRegistry(
                project_root=str(alpha),
                ingestor=ingestor,
                cypher_gen=None,  # type: ignore[arg-type]
                workspace=ws,
            )
            missing_stats = await ws_registry.graph_stats(project="unindexed_member")
            assert isinstance(missing_stats, dict)
            assert cs.DICT_KEY_ERROR in missing_stats
            assert beta_proj not in missing_stats[cs.DICT_KEY_ERROR]
            assert nested_proj not in missing_stats[cs.DICT_KEY_ERROR]

            # 10. Whitespace before `(` in aggregates (`count (g)`) obeys scoping.
            spaced_unrestricted = await registry.run_cypher(
                "MATCH (f:Function), (g:Function) "
                "RETURN f.qualified_name AS qn, count (g) AS n"
            )
            assert isinstance(spaced_unrestricted, dict)
            assert cs.DICT_KEY_ERROR in spaced_unrestricted

            spaced_restricted = await registry.run_cypher(
                f"MATCH (f:Function), (g:Function) "
                f"WHERE g.qualified_name STARTS WITH '{beta_proj}.' "
                "RETURN f.qualified_name AS qn, count (g) AS n",
                project=beta_proj,
            )
            assert isinstance(spaced_restricted, dict)
            assert cs.DICT_KEY_ERROR not in spaced_restricted, spaced_restricted
            assert [r["qn"] for r in spaced_restricted["rows"]] == [f"{beta_proj}.b.b"]

            # 11. Duplicate RETURN column names are refused before execution.
            dup_alias = await registry.run_cypher(
                "MATCH (f:Function), (g:Gloss) "
                "RETURN f.qualified_name AS qn, g.qualified_name AS qn, g.body AS body"
            )
            assert isinstance(dup_alias, dict)
            assert cs.DICT_KEY_ERROR in dup_alias
            assert "duplicate" in dup_alias[cs.DICT_KEY_ERROR].lower()

            # 12. Case-distinct entity aliases in non-aggregate RETURN cannot share attribution.
            case_plain = await registry.run_cypher(
                "MATCH (a:Function), (A:Gloss) "
                "RETURN a.qualified_name AS qn, A.body AS body"
            )
            assert isinstance(case_plain, dict)
            assert cs.DICT_KEY_ERROR in case_plain
        finally:
            ingestor.__exit__(None, None, None)
