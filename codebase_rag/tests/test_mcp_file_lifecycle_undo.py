"""Tests for MCP file lifecycle and transactional undo tools (#3868)."""

from __future__ import annotations

from functools import partial
from pathlib import Path
from unittest.mock import MagicMock

import anyio
import pytest

from codebase_rag import constants as cs
from codebase_rag import graph_query
from codebase_rag.config import settings
from codebase_rag.editing.transaction import load_history
from codebase_rag.graph_dialects import DIALECT_SQLITE
from codebase_rag.graph_updater import GraphUpdater, ReingestAborted
from codebase_rag.mcp.tools import MCPToolsRegistry
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.document_tier import document_tier_available
from codebase_rag.schemas import EditResult
from codebase_rag.services.graph_service import MemgraphIngestor
from codebase_rag.tools.file_editor import FileEditor
from codebase_rag.types_defs import ResultRow
from codebase_rag.utils.path_utils import derive_project_name

pytestmark = [pytest.mark.anyio]


@pytest.fixture(autouse=True)
def _isolated_sqlite_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CGR_SKIP_EMBEDDINGS", "1")
    monkeypatch.setattr(settings, "SKIP_EMBEDDINGS", True)
    monkeypatch.setattr(settings, "GRAPH_BACKEND", DIALECT_SQLITE)
    monkeypatch.setattr(settings, "CGR_HOME", tmp_path / "cgr_home")
    monkeypatch.setenv("CGR_HOME", str(tmp_path / "cgr_home"))
    monkeypatch.setattr(settings, "SQLITE_GRAPH_PATH", tmp_path / "graph.db")
    monkeypatch.setenv("SQLITE_GRAPH_PATH", str(tmp_path / "graph.db"))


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
        cypher_gen=MagicMock(),
    )
    return ingestor, registry, project


class TestAuthorMarkdownMcp:
    """The graph follows an applied Markdown edit and its undo (PR #4295)."""

    async def test_an_applied_edit_and_its_undo_reach_the_graph(
        self, tmp_path: Path
    ) -> None:
        if not document_tier_available():
            pytest.skip("requires the Markdown grammar")
        repo = tmp_path / "proj"
        repo.mkdir()
        (repo / "guide.md").write_text("# Guide\n", encoding="utf-8")
        linked = "- [ ] Read [the guide](guide.md)"
        (repo / "plan.md").write_text(f"# Release plan\n\n{linked}\n", encoding="utf-8")
        ingestor, registry, project = _setup_registry(repo)

        def links() -> list[ResultRow]:
            return ingestor.fetch_all(
                "MATCH (a)-[:LINKS_TO]->(b:File) RETURN a.path AS a, b.path AS b"
            )

        try:
            before = links()
            assert before == [{"a": "plan.md", "b": "guide.md"}]
            sync = partial(
                registry.author_markdown,
                action="sync",
                target="plan.md",
                previous=linked,
                content="- [x] Read the guide",
            )
            preview = await sync()
            assert preview["status"] == "preview"
            assert "graph_synced" not in preview
            assert links() == before

            applied = await sync(apply_preview=preview["preview_id"])
            assert applied["status"] == "applied"
            assert applied["graph_synced"] is True
            assert "graph_error" not in applied
            assert links() == []
            assert [entry[cs.EDIT_KEY_PROJECT] for entry in load_history(repo)] == [
                project
            ]

            undone = await registry.edits_undo()
            assert isinstance(undone, dict)
            assert undone[cs.KEY_GRAPH_SYNCED] is True
            assert links() == before
        finally:
            ingestor.__exit__(None, None, None)

    async def test_a_cancelled_call_leaves_no_graph_that_looks_whole(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        if not document_tier_available():
            pytest.skip("requires the Markdown grammar")
        repo = tmp_path / "proj"
        repo.mkdir()
        (repo / "plan.md").write_text("# Plan\n\n- [ ] Ship\n", encoding="utf-8")
        ingestor, registry, project = _setup_registry(repo)
        try:
            append = partial(
                registry.author_markdown,
                action="append",
                target="plan.md",
                content="- [ ] Announce",
            )
            preview = await append()

            def abort(*_args: object, **_kwargs: object) -> None:
                scope.cancel()
                raise ReingestAborted("refused before writing")

            monkeypatch.setattr(GraphUpdater, "reingest", abort)
            with anyio.CancelScope() as scope:
                await append(apply_preview=preview["preview_id"])
            assert scope.cancelled_caught
            assert "Announce" in (repo / "plan.md").read_text(encoding="utf-8")
            assert registry._incomplete_refusal(
                project, cs.MCPToolName.GET_FUNCTION_SOURCE
            )
        finally:
            ingestor.__exit__(None, None, None)


class TestDeleteFileMcp:
    async def test_delete_unused_file_and_undo_restores_file_and_graph(
        self, tmp_path: Path
    ) -> None:
        repo = tmp_path / "proj"
        repo.mkdir()
        (repo / "keep.py").write_text("def keep():\n    return 1\n", encoding="utf-8")
        (repo / "dead.py").write_text("def dead():\n    return 2\n", encoding="utf-8")
        ingestor, registry, project = _setup_registry(repo)
        try:
            preview = await registry.delete_file("dead.py", dry_run=True)
            assert isinstance(preview, dict)
            assert preview["applied"] is False
            assert (repo / "dead.py").exists()

            res = await registry.delete_file("dead.py")
            assert isinstance(res, dict)
            assert res["applied"] is True
            assert res["transaction_id"]
            assert not (repo / "dead.py").exists()
            assert not graph_query.definition(
                ingestor.fetch_all, project, f"{project}.dead.dead", repo
            )["found"]

            undone = await registry.edits_undo(count=1)
            assert isinstance(undone, dict)
            assert cs.DICT_KEY_ERROR not in undone
            assert undone[cs.KEY_GRAPH_SYNCED] is True
            assert (repo / "dead.py").exists()
            assert graph_query.definition(
                ingestor.fetch_all, project, f"{project}.dead.dead", repo
            )["found"]
        finally:
            ingestor.__exit__(None, None, None)

    async def test_delete_refuses_live_usages_and_sensitive_paths(
        self, tmp_path: Path
    ) -> None:
        repo = tmp_path / "proj"
        repo.mkdir()
        (repo / "lib.py").write_text("def helper():\n    return 7\n", encoding="utf-8")
        (repo / "app.py").write_text(
            "from lib import helper\n\ndef main():\n    return helper()\n",
            encoding="utf-8",
        )
        (repo / ".env").write_text("API_KEY=secret\n", encoding="utf-8")
        ingestor, registry, _project = _setup_registry(repo)
        try:
            refused = await registry.delete_file("lib.py")
            assert isinstance(refused, dict)
            assert cs.DICT_KEY_ERROR in refused
            assert refused[cs.KEY_USAGES]
            assert (repo / "lib.py").exists()

            outside = await registry.delete_file("../escape.py")
            assert isinstance(outside, dict)
            assert cs.DICT_KEY_ERROR in outside

            secret = await registry.delete_file(".env")
            assert isinstance(secret, dict)
            assert cs.DICT_KEY_ERROR in secret
            assert (repo / ".env").exists()

            forced = await registry.delete_file("lib.py", force=True)
            assert isinstance(forced, dict)
            assert forced["applied"] is True
            assert not (repo / "lib.py").exists()
        finally:
            ingestor.__exit__(None, None, None)


class TestMoveFileMcp:
    async def test_move_python_and_ts_files_retargets_imports_and_undoes(
        self, tmp_path: Path
    ) -> None:
        repo = tmp_path / "proj"
        (repo / "pkg").mkdir(parents=True)
        (repo / "pkg" / "__init__.py").write_text("", encoding="utf-8")
        (repo / "pkg" / "old_mod.py").write_text(
            "def greet() -> str:\n    return 'hi'\n", encoding="utf-8"
        )
        (repo / "pkg" / "caller.py").write_text(
            "from pkg.old_mod import greet\n\ndef run() -> str:\n    return greet()\n",
            encoding="utf-8",
        )
        (repo / "web").mkdir()
        (repo / "web" / "helper.ts").write_text(
            "export function add(a: number, b: number): number { return a + b; }\n",
            encoding="utf-8",
        )
        (repo / "web" / "index.ts").write_text(
            'import { add } from "./helper";\nexport const x = add(1, 2);\n',
            encoding="utf-8",
        )
        ingestor, registry, project = _setup_registry(repo)
        try:
            moved_py = await registry.move_file("pkg/old_mod.py", "pkg/sub/new_mod.py")
            assert isinstance(moved_py, dict)
            assert moved_py["applied"] is True
            assert "pkg/caller.py" in moved_py["rewritten_imports"]
            assert not (repo / "pkg/old_mod.py").exists()
            assert (repo / "pkg/sub/new_mod.py").is_file()
            assert "from pkg.sub.new_mod import greet" in (
                repo / "pkg/caller.py"
            ).read_text(encoding="utf-8")
            assert graph_query.definition(
                ingestor.fetch_all, project, f"{project}.pkg.sub.new_mod.greet", repo
            )["found"]

            moved_ts = await registry.move_file("web/helper.ts", "web/utils/calc.ts")
            assert isinstance(moved_ts, dict)
            assert moved_ts["applied"] is True
            assert "web/index.ts" in moved_ts["rewritten_imports"]
            assert '"./utils/calc"' in (repo / "web/index.ts").read_text(
                encoding="utf-8"
            )

            # Undo both moves cleanly in one call.
            undone = await registry.edits_undo(count=2)
            assert isinstance(undone, dict)
            assert cs.DICT_KEY_ERROR not in undone
            assert (repo / "pkg/old_mod.py").is_file()
            assert not (repo / "pkg/sub/new_mod.py").exists()
            assert "from pkg.old_mod import greet" in (
                repo / "pkg/caller.py"
            ).read_text(encoding="utf-8")
            assert (repo / "web/helper.ts").is_file()
            assert '"./helper"' in (repo / "web/index.ts").read_text(encoding="utf-8")
        finally:
            ingestor.__exit__(None, None, None)

    async def test_move_refuses_existing_dest_unless_overwrite(
        self, tmp_path: Path
    ) -> None:
        repo = tmp_path / "proj"
        repo.mkdir()
        (repo / "a.py").write_text("X = 1\n", encoding="utf-8")
        (repo / "b.py").write_text("X = 2\n", encoding="utf-8")
        ingestor, registry, _project = _setup_registry(repo)
        try:
            refused = await registry.move_file("a.py", "b.py")
            assert isinstance(refused, dict)
            assert cs.DICT_KEY_ERROR in refused
            assert (repo / "a.py").exists()

            overwritten = await registry.move_file("a.py", "b.py", overwrite=True)
            assert isinstance(overwritten, dict)
            assert overwritten["applied"] is True
            assert not (repo / "a.py").exists()
            assert (repo / "b.py").read_text(encoding="utf-8") == "X = 1\n"
        finally:
            ingestor.__exit__(None, None, None)


class TestEditsShowAndUndoForWrites:
    async def test_write_file_and_surgical_replace_are_undoable(
        self, tmp_path: Path
    ) -> None:
        repo = tmp_path / "proj"
        repo.mkdir()
        (repo / "app.py").write_text("def val():\n    return 1\n", encoding="utf-8")
        ingestor, registry, project = _setup_registry(repo)
        try:
            w_res = await registry.write_file(
                "fresh.py", "def fresh():\n    return 99\n"
            )
            assert "fresh.py" in w_res
            assert (repo / "fresh.py").is_file()

            s_res = await registry.surgical_replace_code(
                "app.py", "return 1", "return 42"
            )
            assert "app.py" in s_res
            assert "return 42" in (repo / "app.py").read_text(encoding="utf-8")

            shown = await registry.edits_show(count=5, include_diff=True)
            assert isinstance(shown, dict)
            assert shown["count"] == 2
            txs = shown[cs.KEY_TRANSACTIONS]
            assert txs[0][cs.EDIT_KEY_FILES] == ["app.py"]
            assert "+    return 42" in txs[0]["diff"]
            assert txs[1][cs.EDIT_KEY_FILES] == ["fresh.py"]

            # Undo surgical_replace_code -> app.py returns to return 1.
            u1 = await registry.edits_undo(count=1)
            assert isinstance(u1, dict)
            assert cs.DICT_KEY_ERROR not in u1
            assert "return 1" in (repo / "app.py").read_text(encoding="utf-8")

            # Undo write_file -> fresh.py is deleted and removed from graph.
            u2 = await registry.edits_undo(count=1)
            assert isinstance(u2, dict)
            assert cs.DICT_KEY_ERROR not in u2
            assert not (repo / "fresh.py").exists()
            assert not graph_query.definition(
                ingestor.fetch_all, project, f"{project}.fresh.fresh", repo
            )["found"]

            # Invalid count refused cleanly.
            bad = await registry.edits_show(count=0)
            assert isinstance(bad, dict)
            assert cs.DICT_KEY_ERROR in bad
            bad_u = await registry.edits_undo(count=0)
            assert isinstance(bad_u, dict)
            assert cs.DICT_KEY_ERROR in bad_u
        finally:
            ingestor.__exit__(None, None, None)

    async def test_edits_undo_refuses_when_file_modified_externally(
        self, tmp_path: Path
    ) -> None:
        repo = tmp_path / "proj"
        repo.mkdir()
        (repo / "mod.py").write_text("X = 1\n", encoding="utf-8")
        ingestor, registry, _project = _setup_registry(repo)
        try:
            await registry.write_file("mod.py", "X = 2\n")
            # Simulate an out-of-band edit after the recorded write.
            (repo / "mod.py").write_text("X = 999\n", encoding="utf-8")

            undone = await registry.edits_undo(count=1)
            assert isinstance(undone, dict)
            assert cs.DICT_KEY_ERROR in undone
            assert (repo / "mod.py").read_text(encoding="utf-8") == "X = 999\n"
        finally:
            ingestor.__exit__(None, None, None)


class TestFileLifecycleReviewEdgeCases:
    async def test_delete_init_py_catches_package_module_callers(
        self, tmp_path: Path
    ) -> None:
        repo = tmp_path / "proj"
        (repo / "pkg").mkdir(parents=True)
        (repo / "pkg" / "__init__.py").write_text(
            "def pkg_helper() -> int:\n    return 5\n", encoding="utf-8"
        )
        (repo / "pkg" / "worker.py").write_text(
            "from pkg import pkg_helper\n\ndef work() -> int:\n    return pkg_helper()\n",
            encoding="utf-8",
        )
        ingestor, registry, _project = _setup_registry(repo)
        try:
            refused = await registry.delete_file("pkg/__init__.py")
            assert isinstance(refused, dict)
            assert cs.DICT_KEY_ERROR in refused
            assert any(u["path"] == "pkg/worker.py" for u in refused[cs.KEY_USAGES])
            assert (repo / "pkg/__init__.py").exists()
        finally:
            ingestor.__exit__(None, None, None)

    async def test_move_preserves_permissions_retargets_relative_and_rebases_outgoing(
        self, tmp_path: Path
    ) -> None:
        import os
        import stat

        repo = tmp_path / "proj"
        (repo / "pkg").mkdir(parents=True)
        (repo / "pkg" / "__init__.py").write_text("", encoding="utf-8")
        (repo / "pkg" / "dep.py").write_text("VALUE = 1\n", encoding="utf-8")
        (repo / "pkg" / "old.py").write_text(
            "from .dep import VALUE\n\ndef get_val() -> int:\n    return VALUE\n",
            encoding="utf-8",
        )
        (repo / "pkg" / "rel_caller.py").write_text(
            "from .old import get_val\n\ndef run() -> int:\n    return get_val()\n",
            encoding="utf-8",
        )
        (repo / "web").mkdir()
        (repo / "web" / "sibling.ts").write_text(
            "export const N = 7;\n", encoding="utf-8"
        )
        (repo / "web" / "helper.ts").write_text(
            'import { N } from "./sibling";\nexport function f(): number { return N; }\n',
            encoding="utf-8",
        )
        script = repo / "run.sh"
        script.write_text("#!/bin/sh\necho hi\n", encoding="utf-8")
        if os.name != "nt":
            script.chmod(0o755)

        ingestor, registry, _project = _setup_registry(repo)
        try:
            moved_py = await registry.move_file("pkg/old.py", "pkg/sub/renamed.py")
            assert isinstance(moved_py, dict)
            assert moved_py["applied"] is True
            assert "from pkg.sub.renamed import get_val" in (
                repo / "pkg/rel_caller.py"
            ).read_text(encoding="utf-8")
            assert "from pkg.dep import VALUE" in (
                repo / "pkg/sub/renamed.py"
            ).read_text(encoding="utf-8")

            moved_ts = await registry.move_file("web/helper.ts", "web/sub/helper.ts")
            assert isinstance(moved_ts, dict)
            assert moved_ts["applied"] is True
            assert '"../sibling"' in (repo / "web/sub/helper.ts").read_text(
                encoding="utf-8"
            )

            moved_sh = await registry.move_file("run.sh", "bin/run.sh")
            assert isinstance(moved_sh, dict)
            assert moved_sh["applied"] is True
            if os.name != "nt":
                mode = stat.S_IMODE((repo / "bin/run.sh").stat().st_mode)
                assert mode & stat.S_IXUSR
        finally:
            ingestor.__exit__(None, None, None)

    async def test_move_refuses_unrewritable_dotted_import(
        self, tmp_path: Path
    ) -> None:
        repo = tmp_path / "proj"
        (repo / "pkg").mkdir(parents=True)
        (repo / "pkg" / "__init__.py").write_text("", encoding="utf-8")
        (repo / "pkg" / "old.py").write_text("def x(): return 1\n", encoding="utf-8")
        (repo / "caller.py").write_text(
            "import pkg.old\n\ndef run():\n    return pkg.old.x()\n",
            encoding="utf-8",
        )
        ingestor, registry, _project = _setup_registry(repo)
        try:
            refused = await registry.move_file("pkg/old.py", "pkg/new.py")
            assert isinstance(refused, dict)
            assert cs.DICT_KEY_ERROR in refused
            assert (repo / "pkg/old.py").exists()
        finally:
            ingestor.__exit__(None, None, None)

    async def test_db_outage_and_incomplete_graph_refuse_delete_and_move(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        repo = tmp_path / "proj"
        repo.mkdir()
        (repo / "a.py").write_text("X = 1\n", encoding="utf-8")
        ingestor, registry, project = _setup_registry(repo)
        try:
            # Mark graph incomplete -> delete_file must refuse.
            registry._graph_incomplete = True
            registry._incomplete_project = project
            inc = await registry.delete_file("a.py")
            assert isinstance(inc, dict)
            assert cs.DICT_KEY_ERROR in inc
            assert (repo / "a.py").exists()
            registry._graph_incomplete = False
            registry._incomplete_project = None

            # Simulate DB outage -> delete_file must refuse rather than bypass checks.
            def boom(_self: MemgraphIngestor) -> list[str]:
                raise ConnectionError("db unavailable")

            monkeypatch.setattr(MemgraphIngestor, "list_projects", boom)
            outage = await registry.delete_file("a.py")
            assert isinstance(outage, dict)
            assert cs.DICT_KEY_ERROR in outage
            assert "db unavailable" in outage[cs.DICT_KEY_ERROR]
            assert (repo / "a.py").exists()
        finally:
            ingestor.__exit__(None, None, None)

    async def test_edits_show_redacts_sensitive_diffs_and_partial_undo_syncs_graph(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        repo = tmp_path / "proj"
        repo.mkdir()
        (repo / "a.py").write_text("def a(): return 1\n", encoding="utf-8")
        (repo / "b.py").write_text("def b(): return 1\n", encoding="utf-8")
        (repo / ".env").write_text("SECRET=old_secret_value\n", encoding="utf-8")
        ingestor, registry, project = _setup_registry(repo)
        try:
            # Allow sensitive writes while keeping sensitive reads denied.
            monkeypatch.setattr(settings, "ALLOW_SENSITIVE_WRITES", True)
            monkeypatch.setattr(settings, "ALLOW_SENSITIVE_READS", False)
            await registry.write_file(".env", "SECRET=new_secret_value\n")

            shown = await registry.edits_show(count=1, include_diff=True)
            assert isinstance(shown, dict)
            diff_text = shown[cs.KEY_TRANSACTIONS][0]["diff"]
            assert "old_secret_value" not in diff_text
            assert "new_secret_value" not in diff_text
            assert "redacted" in diff_text

            # Partial undo: undo b.py succeeds, then a.py fails because it became a dir.
            await registry.write_file("a.py", "def a(): return 2\n")
            await registry.write_file("b.py", "def b_new(): return 2\n")
            (repo / "a.py").unlink()
            (repo / "a.py").mkdir()

            partial = await registry.edits_undo(count=2)
            assert isinstance(partial, dict)
            assert cs.DICT_KEY_ERROR in partial
            assert "b.py" in partial[cs.KEY_RESTORED_FILES]
            assert partial[cs.KEY_GRAPH_SYNCED] is True
            assert graph_query.definition(
                ingestor.fetch_all, project, f"{project}.b.b", repo
            )["found"]
        finally:
            ingestor.__exit__(None, None, None)

    async def test_edits_undo_still_reverses_files_when_graph_incomplete_and_move_refuses_inline_split(
        self, tmp_path: Path
    ) -> None:
        repo = tmp_path / "proj"
        (repo / "pkg").mkdir(parents=True)
        (repo / "pkg" / "__init__.py").write_text("", encoding="utf-8")
        (repo / "pkg" / "old.py").write_text("X = 1\n", encoding="utf-8")
        (repo / "pkg" / "other.py").write_text("Y = 2\n", encoding="utf-8")
        (repo / "app.py").write_text(
            "TYPE_CHECKING = False\nif TYPE_CHECKING: from pkg import old, other\n",
            encoding="utf-8",
        )
        ingestor, registry, project = _setup_registry(repo)
        try:
            refused = await registry.move_file("pkg/old.py", "pkg/new.py")
            assert isinstance(refused, dict)
            assert cs.DICT_KEY_ERROR in refused
            assert (repo / "pkg/old.py").exists()

            await registry.write_file("pkg/other.py", "Y = 99\n")
            registry._graph_incomplete = True
            registry._incomplete_project = project
            undone = await registry.edits_undo(count=1)
            assert isinstance(undone, dict)
            assert "pkg/other.py" in undone[cs.KEY_RESTORED_FILES]
            assert (repo / "pkg/other.py").read_text(encoding="utf-8") == "Y = 2\n"
            assert undone[cs.KEY_GRAPH_SYNCED] is False
            assert cs.DICT_KEY_ERROR in undone
        finally:
            ingestor.__exit__(None, None, None)

    async def test_edits_undo_refuses_other_checkout_project_without_mutating_it(
        self, tmp_path: Path
    ) -> None:
        repo = tmp_path / "proj"
        repo.mkdir()
        (repo / "a.py").write_text("def local_fn(): return 1\n", encoding="utf-8")
        other = tmp_path / "other"
        other.mkdir()
        (other / "a.py").write_text("def other_fn(): return 2\n", encoding="utf-8")
        ingestor, registry, _project = _setup_registry(repo)
        try:
            parsers, queries = load_parsers()
            other_project = derive_project_name(other)
            GraphUpdater(
                ingestor=ingestor,
                repo_path=other,
                parsers=parsers,
                queries=queries,
                project_name=other_project,
            ).run()
            await registry.write_file("a.py", "def local_fn(): return 99\n")

            refused = await registry.edits_undo(count=1, project=other_project)
            assert isinstance(refused, dict)
            assert cs.DICT_KEY_ERROR in refused
            assert "return 99" in (repo / "a.py").read_text(encoding="utf-8")
            assert graph_query.definition(
                ingestor.fetch_all, other_project, f"{other_project}.a.other_fn", other
            )["found"]
            assert not graph_query.definition(
                ingestor.fetch_all, other_project, f"{other_project}.a.local_fn", other
            )["found"]
        finally:
            ingestor.__exit__(None, None, None)

    async def test_move_preserves_indentation_on_split_python_import(
        self, tmp_path: Path
    ) -> None:
        repo = tmp_path / "proj"
        (repo / "pkg").mkdir(parents=True)
        (repo / "pkg" / "__init__.py").write_text("", encoding="utf-8")
        (repo / "pkg" / "old.py").write_text("X = 1\n", encoding="utf-8")
        (repo / "pkg" / "other.py").write_text("Y = 2\n", encoding="utf-8")
        (repo / "consumer.py").write_text(
            "from typing import TYPE_CHECKING\n\n"
            "if TYPE_CHECKING:\n"
            "    from pkg import old, other\n",
            encoding="utf-8",
        )
        ingestor, registry, _project = _setup_registry(repo)
        try:
            moved = await registry.move_file("pkg/old.py", "moved/fresh.py")
            assert isinstance(moved, dict)
            assert moved["applied"] is True
            text = (repo / "consumer.py").read_text(encoding="utf-8")
            assert (
                "if TYPE_CHECKING:\n"
                "    from pkg import other\n"
                "    from moved import fresh as old\n"
            ) in text
        finally:
            ingestor.__exit__(None, None, None)

    async def test_move_js_preserves_explicit_index_js_specifier(
        self, tmp_path: Path
    ) -> None:
        parsers, _ = load_parsers()
        if cs.SupportedLanguage.JS not in parsers:
            pytest.skip("JavaScript tree-sitter grammar unavailable")
        repo = tmp_path / "proj"
        (repo / "shared").mkdir(parents=True)
        (repo / "a").mkdir()
        (repo / "shared" / "index.js").write_text(
            "export const SHARED = 1;\n", encoding="utf-8"
        )
        (repo / "a" / "helper.js").write_text(
            'import { SHARED } from "../shared/index.js";\n'
            "export function useShared() { return SHARED; }\n",
            encoding="utf-8",
        )
        ingestor, registry, _project = _setup_registry(repo)
        try:
            moved = await registry.move_file("a/helper.js", "b/helper.js")
            assert isinstance(moved, dict)
            assert moved["applied"] is True
            text = (repo / "b" / "helper.js").read_text(encoding="utf-8")
            assert 'from "../shared/index.js"' in text
            assert "../shared.js" not in text

            moved_into = await registry.move_file("b/helper.js", "shared/helper.js")
            assert isinstance(moved_into, dict)
            assert moved_into["applied"] is True
            text2 = (repo / "shared" / "helper.js").read_text(encoding="utf-8")
            assert 'from "./index.js"' in text2

            # Explicit TS/JS suffix tracks destination extension when it changes.
            from codebase_rag.editing.file_ops import _js_specifier_for

            assert _js_specifier_for("app.ts", "util.tsx", "./util.ts") == "./util.tsx"
            assert _js_specifier_for("app.js", "fresh.js", "./old.ts") == "./fresh.js"
            assert (
                _js_specifier_for("app.ts", "lib/util.ts", "./util.js")
                == "./lib/util.js"
            )
            assert _js_specifier_for("app.js", "fresh.mjs", "./old.js") == "./fresh.mjs"
        finally:
            ingestor.__exit__(None, None, None)

    async def test_move_and_delete_handle_same_stem_src_layout_and_descendant_dest(
        self, tmp_path: Path
    ) -> None:
        # 1. Same-stem multi-language modules (`util.py` + `util.js`): graph lookup
        #    must resolve `project.util.py` by path so importers are not missed.
        repo = tmp_path / "proj"
        repo.mkdir()
        (repo / "util.py").write_text("VALUE = 1\n", encoding="utf-8")
        (repo / "util.js").write_text("export const VALUE = 2;\n", encoding="utf-8")
        (repo / "consumer.py").write_text(
            "import util\n\nX = util.VALUE\n", encoding="utf-8"
        )
        (repo / "notes.txt").write_text("hello\n", encoding="utf-8")
        # 2. `src/`-layout Python package (no `src/__init__.py`).
        (repo / "src" / "pkg").mkdir(parents=True)
        (repo / "src" / "pkg" / "__init__.py").write_text("", encoding="utf-8")
        (repo / "src" / "pkg" / "dep.py").write_text("VAL = 9\n", encoding="utf-8")
        (repo / "src" / "pkg" / "old.py").write_text(
            "from .dep import VAL\n\ndef read() -> int:\n    return VAL\n",
            encoding="utf-8",
        )
        (repo / "src" / "pkg" / "caller.py").write_text(
            "from .old import read\n\ndef go() -> int:\n    return read()\n",
            encoding="utf-8",
        )
        ingestor, registry, _project = _setup_registry(repo)
        try:
            refused_del = await registry.delete_file("util.py")
            assert isinstance(refused_del, dict)
            assert cs.DICT_KEY_ERROR in refused_del
            assert (repo / "util.py").exists()

            moved_util = await registry.move_file("util.py", "helpers/util.py")
            assert isinstance(moved_util, dict)
            assert moved_util["applied"] is True
            assert "helpers.util" in (repo / "consumer.py").read_text(encoding="utf-8")

            # Reject destination beneath source file (`notes.txt/archive.txt`).
            bad_dest = await registry.move_file("notes.txt", "notes.txt/archive.txt")
            assert isinstance(bad_dest, dict)
            assert cs.DICT_KEY_ERROR in bad_dest
            assert (repo / "notes.txt").is_file()

            # `src/`-layout move preserves `pkg.dep` / `pkg.sub.old`, never `src.pkg.*`.
            moved_src = await registry.move_file("src/pkg/old.py", "src/pkg/sub/old.py")
            assert isinstance(moved_src, dict)
            assert moved_src["applied"] is True
            moved_text = (repo / "src" / "pkg" / "sub" / "old.py").read_text(
                encoding="utf-8"
            )
            caller_text = (repo / "src" / "pkg" / "caller.py").read_text(
                encoding="utf-8"
            )
            assert "from pkg.dep import VAL" in moved_text
            assert "src.pkg" not in moved_text
            assert "from pkg.sub.old import read" in caller_text
            assert "src.pkg" not in caller_text
        finally:
            ingestor.__exit__(None, None, None)

    async def test_undo_rollback_preserves_after_mode_and_concurrent_commit_guard(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import importlib
        import os
        import stat

        tx_mod = importlib.import_module("codebase_rag.editing.transaction")

        repo = tmp_path / "proj"
        repo.mkdir()
        (repo / "src.sh").write_text("#!/bin/sh\necho new\n", encoding="utf-8")
        (repo / "dst.sh").write_text("#!/bin/sh\necho old\n", encoding="utf-8")
        if os.name != "nt":
            (repo / "src.sh").chmod(0o755)
            (repo / "dst.sh").chmod(0o644)
        ingestor, registry, _project = _setup_registry(repo)
        try:
            moved = await registry.move_file("src.sh", "dst.sh", overwrite=True)
            assert isinstance(moved, dict)
            assert moved["applied"] is True
            if os.name != "nt":
                assert stat.S_IMODE((repo / "dst.sh").stat().st_mode) & stat.S_IXUSR
                # Simulate `_save_history` failing during undo -> rollback restores 0755.
                orig_save = tx_mod._save_history

                def boom(_root: Path, _entries: list[dict]) -> None:
                    raise OSError("disk full")

                monkeypatch.setattr(tx_mod, "_save_history", boom)
                failed_undo = await registry.edits_undo(count=1)
                assert isinstance(failed_undo, dict)
                assert cs.DICT_KEY_ERROR in failed_undo
                assert stat.S_IMODE((repo / "dst.sh").stat().st_mode) & stat.S_IXUSR

                # Normal undo restores 0644 on `dst.sh`.
                monkeypatch.setattr(tx_mod, "_save_history", orig_save)
                ok_undo = await registry.edits_undo(count=1)
                assert isinstance(ok_undo, dict)
                assert cs.DICT_KEY_ERROR not in ok_undo
                assert not (
                    stat.S_IMODE((repo / "dst.sh").stat().st_mode) & stat.S_IXUSR
                )

            # Multi-step undo refuses a concurrent commit arriving between steps.
            await registry.write_file("one.py", "A = 1\n")
            await registry.write_file("two.py", "B = 2\n")
            orig_undo_newest = tx_mod._undo_newest
            injected = {"done": False}

            def interleave(
                root: Path, *, expected_id: str | None = None
            ) -> tx_mod.TransactionOutcome | None:
                res = orig_undo_newest(root, expected_id=expected_id)
                if not injected["done"]:
                    injected["done"] = True
                    (root / "concurrent.py").write_text("C = 3\n", encoding="utf-8")
                    tx_mod.record_file_mutation(
                        root, "concurrent.py", None, b"C = 3\n", _lock=False
                    )
                return res

            monkeypatch.setattr(tx_mod, "_undo_newest", interleave)
            conflict = await registry.edits_undo(count=2)
            assert isinstance(conflict, dict)
            assert cs.DICT_KEY_ERROR in conflict
            assert not (repo / "two.py").exists()
            assert (repo / "concurrent.py").read_text(encoding="utf-8") == "C = 3\n"
            assert (repo / "one.py").read_text(encoding="utf-8") == "A = 1\n"
        finally:
            ingestor.__exit__(None, None, None)

    async def test_lifecycle_project_validation_redaction_and_unindexed_undo(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 1. Unknown explicit project refused; custom rooted project auto-discovered;
        #    sensitive lifecycle diffs redacted even on dry_run.
        repo = tmp_path / "proj"
        repo.mkdir()
        (repo / "lib.py").write_text("def f(): return 1\n", encoding="utf-8")
        (repo / "app.py").write_text(
            "from lib import f\n\ndef main(): return f()\n", encoding="utf-8"
        )
        (repo / ".env").write_text("TOKEN=super_secret_token\n", encoding="utf-8")
        ingestor = MemgraphIngestor(
            host="localhost", port=7687, sqlite_path=str(tmp_path / "custom.sqlite")
        )
        ingestor.__enter__()
        try:
            parsers, queries = load_parsers()
            GraphUpdater(
                ingestor=ingestor,
                repo_path=repo,
                parsers=parsers,
                queries=queries,
                project_name="custom_name",
            ).run()
            registry = MCPToolsRegistry(
                project_root=str(repo),
                ingestor=ingestor,
                cypher_gen=MagicMock(),
            )
            bad_proj = await registry.delete_file("lib.py", project="misspelled")
            assert isinstance(bad_proj, dict)
            assert cs.DICT_KEY_ERROR in bad_proj
            assert (repo / "lib.py").exists()

            # Omitting `project` discovers `custom_name` rooted at `repo` and blocks delete.
            discovered = await registry.delete_file("lib.py")
            assert isinstance(discovered, dict)
            assert cs.DICT_KEY_ERROR in discovered
            assert discovered.get(cs.KEY_USAGES)
            assert (repo / "lib.py").exists()

            # Sensitive diffs are redacted on dry_run and applied delete/move.
            monkeypatch.setattr(settings, "ALLOW_SENSITIVE_WRITES", True)
            monkeypatch.setattr(settings, "ALLOW_SENSITIVE_READS", False)
            dry_del = await registry.delete_file(".env", dry_run=True)
            assert isinstance(dry_del, dict)
            assert "super_secret_token" not in dry_del["diff"]
            assert "redacted" in dry_del["diff"]

            dry_move = await registry.move_file(".env", ".env.bak", dry_run=True)
            assert isinstance(dry_move, dict)
            assert "super_secret_token" not in dry_move["diff"]
            assert "redacted" in dry_move["diff"]

            # Plain write after `project="custom_name"` targets `custom_name` for
            # BOTH the retained updater and the recovery marker (never mismatched).
            await registry.delete_file(".env", project="custom_name")
            assert registry._live_updater is not None
            assert registry._live_updater.project_name == "custom_name"
            assert registry._retained_updater_for(derive_project_name(repo)) is None
            marked_projects: list[str] = []
            orig_marker = registry._require_marker

            def track_marker(project_name: str, *, writing: bool) -> str | None:
                marked_projects.append(project_name)
                return orig_marker(project_name, writing=writing)

            monkeypatch.setattr(registry, "_require_marker", track_marker)
            await registry.write_file("extra.py", "def extra(): return 7\n")
            assert marked_projects
            assert set(marked_projects) == {"custom_name"}
            monkeypatch.setattr(registry, "_require_marker", orig_marker)

            # 2. Unindexed checkout: `edits_undo()` succeeds with graph_synced=False and no error.
            unindexed = tmp_path / "unindexed_repo"
            unindexed.mkdir()
            unindexed_reg = MCPToolsRegistry(
                project_root=str(unindexed),
                ingestor=ingestor,
                cypher_gen=MagicMock(),
            )
            await unindexed_reg.write_file("hello.txt", "hi\n")
            undone = await unindexed_reg.edits_undo(count=1)
            assert isinstance(undone, dict)
            assert cs.DICT_KEY_ERROR not in undone
            assert undone[cs.KEY_GRAPH_SYNCED] is False
            assert "hello.txt" in undone[cs.KEY_RESTORED_FILES]
            assert not (unindexed / "hello.txt").exists()
        finally:
            ingestor.__exit__(None, None, None)

    async def test_strict_baseline_and_cancellation_safe_surgical_replace(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import asyncio
        import threading

        repo = tmp_path / "proj"
        repo.mkdir()
        target = repo / "app.py"
        target.write_text("def f():\n    return 1\n", encoding="utf-8")
        ingestor, registry, _project = _setup_registry(repo)
        try:
            # 1. Unreadable existing file aborts before mutating anything.
            from codebase_rag.secure_files import ProjectFiles

            orig_read_bytes = ProjectFiles.read_bytes

            def deny_app(
                files_self: ProjectFiles, path: str | Path, *, resolve: bool = True
            ) -> bytes:
                resolved = files_self.resolve_path(path) if resolve else Path(path)
                if resolved == target.resolve():
                    raise PermissionError("unreadable")
                return orig_read_bytes(files_self, path, resolve=resolve)

            monkeypatch.setattr(ProjectFiles, "read_bytes", deny_app)
            denied = await registry.write_file("app.py", "def f():\n    return 99\n")
            assert "Error" in denied or "unreadable" in denied
            monkeypatch.setattr(ProjectFiles, "read_bytes", orig_read_bytes)
            assert target.read_text(encoding="utf-8") == "def f():\n    return 1\n"

            # 2. Cancelling `surgical_replace_code` mid-worker waits for history record.
            entered = threading.Event()
            release = threading.Event()
            orig_apply = type(registry.file_editor).apply_code_block

            def slow_apply(
                editor_self: FileEditor,
                file_path: str,
                target_block: str,
                replacement_block: str,
            ) -> EditResult:
                entered.set()
                release.wait(timeout=5.0)
                return orig_apply(
                    editor_self, file_path, target_block, replacement_block
                )

            monkeypatch.setattr(
                type(registry.file_editor), "apply_code_block", slow_apply
            )
            task = asyncio.create_task(
                registry.surgical_replace_code("app.py", "return 1", "return 2")
            )
            await asyncio.to_thread(entered.wait, 5.0)
            task.cancel()
            await asyncio.sleep(0.05)
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await task

            assert "return 2" in target.read_text(encoding="utf-8")
            shown = await registry.edits_show(count=1)
            assert isinstance(shown, dict)
            assert shown["count"] == 1
            assert shown[cs.KEY_TRANSACTIONS][0][cs.EDIT_KEY_FILES] == ["app.py"]
        finally:
            ingestor.__exit__(None, None, None)
