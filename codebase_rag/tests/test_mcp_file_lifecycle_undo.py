"""Tests for MCP file lifecycle and transactional undo tools (#3868)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag import graph_query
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
def _isolated_sqlite_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[None]:
    monkeypatch.setenv("CGR_SKIP_EMBEDDINGS", "1")
    monkeypatch.setattr(settings, "SKIP_EMBEDDINGS", True)
    monkeypatch.setattr(settings, "GRAPH_BACKEND", DIALECT_SQLITE)
    monkeypatch.setattr(settings, "CGR_HOME", tmp_path / "cgr_home")
    monkeypatch.setenv("CGR_HOME", str(tmp_path / "cgr_home"))
    monkeypatch.setattr(settings, "SQLITE_GRAPH_PATH", tmp_path / "graph.db")
    monkeypatch.setenv("SQLITE_GRAPH_PATH", str(tmp_path / "graph.db"))
    yield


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
