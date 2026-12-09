"""Tests for graph-native symbol CRUD operations: add_symbol, replace_symbol, delete_symbol (#3867)."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from typer.testing import CliRunner

from codebase_rag import constants as cs
from codebase_rag import graph_query
from codebase_rag.cli import app
from codebase_rag.config import settings
from codebase_rag.editing.crud import (
    CrudRefused,
    add_symbol,
    delete_symbol,
    replace_symbol,
)
from codebase_rag.editing.transaction import undo_last
from codebase_rag.graph_dialects import DIALECT_SQLITE
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.mcp.tools import MCPToolsRegistry
from codebase_rag.parser_loader import load_parsers
from codebase_rag.services.graph_service import MemgraphIngestor
from codebase_rag.types_defs import ReingestReport
from codebase_rag.utils.path_utils import derive_project_name


@pytest.fixture(autouse=True)
def _fast_sqlite_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CGR_SKIP_EMBEDDINGS", "1")
    monkeypatch.setattr(settings, "SKIP_EMBEDDINGS", True)
    monkeypatch.setattr(settings, "GRAPH_BACKEND", DIALECT_SQLITE)
    monkeypatch.setattr(settings, "CGR_HOME", tmp_path / "cgr_home")
    monkeypatch.setenv("CGR_HOME", str(tmp_path / "cgr_home"))
    monkeypatch.setattr(settings, "SQLITE_GRAPH_PATH", tmp_path / "graph.db")
    monkeypatch.setenv("SQLITE_GRAPH_PATH", str(tmp_path / "graph.db"))


def _index_repo(
    repo: Path,
    db_path: Path,
    *,
    exclude_paths: frozenset[str] | None = None,
    project: str | None = None,
) -> tuple[MemgraphIngestor, GraphUpdater, str]:
    settings.SQLITE_GRAPH_PATH = db_path
    parsers, queries = load_parsers()
    project = project or derive_project_name(repo)
    ingestor = MemgraphIngestor(host="localhost", port=7687)
    ingestor.__enter__()
    updater = GraphUpdater(
        ingestor=ingestor,
        repo_path=repo,
        parsers=parsers,
        queries=queries,
        project_name=project,
        exclude_paths=exclude_paths,
    )
    updater.run()
    return ingestor, updater, project


class TestAddSymbol:
    def test_add_function_to_existing_python_module(self, tmp_path: Path) -> None:
        repo = tmp_path / "proj"
        repo.mkdir()
        (repo / "util.py").write_text(
            "def existing(x: int) -> int:\n    return x + 1\n", encoding="utf-8"
        )
        ingestor, updater, project = _index_repo(repo, tmp_path / "graph.db")
        try:
            report = add_symbol(
                repo,
                ingestor.fetch_all,
                project,
                f"{project}.util",
                "def triple(n: int) -> int:\n    return n * 3\n",
                imports=["import math"],
                reingest=updater.reingest,
            )
            assert report.applied is True
            assert report.transaction_id
            assert report.verdict is not None
            assert report.verdict.ok
            text = (repo / "util.py").read_text(encoding="utf-8")
            assert "import math\n" in text
            assert "def triple(n: int) -> int:" in text
            defn = graph_query.definition(
                ingestor.fetch_all, project, f"{project}.util.triple", repo
            )
            assert defn["found"] is True
        finally:
            ingestor.__exit__(None, None, None)

    def test_add_method_to_python_class_and_empty_pass_class(
        self, tmp_path: Path
    ) -> None:
        repo = tmp_path / "proj"
        repo.mkdir()
        (repo / "svc.py").write_text(
            "class Service:\n"
            "    def start(self) -> int:\n"
            "        return 1\n\n\n"
            "class Empty:\n"
            "    pass\n",
            encoding="utf-8",
        )
        ingestor, updater, project = _index_repo(repo, tmp_path / "graph.db")
        try:
            r1 = add_symbol(
                repo,
                ingestor.fetch_all,
                project,
                "Service",
                "def stop(self) -> int:\n    return 0\n",
                reingest=updater.reingest,
            )
            assert r1.applied is True
            assert r1.verdict is not None
            assert r1.verdict.ok
            assert graph_query.definition(
                ingestor.fetch_all, project, f"{project}.svc.Service.stop", repo
            )["found"]

            r2 = add_symbol(
                repo,
                ingestor.fetch_all,
                project,
                f"{project}.svc.Empty",
                "def ping(self) -> bool:\n    return True\n",
                reingest=updater.reingest,
            )
            assert r2.applied is True
            content = (repo / "svc.py").read_text(encoding="utf-8")
            assert "    pass" not in content
            assert "    def ping(self) -> bool:\n        return True\n" in content
            assert graph_query.definition(
                ingestor.fetch_all, project, f"{project}.svc.Empty.ping", repo
            )["found"]
        finally:
            ingestor.__exit__(None, None, None)

    def test_add_method_to_ts_single_and_multiline_class(self, tmp_path: Path) -> None:
        repo = tmp_path / "proj"
        repo.mkdir()
        (repo / "box.ts").write_text(
            "export class Box {}\n\n"
            "export class Multi {\n"
            "  first(): number {\n"
            "    return 1;\n"
            "  }\n"
            "}\n",
            encoding="utf-8",
        )
        ingestor, updater, project = _index_repo(repo, tmp_path / "graph.db")
        try:
            r1 = add_symbol(
                repo,
                ingestor.fetch_all,
                project,
                f"{project}.box.Box",
                "size(): number {\n  return 0;\n}",
                reingest=updater.reingest,
            )
            assert r1.applied is True
            assert graph_query.definition(
                ingestor.fetch_all, project, f"{project}.box.Box.size", repo
            )["found"]

            r2 = add_symbol(
                repo,
                ingestor.fetch_all,
                project,
                f"{project}.box.Multi",
                "second(): number {\n  return 2;\n}",
                reingest=updater.reingest,
            )
            assert r2.applied is True
            assert graph_query.definition(
                ingestor.fetch_all, project, f"{project}.box.Multi.second", repo
            )["found"]
        finally:
            ingestor.__exit__(None, None, None)

    def test_add_function_creates_new_file_and_supports_go(
        self, tmp_path: Path
    ) -> None:
        repo = tmp_path / "proj"
        repo.mkdir()
        (repo / "main.py").write_text("def root():\n    return 0\n", encoding="utf-8")
        ingestor, updater, project = _index_repo(repo, tmp_path / "graph.db")
        try:
            report = add_symbol(
                repo,
                ingestor.fetch_all,
                project,
                "pkg/fresh.py",
                "def compute(x: int) -> float:\n    return math.sqrt(x)\n",
                imports=["import math"],
                reingest=updater.reingest,
            )
            assert report.applied is True
            assert (repo / "pkg/fresh.py").is_file()
            assert graph_query.definition(
                ingestor.fetch_all, project, f"{project}.pkg.fresh.compute", repo
            )["found"]
        finally:
            ingestor.__exit__(None, None, None)

    def test_add_symbol_creates_new_go_file_with_imports_after_package(
        self, tmp_path: Path
    ) -> None:
        parsers, _ = load_parsers()
        if cs.SupportedLanguage.GO not in parsers:
            pytest.skip("Go tree-sitter grammar unavailable")
        repo = tmp_path / "proj"
        repo.mkdir()
        (repo / "main.py").write_text("def root():\n    return 0\n", encoding="utf-8")
        ingestor, updater, project = _index_repo(repo, tmp_path / "graph.db")
        try:
            go_report = add_symbol(
                repo,
                ingestor.fetch_all,
                project,
                "calc.go",
                "package calc\n\nfunc Double(n int) int {\n\treturn n * 2\n}\n",
                imports=['import "fmt"'],
                reingest=updater.reingest,
            )
            assert go_report.applied is True
            go_text = (repo / "calc.go").read_text(encoding="utf-8")
            assert go_text.index("package calc") < go_text.index('import "fmt"')
            assert go_text.index('import "fmt"') < go_text.index("func Double")
        finally:
            ingestor.__exit__(None, None, None)

    def test_add_symbol_refusals_and_dry_run(self, tmp_path: Path) -> None:
        repo = tmp_path / "proj"
        repo.mkdir()
        (repo / "mod.py").write_text("def alpha(x):\n    return x\n", encoding="utf-8")
        ingestor, updater, project = _index_repo(repo, tmp_path / "graph.db")
        try:
            with pytest.raises(CrudRefused, match="already defines alpha"):
                add_symbol(
                    repo,
                    ingestor.fetch_all,
                    project,
                    f"{project}.mod",
                    "def alpha(x):\n    return x + 1\n",
                    reingest=updater.reingest,
                )

            with pytest.raises(CrudRefused, match="empty"):
                add_symbol(repo, ingestor.fetch_all, project, "mod.py", "   ")

            with pytest.raises(CrudRefused, match="outside"):
                add_symbol(
                    repo, ingestor.fetch_all, project, "../escape.py", "def x(): pass"
                )

            with pytest.raises(CrudRefused, match="sensitive|restricted"):
                add_symbol(repo, ingestor.fetch_all, project, ".env", "SECRET=1")

            with pytest.raises(CrudRefused, match="requires a class"):
                add_symbol(
                    repo,
                    ingestor.fetch_all,
                    project,
                    f"{project}.mod.alpha",
                    "def nested(): pass",
                )

            broken = add_symbol(
                repo,
                ingestor.fetch_all,
                project,
                "mod.py",
                "def broken(:\n    pass\n",
                reingest=updater.reingest,
            )
            assert broken.applied is False
            assert "parse" in broken.message.lower()
            assert "broken" not in (repo / "mod.py").read_text(encoding="utf-8")

            preview = add_symbol(
                repo,
                ingestor.fetch_all,
                project,
                "mod.py",
                "def beta():\n    return 2\n",
                dry_run=True,
                reingest=updater.reingest,
            )
            assert preview.applied is False
            assert "+def beta():" in preview.diff
            assert "beta" not in (repo / "mod.py").read_text(encoding="utf-8")
        finally:
            ingestor.__exit__(None, None, None)

    def test_add_symbol_rolls_back_duplicate_unless_allowed(
        self, tmp_path: Path
    ) -> None:
        repo = tmp_path / "proj"
        repo.mkdir()
        long_body = (
            "def original(items):\n"
            "    total = 0\n"
            "    for item in items:\n"
            "        if item > 10:\n"
            "            total += item * 2\n"
            "        elif item > 0:\n"
            "            total += item\n"
            "        else:\n"
            "            total -= 1\n"
            "    return total\n"
        )
        (repo / "calc.py").write_text(long_body, encoding="utf-8")
        ingestor, updater, project = _index_repo(repo, tmp_path / "graph.db")
        try:
            clone = long_body.replace("def original(", "def clone(")
            rolled_back = add_symbol(
                repo,
                ingestor.fetch_all,
                project,
                "calc.py",
                clone,
                allow_duplicates=False,
                reingest=updater.reingest,
            )
            assert rolled_back.applied is False
            assert rolled_back.verdict is not None
            assert not rolled_back.verdict.ok
            assert "def clone" not in (repo / "calc.py").read_text(encoding="utf-8")

            allowed = add_symbol(
                repo,
                ingestor.fetch_all,
                project,
                "calc.py",
                clone,
                allow_duplicates=True,
                reingest=updater.reingest,
            )
            assert allowed.applied is True
            assert "def clone" in (repo / "calc.py").read_text(encoding="utf-8")
        finally:
            ingestor.__exit__(None, None, None)


class TestReplaceSymbol:
    def test_replace_function_at_byte_zero_with_imports_and_method_reindent(
        self, tmp_path: Path
    ) -> None:
        repo = tmp_path / "proj"
        repo.mkdir()
        (repo / "calc.py").write_text(
            "def area(r: float) -> float:\n"
            "    return 3.14 * r * r\n\n\n"
            "class Calc:\n"
            "    def scale(self, v: int) -> int:\n"
            "        return v * 2\n",
            encoding="utf-8",
        )
        ingestor, updater, project = _index_repo(repo, tmp_path / "graph.db")
        try:
            r1 = replace_symbol(
                repo,
                ingestor.fetch_all,
                project,
                f"{project}.calc.area",
                "def area(r: float) -> float:\n    return math.pi * r * r\n",
                imports=["import math"],
                reingest=updater.reingest,
            )
            assert r1.applied is True
            assert r1.verdict is not None
            assert r1.verdict.ok
            content = (repo / "calc.py").read_text(encoding="utf-8")
            assert content.startswith("import math\n")
            assert "math.pi * r * r" in content

            r2 = replace_symbol(
                repo,
                ingestor.fetch_all,
                project,
                f"{project}.calc.Calc.scale",
                "def scale(self, v: int) -> int:\n    return v * 10\n",
                reingest=updater.reingest,
            )
            assert r2.applied is True
            content2 = (repo / "calc.py").read_text(encoding="utf-8")
            assert (
                "    def scale(self, v: int) -> int:\n        return v * 10\n"
                in content2
            )
        finally:
            ingestor.__exit__(None, None, None)

    def test_replace_symbol_parse_gate_and_strict_rollback(
        self, tmp_path: Path
    ) -> None:
        repo = tmp_path / "proj"
        repo.mkdir()
        (repo / "lib.py").write_text(
            "def target(x):\n    return x + 1\n", encoding="utf-8"
        )
        (repo / "app.py").write_text(
            "from lib import target\n\ndef run():\n    return target(5)\n",
            encoding="utf-8",
        )
        ingestor, updater, project = _index_repo(repo, tmp_path / "graph.db")
        try:
            bad_syntax = replace_symbol(
                repo,
                ingestor.fetch_all,
                project,
                f"{project}.lib.target",
                "def target(:\n    return 0\n",
                reingest=updater.reingest,
            )
            assert bad_syntax.applied is False
            assert "parse" in bad_syntax.message.lower()

            # Renaming inside replace_symbol leaves app.run dangling -> strict rolls back.
            rolled = replace_symbol(
                repo,
                ingestor.fetch_all,
                project,
                f"{project}.lib.target",
                "def renamed_away(x):\n    return x + 2\n",
                strict=True,
                reingest=updater.reingest,
            )
            assert rolled.applied is False
            assert rolled.verdict is not None
            assert not rolled.verdict.ok
            assert "def target(x):" in (repo / "lib.py").read_text(encoding="utf-8")
        finally:
            ingestor.__exit__(None, None, None)


class TestDeleteSymbol:
    def test_delete_unused_function_cleans_all_and_imports_and_supports_undo(
        self, tmp_path: Path
    ) -> None:
        repo = tmp_path / "proj"
        repo.mkdir()
        (repo / "lib.py").write_text(
            '__all__ = ("keep", "obsolete")\n\n'
            "def keep() -> int:\n"
            "    return 1\n\n\n"
            "def obsolete() -> int:\n"
            "    return 2\n",
            encoding="utf-8",
        )
        (repo / "consumer.py").write_text(
            "from lib import keep, obsolete\n\ndef run() -> int:\n    return keep()\n",
            encoding="utf-8",
        )
        ingestor, updater, project = _index_repo(repo, tmp_path / "graph.db")
        try:
            report = delete_symbol(
                repo,
                ingestor.fetch_all,
                project,
                f"{project}.lib.obsolete",
                reingest=updater.reingest,
            )
            assert report.applied is True
            assert report.verdict is not None
            assert report.verdict.ok
            assert "consumer.py" in report.removed_imports
            lib_text = (repo / "lib.py").read_text(encoding="utf-8")
            assert "def obsolete" not in lib_text
            assert '__all__ = ("keep",)' in lib_text
            assert "obsolete" not in (repo / "consumer.py").read_text(encoding="utf-8")
            assert not graph_query.definition(
                ingestor.fetch_all, project, f"{project}.lib.obsolete", repo
            )["found"]

            # Undo restores both lib.py and consumer.py cleanly.
            undone = undo_last(repo)
            assert undone
            assert undone[0].applied is True
            assert "def obsolete" in (repo / "lib.py").read_text(encoding="utf-8")
            assert "obsolete" in (repo / "consumer.py").read_text(encoding="utf-8")
        finally:
            ingestor.__exit__(None, None, None)

    def test_delete_sole_python_class_method_leaves_pass(self, tmp_path: Path) -> None:
        repo = tmp_path / "proj"
        repo.mkdir()
        (repo / "box.py").write_text(
            "class Box:\n    def only_method(self) -> int:\n        return 1\n",
            encoding="utf-8",
        )
        ingestor, updater, project = _index_repo(repo, tmp_path / "graph.db")
        try:
            report = delete_symbol(
                repo,
                ingestor.fetch_all,
                project,
                f"{project}.box.Box.only_method",
                reingest=updater.reingest,
            )
            assert report.applied is True
            assert "    pass\n" in (repo / "box.py").read_text(encoding="utf-8")
            assert graph_query.definition(
                ingestor.fetch_all, project, f"{project}.box.Box", repo
            )["found"]
        finally:
            ingestor.__exit__(None, None, None)

    def test_delete_refuses_when_used_and_force_overrides(self, tmp_path: Path) -> None:
        repo = tmp_path / "proj"
        repo.mkdir()
        (repo / "lib.py").write_text(
            "class Base:\n    def ping(self) -> int:\n        return 1\n\n\n"
            "def used() -> int:\n    return 42\n",
            encoding="utf-8",
        )
        (repo / "app.py").write_text(
            "from lib import Base, used\n\n"
            "class Child(Base):\n    pass\n\n\n"
            "def main() -> int:\n    return used()\n",
            encoding="utf-8",
        )
        ingestor, updater, project = _index_repo(repo, tmp_path / "graph.db")
        try:
            with pytest.raises(CrudRefused) as exc_info:
                delete_symbol(
                    repo,
                    ingestor.fetch_all,
                    project,
                    f"{project}.lib.used",
                    reingest=updater.reingest,
                )
            assert exc_info.value.usages
            assert any(
                u["owner"] == f"{project}.app.main" for u in exc_info.value.usages
            )

            with pytest.raises(CrudRefused) as class_exc:
                delete_symbol(
                    repo,
                    ingestor.fetch_all,
                    project,
                    f"{project}.lib.Base",
                    reingest=updater.reingest,
                )
            assert class_exc.value.usages

            forced = delete_symbol(
                repo,
                ingestor.fetch_all,
                project,
                f"{project}.lib.used",
                force=True,
                reingest=updater.reingest,
            )
            assert forced.applied is True
            assert forced.usages
            assert "def used" not in (repo / "lib.py").read_text(encoding="utf-8")
        finally:
            ingestor.__exit__(None, None, None)


class TestCrudCliAndMcp:
    def test_cli_crud_round_trip(self, tmp_path: Path) -> None:
        repo = tmp_path / "proj"
        repo.mkdir()
        (repo / "mod.py").write_text(
            "def keep() -> int:\n    return 1\n", encoding="utf-8"
        )
        db_path = settings.graph_db_file
        db_path.parent.mkdir(parents=True, exist_ok=True)
        ingestor, _updater, project = _index_repo(repo, db_path)
        ingestor.__exit__(None, None, None)

        runner = CliRunner()
        added = runner.invoke(
            app,
            [
                "add-symbol",
                f"{project}.mod",
                "--source",
                "def extra() -> int:\n    return 9\n",
                "--repo-path",
                str(repo),
            ],
        )
        assert added.exit_code == 0, added.output
        added_json = json.loads(added.stdout)
        assert added_json["applied"] is True

        replaced = runner.invoke(
            app,
            [
                "replace-symbol",
                f"{project}.mod.extra",
                "--source",
                "def extra() -> int:\n    return 10\n",
                "--repo-path",
                str(repo),
            ],
        )
        assert replaced.exit_code == 0, replaced.output
        assert "return 10" in (repo / "mod.py").read_text(encoding="utf-8")

        deleted = runner.invoke(
            app,
            [
                "delete-symbol",
                f"{project}.mod.extra",
                "--repo-path",
                str(repo),
            ],
        )
        assert deleted.exit_code == 0, deleted.output
        assert "def extra" not in (repo / "mod.py").read_text(encoding="utf-8")

    @pytest.mark.anyio
    async def test_mcp_crud_round_trip(self, tmp_path: Path) -> None:
        repo = tmp_path / "proj"
        repo.mkdir()
        (repo / "mod.py").write_text(
            "def keep() -> int:\n    return 1\n", encoding="utf-8"
        )
        (repo / "caller.py").write_text(
            "from mod import keep\n\ndef entry() -> int:\n    return keep()\n",
            encoding="utf-8",
        )
        ingestor, _updater, project = _index_repo(repo, tmp_path / "graph.db")
        try:
            registry = MCPToolsRegistry(
                project_root=str(repo),
                ingestor=ingestor,
                cypher_gen=MagicMock(),
            )
            add_res = await registry.add_symbol(
                target=f"{project}.mod",
                source="def created() -> int:\n    return 7\n",
            )
            assert isinstance(add_res, dict)
            assert add_res["applied"] is True

            rep_res = await registry.replace_symbol(
                qualified_name=f"{project}.mod.created",
                source="def created() -> int:\n    return 8\n",
            )
            assert isinstance(rep_res, dict)
            assert rep_res["applied"] is True

            refused_del = await registry.delete_symbol(
                qualified_name=f"{project}.mod.keep",
            )
            assert isinstance(refused_del, dict)
            assert cs.DICT_KEY_ERROR in refused_del
            assert refused_del[cs.KEY_USAGES]

            del_res = await registry.delete_symbol(
                qualified_name=f"{project}.mod.created",
            )
            assert isinstance(del_res, dict)
            assert del_res["applied"] is True
        finally:
            ingestor.__exit__(None, None, None)


class TestCrudEdgeCasesFromReviews:
    def test_replace_preserves_same_line_preceding_code_and_inserts_late_imports(
        self, tmp_path: Path
    ) -> None:
        repo = tmp_path / "proj"
        repo.mkdir()
        (repo / "inline.js").write_text(
            "function first() { return 1; } function second() { return 2; }\n",
            encoding="utf-8",
        )
        (repo / "late.py").write_text(
            "def early(x):\n    return x\n\nimport os\n",
            encoding="utf-8",
        )
        ingestor, updater, project = _index_repo(repo, tmp_path / "graph.db")
        try:
            r_js = replace_symbol(
                repo,
                ingestor.fetch_all,
                project,
                f"{project}.inline.second",
                "function second() { return 20; }",
                reingest=updater.reingest,
            )
            assert r_js.applied is True
            js_text = (repo / "inline.js").read_text(encoding="utf-8")
            assert "function first() { return 1; }" in js_text
            assert "function second() { return 20; }" in js_text

            r_py = replace_symbol(
                repo,
                ingestor.fetch_all,
                project,
                f"{project}.late.early",
                "def early(x):\n    return math.floor(x)\n",
                imports=["import math"],
                reingest=updater.reingest,
            )
            assert r_py.applied is True
            py_text = (repo / "late.py").read_text(encoding="utf-8")
            assert "import math" in py_text
            assert "math.floor(x)" in py_text
        finally:
            ingestor.__exit__(None, None, None)

    def test_add_method_to_inline_python_pass_class_and_local_import_ignored(
        self, tmp_path: Path
    ) -> None:
        repo = tmp_path / "proj"
        repo.mkdir()
        (repo / "inline_cls.py").write_text(
            "class InlineEmpty: pass\n\n"
            "def local_only():\n"
            "    import math\n"
            "    return math.pi\n",
            encoding="utf-8",
        )
        ingestor, updater, project = _index_repo(repo, tmp_path / "graph.db")
        try:
            r = add_symbol(
                repo,
                ingestor.fetch_all,
                project,
                f"{project}.inline_cls.InlineEmpty",
                "def area(self, r):\n    return math.pi * r\n",
                imports=["import math"],
                reingest=updater.reingest,
            )
            assert r.applied is True
            text = (repo / "inline_cls.py").read_text(encoding="utf-8")
            assert text.startswith("import math\n")
            assert "class InlineEmpty:\n    def area(self, r):" in text
            assert graph_query.definition(
                ingestor.fetch_all,
                project,
                f"{project}.inline_cls.InlineEmpty.area",
                repo,
            )["found"]
        finally:
            ingestor.__exit__(None, None, None)

    def test_add_symbol_detects_js_var_function_collision(self, tmp_path: Path) -> None:
        repo = tmp_path / "proj"
        repo.mkdir()
        (repo / "fns.js").write_text(
            "function helper() { return 1; }\n", encoding="utf-8"
        )
        ingestor, updater, project = _index_repo(repo, tmp_path / "graph.db")
        try:
            with pytest.raises(CrudRefused, match="already defines helper"):
                add_symbol(
                    repo,
                    ingestor.fetch_all,
                    project,
                    "fns.js",
                    "var helper = () => 2;",
                    allow_duplicates=True,
                    reingest=updater.reingest,
                )
        finally:
            ingestor.__exit__(None, None, None)

    def test_delete_single_line_class_method_keeps_class_and_scoped_all(
        self, tmp_path: Path
    ) -> None:
        repo = tmp_path / "proj"
        repo.mkdir()
        (repo / "box.js").write_text("class Box { only() {} }\n", encoding="utf-8")
        (repo / "scoped.py").write_text(
            '__all__ = ["save", "Service"]\n\n'
            "def save():\n    return 1\n\n\n"
            "class Service:\n    def save(self):\n        return 2\n",
            encoding="utf-8",
        )
        (repo / "pkg").mkdir()
        (repo / "pkg" / "lib.py").write_text(
            "def exported():\n    return 1\n", encoding="utf-8"
        )
        (repo / "pkg" / "__init__.py").write_text(
            "from .lib import exported\n", encoding="utf-8"
        )
        ingestor, updater, project = _index_repo(repo, tmp_path / "graph.db")
        try:
            r_js = delete_symbol(
                repo,
                ingestor.fetch_all,
                project,
                f"{project}.box.Box.only",
                reingest=updater.reingest,
            )
            assert r_js.applied is True
            assert "class Box" in (repo / "box.js").read_text(encoding="utf-8")
            assert graph_query.definition(
                ingestor.fetch_all, project, f"{project}.box.Box", repo
            )["found"]

            r_py = delete_symbol(
                repo,
                ingestor.fetch_all,
                project,
                f"{project}.scoped.Service.save",
                reingest=updater.reingest,
            )
            assert r_py.applied is True
            scoped_text = (repo / "scoped.py").read_text(encoding="utf-8")
            assert '__all__ = ["save", "Service"]' in scoped_text

            # Re-exported symbol in pkg/__init__.py must be refused unless forced.
            with pytest.raises(CrudRefused) as exc_info:
                delete_symbol(
                    repo,
                    ingestor.fetch_all,
                    project,
                    f"{project}.pkg.lib.exported",
                    reingest=updater.reingest,
                )
            assert any(u["path"] == "pkg/__init__.py" for u in exc_info.value.usages)
        finally:
            ingestor.__exit__(None, None, None)

    def test_strict_replace_rejects_broken_caller_arity(self, tmp_path: Path) -> None:
        repo = tmp_path / "proj"
        repo.mkdir()
        (repo / "lib.py").write_text(
            "def target(x):\n    return x + 1\n", encoding="utf-8"
        )
        (repo / "app.py").write_text(
            "from lib import target\n\ndef run():\n    return target(1)\n",
            encoding="utf-8",
        )
        ingestor, updater, project = _index_repo(repo, tmp_path / "graph.db")
        try:
            rolled = replace_symbol(
                repo,
                ingestor.fetch_all,
                project,
                f"{project}.lib.target",
                "def target(x, y):\n    return x + y\n",
                strict=True,
                reingest=updater.reingest,
            )
            assert rolled.applied is False
            assert rolled.verdict is not None
            assert not rolled.verdict.ok
            assert "def target(x):" in (repo / "lib.py").read_text(encoding="utf-8")
        finally:
            ingestor.__exit__(None, None, None)

    def test_commonjs_require_not_duplicated_and_strict_body_edit_ignores_unrelated_arity(
        self, tmp_path: Path
    ) -> None:
        repo = tmp_path / "proj"
        repo.mkdir()
        (repo / "cjs.js").write_text(
            "const fs = require('fs');\n\nfunction a() { return 1; }\n",
            encoding="utf-8",
        )
        (repo / "mixed.py").write_text(
            "def takes_one(a):\n    return a\n\n\n"
            "def preexisting_bad():\n    return takes_one(1, 2)\n\n\n"
            "def unrelated(x):\n    return x + 1\n",
            encoding="utf-8",
        )
        ingestor, updater, project = _index_repo(repo, tmp_path / "graph.db")
        try:
            r_cjs = add_symbol(
                repo,
                ingestor.fetch_all,
                project,
                "cjs.js",
                "function b() { return fs.existsSync('.'); }",
                imports=["const fs = require('fs');"],
                reingest=updater.reingest,
            )
            assert r_cjs.applied is True
            assert (repo / "cjs.js").read_text(encoding="utf-8").count(
                "const fs = require('fs');"
            ) == 1

            r_strict = replace_symbol(
                repo,
                ingestor.fetch_all,
                project,
                f"{project}.mixed.unrelated",
                "def unrelated(x):\n    return x + 100\n",
                strict=True,
                reingest=updater.reingest,
            )
            assert r_strict.applied is True
            assert "return x + 100" in (repo / "mixed.py").read_text(encoding="utf-8")

            # Introducing a broken call INSIDE the replaced symbol itself MUST roll back.
            r_broken_body = replace_symbol(
                repo,
                ingestor.fetch_all,
                project,
                f"{project}.mixed.unrelated",
                "def unrelated(x):\n    return takes_one(x, 2)\n",
                strict=True,
                reingest=updater.reingest,
            )
            assert r_broken_body.applied is False
            assert r_broken_body.verdict is not None
            assert not r_broken_body.verdict.ok
            assert "return x + 100" in (repo / "mixed.py").read_text(encoding="utf-8")

            # Same when the replacement ALSO renames the symbol.
            r_renamed_broken = replace_symbol(
                repo,
                ingestor.fetch_all,
                project,
                f"{project}.mixed.unrelated",
                "def renamed_broken(x):\n    return takes_one(x, 2)\n",
                strict=True,
                reingest=updater.reingest,
            )
            assert r_renamed_broken.applied is False
            assert r_renamed_broken.verdict is not None
            assert not r_renamed_broken.verdict.ok
            assert "def unrelated(x):" in (repo / "mixed.py").read_text(
                encoding="utf-8"
            )
        finally:
            ingestor.__exit__(None, None, None)

    def test_strict_replace_catches_invalid_decorator_and_dangling_importer(
        self, tmp_path: Path
    ) -> None:
        repo = tmp_path / "proj"
        repo.mkdir()
        (repo / "lib.py").write_text(
            "def deco(fn):\n    return fn\n\ndef target(x):\n    return x\n",
            encoding="utf-8",
        )
        (repo / "entry.py").write_text(
            "from lib import target\n\n__all__ = ['target']\n", encoding="utf-8"
        )
        ingestor, updater, project = _index_repo(repo, tmp_path / "graph.db")
        try:
            # strict=True without reingest must refuse before writing.
            with pytest.raises(CrudRefused, match="re-ingest"):
                replace_symbol(
                    repo,
                    ingestor.fetch_all,
                    project,
                    f"{project}.lib.target",
                    "def target(x):\n    return x + 1\n",
                    strict=True,
                )

            # Invalid decorator call on replaced definition must fail strict=True.
            bad_deco = replace_symbol(
                repo,
                ingestor.fetch_all,
                project,
                f"{project}.lib.target",
                "@deco(1, 2)\ndef target(x):\n    return x\n",
                strict=True,
                reingest=updater.reingest,
            )
            assert bad_deco.applied is False
            assert bad_deco.verdict is not None
            assert not bad_deco.verdict.ok
            assert "@deco" not in (repo / "lib.py").read_text(encoding="utf-8")

            # Renaming via replace_symbol(strict=True) with dangling re-export fails.
            dangling = replace_symbol(
                repo,
                ingestor.fetch_all,
                project,
                f"{project}.lib.target",
                "def renamed_target(x):\n    return x\n",
                strict=True,
                reingest=updater.reingest,
            )
            assert dangling.applied is False
            assert dangling.verdict is not None
            assert not dangling.verdict.ok
            assert any("dangling importers" in f for f in dangling.verdict.failures)
        finally:
            ingestor.__exit__(None, None, None)

    def test_add_symbol_collision_with_disambiguated_module_and_no_def_refused(
        self, tmp_path: Path
    ) -> None:
        repo = tmp_path / "proj"
        repo.mkdir()
        (repo / "util.py").write_text("def helper():\n    return 1\n", encoding="utf-8")
        (repo / "util.js").write_text(
            "function jsHelper() { return 2; }\n", encoding="utf-8"
        )
        ingestor, updater, project = _index_repo(repo, tmp_path / "graph.db")
        try:
            # Comment-only snippet has no definition -> refused.
            with pytest.raises(CrudRefused, match="no supported symbol"):
                add_symbol(repo, ingestor.fetch_all, project, "util.py", "# comment")

            # Exact disambiguated module QN targets util.py rather than creating a file.
            added = add_symbol(
                repo,
                ingestor.fetch_all,
                project,
                f"{project}.util.py",
                "def extra():\n    return 3\n",
                reingest=updater.reingest,
            )
            assert added.applied is True
            assert added.path == "util.py"
            assert not (repo / f"{project}.util.py").exists()

            # Path-based collision check uses the indexed disambiguated module QN.
            with pytest.raises(CrudRefused, match="already defines helper"):
                add_symbol(
                    repo,
                    ingestor.fetch_all,
                    project,
                    "util.py",
                    "def helper():\n    return 99\n",
                    dry_run=True,
                )
        finally:
            ingestor.__exit__(None, None, None)

    def test_add_symbol_rolls_back_when_file_excluded_from_graph(
        self, tmp_path: Path
    ) -> None:
        repo = tmp_path / "proj"
        repo.mkdir()
        (repo / "main.py").write_text("def root():\n    return 0\n", encoding="utf-8")
        ingestor, updater, project = _index_repo(
            repo,
            tmp_path / "graph.db",
            exclude_paths=frozenset({"ignored.py"}),
        )
        try:
            report = add_symbol(
                repo,
                ingestor.fetch_all,
                project,
                "ignored.py",
                "def extra():\n    return 1\n",
                reingest=updater.reingest,
            )
            assert report.applied is False
            assert report.verdict is not None
            assert not report.verdict.ok
            assert not (repo / "ignored.py").exists()
        finally:
            ingestor.__exit__(None, None, None)

    def test_replace_preserves_multiline_string_inserts_early_import_and_rejects_stale_source(
        self, tmp_path: Path
    ) -> None:
        repo = tmp_path / "proj"
        repo.mkdir()
        (repo / "mod.py").write_text(
            "def early(x):\n    return x\n\n"
            "import os\n\n"
            "class Box:\n"
            "    def show(self):\n"
            "        return 'old'\n",
            encoding="utf-8",
        )
        ingestor, updater, project = _index_repo(repo, tmp_path / "graph.db")
        try:
            # Import needed at definition time must be placed BEFORE `def early`.
            r_imp = replace_symbol(
                repo,
                ingestor.fetch_all,
                project,
                f"{project}.mod.early",
                "def early(x=math.pi):\n    return x\n",
                imports=["import math"],
                reingest=updater.reingest,
            )
            assert r_imp.applied is True
            text = (repo / "mod.py").read_text(encoding="utf-8")
            assert text.index("import math") < text.index("def early(x=math.pi):")

            # Multiline triple-quoted string content and whitespace lines survive reindent.
            r_str = replace_symbol(
                repo,
                ingestor.fetch_all,
                project,
                f"{project}.mod.Box.show",
                'def show(self):\n    return """line1\nline2\n   \nline3"""\n',
                reingest=updater.reingest,
            )
            assert r_str.applied is True
            ns: dict[str, object] = {}
            exec((repo / "mod.py").read_text(encoding="utf-8"), ns)
            box_cls = ns["Box"]
            assert callable(box_cls)
            show_fn = getattr(box_cls(), "show")
            assert show_fn() == "line1\nline2\n   \nline3"

            # If source no longer defines `early` on those lines, refuse instead of editing `keep`.
            updated = (
                (repo / "mod.py")
                .read_text(encoding="utf-8")
                .replace("def early(", "def keep(")
            )
            (repo / "mod.py").write_text(updated, encoding="utf-8")
            with pytest.raises(CrudRefused):
                replace_symbol(
                    repo,
                    ingestor.fetch_all,
                    project,
                    f"{project}.mod.early",
                    "def early():\n    return 0\n",
                    dry_run=True,
                )
        finally:
            ingestor.__exit__(None, None, None)

    def test_same_line_js_methods_selected_by_column(self, tmp_path: Path) -> None:
        parsers, _ = load_parsers()
        if cs.SupportedLanguage.JS not in parsers:
            pytest.skip("JavaScript tree-sitter grammar unavailable")
        repo = tmp_path / "proj"
        repo.mkdir()
        (repo / "pair.js").write_text(
            "class A { run() { return 1; } } class B { run() { return 2; } }\n",
            encoding="utf-8",
        )
        ingestor, updater, project = _index_repo(repo, tmp_path / "graph.db")
        try:
            r = replace_symbol(
                repo,
                ingestor.fetch_all,
                project,
                f"{project}.pair.A.run",
                "run() { return 10; }",
                reingest=updater.reingest,
            )
            assert r.applied is True
            text = (repo / "pair.js").read_text(encoding="utf-8")
            assert "class A { run() { return 10; } }" in text
            assert "class B { run() { return 2; } }" in text
        finally:
            ingestor.__exit__(None, None, None)

    def test_delete_reexport_docstring_all_string_literal_and_capture_gap(
        self, tmp_path: Path
    ) -> None:
        repo = tmp_path / "proj"
        repo.mkdir()
        (repo / "lib.py").write_text(
            '"""Example: __all__ = ["obsolete"]"""\n\n'
            '__all__ = ["obsolete", "keep"]\n\n'
            "def obsolete():\n    return 1\n\n"
            "def keep():\n    return 2\n",
            encoding="utf-8",
        )
        (repo / "api.py").write_text(
            'from lib import obsolete\n\n__all__ = ["obsolete"]\n', encoding="utf-8"
        )
        (repo / "consumer.py").write_text(
            'from lib import obsolete\n\nLABEL = "obsolete"\n', encoding="utf-8"
        )
        ingestor, updater, project = _index_repo(repo, tmp_path / "graph.db")
        try:
            # Explicit re-export in non-__init__.py api.py must block safe delete.
            with pytest.raises(CrudRefused) as exc_info:
                delete_symbol(
                    repo,
                    ingestor.fetch_all,
                    project,
                    f"{project}.lib.obsolete",
                    reingest=updater.reingest,
                )
            assert any(u["path"] == "api.py" for u in exc_info.value.usages)

            # Remove re-export from api.py and re-index; consumer.py still has string "obsolete".
            (repo / "api.py").write_text("X = 1\n", encoding="utf-8")
            updater.reingest(["api.py"])
            deleted = delete_symbol(
                repo,
                ingestor.fetch_all,
                project,
                f"{project}.lib.obsolete",
                reingest=updater.reingest,
            )
            assert deleted.applied is True
            lib_text = (repo / "lib.py").read_text(encoding="utf-8")
            # Docstring must stay intact; real __all__ must be cleaned.
            assert '"""Example: __all__ = ["obsolete"]"""' in lib_text
            assert '__all__ = ["keep"]' in lib_text
            # Unused import in consumer.py must be removed despite string literal "obsolete".
            consumer_text = (repo / "consumer.py").read_text(encoding="utf-8")
            assert "from lib import obsolete" not in consumer_text
            assert 'LABEL = "obsolete"' in consumer_text

            # Capture gap (omitted CALLS) must refuse safe delete unless force=True.
            ingestor.execute_write(
                "MATCH (p:Project {name: $name}) "
                "SET p.captured_relationships = ['DEFINES', 'IMPORTS']",
                {"name": project},
            )
            with pytest.raises(CrudRefused, match="omitted usage relationships"):
                delete_symbol(
                    repo,
                    ingestor.fetch_all,
                    project,
                    f"{project}.lib.keep",
                    dry_run=True,
                )
        finally:
            ingestor.__exit__(None, None, None)

    def test_transaction_refuses_stale_baseline_and_enforcer_reports_aborted_or_conflicted_rollback(
        self, tmp_path: Path
    ) -> None:
        from codebase_rag.editing.patcher import Patcher
        from codebase_rag.editing.transaction import (
            EditTransaction,
            TransactionConflict,
        )
        from codebase_rag.graph_updater import ReingestAborted

        repo = tmp_path / "proj"
        repo.mkdir()
        (repo / "mod.py").write_text("def target(x):\n    return x\n", encoding="utf-8")
        (repo / "caller.py").write_text(
            "from mod import target\n\ndef run():\n    return target(1)\n",
            encoding="utf-8",
        )
        ingestor, updater, project = _index_repo(repo, tmp_path / "graph.db")
        try:
            # Staging a patch whose file changed on disk since planning raises TransactionConflict.
            patcher = Patcher(repo)
            _ = patcher.source("mod.py")
            patcher.replace_span("mod.py", (0, 3), "def")
            (repo / "mod.py").write_text(
                "def target(x):\n    return x + 1  # concurrent\n", encoding="utf-8"
            )
            tx = EditTransaction(repo)
            with pytest.raises(TransactionConflict):
                patcher.stage_into(tx, check_unchanged=True)
            tx.rollback()

            # Staging a new file when another process already created it raises TransactionConflict.
            (repo / "raced.py").write_text("X = 1\n", encoding="utf-8")
            tx2 = EditTransaction(repo)
            with pytest.raises(TransactionConflict):
                tx2.stage("raced.py", b"Y = 2\n", expected_before=None)
            tx2.rollback()
            (repo / "raced.py").unlink()
            (repo / "mod.py").write_text(
                "def target(x):\n    return x\n", encoding="utf-8"
            )

            # Aborted reingest in strict mode rolls back files cleanly.
            def aborting_reingest(_paths: list[str]) -> ReingestReport:
                raise ReingestAborted("sync refused")

            aborted = replace_symbol(
                repo,
                ingestor.fetch_all,
                project,
                f"{project}.mod.target",
                "def target(x):\n    return x + 5\n",
                strict=True,
                reingest=aborting_reingest,
            )
            assert aborted.applied is False
            assert aborted.rollback_failed is False
            assert "return x\n" in (repo / "mod.py").read_text(encoding="utf-8")

            # Aborted reingest in advisory mode marks graph_incomplete=True.
            adv_aborted = replace_symbol(
                repo,
                ingestor.fetch_all,
                project,
                f"{project}.mod.target",
                "def target(x):\n    return x + 5\n",
                strict=False,
                reingest=aborting_reingest,
            )
            assert adv_aborted.applied is True
            assert adv_aborted.graph_incomplete is True
            (repo / "mod.py").write_text(
                "def target(x):\n    return x\n", encoding="utf-8"
            )
            updater.reingest(["mod.py"])

            # When rollback conflicts (file edited externally during reingest), applied stays True
            # and rollback_failed is True.
            def reingest_then_conflict(paths: list[str]) -> ReingestReport:
                res = updater.reingest(paths)
                (repo / "mod.py").write_text(
                    "def target(x, y):\n    return x + y  # external edit\n",
                    encoding="utf-8",
                )
                return res

            conflicted = replace_symbol(
                repo,
                ingestor.fetch_all,
                project,
                f"{project}.mod.target",
                "def target(x, y):\n    return x + y\n",
                strict=True,
                reingest=reingest_then_conflict,
            )
            assert conflicted.applied is True
            assert conflicted.rollback_failed is True
            assert conflicted.transaction_id != ""
            assert conflicted.verdict is not None
            assert not conflicted.verdict.ok
        finally:
            ingestor.__exit__(None, None, None)

    @pytest.mark.anyio
    async def test_mcp_delete_preview_incomplete_and_marker_error_propagation(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from contextlib import contextmanager

        from codebase_rag import sync_lock
        from codebase_rag.mcp.tools import MCPToolsRegistry

        repo = tmp_path / "proj"
        repo.mkdir()
        (repo / "mod.py").write_text(
            "def dead():\n    return 1\n\ndef alive():\n    return 2\n",
            encoding="utf-8",
        )
        ingestor, _updater, project = _index_repo(repo, tmp_path / "graph.db")
        try:
            registry = MCPToolsRegistry(
                project_root=str(repo),
                ingestor=ingestor,
                cypher_gen=MagicMock(),
            )
            # Incomplete graph must refuse delete_symbol even for dry_run=True.
            registry._graph_incomplete = True
            registry._incomplete_project = project
            preview_refused = await registry.delete_symbol(
                qualified_name=f"{project}.mod.dead", dry_run=True
            )
            assert isinstance(preview_refused, dict)
            assert cs.DICT_KEY_ERROR in preview_refused
            registry._graph_incomplete = False
            registry._incomplete_project = None

            # Verify delete_symbol apply acquires repo_sync_lock(..., wait=True).
            lock_calls: list[bool] = []
            orig_lock = sync_lock.repo_sync_lock

            @contextmanager
            def tracking_lock(root: Path, proj: str, *, wait: bool = False):
                lock_calls.append(wait)
                with orig_lock(root, proj, wait=wait):
                    yield

            monkeypatch.setattr(sync_lock, "repo_sync_lock", tracking_lock)

            # Failed marker clear after successful CRUD reingest propagates error
            # while keeping applied=True and transaction_id.
            monkeypatch.setattr(
                registry,
                "_require_marker_cleared",
                lambda _proj: "marker clear failed",
            )
            applied = await registry.delete_symbol(
                qualified_name=f"{project}.mod.dead", dry_run=False
            )
            assert isinstance(applied, dict)
            assert applied["applied"] is True
            assert applied["transaction_id"] != ""
            assert applied[cs.DICT_KEY_ERROR] == "marker clear failed"
            # Outer MCP lock + nested reingest lock both held with wait=True.
            assert lock_calls
            assert all(lock_calls)
            assert len(lock_calls) >= 2

            # Cold hydration that purged legacy structure (>0) must NOT clear marker.
            cleared_projects: list[str] = []
            monkeypatch.setattr(
                registry,
                "_require_marker_cleared",
                lambda proj: cleared_projects.append(proj) or None,
            )

            def fake_guarded(
                _proj: str,
                _clear_errors: list[str] | None = None,
                purged: list[int | None] | None = None,
                *,
                defer_clear: bool = False,
            ):
                _ = defer_clear
                registry._live_updater = _updater
                if purged is not None:
                    purged.append(3)
                return lambda _paths: None  # type: ignore[return-value]

            registry._live_updater = None
            monkeypatch.setattr(registry, "_guarded_rename_reingest", fake_guarded)
            _reingest, release = registry._signature_reingest(project)
            release(False)
            assert cleared_projects == []
        finally:
            ingestor.__exit__(None, None, None)

    def test_add_new_python_sibling_beside_js_and_delete_commented_all_export(
        self, tmp_path: Path
    ) -> None:
        parsers, _ = load_parsers()
        if cs.SupportedLanguage.JS not in parsers:
            pytest.skip("JavaScript tree-sitter grammar unavailable")
        repo = tmp_path / "proj"
        repo.mkdir()
        (repo / "util.js").write_text(
            "function jsHelper() { return 1; }\n", encoding="utf-8"
        )
        (repo / "exports.py").write_text(
            "__all__ = [\n"
            '    "obsolete",  # deprecated entry\n'
            '    "keep",  # keep this comment\n'
            "]\n\n"
            "def obsolete():\n    return 1\n\n"
            "def keep():\n    return 2\n",
            encoding="utf-8",
        )
        ingestor, updater, project = _index_repo(repo, tmp_path / "graph.db")
        try:
            # Creating util.py beside util.js predicts `project.util.py.extra`
            # and passes postcondition verification without rolling back.
            added = add_symbol(
                repo,
                ingestor.fetch_all,
                project,
                "util.py",
                "def extra():\n    return 42\n",
                reingest=updater.reingest,
            )
            assert added.applied is True
            assert (repo / "util.py").is_file()
            assert f"{project}.util.py.extra" in added.added_symbols

            # Deleting an exported symbol when `__all__` has comments must parse cleanly.
            deleted = delete_symbol(
                repo,
                ingestor.fetch_all,
                project,
                f"{project}.exports.obsolete",
                reingest=updater.reingest,
            )
            assert deleted.applied is True
            text = (repo / "exports.py").read_text(encoding="utf-8")
            assert '"obsolete"' not in text
            assert '"keep"' in text
            assert "# keep this comment" in text
            compile(text, "exports.py", "exec")
        finally:
            ingestor.__exit__(None, None, None)

    def test_round3_crud_regressions(self, tmp_path: Path) -> None:
        repo = tmp_path / "proj"
        repo.mkdir()
        (repo / "early.py").write_text(
            "def first():\n    return 1\n\nimport math\n\ndef second():\n    return math.sqrt(4)\n",
            encoding="utf-8",
        )
        (repo / "tup.py").write_text(
            "__all__ = (\n"
            '    "keep",  # stays\n'
            '    u"drop"  # removed without trailing comma\n'
            ")\n\n"
            "def keep():\n    return 1\n\n"
            "def drop():\n    return 2\n",
            encoding="utf-8",
        )
        ingestor, updater, project = _index_repo(repo, tmp_path / "graph.db")
        try:
            # 1. Duplicate symbol names inside a single add_symbol snippet are refused.
            with pytest.raises(CrudRefused, match="already defines dup"):
                add_symbol(
                    repo,
                    ingestor.fetch_all,
                    project,
                    "early.py",
                    "def dup():\n    return 1\n\ndef dup():\n    return 2\n",
                    dry_run=True,
                )

            # 2. Imports appearing AFTER the replaced definition are not treated as in scope.
            replaced = replace_symbol(
                repo,
                ingestor.fetch_all,
                project,
                f"{project}.early.first",
                "def first():\n    return math.sqrt(9)\n",
                imports=["import math"],
                reingest=updater.reingest,
            )
            assert replaced.applied is True
            early_text = (repo / "early.py").read_text(encoding="utf-8")
            assert early_text.index("import math") < early_text.index("def first")

            # 3. Commented 2-element tuple `__all__` with prefixed `u"drop"` keeps trailing comma.
            deleted = delete_symbol(
                repo,
                ingestor.fetch_all,
                project,
                f"{project}.tup.drop",
                reingest=updater.reingest,
            )
            assert deleted.applied is True
            tup_text = (repo / "tup.py").read_text(encoding="utf-8")
            tree = ast.parse(tup_text)
            all_assign = next(
                node
                for node in tree.body
                if isinstance(node, ast.Assign)
                and any(
                    isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets
                )
            )
            evaluated = ast.literal_eval(all_assign.value)
            assert evaluated == ("keep",)
            assert isinstance(evaluated, tuple)

            # 4. Non-ReingestAborted ValueError during strict reingest still runs rollback reingest.
            calls: list[list[str]] = []

            def flaky_reingest(paths: list[str]):
                calls.append(list(paths))
                if len(calls) == 1:
                    raise ValueError("mid-write graph error")
                return updater.reingest(paths)

            rolled = replace_symbol(
                repo,
                ingestor.fetch_all,
                project,
                f"{project}.tup.keep",
                "def keep():\n    return 99\n",
                strict=True,
                reingest=flaky_reingest,
            )
            assert rolled.applied is False
            assert rolled.graph_incomplete is False
            assert len(calls) == 2
        finally:
            ingestor.__exit__(None, None, None)

    @pytest.mark.asyncio
    async def test_mcp_add_replace_sync_lock_and_deferred_marker_clear(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from contextlib import contextmanager

        from codebase_rag import sync_lock
        from codebase_rag.mcp.tools import MCPToolsRegistry

        repo = tmp_path / "proj"
        repo.mkdir()
        (repo / "lib.py").write_text(
            "def target(x):\n    return x + 1\n", encoding="utf-8"
        )
        (repo / "caller.py").write_text(
            "from lib import target\n\ndef run():\n    return target(1)\n",
            encoding="utf-8",
        )
        ingestor, _updater, project = _index_repo(repo, tmp_path / "graph.db")
        try:
            registry = MCPToolsRegistry(
                project_root=str(repo),
                ingestor=ingestor,
                cypher_gen=MagicMock(),
            )
            lock_calls: list[bool] = []
            orig_lock = sync_lock.repo_sync_lock

            @contextmanager
            def tracking_lock(root: Path, proj: str, *, wait: bool = False):
                lock_calls.append(wait)
                with orig_lock(root, proj, wait=wait):
                    yield

            monkeypatch.setattr(sync_lock, "repo_sync_lock", tracking_lock)

            # add_symbol acquires repo_sync_lock(wait=True).
            added = await registry.add_symbol(
                target="lib.py",
                source="def extra():\n    return 7\n",
            )
            assert isinstance(added, dict)
            assert added["applied"] is True
            assert len(lock_calls) >= 2
            assert all(lock_calls)

            # Strict replace_symbol rollback keeps :IncompleteRun down between
            # initial re-ingest and rollback re-ingest, clearing only once at the end.
            events: list[str] = []
            assert registry._live_updater is not None
            orig_reingest = registry._live_updater.reingest
            orig_clear = registry._require_marker_cleared

            def spy_reingest(paths: list[str], **kwargs):
                events.append("reingest")
                return orig_reingest(paths, **kwargs)

            def spy_clear(proj: str) -> str | None:
                events.append("clear")
                return orig_clear(proj)

            monkeypatch.setattr(registry._live_updater, "reingest", spy_reingest)
            monkeypatch.setattr(registry, "_require_marker_cleared", spy_clear)

            lock_calls.clear()
            rolled = await registry.replace_symbol(
                qualified_name=f"{project}.lib.target",
                source="def target(x, y):\n    return x + y\n",
                strict=True,
            )
            assert isinstance(rolled, dict)
            assert rolled["applied"] is False
            assert len(lock_calls) >= 2
            assert all(lock_calls)
            assert events == ["reingest", "reingest", "clear"]
        finally:
            ingestor.__exit__(None, None, None)

    def test_add_new_file_sibling_reconciliation_variants(self, tmp_path: Path) -> None:
        parsers, _ = load_parsers()
        if (
            cs.SupportedLanguage.JS not in parsers
            or cs.SupportedLanguage.TS not in parsers
        ):
            pytest.skip("JS/TS tree-sitter grammars unavailable")
        repo = tmp_path / "proj"
        repo.mkdir()
        (repo / "excluded_stem.js").write_text(
            "function ignoredJs() { return 1; }\n", encoding="utf-8"
        )
        (repo / "decl_stem.d.ts").write_text(
            "export declare function declaredOnly(): number;\n", encoding="utf-8"
        )
        (repo / "same_fam.ts").write_text(
            "export function tsFunc(): number { return 1; }\n", encoding="utf-8"
        )
        ingestor, updater, project = _index_repo(
            repo,
            tmp_path / "graph.db",
            exclude_paths=frozenset({"excluded_stem.js"}),
        )
        try:
            # 1. Excluded util.js must NOT trigger cross-language disambiguation for util.py.
            r_excl = add_symbol(
                repo,
                ingestor.fetch_all,
                project,
                "excluded_stem.py",
                "def py_only():\n    return 1\n",
                reingest=updater.reingest,
            )
            assert r_excl.applied is True
            assert f"{project}.excluded_stem.py_only" in r_excl.added_symbols

            # 2. Adding .ts beside indexed .d.ts re-keys .d.ts without tripping no_unexpected_rename.
            r_ts = add_symbol(
                repo,
                ingestor.fetch_all,
                project,
                "decl_stem.ts",
                "export function implOnly(): number { return 2; }\n",
                reingest=updater.reingest,
            )
            assert r_ts.applied is True
            assert f"{project}.decl_stem.implOnly" in r_ts.added_symbols

            # 3. Adding .js beside indexed .ts reconciles flux-stem ownership in filename order.
            r_js = add_symbol(
                repo,
                ingestor.fetch_all,
                project,
                "same_fam.js",
                "export function jsFunc() { return 3; }\n",
                reingest=updater.reingest,
            )
            assert r_js.applied is True
            assert f"{project}.same_fam.jsFunc" in r_js.added_symbols
        finally:
            ingestor.__exit__(None, None, None)

    @pytest.mark.asyncio
    async def test_greptile_round4_overloads_js_require_dmts_and_repair(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        parsers, _ = load_parsers()
        if (
            cs.SupportedLanguage.JS not in parsers
            or cs.SupportedLanguage.TS not in parsers
        ):
            pytest.skip("JS/TS tree-sitter grammars unavailable")
        repo = tmp_path / "proj"
        repo.mkdir()
        (repo / "ov.py").write_text(
            "from typing import overload\n\ndef seed():\n    return 0\n",
            encoding="utf-8",
        )
        (repo / "cjs_late.js").write_text(
            'function early() { return 1; }\n\nconst fs = require("fs");\n\n'
            'function later() { return fs.existsSync("."); }\n',
            encoding="utf-8",
        )
        (repo / "decl_pair.d.mts").write_text(
            "export interface FromMts { a: number; }\n", encoding="utf-8"
        )
        ingestor, updater, project = _index_repo(repo, tmp_path / "graph.db")
        try:
            # 1. Valid Python @overload stubs (including aliased `as ov`) must not be refused.
            ov_added = add_symbol(
                repo,
                ingestor.fetch_all,
                project,
                "ov.py",
                "@overload\ndef parse(x: int) -> int: ...\n\n"
                "@overload\ndef parse(x: str) -> str: ...\n\n"
                "def parse(x: int | str) -> int | str:\n    return x\n",
                reingest=updater.reingest,
            )
            assert ov_added.applied is True
            assert f"{project}.ov.parse" in ov_added.added_symbols

            aliased_ov = add_symbol(
                repo,
                ingestor.fetch_all,
                project,
                "ov_alias.py",
                "@ov\ndef coerce(x: int) -> int: ...\n\n"
                "@ov\ndef coerce(x: str) -> str: ...\n\n"
                "def coerce(x: int | str) -> int | str:\n    return x\n",
                imports=["from typing import overload as ov"],
                reingest=updater.reingest,
            )
            assert aliased_ov.applied is True
            assert f"{project}.ov_alias.coerce" in aliased_ov.added_symbols

            # 2. Replacing JS function before `const fs = require("fs");` must not duplicate it.
            js_rep = replace_symbol(
                repo,
                ingestor.fetch_all,
                project,
                f"{project}.cjs_late.early",
                'function early() { return fs.existsSync("."); }',
                imports=['const fs = require("fs");'],
                reingest=updater.reingest,
            )
            assert js_rep.applied is True
            assert (repo / "cjs_late.js").read_text(encoding="utf-8").count(
                'const fs = require("fs");'
            ) == 1

            # 3. Adding `decl_pair.d.ts` beside indexed `decl_pair.d.mts` predicts `.ts`.
            dts_added = add_symbol(
                repo,
                ingestor.fetch_all,
                project,
                "decl_pair.d.ts",
                "export interface FromTs { x: number; }\n",
                reingest=updater.reingest,
            )
            assert dts_added.applied is True
            assert f"{project}.decl_pair.ts.FromTs" in dts_added.added_symbols

            # 4. Mutating re-ingest failure followed by successful rollback re-ingest
            #    must clear both the durable marker and in-process `_graph_incomplete`.
            registry = MCPToolsRegistry(
                project_root=str(repo),
                ingestor=ingestor,
                cypher_gen=MagicMock(),
            )
            registry._live_updater = updater
            orig_reingest = updater.reingest
            call_count = 0

            def fail_mutating_then_succeed(paths: list[str], **kwargs):
                nonlocal call_count
                call_count += 1
                if call_count == 1:
                    before_write = kwargs.get("before_write")
                    if before_write is not None:
                        before_write()
                    raise RuntimeError("simulated mid-write failure")
                return orig_reingest(paths, **kwargs)

            monkeypatch.setattr(updater, "reingest", fail_mutating_then_succeed)
            monkeypatch.setattr(registry, "_reingest_mutated", lambda _u, _e: True)
            rolled = await registry.replace_symbol(
                qualified_name=f"{project}.ov.seed",
                source="def seed():\n    return 99\n",
                strict=True,
            )
            assert isinstance(rolled, dict)
            assert rolled["applied"] is False
            assert rolled["graph_incomplete"] is False
            assert call_count == 2
            assert registry._graph_incomplete is False
            assert (
                registry._incomplete_refusal(project, cs.MCPToolName.ADD_SYMBOL) is None
            )
        finally:
            ingestor.__exit__(None, None, None)

    def test_coderabbit_crud_edge_cases_siblings_dunder_all_overloads_and_cjs(
        self, tmp_path: Path
    ) -> None:
        parsers, _ = load_parsers()
        if (
            cs.SupportedLanguage.JS not in parsers
            or cs.SupportedLanguage.TS not in parsers
        ):
            pytest.skip("JS/TS tree-sitter grammars unavailable")
        repo = tmp_path / "proj"
        repo.mkdir()
        (repo / "util.ts").write_text(
            "export function helper(): number { return 1; }\n", encoding="utf-8"
        )
        (repo / "a.js").write_text("function seed() { return 1; }\n", encoding="utf-8")
        (repo / "a" / "py").mkdir(parents=True)
        (repo / "a" / "py.py").write_text(
            "def from_a_py():\n    return 1\n", encoding="utf-8"
        )
        (repo / "a" / "py" / "py.py").write_text(
            "def extra():\n    return 2\n", encoding="utf-8"
        )
        (repo / "exports_concat.py").write_text(
            '__all__ = ["obso" "lete", "keep"]\n\n'
            "def obsolete():\n    return 1\n\n"
            "def keep():\n    return 2\n",
            encoding="utf-8",
        )
        (repo / "exports_tuple.py").write_text(
            '__all__ = (\n    "keep"  # comment\n    ,\n    "drop"\n)\n\n'
            "def keep():\n    return 1\n\n"
            "def drop():\n    return 2\n",
            encoding="utf-8",
        )
        (repo / "cjs_move.js").write_text(
            'class Early {}\nconst Base = require("./base");\n', encoding="utf-8"
        )
        (repo / "cjs_blocked.js").write_text(
            'class Early {}\nsetup();\nconst Base = require("./base");\n',
            encoding="utf-8",
        )
        (repo / "base.js").write_text(
            "class Base {}\nmodule.exports = Base;\n", encoding="utf-8"
        )
        ingestor, updater, project = _index_repo(repo, tmp_path / "graph.db")
        try:
            # 1. Same-name sibling addition passes require_added when QN moves to new file.
            same_name = add_symbol(
                repo,
                ingestor.fetch_all,
                project,
                "util.js",
                "export function helper() { return 2; }\n",
                reingest=updater.reingest,
            )
            assert same_name.applied is True, same_name.message
            assert f"{project}.util.helper" in same_name.added_symbols

            # 2. Fallback name owned by unrelated `a/py/py.py` still refuses on collision.
            with pytest.raises(CrudRefused):
                add_symbol(
                    repo,
                    ingestor.fetch_all,
                    project,
                    "a.py",
                    "def extra():\n    return 9\n",
                    dry_run=True,
                )

            # 3. Adjacent string literal in __all__ is removed when deleting `obsolete`.
            del_concat = delete_symbol(
                repo,
                ingestor.fetch_all,
                project,
                f"{project}.exports_concat.obsolete",
                reingest=updater.reingest,
            )
            assert del_concat.applied is True, del_concat.message
            assert "obso" not in (repo / "exports_concat.py").read_text(
                encoding="utf-8"
            )

            # 4. Tuple __all__ with comment before comma keeps single comma without error.
            del_tuple = delete_symbol(
                repo,
                ingestor.fetch_all,
                project,
                f"{project}.exports_tuple.drop",
                reingest=updater.reingest,
            )
            assert del_tuple.applied is True, del_tuple.message
            tuple_src = (repo / "exports_tuple.py").read_text(encoding="utf-8")
            assert ",," not in tuple_src
            assert '"keep"' in tuple_src
            assert '"drop"' not in tuple_src

            # 5a. Safe eager CJS require moves above `class Early extends Base {}`.
            moved = replace_symbol(
                repo,
                ingestor.fetch_all,
                project,
                f"{project}.cjs_move.Early",
                "class Early extends Base {}",
                imports=['const Base = require("./base");'],
                reingest=updater.reingest,
            )
            assert moved.applied is True, moved.message
            moved_src = (repo / "cjs_move.js").read_text(encoding="utf-8")
            assert moved_src.count('const Base = require("./base");') == 1
            assert moved_src.index('const Base = require("./base");') < moved_src.index(
                "class Early extends Base {}"
            )

            # 5b. Unsafe eager CJS require with intervening side effect is refused.
            with pytest.raises(CrudRefused):
                replace_symbol(
                    repo,
                    ingestor.fetch_all,
                    project,
                    f"{project}.cjs_blocked.Early",
                    "class Early extends Base {}",
                    imports=['const Base = require("./base");'],
                    reingest=updater.reingest,
                )

            # 6. Eligible unindexed on-disk sibling `unsynced.js` disambiguates `unsynced.ts`.
            (repo / "unsynced.js").write_text(
                "export function fromJs() { return 1; }\n", encoding="utf-8"
            )
            unsynced = add_symbol(
                repo,
                ingestor.fetch_all,
                project,
                "unsynced.ts",
                "export function fromTs(): number { return 2; }\n",
                reingest=updater.reingest,
            )
            assert unsynced.applied is True, unsynced.message
            assert f"{project}.unsynced.ts.fromTs" in unsynced.added_symbols

            # 7. Custom `def overload` must not be misclassified as `typing.overload`.
            with pytest.raises(CrudRefused):
                add_symbol(
                    repo,
                    ingestor.fetch_all,
                    project,
                    "custom_ov.py",
                    "def overload(fn):\n    return fn\n\n"
                    "@overload\ndef parse(x):\n    return x\n\n"
                    "def parse(x):\n    return x\n",
                    dry_run=True,
                )
        finally:
            ingestor.__exit__(None, None, None)

    @pytest.mark.asyncio
    async def test_mcp_crud_skipped_file_and_hydration_purge_marker(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        repo = tmp_path / "proj"
        repo.mkdir()
        (repo / "lib.py").write_text("def target():\n    return 1\n", encoding="utf-8")
        ingestor, _updater, project = _index_repo(repo, tmp_path / "graph.db")
        try:
            # 8. Strict MCP replace_symbol on a file newly added to .cgrignore rolls back.
            (repo / ".cgrignore").write_text("lib.py\n", encoding="utf-8")
            registry = MCPToolsRegistry(
                project_root=str(repo),
                ingestor=ingestor,
                cypher_gen=MagicMock(),
            )
            res = await registry.replace_symbol(
                qualified_name=f"{project}.lib.target",
                source="def target():\n    return 2\n",
                strict=True,
            )
            assert isinstance(res, dict)
            assert res["applied"] is False
            assert res["graph_incomplete"] is False
            assert "return 1" in (repo / "lib.py").read_text(encoding="utf-8")

            # 9. Cold hydration that purged legacy structure keeps marker up after edit.
            (repo / ".cgrignore").unlink()
            registry2 = MCPToolsRegistry(
                project_root=str(repo),
                ingestor=ingestor,
                cypher_gen=MagicMock(),
            )
            orig_hydrate = registry2._hydrate_reingest_updater

            def fake_hydrate(proj: str, purged: list[int | None] | None = None):
                up = orig_hydrate(proj, purged)
                if purged is not None:
                    purged[:] = [2]
                return up

            monkeypatch.setattr(registry2, "_hydrate_reingest_updater", fake_hydrate)
            clear_calls: list[str] = []
            orig_clear = registry2._require_marker_cleared

            def spy_clear(proj: str) -> str | None:
                clear_calls.append(proj)
                return orig_clear(proj)

            monkeypatch.setattr(registry2, "_require_marker_cleared", spy_clear)
            ok = await registry2.replace_symbol(
                qualified_name=f"{project}.lib.target",
                source="def target():\n    return 3\n",
                strict=True,
            )
            assert isinstance(ok, dict)
            assert ok["applied"] is True
            assert ok["transaction_id"]
            assert ok["graph_incomplete"] is True
            assert cs.DICT_KEY_ERROR in ok
            assert "rebuild" in ok[cs.DICT_KEY_ERROR]
            assert clear_calls == []
            assert (
                registry2._incomplete_refusal(project, cs.MCPToolName.ADD_SYMBOL)
                is not None
            )
        finally:
            ingestor.__exit__(None, None, None)

    def test_coderabbit_round2_crud_correctness_and_safety(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Regressions for strict default removal, AST collisions, project history,
        __all__ +=, inline suite imports, empty replace definitions, notebooks,
        same-line CJS anchors, dot-only stems, and post-measure rekey recovery."""
        from codebase_rag import graph_updater as gu
        from codebase_rag.editing import crud_shared
        from codebase_rag.editing.transaction import load_history

        # 10. Dot-only module stem never raises in `_stem_key`.
        assert gu._stem_key("pkg/..d.ts") == "pkg/."
        assert gu._stem_key("pkg/foo.d.ts") == "pkg/foo"
        assert gu._stem_key("pkg/foo.ts") == "pkg/foo"

        repo = tmp_path / "repo_dir"
        repo.mkdir()
        (repo / "lib.py").write_text(
            "def other(a):\n"
            "    return a\n\n"
            "def unrelated():\n"
            "    return other(1, 2)\n\n"
            "def target(x=1):\n"
            "    return x\n\n"
            "def run():\n"
            "    return target()\n\n"
            "__all__ = ['target']\n"
            "__all__ += ['obsolete']\n\n"
            "def obsolete():\n"
            "    return 0\n",
            encoding="utf-8",
        )
        (repo / "inline_use.py").write_text(
            "def check():\n    return True\n\nif check(): from lib import obsolete\n",
            encoding="utf-8",
        )
        (repo / "same_line.js").write_text(
            'const fs = require("fs"); class Early {}\n',
            encoding="utf-8",
        )
        (repo / "analysis.ipynb").write_text(
            '{"cells": [{"cell_type": "code", "source": ["def nb():\\n", "    return 1\\n"]}], '
            '"metadata": {}, "nbformat": 4, "nbformat_minor": 5}\n',
            encoding="utf-8",
        )
        custom_proj = "custom_proj"
        ingestor, updater, _ = _index_repo(
            repo, tmp_path / "r2.db", project=custom_proj
        )
        try:
            # 1. Strict replacement removing a default rejects newly broken external caller `run()`.
            rep_bad = replace_symbol(
                repo,
                ingestor.fetch_all,
                custom_proj,
                f"{custom_proj}.lib.target",
                "def target(x):\n    return x\n",
                strict=True,
                reingest=updater.reingest,
            )
            assert rep_bad.applied is False
            assert rep_bad.verdict is not None
            assert not rep_bad.verdict.ok
            assert "def target(x=1):" in (repo / "lib.py").read_text(encoding="utf-8")

            # 6. Comment-only / statement-only replacement is refused in preview and apply.
            with pytest.raises(CrudRefused):
                replace_symbol(
                    repo,
                    ingestor.fetch_all,
                    custom_proj,
                    f"{custom_proj}.lib.obsolete",
                    "# placeholder\n",
                    dry_run=True,
                )
            with pytest.raises(CrudRefused):
                replace_symbol(
                    repo,
                    ingestor.fetch_all,
                    custom_proj,
                    f"{custom_proj}.lib.obsolete",
                    "pass\n",
                )

            # 4 & 5. Deleting `obsolete` cleans `__all__ += ['obsolete']` and keeps `if check(): pass`.
            del_rep = delete_symbol(
                repo,
                ingestor.fetch_all,
                custom_proj,
                f"{custom_proj}.lib.obsolete",
                reingest=updater.reingest,
            )
            assert del_rep.applied is True
            assert "'obsolete'" not in (repo / "lib.py").read_text(encoding="utf-8")
            inline_text = (repo / "inline_use.py").read_text(encoding="utf-8")
            assert "if check(): pass" in inline_text

            # 3. Committed CRUD transactions record the custom project name in history.
            history = load_history(repo)
            assert any(
                rec.get(cs.EDIT_KEY_ID) == del_rep.transaction_id
                and rec.get(cs.EDIT_KEY_PROJECT) == custom_proj
                for rec in history
            )

            # 2. Unindexed disk addition in target scope is caught by AST collision check.
            (repo / "lib.py").write_text(
                (repo / "lib.py").read_text(encoding="utf-8")
                + "\ndef added_on_disk():\n    return 1\n",
                encoding="utf-8",
            )
            with pytest.raises(CrudRefused):
                add_symbol(
                    repo,
                    ingestor.fetch_all,
                    custom_proj,
                    "lib.py",
                    "def added_on_disk():\n    return 2\n",
                )

            # 7. Creating `analysis.py` beside indexed `analysis.ipynb` predicts bare `custom_proj.analysis`.
            nb_add = add_symbol(
                repo,
                ingestor.fetch_all,
                custom_proj,
                "analysis.py",
                "def extra():\n    return 42\n",
                reingest=updater.reingest,
            )
            assert nb_add.applied is True
            assert f"{custom_proj}.analysis.extra" in nb_add.added_symbols
            assert any(
                rec.get(cs.EDIT_KEY_ID) == nb_add.transaction_id
                and rec.get(cs.EDIT_KEY_PROJECT) == custom_proj
                for rec in load_history(repo)
            )

            # 8. Same-line CJS require + class keeps new require BEFORE `class Early extends Base`.
            js_rep = replace_symbol(
                repo,
                ingestor.fetch_all,
                custom_proj,
                f"{custom_proj}.same_line.Early",
                "class Early extends Base {}\n",
                imports=['const Base = require("./base");'],
                reingest=updater.reingest,
            )
            assert js_rep.applied is True
            js_text = (repo / "same_line.js").read_text(encoding="utf-8")
            assert js_text.index('const Base = require("./base");') < js_text.index(
                "class Early extends Base"
            )

            # 9. Post-measure rekey verification failure triggers strict undo + repair reingest.
            (repo / "util.ts").write_text(
                "export function helper() { return 1; }\n", encoding="utf-8"
            )
            updater.reingest(["util.ts"])
            repair_calls: list[list[str]] = []

            def spy_reingest(paths: list[str]):
                repair_calls.append(list(paths))
                return updater.reingest(paths)

            def boom_verify(_ctx: object) -> tuple[str, ...]:
                raise RuntimeError("rekey graph lookup failed")

            monkeypatch.setattr(crud_shared, "_verify_rekeyed_additions", boom_verify)
            rekey_add = add_symbol(
                repo,
                ingestor.fetch_all,
                custom_proj,
                "util.js",
                "export function helper() { return 2; }\n",
                reingest=spy_reingest,
            )
            assert rekey_add.applied is False
            assert rekey_add.graph_incomplete is False
            assert not (repo / "util.js").exists()
            assert len(repair_calls) == 2
        finally:
            ingestor.__exit__(None, None, None)

    @pytest.mark.anyio
    async def test_mcp_warm_crud_persists_writing_marker_before_commit(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Warm updater persists a writing=True marker before source commit and clears on no-write refusal."""
        from unittest.mock import MagicMock

        from codebase_rag.mcp.tools import MCPToolsRegistry

        repo = tmp_path / "warm_proj"
        repo.mkdir()
        (repo / "lib.py").write_text("def target():\n    return 1\n", encoding="utf-8")
        ingestor, updater, project = _index_repo(repo, tmp_path / "warm.db")
        try:
            registry = MCPToolsRegistry(
                project_root=str(repo),
                ingestor=ingestor,
                cypher_gen=MagicMock(),
            )
            registry._live_updater = updater
            observed_markers: list[bool | None] = []

            orig_replace = __import__(
                "codebase_rag.editing.crud", fromlist=["replace_symbol"]
            ).replace_symbol

            def spy_replace(*args: object, **kwargs: object):
                # Inspect persisted marker BEFORE source commit happens.
                observed_markers.append(registry._persisted_incomplete(project))
                return orig_replace(*args, **kwargs)

            monkeypatch.setattr("codebase_rag.editing.crud.replace_symbol", spy_replace)
            # 1. Refused before write -> marker was set to writing=True (not recoverable as read-only)
            #    and cleared cleanly on no-write refusal.
            refused = await registry.replace_symbol(
                qualified_name=f"{project}.lib.target",
                source="# not a definition\n",
                strict=True,
            )
            assert isinstance(refused, dict)
            assert cs.DICT_KEY_ERROR in refused
            assert observed_markers == [True]
            assert registry._persisted_incomplete(project) is False

            # 2. Successful warm edit -> marker was writing=True before commit and cleared after.
            ok = await registry.replace_symbol(
                qualified_name=f"{project}.lib.target",
                source="def target():\n    return 2\n",
                strict=True,
            )
            assert isinstance(ok, dict)
            assert ok["applied"] is True
            assert ok["graph_incomplete"] is False
            assert observed_markers == [True, True]
            assert registry._persisted_incomplete(project) is False
        finally:
            ingestor.__exit__(None, None, None)

    def test_delete_symbol_trims_orphan_blank_separator_lines_round_trip(
        self, tmp_path: Path
    ) -> None:
        """add_symbol -> delete_symbol leaves LF/CRLF modules and classes byte-identical (#3934)."""
        repo = tmp_path / "rt_proj"
        repo.mkdir()
        py_lf = b"def existing(x: int) -> int:\n    return x + 1\n"
        py_crlf = b"def existing(x: int) -> int:\r\n    return x + 1\r\n"
        py_cls = b"class Service:\n    def ping(self) -> bool:\n        return True\n"
        py_mid = (
            b"def first() -> int:\n"
            b"    return 1\n"
            b"\n\n"
            b"def middle() -> int:\n"
            b"    return 2\n"
            b"\n\n"
            b"def last() -> int:\n"
            b"    return 3\n"
        )
        ts_cls = (
            b"export class Calc {\n"
            b"  add(a: number): number {\n"
            b"    return a + 1;\n"
            b"  }\n"
            b"}\n"
        )
        (repo / "mod_lf.py").write_bytes(py_lf)
        (repo / "mod_crlf.py").write_bytes(py_crlf)
        (repo / "svc.py").write_bytes(py_cls)
        (repo / "mid.py").write_bytes(py_mid)
        (repo / "calc.ts").write_bytes(ts_cls)

        ingestor, updater, project = _index_repo(repo, tmp_path / "rt.db")
        try:
            # 1. Python LF module EOF round-trip.
            a1 = add_symbol(
                repo,
                ingestor.fetch_all,
                project,
                f"{project}.mod_lf",
                "def temp(y: int) -> int:\n    return y * 2\n",
                reingest=updater.reingest,
            )
            assert a1.applied is True
            d1 = delete_symbol(
                repo,
                ingestor.fetch_all,
                project,
                f"{project}.mod_lf.temp",
                reingest=updater.reingest,
            )
            assert d1.applied is True
            assert (repo / "mod_lf.py").read_bytes() == py_lf

            # 2. Python CRLF module EOF round-trip.
            a2 = add_symbol(
                repo,
                ingestor.fetch_all,
                project,
                f"{project}.mod_crlf",
                "def temp(y: int) -> int:\n    return y * 3\n",
                reingest=updater.reingest,
            )
            assert a2.applied is True
            d2 = delete_symbol(
                repo,
                ingestor.fetch_all,
                project,
                f"{project}.mod_crlf.temp",
                reingest=updater.reingest,
            )
            assert d2.applied is True
            assert (repo / "mod_crlf.py").read_bytes() == py_crlf

            # 3. Python class method at EOF round-trip.
            a3 = add_symbol(
                repo,
                ingestor.fetch_all,
                project,
                f"{project}.svc.Service",
                "def pong(self) -> bool:\n    return False\n",
                reingest=updater.reingest,
            )
            assert a3.applied is True
            d3 = delete_symbol(
                repo,
                ingestor.fetch_all,
                project,
                f"{project}.svc.Service.pong",
                reingest=updater.reingest,
            )
            assert d3.applied is True
            assert (repo / "svc.py").read_bytes() == py_cls

            # 4. TypeScript class method before closing `}` round-trip.
            a4 = add_symbol(
                repo,
                ingestor.fetch_all,
                project,
                f"{project}.calc.Calc",
                "sub(a: number): number {\n  return a - 1;\n}\n",
                reingest=updater.reingest,
            )
            assert a4.applied is True
            d4 = delete_symbol(
                repo,
                ingestor.fetch_all,
                project,
                f"{project}.calc.Calc.sub",
                reingest=updater.reingest,
            )
            assert d4.applied is True
            assert (repo / "calc.ts").read_bytes() == ts_cls

            # 5. Deleting a middle function preserves blank separator before `last`.
            d5 = delete_symbol(
                repo,
                ingestor.fetch_all,
                project,
                f"{project}.mid.middle",
                reingest=updater.reingest,
            )
            assert d5.applied is True
            assert (repo / "mid.py").read_bytes() == (
                b"def first() -> int:\n"
                b"    return 1\n"
                b"\n\n"
                b"def last() -> int:\n"
                b"    return 3\n"
            )
        finally:
            ingestor.__exit__(None, None, None)
