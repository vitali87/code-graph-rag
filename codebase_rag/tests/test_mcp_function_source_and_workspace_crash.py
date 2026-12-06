"""Issues #2758 and #3009: gate get_function_source on semantic extra and workspace crash/flow tools."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from codebase_rag import constants as cs
from codebase_rag.graph_dialects import DIALECT_SQLITE, get_dialect
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.mcp.tools import MCPToolsRegistry
from codebase_rag.parser_loader import load_parsers
from codebase_rag.services.graph_service import MemgraphIngestor
from codebase_rag.workspaces import WorkspaceConfig, WorkspaceRepo

pytestmark = [pytest.mark.anyio]


def _make_workspace(
    tmp_path: Path, members: tuple[tuple[str, str], ...]
) -> WorkspaceConfig:
    repos = []
    for dirname, project_name in members:
        repo_dir = tmp_path / dirname
        repo_dir.mkdir(exist_ok=True)
        repos.append(
            WorkspaceRepo(path=str(repo_dir.resolve()), project_name=project_name)
        )
    return WorkspaceConfig(name="wsdbg", repos=repos)


class TestGetFunctionSourceGating:
    def test_get_function_source_and_semantic_search_advertised_together(
        self, tmp_path: Path
    ) -> None:
        (tmp_path / "app.py").write_text("def main(): pass\n", encoding="utf-8")

        with patch(
            "codebase_rag.mcp.tools.has_semantic_dependencies", return_value=False
        ):
            reg_off = MCPToolsRegistry(
                project_root=str(tmp_path),
                ingestor=MagicMock(),
                cypher_gen=MagicMock(),
            )
        off_names = {s.name for s in reg_off.get_tool_schemas()}
        assert cs.MCPToolName.SEMANTIC_SEARCH not in off_names
        assert cs.MCPToolName.GET_FUNCTION_SOURCE not in off_names
        assert reg_off.get_tool_handler(cs.MCPToolName.GET_FUNCTION_SOURCE) is None

        with patch(
            "codebase_rag.mcp.tools.has_semantic_dependencies", return_value=True
        ):
            reg_on = MCPToolsRegistry(
                project_root=str(tmp_path),
                ingestor=MagicMock(),
                cypher_gen=MagicMock(),
            )
        on_names = {s.name for s in reg_on.get_tool_schemas()}
        assert cs.MCPToolName.SEMANTIC_SEARCH in on_names
        assert cs.MCPToolName.GET_FUNCTION_SOURCE in on_names
        assert reg_on.get_tool_handler(cs.MCPToolName.GET_FUNCTION_SOURCE) is not None


class TestWorkspaceCrashAndFlowTools:
    def test_schemas_advertise_optional_project_parameter(self, tmp_path: Path) -> None:
        (tmp_path / "app.py").write_text("def main(): pass\n", encoding="utf-8")
        reg = MCPToolsRegistry(
            project_root=str(tmp_path), ingestor=MagicMock(), cypher_gen=MagicMock()
        )
        schemas = {s.name: s for s in reg.get_tool_schemas()}
        for tool_name in (
            cs.MCPToolName.FLOW_VERDICT,
            cs.MCPToolName.EXPLAIN_TRACEBACK,
            cs.MCPToolName.RANK_ROOT_CAUSES,
        ):
            schema = schemas[tool_name]
            assert cs.MCPParamName.PROJECT in schema.inputSchema["properties"]
            assert cs.MCPParamName.PROJECT not in schema.inputSchema["required"]

    async def test_workspace_traceback_resolves_other_member_and_outside_dir(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("CGR_SKIP_EMBEDDINGS", "1")
        pytb = tmp_path / "pytb"
        (pytb / "shop").mkdir(parents=True)
        (pytb / "shop" / "__init__.py").write_text("", encoding="utf-8")
        (pytb / "shop" / "pricing.py").write_text(
            'def unit_price(item):\n    return item["price"] / item["qty"]\n',
            encoding="utf-8",
        )
        (pytb / "main.py").write_text(
            "from shop.pricing import unit_price\n\n"
            'def run():\n    return unit_price({"price": 5, "qty": 0})\n',
            encoding="utf-8",
        )

        pytb2 = tmp_path / "pytb2"
        (pytb2 / "billing").mkdir(parents=True)
        (pytb2 / "billing" / "__init__.py").write_text("", encoding="utf-8")
        (pytb2 / "billing" / "calc.py").write_text(
            "def ratio(a, b):\n    return a / b\n",
            encoding="utf-8",
        )
        (pytb2 / "run.py").write_text(
            "from billing.calc import ratio\n\ndef main():\n    return ratio(1, 0)\n",
            encoding="utf-8",
        )

        parsers, queries = load_parsers()
        ws = _make_workspace(tmp_path, (("pytb", "pytb_p"), ("pytb2", "pytb2_p")))
        billing_tb = (
            "Traceback (most recent call last):\n"
            f'  File "{(pytb2 / "run.py").resolve()}", line 4, in main\n'
            "    return ratio(1, 0)\n"
            f'  File "{(pytb2 / "billing" / "calc.py").resolve()}", line 2, in ratio\n'
            "    return a / b\n"
            "ZeroDivisionError: division by zero\n"
        )

        with MemgraphIngestor(
            "localhost",
            7687,
            dialect=get_dialect(DIALECT_SQLITE),
            sqlite_path=str(tmp_path / "graph.sqlite"),
        ) as ingestor:
            for repo_dir, proj in ((pytb, "pytb_p"), (pytb2, "pytb2_p")):
                GraphUpdater(
                    ingestor=ingestor,
                    repo_path=repo_dir,
                    parsers=parsers,
                    queries=queries,
                    project_name=proj,
                ).run(force=True)

            # 1. Server rooted at `pytb` resolves `pytb2`'s traceback by frame paths.
            reg_in_pytb = MCPToolsRegistry(
                project_root=str(pytb),
                ingestor=ingestor,
                cypher_gen=MagicMock(),
                workspace=ws,
            )
            explained = await reg_in_pytb.explain_traceback(billing_tb)
            assert cs.DICT_KEY_ERROR not in explained, explained
            resolved_qns = [
                f["qualified_name"]
                for f in explained["frames"]
                if f.get("qualified_name")
            ]
            assert "pytb2_p.billing.calc.ratio" in resolved_qns
            assert "pytb2_p.run.main" in resolved_qns

            ranked = await reg_in_pytb.rank_root_causes(billing_tb)
            assert cs.DICT_KEY_ERROR not in ranked, ranked
            assert ranked["failing"] == "pytb2_p.billing.calc.ratio"
            assert any(
                c["qualified_name"] == "pytb2_p.run.main" for c in ranked["candidates"]
            )

            # 2. Server started outside every workspace member infers from frame paths
            #    AND accepts explicit `project` for container-remapped paths.
            outside = tmp_path / "elsewhere"
            outside.mkdir()
            reg_outside = MCPToolsRegistry(
                project_root=str(outside),
                ingestor=ingestor,
                cypher_gen=MagicMock(),
                workspace=ws,
            )
            explained_outside = await reg_outside.explain_traceback(billing_tb)
            assert cs.DICT_KEY_ERROR not in explained_outside, explained_outside
            assert any(
                f["qualified_name"] == "pytb2_p.billing.calc.ratio"
                for f in explained_outside["frames"]
            )

            container_tb = (
                "Traceback (most recent call last):\n"
                '  File "/app/billing/calc.py", line 2, in ratio\n'
                "    return a / b\n"
                "ZeroDivisionError: division by zero\n"
            )
            explained_explicit = await reg_outside.explain_traceback(
                container_tb,
                path_prefix_map={"/app": str(pytb2.resolve())},
                project="pytb2_p",
            )
            assert cs.DICT_KEY_ERROR not in explained_explicit, explained_explicit
            assert any(
                f["qualified_name"] == "pytb2_p.billing.calc.ratio"
                for f in explained_explicit["frames"]
            )

            # 3. Unknown project outside the workspace is refused cleanly.
            refused = await reg_outside.explain_traceback(
                container_tb, project="not_in_ws"
            )
            assert cs.DICT_KEY_ERROR in refused
            assert "not_in_ws" in refused[cs.DICT_KEY_ERROR]

            # 4. `flow_verdict` infers workspace member from endpoint QN prefix,
            #    accepts explicit `project`, and rejects projects outside workspace.
            flow_inferred = await reg_outside.flow_verdict(
                "pytb2_p.run.main", "pytb2_p.billing.calc.ratio"
            )
            assert cs.DICT_KEY_ERROR not in flow_inferred, flow_inferred
            assert "verdict" in flow_inferred

            flow_ok = await reg_outside.flow_verdict(
                "pytb2_p.run.main", "pytb2_p.billing.calc.ratio", project="pytb2_p"
            )
            assert cs.DICT_KEY_ERROR not in flow_ok, flow_ok
            assert "verdict" in flow_ok

            flow_refused = await reg_outside.flow_verdict(
                "other.a", "other.b", project="not_in_ws"
            )
            assert cs.DICT_KEY_ERROR in flow_refused
