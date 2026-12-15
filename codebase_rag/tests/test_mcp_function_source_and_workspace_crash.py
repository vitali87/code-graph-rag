"""Issues #2758 and #3009: get_function_source by qualified_name/node_id and workspace crash/flow tools."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from codebase_rag import constants as cs
from codebase_rag import tool_errors as te
from codebase_rag.config import settings
from codebase_rag.graph_dialects import DIALECT_SQLITE, get_dialect
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.mcp.tools import MCPToolsRegistry, _plain_function
from codebase_rag.parser_loader import load_parsers
from codebase_rag.services.graph_service import MemgraphIngestor
from codebase_rag.tools.semantic_search import create_semantic_search_tool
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


class TestGetFunctionSourceAndSemanticNodeId:
    async def test_get_function_source_works_by_qualified_name_without_semantic_extra(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("CGR_SKIP_EMBEDDINGS", "1")
        monkeypatch.setattr(settings, "SKIP_EMBEDDINGS", True)
        repo = tmp_path / "sample_repo"
        repo.mkdir()
        (repo / "math_ops.py").write_text(
            "def add_numbers(a: int, b: int) -> int:\n    return a + b\n",
            encoding="utf-8",
        )
        other = tmp_path / "other_repo"
        other.mkdir()
        (other / "secret.py").write_text(
            "def hidden():\n    return 0\n", encoding="utf-8"
        )

        parsers, queries = load_parsers()
        with MemgraphIngestor(
            "localhost",
            7687,
            dialect=get_dialect(DIALECT_SQLITE),
            sqlite_path=str(tmp_path / "src.sqlite"),
        ) as ingestor:
            GraphUpdater(
                ingestor=ingestor,
                repo_path=repo,
                parsers=parsers,
                queries=queries,
                project_name="sample_repo",
            ).run(force=True)
            GraphUpdater(
                ingestor=ingestor,
                repo_path=other,
                parsers=parsers,
                queries=queries,
                project_name="other_repo",
            ).run(force=True)

            with patch(
                "codebase_rag.mcp.tools.has_semantic_dependencies", return_value=False
            ):
                reg = MCPToolsRegistry(
                    project_root=str(repo),
                    ingestor=ingestor,
                    cypher_gen=MagicMock(),
                )
            names = {s.name for s in reg.get_tool_schemas()}
            assert cs.MCPToolName.SEMANTIC_SEARCH not in names
            assert cs.MCPToolName.GET_FUNCTION_SOURCE in names

            # Works by qualified_name (from resolve/callers/definition/etc.) without semantic_search.
            src = await reg.get_function_source(
                qualified_name="sample_repo.math_ops.add_numbers"
            )
            assert not isinstance(src, te.ToolFailure)
            assert "def add_numbers(a: int, b: int) -> int:" in src
            assert "return a + b" in src

            # Missing target or passing both returns ToolFailure.
            missing = await reg.get_function_source()
            assert isinstance(missing, te.ToolFailure)
            both = await reg.get_function_source(
                node_id=1, qualified_name="sample_repo.math_ops.add_numbers"
            )
            assert isinstance(both, te.ToolFailure)

            # Unknown qualified_name returns ToolFailure.
            unknown = await reg.get_function_source(
                qualified_name="sample_repo.math_ops.does_not_exist"
            )
            assert isinstance(unknown, te.ToolFailure)

            # Workspace scoping refuses definitions outside the workspace.
            ws = WorkspaceConfig(
                name="only_sample",
                repos=[
                    WorkspaceRepo(path=str(repo.resolve()), project_name="sample_repo")
                ],
            )
            ws_reg = MCPToolsRegistry(
                project_root=str(repo),
                ingestor=ingestor,
                cypher_gen=MagicMock(),
                workspace=ws,
            )
            refused = await ws_reg.get_function_source(
                qualified_name="other_repo.secret.hidden"
            )
            assert isinstance(refused, te.ToolFailure)

            # Without a workspace, completeness is checked against the owning project:
            # an incomplete `other_repo` refuses reads of `other_repo`, while an
            # incomplete `sample_repo` does not block reads of a healthy `other_repo`.
            assert reg._require_marker("other_repo", writing=True) is None
            blocked_other = await reg.get_function_source(
                qualified_name="other_repo.secret.hidden"
            )
            assert "other_repo" in blocked_other
            assert "def hidden" not in blocked_other
            assert reg._require_marker_cleared("other_repo") is None

            assert reg._require_marker("sample_repo", writing=True) is None
            healthy_other = await reg.get_function_source(
                qualified_name="other_repo.secret.hidden"
            )
            assert "def hidden" in healthy_other
            assert reg._require_marker_cleared("sample_repo") is None

    async def test_semantic_search_output_includes_node_id(self) -> None:
        fake_results = [
            {
                "node_id": 42,
                "qualified_name": "proj.mod.verify",
                "name": "verify",
                "type": "Function",
                "score": 0.912,
            }
        ]
        tool = create_semantic_search_tool(MagicMock())
        with patch(
            "codebase_rag.tools.semantic_search.semantic_code_search",
            return_value=fake_results,
        ):
            output = await _plain_function(tool)(query="verify token")
        assert "proj.mod.verify" in output
        assert "node_id: 42" in output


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
        monkeypatch.setattr(settings, "SKIP_EMBEDDINGS", True)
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

            # Relative path_prefix_map target (".") infers the unique matching workspace repo
            # rather than resolving against the server's outside CWD.
            explained_relative = await reg_outside.explain_traceback(
                container_tb,
                path_prefix_map={"/app": "."},
            )
            assert cs.DICT_KEY_ERROR not in explained_relative, explained_relative
            assert any(
                f["qualified_name"] == "pytb2_p.billing.calc.ratio"
                for f in explained_relative["frames"]
            )

            # 2b. Container traceback WITHOUT project or path_prefix_map infers the
            #     unique matching workspace repo via checkout-root graph inference (#3936),
            #     both from an outside directory and when launched from another member.
            explained_inferred = await reg_outside.explain_traceback(container_tb)
            assert cs.DICT_KEY_ERROR not in explained_inferred, explained_inferred
            assert explained_inferred["inferred_checkout_root"] == "/app/"
            assert any(
                f["qualified_name"] == "pytb2_p.billing.calc.ratio"
                for f in explained_inferred["frames"]
            )

            ranked_inferred = await reg_outside.rank_root_causes(container_tb)
            assert cs.DICT_KEY_ERROR not in ranked_inferred, ranked_inferred
            assert ranked_inferred["inferred_checkout_root"] == "/app/"
            assert ranked_inferred["failing"] == "pytb2_p.billing.calc.ratio"

            explained_cross_member = await reg_in_pytb.explain_traceback(container_tb)
            assert cs.DICT_KEY_ERROR not in explained_cross_member, (
                explained_cross_member
            )
            assert explained_cross_member["inferred_checkout_root"] == "/app/"
            assert any(
                f["qualified_name"] == "pytb2_p.billing.calc.ratio"
                for f in explained_cross_member["frames"]
            )

            # Unmatched container traceback on outside server still refuses as ambiguous.
            unmatched_tb = (
                "Traceback (most recent call last):\n"
                '  File "/app/nowhere/ghost.py", line 2, in missing_fn\n'
                "    return 1 / 0\n"
                "ZeroDivisionError: division by zero\n"
            )
            refused_unmatched = await reg_outside.explain_traceback(unmatched_tb)
            assert cs.DICT_KEY_ERROR in refused_unmatched

            # Ambiguous container traceback matching BOTH workspace repos refuses (#3936).
            for repo_dir, proj in ((pytb, "pytb_p"), (pytb2, "pytb2_p")):
                (repo_dir / "shared").mkdir(exist_ok=True)
                (repo_dir / "shared" / "__init__.py").write_text("", encoding="utf-8")
                (repo_dir / "shared" / "dup.py").write_text(
                    "def common_boom():\n    return 1 / 0\n", encoding="utf-8"
                )
                GraphUpdater(
                    ingestor=ingestor,
                    repo_path=repo_dir,
                    parsers=parsers,
                    queries=queries,
                    project_name=proj,
                ).run(force=True)
            ambiguous_tb = (
                "Traceback (most recent call last):\n"
                '  File "/app/shared/dup.py", line 2, in common_boom\n'
                "    return 1 / 0\n"
                "ZeroDivisionError: division by zero\n"
            )
            refused_ambiguous = await reg_outside.explain_traceback(ambiguous_tb)
            assert cs.DICT_KEY_ERROR in refused_ambiguous
            # Also refuses when launched inside a default workspace member (no silent fallback).
            refused_ambiguous_default = await reg_in_pytb.explain_traceback(
                ambiguous_tb
            )
            assert cs.DICT_KEY_ERROR in refused_ambiguous_default
            assert "pytb_p" in refused_ambiguous_default[cs.DICT_KEY_ERROR]
            assert "pytb2_p" in refused_ambiguous_default[cs.DICT_KEY_ERROR]
            # Multi-repo direct path match (relative path present in both repos) refuses too.
            ambiguous_rel_tb = (
                "Traceback (most recent call last):\n"
                '  File "shared/dup.py", line 2, in common_boom\n'
                "    return 1 / 0\n"
                "ZeroDivisionError: division by zero\n"
            )
            refused_rel_default = await reg_in_pytb.explain_traceback(ambiguous_rel_tb)
            assert cs.DICT_KEY_ERROR in refused_rel_default
            assert "pytb_p" in refused_rel_default[cs.DICT_KEY_ERROR]
            assert "pytb2_p" in refused_rel_default[cs.DICT_KEY_ERROR]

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

            # 5. A local workspace path is preserved before prefix rewriting:
            #    mapping `tmp_path` -> `pytb2` must not steal a `pytb` frame into `pytb2`.
            pytb_tb = (
                "Traceback (most recent call last):\n"
                f'  File "{(pytb / "shop" / "pricing.py").resolve()}", line 2, in unit_price\n'
                '    return item["price"] / item["qty"]\n'
                "ZeroDivisionError: division by zero\n"
            )
            explained_local = await reg_in_pytb.explain_traceback(
                pytb_tb,
                path_prefix_map={str(tmp_path.resolve()): str(pytb2.resolve())},
            )
            assert cs.DICT_KEY_ERROR not in explained_local, explained_local
            assert any(
                f["qualified_name"] == "pytb_p.shop.pricing.unit_price"
                for f in explained_local["frames"]
            )

            # 6. A resource source without project prefix must NOT infer the sink's
            #    project: from `reg_in_pytb` it keeps default `pytb_p`; from `reg_outside`
            #    it refuses rather than silently selecting `pytb2_p`.
            assert reg_in_pytb._resolve_flow_project("resource::ENV::TOKEN", None) == (
                "pytb_p",
                None,
            )
            outside_proj, outside_err = reg_outside._resolve_flow_project(
                "resource::ENV::TOKEN", None
            )
            assert outside_proj is None
            assert outside_err is not None

    def test_path_rebase_preserves_windows_absolute_targets(
        self, tmp_path: Path
    ) -> None:
        from codebase_rag.trace.records import FramePoint
        from codebase_rag.trace.resolution import PathRebase

        rebase = PathRebase.from_prefix_map(
            tmp_path,
            {
                "/app": r"D:\a\workspace\pytb2",
                "/sub": "pkg",
            },
        )
        assert dict(rebase.rules)["/app/"] == "D:/a/workspace/pytb2/"
        rebased = rebase.apply(
            FramePoint(path="/app/billing/calc.py", qualname="ratio", line=2)
        )
        assert rebased.path == "D:/a/workspace/pytb2/billing/calc.py"
        assert dict(rebase.rules)["/sub/"].endswith("/pkg/")

    @pytest.mark.anyio
    async def test_workspace_traceback_inference_nested_owner_errors_and_completeness(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """CodeRabbit PR #3939 hardening: nested unserved owners, read errors, and incomplete candidates."""
        monkeypatch.setenv("CGR_SKIP_EMBEDDINGS", "1")
        monkeypatch.setattr(settings, "SKIP_EMBEDDINGS", True)

        svc_dir = tmp_path / "svc"
        other_dir = tmp_path / "other"
        private_dir = tmp_path / "svc_private"
        for d in (svc_dir, other_dir, private_dir):
            d.mkdir()
        (svc_dir / "api.py").write_text(
            "def handle():\n    return 1 / 0\n", encoding="utf-8"
        )
        (other_dir / "worker.py").write_text(
            "def run():\n    return 1 / 0\n", encoding="utf-8"
        )
        (private_dir / "secret.py").write_text(
            "def hidden():\n    return 1 / 0\n", encoding="utf-8"
        )

        parsers, queries = load_parsers()
        ws = _make_workspace(tmp_path, (("svc", "svc"), ("other", "other")))
        outside = tmp_path / "outside"
        outside.mkdir()

        with MemgraphIngestor(
            "localhost",
            7687,
            dialect=get_dialect(DIALECT_SQLITE),
            sqlite_path=str(tmp_path / "nested.sqlite"),
        ) as ingestor:
            for repo_dir, proj in (
                (svc_dir, "svc"),
                (other_dir, "other"),
                (private_dir, "svc.private"),
            ):
                GraphUpdater(
                    ingestor=ingestor,
                    repo_path=repo_dir,
                    parsers=parsers,
                    queries=queries,
                    project_name=proj,
                ).run(force=True)

            reg_outside = MCPToolsRegistry(
                project_root=str(outside),
                ingestor=ingestor,
                cypher_gen=MagicMock(),
                workspace=ws,
            )
            secret_tb = (
                "Traceback (most recent call last):\n"
                '  File "/app/secret.py", line 2, in hidden\n'
                "    return 1 / 0\n"
                "ZeroDivisionError: division by zero\n"
            )
            # 1a. Unserved nested project `svc.private` must NOT match `svc` during inference.
            inferred_secret = await reg_outside.explain_traceback(secret_tb)
            assert cs.DICT_KEY_ERROR in inferred_secret

            # 1b. Explicit `project="svc"` must NOT leak `svc.private` callables or gaps.
            explicit_svc = await reg_outside.explain_traceback(secret_tb, project="svc")
            assert cs.DICT_KEY_ERROR not in explicit_svc
            assert all(f["qualified_name"] is None for f in explicit_svc["frames"])
            assert "secret.py" not in explicit_svc["flow_gaps"]

            ranked_svc = await reg_outside.rank_root_causes(secret_tb, project="svc")
            assert cs.DICT_KEY_ERROR not in ranked_svc
            assert ranked_svc["failing"] is None
            assert "secret.py" not in ranked_svc["flow_gaps"]

            # 2. Failed candidate read stops inference and bypasses default-project fallback.
            reg_in_svc = MCPToolsRegistry(
                project_root=str(svc_dir),
                ingestor=ingestor,
                cypher_gen=MagicMock(),
                workspace=ws,
            )
            api_tb = (
                "Traceback (most recent call last):\n"
                '  File "/app/api.py", line 2, in handle\n'
                "    return 1 / 0\n"
                "ZeroDivisionError: division by zero\n"
            )
            orig_fetch_all = MemgraphIngestor.fetch_all

            def failing_for_other(
                self_ing: MemgraphIngestor,
                query: str,
                params: dict | None = None,
            ):
                if params and params.get(cs.KEY_PREFIX) == "other.":
                    raise RuntimeError("candidate other read failed")
                return orig_fetch_all(self_ing, query, params)

            with monkeypatch.context() as mp:
                mp.setattr(MemgraphIngestor, "fetch_all", failing_for_other)
                err_res = await reg_in_svc.explain_traceback(api_tb)
                assert err_res == {cs.DICT_KEY_ERROR: "candidate other read failed"}
                rank_err = await reg_in_svc.rank_root_causes(api_tb)
                assert rank_err == {cs.DICT_KEY_ERROR: "candidate other read failed"}

            # 3. Incomplete workspace candidate blocks false unique inference.
            reg_outside._graph_incomplete = True
            reg_outside._incomplete_project = "other"
            incomplete_res = await reg_outside.explain_traceback(api_tb)
            assert cs.DICT_KEY_ERROR in incomplete_res
            assert "other" in incomplete_res[cs.DICT_KEY_ERROR]
            # Explicit `project="svc"` still works when `other` is incomplete.
            explicit_ok = await reg_outside.explain_traceback(api_tb, project="svc")
            assert cs.DICT_KEY_ERROR not in explicit_ok
            assert any(
                f["qualified_name"] == "svc.api.handle" for f in explicit_ok["frames"]
            )
