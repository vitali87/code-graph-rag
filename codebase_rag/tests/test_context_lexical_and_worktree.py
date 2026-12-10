"""Issues #3159 and #3294: lexical/hybrid context resolution and worktree/graph-only context."""

from __future__ import annotations

import contextlib
import json
import subprocess
from collections.abc import Mapping
from pathlib import Path

import pytest
from typer.testing import CliRunner

from codebase_rag import constants as cs
from codebase_rag import graph_query
from codebase_rag.cli import app
from codebase_rag.context_slice import _doc_pieces, context
from codebase_rag.graph_dialects import DIALECT_SQLITE, get_dialect
from codebase_rag.graph_query import QueryFn
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.services.graph_service import MemgraphIngestor
from codebase_rag.tests.conftest import git_env
from codebase_rag.types_defs import PropertyValue, ResultRow, SemanticSearchResult
from codebase_rag.utils.path_utils import cached_resolve_posix
from evals.cgr_graph import _StatefulIngestor

PROJECT = "ctxp"


def _as_query(store: _StatefulIngestor) -> QueryFn:
    def _query(
        query: str, params: Mapping[str, PropertyValue] | None = None
    ) -> list[ResultRow]:
        return store.fetch_all(query, dict(params) if params is not None else None)

    return _query


def _index(root: Path, files: dict[str, str]) -> tuple[Path, _StatefulIngestor]:
    repo_root = root / PROJECT
    repo_root.mkdir(exist_ok=True)
    for rel, content in files.items():
        path = repo_root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    parsers, queries = load_parsers()
    store = _StatefulIngestor()
    GraphUpdater(
        ingestor=store,
        repo_path=repo_root,
        parsers=parsers,
        queries=queries,
        project_name=PROJECT,
    ).run(force=True)
    return repo_root, store


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(
        ["git", *args], cwd=cwd, env=git_env(), check=True, capture_output=True
    )


class TestContextLexicalAndHybrid:
    def test_graph_only_lexical_fallback_resolves_free_text_and_excludes_tests(
        self, temp_repo: Path
    ) -> None:
        root, store = _index(
            temp_repo,
            {
                "pkg/__init__.py": "",
                "pkg/loaders.py": (
                    "class PackageLoader:\n"
                    '    """Load templates from a python package."""\n'
                    "    def get_source(self, template: str) -> str:\n"
                    '        """Read template source bytes from the package."""\n'
                    "        return template\n\n"
                    "class DictLoader:\n"
                    '    """Load templates from an in-memory dictionary."""\n'
                    "    def load(self, name: str) -> str:\n"
                    "        return name\n"
                ),
                "pkg/console.py": (
                    "class Console:\n"
                    "    def export_html(self) -> str:\n"
                    '        """Export console output as HTML."""\n'
                    '        return "<html/>"\n'
                ),
                "tests/test_loaders.py": (
                    "def test_load_templates_from_python_package():\n"
                    '    """Load templates from a python package."""\n'
                    "    assert True\n"
                ),
            },
        )
        # No embedding searcher at all -> lexical fallback resolves production symbols.
        fetch = _as_query(store)
        pkg_slice = context(
            fetch,
            PROJECT,
            "load templates from a python package",
            1000,
            root,
            search=None,
        )
        assert pkg_slice["resolved"] == f"{PROJECT}.pkg.loaders.PackageLoader"
        assert pkg_slice["resolved_by"] == cs.CONTEXT_RESOLVED_BY_LEXICAL
        assert pkg_slice["reason"] is None
        assert pkg_slice["pieces"]

        html_slice = context(
            fetch,
            PROJECT,
            "export console output as html",
            1000,
            root,
            search=None,
        )
        assert html_slice["resolved"] == f"{PROJECT}.pkg.console.Console.export_html"
        assert html_slice["resolved_by"] == cs.CONTEXT_RESOLVED_BY_LEXICAL

        # Exact symbol lookup still reports resolved_by="name".
        name_slice = context(fetch, PROJECT, "PackageLoader", 1000, root)
        assert name_slice["resolved"] == f"{PROJECT}.pkg.loaders.PackageLoader"
        assert name_slice["resolved_by"] == cs.CONTEXT_RESOLVED_BY_NAME

        # Missing dotted symbol does not fuzzy-match via lexical search.
        missing_sym = context(fetch, PROJECT, "pkg.loaders.NonExistent", 1000, root)
        assert missing_sym["resolved"] is None
        assert missing_sym["resolved_by"] is None
        assert missing_sym["reason"] == cs.CONTEXT_REASON_NO_MATCH

        # Unmatched single-word search routes through lexical fallback too.
        single_word = context(fetch, PROJECT, "templates", 1000, root, search=None)
        assert single_word["resolved"] is not None
        assert single_word["resolved_by"] == cs.CONTEXT_RESOLVED_BY_LEXICAL

        # Unmatched free-text without embeddings reports no_embedding_search.
        unmatched = context(
            fetch, PROJECT, "quantum flux capacitor", 1000, root, search=None
        )
        assert unmatched["resolved"] is None
        assert unmatched["reason"] == cs.CONTEXT_REASON_NO_EMBEDDING

        # Unmatched free-text when an embedding searcher was queried reports no_match.
        unmatched_with_search = context(
            fetch, PROJECT, "quantum flux capacitor", 1000, root, search=lambda _q: []
        )
        assert unmatched_with_search["resolved"] is None
        assert unmatched_with_search["reason"] == cs.CONTEXT_REASON_NO_MATCH

    def test_signatured_method_name_with_spaces_resolves_by_name(
        self, temp_repo: Path
    ) -> None:
        root, store = _index(
            temp_repo,
            {
                "Svc.cs": (
                    "public class Svc {\n  public int Find(string a, int b) => b;\n}\n"
                )
            },
        )
        called = False

        def fail_if_called(_q: str) -> list[SemanticSearchResult]:
            nonlocal called
            called = True
            return []

        sig_slice = context(
            _as_query(store),
            PROJECT,
            f"{PROJECT}.Svc.Svc.Find(string, int)",
            1000,
            root,
            search=fail_if_called,
        )
        assert sig_slice["resolved"] == f"{PROJECT}.Svc.Svc.Find(string, int)"
        assert sig_slice["resolved_by"] == cs.CONTEXT_RESOLVED_BY_NAME
        assert not called

    def test_hybrid_rrf_prefers_exact_identifier_over_embedding_paraphrase(
        self, temp_repo: Path
    ) -> None:
        root, store = _index(
            temp_repo,
            {
                "pkg/__init__.py": "",
                "pkg/loaders.py": (
                    "class PackageLoader:\n"
                    "    def get_source(self, name: str) -> str:\n"
                    '        """Fetch raw template text."""\n'
                    "        return name\n\n"
                    "    def list_templates(self) -> list[str]:\n"
                    '        """List available template names."""\n'
                    "        return []\n"
                ),
            },
        )

        def fake_embed(_query: str) -> list[SemanticSearchResult]:
            # Embedding ranks paraphrase `list_templates` above `get_source`.
            return [
                SemanticSearchResult(
                    node_id=1,
                    qualified_name=f"{PROJECT}.pkg.loaders.PackageLoader.list_templates",
                    name="list_templates",
                    type="Method",
                    score=0.92,
                ),
                SemanticSearchResult(
                    node_id=2,
                    qualified_name=f"{PROJECT}.pkg.loaders.PackageLoader.get_source",
                    name="get_source",
                    type="Method",
                    score=0.80,
                ),
            ]

        fetch = _as_query(store)
        hybrid = context(
            fetch,
            PROJECT,
            "why does `get_source` fail on templates",
            1000,
            root,
            search=fake_embed,
        )
        assert hybrid["resolved"] == f"{PROJECT}.pkg.loaders.PackageLoader.get_source"
        assert hybrid["resolved_by"] == cs.CONTEXT_RESOLVED_BY_HYBRID
        assert hybrid["reason"] is None

        # Embedding-only hit when lexical finds nothing reports resolved_by="embedding".
        embed_only = context(
            fetch,
            PROJECT,
            "quantum flux capacitor",
            1000,
            root,
            search=fake_embed,
        )
        assert (
            embed_only["resolved"]
            == f"{PROJECT}.pkg.loaders.PackageLoader.list_templates"
        )
        assert embed_only["resolved_by"] == cs.CONTEXT_RESOLVED_BY_EMBEDDING

    def test_lexical_query_runs_on_real_sqlite_backend(
        self, temp_repo: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("CGR_SKIP_EMBEDDINGS", "1")
        repo_root = temp_repo / PROJECT
        (repo_root / "pkg").mkdir(parents=True)
        (repo_root / "pkg" / "__init__.py").write_text("", encoding="utf-8")
        (repo_root / "pkg" / "progress.py").write_text(
            "class ProgressBar:\n"
            '    """Render a terminal progress bar."""\n'
            "    def render(self) -> str:\n"
            '        return "[]"\n',
            encoding="utf-8",
        )
        parsers, queries = load_parsers()
        with MemgraphIngestor(
            "localhost",
            7687,
            dialect=get_dialect(DIALECT_SQLITE),
            sqlite_path=str(temp_repo / "graph.sqlite"),
        ) as store:
            GraphUpdater(
                ingestor=store,
                repo_path=repo_root,
                parsers=parsers,
                queries=queries,
                project_name=PROJECT,
            ).run(force=True)
            slice_ = context(
                store.fetch_all,
                PROJECT,
                "render a progress bar",
                1000,
                repo_root,
                search=None,
            )
            assert slice_["resolved"] == f"{PROJECT}.pkg.progress.ProgressBar.render"
            assert slice_["resolved_by"] == cs.CONTEXT_RESOLVED_BY_LEXICAL
            assert slice_["pieces"]


class TestContextWorktreeAndGraphOnly:
    def test_worktree_reads_source_while_unrelated_dir_returns_graph_only_and_warns(
        self, temp_repo: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from codebase_rag import graph_cli

        app_dir = temp_repo / "app"
        (app_dir / "pkg").mkdir(parents=True)
        (app_dir / "pkg" / "__init__.py").write_text("", encoding="utf-8")
        (app_dir / "pkg" / "text.py").write_text(
            "def slug(text: str) -> str:\n"
            '    """Lower-case and dash-join TEXT."""\n'
            '    return "-".join(text.lower().split())\n',
            encoding="utf-8",
        )
        (app_dir / "pkg" / "use.py").write_text(
            "from pkg.text import slug\n\n\n"
            "def title(name: str) -> str:\n"
            "    return slug(name).upper()\n",
            encoding="utf-8",
        )
        _git(app_dir, "init", "-q")
        _git(app_dir, "add", "-A")
        _git(
            app_dir,
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@t",
            "commit",
            "-qm",
            "init",
        )
        wt_dir = temp_repo / "app-wt"
        _git(app_dir, "worktree", "add", "-q", str(wt_dir))
        unrelated_dir = temp_repo / "elsewhere"
        unrelated_dir.mkdir()

        store = _StatefulIngestor()
        parsers, queries = load_parsers()
        GraphUpdater(
            ingestor=store,
            repo_path=app_dir,
            parsers=parsers,
            queries=queries,
            project_name=PROJECT,
        ).run(force=True)

        # Edit guard stays strict (None on worktree), read helper accepts worktree.
        fetch = _as_query(store)
        assert graph_query.source_root_for(fetch, PROJECT, wt_dir) is None
        assert (
            graph_query.read_source_root_for(fetch, PROJECT, wt_dir) == wt_dir.resolve()
        )
        assert graph_query.read_source_root_for(fetch, PROJECT, unrelated_dir) is None

        monkeypatch.setattr(
            graph_cli,
            "_project_and_fetch",
            lambda project, repo_path: (
                project or PROJECT,
                store.fetch_all,
                contextlib.nullcontext(),
            ),
        )
        runner = CliRunner()

        # 1. From git worktree: full source excerpts, no warning.
        wt_res = runner.invoke(
            app,
            [
                "context",
                "pkg.text.slug",
                "--repo-path",
                str(wt_dir),
                "--project",
                PROJECT,
                "--budget",
                "800",
            ],
        )
        assert wt_res.exit_code == 0, wt_res.output
        wt_payload = json.loads(wt_res.stdout)
        assert wt_payload["resolved"] == f"{PROJECT}.pkg.text.slug"
        assert wt_payload["source_unavailable"] is False
        assert wt_payload["warning"] is None
        assert len(wt_payload["pieces"]) >= 2
        assert any("def slug" in p["source"] for p in wt_payload["pieces"])

        # 2. From an unrelated directory: graph-only reference pieces + explicit warning.
        other_res = runner.invoke(
            app,
            [
                "context",
                "pkg.text.slug",
                "--repo-path",
                str(unrelated_dir),
                "--project",
                PROJECT,
                "--budget",
                "800",
            ],
        )
        assert other_res.exit_code == 0, other_res.output
        other_payload = json.loads(other_res.stdout)
        assert other_payload["resolved"] == f"{PROJECT}.pkg.text.slug"
        assert other_payload["source_unavailable"] is True
        assert other_payload["warning"] is not None
        assert str(app_dir.resolve()) in other_payload["warning"]
        assert "source not read:" in other_res.stderr
        assert len(other_payload["pieces"]) >= 2
        assert other_payload["used_tokens"] > 0
        assert all(p["source"] == "" for p in other_payload["pieces"])
        assert other_payload["pieces"][0]["file"] == "pkg/text.py"
        assert other_payload["pieces"][0]["span"] == [1, 3]

        # 3. Graph-only target that exceeds budget stops immediately (empty + truncated + exit 1).
        tiny_res = runner.invoke(
            app,
            [
                "context",
                "pkg.text.slug",
                "--repo-path",
                str(unrelated_dir),
                "--project",
                PROJECT,
                "--budget",
                "1",
            ],
        )
        assert tiny_res.exit_code == 1
        tiny_payload = json.loads(tiny_res.stdout)
        assert tiny_payload["pieces"] == []
        assert tiny_payload["truncated"] is True
        assert tiny_payload["omitted_count"] == 1

        # 4. Worktree doc lookup anchors `absolute_path` to indexed root while reading from worktree.
        (wt_dir / "docs").mkdir()
        (wt_dir / "docs" / "guide.md").write_text(
            "# Guide\nUse `slug` for URLs.\n", encoding="utf-8"
        )
        seen_paths: list[object] = []

        def fake_doc_query(
            _q: str, params: Mapping[str, PropertyValue] | None = None
        ) -> list[ResultRow]:
            if params is not None:
                seen_paths.append(params.get(cs.KEY_ABSOLUTE_PATH))
            return [
                {
                    cs.KEY_FROM_QN: f"{PROJECT}.docs.guide",
                    cs.KEY_QUALIFIED_NAME: f"{PROJECT}.docs.guide#1",
                    cs.KEY_PATH: "docs/guide.md",
                    cs.KEY_START_LINE: 1,
                    cs.KEY_END_LINE: 2,
                }
            ]

        docs = _doc_pieces(
            fake_doc_query,
            PROJECT,
            "pkg/text.py",
            "slug",
            wt_dir,
            indexed_root=app_dir,
        )
        assert seen_paths == [cached_resolve_posix(app_dir / "pkg" / "text.py")]
        assert len(docs) == 1
        assert "Use `slug`" in docs[0].source

        # 5. Inherited GIT_DIR/GIT_WORK_TREE cannot fool worktree check on unrelated_dir.
        monkeypatch.setenv("GIT_DIR", str(app_dir / ".git"))
        monkeypatch.setenv("GIT_WORK_TREE", str(app_dir))
        assert graph_query.read_source_root_for(fetch, PROJECT, unrelated_dir) is None
        monkeypatch.delenv("GIT_DIR")
        monkeypatch.delenv("GIT_WORK_TREE")

        # 6. Sibling worktree with edited tracked file or different commit is rejected -> graph-only.
        (wt_dir / "pkg" / "text.py").write_text(
            "# shifted\n\ndef other(): pass\n\ndef slug(text: str) -> str:\n    return text\n",
            encoding="utf-8",
        )
        assert graph_query.read_source_root_for(fetch, PROJECT, wt_dir) is None
        _git(wt_dir, "add", "pkg/text.py")
        _git(
            wt_dir,
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@t",
            "commit",
            "-qm",
            "diverge",
        )
        assert graph_query.read_source_root_for(fetch, PROJECT, wt_dir) is None

        # 7. Missing target source file in indexed checkout degrades to graph-only + warning.
        (app_dir / "pkg" / "text.py").unlink()
        missing_file_slice = context(
            fetch, PROJECT, "pkg.text.slug", 800, app_dir, search=None
        )
        assert missing_file_slice["source_unavailable"] is True
        assert missing_file_slice["warning"] is not None
        assert "pkg/text.py" in missing_file_slice["warning"]
        assert len(missing_file_slice["pieces"]) >= 2
        assert missing_file_slice["pieces"][0]["source"] == ""
