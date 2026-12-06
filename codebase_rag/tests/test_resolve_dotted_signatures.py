"""Dotted Class.method resolution for Java and C# signature-bearing qns (#3317)."""

from __future__ import annotations

import contextlib
import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from codebase_rag import constants as cs
from codebase_rag import graph_query
from codebase_rag.context_slice import context
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from evals.cgr_graph import _StatefulIngestor


def _index_files(
    tmp_path: Path, project: str, files: dict[str, str]
) -> tuple[Path, _StatefulIngestor]:
    root = tmp_path / project
    root.mkdir()
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    parsers, queries = load_parsers()
    store = _StatefulIngestor()
    GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name=project,
    ).run(force=True)
    return root, store


def _has_language(lang: cs.SupportedLanguage) -> bool:
    parsers, _ = load_parsers()
    return lang in parsers


@pytest.mark.skipif(
    not _has_language(cs.SupportedLanguage.JAVA),
    reason="Java tree-sitter grammar unavailable",
)
class TestJavaDottedResolveAndContext:
    def test_class_dot_method_ranks_target_class_first_and_context_matches_it(
        self, tmp_path: Path
    ) -> None:
        root, store = _index_files(
            tmp_path,
            "jresolve",
            {
                "src/main/java/app/Alpha.java": (
                    "package app;\n\n"
                    "public class Alpha {\n"
                    "    public int low() {\n"
                    "        return 1;\n"
                    "    }\n"
                    "}\n"
                ),
                "src/main/java/app/Beta.java": (
                    "package app;\n\n"
                    "public class Beta {\n"
                    "    public int low() {\n"
                    "        return 2;\n"
                    "    }\n"
                    "}\n"
                ),
            },
        )
        rows = graph_query.resolve(store.fetch_all, "jresolve", "Beta.low")
        assert len(rows) == 2
        assert rows[0]["qualified_name"].endswith(".Beta.low()")
        assert rows[1]["qualified_name"].endswith(".Alpha.low()")

        one = graph_query.resolve_one(store.fetch_all, "jresolve", "Beta.low")
        assert isinstance(one, list)
        assert len(one) == 1
        assert one[0].endswith(".Beta.low()")

        slice_ = context(store.fetch_all, "jresolve", "Beta.low", 1000, root)
        assert slice_["resolved"] is not None
        assert slice_["resolved"].endswith(".Beta.low()")
        assert "return 2;" in slice_["pieces"][0]["source"]

    def test_overloaded_same_class_methods_and_unmatched_or_cross_package_ambiguity(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from codebase_rag import graph_cli
        from codebase_rag.cli import app

        root, store = _index_files(
            tmp_path,
            "jover",
            {
                "src/main/java/a/Alpha.java": (
                    "package a;\n"
                    "public class Alpha {\n"
                    "    public int low() { return 1; }\n"
                    "}\n"
                ),
                "src/main/java/a/Beta.java": (
                    "package a;\n"
                    "public class Beta {\n"
                    "    public int low() { return 2; }\n"
                    "    public int low(int x) { return x + 2; }\n"
                    "}\n"
                ),
                "src/main/java/b/Dup.java": (
                    "package b;\n"
                    "public class Dup {\n"
                    "    public int ping() { return 10; }\n"
                    "}\n"
                ),
                "src/main/java/c/Dup.java": (
                    "package c;\n"
                    "public class Dup {\n"
                    "    public int ping() { return 20; }\n"
                    "}\n"
                ),
            },
        )
        # Overloaded methods on one class: both appear in suffix ahead of Alpha.low().
        rows = graph_query.resolve(store.fetch_all, "jover", "Beta.low")
        assert rows[0]["qualified_name"].endswith(".Beta.low()")
        assert rows[1]["qualified_name"].endswith(".Beta.low(int)")
        assert rows[2]["qualified_name"].endswith(".Alpha.low()")

        # Explicit signature still pins the exact overload.
        exact_overload = graph_query.resolve_one(
            store.fetch_all, "jover", "Beta.low(int)"
        )
        assert isinstance(exact_overload, list)
        assert len(exact_overload) == 1
        assert exact_overload[0].endswith(".Beta.low(int)")

        # Context resolves overloaded methods on the same class without false ambiguity.
        beta_slice = context(store.fetch_all, "jover", "Beta.low", 1000, root)
        assert beta_slice["resolved"] is not None
        assert ".Beta.low(" in beta_slice["resolved"]

        # Unmatched dotted target must NOT silently pick Alpha.low().
        miss = context(store.fetch_all, "jover", "Gamma.low", 1000, root)
        assert miss["resolved"] is None
        assert miss["pieces"] == []
        assert "candidates" in miss
        assert any(c.endswith(".Alpha.low()") for c in miss["candidates"])

        # Dotted suffix matching two distinct classes reports ambiguity with candidates.
        ambig = context(store.fetch_all, "jover", "Dup.ping", 1000, root)
        assert ambig["resolved"] is None
        assert ambig["pieces"] == []
        assert len(ambig.get("candidates", [])) == 2

        # CLI exits non-zero and prints the ambiguity message.
        monkeypatch.setattr(
            graph_cli,
            "_project_and_fetch",
            lambda project, repo_path: (
                "jover",
                store.fetch_all,
                contextlib.nullcontext(),
            ),
        )
        res = CliRunner().invoke(app, ["context", "Dup.ping", "--repo-path", str(root)])
        assert res.exit_code == 1
        assert json.loads(res.stdout)["resolved"] is None
        assert "Ambiguous target Dup.ping" in res.stderr


@pytest.mark.skipif(
    not _has_language(cs.SupportedLanguage.CSHARP),
    reason="C# tree-sitter grammar unavailable",
)
class TestCSharpDottedResolveAndContext:
    def test_csharp_parameterised_method_matches_class_dot_method(
        self, tmp_path: Path
    ) -> None:
        root, store = _index_files(
            tmp_path,
            "csresolve",
            {
                "Alpha.cs": (
                    "namespace App {\n"
                    "    public class Alpha {\n"
                    "        public int Low(int x) => 1;\n"
                    "    }\n"
                    "}\n"
                ),
                "Beta.cs": (
                    "namespace App {\n"
                    "    public class Beta {\n"
                    "        public int Low(int x) => 2;\n"
                    "        public int Low(int x, string label) => 3;\n"
                    "    }\n"
                    "}\n"
                ),
            },
        )
        rows = graph_query.resolve(store.fetch_all, "csresolve", "Beta.Low")
        assert len(rows) == 3
        assert rows[0]["qualified_name"].endswith(".Beta.Low(int)")
        assert rows[1]["qualified_name"].endswith(".Beta.Low(int, string)")
        assert rows[2]["qualified_name"].endswith(".Alpha.Low(int)")

        slice_ = context(store.fetch_all, "csresolve", "Beta.Low", 1000, root)
        assert slice_["resolved"] is not None
        assert slice_["resolved"].endswith(".Beta.Low(int)")
        assert "=> 2;" in slice_["pieces"][0]["source"]

        # Multi-parameter C# signatures contain spaces (", ") and must resolve via graph.
        spaced = context(
            store.fetch_all, "csresolve", "Beta.Low(int, string)", 1000, root
        )
        assert spaced["resolved"] is not None
        assert spaced["resolved"].endswith(".Beta.Low(int, string)")
        assert "=> 3;" in spaced["pieces"][0]["source"]

        # Exact full qualified name with spaces also resolves.
        exact = context(store.fetch_all, "csresolve", spaced["resolved"], 1000, root)
        assert exact["resolved"] == spaced["resolved"]

    def test_bare_name_does_not_promote_signature_qn_into_suffix_tier(
        self, tmp_path: Path
    ) -> None:
        root, store = _index_files(
            tmp_path,
            "csbare",
            {
                "Alpha.cs": (
                    "namespace App {\n"
                    "    public class Alpha {\n"
                    "        public int Low(int x) => 1;\n"
                    "    }\n"
                    "}\n"
                ),
                "beta.py": "def Low():\n    return 2\n",
            },
        )
        exact, suffix, by_name = graph_query.resolve_name_tiers(
            store.fetch_all, "csbare", "Low"
        )
        assert exact == []
        assert [s["qualified_name"] for s in suffix] == ["csbare.beta.Low"]
        assert any(s["qualified_name"].endswith(".Alpha.Low(int)") for s in by_name)
        slice_ = context(store.fetch_all, "csbare", "Low", 1000, root)
        assert slice_["resolved"] == "csbare.beta.Low"
