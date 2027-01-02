"""A sync says when a supported language's grammar is not installed.

The base package ships only `tree-sitter-python`; every other grammar comes
from the `treesitter-full` extra, and three of the docs' getting-started
paths installed without it. A TypeScript repo then synced to bare File nodes
with exit 0 and no word about TypeScript, and `cgr doctor` passed
(issue #2905).
"""

from __future__ import annotations

import re
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from loguru import logger
from typer.testing import CliRunner

from codebase_rag import cli as cli_module
from codebase_rag import constants as cs
from codebase_rag import parser_loader
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.schemas import HealthCheckResult
from codebase_rag.tests import conftest as tests_conftest
from codebase_rag.tests.engine_modes import not_compared
from codebase_rag.tools.health_checker import HealthChecker

_DOCS = Path(__file__).resolve().parents[2] / "docs"


def _sync(root: Path, languages: set[cs.SupportedLanguage] | None) -> list[str]:
    parsers, queries = load_parsers()
    if cs.SupportedLanguage.PYTHON not in parsers:
        pytest.skip("python grammar unavailable")
    if languages is not None:
        parsers = {lang: parsers[lang] for lang in languages}
        queries = {lang: queries[lang] for lang in languages}
    warnings: list[str] = []
    handler = logger.add(lambda m: warnings.append(str(m)), level="WARNING")
    try:
        GraphUpdater(
            ingestor=MagicMock(), repo_path=root, parsers=parsers, queries=queries
        ).run(force=True)
    finally:
        logger.remove(handler)
    return warnings


def _write_repo(root: Path) -> Path:
    (root / "src").mkdir(parents=True)
    (root / "src" / "users.ts").write_text(
        "export function findUser(id: number): number {\n  return id;\n}\n"
    )
    (root / "src" / "orders.ts").write_text("export const n = 1;\n")
    (root / "main.go").write_text("package main\n\nfunc main() {}\n")
    (root / "app.py").write_text("def main():\n    return 1\n")
    (root / "notes.txt").write_text("not code\n")
    return root


def _grammar_warnings(warnings: list[str]) -> list[str]:
    return [w for w in warnings if "treesitter-full" in w]


@not_compared()
def test_sync_warns_only_for_files_with_missing_grammars(tmp_path: Path) -> None:
    # Base install (Python alone) reports missing TS and Go files.
    warnings = _sync(_write_repo(tmp_path / "base"), {cs.SupportedLanguage.PYTHON})
    grammar = _grammar_warnings(warnings)
    assert len(grammar) == 1, warnings
    assert "3 file(s)" in grammar[0], grammar
    assert "typescript: 2" in grammar[0], grammar
    assert "go: 1" in grammar[0], grammar

    # Full install warns nothing.
    full_warnings = _sync(_write_repo(tmp_path / "full"), None)
    assert _grammar_warnings(full_warnings) == [], full_warnings

    # Files without a tree-sitter grammar (.txt, .md) are never counted.
    non_code = tmp_path / "non_code"
    non_code.mkdir()
    (non_code / "app.py").write_text("def main():\n    return 1\n")
    (non_code / "notes.txt").write_text("not code\n")
    (non_code / "README.md").write_text("# readme\n")
    assert _grammar_warnings(_sync(non_code, {cs.SupportedLanguage.PYTHON})) == []


def _without_pip_grammars(
    monkeypatch: pytest.MonkeyPatch, absent: set[cs.SupportedLanguage]
) -> None:
    # The base install: these languages' pip packages do not import.
    modules = {parser_loader._IMPORT_SPECS[lang].module_path for lang in absent}
    real = parser_loader._import_pip_grammar
    monkeypatch.setattr(
        parser_loader,
        "_import_pip_grammar",
        lambda module, attr: None if module in modules else real(module, attr),
    )


class _GrammarOnlyChecker:
    """Doctor with the grammar check alone, two grammars missing."""

    def run_all_checks(self) -> list[HealthCheckResult]:
        return [self.result]

    def get_summary(self) -> tuple[int, int]:
        return 0, 1

    result = HealthCheckResult(
        name=cs.HEALTH_CHECK_GRAMMARS_MISSING.format(missing=2, count=15),
        passed=False,
        message=cs.HEALTH_CHECK_GRAMMARS_MISSING_MSG,
        error=cs.HEALTH_CHECK_GRAMMARS_MISSING_ERROR.format(languages="go, typescript"),
    )


def test_doctor_missing_incompatible_cli_and_docs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Full install passes when all grammars are available.
    if not tests_conftest._unavailable_grammars():
        assert HealthChecker().check_tree_sitter_grammars().passed

    # Missing pip grammars are named with install extra hint.
    with monkeypatch.context() as mp:
        mp.chdir(tmp_path)
        _without_pip_grammars(mp, {cs.SupportedLanguage.TS, cs.SupportedLanguage.GO})
        result = HealthChecker().check_tree_sitter_grammars()
        assert not result.passed, result
        assert result.error is not None
        assert "go" in result.error
        assert "typescript" in result.error
        assert "treesitter-full" in result.error

    # Incompatible ABI grammar is counted as missing.
    with monkeypatch.context() as mp:
        mp.chdir(tmp_path)
        go = parser_loader._IMPORT_SPECS[cs.SupportedLanguage.GO].module_path
        real = parser_loader._import_pip_grammar

        def incompatible() -> object:
            raise ValueError("Incompatible Language version 99")

        mp.setattr(
            parser_loader,
            "_import_pip_grammar",
            lambda module, attr: incompatible if module == go else real(module, attr),
        )
        assert cs.SupportedLanguage.GO in parser_loader.missing_grammars()

    # Doctor CLI prints [treesitter-full] without Rich stripping markup brackets.
    with monkeypatch.context() as mp:
        mp.setattr(cli_module, "HealthChecker", _GrammarOnlyChecker)
        cli_res = CliRunner().invoke(cli_module.app, ["doctor"])
        assert 'pip install "code-graph-rag[treesitter-full]"' in cli_res.output, (
            cli_res.output
        )

    # Getting-started docs never recommend bare installs without grammars.
    for doc in ("index.md", "guide/mcp-server.md", "claude-code-setup.md"):
        text = (_DOCS / doc).read_text(encoding="utf-8")
        bare = re.findall(r"^\s*(?:pip install code-graph-rag|uv sync)\s*$", text, re.M)
        assert bare == [], (doc, bare)


def test_doctor_does_not_build_a_grammar_checkout(
    monkeypatch: pytest.MonkeyPatch, cgr_checkout: Path
) -> None:
    submodule = parser_loader._submodule_path(cs.SupportedLanguage.GO)
    assert submodule is not None
    assert submodule.is_relative_to(cgr_checkout)
    parser_loader._bindings_path(submodule).mkdir(parents=True)
    (submodule / cs.SETUP_PY).write_text("raise SystemExit(1)\n")
    monkeypatch.setattr(parser_loader, "_loader_cache", {})
    _without_pip_grammars(monkeypatch, {cs.SupportedLanguage.GO})
    ran: list[str] = []
    monkeypatch.setattr(
        parser_loader,
        "_build_submodule",
        lambda lang, _path: ran.append(lang) or False,
    )
    monkeypatch.setattr(
        parser_loader, "_import_submodule", lambda lang, _path: ran.append(lang)
    )
    result = HealthChecker().check_tree_sitter_grammars()
    assert ran == [], ran
    assert result.error is not None, result
    assert "go" in result.error, result
