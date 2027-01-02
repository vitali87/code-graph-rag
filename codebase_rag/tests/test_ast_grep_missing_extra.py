# Issue #2634: every documented install command left out the `ast-grep`
# extra, so Ruby, Kotlin, Swift, ... files were indexed as bare File nodes
# while the sync reported success. The only hint was one stdlib-logging line
# printed when the updater was BUILT, before any file was seen: it named no
# file or language, it also printed for repositories with no such file, and
# `-q` could not silence it. Installing the extra afterwards did not help
# either, since the next sync of an otherwise unchanged repository took the
# in-sync fast path and never parsed those files.


from __future__ import annotations

import logging
import sys
from collections.abc import Generator
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from loguru import logger

from codebase_rag import constants as cs
from codebase_rag.capture import resolve_capture
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.tests.engine_modes import not_compared

RUBY = (
    'require "json"\n'
    "\n"
    "class Greeter\n"
    "  def hello(name)\n"
    '    "hi #{name}"\n'
    "  end\n"
    "end\n"
    "\n"
    "def main\n"
    '  Greeter.new.hello("x")\n'
    "end\n"
)


KOTLIN = "package demo\n\nclass Util {\n    fun twice(x: Int): Int = x * 2\n}\n"


PYTHON = "def helper():\n    return 1\n"


_TIER_LOGGERS = (
    "codebase_rag.parsers.ast_grep_tier",
    "codebase_rag.analyzers.ast_grep_analyzer",
)


@pytest.fixture
def warnings() -> Generator[list[str], None, None]:
    messages: list[str] = []
    sink_id = logger.add(
        lambda message: messages.append(message.record["message"]), level="WARNING"
    )
    yield messages
    logger.remove(sink_id)


@pytest.fixture
def without_ast_grep(monkeypatch: pytest.MonkeyPatch) -> None:
    # A None entry makes `import ast_grep_py` raise ImportError, which is what
    # an install without the extra sees.
    monkeypatch.setitem(sys.modules, "ast_grep_py", None)


def _write(repo: Path, files: dict[str, str]) -> None:
    for rel, content in files.items():
        (repo / rel).write_text(content, encoding="utf-8")


def _sync(repo: Path) -> tuple[GraphUpdater, MagicMock]:
    parsers, queries = load_parsers()
    ingestor = MagicMock()
    updater = GraphUpdater(
        ingestor=ingestor,
        repo_path=repo,
        parsers=parsers,
        queries=queries,
        project_name="demo",
    )
    updater.run()
    return updater, ingestor


def _names(ingestor: MagicMock, label: cs.NodeLabel) -> set[str]:
    return {
        c.args[1].get(cs.KEY_NAME)
        for c in ingestor.ensure_node_batch.call_args_list
        if str(c.args[0]) == label.value
    }


def _ast_grep_mentions(messages: list[str]) -> list[str]:
    return [m for m in messages if "ast-grep" in m]


def _stdlib_tier_records(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.name in _TIER_LOGGERS]


class TestUnparsedFilesAreNamed:
    @not_compared()
    def test_one_warning_counts_the_files_and_names_languages_and_extra(
        self, tmp_path: Path, without_ast_grep: None, warnings: list[str]
    ) -> None:
        _write(
            tmp_path,
            {"app.rb": RUBY, "other.rb": RUBY, "util.kt": KOTLIN, "tool.py": PYTHON},
        )

        _sync(tmp_path)

        [message] = _ast_grep_mentions(warnings)
        assert message.startswith("3 file(s) ")
        assert "kotlin: 1" in message
        assert "ruby: 2" in message
        assert "code-graph-rag[" in message
        assert "ast-grep]" in message

    def test_repo_without_tier_files_gets_no_ast_grep_message(
        self,
        tmp_path: Path,
        without_ast_grep: None,
        warnings: list[str],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        _write(tmp_path, {"tool.py": PYTHON})

        with caplog.at_level(logging.DEBUG):
            _sync(tmp_path)

        assert _ast_grep_mentions(warnings) == []
        assert _stdlib_tier_records(caplog) == []


class TestTierLogsThroughLoguru:
    def test_findings_without_the_extra_are_reported_through_loguru(
        self,
        tmp_path: Path,
        without_ast_grep: None,
        warnings: list[str],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        from codebase_rag.analyzers import FindingAnalyzer

        with caplog.at_level(logging.DEBUG):
            FindingAnalyzer(MagicMock(), tmp_path, resolve_capture(["+findings"]))

        [message] = _ast_grep_mentions(warnings)
        assert "ast-grep]" in message
        assert _stdlib_tier_records(caplog) == []


class TestInstallingTheExtraReparses:
    def test_unchanged_tier_files_are_parsed_once_the_extra_is_installed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _write(tmp_path, {"app.rb": RUBY, "tool.py": PYTHON})
        with monkeypatch.context() as missing:
            missing.setitem(sys.modules, "ast_grep_py", None)
            _sync(tmp_path)
            settled, ingestor = _sync(tmp_path)
        assert settled.skipped_because_in_sync is True
        assert "Greeter" not in _names(ingestor, cs.NodeLabel.CLASS)

        installed, ingestor = _sync(tmp_path)

        assert installed.skipped_because_in_sync is False
        assert "Greeter" in _names(ingestor, cs.NodeLabel.CLASS)
        assert "main" in _names(ingestor, cs.NodeLabel.FUNCTION)


class TestUnchangedBehaviour:
    def test_with_the_extra_tier_files_parse_and_nothing_is_reported(
        self, tmp_path: Path, warnings: list[str]
    ) -> None:
        _write(tmp_path, {"app.rb": RUBY, "util.kt": KOTLIN})

        _, ingestor = _sync(tmp_path)

        assert _ast_grep_mentions(warnings) == []
        assert {"Greeter", "Util"} <= _names(ingestor, cs.NodeLabel.CLASS)

    def test_without_the_extra_tier_files_still_get_their_file_node(
        self, tmp_path: Path, without_ast_grep: None
    ) -> None:
        _write(tmp_path, {"app.rb": RUBY})

        _, ingestor = _sync(tmp_path)

        assert "app.rb" in _names(ingestor, cs.NodeLabel.FILE)
        assert _names(ingestor, cs.NodeLabel.CLASS) == set()
        assert _names(ingestor, cs.NodeLabel.FUNCTION) == set()
