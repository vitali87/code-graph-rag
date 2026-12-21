# Symbols from ast-grep tier languages carry is_exported=True (the tier has no
# visibility analysis and marks them exported so dead-code does not false-flag
# every one). That makes them unconditional roots, so dead-code analysis can
# never report them -- correct, but silently zero-recall: a Ruby-heavy repo
# gets "no dead code found" with no hint that its Ruby was never analyzed.
# These cover the count that makes the exemption visible in the report.
from __future__ import annotations

import json
import re
from unittest.mock import MagicMock, patch

from typer.testing import CliRunner

from codebase_rag import constants as cs
from codebase_rag import cypher_queries as cq
from codebase_rag.cli import app
from codebase_rag.dead_code import (
    count_structural_tier_symbols,
)
from codebase_rag.types_defs import PropertyValue, ResultRow

_FUNCTION = cs.NodeLabel.FUNCTION.value
_METHOD = cs.NodeLabel.METHOD.value
_CLASS = cs.NodeLabel.CLASS.value
_MODULE = cs.NodeLabel.MODULE.value


def _node(
    label: str, qn: str, name: str, path: str, *, is_exported: bool = False
) -> ResultRow:
    return {
        "label": label,
        "qualified_name": qn,
        "name": name,
        "path": path,
        "start_line": 1,
        "end_line": 2,
        "decorators": [],
        "is_exported": is_exported,
        "overrides_external": False,
    }


def _ruby_and_python_nodes() -> list[ResultRow]:
    # Ruby nodes as AstGrepTier._emit_definition writes them: is_exported=True.
    return [
        _node(_MODULE, "proj.lib.orders", "orders.rb", "lib/orders.rb"),
        _node(
            _FUNCTION,
            "proj.lib.orders.process_order",
            "process_order",
            "lib/orders.rb",
            is_exported=True,
        ),
        _node(
            _CLASS,
            "proj.lib.orders.Order",
            "Order",
            "lib/orders.rb",
            is_exported=True,
        ),
        # Method is counted alongside Function and Class, so it belongs in the
        # fixture: without it, dropping Method from the counted labels would
        # not fail a single test.
        _node(
            _METHOD,
            "proj.lib.orders.Order.total",
            "total",
            "lib/orders.rb",
            is_exported=True,
        ),
        _node(_MODULE, "proj.app", "app.py", "app.py"),
        _node(_FUNCTION, "proj.app.orphan", "orphan", "app.py"),
    ]


class TestCountStructuralTierSymbols:
    def test_counts_only_structural_tier_symbols(self) -> None:
        # The Python orphan is analyzable and must not inflate the notice; the
        # Ruby module node is not a candidate symbol either.
        count = count_structural_tier_symbols(_ruby_and_python_nodes())

        assert count == 3


_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def _plain_text(output: str) -> str:
    # Strip styling and collapse rich's wrap breaks so assertions match the
    # message as written rather than as laid out for the terminal width.
    return " ".join(_ANSI_RE.sub("", output).split())


def _mock_ingestor(nodes: list[ResultRow]) -> MagicMock:
    mock = MagicMock()
    mock.list_projects.return_value = ["proj"]

    def _fetch(
        query: str, params: dict[str, PropertyValue] | None = None
    ) -> list[ResultRow]:
        return nodes if query == cq.CYPHER_DEAD_CODE_NODES else []

    mock.fetch_all.side_effect = _fetch
    mock.__enter__ = MagicMock(return_value=mock)
    mock.__exit__ = MagicMock(return_value=False)
    return mock


class TestDeadCodeCommandNotice:
    def test_notice_shown_when_nothing_reported(self) -> None:
        # The case the notice exists for: every Ruby symbol is exempt, so the
        # report says "none found" and must not imply Ruby was covered.
        ruby_only = [
            _node(_MODULE, "proj.lib.orders", "orders.rb", "lib/orders.rb"),
            _node(
                _FUNCTION,
                "proj.lib.orders.process_order",
                "process_order",
                "lib/orders.rb",
                is_exported=True,
            ),
        ]
        with patch(
            "codebase_rag.cli.connect_memgraph", return_value=_mock_ingestor(ruby_only)
        ):
            result = CliRunner().invoke(app, ["dead-code"])

        assert result.exit_code == 0
        # Rich styles and wraps the line, so match on plain text with ANSI
        # escapes and inserted breaks removed.
        plain = _plain_text(result.output)
        assert cs.CLI_DEADCODE_NONE in plain
        assert "1 symbol(s) in structural-tier languages were not analyzed" in plain

    def test_json_output_stays_parseable(self) -> None:
        # The notice must not contaminate machine-readable output.
        nodes = _ruby_and_python_nodes()
        with patch(
            "codebase_rag.cli.connect_memgraph", return_value=_mock_ingestor(nodes)
        ):
            result = CliRunner().invoke(app, ["dead-code", "--format", "json"])

        assert result.exit_code == 0
        payload = json.loads(result.output)
        assert [row["qualified_name"] for row in payload] == ["proj.app.orphan"]

    def test_notice_alone_does_not_fail_the_build(self) -> None:
        # The notice is informational: exempt symbols are not findings, so
        # --fail-on-found must still exit 0 when nothing is actually dead.
        # Otherwise indexing a Ruby file would break someone's CI gate.
        ruby_only = [
            _node(_MODULE, "proj.lib.orders", "orders.rb", "lib/orders.rb"),
            _node(
                _FUNCTION,
                "proj.lib.orders.process_order",
                "process_order",
                "lib/orders.rb",
                is_exported=True,
            ),
        ]
        with patch(
            "codebase_rag.cli.connect_memgraph", return_value=_mock_ingestor(ruby_only)
        ):
            result = CliRunner().invoke(app, ["dead-code", "--fail-on-found"])

        assert result.exit_code == 0
        assert "structural-tier" in _plain_text(result.output)
