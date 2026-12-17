"""Issue #2861: `cgr graph callers`/`callees`/... take any name `resolve` does.

`cgr graph resolve` finds a definition from a bare name, a dotted suffix or a
`path:line`, but the relationship commands matched their argument as a full,
project-prefixed qualified name only: `callees run` was refused as not in the
graph, although `resolve run` names exactly one definition, and the only form
that worked needed the unguessable `<dir>__<hash>` project prefix.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from click.testing import CliRunner

from codebase_rag import constants as cs
from codebase_rag import cypher_queries as cq
from codebase_rag.graph_cli import cli as graph_cli
from codebase_rag.tests import test_graph_unknown_targets as fake_graph
from codebase_rag.tests.test_graph_unknown_targets import (
    AREA,
    AVERAGE,
    CALLS,
    NODES,
    REPORT_TOTAL,
    SHAPE,
    SHAPES,
    TARGET_COMMANDS,
    TEST_TOTAL,
    TOTAL,
    UNUSED,
    FakeGraph,
    P,
)
from codebase_rag.types_defs import PropertyParams, ResultRow

# Lines in app/shapes.py; a module spans nothing.
SPANS: dict[str, tuple[int, int]] = {
    TOTAL: (1, 2),
    AVERAGE: (4, 5),
    SHAPE: (7, 12),
    AREA: (8, 9),
    UNUSED: (14, 15),
}


# `app/shapes.py`, and the same spans under a file named like the project:
# `app.py` in a project named `app` (Greptile, PR #2963).
SPANNED_PATHS = ("app/shapes.py", f"{P}.py")


# The module each spanned file holds, for the held-file lookup a location
# with no definition on its line is checked against.
SPANNED_MODULES = {"app/shapes.py": SHAPES, f"{P}.py": f"{P}.{P}"}


class SpannedGraph(FakeGraph):
    """FakeGraph that also answers a `path:line` lookup from SPANS."""

    def __call__(
        self, query: str, params: PropertyParams | None = None
    ) -> list[ResultRow]:
        if query == cq.CYPHER_GRAPH_LOCATION_FILES:
            self.queries.append(query)
            wanted = (params or {})[cs.CYPHER_PARAM_PATHS]
            assert isinstance(wanted, list)
            return [
                {cs.KEY_PATH: path, cs.KEY_QUALIFIED_NAME: qn}
                for path, qn in SPANNED_MODULES.items()
                if path in wanted
            ]
        if query != cq.CYPHER_GRAPH_RESOLVE_LOCATION:
            return super().__call__(query, params)
        self.queries.append(query)
        p = params or {}
        line = int(str(p[cs.KEY_LINE]))
        path = str(p[cs.KEY_PATH])
        return [
            {
                cs.KEY_LABEL: NODES[qn],
                cs.KEY_QUALIFIED_NAME: qn,
                cs.KEY_PATH: path,
                cs.KEY_START_LINE: start,
                cs.KEY_END_LINE: end,
            }
            for qn, (start, end) in SPANS.items()
            if path in SPANNED_PATHS and start <= line <= end
        ]


@pytest.fixture
def connected() -> Iterator[SpannedGraph]:
    graph = SpannedGraph()
    ingestor = MagicMock()
    ingestor.fetch_all = MagicMock(side_effect=graph)
    ingestor.__enter__ = MagicMock(return_value=ingestor)
    ingestor.__exit__ = MagicMock(return_value=False)
    with patch("codebase_rag.cli_runtime.connect_memgraph", return_value=ingestor):
        yield graph


def _graph(tmp_path: Path, *args: str) -> tuple[int, str, str]:
    result = CliRunner().invoke(
        graph_cli, [*args, "--project", P, "--repo-path", str(tmp_path)]
    )
    return result.exit_code, result.stdout, result.stderr


def _qns(out: str) -> list[str]:
    return [row["qualified_name"] for row in json.loads(out)]


def test_short_targets_locations_and_bare_names_resolve_across_commands(
    connected: SpannedGraph, tmp_path: Path
) -> None:
    for command, target, expected in (
        ("callees", "average", [TOTAL]),
        ("callers", "shapes.total", [AVERAGE, TEST_TOTAL]),
        ("callers", "app.shapes.total", [AVERAGE, TEST_TOTAL]),
        ("callers", "app/shapes.py:1", [AVERAGE, TEST_TOTAL]),
        ("callees", "app/shapes.py:5", [TOTAL]),
        ("callees", f"{P}.py:5", [TOTAL]),
        ("resolve", "total", [REPORT_TOTAL, TOTAL]),
    ):
        code, out, err = _graph(tmp_path, command, target)
        assert code == 0, (command, target, err)
        assert err == "", (command, target, err)
        assert _qns(out) == expected, (command, target)

    # Full qn works without triggering existence check.
    connected.queries.clear()
    code, out, err = _graph(tmp_path, "callers", TOTAL)
    assert code == 0
    assert _qns(out) == [AVERAGE, TEST_TOTAL]
    assert cq.CYPHER_GRAPH_NODE_EXISTS not in connected.queries

    # Method line resolves to method, and every target command takes bare names.
    code, out, err = _graph(tmp_path, "overrides", "app/shapes.py:8")
    assert code == 0
    assert json.loads(out) == []
    assert cq.CYPHER_GRAPH_OVERRIDES in connected.queries

    for command in TARGET_COMMANDS:
        code, out, err = _graph(tmp_path, command, "unused")
        assert code == 0, (command, err)
        assert json.loads(out) == [], (command, err)


LOCAL_HELPER = f"{P}.app.lib.helper"


def test_a_project_definition_wins_over_another_projects_exact_name(
    connected: SpannedGraph, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(NODES, "lib", "Module")
    monkeypatch.setitem(NODES, "lib.helper", "Function")
    monkeypatch.setitem(NODES, f"{P}.app.lib", "Module")
    monkeypatch.setitem(NODES, LOCAL_HELPER, "Function")
    monkeypatch.setattr(fake_graph, "CALLS", [*CALLS, (AVERAGE, LOCAL_HELPER)])

    code, out, err = _graph(tmp_path, "callers", "lib.helper")
    assert code == 0, err
    assert _qns(out) == [AVERAGE]


def test_ambiguous_and_unknown_short_targets_refused(
    connected: SpannedGraph, tmp_path: Path
) -> None:
    code, out, err = _graph(tmp_path, "callers", "total")
    assert code == cs.GRAPH_EXIT_AMBIGUOUS_TARGET
    assert out == ""
    assert "'total' names 2 definitions" in err
    assert TOTAL in err
    assert REPORT_TOTAL in err

    for target in (
        f"{P}.app.average",
        "app.average",
        "average_typo",
        "app/shapes.py:99",
    ):
        code, out, err = _graph(tmp_path, "callees", target)
        assert code == cs.GRAPH_EXIT_UNKNOWN_TARGET
        assert out == ""
        assert f"'{target}' is not in the graph" in err

    code, out, err = _graph(tmp_path, "callers", "app/nope.py:1")
    assert code == cs.GRAPH_EXIT_UNKNOWN_TARGET
    assert out == ""
    assert "No source file 'app/nope.py'" in err
