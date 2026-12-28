"""Call confidence is a per-site decision, including at later hops."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import anyio
import pytest
from typer.testing import CliRunner

from codebase_rag import constants as cs
from codebase_rag import graph_query as graph
from codebase_rag.cli import app
from codebase_rag.dead_code import collect_dead_code, default_dead_code_config
from codebase_rag.edge_resolution import resolution_at_least
from codebase_rag.mcp.server import _invalid_arguments
from codebase_rag.mcp.tools import MCPToolsRegistry
from codebase_rag.tests.test_database_schema import _build, _db
from codebase_rag.tests.test_heuristic_candidates import _MODEL

_WALK = {
    "models.py": _MODEL,
    "caller.py": """def consume(value):
    value.release()

class View:
    def draw(self):
        self.show()
""",
    "test_use.py": """from caller import View, consume

def test_release(value):
    consume(value)

def test_draw():
    View().draw()
""",
}
_RANKED = "app.models.Invoice.show"
_UNIQUE = "app.models.Invoice.release"


def test_filter_applies_before_traversing_a_frontier(tmp_path: Path) -> None:
    with _db(tmp_path) as db:
        _build(tmp_path / "app", db, "app", "", _WALK)
        fetch = db.fetch_all
        owners = graph.callers(
            fetch, "app", _UNIQUE, depth=2, min_resolution="unique_name"
        )
        assert [
            (r["qualified_name"], r["depth"], r.get("candidates")) for r in owners
        ] == [
            ("app.caller.consume", 1, 1),
            ("app.test_use.test_release", 2, None),
        ]
        assert owners[0]["heuristic_kind"] == "unique_name"
        assert "candidates" not in owners[1] and "heuristic_kind" not in owners[1]
        assert (
            graph.callers(fetch, "app", _UNIQUE, depth=2, min_resolution="exact") == []
        )
        assert (
            graph.callers(fetch, "app", _RANKED, depth=2, min_resolution="unique_name")
            == []
        )
        start = "app.test_use.test_draw"
        rows = graph.callees(fetch, "app", start, depth=2)
        assert [
            (r["qualified_name"], r["depth"], r.get("candidates")) for r in rows
        ] == [("app.caller.View.draw", 1, None), (_RANKED, 2, 3)]
        assert rows[1]["heuristic_kind"] == "ranked"
        assert (
            graph.callees(fetch, "app", start, depth=2, min_resolution="unique_name")
            == rows[:1]
        )
        assert (
            graph.tests_reaching(fetch, "app", _UNIQUE, min_resolution="unique_name")[
                0
            ]["depth"]
            == 2
        )
        assert not graph.tests_reaching(
            fetch, "app", _RANKED, min_resolution="unique_name"
        )
        assert not graph.tests_reaching(fetch, "app", _UNIQUE, min_resolution="exact")


@pytest.mark.parametrize(
    ("floor", "dead"),
    [
        (None, set()),
        ("heuristic", set()),
        ("unique_name", {_RANKED}),
        ("overload", {_RANKED, _UNIQUE}),
        ("exact", {_RANKED, _UNIQUE}),
    ],
)
def test_liveness_uses_the_same_threshold(
    tmp_path: Path, floor: str | None, dead: set[str]
) -> None:
    with _db(tmp_path) as db:
        _build(tmp_path / "app", db, "app", "", _WALK)
        config = default_dead_code_config(True, False)._replace(
            public_roots=False, min_resolution=floor
        )
        rows = collect_dead_code(db, "app", config)
        assert {r["qualified_name"] for r in rows} & {_UNIQUE, _RANKED} == dead


def test_unlabelled_legacy_edges_keep_the_original_confidence_order() -> None:
    for label in (None, "overload", "exact", "dynamic", "trace_confirmed"):
        assert resolution_at_least(label, "unique_name")
    assert not resolution_at_least("heuristic", "unique_name")
    assert not resolution_at_least("unexpected", "unique_name")
    assert not resolution_at_least(
        "heuristic", "overload", candidates=1, heuristic_kind="unique_name"
    )


def test_cli_filters_graph_queries_and_dead_code(tmp_path: Path) -> None:
    with _db(tmp_path) as db:
        _build(tmp_path / "app", db, "app", "", _WALK)

    def read(*args: str) -> list[dict]:
        with patch(
            "codebase_rag.cli_runtime.connect_memgraph", return_value=_db(tmp_path)
        ):
            result = CliRunner().invoke(app, ["graph", *args, "-p", "app"])
        assert result.exit_code == 0, result.output
        return json.loads(result.stdout)

    assert read("callers", _RANKED)[0]["candidates"] == 3
    assert read("callers", _RANKED, "--min-resolution", "unique_name") == []
    assert (
        read("callees", "app.caller.consume", "--min-resolution", "unique_name")[0][
            "heuristic_kind"
        ]
        == "unique_name"
    )
    assert read("tests-reaching", _UNIQUE, "--min-resolution", "exact") == []
    with patch("codebase_rag.cli.connect_memgraph", return_value=_db(tmp_path)):
        result = CliRunner().invoke(
            app,
            [
                "dead-code",
                "--no-public-roots",
                "--min-resolution",
                "unique_name",
                "--format",
                "json",
                "-p",
                "app",
            ],
        )
    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    assert {r["qualified_name"] for r in report} & {_UNIQUE, _RANKED} == {_RANKED}


@pytest.mark.anyio
async def test_mcp_follows_the_same_edges_and_rejects_unknown_floors(
    tmp_path: Path,
) -> None:
    root = tmp_path / "app"
    with _db(tmp_path) as db:
        _build(root, db, "app", "", _WALK)
        reg = MCPToolsRegistry(
            project_root=str(root), ingestor=db, cypher_gen=MagicMock()
        )
        assert (await reg.callers(_RANKED, project="app"))[0][
            "heuristic_kind"
        ] == "ranked"
        assert (
            await reg.callers(_RANKED, project="app", min_resolution="unique_name")
            == []
        )
        assert (
            await reg.callees(
                "app.caller.consume", project="app", min_resolution="unique_name"
            )
        )[0]["candidates"] == 1
        assert (
            await reg.tests_reaching(
                _RANKED, project="app", min_resolution="unique_name"
            )
            == []
        )
        dead = await reg.dead_code(
            project="app", public_roots=False, min_resolution="unique_name"
        )
        assert {r["qualified_name"] for r in dead["candidates"]} & {
            _UNIQUE,
            _RANKED,
        } == {_RANKED}
        assert "error" in await reg.dead_code(project="app", min_resolution="unknown")

        async def check_reader(floor: str | None, expected: int) -> None:
            rows = await reg.callers(_RANKED, project="app", min_resolution=floor)
            assert len(rows) == expected

        async with anyio.create_task_group() as readers:
            readers.start_soon(check_reader, "unique_name", 0)
            readers.start_soon(check_reader, None, 1)
            readers.start_soon(check_reader, "exact", 0)
            readers.start_soon(check_reader, "heuristic", 1)

        # Implementors shares the traversal arguments but reads inheritance
        # edges. A call-resolution filter has no meaning on this tool.
        implementors = next(
            tool
            for tool in reg.get_tool_schemas()
            if tool.name == cs.MCPToolName.IMPLEMENTORS
        )
        assert (
            cs.MCPParamName.MIN_RESOLUTION not in implementors.inputSchema["properties"]
        )

        for tool in (
            cs.MCPToolName.CALLERS,
            cs.MCPToolName.CALLEES,
            cs.MCPToolName.TESTS_REACHING,
            cs.MCPToolName.DEAD_CODE,
        ):
            args = {"min_resolution": "unique_name"}
            if tool != cs.MCPToolName.DEAD_CODE:
                args["qualified_name"] = _UNIQUE
            assert _invalid_arguments(reg, tool, args) is None
            assert _invalid_arguments(reg, tool, {**args, "min_resolution": "ranked"})
