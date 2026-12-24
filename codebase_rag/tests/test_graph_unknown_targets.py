"""Issue #2461: `cgr graph` and its MCP tools refuse a project or a name the
graph does not hold, instead of answering as if nothing matched.

A typo in the hashed project name, a qualified name that does not exist and a
directory that was never indexed all printed `[]` with exit 0: the answer a
real "nothing calls it" gives, which an agent or a CI script acts on (a
function nobody calls is safe to delete; a change no test reaches needs no
test run). MCP named an unknown project but returned it as a successful
result listing every indexed project, and answered an unknown name with `[]`.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Awaitable, Callable, Iterator
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from click.testing import CliRunner
from mcp import Client, types
from typer.testing import CliRunner as TyperRunner

from codebase_rag import constants as cs
from codebase_rag import cypher_queries as cq
from codebase_rag import graph_query
from codebase_rag.cli import app
from codebase_rag.graph_cli import cli as graph_cli
from codebase_rag.mcp import server as mcp_server
from codebase_rag.mcp.tools import MCPToolsRegistry
from codebase_rag.types_defs import MCPHandlerType, PropertyParams, ResultRow
from codebase_rag.utils import qn_markers
from codebase_rag.utils.path_utils import derive_project_name

P = "gq__e7a07807"
# Another checkout of a directory named `gq`: same `<dir>` part, other hash.
TWIN = "gq__0badc0de"
UNRELATED = "zeta__00000000"
ROOTS: dict[str, str | None] = {
    P: "/repos/gq",
    TWIN: "/elsewhere/gq",
    UNRELATED: "/repos/zeta",
}

SHAPES = f"{P}.app.shapes"
TOTAL = f"{SHAPES}.total"
AVERAGE = f"{SHAPES}.average"
UNUSED = f"{SHAPES}.unused"
SHAPE = f"{SHAPES}.Shape"
AREA = f"{SHAPE}.area"
TEST_TOTAL = f"{P}.tests.test_shapes.test_total"
REPORT_TOTAL = f"{P}.app.report.total"
EXTERNAL = "os"
FOREIGN = f"{TWIN}.lib.helper"

NODES: dict[str, str] = {
    f"{P}.app": "Module",
    SHAPES: "Module",
    TOTAL: "Function",
    AVERAGE: "Function",
    UNUSED: "Function",
    SHAPE: "Class",
    AREA: "Method",
    f"{P}.app.report": "Module",
    # A second `total` elsewhere in the project: the suggestion for a name
    # whose module part is wrong.
    REPORT_TOTAL: "Function",
    f"{P}.tests.test_shapes": "Module",
    TEST_TOTAL: "Function",
    EXTERNAL: "ExternalModule",
    FOREIGN: "Function",
}
CALLS: list[tuple[str, str]] = [(AVERAGE, TOTAL), (TEST_TOTAL, TOTAL)]
_DEFINITION_LABELS = {label.value for label in cs.DEFINITION_NODE_LABELS}


def _path(qn: str) -> str:
    return "tests/test_shapes.py" if ".tests." in qn else "app/shapes.py"


def _row(qn: str) -> ResultRow:
    return {
        cs.KEY_LABEL: NODES[qn],
        cs.KEY_QUALIFIED_NAME: qn,
        cs.KEY_NAME: qn_markers.strip_dup_marker(qn.rsplit(".", 1)[-1]),
        cs.KEY_PATH: _path(qn),
        cs.KEY_START_LINE: 1,
        cs.KEY_END_LINE: 2,
        cs.KEY_DECORATORS: [],
        cs.KEY_DOCSTRING: None,
    }


class FakeGraph:
    """The fixed queries the graph tools issue, answered from NODES/CALLS."""

    def __init__(self, roots: dict[str, str | None] | None = None) -> None:
        self.roots = dict(ROOTS if roots is None else roots)
        self.queries: list[str] = []

    def __call__(
        self, query: str, params: PropertyParams | None = None
    ) -> list[ResultRow]:
        self.queries.append(query)
        p = params or {}
        prefix = str(p.get(cs.KEY_PROJECT_PREFIX, ""))
        qn = str(p.get(cs.KEY_QN, ""))
        if query == cq.CYPHER_LIST_PROJECTS:
            return [
                {cs.KEY_NAME: name, cs.KEY_ROOT_PATH: root}
                for name, root in sorted(self.roots.items())
            ]
        if query == cq.CYPHER_PROJECT_IS_INCOMPLETE:
            return []
        if query == cq.CYPHER_PROJECT_ROOT_PATH:
            root = self.roots.get(str(p.get(cs.KEY_PROJECT_NAME, "")))
            return [{cs.KEY_ROOT_PATH: root}] if root else []
        if query == cq.CYPHER_GRAPH_NODE_EXISTS:
            return [{cs.KEY_QUALIFIED_NAME: qn}] if qn in NODES else []
        if query == cq.CYPHER_GRAPH_DEFINITIONS_UNDER:
            return [
                {cs.KEY_QUALIFIED_NAME: q}
                for q, label in NODES.items()
                if q.startswith(prefix) and label in _DEFINITION_LABELS
            ]
        if query == cq.CYPHER_GRAPH_DEFINITION:
            return [
                _row(q)
                for q, label in NODES.items()
                if q == qn and q.startswith(prefix) and label in _DEFINITION_LABELS
            ]
        if query == cq.CYPHER_GRAPH_RESOLVE_NAME:
            return [
                _row(q)
                for q, label in NODES.items()
                if q.startswith(prefix)
                and label in _DEFINITION_LABELS
                and (
                    q == qn
                    or q.endswith(str(p[cs.KEY_SUFFIX]))
                    or qn_markers.strip_dup_marker(q.rsplit(".", 1)[-1])
                    == p[cs.KEY_NAME]
                )
            ]
        if query in (cq.CYPHER_GRAPH_CALLERS, cq.CYPHER_GRAPH_CALLEES):
            callers = query == cq.CYPHER_GRAPH_CALLERS
            out: list[ResultRow] = []
            for src, dst in CALLS:
                if (dst if callers else src) != qn:
                    continue
                other = src if callers else dst
                if other.startswith(prefix):
                    out.append(
                        {
                            **_row(other),
                            cs.KEY_LINE: 2,
                            cs.KEY_COL: 4,
                            cs.KEY_ARG_COUNT: 1,
                            cs.KEY_KWARG_NAMES: [],
                        }
                    )
            return out
        if query in (
            cq.CYPHER_GRAPH_IMPLEMENTORS,
            cq.CYPHER_GRAPH_OVERRIDES,
            cq.CYPHER_GRAPH_IMPORTERS,
        ):
            return []
        if query == cq.CYPHER_DELTA_CALLERS_OF:
            frontier = p[cs.KEY_QNS]
            assert isinstance(frontier, list)
            return [
                {**_row(src), cs.KEY_IS_EXPORTED: False, cs.KEY_TO_QN: dst}
                for src, dst in CALLS
                if dst in frontier and src.startswith(prefix)
            ]
        raise AssertionError(f"unexpected query: {query[:60]}")


@pytest.fixture
def graph() -> FakeGraph:
    return FakeGraph()


@pytest.fixture
def connected(graph: FakeGraph) -> Iterator[FakeGraph]:
    ingestor = MagicMock()
    ingestor.fetch_all = MagicMock(side_effect=graph)
    ingestor.__enter__ = MagicMock(return_value=ingestor)
    ingestor.__exit__ = MagicMock(return_value=False)
    with patch("codebase_rag.cli_runtime.connect_memgraph", return_value=ingestor):
        yield graph


def _graph(*args: str) -> tuple[int, str, str]:
    result = CliRunner().invoke(graph_cli, list(args))
    return result.exit_code, result.stdout, result.stderr


TARGET_COMMANDS = [
    "callers",
    "callees",
    "implementors",
    "overrides",
    "importers",
    "tests-reaching",
]


# --- cgr graph: an unknown project --------------------------------------------


class TestUnknownProject:
    def test_unknown_project_refusal_suggestions_and_subcommands(
        self, connected: FakeGraph, tmp_path: Path
    ) -> None:
        # Hash typo suggests close match only and issues no target queries.
        code, out, err = _graph(
            "callers", TOTAL, "--project", "gq__e7a07870", "--repo-path", str(tmp_path)
        )
        assert code == cs.GRAPH_EXIT_UNKNOWN_PROJECT
        assert out == ""
        assert "'gq__e7a07870' is not indexed" in err
        assert f"Did you mean: {P}" in err
        assert UNRELATED not in err
        assert connected.queries == [cq.CYPHER_LIST_PROJECTS]

        # Bare directory name suggests all checkouts of it.
        code, _, err = _graph(
            "resolve", "total", "--project", "gq", "--repo-path", str(tmp_path)
        )
        assert code == cs.GRAPH_EXIT_UNKNOWN_PROJECT
        assert P in err
        assert TWIN in err
        assert UNRELATED not in err

        # Unrelated name lists every indexed project without "Did you mean".
        code, _, err = _graph(
            "resolve",
            "x",
            "--project",
            "unrelated_name",
            "--repo-path",
            str(tmp_path),
        )
        assert code == cs.GRAPH_EXIT_UNKNOWN_PROJECT
        assert "Did you mean" not in err
        assert all(name in err for name in ROOTS)

        # Every graph subcommand refuses an unknown project cleanly.
        for command in ("resolve", "definition", *TARGET_COMMANDS):
            code, out, _ = _graph(
                command,
                TOTAL,
                "--project",
                "gq__e7a07870",
                "--repo-path",
                str(tmp_path),
            )
            assert code == cs.GRAPH_EXIT_UNKNOWN_PROJECT, command
            assert out == "", command


class TestNeverIndexedDirectory:
    def test_unindexed_custom_named_and_indexed_directories(
        self, graph: FakeGraph, connected: FakeGraph, tmp_path: Path
    ) -> None:
        code, out, err = _graph("resolve", "f", "--repo-path", str(tmp_path))
        assert code == cs.GRAPH_EXIT_UNKNOWN_PROJECT
        assert out == ""
        assert f"No project is indexed for {tmp_path.resolve()}" in err
        assert "cgr start --update-graph" in err

        # Custom-named checkout is suggested.
        graph.roots["custom"] = str(tmp_path)
        code, _, err = _graph("resolve", "f", "--repo-path", str(tmp_path))
        assert code == cs.GRAPH_EXIT_UNKNOWN_PROJECT
        assert "Did you mean: custom" in err

        # Derived project name answers normally.
        graph.roots[derive_project_name(tmp_path)] = str(tmp_path)
        code, out, err = _graph("resolve", "f", "--repo-path", str(tmp_path))
        assert code == 0, err
        assert json.loads(out) == []


class TestUnknownTarget:
    def test_unknown_target_refusal_suggestions_and_commands(
        self, connected: FakeGraph, tmp_path: Path
    ) -> None:
        # Typo suggests close match.
        code, out, err = _graph(
            "callers", f"{SHAPES}.tota", "--project", P, "--repo-path", str(tmp_path)
        )
        assert code == cs.GRAPH_EXIT_UNKNOWN_TARGET
        assert out == ""
        assert f"'{SHAPES}.tota' is not in the graph" in err
        assert f"Did you mean: {TOTAL}" in err

        # Wrong module suggests same short name across modules.
        code, _, err = _graph(
            "tests-reaching",
            f"{P}.app.total",
            "--project",
            P,
            "--repo-path",
            str(tmp_path),
        )
        assert code == cs.GRAPH_EXIT_UNKNOWN_TARGET
        assert TOTAL in err
        assert REPORT_TOTAL in err

        # Nothing close points at `cgr graph resolve`.
        code, _, err = _graph(
            "callers", f"{P}.zzz.qqq", "--project", P, "--repo-path", str(tmp_path)
        )
        assert code == cs.GRAPH_EXIT_UNKNOWN_TARGET
        assert "Did you mean" not in err
        assert "cgr graph resolve" in err

        # Every target command refuses an unknown target.
        for command in TARGET_COMMANDS:
            code, out, _ = _graph(
                command, f"{SHAPES}.tota", "--project", P, "--repo-path", str(tmp_path)
            )
            assert code == cs.GRAPH_EXIT_UNKNOWN_TARGET, command
            assert out == "", command


class TestWhatStillAnswers:
    """Negative: an empty answer about a name the graph holds is an answer."""

    def test_existing_targets_empty_answers_and_envelopes(
        self, connected: FakeGraph, tmp_path: Path
    ) -> None:
        # Non-empty query skips existence check and returns rows.
        code, out, err = _graph(
            "callers", TOTAL, "--project", P, "--repo-path", str(tmp_path)
        )
        assert code == 0, err
        assert [r["qualified_name"] for r in json.loads(out)] == [AVERAGE, TEST_TOTAL]
        assert cq.CYPHER_GRAPH_NODE_EXISTS not in connected.queries

        # Existing node with nothing to report returns [] for every target command.
        for command in TARGET_COMMANDS:
            code, out, err = _graph(
                command, UNUSED, "--project", P, "--repo-path", str(tmp_path)
            )
            assert code == 0, err
            assert json.loads(out) == []
            assert err == ""

        # Nodes outside the project (ExternalModule / foreign project) still exist.
        for target in (EXTERNAL, FOREIGN):
            code, out, err = _graph(
                "importers", target, "--project", P, "--repo-path", str(tmp_path)
            )
            assert code == 0, err
            assert json.loads(out) == []

        # `resolve` returns [] and `definition` preserves found=False envelope.
        code, out, err = _graph(
            "resolve", "no_such_name", "--project", P, "--repo-path", str(tmp_path)
        )
        assert code == 0, err
        assert json.loads(out) == [], err
        code, out, err = _graph(
            "definition", f"{SHAPES}.tota", "--project", P, "--repo-path", str(tmp_path)
        )
        assert code == 0, err
        assert json.loads(out)["found"] is False, err


def test_cli_exit_statuses_and_clean_connection_exit(
    graph: FakeGraph, tmp_path: Path
) -> None:
    ingestor = MagicMock()
    ingestor.fetch_all = MagicMock(side_effect=graph)
    ingestor.__enter__ = MagicMock(return_value=ingestor)
    ingestor.__exit__ = MagicMock(return_value=False)
    with patch("codebase_rag.cli_runtime.connect_memgraph", return_value=ingestor):
        _graph("callers", TOTAL, "--project", "x", "--repo-path", str(tmp_path))
        ingestor.__exit__.assert_called_once_with(None, None, None)

        runner = TyperRunner()
        project = runner.invoke(
            app,
            ["graph", "callers", TOTAL, "--project", "x", "--repo-path", str(tmp_path)],
        )
        target = runner.invoke(
            app,
            [
                "graph",
                "callers",
                f"{TOTAL}x",
                "--project",
                P,
                "--repo-path",
                str(tmp_path),
            ],
        )
    assert project.exit_code == cs.GRAPH_EXIT_UNKNOWN_PROJECT, project.output
    assert target.exit_code == cs.GRAPH_EXIT_UNKNOWN_TARGET, target.output


def test_close_project_names_and_similar_targets(graph: FakeGraph) -> None:
    assert graph_query.close_project_names("gq__e7a07870", ROOTS) == [P, TWIN]
    assert set(graph_query.close_project_names("gq", ROOTS)) == {P, TWIN}
    assert graph_query.close_project_names("unrelated_name", ROOTS) == []
    many = [f"gq__{i:08x}" for i in range(50)]
    assert (
        len(graph_query.close_project_names("gq__00000000", many))
        == cs.GRAPH_SUGGESTION_LIMIT
    )
    assert graph_query.similar_targets(graph, P, f"{SHAPES}.averag") == [AVERAGE]
    assert graph_query.similar_targets(graph, P, f"{P}.lib.helper") == []


# --- MCP -------------------------------------------------------------------------


@pytest.fixture
def registry(graph: FakeGraph, tmp_path: Path) -> MCPToolsRegistry:
    ingestor = MagicMock()
    ingestor.fetch_all = MagicMock(side_effect=graph)
    ingestor.list_projects.side_effect = lambda: sorted(graph.roots)
    ingestor.list_project_roots.side_effect = lambda: dict(graph.roots)
    with patch("codebase_rag.mcp.tools.load_parsers", return_value=({}, {})):
        return MCPToolsRegistry(
            project_root=str(tmp_path), ingestor=ingestor, cypher_gen=MagicMock()
        )


class TestMcp:
    async def test_mcp_unknown_targets_and_projects(
        self, graph: FakeGraph, registry: MCPToolsRegistry, tmp_path: Path
    ) -> None:
        # Unknown target returns error dict naming close match.
        for tool in ("callers", "tests_reaching"):
            handler: MCPHandlerType = getattr(registry, tool)
            result = await handler(f"{SHAPES}.tota", project=P)
            assert isinstance(result, dict)
            assert set(result) == {cs.DICT_KEY_ERROR}
            assert f"'{SHAPES}.tota' is not in the graph" in result[cs.DICT_KEY_ERROR]
            assert TOTAL in result[cs.DICT_KEY_ERROR]

        # Unknown project suggests close match only, or lists all if unrelated.
        close = await registry.resolve("total", project="gq__e7a07870")
        assert isinstance(close, dict)
        assert f"Did you mean: {P}" in close[cs.DICT_KEY_ERROR]
        assert UNRELATED not in close[cs.DICT_KEY_ERROR]

        unrelated = await registry.resolve("total", project="unrelated_name")
        assert isinstance(unrelated, dict)
        assert all(name in unrelated[cs.DICT_KEY_ERROR] for name in ROOTS)

        # Unindexed server root refused; existing empty target returns [].
        unindexed = await registry.callers(TOTAL)
        assert isinstance(unindexed, dict)
        assert str(tmp_path.resolve()) in unindexed[cs.DICT_KEY_ERROR]
        assert "index_repository" in unindexed[cs.DICT_KEY_ERROR]
        assert await registry.callers(UNUSED, project=P) == []
        assert await registry.tests_reaching(UNUSED, project=P) == []

        # Indexed server root answers normally.
        graph.roots[derive_project_name(tmp_path)] = str(tmp_path)
        assert await registry.resolve("total") == []


def _server_with(
    handler: MCPHandlerType | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Callable[[str], Awaitable[types.CallToolResult]]:
    monkeypatch.setenv(cs.MCPEnvVar.TARGET_REPO_PATH, str(tmp_path))
    monkeypatch.delenv(cs.MCPEnvVar.MCP_WORKSPACE, raising=False)
    tools = MagicMock()
    tools.get_tool_schemas.return_value = []
    tools.get_tool_handler.return_value = None if handler is None else (handler, True)
    with (
        patch.object(mcp_server, "setup_logging"),
        patch.object(mcp_server, "MemgraphIngestor"),
        patch.object(mcp_server, "LazyCypherGenerator"),
        patch.object(mcp_server, "create_mcp_tools_registry", return_value=tools),
        patch.object(
            type(mcp_server.settings), "active_orchestrator_config", MagicMock()
        ),
        patch.object(type(mcp_server.settings), "active_cypher_config", MagicMock()),
    ):
        server, _ = mcp_server.create_server()

    async def call(name: str) -> types.CallToolResult:
        async with Client(server, mode="legacy") as client:
            return await client.call_tool(name, {})

    return call


def _text(result: types.CallToolResult) -> str:
    block = result.content[0]
    assert isinstance(block, types.TextContent)
    return block.text


class TestMcpIsError:
    async def test_mcp_is_error_semantics(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def refuse() -> dict[str, str]:
            return {cs.DICT_KEY_ERROR: "Unknown project 'gq__e7a07870'."}

        res = await _server_with(refuse, tmp_path, monkeypatch)("resolve")
        assert res.is_error is True
        assert json.loads(_text(res)) == {
            cs.DICT_KEY_ERROR: "Unknown project 'gq__e7a07870'."
        }

        async def boom() -> list[str]:
            raise RuntimeError("down")

        err_res = await _server_with(boom, tmp_path, monkeypatch)("callers")
        assert err_res.is_error is True
        assert "down" in _text(err_res)

        unk = await _server_with(None, tmp_path, monkeypatch)("no_such_tool")
        assert unk.is_error is True

        async def empty() -> list[str]:
            return []

        ok_empty = await _server_with(empty, tmp_path, monkeypatch)("callers")
        assert ok_empty.is_error is False
        assert json.loads(_text(ok_empty)) == []

        async def applied() -> dict[str, str | bool]:
            return {"applied": True, cs.DICT_KEY_ERROR: "marker stuck"}

        ok_payload = await _server_with(applied, tmp_path, monkeypatch)("rename")
        assert ok_payload.is_error is False


async def test_mcp_natural_names_match_canonical_reads(
    graph: FakeGraph, registry: MCPToolsRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(NODES, f"{TWIN}.app.shapes.total", "Function")
    for handler in (registry.callers, registry.definition):
        graph.queries.clear()
        canonical = await handler(TOTAL, project=P)
        assert cq.CYPHER_GRAPH_RESOLVE_NAME not in graph.queries
        assert canonical == await handler("app.shapes.total", project=P)
        assert canonical == await handler("shapes.total", project=P)
    assert await registry.callers("shapes.unused", project=P) == []
    assert await registry.callers("unused", project=P) == []


async def test_mcp_natural_names_do_not_guess_or_cross_projects(
    graph: FakeGraph, registry: MCPToolsRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A second checkout has the same spelling; two local candidates must refuse.
    monkeypatch.setitem(NODES, f"{TWIN}.app.shapes.total", "Function")
    second = f"{P}.other.app.shapes.total"
    monkeypatch.setitem(NODES, second, "Function")
    for handler in (registry.callers, registry.definition):
        ambiguous = await handler("app.shapes.total", project=P)
        assert isinstance(ambiguous, dict)
        error = ambiguous[cs.DICT_KEY_ERROR]
        assert "ambiguous" in error.lower()
        assert TOTAL in error
        assert second in error
        assert TWIN not in error
        unknown = await handler("app.wrong.total", project=P)
        assert isinstance(unknown, dict)
        assert "not in the graph" in unknown[cs.DICT_KEY_ERROR]
        graph.queries.clear()
        assert isinstance(await handler("app.shapes.total", project="missing"), dict)
        assert cq.CYPHER_GRAPH_RESOLVE_NAME not in graph.queries
    # A real external/remote exact name remains legal even if there are no callers.
    assert await registry.callers(FOREIGN, project=P) == []
    assert await registry.callers(EXTERNAL, project=P) == []


async def test_mcp_natural_read_preserves_incomplete_refusal(
    graph: FakeGraph, registry: MCPToolsRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(registry, "_incomplete_refusal", lambda *_: "incomplete")
    for handler in (registry.callers, registry.definition):
        graph.queries.clear()
        assert await handler("app.shapes.total", project=P) == {
            cs.DICT_KEY_ERROR: "incomplete"
        }
        assert cq.CYPHER_GRAPH_RESOLVE_NAME not in graph.queries


async def test_mcp_natural_read_preserves_literal_external_target_on_local_collision(
    graph: FakeGraph, registry: MCPToolsRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    local_os = f"{P}.helpers.os"
    monkeypatch.setitem(NODES, local_os, "Function")
    monkeypatch.setattr(
        sys.modules[__name__],
        "CALLS",
        [*CALLS, (AVERAGE, local_os)],
    )

    assert await registry.callers(local_os, project=P)
    graph.queries.clear()
    assert await registry.callers(EXTERNAL, project=P) == []
    assert cq.CYPHER_GRAPH_RESOLVE_NAME not in graph.queries

    graph.queries.clear()
    defn = await registry.definition(EXTERNAL, project=P)
    assert isinstance(defn, dict)
    assert defn["found"] is False
    assert cs.DICT_KEY_ERROR not in defn
    assert cq.CYPHER_GRAPH_RESOLVE_NAME not in graph.queries


async def test_mcp_name_starting_with_project_prefix_is_resolved_when_not_literal(
    graph: FakeGraph, registry: MCPToolsRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = "app"
    graph.roots[project] = "/repos/app"
    canonical = "app.app.handler"
    caller = "app.app.caller"
    unused = "app.app.unused"
    for node in (canonical, caller, unused):
        monkeypatch.setitem(NODES, node, "Function")
    monkeypatch.setattr(
        sys.modules[__name__],
        "CALLS",
        [*CALLS, (caller, canonical)],
    )
    for handler in (registry.callers, registry.definition):
        graph.queries.clear()
        expected = await handler(canonical, project=project)
        assert cq.CYPHER_GRAPH_RESOLVE_NAME not in graph.queries
        assert cq.CYPHER_GRAPH_NODE_EXISTS not in graph.queries
        assert expected == await handler("app.handler", project=project)
        empty = await handler(unused, project=project)
        assert empty == await handler("app.unused", project=project)
        # Exact target wins even when a second symbol has the same source suffix.
        monkeypatch.setitem(NODES, "app.handler", "Function")
        graph.queries.clear()
        literal = await handler("app.handler", project=project)
        if isinstance(literal, dict):
            assert literal["found"] is True
            assert literal["qualified_name"] == "app.handler"
        else:
            assert literal == []
        assert cq.CYPHER_GRAPH_RESOLVE_NAME not in graph.queries
        monkeypatch.delitem(NODES, "app.handler")

        second = "app.other.app.handler"
        monkeypatch.setitem(NODES, second, "Function")
        ambiguous = await handler("app.handler", project=project)
        assert isinstance(ambiguous, dict)
        assert "ambiguous" in ambiguous[cs.DICT_KEY_ERROR].lower()
        assert canonical in ambiguous[cs.DICT_KEY_ERROR]
        assert second in ambiguous[cs.DICT_KEY_ERROR]
        monkeypatch.delitem(NODES, second)


async def test_mcp_shorthand_refuses_on_ownership_lookup_failure_without_foreign_leak(
    graph: FakeGraph, registry: MCPToolsRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = "app"
    foreign_project = "app.v2"
    graph.roots[project] = "/repos/app"
    graph.roots[foreign_project] = "/repos/app-v2"
    local_helper = "app.mod.helper"
    local_caller = "app.mod.caller"
    foreign_helper = "app.v2.mod.helper"
    foreign_only = "app.v2.mod.only_foreign"
    for node in (local_helper, local_caller, foreign_helper, foreign_only):
        monkeypatch.setitem(NODES, node, "Function")
    monkeypatch.setattr(
        sys.modules[__name__],
        "CALLS",
        [*CALLS, (local_caller, foreign_helper), (local_caller, foreign_only)],
    )

    fail_project_list = True

    def flaky_fetch(
        query: str, params: PropertyParams | None = None
    ) -> list[ResultRow]:
        if fail_project_list and query == cq.CYPHER_LIST_PROJECTS:
            raise RuntimeError("project list unavailable")
        return graph(query, params)

    registry.ingestor.fetch_all = MagicMock(side_effect=flaky_fetch)

    for handler in (registry.callers, registry.definition):
        res_ambig = await handler("helper", project=project)
        assert isinstance(res_ambig, dict)
        assert cs.DICT_KEY_ERROR in res_ambig
        assert foreign_helper not in res_ambig[cs.DICT_KEY_ERROR]

        res_single = await handler("only_foreign", project=project)
        assert isinstance(res_single, dict)
        assert cs.DICT_KEY_ERROR in res_single
        assert foreign_only not in res_single[cs.DICT_KEY_ERROR]

    fail_project_list = False
    literal_callers = await registry.callers(foreign_only, project=project)
    assert isinstance(literal_callers, list)
    assert len(literal_callers) == 1
    assert literal_callers[0]["qualified_name"] == local_caller


async def test_mcp_dotted_lookup_sees_cpp_overload_markers_without_picking_first(
    graph: FakeGraph, registry: MCPToolsRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = f"{P}.mod.Widget.run"
    second = f"{P}.mod.Widget.run@18"
    unrelated = f"{P}.mod.Other.run"
    for node in (first, second, unrelated):
        monkeypatch.setitem(NODES, node, "Method")

    for handler in (registry.callers, registry.definition):
        ambiguous = await handler("Widget.run", project=P)
        assert isinstance(ambiguous, dict)
        assert "ambiguous" in ambiguous[cs.DICT_KEY_ERROR].lower()
        assert first in ambiguous[cs.DICT_KEY_ERROR]
        assert second in ambiguous[cs.DICT_KEY_ERROR]
        assert unrelated not in ambiguous[cs.DICT_KEY_ERROR]

    marked = await registry.definition("Widget.run@18", project=P)
    assert isinstance(marked, dict)
    assert marked["found"] is True
    assert marked["qualified_name"] == second

    canonical = await registry.definition(first, project=P)
    assert isinstance(canonical, dict)
    assert canonical["found"] is True
    assert canonical["qualified_name"] == first


async def test_mcp_shorthand_reuses_verified_ownership_for_caller_walk(
    graph: FakeGraph, registry: MCPToolsRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = "app"
    graph.roots[project] = "/repos/app"
    graph.roots["app.v2"] = "/repos/app-v2"
    target = "app.mod.helper"
    local = "app.mod.caller"
    foreign = "app.v2.mod.caller"
    parent = "app.mod.parent"
    foreign_parent = "app.v2.mod.parent"
    for node in (target, local, foreign, parent, foreign_parent):
        monkeypatch.setitem(NODES, node, "Function")
    calls = [
        (local, target),
        (foreign, target),
        (parent, local),
        (foreign_parent, foreign),
    ]
    monkeypatch.setattr(sys.modules[__name__], "CALLS", calls)
    owner_reads = 0

    def flaky_fetch(
        query: str, params: PropertyParams | None = None
    ) -> list[ResultRow]:
        nonlocal owner_reads
        if query == cq.CYPHER_LIST_PROJECTS:
            owner_reads += 1
            if owner_reads > 1:
                raise RuntimeError("second project list read unavailable")
        if query == cq.CYPHER_GRAPH_CALLERS_OF:
            assert params is not None
            frontier = params[cs.KEY_QNS]
            assert isinstance(frontier, list)
            return [
                {**_row(src), cs.KEY_TO_QN: dst, cs.KEY_LINE: 2}
                for src, dst in calls
                if dst in frontier
            ]
        return graph(query, params)

    registry.ingestor.fetch_all = MagicMock(side_effect=flaky_fetch)
    result = await registry.callers("mod.helper", depth=2, project=project)
    assert isinstance(result, list), result
    assert [r["qualified_name"] for r in result] == [local, parent]
    assert owner_reads == 1


async def test_mcp_shorthand_uses_verified_ownership_in_unknown_suggestions(
    graph: FakeGraph, registry: MCPToolsRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = "app"
    graph.roots[project] = "/repos/app"
    graph.roots["app.v2"] = "/repos/app-v2"
    local = "app.mod.helper"
    foreign = "app.v2.mod.helper"
    for node in (local, foreign):
        monkeypatch.setitem(NODES, node, "Function")
    owner_reads = 0

    def flaky_fetch(
        query: str, params: PropertyParams | None = None
    ) -> list[ResultRow]:
        nonlocal owner_reads
        if query == cq.CYPHER_LIST_PROJECTS:
            owner_reads += 1
            if owner_reads > 1:
                raise RuntimeError("second project list read unavailable")
        return graph(query, params)

    registry.ingestor.fetch_all = MagicMock(side_effect=flaky_fetch)
    result = await registry.callers("wrong.helper", project=project)
    assert isinstance(result, dict)
    assert local in result[cs.DICT_KEY_ERROR]
    assert foreign not in result[cs.DICT_KEY_ERROR]
    assert owner_reads == 1


def test_default_resolver_keeps_legacy_dotted_suffix_tier(
    graph: FakeGraph, registry: MCPToolsRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = f"{P}.mod.Widget.run"
    second = f"{P}.mod.Widget.run@18"
    for node in (first, second):
        monkeypatch.setitem(NODES, node, "Method")
    assert graph_query.resolve_one(graph, P, "Widget.run") == [first]
    assert registry._resolve_signature_target(P, "Widget.run") == (first, None)
    assert graph_query.resolve_one(graph, P, "Widget.run", strict_ownership=True) == [
        first,
        second,
    ]


def test_signature_shorthand_preserves_legacy_tier_on_project_list_failure(
    graph: FakeGraph, registry: MCPToolsRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = "app"
    graph.roots[project] = "/repos/app"
    graph.roots["app.v2"] = "/repos/app-v2"
    local = "app.mod.Widget.run"
    foreign = "app.v2.mod.Widget.run@18"
    for node in (local, foreign):
        monkeypatch.setitem(NODES, node, "Method")

    def flaky_fetch(
        query: str, params: PropertyParams | None = None
    ) -> list[ResultRow]:
        if query == cq.CYPHER_LIST_PROJECTS:
            raise RuntimeError("project list unavailable")
        return graph(query, params)

    registry.ingestor.fetch_all = MagicMock(side_effect=flaky_fetch)
    assert registry._resolve_signature_target(project, "Widget.run") == (local, None)
