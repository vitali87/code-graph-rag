"""Transitive `implementors` / `overrides --depth N` across graph_query, CLI, and MCP (#2624)."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from unittest.mock import MagicMock, patch

from click.testing import CliRunner

from codebase_rag import constants as cs
from codebase_rag import cypher_queries as cq
from codebase_rag import graph_query
from codebase_rag.graph_cli import cli as graph_cli
from codebase_rag.mcp.tools import MCPToolsRegistry
from codebase_rag.tools import tool_descriptions as td
from codebase_rag.types_defs import PropertyDict, ResultRow

P = "proj"
EXTRA = "proj.extra"
OTHER = "other"

GRAPH = f"{P}.classes.graph.Graph"
DIGRAPH = f"{P}.classes.digraph.DiGraph"
MULTIGRAPH = f"{P}.classes.multigraph.MultiGraph"
MULTIDIGRAPH = f"{P}.classes.multidigraph.MultiDiGraph"
MYGRAPH = f"{P}.classes.tests.test_special.MyGraph"
DEEP = f"{P}.algorithms.deep.DeepGraph"
IVALIDATOR = f"{P}.src.FluentValidation.IValidator.IValidator"
ABSTRACT = f"{P}.src.FluentValidation.AbstractValidator.AbstractValidator"
INLINE = f"{P}.src.FluentValidation.InlineValidator.InlineValidator"
PERSON = f"{P}.src.Validators.PersonValidator"
TESTV = f"{P}.src.Tests.TestValidator"
CYC_A = f"{P}.cyc.A"
CYC_B = f"{P}.cyc.B"
SUB = f"{EXTRA}.app.Sub"
LEAF = f"{P}.via_foreign.Leaf"
FAR = f"{OTHER}.app.Far"

INHERITS: list[tuple[str, str, str]] = [
    (DIGRAPH, GRAPH, "INHERITS"),
    (MULTIGRAPH, GRAPH, "INHERITS"),
    (MYGRAPH, GRAPH, "INHERITS"),
    (MULTIDIGRAPH, MULTIGRAPH, "INHERITS"),
    (MULTIDIGRAPH, DIGRAPH, "INHERITS"),
    (DEEP, MULTIDIGRAPH, "INHERITS"),
    (ABSTRACT, IVALIDATOR, "IMPLEMENTS"),
    (INLINE, ABSTRACT, "INHERITS"),
    (PERSON, ABSTRACT, "INHERITS"),
    (TESTV, INLINE, "INHERITS"),
    (CYC_A, CYC_B, "INHERITS"),
    (CYC_B, CYC_A, "INHERITS"),
    (SUB, GRAPH, "INHERITS"),
    (LEAF, SUB, "INHERITS"),
    (FAR, GRAPH, "INHERITS"),
]

OVERRIDES: list[tuple[str, str]] = [
    (f"{DIGRAPH}.add_edge", f"{GRAPH}.add_edge"),
    (f"{MULTIGRAPH}.add_edge", f"{GRAPH}.add_edge"),
    (f"{MULTIDIGRAPH}.add_edge", f"{MULTIGRAPH}.add_edge"),
    (f"{DEEP}.add_edge", f"{MULTIDIGRAPH}.add_edge"),
    (f"{CYC_A}.run", f"{CYC_B}.run"),
    (f"{CYC_B}.run", f"{CYC_A}.run"),
    (f"{SUB}.add_edge", f"{GRAPH}.add_edge"),
    (f"{LEAF}.add_edge", f"{SUB}.add_edge"),
]


def _path(qn: str) -> str:
    return qn.removeprefix(f"{P}.").replace(".", "/") + ".cs"


def _node_row(qn: str, rel: str) -> ResultRow:
    lbl = (
        "Interface"
        if qn == IVALIDATOR
        else ("Method" if qn.rsplit(".", 1)[-1][0].islower() else "Class")
    )
    return {
        cs.KEY_LABEL: lbl,
        cs.KEY_QUALIFIED_NAME: qn,
        cs.KEY_PATH: _path(qn),
        cs.KEY_REL_TYPE: rel,
    }


def _fetch_for(
    inherits: list[tuple[str, str, str]] = INHERITS,
    overrides: list[tuple[str, str]] = OVERRIDES,
    budget: int = 100,
    log: list[tuple[str, PropertyDict]] | None = None,
) -> Callable[[str, PropertyDict | None], list[ResultRow]]:
    calls = 0
    prefix = f"{P}."

    def fetch(query: str, params: PropertyDict | None = None) -> list[ResultRow]:
        nonlocal calls
        calls += 1
        assert calls <= budget
        if query == cq.CYPHER_LIST_PROJECTS:
            return [{cs.KEY_NAME: name} for name in (P, EXTRA, OTHER)]
        p = params or {}
        assert p.get(cs.KEY_PROJECT_PREFIX) == prefix
        if log is not None:
            log.append((query, p))
        out: list[ResultRow] = []
        if query == cq.CYPHER_GRAPH_IMPLEMENTORS:
            out = [
                _node_row(s, r)
                for s, b, r in inherits
                if b == p[cs.KEY_QN] and s.startswith(prefix)
            ]
        elif query == cq.CYPHER_GRAPH_OVERRIDES:
            for a, b in overrides:
                for other, this in ((a, b), (b, a)):
                    if this == p[cs.KEY_QN] and other.startswith(prefix):
                        out.append(_node_row(other, "OVERRIDES"))
        else:
            qns = p[cs.KEY_QNS]
            assert isinstance(qns, list)
            frontier = {str(qn) for qn in qns}
            if query == cq.CYPHER_GRAPH_IMPLEMENTORS_OF:
                edges = [(s, b, r) for s, b, r in inherits]
            elif query == cq.CYPHER_GRAPH_OVERRIDERS_OF:
                edges = [(a, b, "OVERRIDES") for a, b in overrides]
            else:
                assert query == cq.CYPHER_GRAPH_OVERRIDDEN_BY
                edges = [(b, a, "OVERRIDES") for a, b in overrides]
            out = [
                {**_node_row(o, r), cs.KEY_THROUGH: t}
                for o, t, r in edges
                if t in frontier and o.startswith(prefix)
            ]
        return list(reversed(out))

    return fetch


def _walk(rows: Sequence[Mapping[str, object]]) -> list[tuple[object, ...]]:
    return [(r["depth"], r["qualified_name"], r["through"]) for r in rows]


def _json(rows: object) -> str:
    return json.dumps(rows, indent=cs.MCP_JSON_INDENT, sort_keys=True) + "\n"


def _cli(tmp_path: Path, command: str, target: str, *extra: str) -> str:
    ing = MagicMock()
    ing.fetch_all = MagicMock(side_effect=_fetch_for(budget=1000))
    ing.__enter__ = MagicMock(return_value=ing)
    ing.__exit__ = MagicMock(return_value=False)
    with patch("codebase_rag.cli_runtime.connect_memgraph", return_value=ing):
        res = CliRunner().invoke(
            graph_cli,
            [command, target, "--project", P, "--repo-path", str(tmp_path), *extra],
        )
    assert res.exit_code == 0, res.output
    return res.output


def test_transitive_implementors_overrides_directions_and_batched_hops() -> None:
    log: list[tuple[str, PropertyDict]] = []
    rows = graph_query.implementors(_fetch_for(log=log), P, GRAPH, depth=3)
    assert _walk(rows) == [
        (1, DIGRAPH, GRAPH),
        (1, MULTIGRAPH, GRAPH),
        (1, MYGRAPH, GRAPH),
        (2, MULTIDIGRAPH, DIGRAPH),
        (2, MULTIDIGRAPH, MULTIGRAPH),
        (3, DEEP, MULTIDIGRAPH),
    ]
    assert [p[cs.KEY_QNS] for q, p in log if q == cq.CYPHER_GRAPH_IMPLEMENTORS_OF] == [
        [GRAPH],
        [DIGRAPH, MULTIGRAPH, MYGRAPH],
        [MULTIDIGRAPH],
    ]

    val_rows = graph_query.implementors(_fetch_for(), P, IVALIDATOR, depth=3)
    assert _walk(val_rows) == [
        (1, ABSTRACT, IVALIDATOR),
        (2, INLINE, ABSTRACT),
        (2, PERSON, ABSTRACT),
        (3, TESTV, INLINE),
    ]
    assert [r["relationship"] for r in val_rows] == [
        "IMPLEMENTS",
        "INHERITS",
        "INHERITS",
        "INHERITS",
    ]
    assert val_rows[0] == {
        "label": "Class",
        "qualified_name": ABSTRACT,
        "path": _path(ABSTRACT),
        "relationship": "IMPLEMENTS",
        "depth": 1,
        "through": IVALIDATOR,
    }

    stop2 = graph_query.implementors(_fetch_for(), P, GRAPH, depth=2)
    assert DEEP not in {r["qualified_name"] for r in stop2}
    assert max(r["depth"] for r in stop2) == 2

    assert _walk(
        graph_query.overrides(_fetch_for(), P, f"{GRAPH}.add_edge", depth=2)
    ) == [
        (1, f"{DIGRAPH}.add_edge", f"{GRAPH}.add_edge"),
        (1, f"{MULTIGRAPH}.add_edge", f"{GRAPH}.add_edge"),
        (2, f"{MULTIDIGRAPH}.add_edge", f"{MULTIGRAPH}.add_edge"),
    ]
    assert _walk(
        graph_query.overrides(_fetch_for(), P, f"{MULTIGRAPH}.add_edge", depth=5)
    ) == [
        (1, f"{GRAPH}.add_edge", f"{MULTIGRAPH}.add_edge"),
        (1, f"{MULTIDIGRAPH}.add_edge", f"{MULTIGRAPH}.add_edge"),
        (2, f"{DEEP}.add_edge", f"{MULTIDIGRAPH}.add_edge"),
    ]
    assert _walk(
        graph_query.overrides(_fetch_for(), P, f"{DEEP}.add_edge", depth=3)
    ) == [
        (1, f"{MULTIDIGRAPH}.add_edge", f"{DEEP}.add_edge"),
        (2, f"{MULTIGRAPH}.add_edge", f"{MULTIDIGRAPH}.add_edge"),
        (3, f"{GRAPH}.add_edge", f"{MULTIGRAPH}.add_edge"),
    ]


def test_direct_defaults_cycles_dedup_project_isolation_and_order_invariance() -> None:
    fetch = _fetch_for(budget=500)
    assert graph_query.implementors(
        fetch, P, GRAPH, depth=1
    ) == graph_query.implementors(fetch, P, GRAPH)
    assert graph_query.overrides(
        fetch, P, f"{GRAPH}.add_edge", depth=1
    ) == graph_query.overrides(fetch, P, f"{GRAPH}.add_edge")
    for fn, target in (
        (graph_query.implementors, GRAPH),
        (graph_query.implementors, IVALIDATOR),
        (graph_query.overrides, f"{GRAPH}.add_edge"),
        (graph_query.overrides, f"{MULTIDIGRAPH}.add_edge"),
    ):
        first = [
            {k: v for k, v in r.items() if k not in ("depth", "through")}
            for r in fn(fetch, P, target, depth=3)
            if r["depth"] == 1
        ]
        assert first == fn(fetch, P, target)

    # Cycles terminate without listing start.
    assert _walk(
        graph_query.implementors(_fetch_for(budget=20), P, CYC_A, depth=5)
    ) == [(1, CYC_B, CYC_A)]
    assert _walk(
        graph_query.overrides(_fetch_for(budget=20), P, f"{CYC_A}.run", depth=5)
    ) == [
        (1, f"{CYC_B}.run", f"{CYC_A}.run"),
        (1, f"{CYC_B}.run", f"{CYC_A}.run"),
    ]

    # Deeper reach is not listed again.
    dedup = graph_query.implementors(
        _fetch_for(inherits=[*INHERITS, (DEEP, GRAPH, "INHERITS")]), P, GRAPH, depth=5
    )
    assert [r["qualified_name"] for r in dedup].count(DEEP) == 1
    assert (
        1,
        DEEP,
        GRAPH,
    ) in _walk(dedup)

    # Foreign projects never listed or hopped through; unknown target empty; fetch-order invariant.
    for rows in (
        graph_query.implementors(fetch, P, GRAPH, depth=5),
        graph_query.overrides(fetch, P, f"{GRAPH}.add_edge", depth=5),
    ):
        names = {r["qualified_name"] for r in rows}
        assert not {
            qn for qn in names if qn.startswith((f"{EXTRA}.", f"{OTHER}.", LEAF))
        }

    for depth in (1, 3):
        assert graph_query.implementors(fetch, P, f"{P}.nope", depth=depth) == []
        assert graph_query.overrides(fetch, P, f"{P}.nope.go", depth=depth) == []

    assert _json(graph_query.implementors(_fetch_for(), P, GRAPH, depth=5)) == _json(
        graph_query.implementors(
            _fetch_for(inherits=list(reversed(INHERITS))), P, GRAPH, depth=5
        )
    )


def test_cli_implementors_and_overrides_depth_bounds_and_help(tmp_path: Path) -> None:
    assert (2, MULTIDIGRAPH, MULTIGRAPH) in _walk(
        json.loads(_cli(tmp_path, "implementors", GRAPH, "--depth", "2"))
    )
    assert (2, f"{MULTIDIGRAPH}.add_edge", f"{MULTIGRAPH}.add_edge") in _walk(
        json.loads(_cli(tmp_path, "overrides", f"{GRAPH}.add_edge", "--depth", "2"))
    )
    fetch = _fetch_for()
    assert _cli(tmp_path, "implementors", GRAPH) == _json(
        graph_query.implementors(fetch, P, GRAPH)
    )
    assert _cli(tmp_path, "overrides", f"{GRAPH}.add_edge") == _json(
        graph_query.overrides(fetch, P, f"{GRAPH}.add_edge")
    )

    for cmd, note in (
        ("implementors", "Direct subtypes only, unless --depth is above 1."),
        ("overrides", "Direct overrides only, unless --depth is above 1."),
    ):
        for bad in ("0", str(cs.GRAPH_QUERY_MAX_DEPTH + 1)):
            res = CliRunner().invoke(
                graph_cli, [cmd, "x", "--depth", bad, "--repo-path", str(tmp_path)]
            )
            assert res.exit_code == 2
            assert "is not in the range" in res.output
        hlp = CliRunner().invoke(graph_cli, [cmd, "--help"])
        text = " ".join(hlp.output.split())
        assert hlp.exit_code == 0
        assert "--depth" in text
        assert note in text


async def test_mcp_schema_descriptions_depth_parity_clamping_and_unknown_project(
    tmp_path: Path,
) -> None:
    ing = MagicMock()
    ing.fetch_all = MagicMock(side_effect=_fetch_for(budget=1000))
    ing.list_projects.return_value = [P, EXTRA, OTHER]
    with patch("codebase_rag.mcp.tools.load_parsers", return_value=({}, {})):
        reg = MCPToolsRegistry(
            project_root=str(tmp_path), ingestor=ing, cypher_gen=MagicMock()
        )

    callers_depth = reg._tools[cs.MCPToolName.CALLERS].input_schema["properties"][
        cs.MCPParamName.DEPTH
    ]
    for tool in (cs.MCPToolName.IMPLEMENTORS, cs.MCPToolName.OVERRIDES):
        schema = reg._tools[tool].input_schema
        assert schema["properties"][cs.MCPParamName.DEPTH] == callers_depth
        assert cs.MCPParamName.DEPTH not in schema["required"]
        desc = td.MCP_TOOLS[tool]
        assert "only by default" in desc
        assert "`depth`" in desc
        assert "`through`" in desc

    assert _json(await reg.implementors(GRAPH, depth=3, project=P)) == _cli(
        tmp_path, "implementors", GRAPH, "--depth", "3"
    )
    assert _json(await reg.overrides(f"{GRAPH}.add_edge", depth=3, project=P)) == _cli(
        tmp_path, "overrides", f"{GRAPH}.add_edge", "--depth", "3"
    )

    direct_impl = await reg.implementors(GRAPH, project=P)
    assert isinstance(direct_impl, list)
    assert all("depth" not in r and "through" not in r for r in direct_impl)
    assert _json(direct_impl) == _cli(tmp_path, "implementors", GRAPH)
    assert _json(await reg.implementors(GRAPH, P)) == _cli(
        tmp_path, "implementors", GRAPH
    )
    assert _json(await reg.overrides(f"{GRAPH}.add_edge", P)) == _cli(
        tmp_path, "overrides", f"{GRAPH}.add_edge"
    )

    clamped = await reg.implementors(GRAPH, depth=99, project=P)
    assert isinstance(clamped, list)
    assert max(r["depth"] for r in clamped) <= cs.GRAPH_QUERY_MAX_DEPTH

    ing.fetch_all.reset_mock()
    err = await reg.implementors(GRAPH, depth=3, project="typo")
    assert isinstance(err, dict)
    assert "typo" in err["error"]
    ing.fetch_all.assert_not_called()
