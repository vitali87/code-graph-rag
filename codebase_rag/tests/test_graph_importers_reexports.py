"""`cgr graph importers --through-reexports` / MCP `importers` (issue #2573)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

from click.testing import CliRunner

from codebase_rag import constants as cs
from codebase_rag import cypher_queries as cq
from codebase_rag import graph_query
from codebase_rag.graph_cli import cli as graph_cli
from codebase_rag.mcp.tools import MCPToolsRegistry
from codebase_rag.types_defs import PropertyDict, ResultRow

P = "proj"
EXTRA = "proj.extra"
Edge = tuple[str, str, str, int, int, int, int, str | None, str | None]

EDGES: list[Edge] = [
    (
        f"{P}.shop",
        "shop/__init__.py",
        f"{P}.shop._client",
        2,
        0,
        2,
        27,
        "Client",
        "Client",
    ),
    (f"{P}.shop", "shop/__init__.py", f"{P}.shop._models", 3, 0, 3, 23, None, "*"),
    (
        f"{P}.shop._api",
        "shop/_api.py",
        f"{P}.shop._client",
        1,
        0,
        1,
        27,
        "Client",
        "Client",
    ),
    (f"{P}.app", "app.py", f"{P}.shop", 1, 0, 1, 11, "shop", None),
    (f"{P}.cli", "cli.py", f"{P}.shop", 1, 0, 1, 23, "Client", "Client"),
    (f"{P}.report", "report.py", f"{P}.shop", 1, 0, 1, 25, "Response", "Response"),
    (f"{P}.direct", "direct.py", f"{P}.shop._client", 1, 0, 1, 31, "Client", "Client"),
    (f"{P}.direct", "direct.py", f"{P}.shop", 2, 0, 2, 11, "shop", None),
    (
        f"{P}.uses_api",
        "uses_api.py",
        f"{P}.shop._api",
        1,
        0,
        1,
        29,
        "request",
        "request",
    ),
    (f"{P}.whole_api", "whole_api.py", f"{P}.shop._api", 1, 0, 1, 25, "api", None),
    (
        f"{P}.tests.test_client",
        "tests/test_client.py",
        f"{P}.shop",
        1,
        0,
        1,
        11,
        "shop",
        None,
    ),
    (
        f"{P}.plugins",
        "plugins/__init__.py",
        f"{P}.shop",
        1,
        0,
        1,
        23,
        "Client",
        "Client",
    ),
    (
        f"{P}.plugin_user",
        "plugin_user.py",
        f"{P}.plugins",
        3,
        0,
        3,
        26,
        "Client",
        "Client",
    ),
    (f"{EXTRA}.app", "app.py", f"{P}.shop", 1, 0, 1, 11, "shop", None),
    (
        f"{EXTRA}.pkg",
        "pkg/__init__.py",
        f"{P}.shop._client",
        1,
        0,
        1,
        27,
        "Client",
        "Client",
    ),
    (
        f"{P}.via_foreign",
        "via_foreign.py",
        f"{EXTRA}.pkg",
        1,
        0,
        1,
        30,
        "Client",
        "Client",
    ),
    (f"{P}.src.lib", "src/lib.rs", f"{P}.src.frame", 4, 0, 4, 28, "Frame", "Frame"),
    (
        f"{P}.src.connection",
        "src/connection.rs",
        f"{P}.src.lib",
        1,
        0,
        1,
        17,
        "Frame",
        "Frame",
    ),
    (
        f"{P}.src.cmd",
        "src/cmd.rs",
        f"{P}.src.lib",
        1,
        0,
        1,
        22,
        "Connection",
        "Connection",
    ),
    (
        f"{P}.src.server",
        "src/server.rs",
        f"{P}.src.frame",
        1,
        0,
        1,
        24,
        "Frame",
        "Frame",
    ),
    (f"{P}.src.net", "src/net/mod.rs", f"{P}.src.frame", 1, 0, 1, 24, None, "frame"),
    (f"{P}.src.modimp", "src/modimp.rs", f"{P}.src.net", 3, 0, 3, 22, "Frame", "Frame"),
    (
        f"{P}.src.whole",
        "src/whole.rs",
        f"{P}.src.connection",
        1,
        0,
        1,
        22,
        "connection",
        "connection",
    ),
    (f"{P}.web.index", "web/index.ts", f"{P}.web.frame", 1, 0, 1, 32, "Frame", "Frame"),
    (f"{P}.web.conn", "web/conn.ts", f"{P}.web.index", 1, 0, 1, 32, "Frame", "Frame"),
    (f"{P}.web.wire", "web/wire.ts", f"{P}.web.index", 1, 0, 1, 33, "encode", "encode"),
    (f"{P}.web.ns", "web/ns.ts", f"{P}.web.index", 1, 0, 1, 29, "w", "*"),
]


def _row(edge: Edge) -> ResultRow:
    src, path, _dst, line, col, end_line, end_col, alias, name = edge
    return {
        cs.KEY_QUALIFIED_NAME: src,
        cs.KEY_PATH: path,
        cs.KEY_LINE: line,
        cs.KEY_COL: col,
        cs.KEY_END_LINE: end_line,
        cs.KEY_END_COL: end_col,
        cs.KEY_ALIAS: alias,
        cs.KEY_IMPORTED_NAME: name,
    }


def _fetch_for(edges: list[Edge], budget: int = 100):
    calls = 0

    def fetch(query: str, params: PropertyDict | None = None) -> list[ResultRow]:
        nonlocal calls
        calls += 1
        assert calls <= budget, "the walk did not terminate"
        if query == cq.CYPHER_LIST_PROJECTS:
            return [{cs.KEY_NAME: name} for name in (P, EXTRA)]
        p = params or {}
        assert p.get(cs.KEY_PROJECT_PREFIX) == f"{P}.", "every read is scoped"
        if query == cq.CYPHER_PROJECT_ROOT_PATH:
            return []
        if cs.KEY_QNS in p:
            wanted = set(p[cs.KEY_QNS])
            out = [
                {**_row(e), cs.KEY_TO_QN: e[2]}
                for e in edges
                if e[2] in wanted and e[0].startswith(f"{P}.")
            ]
        else:
            assert query == cq.CYPHER_GRAPH_IMPORTERS
            out = [
                _row(e)
                for e in edges
                if e[2] == p.get(cs.KEY_QN) and e[0].startswith(f"{P}.")
            ]
        return list(reversed(out))

    return fetch


def _hops(
    rows: list[graph_query.ReexportImporterRow],
) -> set[tuple[str, tuple[str, ...]]]:
    return {(r["module"], tuple(h["module"] for h in r["via"])) for r in rows}


def _through(
    target: str, edges: list[Edge] = EDGES
) -> list[graph_query.ReexportImporterRow]:
    return graph_query.importers_through_reexports(_fetch_for(edges), P, target)


def test_reexport_walk_python_rust_ts_ordering_and_determinism() -> None:
    rows = _through(f"{P}.shop._client")
    # Consumer statement + via hop shape.
    app = next(r for r in rows if r["module"] == f"{P}.app")
    assert app == {
        "module": f"{P}.app",
        "path": "app.py",
        "line": 1,
        "col": 0,
        "end_line": 1,
        "end_col": 11,
        "alias": "shop",
        "imported_name": None,
        "via": [
            {
                "module": f"{P}.shop",
                "path": "shop/__init__.py",
                "line": 2,
                "col": 0,
                "end_line": 2,
                "end_col": 27,
                "alias": "Client",
                "imported_name": "Client",
            }
        ],
    }

    hops = _hops(rows)
    assert {
        (f"{P}.cli", (f"{P}.shop",)),
        (f"{P}.tests.test_client", (f"{P}.shop",)),
    } <= hops
    # Multi-hop chain lists consumer-side hop first.
    user = next(r for r in rows if r["module"] == f"{P}.plugin_user")
    assert [(h["path"], h["line"]) for h in user["via"]] == [
        ("plugins/__init__.py", 1),
        ("shop/__init__.py", 2),
    ]
    # Star re-export forwards unlisted names.
    assert (f"{P}.report", (f"{P}.shop",)) in _hops(_through(f"{P}.shop._models"))
    # Direct-first ordering, fetch-order independence, and direct query unchanged.
    assert [(len(r["via"]), r["module"]) for r in rows] == sorted(
        (len(r["via"]), r["module"]) for r in rows
    )
    assert [r["module"] for r in rows if not r["via"]] == [
        f"{P}.direct",
        f"{P}.shop",
        f"{P}.shop._api",
    ]
    assert json.dumps(rows) == json.dumps(
        _through(f"{P}.shop._client", list(reversed(EDGES)))
    )

    direct = graph_query.importers(_fetch_for(EDGES), P, f"{P}.shop._client")
    assert [r["module"] for r in direct] == [
        f"{P}.direct",
        f"{P}.shop",
        f"{P}.shop._api",
    ]
    assert graph_query.importers(_fetch_for(EDGES), P, f"{P}.nope") == []
    assert _through(f"{P}.nope") == []

    # Rust pub use + glob and TS barrel + namespace.
    assert _hops(_through(f"{P}.src.frame")) == {
        (f"{P}.src.lib", ()),
        (f"{P}.src.server", ()),
        (f"{P}.src.net", ()),
        (f"{P}.src.connection", (f"{P}.src.lib",)),
        (f"{P}.src.modimp", (f"{P}.src.net",)),
    }
    assert _hops(_through(f"{P}.web.frame")) == {
        (f"{P}.web.index", ()),
        (f"{P}.web.conn", (f"{P}.web.index",)),
        (f"{P}.web.ns", (f"{P}.web.index",)),
    }


def test_reexport_exclusions_scoping_dedup_and_ts_vs_whole_module() -> None:
    py_rows = _through(f"{P}.shop._client")
    py_mods = {m for m, _ in _hops(py_rows)}
    # Unrelated facade names, plain non-facade users, and foreign-project nodes are excluded.
    assert {
        f"{P}.report",
        f"{P}.uses_api",
        f"{P}.whole_api",
        f"{EXTRA}.app",
        f"{EXTRA}.pkg",
        f"{P}.via_foreign",
    }.isdisjoint(py_mods)
    assert f"{P}.src.cmd" not in {m for m, _ in _hops(_through(f"{P}.src.frame"))}
    assert f"{P}.src.whole" not in {m for m, _ in _hops(_through(f"{P}.src.frame"))}
    assert f"{P}.web.wire" not in {m for m, _ in _hops(_through(f"{P}.web.frame"))}
    # Direct importer also importing facade is listed once at direct depth.
    direct_rows = [r for r in py_rows if r["module"] == f"{P}.direct"]
    assert len(direct_rows) == 1
    assert (
        direct_rows[0]["line"],
        direct_rows[0]["via"],
    ) == (1, [])

    # TS named import sharing barrel name is NOT whole barrel.
    barrel: list[Edge] = [
        (
            f"{P}.web.index",
            "web/index.ts",
            f"{P}.web.frame",
            1,
            0,
            1,
            32,
            "Frame",
            "Frame",
        ),
        (
            f"{P}.web.conn",
            "web/conn.ts",
            f"{P}.web.index",
            1,
            0,
            1,
            32,
            "Frame",
            "Frame",
        ),
        (
            f"{P}.web.named",
            "web/named.ts",
            f"{P}.web.index",
            1,
            0,
            1,
            32,
            "index",
            "index",
        ),
    ]
    assert _hops(
        graph_query.importers_through_reexports(
            _fetch_for(barrel, budget=10), P, f"{P}.web.frame"
        )
    ) == {
        (f"{P}.web.index", ()),
        (f"{P}.web.conn", (f"{P}.web.index",)),
    }

    # Rust `use crate::net;` and Python `from shop import plugins` whole-module imports still reach.
    own_name: list[Edge] = [
        (
            f"{P}.src.net",
            "src/net/mod.rs",
            f"{P}.src.frame",
            1,
            0,
            1,
            24,
            None,
            "frame",
        ),
        (f"{P}.src.user", "src/user.rs", f"{P}.src.net", 1, 0, 1, 13, "net", "net"),
        (
            f"{P}.shop.plugins",
            "shop/plugins/__init__.py",
            f"{P}.shop._client",
            1,
            0,
            1,
            27,
            "Client",
            "Client",
        ),
        (
            f"{P}.consumer",
            "consumer.py",
            f"{P}.shop.plugins",
            1,
            0,
            1,
            25,
            "plugins",
            "plugins",
        ),
    ]
    assert (f"{P}.src.user", (f"{P}.src.net",)) in _hops(
        graph_query.importers_through_reexports(
            _fetch_for(own_name, budget=10), P, f"{P}.src.frame"
        )
    )
    assert (f"{P}.consumer", (f"{P}.shop.plugins",)) in _hops(
        graph_query.importers_through_reexports(
            _fetch_for(own_name, budget=10), P, f"{P}.shop._client"
        )
    )


def test_reexport_cycles_and_late_name_propagation() -> None:
    cycle: list[Edge] = [
        (f"{P}.pkg", "pkg/__init__.py", f"{P}.pkg._core", 1, 0, 1, 25, "Core", "Core"),
        (
            f"{P}.pkg",
            "pkg/__init__.py",
            f"{P}.pkg._compat",
            2,
            0,
            2,
            27,
            "Core",
            "Core",
        ),
        (f"{P}.pkg._compat", "pkg/_compat.py", f"{P}.pkg", 1, 0, 1, 20, "Core", "Core"),
        (f"{P}.pkg._core", "pkg/_core.py", f"{P}.pkg", 5, 0, 5, 22, "helper", "helper"),
        (f"{P}.user", "user.py", f"{P}.pkg", 1, 0, 1, 20, "Core", "Core"),
    ]
    rows_c = graph_query.importers_through_reexports(
        _fetch_for(cycle, budget=10), P, f"{P}.pkg._core"
    )
    assert len(rows_c) == 3
    assert _hops(rows_c) == {
        (f"{P}.pkg", ()),
        (f"{P}.pkg._compat", (f"{P}.pkg",)),
        (f"{P}.user", (f"{P}.pkg",)),
    }

    late: list[Edge] = [
        (f"{P}.mid", "mid.py", f"{P}.core", 1, 0, 1, 22, "Short", "Short"),
        (f"{P}.pkg", "pkg/__init__.py", f"{P}.core", 1, 0, 1, 21, "Long", "Long"),
        (f"{P}.mid", "mid.py", f"{P}.pkg", 2, 0, 2, 20, "Long", "Long"),
        (f"{P}.consumer", "consumer.py", f"{P}.mid", 1, 0, 1, 20, "Long", "Long"),
    ]
    rows_l = graph_query.importers_through_reexports(
        _fetch_for(late, budget=10), P, f"{P}.core"
    )
    assert len(rows_l) == 3
    assert _hops(rows_l) == {
        (f"{P}.mid", ()),
        (f"{P}.pkg", ()),
        (f"{P}.consumer", (f"{P}.mid", f"{P}.pkg")),
    }


async def test_cli_and_mcp_importers_through_reexports_parity(tmp_path: Path) -> None:
    def _mock_connect() -> MagicMock:
        ing = MagicMock()
        ing.fetch_all = MagicMock(side_effect=_fetch_for(EDGES))
        ing.__enter__ = MagicMock(return_value=ing)
        ing.__exit__ = MagicMock(return_value=False)
        return ing

    def _cli(*extra: str) -> str:
        args = [
            "importers",
            f"{P}.shop._client",
            "--project",
            P,
            "--repo-path",
            str(tmp_path),
            *extra,
        ]
        with patch(
            "codebase_rag.cli_runtime.connect_memgraph", return_value=_mock_connect()
        ):
            res = CliRunner().invoke(graph_cli, args)
        assert res.exit_code == 0, res.output
        return res.output

    def _fmt(rows: object) -> str:
        return json.dumps(rows, indent=cs.MCP_JSON_INDENT, sort_keys=True) + "\n"

    cli_help = " ".join(
        CliRunner().invoke(graph_cli, ["importers", "--help"]).output.split()
    )
    assert "--through-reexports" in cli_help
    assert "Direct importers only, unless --through-reexports." in cli_help

    cli_direct = _cli()
    cli_through = _cli("--through-reexports")
    assert cli_direct == _fmt(
        graph_query.importers(_fetch_for(EDGES), P, f"{P}.shop._client")
    )
    assert {(r["module"], len(r["via"])) for r in json.loads(cli_through)} >= {
        (f"{P}.app", 1),
        (f"{P}.cli", 1),
        (f"{P}.plugin_user", 2),
    }

    ingestor = MagicMock()
    ingestor.fetch_all = MagicMock(side_effect=_fetch_for(EDGES, budget=1000))
    ingestor.list_projects.return_value = [P, EXTRA]
    with patch("codebase_rag.mcp.tools.load_parsers", return_value=({}, {})):
        reg = MCPToolsRegistry(
            project_root=str(tmp_path), ingestor=ingestor, cypher_gen=MagicMock()
        )

    schema = reg._tools[cs.MCPToolName.IMPORTERS].input_schema
    assert (
        schema["properties"][cs.MCPParamName.THROUGH_REEXPORTS]["type"]
        == cs.MCPSchemaType.BOOLEAN
    )
    assert cs.MCPParamName.THROUGH_REEXPORTS not in schema["required"]

    assert (
        _fmt(
            await reg.importers(f"{P}.shop._client", through_reexports=True, project=P)
        )
        == cli_through
    )
    default_rows = await reg.importers(f"{P}.shop._client", project=P)
    pos_rows = await reg.importers(f"{P}.shop._client", P)
    assert _fmt(default_rows) == cli_direct
    assert _fmt(pos_rows) == cli_direct
    assert all("via" not in r for r in default_rows)
    assert all("via" not in r for r in pos_rows)
