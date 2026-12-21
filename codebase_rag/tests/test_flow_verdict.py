"""Three-verdict flow reachability (issue #1050): FOUND returns the path,
NO_FLOW asserts full coverage, UNKNOWN names the coverage gaps so an absent
path is never read as a verified absence."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

import codec.schema_pb2 as pb
from codebase_rag import constants as cs
from codebase_rag.capture import ALL_ENABLED
from codebase_rag.cypher_queries import CYPHER_LIST_PROJECTS
from codebase_rag.flow_verdict import (
    CYPHER_FLOW_COVERAGE_GAPS,
    CYPHER_FLOW_EDGES,
    CYPHER_FLOW_REMOTE_EDGES,
    CYPHER_FLOW_WRITE_EDGES,
    FLOW_VERDICT_FOUND,
    FLOW_VERDICT_NO_FLOW,
    FLOW_VERDICT_UNKNOWN,
    flow_reachability_verdict,
)
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.services.protobuf_service import ProtobufFileIngestor

TOKEN = "resource::ENV::TOKEN"
STDOUT = "resource::STDOUT::<dynamic>"
NET = "resource::NETWORK::http://q:8000/items"
FILE = "resource::FILE::/tmp/out"

NOTIFY_EDGES = [
    ("p.app.notify", "p.app.send"),
    (TOKEN, STDOUT, "p.app.notify"),
    ("p.app.notify", STDOUT),
]
NOTIFY_WRITES = {"p": [("p.app.send", STDOUT), ("p.app.hello", STDOUT)]}


def _query_fn(
    edges: list[tuple[str, ...]],
    gaps: list[str] | dict[str, list[str]],
    remote: list[tuple[str, str]] | None = None,
    other_edges: dict[str, list[tuple[str, ...]]] | None = None,
    calls: list[tuple[str, dict | None]] | None = None,
    projects: list[str] | None = None,
    writes: dict[str, list[tuple[str, str]]] | None = None,
):
    def fetch_all(query: str, params=None):
        if calls is not None:
            calls.append((query, params))
        project = params["project_name"] if params else None
        if query == CYPHER_FLOW_EDGES:
            rows = (
                other_edges[project]
                if other_edges and project in other_edges
                else edges
            )
            return [
                {"source": e[0], "target": e[1], "scope": e[2] if len(e) > 2 else None}
                for e in rows
            ]
        if query == CYPHER_FLOW_WRITE_EDGES:
            return [
                {"source": f, "target": r}
                for f, r in (writes or {}).get(project or "", [])
            ]
        if query == CYPHER_FLOW_COVERAGE_GAPS:
            if isinstance(gaps, dict):
                return [{"path": p} for p in gaps.get(project or "", [])]
            return [{"path": p} for p in gaps] if project == "p" else []
        if query == CYPHER_FLOW_REMOTE_EDGES:
            return [{"source": s, "target": t} for s, t in remote or []]
        if query == CYPHER_LIST_PROJECTS and projects is not None:
            return [{"name": name} for name in projects]
        raise AssertionError(query)

    return fetch_all


def test_local_verdicts_found_no_flow_unknown_and_cycles() -> None:
    found = flow_reachability_verdict(
        _query_fn(
            [("p.a.src", "p.a.mid"), ("p.a.mid", "p.a.sink"), ("p.a.mid", "p.a.x")],
            ["uncovered.php"],
        ),
        "p",
        "p.a.src",
        "p.a.sink",
    )
    assert found.verdict == FLOW_VERDICT_FOUND
    assert found.path == ("p.a.src", "p.a.mid", "p.a.sink")
    assert found.gaps == ()

    no_flow = flow_reachability_verdict(
        _query_fn([("p.a.src", "p.a.other")], []), "p", "p.a.src", "p.a.sink"
    )
    assert no_flow.verdict == FLOW_VERDICT_NO_FLOW
    assert no_flow.path == ()
    assert no_flow.gaps == ()

    unk = flow_reachability_verdict(
        _query_fn([], ["legacy/script.scala", "legacy/tool.rb"]),
        "p",
        "p.a.src",
        "p.a.sink",
    )
    assert unk.verdict == FLOW_VERDICT_UNKNOWN
    assert unk.gaps == ("legacy/script.scala", "legacy/tool.rb")

    # Equal names without an edge are NO_FLOW; real cycle is FOUND; non-matching cycle terminates.
    assert (
        flow_reachability_verdict(
            _query_fn([("p.a", "p.b")], []), "p", "p.ghost", "p.ghost"
        ).verdict
        == FLOW_VERDICT_NO_FLOW
    )
    cyc = flow_reachability_verdict(
        _query_fn([("p.a.src", "p.a.mid"), ("p.a.mid", "p.a.src")], []),
        "p",
        "p.a.src",
        "p.a.src",
    )
    assert cyc.verdict == FLOW_VERDICT_FOUND
    assert cyc.path == (
        "p.a.src",
        "p.a.mid",
        "p.a.src",
    )
    assert (
        flow_reachability_verdict(
            _query_fn([("p.a", "p.b"), ("p.b", "p.a")], []), "p", "p.a", "p.z"
        ).verdict
        == FLOW_VERDICT_NO_FLOW
    )


def test_remote_hops_network_rpc_self_call_and_dotted_projects() -> None:
    # NETWORK hop to another project.
    net = flow_reachability_verdict(
        _query_fn(
            [("p.a.src", NET)],
            [],
            remote=[(NET, "q.api.handler")],
            other_edges={"q": [("q.api.handler", "q.db.sink")]},
        ),
        "p",
        "p.a.src",
        "q.db.sink",
    )
    assert net.verdict == FLOW_VERDICT_FOUND
    assert net.path == ("p.a.src", NET, "q.api.handler", "q.db.sink")
    assert net.remote_hops == ((NET, "q.api.handler"),)

    # RPC direct hop.
    rpc = flow_reachability_verdict(
        _query_fn(
            [("p.a.src", "resource::RPC::Greeter.Hello")],
            [],
            remote=[("resource::RPC::Greeter.Hello", "q.server.greet")],
            other_edges={"q": [("q.server.greet", "q.db.sink")]},
        ),
        "p",
        "p.a.src",
        "q.db.sink",
    )
    assert rpc.verdict == FLOW_VERDICT_FOUND
    assert rpc.remote_hops == (("resource::RPC::Greeter.Hello", "q.server.greet"),)

    # Local path loads no unrelated remote project; self-call is not a remote hop.
    calls: list[tuple[str, dict | None]] = []
    local = flow_reachability_verdict(
        _query_fn(
            [("p.a.src", "p.a.sink")],
            [],
            remote=[("p.other.net", "q.api.handler")],
            other_edges={"q": []},
            calls=calls,
        ),
        "p",
        "p.a.src",
        "p.a.sink",
    )
    assert local.verdict == FLOW_VERDICT_FOUND
    assert local.remote_hops == ()
    assert [p["project_name"] for q, p in calls if q == CYPHER_FLOW_EDGES and p] == [
        "p"
    ]

    self_hop = flow_reachability_verdict(
        _query_fn(
            [("p.a.src", NET), ("p.api.handler", "p.db.sink")],
            [],
            remote=[(NET, "p.api.handler")],
        ),
        "p",
        "p.a.src",
        "p.db.sink",
    )
    assert self_hop.verdict == FLOW_VERDICT_FOUND
    assert self_hop.remote_hops == ()

    # Dotted project ownership (`svc.v2` vs `svc`).
    dotted = flow_reachability_verdict(
        _query_fn(
            [("svc.a.src", "svc.client.net")],
            {},
            remote=[("svc.client.net", "svc.v2.api.handler")],
            other_edges={"svc.v2": [("svc.v2.api.handler", "svc.v2.db.sink")]},
            projects=["svc", "svc.v2"],
        ),
        "svc",
        "svc.a.src",
        "svc.v2.db.sink",
    )
    assert dotted.verdict == FLOW_VERDICT_FOUND
    assert dotted.remote_hops == (("svc.client.net", "svc.v2.api.handler"),)


def test_coverage_gaps_across_entered_projects_only() -> None:
    calls: list[tuple[str, dict | None]] = []
    res_q = flow_reachability_verdict(
        _query_fn(
            [("p.a.src", NET)],
            {"q": ["q/uncovered.php"]},
            remote=[(NET, "q.api.handler"), ("p.never", "r.api.handler")],
            other_edges={"q": [("q.api.handler", "q.other")], "r": []},
            calls=calls,
        ),
        "p",
        "p.a.src",
        "q.db.sink",
    )
    assert res_q.verdict == FLOW_VERDICT_UNKNOWN
    assert res_q.gaps == ("q/uncovered.php",)
    assert [
        p["project_name"] for q, p in calls if q == CYPHER_FLOW_COVERAGE_GAPS and p
    ] == ["p", "q"]
    assert [p["project_name"] for q, p in calls if q == CYPHER_FLOW_EDGES and p] == [
        "p",
        "q",
    ]

    res_p = flow_reachability_verdict(
        _query_fn(
            [("p.a.src", NET)],
            {"q": [], "p": ["p/uncovered.php"]},
            remote=[(NET, "q.api.handler")],
            other_edges={"q": [("q.api.handler", "q.other")]},
        ),
        "p",
        "p.a.src",
        "q.db.sink",
    )
    assert res_p.verdict == FLOW_VERDICT_UNKNOWN
    assert res_p.gaps == ("p/uncovered.php",)


def test_resource_scope_ownership_and_cross_project_isolation() -> None:
    # Dotted sibling project `p.v2` does not leak into `p`.
    for scope, expected in (
        ("p.v2.fn", FLOW_VERDICT_NO_FLOW),
        ("p.fn", FLOW_VERDICT_FOUND),
    ):
        res = flow_reachability_verdict(
            _query_fn([(TOKEN, STDOUT, scope)], [], projects=["p", "p.v2"]),
            "p",
            TOKEN,
            STDOUT,
        )
        assert res.verdict == expected, scope

    # Another project's ENV::TOKEN -> STDOUT is not a flow of `p`'s token.
    other = flow_reachability_verdict(
        _query_fn(
            [(TOKEN, NET, "p.client.send")],
            [],
            remote=[(NET, "q.api.handler")],
            other_edges={"q": [(TOKEN, STDOUT, "q.api.other")]},
            projects=["p", "q"],
        ),
        "p",
        TOKEN,
        STDOUT,
    )
    assert other.verdict == FLOW_VERDICT_UNKNOWN
    assert other.gaps == ("q.api.handler",)

    # Dotted sibling project's writes are not owned by `p`; write does not join resource -> fn.
    assert (
        flow_reachability_verdict(
            _query_fn([], [], writes={"p": [("p.app.quiet", STDOUT)]}),
            "p",
            "resource::ENV::OTHER",
            STDOUT,
        ).verdict
        == FLOW_VERDICT_NO_FLOW
    )
    assert (
        flow_reachability_verdict(
            _query_fn(
                [],
                [],
                projects=["p", "p.v2"],
                writes={"p": [("p.v2.app.send", STDOUT)]},
            ),
            "p",
            "p.v2.app.send",
            STDOUT,
        ).verdict
        == FLOW_VERDICT_NO_FLOW
    )


def test_function_writes_handler_boundaries_and_reached_write_gaps() -> None:
    # A function reaches a sink its own body writes.
    for fn in ("p.app.send", "p.app.hello"):
        res = flow_reachability_verdict(
            _query_fn(NOTIFY_EDGES, [], writes=NOTIFY_WRITES), "p", fn, STDOUT
        )
        assert res.verdict == FLOW_VERDICT_FOUND
        assert res.path == (fn, STDOUT)

    # Handler's own write/flow is not a flow of what was sent to it.
    for src in (TOKEN, "p.client.send"):
        for h_flows, h_writes in (
            ([("q.api.handler", STDOUT)], []),
            ([], [("q.api.handler", STDOUT)]),
        ):
            res = flow_reachability_verdict(
                _query_fn(
                    [(TOKEN, NET, "p.client.send"), ("p.client.send", NET)],
                    [],
                    remote=[(NET, "q.api.handler")],
                    other_edges={"q": h_flows},
                    projects=["p", "q"],
                    writes={"q": h_writes},
                ),
                "p",
                src,
                STDOUT,
            )
            assert res.verdict == FLOW_VERDICT_UNKNOWN
            assert res.gaps == ("q.api.handler",)

    # Reached function writes are not followed blindly; named as gap only when resource goes on.
    q_fg = _query_fn([("p.app.f", "p.app.g")], [], writes={"p": [("p.app.g", STDOUT)]})
    assert flow_reachability_verdict(q_fg, "p", "p.app.f", STDOUT).gaps == ("p.app.g",)
    assert (
        flow_reachability_verdict(q_fg, "p", "p.app.g", STDOUT).verdict
        == FLOW_VERDICT_FOUND
    )

    for written, flows, remote, expected, gaps in (
        (FILE, [(FILE, STDOUT, "p.app.relay")], [], FLOW_VERDICT_UNKNOWN, ("p.app.g",)),
        (NET, [], [(NET, "q.api.handler")], FLOW_VERDICT_UNKNOWN, ("p.app.g",)),
        (FILE, [], [], FLOW_VERDICT_NO_FLOW, ()),
    ):
        res = flow_reachability_verdict(
            _query_fn(
                [("p.app.f", "p.app.g"), *flows],
                [],
                remote=remote,
                projects=["p", "q"],
                writes={"p": [("p.app.g", written)]},
            ),
            "p",
            "p.app.f",
            STDOUT,
        )
        assert res.verdict == expected
        assert res.gaps == gaps

    # Function -> function walks through intermediate writes to remote handler.
    fn_to_fn = flow_reachability_verdict(
        _query_fn(
            [("p.app.build", "p.app.caller"), ("p.app.caller", NET)],
            [],
            remote=[(NET, "q.api.handler")],
            other_edges={"q": [("q.api.handler", "q.db.save")]},
            projects=["p", "q"],
        ),
        "p",
        "p.app.build",
        "q.db.save",
    )
    assert fn_to_fn.verdict == FLOW_VERDICT_FOUND
    assert fn_to_fn.remote_hops == ((NET, "q.api.handler"),)

    # Resource reaches handler and stops; resource -> reading fn is UNKNOWN.
    q_res = _query_fn(
        [(TOKEN, NET, "p.client.send")],
        [],
        remote=[(NET, "q.api.handler")],
        other_edges={"q": [("q.api.handler", "q.db.save")]},
        projects=["p", "q"],
    )
    assert (
        flow_reachability_verdict(q_res, "p", TOKEN, "q.api.handler").verdict
        == FLOW_VERDICT_FOUND
    )
    beyond = flow_reachability_verdict(q_res, "p", TOKEN, "q.db.save")
    assert beyond.verdict == FLOW_VERDICT_UNKNOWN
    assert beyond.gaps == (
        "q.api.handler",
        "q.db.save",
    )
    res_fn = flow_reachability_verdict(
        _query_fn(NOTIFY_EDGES, [], writes=NOTIFY_WRITES), "p", TOKEN, "p.app.notify"
    )
    assert res_fn.verdict == FLOW_VERDICT_UNKNOWN
    assert res_fn.gaps == ("p.app.notify",)


def _module_props(mock_ingestor: MagicMock) -> dict[str, dict]:
    return {
        c.args[1]["qualified_name"]: c.args[1]
        for c in mock_ingestor.ensure_node_batch.call_args_list
        if str(c.args[0]) == "Module"
    }


def test_indexing_records_flow_coverage_opt_in_and_languages(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    (temp_repo / "covered.py").write_text("def f():\n    return 1\n")
    (temp_repo / "lua_covered.lua").write_text("local function f() return 1 end\n")
    (temp_repo / "php_covered.php").write_text("<?php\nfunction f() { return 1; }\n")
    (temp_repo / "dart_covered.dart").write_text("int f() { return 1; }\n")
    (temp_repo / "scala_covered.scala").write_text("object U { def f(): Int = 1 }\n")
    parsers, queries = load_parsers()
    if not {"php", "lua", "dart", "scala"} <= set(parsers):
        pytest.skip("php/lua/dart/scala parser not available")

    # Default capture reports uncovered; ALL_ENABLED marks all supported languages covered.
    default_mock = MagicMock()
    GraphUpdater(
        ingestor=default_mock, repo_path=temp_repo, parsers=parsers, queries=queries
    ).run()
    assert (
        _module_props(default_mock)[f"{temp_repo.name}.covered"]["flow_covered"]
        is False
    )

    GraphUpdater(
        ingestor=mock_ingestor,
        repo_path=temp_repo,
        parsers=parsers,
        queries=queries,
        capture=ALL_ENABLED,
    ).run()
    modules = _module_props(mock_ingestor)
    project = temp_repo.name
    for mod in (
        "covered",
        "lua_covered",
        "php_covered",
        "dart_covered",
        "scala_covered",
    ):
        assert modules[f"{project}.{mod}"]["flow_covered"] is True, mod


def test_protobuf_export_preserves_flow_coverage(tmp_path: Path) -> None:
    ingestor = ProtobufFileIngestor(str(tmp_path))
    ingestor.ensure_node_batch(
        "Module",
        {
            "qualified_name": "p.covered",
            "name": "covered.py",
            "path": "covered.py",
            "flow_covered": True,
        },
    )
    ingestor.flush_all()
    raw = (tmp_path / cs.PROTOBUF_INDEX_FILE).read_bytes()
    index = pb.GraphCodeIndex.FromString(raw)
    modules = [n.module for n in index.nodes if n.WhichOneof("payload") == "module"]
    assert modules
    assert modules[0].flow_covered is True


def test_inline_modules_are_never_spurious_coverage_gaps(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    (temp_repo / "src").mkdir()
    (temp_repo / "Cargo.toml").write_text('[package]\nname = "x"\nversion = "0.1.0"\n')
    (temp_repo / "src" / "lib.rs").write_text(
        "pub mod inner {\n    pub fn f() -> u32 { 1 }\n}\n"
    )
    parsers, queries = load_parsers()
    GraphUpdater(
        ingestor=mock_ingestor,
        repo_path=temp_repo,
        parsers=parsers,
        queries=queries,
        capture=ALL_ENABLED,
    ).run()
    for call in mock_ingestor.ensure_node_batch.call_args_list:
        if str(call.args[0]) != "Module":
            continue
        props = call.args[1]
        if "path" not in props:
            continue
        assert props.get("flow_covered") is True or str(props["path"]).startswith(
            cs.INLINE_MODULE_PATH_PREFIX
        ), props


def test_resource_http_self_call_stays_in_its_own_project() -> None:
    result = flow_reachability_verdict(
        _query_fn(
            [(TOKEN, NET, "p.api.submit")],
            [],
            remote=[(NET, "p.api.handler")],
        ),
        "p",
        TOKEN,
        "p.api.handler",
    )
    assert result.path == (TOKEN, NET, "p.api.handler")
    assert result.remote_hops == ()
