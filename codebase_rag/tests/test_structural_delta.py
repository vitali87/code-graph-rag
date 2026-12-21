# Structural delta after a write (issue #1525): the touched files' subgraph
# is read before and after the scoped re-ingest and the difference reported
# as dangling callers, signature changes with per-site arity verdicts, new
# duplicates, new import cycles and the tests reaching the changed symbols.
# The graph is the in-memory stateful ingestor the reingest tests use, which
# answers the delta's fixed queries from its node and edge tables.

from __future__ import annotations

from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.structural_delta import (
    StructuralDelta,
    has_findings,
    observe,
)
from evals.cgr_graph import _StatefulIngestor

PROJECT = "delta_fixture"

BIG_BODY = (
    "    total = 0\n"
    "    for item in items:\n"
    "        if item is None:\n"
    "            continue\n"
    "        if isinstance(item, str):\n"
    "            total += len(item)\n"
    "        elif item > 10:\n"
    "            total += item * 2\n"
    "        else:\n"
    "            total += item\n"
    "    return total\n"
)

FIXTURE: dict[str, str] = {
    "pkg/__init__.py": "",
    "pkg/util.py": (
        "def helper(a):\n    return a + 1\n\n\ndef tally(items):\n" + BIG_BODY
    ),
    "pkg/app.py": "from pkg.util import helper\n\n\ndef run():\n    return helper(1)\n",
    "main.py": "from pkg.app import run\n\n\ndef main():\n    run()\n",
    "tests/__init__.py": "",
    "tests/test_app.py": (
        "from pkg.app import run\n\n\ndef test_run():\n    assert run() == 2\n"
    ),
}


def _write(root: Path, rel: str, text: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def _updater(store: _StatefulIngestor, root: Path) -> GraphUpdater:
    parsers, queries = load_parsers()
    return GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name=PROJECT,
    )


@pytest.fixture
def indexed(temp_repo: Path) -> tuple[Path, _StatefulIngestor, GraphUpdater]:
    root = temp_repo / PROJECT
    root.mkdir()
    for rel, text in FIXTURE.items():
        _write(root, rel, text)
    store = _StatefulIngestor()
    updater = _updater(store, root)
    updater.run(force=True)
    return root, store, updater


def _observe(
    root: Path,
    store: _StatefulIngestor,
    updater: GraphUpdater,
    changed: list[str],
    deleted: list[str] | None = None,
    declared_renames: frozenset[tuple[str, str]] = frozenset(),
) -> StructuralDelta:
    return observe(
        store.fetch_all,
        PROJECT,
        [*changed, *(deleted or [])],
        lambda: updater.reingest(changed, deleted=deleted or []),
        repo_root=root,
        declared_renames=declared_renames,
    )


def _qn(rel: str) -> str:
    return f"{PROJECT}.{rel}"


# --- acceptance ---------------------------------------------------------------


def test_rename_without_updating_callers_reports_dangling_callers(
    indexed: tuple[Path, _StatefulIngestor, GraphUpdater],
) -> None:
    root, store, updater = indexed
    _write(
        root,
        "pkg/util.py",
        FIXTURE["pkg/util.py"].replace("def helper(a):", "def assist(a):"),
    )
    delta = _observe(root, store, updater, ["pkg/util.py"])

    assert delta["symbols"]["renamed"] == [
        {
            "old": _qn("pkg.util.helper"),
            "new": _qn("pkg.util.assist"),
            "path": "pkg/util.py",
        }
    ]
    assert delta["symbols"]["added"] == []
    assert delta["symbols"]["removed"] == []
    assert delta["dangling_callers"] == [
        {
            "caller": _qn("pkg.app.run"),
            "path": "pkg/app.py",
            "line": 5,
            "col": 11,
            "target": _qn("pkg.util.helper"),
            "renamed_to": _qn("pkg.util.assist"),
        }
    ]
    assert has_findings(delta)


def test_updated_caller_is_not_dangling(
    indexed: tuple[Path, _StatefulIngestor, GraphUpdater],
) -> None:
    root, store, updater = indexed
    _write(
        root,
        "pkg/util.py",
        FIXTURE["pkg/util.py"].replace("def helper(a):", "def assist(a):"),
    )
    _write(root, "pkg/app.py", FIXTURE["pkg/app.py"].replace("helper", "assist"))
    delta = _observe(root, store, updater, ["pkg/util.py", "pkg/app.py"])

    assert delta["dangling_callers"] == []
    assert delta["symbols"]["renamed"][0]["new"] == _qn("pkg.util.assist")


def test_two_arg_call_to_one_arg_function_is_an_arity_finding(
    indexed: tuple[Path, _StatefulIngestor, GraphUpdater],
) -> None:
    root, store, updater = indexed
    _write(
        root, "pkg/app.py", FIXTURE["pkg/app.py"].replace("helper(1)", "helper(1, 2)")
    )
    delta = _observe(root, store, updater, ["pkg/app.py"])

    assert delta["arity_findings"] == [
        {
            "caller": _qn("pkg.app.run"),
            "path": "pkg/app.py",
            "line": 5,
            "col": 11,
            "arg_count": 2,
            "kwarg_names": [],
            "declared_count": 1,
            "verdict": cs.DELTA_ARITY_TOO_MANY,
            # The callee judged and how its edge was bound (issue #2639).
            "callee": _qn("pkg.util.helper"),
            "resolution": cs.EdgeResolution.EXACT.value,
        }
    ]
    assert delta["signature_changes"] == []
    assert has_findings(delta)


def test_signature_change_lists_every_site_with_a_verdict(
    indexed: tuple[Path, _StatefulIngestor, GraphUpdater],
) -> None:
    root, store, updater = indexed
    _write(
        root,
        "pkg/util.py",
        FIXTURE["pkg/util.py"].replace("def helper(a):", "def helper(a, b):"),
    )
    delta = _observe(root, store, updater, ["pkg/util.py"])

    assert delta["symbols"]["changed"] == [_qn("pkg.util.helper")]
    (change,) = delta["signature_changes"]
    assert change["before"] == ["a"]
    assert change["after"] == ["a", "b"]
    (site,) = change["sites"]
    assert site["path"] == "pkg/app.py"
    assert site["line"] == 5
    # `b` has no default, so `helper(1)` is certainly short (issue #2845);
    # it read `possibly_missing` while the header was not read back.
    assert site["verdict"] == cs.DELTA_ARITY_TOO_FEW
    assert site["declared_count"] == 2


def _link_remote_callers(store: _StatefulIngestor) -> None:
    """A handler in this project exposes an endpoint and an RPC resource;
    another project's client reaches the endpoint through a NETWORK resource
    and the RPC directly. Edges added the way the extractors emit them."""
    resource = cs.NodeLabel.RESOURCE.value
    function = cs.NodeLabel.FUNCTION.value
    qn = cs.KEY_QUALIFIED_NAME
    store.ensure_node_batch(
        resource,
        {qn: "svc.ep", cs.KEY_NAME: "GET /helper", cs.KEY_KIND: "ENDPOINT"},
    )
    store.ensure_node_batch(
        resource, {qn: "svc.rpc", cs.KEY_NAME: "Greeter", cs.KEY_KIND: "RPC"}
    )
    store.ensure_node_batch(
        resource,
        {qn: "client.net", cs.KEY_NAME: "http://svc/helper", cs.KEY_KIND: "NETWORK"},
    )
    store.ensure_node_batch(
        function, {qn: "client.app.call", cs.KEY_PATH: "app.py", cs.KEY_NAME: "call"}
    )
    store.ensure_node_batch(
        function, {qn: "client.rpc.hello", cs.KEY_PATH: "rpc.py", cs.KEY_NAME: "hello"}
    )
    # A caller inside the handler's own project, over HTTP and over RPC: a
    # local site, not a remote caller (bot review on PR #1978).
    store.ensure_node_batch(
        function,
        {
            qn: _qn("pkg.local.self_call"),
            cs.KEY_PATH: "pkg/local.py",
            cs.KEY_NAME: "self_call",
        },
    )
    helper = (function, qn, _qn("pkg.util.helper"))
    rel = cs.RelationshipType
    store.ensure_relationship_batch(helper, rel.EXPOSES.value, (resource, qn, "svc.ep"))
    store.ensure_relationship_batch(
        helper, rel.EXPOSES.value, (resource, qn, "svc.rpc")
    )
    store.ensure_relationship_batch(
        (resource, qn, "client.net"), rel.RESOLVES_TO.value, (resource, qn, "svc.ep")
    )
    # Reads and writes one URL: one remote caller, not two.
    for access in (rel.READS_FROM.value, rel.WRITES_TO.value):
        store.ensure_relationship_batch(
            (function, qn, "client.app.call"), access, (resource, qn, "client.net")
        )
    store.ensure_relationship_batch(
        (function, qn, "client.rpc.hello"),
        rel.WRITES_TO.value,
        (resource, qn, "svc.rpc"),
    )
    for target in ("client.net", "svc.rpc"):
        store.ensure_relationship_batch(
            (function, qn, _qn("pkg.local.self_call")),
            rel.READS_FROM.value,
            (resource, qn, target),
        )


def test_signature_change_lists_the_remote_callers_of_its_endpoint(
    indexed: tuple[Path, _StatefulIngestor, GraphUpdater],
) -> None:
    """A changed handler's remote call sites, through the NETWORK resource
    that resolves to its endpoint and directly for its RPC resource, in any
    project (issue #1603). No CALLS edge lists them, so `sites` alone says
    the change is contained when it is not. A client that both reads and
    writes the URL is one caller (local review P2); a caller in the
    handler's own project is not listed (bot review on PR #1978)."""
    root, store, updater = indexed
    _write(
        root,
        "pkg/util.py",
        FIXTURE["pkg/util.py"].replace("def helper(a):", "def helper(a, b):"),
    )

    _link_remote_callers(store)

    def apply() -> None:
        # Re-ingesting the file rebuilds the handler, and the route
        # extractor would re-emit its EXPOSES edges with it; the fixture
        # has no route decorator, so the edges are laid after the rebuild.
        updater.reingest(["pkg/util.py"], deleted=[])
        _link_remote_callers(store)

    delta = observe(store.fetch_all, PROJECT, ["pkg/util.py"], apply, repo_root=root)

    (change,) = delta["signature_changes"]
    assert [s["path"] for s in change["sites"]] == ["pkg/app.py"]
    assert change["remote_callers"] == [
        {
            "qualified_name": "client.app.call",
            "label": cs.NodeLabel.FUNCTION.value,
            "path": "app.py",
            "url": "http://svc/helper",
            "endpoint": "GET /helper",
        },
        {
            "qualified_name": "client.rpc.hello",
            "label": cs.NodeLabel.FUNCTION.value,
            "path": "rpc.py",
            "url": "Greeter",
            "endpoint": "Greeter",
        },
    ]


def test_variadic_callee_is_never_too_many(
    indexed: tuple[Path, _StatefulIngestor, GraphUpdater],
) -> None:
    root, store, updater = indexed
    _write(
        root,
        "pkg/util.py",
        FIXTURE["pkg/util.py"].replace("def helper(a):", "def helper(a, *rest):"),
    )
    _write(
        root,
        "pkg/app.py",
        FIXTURE["pkg/app.py"].replace("helper(1)", "helper(1, 2, 3)"),
    )
    delta = _observe(root, store, updater, ["pkg/util.py", "pkg/app.py"])

    assert delta["arity_findings"] == []
    assert not has_findings(delta)


def test_extra_positional_to_a_keyword_only_callee_is_too_many(
    indexed: tuple[Path, _StatefulIngestor, GraphUpdater],
) -> None:
    root, store, updater = indexed
    _write(
        root,
        "pkg/util.py",
        FIXTURE["pkg/util.py"].replace("def helper(a):", "def helper(a, *, b=1):"),
    )
    _write(
        root,
        "pkg/app.py",
        FIXTURE["pkg/app.py"].replace("helper(1)", "helper(1, 2, b=3)"),
    )
    delta = _observe(root, store, updater, ["pkg/util.py", "pkg/app.py"])
    # A bare `*` accepts no extra positionals: this call raises TypeError.
    assert [f["verdict"] for f in delta["arity_findings"]] == [cs.DELTA_ARITY_TOO_MANY]


def test_pasting_a_helper_under_a_new_name_is_a_new_duplicate(
    indexed: tuple[Path, _StatefulIngestor, GraphUpdater],
) -> None:
    root, store, updater = indexed
    _write(root, "pkg/extra.py", "def summarise(items):\n" + BIG_BODY)
    delta = _observe(root, store, updater, ["pkg/extra.py"])

    assert delta["symbols"]["added"] == [_qn("pkg.extra.summarise")]
    (duplicate,) = delta["new_duplicates"]
    assert duplicate["qualified_name"] == _qn("pkg.extra.summarise")
    assert duplicate["kind"] == cs.KIND_EXACT
    assert duplicate["similarity"] == 1.0
    assert duplicate["original"] == {
        "qualified_name": _qn("pkg.util.tally"),
        "path": "pkg/util.py",
        "start_line": 5,
    }


def test_new_import_cycle_is_reported_once(
    indexed: tuple[Path, _StatefulIngestor, GraphUpdater],
) -> None:
    root, store, updater = indexed
    _write(
        root,
        "pkg/util.py",
        "from pkg.app import run\n\n\n" + FIXTURE["pkg/util.py"],
    )
    delta = _observe(root, store, updater, ["pkg/util.py"])
    assert delta["new_import_cycles"] == [[_qn("pkg.app"), _qn("pkg.util")]]

    # The cycle already exists now: a further neutral edit must not
    # report it again.
    _write(root, "pkg/util.py", (root / "pkg/util.py").read_text() + "# note\n")
    again = _observe(root, store, updater, ["pkg/util.py"])
    assert again["new_import_cycles"] == []
    assert not has_findings(again)


def test_tests_reaching_the_changed_symbols(
    indexed: tuple[Path, _StatefulIngestor, GraphUpdater],
) -> None:
    root, store, updater = indexed
    _write(root, "pkg/util.py", FIXTURE["pkg/util.py"].replace("a + 1", "a + 2"))
    delta = _observe(root, store, updater, ["pkg/util.py"])

    # A literal change moves neither the skeleton nor the signature, so
    # `changed` is empty; the edited file's symbols still decide the tests.
    assert delta["symbols"]["changed"] == []
    assert delta["tests_reaching"] == [
        {
            "qualified_name": _qn("tests.test_app.test_run"),
            "path": "tests/test_app.py",
            "depth": 2,
            "through": _qn("pkg.app.run"),
        }
    ]


def test_deleting_a_file_removes_its_symbols_and_dangles_callers(
    indexed: tuple[Path, _StatefulIngestor, GraphUpdater],
) -> None:
    root, store, updater = indexed
    (root / "pkg/util.py").unlink()
    delta = _observe(root, store, updater, [], deleted=["pkg/util.py"])

    assert delta["removed_files"] == ["pkg/util.py"]
    assert _qn("pkg.util.helper") in delta["symbols"]["removed"]
    assert [d["caller"] for d in delta["dangling_callers"]] == [_qn("pkg.app.run")]
    assert delta["dangling_callers"][0]["renamed_to"] is None


def test_neutral_edit_reports_nothing(
    indexed: tuple[Path, _StatefulIngestor, GraphUpdater],
) -> None:
    root, store, updater = indexed
    _write(root, "pkg/app.py", FIXTURE["pkg/app.py"] + "# trailing comment\n")
    delta = _observe(root, store, updater, ["pkg/app.py"])

    assert delta["symbols"] == {
        "added": [],
        "removed": [],
        "renamed": [],
        "changed": [],
    }
    assert not has_findings(delta)
    assert delta["reparsed"] == ["pkg/app.py"]
    assert delta["paths"] == ["pkg/app.py"]


# --- units --------------------------------------------------------------------


# --- MCP write tools and cgr check ------------------------------------------


@pytest.fixture
def registry(
    indexed: tuple[Path, _StatefulIngestor, GraphUpdater],
) -> tuple[Path, _StatefulIngestor, object]:
    from unittest.mock import MagicMock

    from codebase_rag.mcp.tools import MCPToolsRegistry

    root, store, updater = indexed
    ingestor = MagicMock()
    ingestor.fetch_all = store.fetch_all
    ingestor.list_projects.return_value = [PROJECT]
    registry = MCPToolsRegistry(
        project_root=str(root), ingestor=ingestor, cypher_gen=MagicMock()
    )
    registry._live_updater = updater
    return root, store, registry


async def test_write_file_appends_the_structural_delta(
    registry: tuple[Path, _StatefulIngestor, object],
) -> None:
    import json

    root, _store, reg = registry
    result = await reg.write_file(  # type: ignore[attr-defined]
        "pkg/app.py", FIXTURE["pkg/app.py"].replace("helper(1)", "helper(1, 2)")
    )
    head, _sep, payload = result.partition(cs.MCP_DELTA_HEADER + "\n")
    assert head.startswith(cs.MCP_WRITE_SUCCESS.format(path="pkg/app.py"))
    delta = json.loads(payload)
    assert delta["arity_findings"][0]["verdict"] == cs.DELTA_ARITY_TOO_MANY
    assert delta["reparsed"] == ["pkg/app.py"]


async def test_surgical_replace_appends_the_structural_delta(
    registry: tuple[Path, _StatefulIngestor, object],
) -> None:
    import json

    _root, _store, reg = registry
    result = await reg.surgical_replace_code(  # type: ignore[attr-defined]
        "pkg/util.py", "def helper(a):", "def assist(a):"
    )
    _head, _sep, payload = result.partition(cs.MCP_DELTA_HEADER + "\n")
    delta = json.loads(payload)
    assert delta["dangling_callers"][0]["caller"] == _qn("pkg.app.run")


@pytest.mark.parametrize(
    ("error", "invalidated"),
    [(RuntimeError("memgraph went away"), True), (ValueError("bad path"), False)],
)
def test_a_failed_write_reingest_invalidates_the_live_graph(
    temp_repo: Path, error: Exception, invalidated: bool
) -> None:
    from unittest.mock import MagicMock

    from codebase_rag.mcp.tools import MCPToolsRegistry

    registry = MCPToolsRegistry(
        project_root=str(temp_repo), ingestor=MagicMock(), cypher_gen=MagicMock()
    )
    updater = MagicMock()
    updater.project_name = "proj"
    updater.reingest.side_effect = error
    registry._live_updater = updater
    registry._graph_incomplete = False
    note = registry._delta_after_write(["pkg/app.py"])
    assert "memgraph" in note or "bad path" in note
    # A failure after the re-ingest began may have left a partial graph, so
    # the updater is dropped and the graph marked incomplete; a validation
    # error raised before any change leaves both as they were.
    assert (registry._live_updater is None) is invalidated
    assert registry._graph_incomplete is invalidated


def test_check_reports_the_delta_since_a_git_ref(
    indexed: tuple[Path, _StatefulIngestor, GraphUpdater],
) -> None:
    import subprocess

    from codebase_rag.parser_loader import load_parsers
    from codebase_rag.structural_check import changed_since, run_check

    root, store, _updater = indexed
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "add", "-A"], cwd=root, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@t",
            "commit",
            "-q",
            "-m",
            "base",
        ],
        cwd=root,
        check=True,
    )
    _write(
        root,
        "pkg/util.py",
        FIXTURE["pkg/util.py"].replace("def helper(a):", "def assist(a):"),
    )
    (root / "main.py").unlink()
    _write(root, "pkg/new.py", "def fresh():\n    return 1\n")

    assert changed_since(root, "HEAD") == (["pkg/new.py", "pkg/util.py"], ["main.py"])
    parsers, queries = load_parsers()
    delta = run_check(root, "HEAD", PROJECT, store, parsers, queries)
    assert delta["dangling_callers"][0]["target"] == _qn("pkg.util.helper")
    assert _qn("main.main") in delta["symbols"]["removed"]
    assert delta["symbols"]["added"] == [_qn("pkg.new.fresh")]


def test_check_rejects_a_dash_prefixed_base(temp_repo: Path) -> None:
    from codebase_rag.structural_check import CheckError, changed_since

    root = temp_repo / PROJECT
    for rel, text in FIXTURE.items():
        _write(root, rel, text)
    import subprocess

    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "add", "-A"], cwd=root, check=True)
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "b"],
        cwd=root,
        check=True,
    )
    _write(root, "pkg/util.py", FIXTURE["pkg/util.py"] + "\n")
    # `--cached` would be read by git as its own option and compare the
    # index, hiding the working-tree edit.
    with pytest.raises(CheckError):
        changed_since(root, "--cached")
    assert changed_since(root, "HEAD") == (["pkg/util.py"], [])


def test_moved_definition_is_paired_across_files(
    indexed: tuple[Path, _StatefulIngestor, GraphUpdater],
) -> None:
    root, store, updater = indexed
    # `tally` leaves util.py for core.py unchanged: a move, reported as a
    # rename across files rather than a removal plus an addition.
    _write(root, "pkg/util.py", "def helper(a):\n    return a + 1\n")
    _write(root, "pkg/core.py", "def tally(items):\n" + BIG_BODY)
    delta = _observe(root, store, updater, ["pkg/util.py", "pkg/core.py"])
    assert delta["symbols"]["renamed"] == [
        {
            "old": _qn("pkg.util.tally"),
            "new": _qn("pkg.core.tally"),
            "path": "pkg/util.py",
        }
    ]
    assert delta["symbols"]["added"] == []
    assert delta["symbols"]["removed"] == []
    assert delta["new_duplicates"] == []


def test_check_refuses_a_named_projects_stamp_for_the_default_project(
    temp_repo: Path,
) -> None:
    """A project named after its own directory is not the default project.

    `cgr index --project myrepo` in a tree called `myrepo` writes a stamp
    whose owner string is identical to the one an unnamed run would write,
    so the name alone cannot say which it was. The stamp records it, and
    the default (digest-derived) project must not inherit that scope.
    """
    from codebase_rag.structural_check import CheckError, indexed_scope
    from codebase_rag.utils.path_utils import derive_project_name

    root = temp_repo / PROJECT
    for rel, text in FIXTURE.items():
        _write(root, rel, text)
    parsers, queries = __import__(
        "codebase_rag.parser_loader", fromlist=["load_parsers"]
    ).load_parsers()
    # Named explicitly, and the name happens to equal the directory name.
    GraphUpdater(
        ingestor=_StatefulIngestor(),
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name=root.name,
        exclude_paths=frozenset({"generated_src"}),
    ).run(force=True)
    # The default project is a different graph and must not take that scope.
    own_name = derive_project_name(root)
    with pytest.raises(CheckError):
        indexed_scope(root, own_name)
    # The project it belongs to still reads it.
    assert indexed_scope(root, root.name, explicit=True) == (
        frozenset({"generated_src"}),
        None,
    )


# An EMPTY container carries no fingerprint, so the only signal the pairing
# ever had was "one of this label left the file and one appeared" -- which an
# unrelated replacement satisfies exactly. The contract treats an unexpected
# rename as a failure, so an invented one rolls back a correct edit
# (Greptile, PR #1547).


def test_an_empty_class_rename_is_reported_when_the_caller_DECLARES_it(
    indexed: tuple[Path, _StatefulIngestor, GraphUpdater],
) -> None:
    # The control. The snapshots cannot tell this from the replacement above
    # -- they are the same edit -- so the only difference is that the
    # operation says which pair it applied. Without this test, refusing every
    # empty-container pairing would pass the test above while silently
    # dropping every real empty-class rename.
    root, store, updater = indexed
    _write(root, "pkg/empty.py", "class Alpha:\n    pass\n")
    _observe(root, store, updater, ["pkg/empty.py"])

    _write(root, "pkg/empty.py", "class Renamed:\n    pass\n")
    delta = _observe(
        root,
        store,
        updater,
        ["pkg/empty.py"],
        declared_renames=frozenset(
            {(_qn("pkg.empty.Alpha"), _qn("pkg.empty.Renamed"))}
        ),
    )

    assert delta["symbols"]["renamed"] == [
        {
            "old": _qn("pkg.empty.Alpha"),
            "new": _qn("pkg.empty.Renamed"),
            "path": "pkg/empty.py",
        }
    ]
    assert delta["symbols"]["added"] == []
    assert delta["symbols"]["removed"] == []


def test_delta_tests_reaching_walks_embedded_graph_multi_hop() -> None:
    from codebase_rag.embedded_graph.connection import EmbeddedConnection
    from codebase_rag.structural_delta import _tests_reaching

    conn = EmbeddedConnection(":memory:")
    cur = conn.cursor()
    cur.execute(
        "CREATE (:Project {name: 'app'}), (:Project {name: 'app.extra'}),"
        " (leaf:Function {qualified_name: 'app.pkg.core.leaf', name: 'leaf', path: 'pkg/core.py', start_line: 1, end_line: 2}),"
        " (mid:Method {qualified_name: 'app.pkg.svc.Svc.mid', name: 'mid', path: 'pkg/svc.py', start_line: 4, end_line: 6}),"
        " (cls:Class {qualified_name: 'app.pkg.svc.Svc', name: 'Svc', path: 'pkg/svc.py', start_line: 1, end_line: 8}),"
        " (t1:Function {qualified_name: 'app.tests.test_svc.test_flow', name: 'test_flow', path: 'tests/test_svc.py', start_line: 1, end_line: 4}),"
        " (other:Function {qualified_name: 'app.extra.tests.test_x.test_other', name: 'test_other', path: 'tests/test_x.py', start_line: 1, end_line: 4}),"
        " (mid)-[:CALLS]->(leaf),"
        " (cls)-[:REFERENCES]->(mid),"
        " (t1)-[:INSTANTIATES]->(cls),"
        " (other)-[:CALLS]->(leaf)"
    )

    def fetch_all(query: str, params: dict | None = None) -> list[dict]:
        cur.execute(query, params or {})
        cols = [d.name for d in (cur.description or ())]
        return [dict(zip(cols, row, strict=True)) for row in cur.fetchall()]

    reached = _tests_reaching(
        fetch_all,
        "app",
        ["app.pkg.core.leaf"],
        longer_project_prefixes=("app.extra",),
    )
    assert reached == [
        {
            "qualified_name": "app.tests.test_svc.test_flow",
            "path": "tests/test_svc.py",
            "depth": 3,
            "through": "app.pkg.svc.Svc",
        }
    ]


def test_signature_change_keeps_callers_when_the_route_disappears(
    indexed: tuple[Path, _StatefulIngestor, GraphUpdater],
) -> None:
    root, store, updater = indexed
    _link_remote_callers(store)
    _write(
        root,
        "pkg/util.py",
        FIXTURE["pkg/util.py"].replace("def helper(a):", "def helper(a, b):"),
    )
    delta = _observe(root, store, updater, ["pkg/util.py"])
    (change,) = delta["signature_changes"]
    assert {caller["qualified_name"] for caller in change["remote_callers"]} == {
        "client.app.call",
        "client.rpc.hello",
    }
