"""The re-parse's subtree delete, a batch at a time (`CYPHER_DELETE_MODULES`).

A sync deletes the old subtree of every file it re-parses before it parses
any. It did so one `CYPHER_DELETE_MODULE` statement a file, each a
transaction, a compile and a commit of its own on the embedded store: 9 of
the 47 s a sync of golang/tools took after a one-line edit. The batch must
take exactly what those statements take one after another, overlapping
subtrees included (a Go method hangs off its receiver type, which another
file declares), on the embedded store and on the eval double.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.capture import ALL_ENABLED
from codebase_rag.config import settings
from codebase_rag.graph_dialects import DIALECT_SQLITE, get_dialect
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.services import QueryProtocol
from codebase_rag.services.graph_service import MemgraphIngestor
from codebase_rag.tests.conftest import module_delete_paths
from evals.cgr_graph import _StatefulIngestor

_PROJECT = "proj"
# types.go declares T, whose methods methods.go declares: T's subtree holds
# them, so the deletes of the two files reach the same nodes.
_FILES = {
    "go.mod": "module example.com/m\n\ngo 1.21\n",
    "p/types.go": "package p\n\ntype T struct{ n int }\n\nfunc New() *T { return &T{} }\n",
    "p/methods.go": (
        "package p\n\nfunc (t *T) M() int { return t.n }\n\n"
        "func (t *T) N() int { return t.M() }\n"
    ),
    "app.py": (
        "class Widget:\n    size: int = 0\n\n"
        "    def draw(self, scale):\n        return self.size * scale\n"
    ),
    "use.py": "from app import Widget\n\n\ndef main():\n    return Widget().draw(2)\n",
}
_DOOMED = ("p/types.go", "p/methods.go", "app.py", "absent.py")
_SCOPE = {
    cs.KEY_PROJECT_NAME: _PROJECT,
    cs.KEY_PROJECT_PREFIX: f"{_PROJECT}.",
    cs.KEY_NESTED_PROJECTS: [],
}


@pytest.fixture
def repo(temp_repo: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    if cs.SupportedLanguage.GO not in load_parsers()[0]:
        pytest.skip("go parser not available")
    monkeypatch.setattr(settings, "GO_FRONTEND", cs.GoFrontend.TREESITTER)
    root = temp_repo / _PROJECT
    for rel, text in _FILES.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text, encoding="utf-8")
    return root


def _index(store: QueryProtocol, root: Path) -> None:
    parsers, queries = load_parsers()
    GraphUpdater(
        store, root, parsers, queries, project_name=_PROJECT, skip_embeddings=True
    ).run(force=True)


def _one_by_one(store: QueryProtocol, paths: Sequence[str] = _DOOMED) -> None:
    for path in paths:
        store.execute_write(cs.CYPHER_DELETE_MODULE, {cs.KEY_PATH: path, **_SCOPE})


def _together(store: QueryProtocol, paths: Sequence[str] = _DOOMED) -> None:
    store.execute_write(
        cs.CYPHER_DELETE_MODULES, {cs.CYPHER_PARAM_PATHS: list(paths), **_SCOPE}
    )


@contextmanager
def _embedded(path: Path) -> Iterator[MemgraphIngestor]:
    with MemgraphIngestor(
        host="unused",
        port=0,
        dialect=get_dialect(DIALECT_SQLITE),
        sqlite_path=str(path),
    ) as store:
        store.ensure_constraints()
        yield store


def _embedded_graph(
    path: Path,
) -> tuple[set[tuple[object, ...]], set[tuple[object, ...]]]:
    connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        names = {
            node_id: f"{label}:{key}"
            for node_id, label, key in connection.execute(
                "SELECT id, label, key FROM cgr_nodes"
            )
        }
        # The Project node carries when each graph was indexed.
        nodes = set(
            connection.execute(
                "SELECT label, key, props FROM cgr_nodes WHERE label != ?",
                (cs.NodeLabel.PROJECT.value,),
            )
        )
        edges = {
            (names[src], kind, names[dst], props)
            for src, dst, kind, props in connection.execute(
                "SELECT src, dst, type, props FROM cgr_edges"
            )
        }
    finally:
        connection.close()
    return nodes, edges


def test_the_embedded_store_takes_together_what_it_takes_one_by_one(
    repo: Path, temp_repo: Path
) -> None:
    graphs = {}
    for name, delete in (("one", _one_by_one), ("batch", _together)):
        path = temp_repo / f"{name}.sqlite"
        with _embedded(path) as store:
            _index(store, repo)
            store.flush_all()
            delete(store)
        graphs[name] = _embedded_graph(path)

    nodes, _edges = graphs["batch"]
    assert graphs["batch"] == graphs["one"]
    assert not any(
        key and str(key).startswith(f"{_PROJECT}.p.types") for _l, key, _p in nodes
    )
    assert any(str(key) == f"{_PROJECT}.use.main" for _l, key, _p in nodes)


def test_the_double_takes_together_what_it_takes_one_by_one(repo: Path) -> None:
    left, right = _StatefulIngestor(), _StatefulIngestor()
    _index(left, repo)
    _index(right, repo)

    _one_by_one(left)
    _together(right)

    def kept(store: _StatefulIngestor) -> dict[object, object]:
        # The Project node carries when each graph was indexed.
        return {
            node: props
            for node, props in store.nodes.items()
            if node[0] != cs.NodeLabel.PROJECT.value
        }

    assert kept(right) == kept(left)
    assert right.keyed_edges == left.keyed_edges


def _updater(root: Path, ingestor: object) -> GraphUpdater:
    parsers, queries = load_parsers()
    return GraphUpdater(
        ingestor=ingestor,  # type: ignore[arg-type]
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name=_PROJECT,
        skip_embeddings=True,
        capture=ALL_ENABLED,
    )


def test_the_subtrees_go_a_batch_at_a_time_each_path_once(
    repo: Path, mock_ingestor: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cs, "DELETE_MODULES_BATCH", 2)
    updater = _updater(repo, mock_ingestor)

    updater._delete_stale_subtrees(["a.py", "b.py", "a.py", "c.py"])

    batches = [
        call.args[1][cs.CYPHER_PARAM_PATHS]
        for call in mock_ingestor.execute_write.call_args_list
        if call.args[0] == cs.CYPHER_DELETE_MODULES
    ]
    assert batches == [["a.py", "b.py"], ["c.py"]]
    assert module_delete_paths(mock_ingestor.execute_write.call_args_list) == [
        "a.py",
        "b.py",
        "c.py",
    ]


def test_every_prior_flow_is_read_before_the_first_delete(
    repo: Path, mock_ingestor: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A flow two subtrees share is held once either way (the processor keeps
    # a set), and none can be deleted before its read.
    monkeypatch.setattr(cs, "DELETE_MODULES_BATCH", 1)
    order: list[tuple[str, object]] = []
    mock_ingestor.fetch_all.side_effect = lambda query, params=None: (
        (
            order.append(("read", params[cs.KEY_PATH]))
            if query == cs.CYPHER_MODULE_RESOURCE_FLOWS
            else None
        )
        or []
    )
    mock_ingestor.execute_write.side_effect = lambda query, params=None: (
        order.append(("delete", tuple(params[cs.CYPHER_PARAM_PATHS])))
        if query == cs.CYPHER_DELETE_MODULES
        else None
    )
    updater = _updater(repo, mock_ingestor)

    updater._delete_stale_subtrees(["a.py", "b.py"])

    assert order == [
        ("read", "a.py"),
        ("read", "b.py"),
        ("delete", ("a.py",)),
        ("delete", ("b.py",)),
    ]


_FLOWS_GRAPH = (
    "CREATE (m:Module {qualified_name: 'proj.a', path: 'a.py', name: 'a.py'}) "
    "CREATE (f:Function {qualified_name: 'proj.a.f', path: 'a.py', name: 'f'}) "
    "CREATE (k:Module {qualified_name: 'proj.b', path: 'b.py', name: 'b.py'}) "
    "CREATE (g:Function {qualified_name: 'proj.b.g', path: 'b.py', name: 'g'}) "
    "CREATE (src:Resource {qualified_name: 'res.env.K', name: 'K', kind: 'ENV'}) "
    "CREATE (dst:Resource {qualified_name: 'res.file.out', name: 'out', kind: 'FILE'}) "
    "CREATE (m)-[:DEFINES]->(f) CREATE (k)-[:DEFINES]->(g) "
    "CREATE (src)-[:FLOWS_TO {scope: 'proj.a.f'}]->(dst) "
    "CREATE (src)-[:FLOWS_TO {scope: 'proj.b.g'}]->(dst)"
)


def test_the_flows_an_owned_node_scopes_go_with_the_batch(temp_repo: Path) -> None:
    # A FLOWS_TO between two shared Resources is reached by no detach; the
    # flows a deleted node scopes go first, in the batch as one by one.
    graphs = {}
    for name, delete in (("one", _one_by_one), ("batch", _together)):
        path = temp_repo / f"flows-{name}.sqlite"
        with _embedded(path) as store:
            store.execute_write(_FLOWS_GRAPH, {})
            delete(store, ["a.py"])
        graphs[name] = _embedded_graph(path)

    _nodes, edges = graphs["batch"]
    assert graphs["batch"] == graphs["one"]
    assert [
        json.loads(props) for _s, kind, _d, props in edges if kind == "FLOWS_TO"
    ] == [{"scope": "proj.b.g"}]
