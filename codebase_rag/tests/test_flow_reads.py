"""The callable-flow closure's graph reads (`flow_reads.py`, issue #3781).

The closure asks the graph which files call into the flow functions it has
found, what an edited file's edges reach and where a name is defined. Each
table is read whole the first time a lookup wants it and every lookup after
is answered from it, on the embedded store a user's sync reads and on the
eval double the incremental tests run on.
"""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag.flow_reads import FlowReads
from codebase_rag.graph_dialects import DIALECT_SQLITE, get_dialect
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.callable_flow_scope import flow_caller_paths
from codebase_rag.services import QueryProtocol
from codebase_rag.services.graph_service import MemgraphIngestor
from codebase_rag.types_defs import PropertyDict, ResultRow
from evals.cgr_graph import _StatefulIngestor

type _Store = QueryProtocol | _StatefulIngestor

_PROJECT = "proj"
_FILES = {
    "registry.py": (
        "def run_callback(fn):\n    return fn()\n\n\n"
        'def describe():\n    return "registry"\n'
    ),
    "plugins.py": (
        "from registry import run_callback\n\n\n"
        "def on_start():\n    return 1\n\n\n"
        "def main():\n    return run_callback(on_start)\n"
    ),
    "reader.py": (
        "from registry import describe\n\n\ndef show():\n    return describe()\n"
    ),
    "handlers.py": "class Handler:\n    def handle(self):\n        return 2\n",
}


@contextmanager
def _graph(kind: str, root: Path) -> Generator[_Store, None, None]:
    for rel, text in _FILES.items():
        (root / rel).write_text(text, encoding="utf-8")
    parsers, queries = load_parsers()
    if kind == "double":
        double = _StatefulIngestor()
        GraphUpdater(
            double, root, parsers, queries, project_name=_PROJECT, skip_embeddings=True
        ).run(force=True)
        yield double
        return
    with MemgraphIngestor(
        host="unused",
        port=0,
        dialect=get_dialect(DIALECT_SQLITE),
        sqlite_path=str(root.parent / "graph.sqlite"),
    ) as embedded:
        embedded.ensure_constraints()
        GraphUpdater(
            embedded,
            root,
            parsers,
            queries,
            project_name=_PROJECT,
            skip_embeddings=True,
        ).run(force=True)
        embedded.flush_all()
        yield embedded


@pytest.fixture(params=["double", "embedded"])
def graph(
    request: pytest.FixtureRequest, temp_repo: Path
) -> Generator[_Store, None, None]:
    root = temp_repo / _PROJECT
    root.mkdir()
    with _graph(request.param, root) as store:
        yield store


def _reads(store: _Store) -> FlowReads:
    return FlowReads(store.fetch_all, f"{_PROJECT}.")


def test_the_callers_of_a_flow_function_are_the_files_calling_it(
    graph: _Store,
) -> None:
    rows = _reads(graph).caller_rows(["registry.py"])

    assert flow_caller_paths(rows, {"registry.py": {"run_callback"}}) == ["plugins.py"]
    assert flow_caller_paths(rows, {"registry.py": {"describe"}}) == ["reader.py"]
    assert {row[cs.KEY_TARGET_PATH] for row in rows} == {"registry.py"}


def test_a_caller_among_the_holders_is_not_one_of_their_callers(
    graph: _Store,
) -> None:
    rows = _reads(graph).caller_rows(["registry.py", "plugins.py"])

    assert {row[cs.KEY_CALLER_PATH] for row in rows} == {"reader.py"}


def test_what_a_file_reaches_is_named_outside_it(graph: _Store) -> None:
    reads = _reads(graph)

    assert "run_callback" in reads.callee_names(["plugins.py"])
    assert "on_start" not in reads.callee_names(["plugins.py"])
    assert reads.callee_names(["plugins.py", "registry.py"]) == []


def test_a_name_is_defined_by_the_files_holding_a_function_by_it(
    graph: _Store,
) -> None:
    reads = _reads(graph)

    assert reads.definitions(["run_callback", "describe", "Handler", "nope"]) == [
        ("handlers.py", "Handler"),
        ("registry.py", "describe"),
        ("registry.py", "run_callback"),
    ]
    assert reads.callable_names(["run_callback", "Handler", "nope"]) == {
        "run_callback",
        "Handler",
    }


def test_each_table_is_read_once_however_many_lookups_it_answers(
    graph: _Store,
) -> None:
    asked: list[str] = []

    def fetch(query: str, params: PropertyDict) -> list[ResultRow]:
        asked.append(query)
        return graph.fetch_all(query, params)

    reads = FlowReads(fetch, f"{_PROJECT}.")
    for holder in ("registry.py", "plugins.py", "reader.py"):
        reads.caller_rows([holder])
        reads.callee_names([holder])
    for name in ("run_callback", "describe", "show"):
        reads.definitions([name])
        reads.callable_names([name])

    assert sorted(asked) == sorted(
        [
            cs.CYPHER_FLOW_NODES,
            cs.CYPHER_FLOW_REFERENCES,
            cs.CYPHER_FLOW_DEFINITIONS,
            cs.CYPHER_FLOW_CALLABLES,
        ]
    )


def test_a_failed_read_keeps_nothing_and_the_next_lookup_reads_again(
    graph: _Store,
) -> None:
    failures = [RuntimeError("graph down")]

    def fetch(query: str, params: PropertyDict) -> list[ResultRow]:
        if failures:
            raise failures.pop()
        return graph.fetch_all(query, params)

    reads = FlowReads(fetch, f"{_PROJECT}.")
    with pytest.raises(RuntimeError):
        reads.definitions(["describe"])

    assert reads.definitions(["describe"]) == [("registry.py", "describe")]


def test_data_flow_peers_include_both_directions_but_only_connected_files() -> None:
    asked: list[str] = []

    def fetch(query: str, params: PropertyDict) -> list[ResultRow]:
        asked.append(query)
        return [
            {cs.KEY_PATH: a, cs.KEY_TARGET_PATH: b}
            for a, b in [("a", "b"), ("b", "c"), ("c", "a"), ("d", "c"), ("e", "f")]
        ]

    reads = FlowReads(fetch, f"{_PROJECT}.")
    assert reads.flow_peers([]) == set()
    assert asked == []
    assert reads.flow_peers(["a"]) == {"b", "c", "d"}
    assert reads.flow_peers(["d", "c"]) == {"a", "b"}
    assert reads.flow_peers(["e"]) == {"f"}
    assert asked == [cs.CYPHER_FLOW_FILE_PAIRS]


@pytest.mark.parametrize("kind", ["double", "embedded"])
def test_flow_peers_exclude_edges_owned_by_longer_project_prefix(
    kind: str, temp_repo: Path
) -> None:
    from codebase_rag.capture import resolve_capture

    svc_root = temp_repo / "svc"
    v2_root = temp_repo / "svc_v2"
    svc_root.mkdir()
    v2_root.mkdir()
    (svc_root / "a.py").write_text(
        'import os\ndef read_env():\n    return os.getenv("A")\n', encoding="utf-8"
    )
    (svc_root / "c.py").write_text(
        "from a import read_env\ndef use_env():\n    return open(read_env()).read()\n",
        encoding="utf-8",
    )
    (v2_root / "a.py").write_text(
        'import os\ndef read_v2():\n    return os.getenv("V2")\n', encoding="utf-8"
    )
    (v2_root / "b.py").write_text(
        "from a import read_v2\ndef use_v2():\n    return open(read_v2()).read()\n",
        encoding="utf-8",
    )

    parsers, queries = load_parsers()
    capture = resolve_capture(["+FLOWS_TO", "+READS_FROM"])

    def index_both(store: QueryProtocol) -> None:
        GraphUpdater(
            store,
            svc_root,
            parsers,
            queries,
            project_name="svc",
            capture=capture,
            skip_embeddings=True,
        ).run(force=True)
        GraphUpdater(
            store,
            v2_root,
            parsers,
            queries,
            project_name="svc.v2",
            capture=capture,
            skip_embeddings=True,
        ).run(force=True)

    if kind == "double":
        store: QueryProtocol = _StatefulIngestor()
        index_both(store)
        reads = FlowReads(store.fetch_all, "svc.", longer_project_prefixes=("svc.v2",))
        assert reads.flow_peers(["a.py"]) == {"c.py"}
        return

    with MemgraphIngestor(
        host="unused",
        port=0,
        dialect=get_dialect(DIALECT_SQLITE),
        sqlite_path=str(temp_repo / "longer_prefix.sqlite"),
    ) as embedded:
        embedded.ensure_constraints()
        index_both(embedded)
        embedded.flush_all()
        reads = FlowReads(
            embedded.fetch_all, "svc.", longer_project_prefixes=("svc.v2",)
        )
        assert reads.flow_peers(["a.py"]) == {"c.py"}
