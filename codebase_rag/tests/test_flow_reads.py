"""The callable-flow closure's graph reads (`flow_reads.py`, issue #3781).

The closure asks the graph which files call into the flow functions it has
found, what an edited file's edges reach and where a name is defined. Each
table is read whole the first time a lookup wants it and every lookup after
is answered from it, on the embedded store a user's sync reads and on the
eval double the incremental tests run on.
"""

from __future__ import annotations

from collections.abc import Generator, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag.config import settings
from codebase_rag.flow_reads import FlowReads
from codebase_rag.graph_dialects import DIALECT_SQLITE, get_dialect
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.callable_flow_scope import flow_caller_paths
from codebase_rag.services import QueryProtocol
from codebase_rag.services.graph_service import MemgraphIngestor
from codebase_rag.types_defs import PropertyDict, ResultRow
from evals.cgr_graph import _StatefulIngestor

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


# A Go call site handing `A` to Apply, which invokes it: what an edited Go
# file is read against (go_call_sites.py).
_GO_FILES = {
    "go.mod": "module example.com/m\n\ngo 1.21\n",
    "p/p.go": (
        "package p\n\nfunc Apply(fn func() int) int {\n\treturn fn()\n}\n\n"
        "func A() int { return 1 }\n"
    ),
    "q/q.go": (
        'package q\n\nimport "example.com/m/p"\n\n'
        "func Main() int {\n\treturn p.Apply(p.A)\n}\n\nfunc Other() {}\n"
    ),
}


@contextmanager
def _graph(
    kind: str, root: Path, files: Mapping[str, str] = _FILES
) -> Iterator[QueryProtocol]:
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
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
) -> Generator[QueryProtocol, None, None]:
    root = temp_repo / _PROJECT
    root.mkdir()
    with _graph(request.param, root) as store:
        yield store


def _reads(store: QueryProtocol) -> FlowReads:
    return FlowReads(store.fetch_all, f"{_PROJECT}.")


def test_the_callers_of_a_flow_function_are_the_files_calling_it(
    graph: QueryProtocol,
) -> None:
    rows = _reads(graph).caller_rows(["registry.py"])

    assert flow_caller_paths(rows, {"registry.py": {"run_callback"}}) == ["plugins.py"]
    assert flow_caller_paths(rows, {"registry.py": {"describe"}}) == ["reader.py"]
    assert {row[cs.KEY_TARGET_PATH] for row in rows} == {"registry.py"}


def test_a_caller_among_the_holders_is_not_one_of_their_callers(
    graph: QueryProtocol,
) -> None:
    rows = _reads(graph).caller_rows(["registry.py", "plugins.py"])

    assert {row[cs.KEY_CALLER_PATH] for row in rows} == {"reader.py"}


def test_what_a_file_reaches_is_named_outside_it(graph: QueryProtocol) -> None:
    reads = _reads(graph)

    assert "run_callback" in reads.callee_names(["plugins.py"])
    assert "on_start" not in reads.callee_names(["plugins.py"])
    assert reads.callee_names(["plugins.py", "registry.py"]) == []


def test_a_name_is_defined_by_the_files_holding_a_function_by_it(
    graph: QueryProtocol,
) -> None:
    reads = _reads(graph)

    assert reads.definitions(["run_callback", "describe", "Handler", "nope"]) == [
        ("registry.py", "describe"),
        ("registry.py", "run_callback"),
    ]
    assert reads.callable_names(["run_callback", "Handler", "nope"]) == {
        "run_callback",
        "Handler",
    }


def test_each_table_is_read_once_however_many_lookups_it_answers(
    graph: QueryProtocol,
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
    graph: QueryProtocol,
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


@pytest.mark.parametrize("kind", ["double", "embedded"])
def test_an_edited_go_files_functions_and_its_callbacks_receivers_are_read(
    kind: str, temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "GO_FRONTEND", cs.GoFrontend.TREESITTER)
    root = temp_repo / _PROJECT
    root.mkdir()
    params: PropertyDict = {cs.KEY_PROJECT_PREFIX: f"{_PROJECT}."}
    at_q = {**params, cs.CYPHER_PARAM_PATHS: ["q/q.go"]}
    with _graph(kind, root, _GO_FILES) as store:
        functions = store.fetch_all(cs.CYPHER_FLOW_GO_FUNCTIONS, at_q)
        values = store.fetch_all(cs.CYPHER_FLOW_GO_FUNCTION_VALUES, at_q)
        receivers = store.fetch_all(
            cs.CYPHER_FLOW_CALLBACK_RECEIVERS,
            {**params, cs.CYPHER_PARAM_PATHS: ["p/p.go"]},
        )

    assert sorted(
        (row[cs.KEY_PATH], row[cs.KEY_QUALIFIED_NAME], row[cs.KEY_NAME])
        for row in functions
    ) == [("q/q.go", "proj.q.q.Main", "Main"), ("q/q.go", "proj.q.q.Other", "Other")]
    assert all(
        str(row[cs.KEY_ANCHOR_HASH]).startswith(cs.ANCHOR_HASH_VERSION)
        for row in functions
    )
    assert [
        (row[cs.KEY_CALLER_QN], row[cs.KEY_TARGET_PATH], row[cs.KEY_TARGET_NAME])
        for row in values
    ] == [("proj.q.q.Main", "p/p.go", "A")]
    assert [
        (
            row[cs.KEY_CALLER_PATH],
            row[cs.KEY_NAME],
            row[cs.KEY_TARGET_PATH],
            row[cs.KEY_TARGET_NAME],
        )
        for row in receivers
    ] == [("p/p.go", "Apply", "p/p.go", "A")]
