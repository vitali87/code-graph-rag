"""Dispatch caller lookup preserves the old qualified-name match exactly."""

from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag.dispatch_dependents import dispatch_caller_rows
from codebase_rag.tests.test_handoff import _embedded_graph
from codebase_rag.tests.test_reingest import (
    PROJECT,
    _clean_index,
    _materialise,
    _snapshot,
    _updater,
    _write,
)
from codebase_rag.types_defs import PropertyParams, ResultRow
from evals.cgr_graph import _StatefulIngestor


def test_dispatch_caller_rows_exact_duplicate_and_scope(tmp_path: Path) -> None:
    with _embedded_graph(tmp_path / "graph.sqlite") as store:
        pairs = (
            ("proj.base.run", "proj.A.get", "base.py", cs.RelationshipType.CALLS),
            (
                "proj.variant.run",
                "proj.A.get@12",
                "variant.py",
                cs.RelationshipType.CALLS,
            ),
            (
                "proj.nested.run",
                "proj.A@5.B.get@8_2",
                "nested.py",
                cs.RelationshipType.CALLS,
            ),
            ("proj.decoy.run", "proj.A.getaway", "decoy.py", cs.RelationshipType.CALLS),
            (
                "proj.excluded.run",
                "proj.A.get",
                "changed.py",
                cs.RelationshipType.CALLS,
            ),
            (
                "other.foreign.run",
                "proj.A.get",
                "foreign.py",
                cs.RelationshipType.CALLS,
            ),
            (
                "proj.foreign.run",
                "other.A.get",
                "other_target.py",
                cs.RelationshipType.CALLS,
            ),
            ("proj.ref.run", "proj.A.get", "ref.py", cs.RelationshipType.REFERENCES),
        )
        for caller, target, path, rel in pairs:
            store.ensure_node_batch(
                cs.NodeLabel.FUNCTION,
                {cs.KEY_QUALIFIED_NAME: caller, cs.KEY_PATH: path},
            )
            store.ensure_node_batch(
                cs.NodeLabel.METHOD,
                {cs.KEY_QUALIFIED_NAME: target, cs.KEY_PATH: "target.py"},
            )
            store.ensure_relationship_batch(
                (cs.NodeLabel.FUNCTION, cs.KEY_QUALIFIED_NAME, caller),
                rel,
                (cs.NodeLabel.METHOD, cs.KEY_QUALIFIED_NAME, target),
            )
        store.flush_all()
        # The old `ANY` predicate matched both exact names and any @ suffix.
        targets = {"proj.A.get", "proj.A@5.B.get", "other.A.get"}
        expected = {"base.py", "variant.py", "nested.py"}
        assert {
            row[cs.KEY_CALLER_PATH]
            for row in dispatch_caller_rows(
                store.fetch_all, "proj.", ["changed.py"], targets
            )
        } == expected
        assert not dispatch_caller_rows(store.fetch_all, "proj.", [], {"proj.A.g"})

        attempted: list[str] = []

        def fetch(query: str, params: PropertyParams | None) -> list[ResultRow]:
            attempted.append(query)
            if query == cs.CYPHER_DISPATCH_CALLER_PATHS:
                raise RuntimeError("injected query budget failure")
            return store.fetch_all(query, params)

        rows = dispatch_caller_rows(fetch, "proj.", ["changed.py"], targets)
        assert {row[cs.KEY_CALLER_PATH] for row in rows} == expected
        assert attempted == [
            cs.CYPHER_DISPATCH_CALLER_PATHS,
            cs.CYPHER_DISPATCH_CALLER_PATHS_FALLBACK,
        ]


@pytest.mark.parametrize("mode", ["sync", "reingest"])
def test_dispatch_refresh_falls_back_on_target_query_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    root = tmp_path / PROJECT
    _materialise(
        root,
        {
            "pkg/__init__.py": "",
            "pkg/api.py": (
                "from typing import Protocol\n"
                "class Reader(Protocol):\n    def read(self) -> int: ...\n"
            ),
            "pkg/first.py": "class First:\n    def read(self) -> int: return 1\n",
            "pkg/caller.py": (
                "from pkg.api import Reader\n"
                "def run(reader: Reader) -> int:\n    return reader.read()\n"
            ),
        },
    )
    store = _StatefulIngestor()
    _updater(store, root).run(force=True)
    before = _snapshot(store)
    _write(
        root, "pkg/second.py", "class Second:\n    def read(self) -> int: return 2\n"
    )
    updater = _updater(store, root)
    real_fetch = updater._graph_rows
    errors: list[str] = []

    def fetch(query: str, params: PropertyParams | None) -> list[ResultRow]:
        if query == cs.CYPHER_DISPATCH_CALLER_PATHS:
            errors.append(query)
            raise RuntimeError("injected caller lookup failure")
        return real_fetch(query, params)

    monkeypatch.setattr(updater, "_graph_rows", fetch)
    if mode == "sync":
        updater.run()
    else:
        updater.reingest(["pkg/second.py"])
    assert errors
    expected = _clean_index(root)
    assert any(
        edge[1].endswith(".caller.run")
        and edge[2] == cs.RelationshipType.CALLS
        and edge[4].endswith(".second.Second.read")
        for edge in expected[1] - before[1]
    )
    assert _snapshot(store) == expected


def test_dispatch_caller_lookup_uses_one_snapshot(tmp_path: Path) -> None:
    with _embedded_graph(tmp_path / "graph.sqlite") as store:

        def publish(path: str, target: str) -> None:
            caller = f"proj.{path}.run"
            store.ensure_node_batch(
                cs.NodeLabel.FUNCTION,
                {cs.KEY_QUALIFIED_NAME: caller, cs.KEY_PATH: path},
            )
            store.ensure_node_batch(
                cs.NodeLabel.METHOD,
                {cs.KEY_QUALIFIED_NAME: target, cs.KEY_PATH: "target.py"},
            )
            store.ensure_relationship_batch(
                (cs.NodeLabel.FUNCTION, cs.KEY_QUALIFIED_NAME, caller),
                cs.RelationshipType.CALLS,
                (cs.NodeLabel.METHOD, cs.KEY_QUALIFIED_NAME, target),
            )
            store.flush_all()

        publish("early.py", "proj.A.get")
        attempted: list[str] = []

        def fetch(query: str, params: PropertyParams | None) -> list[ResultRow]:
            attempted.append(query)
            if query == cs.CYPHER_DISPATCH_CALLER_PATHS:
                # A writer in the shared project commits before the edge read.
                # A preceding name-only read cannot see this new @ target.
                publish("late.py", "proj.A.get@19")
            return store.fetch_all(query, params)

        rows = dispatch_caller_rows(fetch, "proj.", [], {"proj.A.get"})
        assert {row[cs.KEY_CALLER_PATH] for row in rows} == {"early.py", "late.py"}
        assert attempted == [cs.CYPHER_DISPATCH_CALLER_PATHS]


def test_dispatch_lookup_returns_only_matching_paths(tmp_path: Path) -> None:
    with _embedded_graph(tmp_path / "graph.sqlite") as store:
        targets = ("proj.A.get@12", *(f"proj.Decoy{i}.get@12" for i in range(20)))
        for target in targets:
            store.ensure_node_batch(
                cs.NodeLabel.METHOD,
                {cs.KEY_QUALIFIED_NAME: target, cs.KEY_PATH: "targets.py"},
            )
        for i in range(12):
            caller = f"proj.caller{i}.run"
            store.ensure_node_batch(
                cs.NodeLabel.FUNCTION,
                {cs.KEY_QUALIFIED_NAME: caller, cs.KEY_PATH: f"caller{i}.py"},
            )
            # Many distinct decoy target/path pairs; only caller0 matches.
            for target in targets if i == 0 else targets[1:]:
                store.ensure_relationship_batch(
                    (cs.NodeLabel.FUNCTION, cs.KEY_QUALIFIED_NAME, caller),
                    cs.RelationshipType.CALLS,
                    (cs.NodeLabel.METHOD, cs.KEY_QUALIFIED_NAME, target),
                )
        store.flush_all()

        fetched: list[list[ResultRow]] = []

        def fetch(query: str, params: PropertyParams | None) -> list[ResultRow]:
            rows = store.fetch_all(query, params)
            fetched.append(rows)
            return rows

        expected = [{cs.KEY_CALLER_PATH: "caller0.py"}]
        assert dispatch_caller_rows(fetch, "proj.", [], {"proj.A.get"}) == expected
        assert fetched == [expected]
