"""A sync killed between taking runtime observations off the graph and putting
them back must not lose them: they have no other copy."""

from __future__ import annotations

from collections.abc import Iterator
from functools import partial
from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag.graph_dialects import DIALECT_SQLITE, get_dialect
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.services.graph_service import MemgraphIngestor
from codebase_rag.tests.engine_modes import not_compared
from codebase_rag.trace.carry import load_trace_edges
from codebase_rag.trace.ingest import write_trace_edge
from codebase_rag.trace.resolution import CallableNode, ResolvedFrame

_CALLER = "proj.a.dispatch"
_CALLEE = "proj.b.handle"
_A = "def dispatch(name):\n    return globals()[name]()\n"
_B = "def handle():\n    return 1\n"


class _Killed(BaseException):
    pass


@pytest.fixture
def root(tmp_path: Path) -> Path:
    root = tmp_path / "proj"
    root.mkdir()
    (root / "a.py").write_text(_A)
    (root / "b.py").write_text(_B)
    (root / "c.py").write_text("X = 1\n")
    return root


@pytest.fixture
def store(tmp_path: Path) -> Iterator[MemgraphIngestor]:
    with MemgraphIngestor(
        host="unused",
        port=0,
        dialect=get_dialect(DIALECT_SQLITE),
        sqlite_path=str(tmp_path / "graph.sqlite"),
    ) as ingestor:
        ingestor.ensure_constraints()
        yield ingestor


def _updater(store: MemgraphIngestor, root: Path) -> GraphUpdater:
    parsers, queries = load_parsers()
    return GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        skip_embeddings=True,
        project_name="proj",
        state_dir=root.parent / "state",
    )


def _observe(store: MemgraphIngestor, root: Path, count: int = 3) -> None:
    write_trace_edge(
        store,
        ResolvedFrame(cs.NodeLabel.FUNCTION, _CALLER),
        ResolvedFrame(cs.NodeLabel.FUNCTION, _CALLEE),
        {
            cs.TRACE_PROP_DYNAMIC: True,
            cs.TRACE_PROP_CALL_COUNT: count,
            cs.TRACE_PROP_WORKLOADS: ["t::one"],
            cs.TRACE_PROP_WORKLOAD_COUNT: 1,
            cs.TRACE_PROP_RECEIVER_TYPES: [],
            cs.TRACE_PROP_SAMPLED: False,
            cs.TRACE_PROP_STALE: False,
        },
        True,
        root,
        CallableNode(
            label=cs.NodeLabel.FUNCTION,
            qualified_name=_CALLER,
            path="a.py",
            start_line=1,
            end_line=2,
        ),
    )
    store.flush_all()


def _observations(store: MemgraphIngestor) -> list[tuple[int, bool]]:
    return [
        (row["count"], row["stale"])
        for row in store.fetch_all(
            f"MATCH (a)-[r:CALLS]->(b) WHERE r.{cs.TRACE_PROP_DYNAMIC} = true "
            f"RETURN r.{cs.TRACE_PROP_CALL_COUNT} AS count, "
            f"r.{cs.TRACE_PROP_STALE} AS stale"
        )
    ]


def _saved(root: Path) -> list[Path]:
    pattern = cs.TRACE_CARRY_PROJECT_TEMPLATE.format(digest="*")
    return list((root.parent / "state").glob(pattern))


def _kill_while_syncing(
    store: MemgraphIngestor,
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    reingest: bool = False,
) -> None:
    def killed(*_args: object) -> None:
        raise _Killed

    with monkeypatch.context() as patch:
        patch.setattr(GraphUpdater, "_carry_trace_edges", killed)
        updater = _updater(store, root)
        sync = partial(updater.reingest, [root / "a.py"]) if reingest else updater.run
        with pytest.raises(_Killed):
            sync()
    assert _observations(store) == []


@pytest.fixture
def traced(store: MemgraphIngestor, root: Path) -> MemgraphIngestor:
    _updater(store, root).run()
    _observe(store, root)
    assert _observations(store) == [(3, False)]
    return store


@pytest.mark.parametrize("reingest", [False, True])
@pytest.mark.parametrize(
    ("then", "stale"),
    [(None, False), (_A, False), (_A.replace("name", "wanted"), True)],
    ids=["left as it was", "edit undone", "edited again"],
)
def test_the_next_sync_puts_back_what_a_killed_one_took(
    traced: MemgraphIngestor,
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    reingest: bool,
    then: str | None,
    stale: bool,
) -> None:
    (root / "a.py").write_text(f"# a comment\n{_A}")
    _kill_while_syncing(traced, root, monkeypatch, reingest)
    if then is not None:
        (root / "a.py").write_text(then)
    _updater(traced, root).run()
    assert _observations(traced) == [(3, stale)]
    assert not _saved(root)


def test_a_sync_that_ends_leaves_nothing_saved(
    traced: MemgraphIngestor, root: Path
) -> None:
    (root / "a.py").write_text(f"# a comment\n{_A}")
    _updater(traced, root).run()
    assert _observations(traced) == [(3, False)]
    assert not _saved(root)


def test_a_reingest_of_another_file_leaves_the_saved_edges_to_the_next_sync(
    traced: MemgraphIngestor, root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (root / "a.py").write_text(f"# a comment\n{_A}")
    _kill_while_syncing(traced, root, monkeypatch)
    (root / "c.py").write_text("X = 2\n")
    # The engine reads `a.py` as it is edited, so the next sync reads `c.py`
    # again too, where Python's sync reads `a.py` alone.
    with not_compared():
        _updater(traced, root).reingest([root / "c.py"])
    (saved,) = _saved(root)
    assert [edge.callee.qualified_name for edge in load_trace_edges(saved)] == [_CALLEE]
    _updater(traced, root).run()
    assert _observations(traced) == [(3, False)]


def test_a_newer_observation_beats_the_saved_one(
    traced: MemgraphIngestor, root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (root / "a.py").write_text(f"# a comment\n{_A}")
    _kill_while_syncing(traced, root, monkeypatch)
    _observe(traced, root, count=9)
    _updater(traced, root).run()
    assert _observations(traced) == [(9, False)]
    assert not _saved(root)


def test_a_wiped_graph_does_not_get_the_saved_edges(
    traced: MemgraphIngestor, root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (root / "a.py").write_text(f"# a comment\n{_A}")
    _kill_while_syncing(traced, root, monkeypatch)
    traced.clean_database()
    _updater(traced, root).run()
    assert _observations(traced) == []
    assert not _saved(root)


@pytest.mark.parametrize("text", ["", "{}", '[1, {"caller": 2}]', "\x00"])
def test_a_file_that_holds_no_edges_is_ignored(tmp_path: Path, text: str) -> None:
    saved = tmp_path / "saved.json"
    saved.write_text(text)
    assert load_trace_edges(saved) == []
