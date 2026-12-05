from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.canonical_graph import canonical
from codebase_rag.capture import resolve_capture
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.tests.test_handoff import _embedded_graph

RT = cs.RelationshipType
NL = cs.NodeLabel

_IO_SRC = "def save(data):\n    f = open('a.txt', 'w')\n    f.write(data)\n"


def _run(tmp_path: Path, tokens: list[str]) -> tuple[set[str], set[str]]:
    parsers, queries = load_parsers()
    if "python" not in parsers:
        pytest.skip("python parser not available")
    (tmp_path / "m.py").write_text(_IO_SRC, encoding="utf-8")
    mock = MagicMock()
    GraphUpdater(
        ingestor=mock,
        repo_path=tmp_path,
        parsers=parsers,
        queries=queries,
        capture=resolve_capture(tokens),
    ).run()
    rels = {str(c.args[1]) for c in mock.ensure_relationship_batch.call_args_list}
    node_labels = {str(c.args[0]) for c in mock.ensure_node_batch.call_args_list}
    return rels, node_labels


def test_io_disabled_emits_no_io(tmp_path: Path) -> None:
    rels, labels = _run(tmp_path, [])
    assert RT.WRITES_TO.value not in rels
    assert RT.READS_FROM.value not in rels
    assert NL.RESOURCE.value not in labels
    # sanity: core still captured
    assert RT.DEFINES.value in rels


def test_io_enabled_emits_io(tmp_path: Path) -> None:
    rels, labels = _run(tmp_path, ["io"])
    assert RT.WRITES_TO.value in rels
    assert NL.RESOURCE.value in labels


def test_none_calls_only_drops_defines(tmp_path: Path) -> None:
    rels, _ = _run(tmp_path, ["none", "calls"])
    assert RT.DEFINES.value not in rels
    assert RT.WRITES_TO.value not in rels


def _bump_mtime(path: Path, state_dir: Path) -> None:
    stamp = (state_dir / cs.HASH_CACHE_FILENAME).stat().st_mtime + 1.0
    os.utime(path, (stamp, stamp))


@pytest.mark.parametrize("mode", ["run", "reingest"])
def test_incremental_sync_without_structure_drops_removed_calls(
    tmp_path: Path, mode: str
) -> None:
    # Issue #3839: under `none,calls`, DEFINES edges are not written, so
    # syncing an edit that removes a call must still drop the old CALLS edge
    # and match a fresh index of the edited tree.
    parsers, queries = load_parsers()
    capture = resolve_capture(["none", "calls"])
    repo = tmp_path / "repo"
    repo.mkdir()
    a_py = repo / "a.py"
    a_py.write_text(
        "def g():\n    return 1\n\ndef f():\n    return g()\n", encoding="utf-8"
    )
    state = tmp_path / "synced" / "state"
    with _embedded_graph(tmp_path / "synced.sqlite") as ingestor:
        updater = GraphUpdater(
            ingestor=ingestor,
            repo_path=repo,
            parsers=parsers,
            queries=queries,
            capture=capture,
            state_dir=state,
        )
        updater.run()
        a_py.write_text(
            "def g():\n    return 1\n\ndef f():\n    return 2\n", encoding="utf-8"
        )
        _bump_mtime(a_py, state)
        if mode == "run":
            GraphUpdater(
                ingestor=ingestor,
                repo_path=repo,
                parsers=parsers,
                queries=queries,
                capture=capture,
                state_dir=state,
            ).run()
        else:
            updater.reingest(["a.py"])
        got = canonical(ingestor.export_graph_to_dict(), repo)
    with _embedded_graph(tmp_path / "fresh.sqlite") as ingestor:
        GraphUpdater(
            ingestor=ingestor,
            repo_path=repo,
            parsers=parsers,
            queries=queries,
            capture=capture,
            state_dir=tmp_path / "fresh" / "state",
        ).run()
        expected = canonical(ingestor.export_graph_to_dict(), repo)

    assert got == expected
    assert not any(line.startswith("E\tCALLS\t") for line in got)


def test_incremental_sync_without_structure_preserves_unchanged_caller_edges(
    tmp_path: Path,
) -> None:
    # Issue #3839: when `b.py` calls `a.g()` and `a.py` changes only `f()`'s
    # body, `b.py` stays un-reparsed (interface stability) and its inbound
    # CALLS edge into `a.g` must survive the delete-and-reparse of `a.py`.
    parsers, queries = load_parsers()
    capture = resolve_capture(["none", "calls"])
    repo = tmp_path / "repo"
    repo.mkdir()
    a_py = repo / "a.py"
    b_py = repo / "b.py"
    a_py.write_text(
        "def g():\n    return 1\n\ndef f():\n    return g()\n", encoding="utf-8"
    )
    b_py.write_text("from a import g\n\ndef h():\n    return g()\n", encoding="utf-8")
    state = tmp_path / "synced" / "state"
    with _embedded_graph(tmp_path / "synced.sqlite") as ingestor:
        GraphUpdater(
            ingestor=ingestor,
            repo_path=repo,
            parsers=parsers,
            queries=queries,
            capture=capture,
            state_dir=state,
        ).run()
        a_py.write_text(
            "def g():\n    return 1\n\ndef f():\n    return 2\n", encoding="utf-8"
        )
        _bump_mtime(a_py, state)
        GraphUpdater(
            ingestor=ingestor,
            repo_path=repo,
            parsers=parsers,
            queries=queries,
            capture=capture,
            state_dir=state,
        ).run()
        got = canonical(ingestor.export_graph_to_dict(), repo)
    with _embedded_graph(tmp_path / "fresh.sqlite") as ingestor:
        GraphUpdater(
            ingestor=ingestor,
            repo_path=repo,
            parsers=parsers,
            queries=queries,
            capture=capture,
            state_dir=tmp_path / "fresh" / "state",
        ).run()
        expected = canonical(ingestor.export_graph_to_dict(), repo)

    assert got == expected
    assert any(
        line.startswith("E\tCALLS\t") and "repo.b.h" in line and "repo.a.g" in line
        for line in got
    )


def test_deleting_file_without_structure_removes_its_definitions(
    tmp_path: Path,
) -> None:
    parsers, queries = load_parsers()
    capture = resolve_capture(["none", "calls"])
    repo = tmp_path / "repo"
    repo.mkdir()
    a_py = repo / "a.py"
    b_py = repo / "b.py"
    a_py.write_text("def g():\n    return 1\n", encoding="utf-8")
    b_py.write_text("def k():\n    return 2\n", encoding="utf-8")
    state = tmp_path / "synced" / "state"
    with _embedded_graph(tmp_path / "synced.sqlite") as ingestor:
        GraphUpdater(
            ingestor=ingestor,
            repo_path=repo,
            parsers=parsers,
            queries=queries,
            capture=capture,
            state_dir=state,
        ).run()
        a_py.unlink()
        GraphUpdater(
            ingestor=ingestor,
            repo_path=repo,
            parsers=parsers,
            queries=queries,
            capture=capture,
            state_dir=state,
        ).run()
        got = canonical(ingestor.export_graph_to_dict(), repo)
    with _embedded_graph(tmp_path / "fresh.sqlite") as ingestor:
        GraphUpdater(
            ingestor=ingestor,
            repo_path=repo,
            parsers=parsers,
            queries=queries,
            capture=capture,
            state_dir=tmp_path / "fresh" / "state",
        ).run()
        expected = canonical(ingestor.export_graph_to_dict(), repo)

    assert got == expected
    assert not any("repo.a.g" in line for line in got)


def test_switching_from_structure_off_to_default_drops_removed_definitions(
    tmp_path: Path,
) -> None:
    # Issue #3839: a graph initially indexed under `none,calls` has no DEFINES
    # edges; switching back to default capture while removing a function must
    # still remove the old disconnected Function node.
    parsers, queries = load_parsers()
    repo = tmp_path / "repo"
    repo.mkdir()
    a_py = repo / "a.py"
    a_py.write_text(
        "def g():\n    return 1\n\ndef f():\n    return g()\n", encoding="utf-8"
    )
    state = tmp_path / "synced" / "state"
    with _embedded_graph(tmp_path / "synced.sqlite") as ingestor:
        GraphUpdater(
            ingestor=ingestor,
            repo_path=repo,
            parsers=parsers,
            queries=queries,
            capture=resolve_capture(["none", "calls"]),
            state_dir=state,
        ).run()
        a_py.write_text("def f():\n    return 2\n", encoding="utf-8")
        _bump_mtime(a_py, state)
        GraphUpdater(
            ingestor=ingestor,
            repo_path=repo,
            parsers=parsers,
            queries=queries,
            capture=resolve_capture([]),
            state_dir=state,
        ).run()
        got = canonical(ingestor.export_graph_to_dict(), repo)
    with _embedded_graph(tmp_path / "fresh.sqlite") as ingestor:
        GraphUpdater(
            ingestor=ingestor,
            repo_path=repo,
            parsers=parsers,
            queries=queries,
            capture=resolve_capture([]),
            state_dir=tmp_path / "fresh" / "state",
        ).run()
        expected = canonical(ingestor.export_graph_to_dict(), repo)

    assert got == expected
    assert not any("repo.a.g" in line for line in got)
