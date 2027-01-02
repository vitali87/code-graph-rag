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


def test_editing_cpp_header_with_defines_method_only_keeps_unchanged_cpp_calls(
    tmp_path: Path,
) -> None:
    # Issue #3839 review: with `none,calls,DEFINES_METHOD`, `DEFINES` is off so
    # `Class` is not linked from `Module`, while `Class -[:DEFINES_METHOD]->`
    # still owns out-of-line C++ methods in `.cpp`. Editing the header deletes
    # those methods via path-based delete, so foreign-member lookup must find
    # the unchanged `.cpp` file from the header's Class too.
    parsers, queries = load_parsers()
    capture = resolve_capture(["none", "calls", "DEFINES_METHOD"])
    repo = tmp_path / "repo"
    repo.mkdir()
    hdr = repo / "widget.hpp"
    cpp = repo / "widget.cpp"
    helper = repo / "helper.cpp"
    hdr.write_text("class Widget {\npublic:\n    void work();\n};\n", encoding="utf-8")
    helper.write_text("void helper() {}\n", encoding="utf-8")
    cpp.write_text(
        '#include "widget.hpp"\nvoid helper();\nvoid Widget::work() { helper(); }\n',
        encoding="utf-8",
    )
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
        hdr.write_text(
            "class Widget {\npublic:\n    void work();\n    void extra();\n};\n",
            encoding="utf-8",
        )
        _bump_mtime(hdr, state)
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
    assert any("CALLS" in line and "helper" in line for line in got)


def test_preupgrade_project_without_captured_relationships_uses_path_cleanup(
    tmp_path: Path,
) -> None:
    # Graphs indexed before `Project.captured_relationships` existed lack that
    # property; switching to default capture must treat the absent value as
    # unknown and still remove disconnected definitions from `none,calls`.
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
        # Simulate a pre-upgrade Project node with no captured_relationships.
        ingestor.execute_write(
            "MATCH (p:Project {name: $project_name}) REMOVE p.captured_relationships",
            {"project_name": repo.name},
        )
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


def test_unreadable_file_during_structure_migration_still_cleans_up_on_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Issue #3839 review: switching from `none,calls` to default capture while
    # `b.py` is unreadable must keep the incomplete capture marker on Project
    # until `b.py` is migrated on retry, so removed definitions in `b.py` go.
    from codebase_rag import graph_updater as gu

    parsers, queries = load_parsers()
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "a.py").write_text("def a():\n    return 1\n", encoding="utf-8")
    b_py = repo / "b.py"
    b_py.write_text(
        "def g():\n    return 2\n\ndef keep():\n    return g()\n", encoding="utf-8"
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

        real_hash = gu._hash_file_with_bytes

        def refuse_b(
            path: Path, *, root: Path | None = None
        ) -> tuple[str, bytes] | None:
            if path == b_py:
                return None
            return real_hash(path, root=root)

        monkeypatch.setattr(gu, "_hash_file_with_bytes", refuse_b)
        GraphUpdater(
            ingestor=ingestor,
            repo_path=repo,
            parsers=parsers,
            queries=queries,
            capture=resolve_capture([]),
            state_dir=state,
        ).run()
        monkeypatch.setattr(gu, "_hash_file_with_bytes", real_hash)

        b_py.write_text("def keep():\n    return 3\n", encoding="utf-8")
        _bump_mtime(b_py, state)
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
    assert not any("repo.b.g" in line for line in got)


def test_full_rebuild_uses_path_cleanup_when_prior_capture_read_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Issue #3839 review: if the prior `captured_relationships` read raises on
    # a forced rebuild after a `none,calls` index, path-based cleanup must
    # still run so removed disconnected definitions cannot survive.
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

        real_fetch = type(ingestor).fetch_all

        def fail_capture_read(
            self: object, query: str, params: dict[str, object] | None = None
        ) -> list[dict[str, object]]:
            if query == cs.CYPHER_PROJECT_CAPTURED_RELATIONSHIPS:
                raise RuntimeError("transient capture read failure")
            return real_fetch(self, query, params)

        monkeypatch.setattr(type(ingestor), "fetch_all", fail_capture_read)
        GraphUpdater(
            ingestor=ingestor,
            repo_path=repo,
            parsers=parsers,
            queries=queries,
            capture=resolve_capture([]),
            state_dir=state,
        ).run(force=True)
        monkeypatch.setattr(type(ingestor), "fetch_all", real_fetch)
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


def test_single_file_without_structure_is_reparsed_before_project_stamps_complete(
    tmp_path: Path,
) -> None:
    # Issue #3839 review: a single-file run under `none,calls` writes a file
    # without DEFINES edges while leaving the project's parser fingerprint at
    # default capture. A subsequent default project sync (editing another file)
    # must still re-parse that file to restore its DEFINES edges before
    # stamping Project.captured_relationships complete, so later edits to it
    # drop removed definitions cleanly.
    parsers, queries = load_parsers()
    repo = tmp_path / "repo"
    repo.mkdir()
    a_py = repo / "a.py"
    b_py = repo / "b.py"
    a_py.write_text(
        "def g():\n    return 1\n\ndef f():\n    return g()\n", encoding="utf-8"
    )
    b_py.write_text("def b():\n    return 1\n", encoding="utf-8")
    state = tmp_path / "synced" / "state"
    with _embedded_graph(tmp_path / "synced.sqlite") as ingestor:
        GraphUpdater(
            ingestor=ingestor,
            repo_path=repo,
            parsers=parsers,
            queries=queries,
            capture=resolve_capture([]),
            state_dir=state,
        ).run()

        a_py.write_text(
            "def g():\n    return 10\n\ndef f():\n    return g()\n", encoding="utf-8"
        )
        _bump_mtime(a_py, state)
        GraphUpdater(
            ingestor=ingestor,
            repo_path=a_py,
            parsers=parsers,
            queries=queries,
            capture=resolve_capture(["none", "calls"]),
            state_dir=state,
        ).run()

        b_py.write_text("def b():\n    return 2\n", encoding="utf-8")
        _bump_mtime(b_py, state)
        GraphUpdater(
            ingestor=ingestor,
            repo_path=repo,
            parsers=parsers,
            queries=queries,
            capture=resolve_capture([]),
            state_dir=state,
        ).run()

        a_py.write_text("def f():\n    return 3\n", encoding="utf-8")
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


@pytest.mark.parametrize(
    "edit_sibling_on_next_sync",
    [False, True],
    ids=["in-sync-project-run", "sibling-edit-project-run"],
)
def test_reingest_without_structure_is_reparsed_before_project_stamps_complete(
    tmp_path: Path, edit_sibling_on_next_sync: bool
) -> None:
    # Greptile P1, PR #3886: a scoped `reingest()` under `none,calls` writes
    # `a.py` without DEFINES edges while leaving the project's parser
    # fingerprint at default capture. It must record the incomplete capture on
    # `Project.captured_relationships` and mark `a.py` for re-parse so a later
    # default project sync restores its DEFINES edges before stamping Project
    # complete, and subsequent default-capture edits drop removed definitions.
    parsers, queries = load_parsers()
    repo = tmp_path / "repo"
    repo.mkdir()
    a_py = repo / "a.py"
    b_py = repo / "b.py"
    a_py.write_text(
        "def g():\n    return 1\n\ndef f():\n    return g()\n", encoding="utf-8"
    )
    b_py.write_text("def b():\n    return 1\n", encoding="utf-8")
    state = tmp_path / "synced" / "state"
    with _embedded_graph(tmp_path / "synced.sqlite") as ingestor:
        GraphUpdater(
            ingestor=ingestor,
            repo_path=repo,
            parsers=parsers,
            queries=queries,
            capture=resolve_capture([]),
            state_dir=state,
        ).run()

        a_py.write_text(
            "def g():\n    return 10\n\ndef f():\n    return g()\n", encoding="utf-8"
        )
        _bump_mtime(a_py, state)
        GraphUpdater(
            ingestor=ingestor,
            repo_path=repo,
            parsers=parsers,
            queries=queries,
            capture=resolve_capture(["none", "calls"]),
            state_dir=state,
        ).reingest(["a.py"])

        if edit_sibling_on_next_sync:
            b_py.write_text("def b():\n    return 2\n", encoding="utf-8")
            _bump_mtime(b_py, state)
        GraphUpdater(
            ingestor=ingestor,
            repo_path=repo,
            parsers=parsers,
            queries=queries,
            capture=resolve_capture([]),
            state_dir=state,
        ).run()

        a_py.write_text("def f():\n    return 3\n", encoding="utf-8")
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


def test_reingest_without_structure_publish_failure_preserves_cache_and_reparses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Greptile P1, PR #3886: when `_publish_hash_cache` fails during a
    # `none,calls` `reingest()`, `file_hashes.json` must remain intact so the
    # watcher's `has_indexed()` / `indexed_files_under()` still find tracked
    # files, while removing the parser fingerprint forces the next default
    # project sync to re-parse and restore structure edges even for an
    # unchanged file.
    parsers, queries = load_parsers()
    repo = tmp_path / "repo"
    repo.mkdir()
    a_py = repo / "a.py"
    b_py = repo / "b.py"
    a_py.write_text(
        "def g():\n    return 1\n\ndef f():\n    return g()\n", encoding="utf-8"
    )
    b_py.write_text("def b():\n    return 1\n", encoding="utf-8")
    state = tmp_path / "synced" / "state"
    with _embedded_graph(tmp_path / "synced.sqlite") as ingestor:
        GraphUpdater(
            ingestor=ingestor,
            repo_path=repo,
            parsers=parsers,
            queries=queries,
            capture=resolve_capture([]),
            state_dir=state,
        ).run()

        monkeypatch.setattr(
            "codebase_rag.graph_updater._publish_hash_cache",
            lambda _path, _hashes, _observed_at: False,
        )
        reingest_updater = GraphUpdater(
            ingestor=ingestor,
            repo_path=repo,
            parsers=parsers,
            queries=queries,
            capture=resolve_capture(["none", "calls"]),
            state_dir=state,
        )
        reingest_updater.reingest(["a.py"])
        monkeypatch.undo()

        # The hash cache stays intact for watcher deletion/symlink tracking.
        assert (state / cs.HASH_CACHE_FILENAME).is_file()
        assert reingest_updater.has_indexed(a_py)
        assert reingest_updater.has_indexed(b_py)

        # Next default project run still re-parses `a.py` despite unchanged bytes.
        GraphUpdater(
            ingestor=ingestor,
            repo_path=repo,
            parsers=parsers,
            queries=queries,
            capture=resolve_capture([]),
            state_dir=state,
        ).run()

        a_py.write_text("def f():\n    return 3\n", encoding="utf-8")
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
