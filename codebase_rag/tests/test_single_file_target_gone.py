"""A single-file target deleted after construction is a deletion, not a no-op.

`GraphUpdater(repo_path=<existing file>)` records the file as its single
target. If the file is deleted between construction and `run()`, the run used
to take the unreadable path: it logged "Skipped 1 unreadable files", returned
normally and republished a hash cache that still carried the file, with the
file's definitions still in the registry, so the caller got a success signal
for a file that was not indexed (issue #1737; the orphan prune had already
removed its graph nodes). The run now removes the file's state, its Module
subtree and File node, and its cache entry, the way a project run treats a
deleted file.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from codebase_rag import constants as cs
from codebase_rag.checkout_state import state_file
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.tests.conftest import is_module_delete
from evals.cgr_graph import _StatefulIngestor


def _create_graph_updater(target: Path, store: _StatefulIngestor) -> GraphUpdater:
    parsers, queries = load_parsers()
    return GraphUpdater(
        ingestor=store,
        repo_path=target,
        parsers=parsers,
        queries=queries,
        project_name="proj",
    )


def _writes(spy: MagicMock) -> list[tuple[str, dict[str, object]]]:
    # The updater may reach the store through a forwarding wrapper that passes
    # the query and params by keyword, so read both spellings.
    out: list[tuple[str, dict[str, object]]] = []
    for call in spy.call_args_list:
        query = call.args[0] if call.args else call.kwargs["query"]
        params = call.args[1] if len(call.args) > 1 else call.kwargs.get("params")
        out.append((str(query), dict(params or {})))
    return out


def _cache(root: Path) -> dict[str, str]:
    return json.loads(
        state_file(root, cs.HASH_CACHE_FILENAME).read_text(encoding="utf-8")
    )


def test_a_single_file_target_gone_before_run_is_deleted_not_skipped(
    temp_repo: Path,
) -> None:
    (temp_repo / "module_a.py").write_text("def func_a():\n    pass\n")
    (temp_repo / "module_b.py").write_text("def func_b():\n    pass\n")
    store = _StatefulIngestor()
    _create_graph_updater(temp_repo, store).run()
    store.flush_all()
    before = _cache(temp_repo)
    assert "module_a.py" in before, f"fixture guard: {before}"

    target = temp_repo / "module_a.py"
    updater = _create_graph_updater(target, store)
    target.unlink()
    with patch.object(store, "execute_write", wraps=store.execute_write) as spy:
        updater.run()
    store.flush_all()

    deletes = [
        (query, params.get(cs.KEY_PATH))
        for query, params in _writes(spy)
        if query in (cs.CYPHER_DELETE_MODULE, cs.CYPHER_DELETE_FILE)
    ]
    assert (cs.CYPHER_DELETE_MODULE, "module_a.py") in deletes, (
        f"the deleted target's Module subtree was not removed: {deletes}"
    )
    assert (cs.CYPHER_DELETE_FILE, target.resolve().as_posix()) in deletes, (
        f"the deleted target's File node was not removed: {deletes}"
    )
    # Exactly the target: a single-file run must not sweep its siblings.
    assert all(
        path in ("module_a.py", target.resolve().as_posix()) for _, path in deletes
    ), deletes
    assert not any(
        qn.startswith("proj.module_a") for qn in updater.function_registry.keys()
    ), "the deleted target's definitions are still registered"

    after = _cache(temp_repo)
    assert "module_a.py" not in after, (
        f"the cache still lists the deleted target: {after}"
    )
    assert after.get("module_b.py") == before["module_b.py"], (
        "the sibling's cache entry did not survive the single-file run"
    )


def test_a_single_file_target_that_still_exists_is_indexed_as_before(
    temp_repo: Path,
) -> None:
    # The control: the deletion branch must not fire for a present target.
    (temp_repo / "module_a.py").write_text("def func_a():\n    pass\n")
    store = _StatefulIngestor()
    _create_graph_updater(temp_repo, store).run()
    store.flush_all()

    target = temp_repo / "module_a.py"
    target.write_text("def func_a():\n    return 1\n")
    updater = _create_graph_updater(target, store)
    with patch.object(store, "execute_write", wraps=store.execute_write) as spy:
        updater.run()
    store.flush_all()

    assert not [
        query for query, _params in _writes(spy) if query == cs.CYPHER_DELETE_FILE
    ], "a present single-file target was treated as deleted"
    assert "module_a.py" in _cache(temp_repo)
    assert "proj.module_a.func_a" in updater.function_registry


def test_a_target_deleted_during_hashing_is_a_deletion_too(temp_repo: Path) -> None:
    # The race the first fix left open (#1755 review): the target passes the
    # existence check and is removed before its bytes are read. That read
    # returning nothing used to count as an unreadable file, which kept the
    # registry entry and republished the cache with the target in it.
    (temp_repo / "module_a.py").write_text("def func_a():\n    pass\n")
    (temp_repo / "module_b.py").write_text("def func_b():\n    pass\n")
    store = _StatefulIngestor()
    _create_graph_updater(temp_repo, store).run()
    store.flush_all()
    before = _cache(temp_repo)

    target = temp_repo / "module_a.py"
    # Later than the cache, so the run reaches the read rather than the
    # in-sync skip.
    cache_mtime = state_file(temp_repo, cs.HASH_CACHE_FILENAME).stat().st_mtime
    os.utime(target, (cache_mtime + 2, cache_mtime + 2))
    from codebase_rag import engine_frame

    updater = _create_graph_updater(target, store)
    real_changes = engine_frame.frame_changes

    def _vanish_then_changes(
        baseline: engine_frame.ChangeBaseline,
        inputs: engine_frame.StateInputs,
        single: tuple[Path, str | None] | None,
        graph_paths: frozenset[str] | None,
    ) -> engine_frame.FileChanges | None:
        if target.exists():
            target.unlink()
        return real_changes(baseline, inputs, single, graph_paths)

    with (
        patch.object(engine_frame, "frame_changes", _vanish_then_changes),
        patch.object(store, "execute_write", wraps=store.execute_write) as spy,
    ):
        updater.run()
    store.flush_all()

    assert not target.exists(), "fixture guard: the hash hook did not remove the target"
    deletes = {
        (query, params.get(cs.KEY_PATH))
        for query, params in _writes(spy)
        if query in (cs.CYPHER_DELETE_MODULE, cs.CYPHER_DELETE_FILE)
    }
    assert (cs.CYPHER_DELETE_MODULE, "module_a.py") in deletes, deletes
    assert not any(
        qn.startswith("proj.module_a") for qn in updater.function_registry.keys()
    ), "the target deleted during hashing kept its definitions"
    after = _cache(temp_repo)
    assert "module_a.py" not in after, f"the cache still lists the target: {after}"
    assert after.get("module_b.py") == before["module_b.py"]


def test_an_unreadable_but_present_target_is_not_treated_as_deleted(
    temp_repo: Path,
) -> None:
    # The other side of the race rule (#1755 review): a read that fails for a
    # reason other than a missing path (here the frame reports the target
    # unreadable while the file is still there) must stay on the unreadable
    # path and keep the target's state and cache entry.
    from codebase_rag import engine_frame

    (temp_repo / "module_a.py").write_text("def func_a():\n    pass\n")
    (temp_repo / "module_b.py").write_text("def func_b():\n    pass\n")
    store = _StatefulIngestor()
    _create_graph_updater(temp_repo, store).run()
    store.flush_all()
    before = _cache(temp_repo)

    target = temp_repo / "module_a.py"
    cache_mtime = state_file(temp_repo, cs.HASH_CACHE_FILENAME).stat().st_mtime
    os.utime(target, (cache_mtime + 2, cache_mtime + 2))
    updater = _create_graph_updater(target, store)
    real_changes = engine_frame.frame_changes

    def _unreadable_changes(
        baseline: engine_frame.ChangeBaseline,
        inputs: engine_frame.StateInputs,
        single: tuple[Path, str | None] | None,
        graph_paths: frozenset[str] | None,
    ) -> engine_frame.FileChanges | None:
        found = real_changes(baseline, inputs, single, graph_paths)
        assert found is not None
        return found._replace(
            hashes=(("module_a.py", cs.HASH_CACHE_UNREADABLE),),
            unreadable=("module_a.py",),
            current=frozenset(),
            changed=(),
            gone=None,
            deleted=(),
        )

    with (
        patch.object(engine_frame, "frame_changes", _unreadable_changes),
        patch.object(store, "execute_write", wraps=store.execute_write) as spy,
    ):
        updater.run()
    store.flush_all()

    assert target.exists()
    assert not [
        query for query, _params in _writes(spy) if query == cs.CYPHER_DELETE_FILE
    ], "an unreadable target that still exists was treated as deleted"
    assert any(
        qn.startswith("proj.module_a") for qn in updater.function_registry.keys()
    ), "the unreadable target lost its definitions"
    # The entry survives, carrying the retry mark every unreadable path gets
    # (#1983): the single-file run merges its entries over the previous
    # cache. A kept digest would be re-parsed too, because a single-file run
    # keeps the previous cache stamp and the edited file stays newer than it;
    # the mark only adds one redundant re-parse of a file that was unreadable
    # but unchanged (bot review).
    assert before["module_a.py"] != cs.HASH_CACHE_UNREADABLE
    assert _cache(temp_repo).get("module_a.py") == cs.HASH_CACHE_UNREADABLE


def test_a_single_file_under_unreadable_parent_is_not_deleted(
    temp_repo: Path,
) -> None:
    """Permission denied on a single-file target's parent directory after
    eligibility is checked is an unreadable error, not disappearance: existing
    rows stay and the cache marks the target for retry."""
    import pytest

    from codebase_rag import engine_frame

    pkg = temp_repo / "pkg"
    pkg.mkdir()
    target = pkg / "module_a.py"
    target.write_text("def func_a():\n    return 1\n", encoding="utf-8")
    (temp_repo / "module_b.py").write_text(
        "def func_b():\n    return 2\n", encoding="utf-8"
    )
    store = _StatefulIngestor()
    _create_graph_updater(temp_repo, store).run()
    store.flush_all()

    # Verify chmod 000 blocks stat on this host before mutating mid-run.
    os.chmod(pkg, 0o000)
    try:
        try:
            os.stat(target)
        except PermissionError:
            pass
        else:
            pytest.skip("mode bits do not block access on this host")
    finally:
        os.chmod(pkg, 0o755)

    updater = _create_graph_updater(target, store)
    real_changes = engine_frame.frame_changes

    def _lock_parent_then_changes(
        baseline: engine_frame.ChangeBaseline,
        inputs: engine_frame.StateInputs,
        single: tuple[Path, str | None] | None,
        graph_paths: frozenset[str] | None,
    ) -> engine_frame.FileChanges | None:
        os.chmod(pkg, 0o000)
        return real_changes(baseline, inputs, single, graph_paths)

    try:
        with (
            patch.object(engine_frame, "frame_changes", _lock_parent_then_changes),
            patch.object(store, "execute_write", wraps=store.execute_write) as spy,
        ):
            updater.run()
        store.flush_all()
    finally:
        os.chmod(pkg, 0o755)

    deletes = [
        query
        for query, _params in _writes(spy)
        if is_module_delete(query) or query == cs.CYPHER_DELETE_FILE
    ]
    assert not deletes, f"unreadable target under locked dir was deleted: {deletes}"
    assert ("Function", "proj.pkg.module_a.func_a") in store.nodes
    assert _cache(temp_repo).get("pkg/module_a.py") == cs.HASH_CACHE_UNREADABLE


@pytest.mark.skipif(os.name == "nt", reason="links need privileges on Windows")
@pytest.mark.parametrize("replacement", ["dangling_link", "parent_now_a_file"])
def test_a_target_that_can_never_be_read_again_is_a_deletion(
    temp_repo: Path, replacement: str
) -> None:
    # A dangling link where the file was, or a file where its folder was:
    # gone for good, so its subtree goes, as `_vanished` judges any other
    # path; only a permission failure keeps it (#3943 review).
    pkg = temp_repo / "pkg"
    pkg.mkdir()
    (pkg / "module_a.py").write_text("def func_a():\n    pass\n")
    (temp_repo / "module_b.py").write_text("def func_b():\n    pass\n")
    store = _StatefulIngestor()
    _create_graph_updater(temp_repo, store).run()
    store.flush_all()
    assert "pkg/module_a.py" in _cache(temp_repo)

    target = pkg / "module_a.py"
    updater = _create_graph_updater(target, store)
    if replacement == "dangling_link":
        target.unlink()
        target.symlink_to(temp_repo / "nowhere.py")
    else:
        shutil.rmtree(pkg)
        pkg.write_text("not a folder\n")
    with patch.object(store, "execute_write", wraps=store.execute_write) as spy:
        updater.run()
    store.flush_all()

    deletes = [
        params.get(cs.KEY_PATH)
        for query, params in _writes(spy)
        if query == cs.CYPHER_DELETE_MODULE
    ]
    assert "pkg/module_a.py" in deletes, deletes
    assert not any(
        qn.startswith("proj.pkg.module_a") for qn in updater.function_registry.keys()
    )
    assert "pkg/module_a.py" not in _cache(temp_repo)
