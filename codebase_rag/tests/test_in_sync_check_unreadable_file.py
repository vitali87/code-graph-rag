# The in-sync check re-hashes a cached file whose mtime moved past the cache
# through an unguarded read, so a cached file that had become unreadable
# raised PermissionError out of `run()` instead of being counted unreadable
# the way the batch pass counts it (issue #1992).
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag.checkout_state import state_file
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from evals.cgr_graph import _StatefulIngestor


def _make_updater(root: Path, store: _StatefulIngestor) -> GraphUpdater:
    parsers, queries = load_parsers()
    return GraphUpdater(
        ingestor=store, repo_path=root, parsers=parsers, queries=queries
    )


def test_a_cached_file_that_became_unreadable_does_not_end_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "proj"
    root.mkdir()
    (root / "a.py").write_text("def a():\n    return 1\n")
    (root / "b.py").write_text("def b():\n    return 2\n")
    store = _StatefulIngestor()
    _make_updater(root, store).run(force=True)
    assert _make_updater(root, store)._is_already_in_sync() is True

    # Edited past the cache, so the check must hash it, and unreadable.
    cache_mtime = state_file(root, cs.HASH_CACHE_FILENAME).stat().st_mtime
    edited = root / "b.py"
    edited.write_text("def b():\n    return 3\n")
    os.utime(edited, (cache_mtime + 1, cache_mtime + 1))

    from codebase_rag import engine_frame

    if sys.platform != "win32" and os.geteuid() != 0:
        edited.chmod(0)
        try:
            updater = _make_updater(root, store)
            assert updater._is_already_in_sync() is False
            updater.run()  # completes: the batch pass counts b.py unreadable
        finally:
            edited.chmod(0o644)
    else:
        real_changes = engine_frame.frame_changes

        def unreadable_changes(
            baseline: engine_frame.ChangeBaseline,
            inputs: engine_frame.StateInputs,
            single: tuple[Path, str | None] | None,
            graph_paths: frozenset[str] | None,
        ) -> engine_frame.FileChanges | None:
            found = real_changes(baseline, inputs, single, graph_paths)
            assert found is not None
            hashes = tuple(
                (k, cs.HASH_CACHE_UNREADABLE if k == "b.py" else v)
                for k, v in found.hashes
            )
            return found._replace(
                hashes=hashes,
                unreadable=tuple(sorted({*found.unreadable, "b.py"})),
                current=found.current - {"b.py"},
                changed=tuple((k, n) for k, n in found.changed if k != "b.py"),
            )

        monkeypatch.setattr(engine_frame, "frame_in_sync", lambda *_args: False)
        monkeypatch.setattr(engine_frame, "frame_changes", unreadable_changes)
        updater = _make_updater(root, store)
        assert updater._is_already_in_sync() is False
        updater.run()
    assert "b.py" not in updater._reparsed_file_keys
    assert updater.skipped_because_in_sync is False
    # The persisted cache carries the unreadable mark for the file, neither
    # digest, so the next run retries it (issue #1983). Exact equality tells
    # the mark from a MISSING key and from any stale digest, which the
    # earlier `not in {old, new}` form could not (bot review).
    cache = json.loads(state_file(root, cs.HASH_CACHE_FILENAME).read_text())
    assert cache.get("b.py") == cs.HASH_CACHE_UNREADABLE, cache
    # The readable sibling is still cached, so the mark above is the
    # unreadable file being recorded and not a cache rebuilt from nothing.
    old_digest = hashlib.md5(
        b"def b():\n    return 2\n", usedforsecurity=False
    ).hexdigest()
    new_digest = hashlib.md5(edited.read_bytes(), usedforsecurity=False).hexdigest()
    assert set(cache) == {"a.py", "b.py"}, cache
    assert cache["a.py"] not in {old_digest, new_digest}, cache
