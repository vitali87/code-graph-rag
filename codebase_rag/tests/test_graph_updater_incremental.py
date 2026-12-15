"""Incremental GraphUpdater, hash cache durability, fast-path sync, and publish safety."""

from __future__ import annotations

import errno
import json
import os
import time
from collections import Counter
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from loguru import logger

from codebase_rag import constants as cs
from codebase_rag import graph_updater as graph_updater_module
from codebase_rag.checkout_state import state_file
from codebase_rag.graph_updater import (
    BoundedASTCache,
    FunctionRegistryTrie,
    GraphUpdater,
    _hash_file,
    _hash_file_with_bytes,
    _load_hash_cache,
    _save_hash_cache,
)
from codebase_rag.parser_loader import load_parsers
from codebase_rag.tests.conftest import force_mtime_after_cache

_EXCLUDED_QNS = frozenset(
    {
        "excludable.module_a",
        "excludable.module_a.Alpha",
        "excludable.module_a.Alpha.greet",
    }
)


def _emitted_qns(mock_ingestor: MagicMock) -> set[str]:
    return {
        call.args[1]["qualified_name"]
        for call in mock_ingestor.ensure_node_batch.call_args_list
        if len(call.args) > 1 and "qualified_name" in call.args[1]
    }


def _module_path_queries(mock_ingestor: MagicMock) -> int:
    return sum(
        1
        for call in mock_ingestor.fetch_all.call_args_list
        if call.args and call.args[0] == cs.CYPHER_PROJECT_MODULE_PATHS
    )


def _deleted_module_counts(mock_ingestor: MagicMock) -> Counter[str]:
    return Counter(
        call.args[1][cs.KEY_PATH]
        for call in mock_ingestor.execute_write.call_args_list
        if call.args and call.args[0] == cs.CYPHER_DELETE_MODULE
    )


def _deleted_module_paths(mock_ingestor: MagicMock) -> set[str]:
    return set(_deleted_module_counts(mock_ingestor))


def _make_py_project(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "__init__.py").touch()
    (root / "module_a.py").write_text("def func_a():\n    pass\n", encoding="utf-8")
    (root / "module_b.py").write_text("def func_b():\n    pass\n", encoding="utf-8")
    return root


def _make_excludable_project(parent: Path) -> Path:
    repo = parent / "excludable"
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "__init__.py").touch()
    (repo / "module_a.py").write_text(
        "class Alpha:\n    def greet(self):\n        return 1\n", encoding="utf-8"
    )
    (repo / "module_b.py").write_text("def func_b():\n    pass\n", encoding="utf-8")
    return repo


def _updater(repo: Path, ingestor: MagicMock, **kwargs: object) -> GraphUpdater:
    parsers, queries = load_parsers()
    return GraphUpdater(
        ingestor=ingestor,
        repo_path=repo,
        parsers=parsers,
        queries=queries,
        **kwargs,  # type: ignore[arg-type]
    )


def test_hash_file_cache_io_and_slots(tmp_path: Path) -> None:
    f1 = tmp_path / "a.py"
    f2 = tmp_path / "b.py"
    f3 = tmp_path / "c.py"
    f1.write_text("same", encoding="utf-8")
    f2.write_text("same", encoding="utf-8")
    f3.write_text("other", encoding="utf-8")
    h1 = _hash_file(f1)
    assert isinstance(h1, str)
    assert len(h1) == 32
    assert h1 == _hash_file(f2)
    assert h1 != _hash_file(f3)

    broken = tmp_path / "broken_link"
    broken.symlink_to(tmp_path / "missing-target")
    assert _hash_file_with_bytes(broken) is None
    assert _hash_file_with_bytes(tmp_path / "does-not-exist") is None

    cache_path = state_file(tmp_path, cs.HASH_CACHE_FILENAME)
    assert _load_hash_cache(cache_path) == {}
    data = {"module_a.py": "abc123", "module_b.py": "def456"}
    _save_hash_cache(cache_path, data)
    assert cache_path.is_file()
    assert _load_hash_cache(cache_path) == data
    assert json.loads(cache_path.read_text(encoding="utf-8")) == data

    cache_path.write_text("not valid json {{{", encoding="utf-8")
    assert _load_hash_cache(cache_path) == {}

    nested = tmp_path / "sub" / "nested" / cs.HASH_CACHE_FILENAME
    _save_hash_cache(nested, {"a.py": "h1"})
    assert nested.is_file()

    for obj in (FunctionRegistryTrie(), BoundedASTCache()):
        assert hasattr(type(obj), "__slots__")
        with pytest.raises(AttributeError):
            obj.nonexistent_attr = "x"  # type: ignore[attr-defined]


def test_incremental_skip_reparse_add_delete_force_and_broken_symlink(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    repo = _make_py_project(tmp_path / "inc")
    broken = repo / "result"
    broken.symlink_to(repo / "missing-nix-store-path")

    cache_path = state_file(repo, cs.HASH_CACHE_FILENAME)
    assert not cache_path.exists()
    _updater(repo, mock_ingestor).run()
    assert cache_path.is_file()
    initial = json.loads(cache_path.read_text(encoding="utf-8"))
    assert "module_a.py" in initial
    assert "module_b.py" in initial
    assert "result" not in initial

    # Unchanged repo skips all files.
    u_skip = _updater(repo, mock_ingestor)
    with patch.object(
        u_skip, "_process_single_file", wraps=u_skip._process_single_file
    ) as spy:
        u_skip.run()
        assert spy.call_count == 0

    # Edited file reparsed and deleted exactly once; added file processed.
    (repo / "module_a.py").write_text(
        "def func_a_updated():\n    pass\n", encoding="utf-8"
    )
    force_mtime_after_cache(repo, repo / "module_a.py")
    (repo / "module_c.py").write_text("def func_c():\n    pass\n", encoding="utf-8")
    mock_ingestor.reset_mock()
    u_edit = _updater(repo, mock_ingestor)
    with patch.object(
        u_edit, "_process_single_file", wraps=u_edit._process_single_file
    ) as spy:
        u_edit.run()
        processed = [c.args[0] for c in spy.call_args_list]
        assert repo / "module_a.py" in processed
        assert repo / "module_c.py" in processed
    counts = _deleted_module_counts(mock_ingestor)
    assert counts["module_a.py"] == 1
    assert all(n == 1 for n in counts.values())

    # Deleted file removed from state & cache and deleted exactly once.
    (repo / "module_b.py").unlink()
    mock_ingestor.reset_mock()
    u_del = _updater(repo, mock_ingestor)
    with patch.object(
        u_del, "remove_file_from_state", wraps=u_del.remove_file_from_state
    ) as spy:
        u_del.run()
        assert repo / "module_b.py" in [c.args[0] for c in spy.call_args_list]
    del_counts = _deleted_module_counts(mock_ingestor)
    assert del_counts["module_b.py"] == 1
    assert all(n == 1 for n in del_counts.values())
    assert "module_b.py" not in json.loads(cache_path.read_text(encoding="utf-8"))

    # Force bypasses cache.
    u_force = _updater(repo, mock_ingestor)
    with patch.object(
        u_force, "_process_single_file", wraps=u_force._process_single_file
    ) as spy:
        u_force.run(force=True)
        assert spy.call_count > 0


def test_crash_races_publish_ordering_and_prune_flush(
    tmp_path: Path, mock_ingestor: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Edit during deferred window after hashing before cache publish is not skipped.
    r1 = _make_py_project(tmp_path / "r1")
    _updater(r1, mock_ingestor).run()
    (r1 / "module_c.py").write_text("def c():\n    return 1\n", encoding="utf-8")
    target1 = r1 / "module_b.py"
    real_pub = graph_updater_module._publish_hash_cache
    reached = False

    def _edit_then_save(
        path: Path, hashes: dict[str, str], observed_at: float | None
    ) -> bool:
        nonlocal reached
        reached = True
        time.sleep(0.2)
        target1.write_text("def b():\n    return 999\n", encoding="utf-8")
        return bool(real_pub(path, hashes, observed_at))

    with monkeypatch.context() as mp:
        mp.setattr(graph_updater_module, "_publish_hash_cache", _edit_then_save)
        _updater(r1, mock_ingestor).run()
    assert reached
    assert _updater(r1, mock_ingestor)._is_already_in_sync() is False

    # 2. Edit between file hash and loop end is not skipped.
    r2 = _make_py_project(tmp_path / "r2")
    _updater(r2, mock_ingestor).run()
    (r2 / "module_c.py").write_text("def c():\n    return 1\n", encoding="utf-8")
    (r2 / "module_b.py").write_text("def b():\n    return 2\n", encoding="utf-8")
    real_hash = graph_updater_module._hash_file_with_bytes
    fired = False

    def _hash_then_edit(path: Path, *args: object, **kwargs: object) -> object:
        nonlocal fired
        res = real_hash(path, *args, **kwargs)
        if path.name == "module_b.py" and not fired:
            fired = True
            time.sleep(0.2)
            path.write_text("def b():\n    return 999\n", encoding="utf-8")
        return res

    with monkeypatch.context() as mp:
        mp.setattr(graph_updater_module, "_hash_file_with_bytes", _hash_then_edit)
        _updater(r2, mock_ingestor).run()
    assert fired
    assert _updater(r2, mock_ingestor)._is_already_in_sync() is False

    # 3. Stop between hash_cache and dir_mtimes publishes hash_cache first & is detected.
    r3 = _make_py_project(tmp_path / "r3")
    _updater(r3, mock_ingestor).run()
    (r3 / "pkg").mkdir()
    (r3 / "pkg" / "added.py").write_text(
        "def added():\n    return 1\n", encoding="utf-8"
    )
    real_mtimes = graph_updater_module._save_dir_mtimes
    order: list[str] = []

    def _pub_first(path: Path, hashes: dict[str, str], obs: float | None) -> bool:
        order.append("hash_cache")
        return bool(real_pub(path, hashes, obs)) if len(order) == 1 else True

    def _mtimes_second(path: Path, mtimes: dict[str, float]) -> None:
        order.append("dir_mtimes")
        if len(order) == 1:
            real_mtimes(path, mtimes)

    with monkeypatch.context() as mp:
        mp.setattr(graph_updater_module, "_publish_hash_cache", _pub_first)
        mp.setattr(graph_updater_module, "_save_dir_mtimes", _mtimes_second)
        _updater(r3, mock_ingestor).run()
    assert order == ["hash_cache", "dir_mtimes"]
    assert _updater(r3, mock_ingestor)._is_already_in_sync() is False

    # 4. Crash before flush: successor still deletes module.
    r4 = _make_py_project(tmp_path / "r4")
    _updater(r4, mock_ingestor).run()
    (r4 / "module_b.py").unlink()
    with patch.object(mock_ingestor, "flush_all", side_effect=RuntimeError("db gone")):
        _target = _updater(r4, mock_ingestor)
        with pytest.raises(RuntimeError):
            _target.run()
    mock_ingestor.reset_mock()
    _updater(r4, mock_ingestor).run()
    assert "module_b.py" in _deleted_module_paths(mock_ingestor)

    # 5. Orphan prune deletes are flushed before hash cache commits.
    r5 = _make_py_project(tmp_path / "r5")
    ghost = (r5 / "gone").resolve().as_posix()
    ing5 = MagicMock()
    ing5.fetch_all = MagicMock(
        side_effect=lambda q, p=None: (
            [{cs.KEY_PATH: "gone", "absolute_path": ghost}]
            if q == cs.CYPHER_REPO_FOLDER_PATHS
            else []
        )
    )
    events: list[str] = []
    ing5.execute_write = MagicMock(
        side_effect=lambda *a, **k: (
            events.append("prune_delete")
            if a and a[0] == cs.CYPHER_DELETE_FOLDER
            else None
        )
    )
    ing5.flush_all = MagicMock(side_effect=lambda *a, **k: events.append("flush"))
    with patch.object(
        graph_updater_module,
        "_publish_hash_cache",
        lambda *a, **k: (events.append("cache_commit"), real_pub(*a, **k))[1],
    ):
        _updater(r5, ing5).run()
    assert (
        "flush" in events[events.index("prune_delete") : events.index("cache_commit")]
    )


def test_read_only_publish_failed_cleanup_and_dir_mtimes_withheld(
    tmp_path: Path, mock_ingestor: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Read-only tree completes without damaging cache or leaving .tmp files.
    r1 = _make_py_project(tmp_path / "ro")
    _updater(r1, mock_ingestor).run()
    c1 = state_file(r1, cs.HASH_CACHE_FILENAME)
    before1 = c1.read_text(encoding="utf-8")
    (r1 / "module_c.py").write_text("def c():\n    return 1\n", encoding="utf-8")
    real_os_open = os.open
    refused = False

    def _refuse_os_open(
        path: object, flags: int, mode: int = 0o777, **kw: object
    ) -> int:
        nonlocal refused
        name = Path(os.fspath(path)).name  # type: ignore[arg-type]
        if name.startswith(cs.HASH_CACHE_FILENAME) and name.endswith(".tmp"):
            refused = True
            raise OSError(errno.EROFS, "Read-only file system")
        return real_os_open(path, flags, mode, **kw)  # type: ignore[arg-type]

    with monkeypatch.context() as mp:
        mp.setattr(graph_updater_module.os, "open", _refuse_os_open)
        _updater(r1, mock_ingestor).run()
    assert refused
    assert c1.read_text(encoding="utf-8") == before1
    assert not list(r1.glob("*.tmp"))

    # 2. Failed replace does not advance dir_mtimes & handles failed temp cleanup.
    r2 = _make_py_project(tmp_path / "fail_clean")
    _updater(r2, mock_ingestor).run()
    c2 = state_file(r2, cs.HASH_CACHE_FILENAME)
    mtimes2 = state_file(r2, cs.DIR_MTIMES_FILENAME)
    before_c2 = c2.read_text(encoding="utf-8")
    before_m2 = mtimes2.read_text(encoding="utf-8")
    (r2 / "module_c.py").write_text("def c():\n    return 1\n", encoding="utf-8")
    real_replace = os.replace
    real_unlink = Path.unlink
    reached: set[str] = set()

    def _refuse_replace(src: object, dst: object, **kw: object) -> None:
        if Path(os.fspath(dst)).name == cs.HASH_CACHE_FILENAME:  # type: ignore[arg-type]
            reached.add("replace")
            raise OSError(errno.EROFS, "Read-only file system")
        real_replace(src, dst, **kw)  # type: ignore[arg-type]

    def _refuse_unlink(self: Path, missing_ok: bool = False) -> None:
        if self.name.endswith(".tmp"):
            reached.add("cleanup")
            raise OSError(errno.EACCES, "Permission denied")
        real_unlink(self, missing_ok=missing_ok)

    msgs: list[str] = []
    sink_id = graph_updater_module.logger.add(msgs.append, level="WARNING")
    try:
        with monkeypatch.context() as mp:
            mp.setattr(graph_updater_module.os, "replace", _refuse_replace)
            mp.setattr(Path, "unlink", _refuse_unlink)
            _updater(r2, mock_ingestor).run()
    finally:
        graph_updater_module.logger.remove(sink_id)

    assert reached == {"replace", "cleanup"}
    assert any("temporary cache file" in m and "Permission denied" in m for m in msgs)
    assert c2.read_text(encoding="utf-8") == before_c2
    assert mtimes2.read_text(encoding="utf-8") == before_m2
    assert _updater(r2, mock_ingestor)._is_already_in_sync() is False


def test_fast_path_in_sync_triggers_force_named_and_skipped_flag_reset(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    repo = _make_py_project(tmp_path / "fp")
    assert _updater(repo, mock_ingestor)._is_already_in_sync() is False

    u = _updater(repo, mock_ingestor)
    u.run()
    u.run()
    assert u.skipped_because_in_sync is True
    with patch.object(u, "_process_function_calls") as spy_calls:
        u.run(force=True)
        spy_calls.assert_called_once()
    assert u.skipped_because_in_sync is False

    # Unchanged skips all passes; edit/add/delete each disable fast path.
    u2 = _updater(repo, mock_ingestor)
    assert u2._is_already_in_sync() is True
    with (
        patch.object(u2, "_process_single_file") as spy_f,
        patch.object(u2, "_process_function_calls") as spy_c,
    ):
        u2.run()
        assert spy_f.call_count == 0
        assert spy_c.call_count == 0

    (repo / "module_a.py").write_text("def func_a():\n    return 1\n", encoding="utf-8")
    force_mtime_after_cache(repo, repo / "module_a.py")
    assert _updater(repo, mock_ingestor)._is_already_in_sync() is False
    _updater(repo, mock_ingestor).run()

    (repo / "module_c.py").write_text("def c():\n    pass\n", encoding="utf-8")
    assert _updater(repo, mock_ingestor)._is_already_in_sync() is False
    _updater(repo, mock_ingestor).run()

    (repo / "module_c.py").unlink()
    assert _updater(repo, mock_ingestor)._is_already_in_sync() is False

    # Named project keeps fast path when unchanged and disables on exclusion change.
    named = _make_py_project(tmp_path / "named")
    _updater(named, mock_ingestor, project_name="proj").run()
    mock_ingestor.reset_mock()
    second = _updater(named, mock_ingestor, project_name="proj")
    second.run()
    assert second.skipped_because_in_sync is True
    assert _module_path_queries(mock_ingestor) == 0
    changed = _updater(
        named,
        mock_ingestor,
        project_name="proj",
        exclude_paths=frozenset({"module_a.py"}),
    )
    changed.run()
    assert changed.skipped_because_in_sync is False


def test_future_and_unreadable_cache_timestamps_never_skip_edits(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    # Unreadable vs readable stamp.
    not_a_dir = tmp_path / "file.txt"
    not_a_dir.write_text("x", encoding="utf-8")
    assert (
        graph_updater_module._trustworthy_cache_mtime(not_a_dir / "cache.json") == 0.0
    )
    readable = tmp_path / "cache.json"
    readable.write_text("{}", encoding="utf-8")
    os.utime(readable, (1_000_000.0, 1_000_000.0))
    assert graph_updater_module._trustworthy_cache_mtime(readable) == 1_000_000.0

    # Future stamp disables fast path and indexes edit.
    r1 = _make_py_project(tmp_path / "fut1")
    _updater(r1, mock_ingestor).run()
    c1 = state_file(r1, cs.HASH_CACHE_FILENAME)
    ahead = time.time() + 3600
    os.utime(c1, (ahead, ahead))
    (r1 / "module_a.py").write_text(
        "def edited_after_stamp():\n    return 2\n", encoding="utf-8"
    )
    assert _updater(r1, mock_ingestor)._is_already_in_sync() is False
    mock_ingestor.reset_mock()
    _updater(r1, mock_ingestor).run()
    assert any("edited_after_stamp" in qn for qn in _emitted_qns(mock_ingestor))

    # Future stamp in hashing loop (forced via unrelated addition) updates real hash.
    r2 = _make_py_project(tmp_path / "fut2")
    _updater(r2, mock_ingestor).run()
    c2 = state_file(r2, cs.HASH_CACHE_FILENAME)
    os.utime(c2, (ahead, ahead))
    (r2 / "module_a.py").write_text(
        "def edited_in_loop():\n    return 2\n", encoding="utf-8"
    )
    (r2 / "module_new.py").write_text(
        "def unrelated():\n    return 3\n", encoding="utf-8"
    )
    _updater(r2, mock_ingestor).run()
    assert json.loads(c2.read_text(encoding="utf-8"))["module_a.py"] == _hash_file(
        r2 / "module_a.py"
    )

    # Single-file run over distrusted cache keeps sibling edits visible.
    r3 = _make_py_project(tmp_path / "fut3")
    _updater(r3, mock_ingestor).run()
    os.utime(state_file(r3, cs.HASH_CACHE_FILENAME), (ahead, ahead))
    (r3 / "module_b.py").write_text(
        "def b_sibling_edit():\n    return 2\n", encoding="utf-8"
    )
    single = _updater(r3, mock_ingestor)
    single._single_file = r3 / "module_a.py"
    single.run()
    assert _updater(r3, mock_ingestor)._is_already_in_sync() is False


def test_exclusion_state_fast_path_cgrignore_and_state_file_isolation(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    repo = _make_excludable_project(tmp_path / "cli")
    _updater(repo, mock_ingestor).run()
    assert _EXCLUDED_QNS <= _emitted_qns(mock_ingestor)
    assert state_file(repo, cs.EXCLUSION_STATE_FILENAME).is_file()
    assert cs.EXCLUSION_STATE_FILENAME not in json.loads(
        state_file(repo, cs.HASH_CACHE_FILENAME).read_text(encoding="utf-8")
    )
    assert _updater(repo, mock_ingestor)._is_already_in_sync() is True

    excl = frozenset({"module_a.py"})
    assert (
        _updater(repo, mock_ingestor, exclude_paths=excl)._is_already_in_sync() is False
    )
    assert (
        _updater(
            repo, mock_ingestor, unignore_paths=frozenset({"vendor/**"})
        )._is_already_in_sync()
        is False
    )

    mock_ingestor.reset_mock()
    _updater(repo, mock_ingestor, exclude_paths=excl).run()
    assert "module_a.py" in _deleted_module_paths(mock_ingestor)
    assert not (_EXCLUDED_QNS & _emitted_qns(mock_ingestor))
    assert "module_a.py" not in json.loads(
        state_file(repo, cs.HASH_CACHE_FILENAME).read_text(encoding="utf-8")
    )
    assert (
        _updater(repo, mock_ingestor, exclude_paths=excl)._is_already_in_sync() is True
    )

    # .cgrignore exclusion leaves index.
    repo2 = _make_excludable_project(tmp_path / "cgr")
    (repo2 / ".cgrignore").write_text("\n", encoding="utf-8")
    _updater(repo2, mock_ingestor).run()
    (repo2 / ".cgrignore").write_text("module_a.py\n", encoding="utf-8")
    mock_ingestor.reset_mock()
    _updater(repo2, mock_ingestor, exclude_paths=excl).run()
    assert "module_a.py" in _deleted_module_paths(mock_ingestor)
    assert not (_EXCLUDED_QNS & _emitted_qns(mock_ingestor))


def test_exclusion_crash_failed_query_empty_query_and_memo_reset(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    excl = frozenset({"module_a.py"})

    # 1. Crash before flush leaves exclusion stamp unchanged.
    r1 = _make_excludable_project(tmp_path / "c1")
    _updater(r1, mock_ingestor).run()
    stamp1 = state_file(r1, cs.EXCLUSION_STATE_FILENAME)
    before1 = stamp1.read_text(encoding="utf-8")
    u1 = _updater(r1, mock_ingestor, exclude_paths=excl)
    done_files = False
    real_pf = u1._process_files

    def _tracked(*a: object, **k: object) -> None:
        nonlocal done_files
        real_pf(*a, **k)  # type: ignore[arg-type]
        done_files = True

    mock_ingestor.flush_all.side_effect = lambda *a, **k: (
        (_ for _ in ()).throw(RuntimeError("died")) if done_files else None
    )
    with (
        patch.object(u1, "_process_files", side_effect=_tracked),
        pytest.raises(RuntimeError),
    ):
        u1.run()
    mock_ingestor.flush_all.side_effect = None
    assert stamp1.read_text(encoding="utf-8") == before1
    assert (
        _updater(r1, mock_ingestor, exclude_paths=excl)._is_already_in_sync() is False
    )

    # 2. Graph-backed reconciliation deletes subtree when cache forgot it, withholds stamp on query failure, stamps on empty query.
    r2 = _make_excludable_project(tmp_path / "c2")
    _updater(r2, mock_ingestor).run()
    _updater(r2, mock_ingestor, exclude_paths=excl).run()
    stamp2 = state_file(r2, cs.EXCLUSION_STATE_FILENAME)
    stamp2.unlink()

    mock_ingestor.reset_mock()
    mock_ingestor.fetch_all.side_effect = lambda q, _p=None: (
        (_ for _ in ()).throw(RuntimeError("down"))
        if q == cs.CYPHER_PROJECT_MODULE_PATHS
        else []
    )
    _updater(r2, mock_ingestor, exclude_paths=excl).run()
    assert _module_path_queries(mock_ingestor) == 1
    assert not stamp2.exists()

    mock_ingestor.reset_mock()
    mock_ingestor.fetch_all.side_effect = lambda q, _p=None: (
        [{cs.KEY_PATH: "module_a.py"}, {cs.KEY_PATH: "module_b.py"}]
        if q == cs.CYPHER_PROJECT_MODULE_PATHS
        else []
    )
    _updater(r2, mock_ingestor, exclude_paths=excl).run()
    assert "module_a.py" in _deleted_module_paths(mock_ingestor)
    assert stamp2.exists()

    # Control: without graph module paths, delete vanishes.
    stamp2.unlink()
    mock_ingestor.reset_mock()
    with patch.object(GraphUpdater, "_existing_module_paths", return_value=frozenset()):
        _updater(r2, mock_ingestor, exclude_paths=excl).run()
    assert "module_a.py" not in _deleted_module_paths(mock_ingestor)

    # Empty query still writes stamp.
    r3 = _make_excludable_project(tmp_path / "c3")
    mock_ingestor.fetch_all.side_effect = None
    mock_ingestor.fetch_all.return_value = []
    _updater(r3, mock_ingestor).run()
    stamp3 = state_file(r3, cs.EXCLUSION_STATE_FILENAME)
    prev3 = stamp3.read_text(encoding="utf-8")
    mock_ingestor.reset_mock()
    _updater(r3, mock_ingestor, exclude_paths=excl).run()
    assert _module_path_queries(mock_ingestor) == 1
    assert stamp3.read_text(encoding="utf-8") != prev3

    # 3. _exclusion_match memo resets per run in both directions (False->True and True->False).
    r4 = _make_excludable_project(tmp_path / "c4")
    _updater(r4, mock_ingestor).run()
    stamp4 = state_file(r4, cs.EXCLUSION_STATE_FILENAME)
    stamp4.unlink()
    reused = _updater(r4, mock_ingestor)
    mock_ingestor.reset_mock()
    reused.run()
    assert reused._exclusion_match is False
    assert _module_path_queries(mock_ingestor) == 1
    mock_ingestor.reset_mock()
    reused.run()
    assert reused._exclusion_match is True
    assert reused.skipped_because_in_sync is True
    assert _module_path_queries(mock_ingestor) == 0
    stamp4.write_text(
        json.dumps({"exclude": ["module_a.py"], "unignore": []}), encoding="utf-8"
    )
    mock_ingestor.reset_mock()
    reused.run()
    assert reused._exclusion_match is False
    assert _module_path_queries(mock_ingestor) == 1


def test_graph_only_delete_order_parse_failure_and_pre_parse_failure(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    # 1. Graph-only module deleted before first parse.
    r1 = _make_py_project(tmp_path / "g1")
    mock_ingestor.fetch_all.side_effect = lambda q, p=None: (
        [
            {cs.KEY_PATH: "module_a.py"},
            {cs.KEY_PATH: "module_b.py"},
            {cs.KEY_PATH: "module_c.py"},
        ]
        if q == cs.CYPHER_PROJECT_MODULE_PATHS
        else []
    )
    u1 = _updater(r1, mock_ingestor)
    deleted_first: list[set[str]] = []
    real_parse = u1._process_single_file
    u1._process_single_file = lambda *a, **k: (  # type: ignore[method-assign]
        deleted_first.append(_deleted_module_paths(mock_ingestor))
        if not deleted_first
        else None,
        real_parse(*a, **k),
    )
    u1.run()
    assert deleted_first
    assert "module_c.py" in deleted_first[0]
    assert _deleted_module_counts(mock_ingestor)["module_c.py"] == 1
    mock_ingestor.fetch_all.side_effect = None

    # 2. Parse failure still rebuilds remaining changed modules & re-raises.
    r2 = _make_py_project(tmp_path / "g2")
    _updater(r2, mock_ingestor).run()
    mtime2 = state_file(r2, cs.HASH_CACHE_FILENAME).stat().st_mtime
    for name in ("module_a.py", "module_b.py"):
        p = r2 / name
        p.write_text(p.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        os.utime(p, (mtime2 + 1, mtime2 + 1))
    mock_ingestor.reset_mock()
    u2 = _updater(r2, mock_ingestor)
    real_p2 = u2._process_single_file
    parsed: list[str] = []

    def flaky(filepath: Path, *a: object, **k: object) -> None:
        if filepath.name == "module_a.py":
            raise RuntimeError("parse died")
        parsed.append(filepath.name)
        real_p2(filepath, *a, **k)

    u2._process_single_file = flaky  # type: ignore[method-assign]
    errs: list[str] = []
    sink = logger.add(lambda m: errs.append(str(m)), level="ERROR")
    try:
        with pytest.raises(RuntimeError, match="parse died"):
            u2.run()
    finally:
        logger.remove(sink)
    assert {"module_a.py", "module_b.py"} <= _deleted_module_paths(mock_ingestor)
    assert "module_b.py" in parsed
    assert any("module_a.py" in line and "parse died" in line for line in errs)

    # 3. Pre-parse failure leaves old subtrees in place.
    r3 = _make_py_project(tmp_path / "g3")
    _updater(r3, mock_ingestor).run()
    p3 = r3 / "module_a.py"
    p3.write_text(p3.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    os.utime(p3, (state_file(r3, cs.HASH_CACHE_FILENAME).stat().st_mtime + 1,) * 2)
    mock_ingestor.reset_mock()
    u3 = _updater(r3, mock_ingestor)
    with (
        patch.object(
            u3, "_pre_parse_changed_files", side_effect=RuntimeError("pre fail")
        ),
        pytest.raises(RuntimeError, match="pre fail"),
    ):
        u3.run()
    assert _deleted_module_paths(mock_ingestor) == set()


def test_hash_cache_publish_symlink_safety_across_platforms(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Planted symlink at legacy pid temp path is ignored; temp names are unpredictable.
    cache_path = tmp_path / "cache.json"
    victim = tmp_path / "victim.txt"
    victim.write_text("precious\n", encoding="utf-8")
    before_mtime = victim.stat().st_mtime
    cache_path.with_name(f"{cache_path.name}.{os.getpid()}.tmp").symlink_to(victim)
    assert graph_updater_module._publish_hash_cache(
        cache_path, {"a.py": "deadbeef"}, None
    )
    assert victim.read_text(encoding="utf-8") == "precious\n"
    assert json.loads(cache_path.read_text(encoding="utf-8")) == {"a.py": "deadbeef"}

    seen_tmps: set[str] = set()
    real_open = os.open

    def _rec(path: object, flags: int, mode: int = 0o777, **kw: object) -> int:
        name = os.fspath(path)  # type: ignore[arg-type]
        if isinstance(name, str) and name.endswith(".tmp"):
            seen_tmps.add(os.path.basename(name))
        return real_open(path, flags, mode, **kw)  # type: ignore[arg-type]

    with patch.object(os, "open", _rec):
        for _ in range(2):
            graph_updater_module._publish_hash_cache(cache_path, {"a.py": "x"}, None)
    assert len(seen_tmps) == 2

    real_exc = graph_updater_module._open_exclusive_temp

    def _swap(path: Path) -> tuple[int, str]:
        fd, name = real_exc(path)
        os.unlink(name)
        os.symlink(victim, name)
        return fd, name

    # 2. Swapped symlink refused on default fd branch.
    c_fd = tmp_path / "fd.json"
    with monkeypatch.context() as mp:
        mp.setattr(graph_updater_module, "_open_exclusive_temp", _swap)
        assert not graph_updater_module._publish_hash_cache(
            c_fd, {"a.py": "x"}, 1_000_000.0
        )
    assert victim.stat().st_mtime == before_mtime
    assert not c_fd.is_symlink()

    # 3. Path-stamp fallback branch (no supports_fd) stamps normally and refuses swap.
    with monkeypatch.context() as mp:
        mp.setattr(
            os, "supports_fd", frozenset(x for x in os.supports_fd if x is not os.utime)
        )
        c_p1 = tmp_path / "p1.json"
        assert graph_updater_module._publish_hash_cache(
            c_p1, {"a.py": "x"}, 1_000_000.0
        )
        assert int(c_p1.stat().st_mtime) == 1_000_000
        mp.setattr(graph_updater_module, "_open_exclusive_temp", _swap)
        assert not graph_updater_module._publish_hash_cache(
            tmp_path / "p2.json", {"a.py": "y"}, 2_000_000.0
        )
        assert victim.stat().st_mtime == before_mtime

    # 4. Windows branch (neither fd nor follow_symlinks) stamps normally and refuses swap.
    with monkeypatch.context() as mp:
        mp.setattr(
            os, "supports_fd", frozenset(x for x in os.supports_fd if x is not os.utime)
        )
        mp.setattr(
            os,
            "supports_follow_symlinks",
            frozenset(x for x in os.supports_follow_symlinks if x is not os.utime),
        )
        mp.setattr(graph_updater_module, "_WINDOWS", True)
        c_w1 = tmp_path / "w1.json"
        assert graph_updater_module._publish_hash_cache(
            c_w1, {"a.py": "x"}, 1_000_000.0
        )
        assert int(c_w1.stat().st_mtime) == 1_000_000
        mp.setattr(graph_updater_module, "_open_exclusive_temp", _swap)
        assert not graph_updater_module._publish_hash_cache(
            tmp_path / "w2.json", {"a.py": "y"}, 2_000_000.0
        )
        assert victim.stat().st_mtime == before_mtime
        assert not (tmp_path / "w2.json").exists()

    # 5. Non-Windows without safe stamp declines stamped publish but allows unstamped.
    with monkeypatch.context() as mp:
        mp.setattr(graph_updater_module, "_WINDOWS", False)
        stamps: list[tuple] = []
        mp.setattr(
            graph_updater_module.os, "utime", lambda *a, **k: stamps.append((a, k))
        )
        c_u1 = tmp_path / "u1.json"
        c_u1.write_text('{"kept.py": "old"}', encoding="utf-8")
        assert not graph_updater_module._publish_hash_cache(
            c_u1, {"a.py": "x"}, 1_000_000.0
        )
        assert json.loads(c_u1.read_text(encoding="utf-8")) == {"kept.py": "old"}
        assert stamps == []
        assert graph_updater_module._publish_hash_cache(
            tmp_path / "u2.json", {"a.py": "z"}, None
        )
