# A file the run could not read was left out of the hash cache, and the
# run still published the directory stamps, so the next run's in-sync fast
# path reported nothing to do and the file was never retried until its
# directory changed (issue #1983). The cache now carries an unreadable mark
# for it: the in-sync check refuses on the mark, the pass hashes the file
# whatever its mtime, and a KNOWN file is re-parsed with its old subtree
# deleted first rather than as a new file.
from __future__ import annotations

import errno
import os
from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag import graph_updater as gu
from codebase_rag.checkout_state import state_file
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from evals.cgr_graph import _StatefulIngestor


def _updater(root: Path, store: _StatefulIngestor) -> GraphUpdater:
    # The derived project name: a NAMED project never took the fast path
    # on this base, which is issue #1981, not this one.
    parsers, queries = load_parsers()
    return GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
    )


def _refuse_file_changes(monkeypatch: pytest.MonkeyPatch, target_key: str) -> object:
    from codebase_rag import engine_frame

    real = engine_frame.frame_changes

    def refusing(
        baseline: engine_frame.ChangeBaseline,
        inputs: engine_frame.StateInputs,
        single: tuple[Path, str | None] | None,
        graph_paths: frozenset[str] | None,
    ) -> engine_frame.FileChanges | None:
        found = real(baseline, inputs, single, graph_paths)
        assert found is not None
        hashes = tuple(
            (k, cs.HASH_CACHE_UNREADABLE if k == target_key else v)
            for k, v in found.hashes
        )
        if not any(k == target_key for k, _ in hashes):
            hashes = (*hashes, (target_key, cs.HASH_CACHE_UNREADABLE))
        return found._replace(
            hashes=hashes,
            unreadable=tuple(sorted({*found.unreadable, target_key})),
            current=found.current - {target_key},
            changed=tuple((k, n) for k, n in found.changed if k != target_key),
        )

    monkeypatch.setattr(engine_frame, "frame_changes", refusing)
    return real


def test_an_unreadable_file_is_retried_by_the_next_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from codebase_rag import engine_frame

    root = tmp_path / "proj"
    root.mkdir()
    (root / "a.py").write_text("def a():\n    return 1\n")
    # In a SUBDIRECTORY: the repository root's mtime moves whenever the
    # cache stamps are written into it, so a root-level file absent from the
    # cache is re-diffed regardless; a subdirectory's mtime does not move.
    (root / "pkg").mkdir()
    (root / "pkg" / "__init__.py").write_text("")
    (root / "pkg" / "b.py").write_text("def b():\n    return 2\n")
    store = _StatefulIngestor()

    # Portable unreadability: the read of `b.py` fails on this run only.
    real = _refuse_file_changes(monkeypatch, "pkg/b.py")
    first = _updater(root, store)
    first.run(force=True)
    assert first._reparsed_file_keys == {"a.py", "pkg/__init__.py"}
    monkeypatch.setattr(engine_frame, "frame_changes", real)

    second = _updater(root, store)
    assert second._is_already_in_sync() is False
    second.run()
    assert second._reparsed_file_keys == {"pkg/b.py"}
    assert any(
        label == "Function" and str(uid).endswith(".b.b") for label, uid in store.nodes
    )

    third = _updater(root, store)
    assert third._is_already_in_sync() is True


def test_a_run_that_reads_every_file_keeps_the_fast_path(tmp_path: Path) -> None:
    """The control: with nothing unreadable the directory stamp is written
    and the next run is in sync."""
    root = tmp_path / "proj"
    root.mkdir()
    (root / "a.py").write_text("def a():\n    return 1\n")
    store = _StatefulIngestor()
    _updater(root, store).run(force=True)
    assert _updater(root, store)._is_already_in_sync() is True


def test_a_file_that_becomes_unreadable_after_a_healthy_run_is_retried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The common shape: a healthy run wrote the directory stamp, then a
    file is edited and its read fails on the next sync. Merely withholding
    the stamp would leave the healthy run's stamp on disk and the fast path
    would fire on it (local review); the stamp is cleared instead, so the
    run after walks the tree and parses the file."""
    from codebase_rag import engine_frame

    root = tmp_path / "proj"
    root.mkdir()
    (root / "a.py").write_text("def a():\n    return 1\n")
    (root / "pkg").mkdir()
    (root / "pkg" / "__init__.py").write_text("")
    (root / "pkg" / "b.py").write_text("def b():\n    return 2\n")
    store = _StatefulIngestor()
    _updater(root, store).run(force=True)
    assert _updater(root, store)._is_already_in_sync() is True

    cache_mtime = state_file(root, cs.HASH_CACHE_FILENAME).stat().st_mtime
    edited = root / "pkg" / "b.py"
    edited.write_text("def b():\n    return 3\n")
    os.utime(edited, (cache_mtime + 1, cache_mtime + 1))
    real = _refuse_file_changes(monkeypatch, "pkg/b.py")
    unreadable_run = _updater(root, store)
    unreadable_run.run()
    assert "pkg/b.py" not in unreadable_run._reparsed_file_keys
    monkeypatch.setattr(engine_frame, "frame_changes", real)

    retry = _updater(root, store)
    assert retry._is_already_in_sync() is False
    retry.run()
    assert retry._reparsed_file_keys == {"pkg/b.py"}
    assert _updater(root, store)._is_already_in_sync() is True


def test_a_symbol_renamed_while_unreadable_leaves_no_stale_entity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A previously cached file that becomes readable again must not be
    treated as NEW: it would skip the delete-before-reparse and keep the
    old symbol beside the renamed one (bot review on PR #1993). The cache
    carries the unreadable mark, so the retry is a known-file re-parse."""
    import json

    from codebase_rag import engine_frame

    root = tmp_path / "proj"
    root.mkdir()
    (root / "a.py").write_text("def a():\n    return 1\n")
    (root / "pkg").mkdir()
    (root / "pkg" / "__init__.py").write_text("")
    (root / "pkg" / "b.py").write_text("def old_name():\n    return 2\n")
    store = _StatefulIngestor()
    _updater(root, store).run(force=True)
    project = next(uid for label, uid in store.nodes if label == "Project")
    assert ("Function", f"{project}.pkg.b.old_name") in store.nodes

    cache_mtime = state_file(root, cs.HASH_CACHE_FILENAME).stat().st_mtime
    edited = root / "pkg" / "b.py"
    edited.write_text("def new_name():\n    return 2\n")
    os.utime(edited, (cache_mtime + 1, cache_mtime + 1))
    real = _refuse_file_changes(monkeypatch, "pkg/b.py")
    _updater(root, store).run()
    cache = json.loads(state_file(root, cs.HASH_CACHE_FILENAME).read_text())
    assert cache["pkg/b.py"] == cs.HASH_CACHE_UNREADABLE
    monkeypatch.setattr(engine_frame, "frame_changes", real)

    retry = _updater(root, store)
    assert retry._is_already_in_sync() is False
    retry.run()
    assert retry._reparsed_file_keys == {"pkg/b.py"}
    assert ("Function", f"{project}.pkg.b.new_name") in store.nodes
    assert ("Function", f"{project}.pkg.b.old_name") not in store.nodes
    assert _updater(root, store)._is_already_in_sync() is True


def test_only_a_gone_path_escapes_the_mark(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A vanished path and a broken symlink are gone; a file that exists but
    cannot be reached is not, even when `exists()` says so (bot review on
    PR #1993): the mark must survive a permission failure on the file or
    its directory."""
    present = tmp_path / "present.py"
    present.write_text("x = 1\n")
    assert gu._vanished(tmp_path / "missing.py") is True
    link = tmp_path / "dangling.py"
    try:
        link.symlink_to(tmp_path / "nowhere.py")
    except OSError:  # Windows without symlink privileges: the rest still holds.
        pytest.skip("symlinks need privileges on this host")
    assert gu._vanished(link) is True
    assert gu._vanished(present) is False
    # `exists()` reading False for a reachable path must not count as gone.
    monkeypatch.setattr(Path, "exists", lambda self: False)
    assert gu._vanished(present) is False
    assert gu._vanished(link) is True


def test_a_link_with_no_target_at_all_is_gone(tmp_path: Path) -> None:
    """A symlink cycle (ELOOP) and a target path through a regular file
    (ENOTDIR) have no target any more than a dangling link does: both are
    gone, so neither is marked unreadable and retried on every run (bot
    review on PR #1993)."""
    cycle = tmp_path / "cycle.py"
    try:
        cycle.symlink_to(cycle)
    except OSError:
        pytest.skip("symlinks need privileges on this host")
    regular = tmp_path / "regular.py"
    regular.write_text("x = 1\n")
    through_a_file = tmp_path / "through.py"
    through_a_file.symlink_to(regular / "child.py")
    assert gu._vanished(cycle) is True
    assert gu._vanished(through_a_file) is True


def test_a_path_under_a_directory_now_a_file_is_gone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`pkg/module.py` after `pkg/` was replaced by a regular file: `lstat`
    raises ENOTDIR (POSIX), and the path can never exist again. Reading it
    as unreachable kept its subtree through every orphan prune (bot review
    on PR #1993). A permission failure on the same lookup stays unreachable."""
    (tmp_path / "pkg").write_text("not a directory\n")
    under_a_file = tmp_path / "pkg" / "module.py"
    assert gu._vanished(under_a_file) is True

    present = tmp_path / "present.py"
    present.write_text("x = 1\n")
    real_lstat = os.lstat

    def denied(path, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003, ANN202
        if Path(str(path)) == present:
            raise PermissionError(errno.EACCES, "Permission denied", str(path))
        return real_lstat(path, *args, **kwargs)

    monkeypatch.setattr(gu.os, "lstat", denied)
    assert gu._vanished(present) is False


def test_a_windows_reparse_loop_is_gone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Windows reports a symlink cycle as ERROR_CANT_RESOLVE_FILENAME (1921)
    mapped to EINVAL, not ELOOP; the Windows runner skips the real-cycle
    test, so the shape is raised here (bot review on PR #1993)."""
    target = tmp_path / "target.py"
    target.write_text("x = 1\n")
    link = tmp_path / "link.py"
    try:
        link.symlink_to(target)
    except OSError:
        pytest.skip("symlinks need privileges on this host")
    real_stat = os.stat

    winerror: int | None = 1921

    def unresolvable(path, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003, ANN202
        if Path(str(path)) == link and kwargs.get("follow_symlinks", True) is not False:
            exc = OSError(errno.EINVAL, "cannot resolve", str(path))
            if winerror is not None:
                exc.winerror = winerror  # type: ignore[attr-defined]
            raise exc
        return real_stat(path, *args, **kwargs)

    monkeypatch.setattr(gu.os, "stat", unresolvable)
    assert gu._vanished(link) is True
    # Any other EINVAL is still "unreadable", not gone.
    winerror = None
    assert gu._vanished(link) is False


def test_a_link_whose_target_cannot_be_reached_is_not_gone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A symlink to a target whose metadata lookup fails with a permission
    error is unreadable, not vanished: the mark must be recorded and the
    run must not raise (bot review on PR #1993)."""
    target = tmp_path / "target.py"
    target.write_text("x = 1\n")
    link = tmp_path / "link.py"
    try:
        link.symlink_to(target)
    except OSError:
        pytest.skip("symlinks need privileges on this host")
    real_stat = os.stat

    def denied(path, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003, ANN202
        if Path(str(path)) == link and kwargs.get("follow_symlinks", True) is not False:
            raise PermissionError(13, "Permission denied", str(path))
        return real_stat(path, *args, **kwargs)

    monkeypatch.setattr(gu.os, "stat", denied)
    assert gu._vanished(link) is False


def test_the_orphan_prune_does_not_raise_on_an_unreachable_link(
    tmp_path: Path,
) -> None:
    """The prune asked `Path.exists()`, which since 3.12 RE-RAISES a
    PermissionError instead of reading it as absence.

    A link whose target sits behind an unreadable directory therefore
    aborted the whole run at the prune -- after the unreadable branch had
    marked the file for retry but before that marker could commit, so the
    retry this change adds never landed (bot review on PR #1993).

    Drives the PREDICATE, not the prune: reaching that line end to end
    needs a link the structure walk itself can stat, and `is_dir()` in
    `structure_processor` raises on this shape first. So this pins the
    contract the prune depends on -- answer for every shape, never raise.
    Whether `exists()` itself raises depends on the interpreter (3.14 reads
    every OSError as False), so the precondition is checked with `os.stat`,
    which raises on every version when the target really is unreachable.
    """
    secret = tmp_path / "secret"
    secret.mkdir()
    (secret / "t.py").write_text("x = 1\n", encoding="utf-8")
    link = tmp_path / "link.py"
    link.symlink_to(secret / "t.py")
    absent = tmp_path / "gone.py"
    present = tmp_path / "real.py"
    present.write_text("y = 1\n", encoding="utf-8")

    os.chmod(secret, 0o000)
    try:
        # The precondition: the target really is unreachable, so the
        # assertions below are not passing on a fixture that never had the
        # problem. Root, and Windows ACLs, ignore the mode bits.
        try:
            os.stat(link)
        except PermissionError:
            pass
        else:
            pytest.skip("the mode bits do not block access on this host")
        # The predicate the prune uses must ANSWER for all three, never raise.
        assert gu._vanished(link) is False
        assert gu._vanished(absent) is True
        assert gu._vanished(present) is False
    finally:
        os.chmod(secret, 0o755)


def test_read_error_after_rust_hash_keeps_old_definitions_and_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A transient OSError when Python reads a changed file after Rust hashed
    it must not parse empty bytes, erase the old definitions, or publish
    Rust's hash (#3766 review)."""
    import json

    root = tmp_path / "proj"
    root.mkdir()
    (root / "a.py").write_text("def a():\n    return 1\n", encoding="utf-8")
    (root / "pkg").mkdir()
    (root / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    target = root / "pkg" / "b.py"
    target.write_text("def old_name():\n    return 2\n", encoding="utf-8")
    store = _StatefulIngestor()
    _updater(root, store).run(force=True)
    project = next(uid for label, uid in store.nodes if label == "Project")
    assert ("Function", f"{project}.pkg.b.old_name") in store.nodes

    cache_mtime = state_file(root, cs.HASH_CACHE_FILENAME).stat().st_mtime
    target.write_text("def new_name():\n    return 3\n", encoding="utf-8")
    os.utime(target, (cache_mtime + 1, cache_mtime + 1))

    real_read_bytes = gu.read_checkout_bytes

    def flaky_read_bytes(
        read_root: Path, path: Path | str, *args: object, **kwargs: object
    ) -> bytes:
        if Path(path) == target:
            raise PermissionError(errno.EACCES, "transient read error", str(path))
        return real_read_bytes(read_root, path, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(gu, "read_checkout_bytes", flaky_read_bytes)
    failed_run = _updater(root, store)
    failed_run.run()
    monkeypatch.setattr(gu, "read_checkout_bytes", real_read_bytes)

    assert "pkg/b.py" not in failed_run._reparsed_file_keys
    assert ("Function", f"{project}.pkg.b.old_name") in store.nodes
    cache = json.loads(state_file(root, cs.HASH_CACHE_FILENAME).read_text())
    assert cache["pkg/b.py"] == cs.HASH_CACHE_UNREADABLE

    retry = _updater(root, store)
    assert retry._is_already_in_sync() is False
    retry.run()
    assert retry._reparsed_file_keys == {"pkg/b.py"}
    assert ("Function", f"{project}.pkg.b.new_name") in store.nodes
    assert ("Function", f"{project}.pkg.b.old_name") not in store.nodes
    assert _updater(root, store)._is_already_in_sync() is True


def test_published_hash_matches_the_bytes_parsed_after_rust_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If a changed file is overwritten between Rust hashing and Python
    reading, the published hash matches the snapshot Python actually parsed."""
    import hashlib
    import json

    root = tmp_path / "proj"
    root.mkdir()
    (root / "a.py").write_text("def a():\n    return 1\n", encoding="utf-8")
    target = root / "b.py"
    target.write_text("def v1():\n    return 1\n", encoding="utf-8")
    store = _StatefulIngestor()
    _updater(root, store).run(force=True)
    project = next(uid for label, uid in store.nodes if label == "Project")

    cache_mtime = state_file(root, cs.HASH_CACHE_FILENAME).stat().st_mtime
    target.write_text("def v2():\n    return 2\n", encoding="utf-8")
    os.utime(target, (cache_mtime + 1, cache_mtime + 1))

    v3 = b"def v3():\n    return 3\n"
    real_read_bytes = gu.read_checkout_bytes
    rewritten = False

    def racing_read_bytes(
        read_root: Path, path: Path | str, *args: object, **kwargs: object
    ) -> bytes:
        nonlocal rewritten
        if Path(path) == target and not rewritten:
            rewritten = True
            target.write_bytes(v3)
        return real_read_bytes(read_root, path, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(gu, "read_checkout_bytes", racing_read_bytes)
    _updater(root, store).run()
    monkeypatch.setattr(gu, "read_checkout_bytes", real_read_bytes)

    assert ("Function", f"{project}.b.v3") in store.nodes
    assert ("Function", f"{project}.b.v2") not in store.nodes
    cache = json.loads(state_file(root, cs.HASH_CACHE_FILENAME).read_text())
    assert cache["b.py"] == hashlib.md5(v3, usedforsecurity=False).hexdigest()


def test_file_row_settlement_failure_preserves_existing_subtrees_and_edges(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If `require_file_rows` raises during Pass 2, stale subtrees must not
    have been deleted yet so existing nodes and inbound edges survive."""
    from codebase_rag import engine_frame

    root = tmp_path / "proj"
    root.mkdir()
    target = root / "a.py"
    target.write_text("def helper():\n    return 1\n", encoding="utf-8")
    (root / "b.py").write_text(
        "from a import helper\n\ndef caller():\n    return helper()\n",
        encoding="utf-8",
    )
    store = _StatefulIngestor()
    _updater(root, store).run(force=True)
    project = next(uid for label, uid in store.nodes if label == "Project")
    helper_qn = f"{project}.a.helper"
    caller_qn = f"{project}.b.caller"
    assert ("Function", helper_qn) in store.nodes
    assert ("Function", caller_qn, "CALLS", "Function", helper_qn) in store.edges

    cache_mtime = state_file(root, cs.HASH_CACHE_FILENAME).stat().st_mtime
    target.write_text("def helper():\n    return 2\n", encoding="utf-8")
    os.utime(target, (cache_mtime + 1, cache_mtime + 1))

    def boom(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError("file rows unavailable")

    monkeypatch.setattr(engine_frame, "require_file_rows", boom)
    failing = _updater(root, store)
    with pytest.raises(RuntimeError, match="file rows unavailable"):
        failing.run()

    assert ("Function", helper_qn) in store.nodes
    assert ("Function", caller_qn, "CALLS", "Function", helper_qn) in store.edges


def test_late_directory_created_before_change_walk_is_deferred_and_indexed_next_sync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A directory and file created after Pass 1 / discovery but before
    `require_changes` must not be committed without a Folder node; the initial
    snapshot's changes still index now, and the next sync picks up the new
    directory and file cleanly."""
    import json

    from codebase_rag import engine_frame

    root = tmp_path / "proj"
    root.mkdir()
    target = root / "a.py"
    target.write_text("def v1():\n    return 1\n", encoding="utf-8")
    store = _StatefulIngestor()
    _updater(root, store).run(force=True)
    project = next(uid for label, uid in store.nodes if label == "Project")

    cache_mtime = state_file(root, cs.HASH_CACHE_FILENAME).stat().st_mtime
    target.write_text("def v2():\n    return 2\n", encoding="utf-8")
    os.utime(target, (cache_mtime + 1, cache_mtime + 1))

    real_changes = engine_frame.require_changes
    created = False

    def create_late_dir_then_changes(
        baseline: engine_frame.ChangeBaseline,
        inputs: engine_frame.StateInputs,
        single: tuple[Path, str | None] | None,
        graph_paths: frozenset[str] | None,
    ) -> engine_frame.FileChanges:
        nonlocal created
        if not created:
            created = True
            late_dir = root / "late"
            late_dir.mkdir()
            (late_dir / "new.py").write_text(
                "def late_fn():\n    return 9\n", encoding="utf-8"
            )
        return real_changes(baseline, inputs, single, graph_paths)

    monkeypatch.setattr(engine_frame, "require_changes", create_late_dir_then_changes)
    _updater(root, store).run()
    monkeypatch.setattr(engine_frame, "require_changes", real_changes)

    assert created
    assert ("Function", f"{project}.a.v2") in store.nodes
    assert ("Function", f"{project}.late.new.late_fn") not in store.nodes
    cache = json.loads(state_file(root, cs.HASH_CACHE_FILENAME).read_text())
    assert "late/new.py" not in cache

    successor = _updater(root, store)
    assert successor._is_already_in_sync() is False
    successor.run()
    assert ("Function", f"{project}.late.new.late_fn") in store.nodes
    assert any(
        label == "Folder" and str(uid).endswith("/late") for label, uid in store.nodes
    )
    assert _updater(root, store)._is_already_in_sync() is True


def test_late_directory_before_discovery_is_not_requeued_by_flux_siblings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A directory appearing after Pass 1 but before discovery must also stay
    out of `eligible_files` / `eligible_by_key`, so `_flux_siblings` cannot
    queue its files back into the run without a Folder node or saved hash."""
    import json

    root = tmp_path / "proj"
    root.mkdir()
    target = root / "a.py"
    target.write_text("def v1():\n    return 1\n", encoding="utf-8")
    store = _StatefulIngestor()
    _updater(root, store).run(force=True)
    project = next(uid for label, uid in store.nodes if label == "Project")

    cache_mtime = state_file(root, cs.HASH_CACHE_FILENAME).stat().st_mtime
    target.write_text("def v2():\n    return 2\n", encoding="utf-8")
    os.utime(target, (cache_mtime + 1, cache_mtime + 1))

    real_collect = GraphUpdater._collect_eligible_files
    created = False

    def create_late_before_collect(self: GraphUpdater) -> list[tuple[Path, str]]:
        nonlocal created
        if not created:
            created = True
            late_dir = root / "late"
            late_dir.mkdir()
            (late_dir / "mod.py").write_text(
                "def late_fn():\n    return 9\n", encoding="utf-8"
            )
            (late_dir / "mod.pyi").write_text(
                "def late_fn() -> int: ...\n", encoding="utf-8"
            )
        return real_collect(self)

    monkeypatch.setattr(
        GraphUpdater, "_collect_eligible_files", create_late_before_collect
    )
    run2 = _updater(root, store)
    run2.run()
    monkeypatch.setattr(GraphUpdater, "_collect_eligible_files", real_collect)

    assert created
    assert ("Function", f"{project}.a.v2") in store.nodes
    assert "late/mod.py" not in run2._reparsed_file_keys
    assert ("Function", f"{project}.late.mod.late_fn") not in store.nodes
    cache = json.loads(state_file(root, cs.HASH_CACHE_FILENAME).read_text())
    assert "late/mod.py" not in cache

    successor = _updater(root, store)
    assert successor._is_already_in_sync() is False
    successor.run()
    assert ("Function", f"{project}.late.mod.late_fn") in store.nodes
    assert any(
        label == "Folder" and str(uid).endswith("/late") for label, uid in store.nodes
    )
    assert _updater(root, store)._is_already_in_sync() is True


def test_forced_rebuild_deferring_indexed_file_keeps_retry_mark(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On a forced rebuild (`old_hashes` empty), a file already present in the
    graph that is absent during discovery and reappears before `require_changes`
    must keep `HASH_CACHE_UNREADABLE` so the next sync deletes its old subtree
    before indexing renamed definitions."""
    import json

    from codebase_rag import engine_frame

    root = tmp_path / "proj"
    root.mkdir()
    target = root / "a.py"
    target.write_text("def old_fn():\n    return 1\n", encoding="utf-8")
    (root / "b.py").write_text("def b():\n    return 2\n", encoding="utf-8")
    store = _StatefulIngestor()
    _updater(root, store).run(force=True)
    project = next(uid for label, uid in store.nodes if label == "Project")
    assert ("Function", f"{project}.a.old_fn") in store.nodes

    target.unlink()
    real_changes = engine_frame.require_changes
    restored = False

    def restore_before_changes(
        baseline: engine_frame.ChangeBaseline,
        inputs: engine_frame.StateInputs,
        single: tuple[Path, str | None] | None,
        graph_paths: frozenset[str] | None,
    ) -> engine_frame.FileChanges:
        nonlocal restored
        if not restored:
            restored = True
            target.write_text("def new_fn():\n    return 3\n", encoding="utf-8")
        return real_changes(baseline, inputs, single, graph_paths)

    monkeypatch.setattr(engine_frame, "require_changes", restore_before_changes)
    _updater(root, store).run(force=True)
    monkeypatch.setattr(engine_frame, "require_changes", real_changes)

    assert restored
    cache = json.loads(state_file(root, cs.HASH_CACHE_FILENAME).read_text())
    assert cache.get("a.py") == cs.HASH_CACHE_UNREADABLE

    successor = _updater(root, store)
    assert successor._is_already_in_sync() is False
    successor.run()
    assert ("Function", f"{project}.a.new_fn") in store.nodes
    assert ("Function", f"{project}.a.old_fn") not in store.nodes


def test_scoped_reingest_file_row_failure_preserves_existing_subtrees_and_edges(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If `require_file_rows` raises during scoped `reingest`, stale subtrees
    and inbound edges must not have been deleted yet so a subsequent reingest
    restores them cleanly (CodeRabbit, PR #3866)."""
    from codebase_rag import engine_frame

    root = tmp_path / "proj"
    root.mkdir()
    target = root / "a.py"
    target.write_text("def helper():\n    return 1\n", encoding="utf-8")
    (root / "b.py").write_text(
        "from a import helper\n\ndef caller():\n    return helper()\n",
        encoding="utf-8",
    )
    store = _StatefulIngestor()
    _updater(root, store).run(force=True)
    project = next(uid for label, uid in store.nodes if label == "Project")
    helper_qn = f"{project}.a.helper"
    caller_qn = f"{project}.b.caller"
    assert ("Function", helper_qn) in store.nodes
    assert ("Function", caller_qn, "CALLS", "Function", helper_qn) in store.edges

    target.write_text("def helper():\n    return 2\n", encoding="utf-8")
    real_file_rows = engine_frame.require_file_rows

    def boom(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError("scoped file rows unavailable")

    monkeypatch.setattr(engine_frame, "require_file_rows", boom)
    failing = _updater(root, store)
    with pytest.raises(RuntimeError, match="scoped file rows unavailable"):
        failing.reingest([target])

    assert ("Function", helper_qn) in store.nodes
    assert ("Function", caller_qn, "CALLS", "Function", helper_qn) in store.edges

    monkeypatch.setattr(engine_frame, "require_file_rows", real_file_rows)
    _updater(root, store).reingest([target])
    assert ("Function", helper_qn) in store.nodes
    assert ("Function", caller_qn, "CALLS", "Function", helper_qn) in store.edges


def test_reverse_snapshot_drift_does_not_reparse_and_delete_same_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cached file present during discovery, absent during `require_changes`,
    and restored before caller queuing must not be re-parsed in the same run
    that deletes its File row and drops its hash; the run deletes it cleanly
    and withholds dir_mtimes so the next sync indexes the restored file without
    leaving stale definitions (CodeRabbit, PR #3866)."""
    import json

    from codebase_rag import engine_frame

    root = tmp_path / "proj"
    root.mkdir()
    dep = root / "a.py"
    caller = root / "b.py"
    dep.write_text("def helper():\n    return 1\n", encoding="utf-8")
    caller.write_text(
        "from a import helper\n\ndef call():\n    return helper()\n\n"
        "def old_extra():\n    return 0\n",
        encoding="utf-8",
    )
    store = _StatefulIngestor()
    _updater(root, store).run(force=True)
    project = next(uid for label, uid in store.nodes if label == "Project")
    assert ("Function", f"{project}.b.call") in store.nodes
    assert ("Function", f"{project}.b.old_extra") in store.nodes

    cache_mtime = state_file(root, cs.HASH_CACHE_FILENAME).stat().st_mtime
    dep.write_text("def helper():\n    return 2\n", encoding="utf-8")
    os.utime(dep, (cache_mtime + 1, cache_mtime + 1))

    real_changes = engine_frame.require_changes
    simulated = False

    def hide_during_changes_then_restore(
        baseline: engine_frame.ChangeBaseline,
        inputs: engine_frame.StateInputs,
        single: tuple[Path, str | None] | None,
        graph_paths: frozenset[str] | None,
    ) -> engine_frame.FileChanges:
        nonlocal simulated
        if not simulated:
            simulated = True
            caller.unlink()
            result = real_changes(baseline, inputs, single, graph_paths)
            caller.write_text(
                "from a import helper\n\ndef call():\n    return helper()\n",
                encoding="utf-8",
            )
            os.utime(caller, (cache_mtime + 1, cache_mtime + 1))
            return result
        return real_changes(baseline, inputs, single, graph_paths)

    monkeypatch.setattr(
        engine_frame, "require_changes", hide_during_changes_then_restore
    )
    run2 = _updater(root, store)
    run2.run()
    monkeypatch.setattr(engine_frame, "require_changes", real_changes)

    assert simulated
    assert "b.py" not in run2._reparsed_file_keys
    assert ("Function", f"{project}.b.call") not in store.nodes
    assert ("Function", f"{project}.b.old_extra") not in store.nodes
    cache = json.loads(state_file(root, cs.HASH_CACHE_FILENAME).read_text())
    assert "b.py" not in cache

    successor = _updater(root, store)
    assert successor._is_already_in_sync() is False
    successor.run()
    assert ("Function", f"{project}.b.call") in store.nodes
    assert ("Function", f"{project}.b.old_extra") not in store.nodes
    assert (
        "Function",
        f"{project}.b.call",
        "CALLS",
        "Function",
        f"{project}.a.helper",
    ) in store.edges
    assert any(
        label == "File" and str(uid).endswith("/b.py") for label, uid in store.nodes
    )
    assert _updater(root, store)._is_already_in_sync() is True
