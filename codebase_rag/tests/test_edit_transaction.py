# Transactional multi-file edits (issue #1528): stage, verify, then apply all
# files or none; every applied transaction is recorded so it can be shown and
# undone. The acceptance criteria are byte-identity of the tree after a failed
# verification and atomic application (plus the combined diff) on success.
from __future__ import annotations

import base64
import hashlib
import importlib
import itertools
import json
import sys
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner

from codebase_rag import constants as cs
from codebase_rag.checkout_state import state_file
from codebase_rag.editing import (
    EditTransaction,
    StagedTree,
    TransactionConflict,
    TransactionError,
    VerificationResult,
    transaction,
    undo_last,
)
from codebase_rag.editing.cli import cli as edits_cli
from codebase_rag.editing.transaction import load_history
from codebase_rag.secure_files import ProjectFiles


def _tree_digest(root: Path) -> dict[str, str]:
    """path -> sha256 of every regular file, history file excluded."""
    digest: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.name not in cs.CGR_STATE_FILENAMES:
            digest[path.relative_to(root).as_posix()] = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
    return digest


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    (root / "pkg").mkdir(parents=True)
    (root / "pkg" / "a.py").write_bytes(b"def a():\n    return 1\n")
    (root / "pkg" / "b.py").write_bytes(b"def b():\n    return 2\n")
    (root / "README.md").write_bytes(b"# repo\n")
    (root / "node_modules").mkdir()
    (root / "node_modules" / "junk.js").write_bytes(b"x")
    return root


@pytest.fixture(autouse=True)
def _no_graph(monkeypatch: pytest.MonkeyPatch) -> None:
    # `cgr edits undo` re-ingests what it restores (issue #2515). These tests
    # are about the files, so the CLI must not reach whatever Memgraph the
    # machine runs; test_edits_undo_graph.py covers the graph side.
    def unreachable(batch_size: int) -> None:
        raise ConnectionError(batch_size)

    monkeypatch.setattr("codebase_rag.cli_runtime.connect_memgraph", unreachable)


# --- acceptance ----------------------------------------------------------------


def test_failed_verification_leaves_the_tree_byte_identical(repo: Path) -> None:
    before = _tree_digest(repo)
    tx = EditTransaction(repo)
    tx.stage("pkg/a.py", "def a():\n    return 10\n")
    tx.stage("pkg/new.py", "def n():\n    return 0\n")
    tx.stage("pkg/b.py", None)

    outcome = tx.commit(lambda tree: VerificationResult(False, "tests failed"))

    assert outcome.applied is False
    assert "tests failed" in outcome.message
    assert outcome.files == ("pkg/a.py", "pkg/b.py", "pkg/new.py")
    assert _tree_digest(repo) == before
    assert not state_file(repo, cs.EDIT_HISTORY_FILENAME).exists()


def test_successful_commit_applies_every_file_and_returns_the_diff(
    repo: Path,
) -> None:
    tx = EditTransaction(repo)
    tx.stage("pkg/a.py", "def a():\n    return 10\n")
    tx.stage("pkg/new.py", "def n():\n    return 0\n")
    tx.stage("pkg/b.py", None)

    outcome = tx.commit(lambda tree: True)

    assert outcome.applied is True
    assert outcome.files == ("pkg/a.py", "pkg/b.py", "pkg/new.py")
    assert (repo / "pkg" / "a.py").read_text() == "def a():\n    return 10\n"
    assert (repo / "pkg" / "new.py").read_text() == "def n():\n    return 0\n"
    assert not (repo / "pkg" / "b.py").exists()
    assert "--- a/pkg/a.py" in outcome.diff
    assert "+++ b/pkg/a.py" in outcome.diff
    assert "-    return 1\n+    return 10\n" in outcome.diff
    assert f"--- {cs.DIFF_DEV_NULL}\n+++ b/pkg/new.py" in outcome.diff
    assert f"--- a/pkg/b.py\n+++ {cs.DIFF_DEV_NULL}" in outcome.diff
    # No temp siblings left behind by the atomic writes.
    assert not list(repo.rglob(f"*{cs.TMP_EXTENSION}"))


# --- staging semantics --------------------------------------------------------


def test_staged_tree_reads_overlay_first_and_disk_second(repo: Path) -> None:
    tx = EditTransaction(repo)
    tx.stage("pkg/a.py", "changed\n")
    tx.stage("pkg/b.py", None)
    tree = tx.tree()
    assert tree.read("pkg/a.py") == b"changed\n"
    assert tree.read("pkg/b.py") is None
    assert tree.exists("pkg/b.py") is False
    assert tree.read("README.md") == b"# repo\n"
    assert tree.staged_paths() == ("pkg/a.py", "pkg/b.py")
    # The working tree is untouched until commit.
    assert (repo / "pkg" / "a.py").read_text() == "def a():\n    return 1\n"


def test_verifier_sees_the_staged_tree_and_can_run_a_tool(repo: Path) -> None:
    seen: dict[str, object] = {}

    def verify(tree: StagedTree) -> VerificationResult:
        seen["overlay"] = tree.read("pkg/a.py")
        seen["disk"] = (tree.root / "pkg" / "a.py").read_bytes()
        seen["root"] = tree.root
        return VerificationResult(True, "ok")

    tx = EditTransaction(repo)
    tx.stage("pkg/a.py", "verified\n")
    outcome = tx.commit(verify)
    assert outcome.applied
    assert seen["overlay"] == b"verified\n" == seen["disk"]
    assert not Path(str(seen["root"])).exists(), "staging copy removed after commit"


def test_paths_outside_the_repo_are_refused(repo: Path) -> None:
    tx = EditTransaction(repo)
    with pytest.raises(TransactionError):
        tx.stage("../escape.py", "x")
    with pytest.raises(TransactionError):
        tx.stage(repo.parent / "other.py", "x")
    with pytest.raises(TransactionError):
        tx.stage("pkg", "x")  # a directory


def test_a_file_changed_after_staging_makes_commit_refuse(repo: Path) -> None:
    tx = EditTransaction(repo)
    tx.stage("pkg/a.py", "mine\n")
    (repo / "pkg" / "a.py").write_bytes(b"someone else\n")
    before = _tree_digest(repo)
    with pytest.raises(TransactionConflict):
        tx.commit()
    assert _tree_digest(repo) == before


def test_context_manager_rolls_back_on_exception(repo: Path) -> None:
    holder: dict[str, EditTransaction] = {}

    def abort() -> None:
        with transaction(repo) as tx:
            holder["tx"] = tx
            tx.stage("pkg/a.py", "x\n")
            raise RuntimeError("abort")

    with pytest.raises(RuntimeError):
        abort()
    assert holder["tx"].staged == ()
    assert (repo / "pkg" / "a.py").read_text() == "def a():\n    return 1\n"


def test_a_write_failure_midway_restores_what_already_landed(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import importlib

    module = importlib.import_module("codebase_rag.editing.transaction")

    original = module._write_file
    calls: list[str] = []

    def flaky(
        files: ProjectFiles, path: Path, content: bytes | None, mode: int | None
    ) -> None:
        calls.append(path.name)
        if path.name == "b.py":
            raise OSError("disk full")
        original(files, path, content, mode)

    monkeypatch.setattr(module, "_write_file", flaky)
    before = _tree_digest(repo)
    tx = EditTransaction(repo)
    tx.stage("pkg/a.py", "changed\n")
    tx.stage("pkg/b.py", "changed\n")
    with pytest.raises(OSError):
        tx.commit()
    monkeypatch.setattr(module, "_write_file", original)
    assert calls[:2] == ["a.py", "b.py"]
    assert _tree_digest(repo) == before
    assert load_history(repo) == []


def test_an_edit_and_its_undo_keep_a_file_beside_the_edited_one(repo: Path) -> None:
    beside = repo / "pkg" / "a.py.tmp"
    beside.write_bytes(b"mine\n")
    before = _tree_digest(repo)
    tx = EditTransaction(repo)
    tx.stage("pkg/a.py", "changed\n")
    tx.commit()

    assert (repo / "pkg" / "a.py").read_text(encoding="utf-8") == "changed\n"
    assert beside.read_bytes() == b"mine\n"
    undo_last(repo)
    assert _tree_digest(repo) == before


# --- a folder replaced while the edit is written -----------------------------


def _link_folder(link: Path, target: Path) -> None:
    if sys.platform == "win32":
        import _winapi

        _winapi.CreateJunction(str(target), str(link))
    else:
        link.symlink_to(target, target_is_directory=True)


@pytest.fixture
def outside(tmp_path: Path) -> Path:
    folder = tmp_path / "outside"
    folder.mkdir()
    for name in ("a.py", "b.py", "a.py.tmp"):
        (folder / name).write_bytes(b"outside\n")
    return folder


def _swap_pkg_at_write(
    monkeypatch: pytest.MonkeyPatch, repo: Path, outside: Path, number: int
) -> None:
    """Point `pkg` outside the project once the `number`th path is checked."""
    module = importlib.import_module("codebase_rag.editing.transaction")
    original = module._write_file
    writes = itertools.count(1)

    def swapped(*args: Any) -> None:
        if next(writes) == number:
            (repo / "pkg").rename(repo / "moved")
            _link_folder(repo / "pkg", outside)
        original(*args)

    monkeypatch.setattr(module, "_write_file", swapped)


@pytest.mark.parametrize("content", ["changed\n", None])
def test_a_folder_swapped_after_the_check_sends_no_write_outside(
    repo: Path, outside: Path, monkeypatch: pytest.MonkeyPatch, content: str | None
) -> None:
    kept = _tree_digest(outside)
    tx = EditTransaction(repo)
    tx.stage("pkg/a.py", content)
    _swap_pkg_at_write(monkeypatch, repo, outside, 1)

    with pytest.raises(OSError):
        tx.commit()

    assert _tree_digest(outside) == kept
    assert (repo / "moved" / "a.py").read_bytes() == b"def a():\n    return 1\n"
    assert load_history(repo) == []


def test_a_folder_swapped_midway_sends_no_restore_outside(
    repo: Path, outside: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kept = _tree_digest(outside)
    tx = EditTransaction(repo)
    tx.stage("README.md", "changed\n")
    tx.stage("pkg/a.py", "changed\n")
    tx.stage("pkg/b.py", "changed\n")
    _swap_pkg_at_write(monkeypatch, repo, outside, 3)

    with pytest.raises(OSError):
        tx.commit()

    assert _tree_digest(outside) == kept
    # What can be put back is, and the edit stays on record for the rest.
    assert (repo / "README.md").read_bytes() == b"# repo\n"
    assert [entry[cs.EDIT_KEY_ID] for entry in load_history(repo)] == [
        tx.transaction_id
    ]


def test_a_root_replaced_after_staging_is_not_written_through(
    repo: Path, outside: Path
) -> None:
    (outside / "pkg").mkdir()
    (outside / "pkg" / "a.py").write_bytes(b"def a():\n    return 1\n")
    kept = _tree_digest(outside)
    tx = EditTransaction(repo)
    tx.stage("pkg/a.py", "changed\n")
    repo.rename(repo.with_name("saved"))
    _link_folder(repo, outside)

    with pytest.raises((OSError, TransactionError)):
        tx.commit()

    assert _tree_digest(outside) == kept


# --- history and undo ---------------------------------------------------------


def test_commit_records_the_patch_set_and_undo_reverses_it(repo: Path) -> None:
    original = _tree_digest(repo)
    tx = EditTransaction(repo)
    tx.stage("pkg/a.py", "v2\n")
    tx.stage("pkg/new.py", "new\n")
    tx.stage("pkg/b.py", None)
    outcome = tx.commit(lambda tree: VerificationResult(True, "12 tests passed"))

    entries = load_history(repo)
    assert [e[cs.EDIT_KEY_ID] for e in entries] == [outcome.transaction_id]
    entry = entries[0]
    assert [f[cs.KEY_PATH] for f in entry[cs.EDIT_KEY_FILES]] == [
        "pkg/a.py",
        "pkg/b.py",
        "pkg/new.py",
    ]
    assert entry[cs.EDIT_KEY_VERIFICATION] == {
        cs.EDIT_KEY_OK: True,
        cs.EDIT_KEY_MESSAGE: "12 tests passed",
    }

    undone = undo_last(repo)
    assert [u.applied for u in undone] == [True]
    assert undone[0].transaction_id == outcome.transaction_id
    assert _tree_digest(repo) == original
    assert load_history(repo) == []


class _Killed(BaseException):
    """The process ending: no `except Exception` recovery runs."""


def _kill_at_write(monkeypatch: pytest.MonkeyPatch, number: int) -> None:
    """Stop the process as it is about to replace its `number`th file."""
    module = importlib.import_module("codebase_rag.editing.transaction")
    original = module._write_file
    writes = itertools.count(1)

    def killed(
        files: ProjectFiles, path: Path, content: bytes | None, mode: int | None
    ) -> None:
        if next(writes) == number:
            raise _Killed
        original(files, path, content, mode)

    monkeypatch.setattr(module, "_write_file", killed)


_THREE_FILES = ("pkg/a.py", "pkg/b.py", "pkg/new.py")


def _three_file_edit(repo: Path) -> EditTransaction:
    tx = EditTransaction(repo)
    tx.stage("pkg/a.py", "v2\n")
    tx.stage("pkg/b.py", None)
    tx.stage("pkg/new.py", "new\n")
    return tx


@pytest.mark.parametrize("landed", [0, 1, 2])
def test_undo_restores_an_edit_killed_between_two_files(
    repo: Path, monkeypatch: pytest.MonkeyPatch, landed: int
) -> None:
    original = _tree_digest(repo)
    tx = _three_file_edit(repo)
    with monkeypatch.context() as patched:
        _kill_at_write(patched, landed + 1)
        with pytest.raises(_Killed):
            tx.commit()
    assert (_tree_digest(repo) == original) is (landed == 0)

    shown = CliRunner().invoke(edits_cli, ["show", "--repo-path", str(repo)])
    assert tx.transaction_id in shown.output
    assert "interrupted" in shown.output

    undone = undo_last(repo)
    assert [u.transaction_id for u in undone] == [tx.transaction_id]
    assert [(u.applied, u.files) for u in undone] == [(True, _THREE_FILES)]
    assert _tree_digest(repo) == original
    assert load_history(repo) == []


def test_an_undo_killed_between_two_files_is_finished_by_the_next(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = _tree_digest(repo)
    assert _three_file_edit(repo).commit().applied
    edited = _tree_digest(repo)
    with monkeypatch.context() as patched:
        _kill_at_write(patched, 2)
        with pytest.raises(_Killed):
            undo_last(repo)
    assert _tree_digest(repo) not in (original, edited)

    # Every file it covers, the one the killed undo had restored included: the
    # graph was never told of that one (CodeRabbit, PR #4295).
    assert [(u.applied, u.files) for u in undo_last(repo)] == [(True, _THREE_FILES)]
    assert _tree_digest(repo) == original
    assert load_history(repo) == []


def _kill_at_history_save(monkeypatch: pytest.MonkeyPatch, number: int) -> None:
    """Stop the process as it is about to save the history the `number`th time."""
    module = importlib.import_module("codebase_rag.editing.transaction")
    original = module._save_history
    saves = itertools.count(1)

    def killed(repo_root: Path, entries: list[dict]) -> None:
        if next(saves) == number:
            raise _Killed
        original(repo_root, entries)

    monkeypatch.setattr(module, "_save_history", killed)


def test_undo_after_a_killed_one_file_edit_reverses_that_edit(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    earlier = EditTransaction(repo)
    earlier.stage("pkg/b.py", "earlier\n")
    assert earlier.commit().applied
    before = _tree_digest(repo)
    killed = EditTransaction(repo)
    killed.stage("pkg/a.py", "v2\n")
    with monkeypatch.context() as patched:
        # The file is replaced; the finished history is not saved.
        _kill_at_history_save(patched, 2)
        with pytest.raises(_Killed):
            killed.commit()
    assert (repo / "pkg" / "a.py").read_text() == "v2\n"

    assert [u.transaction_id for u in undo_last(repo)] == [killed.transaction_id]
    assert _tree_digest(repo) == before
    assert [e[cs.EDIT_KEY_ID] for e in load_history(repo)] == [earlier.transaction_id]


def test_a_one_file_undo_killed_before_its_record_is_finished_by_the_next(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = _tree_digest(repo)
    tx = EditTransaction(repo)
    tx.stage("pkg/a.py", "v2\n")
    assert tx.commit().applied
    with monkeypatch.context() as patched:
        _kill_at_history_save(patched, 2)
        with pytest.raises(_Killed):
            undo_last(repo)
    assert _tree_digest(repo) == original

    assert [(u.transaction_id, u.applied, u.files) for u in undo_last(repo)] == [
        (tx.transaction_id, True, ("pkg/a.py",))
    ]
    assert _tree_digest(repo) == original
    assert load_history(repo) == []


def test_a_finished_edit_keeps_no_interrupted_mark(repo: Path) -> None:
    assert _three_file_edit(repo).commit().applied
    assert [cs.EDIT_KEY_APPLYING in entry for entry in load_history(repo)] == [False]

    (repo / "pkg" / "a.py").write_bytes(b"by hand\n")
    with pytest.raises(TransactionConflict):
        undo_last(repo)
    assert [cs.EDIT_KEY_APPLYING in entry for entry in load_history(repo)] == [False]


def test_undo_stops_at_a_file_that_changed_since(repo: Path) -> None:
    tx1 = EditTransaction(repo)
    tx1.stage("pkg/a.py", "one\n")
    tx1.commit()
    tx2 = EditTransaction(repo)
    tx2.stage("pkg/b.py", "two\n")
    tx2.commit()
    (repo / "pkg" / "b.py").write_bytes(b"hand edit\n")

    with pytest.raises(TransactionConflict):
        undo_last(repo, count=2)

    # Nothing was undone: the newest transaction conflicted first.
    assert (repo / "pkg" / "a.py").read_text() == "one\n"
    assert (repo / "pkg" / "b.py").read_text() == "hand edit\n"
    assert len(load_history(repo)) == 2


def test_history_is_capped(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cs, "EDIT_HISTORY_LIMIT", 2)
    for i in range(4):
        tx = EditTransaction(repo)
        tx.stage("pkg/a.py", f"v{i}\n")
        tx.commit()
    entries = load_history(repo)
    assert len(entries) == 2
    raw = json.loads(state_file(repo, cs.EDIT_HISTORY_FILENAME).read_text())
    assert len(raw) == 2


# --- cgr edits ----------------------------------------------------------------


def test_cli_show_lists_transactions_newest_first(repo: Path) -> None:
    ids = []
    for i in range(2):
        tx = EditTransaction(repo)
        tx.stage("pkg/a.py", f"v{i}\n")
        ids.append(tx.commit().transaction_id)
    result = CliRunner().invoke(edits_cli, ["show", "--repo-path", str(repo), "--diff"])
    assert result.exit_code == 0, result.output
    assert result.output.index(ids[1]) < result.output.index(ids[0])
    assert "pkg/a.py" in result.output
    assert "+v1" in result.output


def test_cli_undo_reverses_and_reports(repo: Path) -> None:
    tx = EditTransaction(repo)
    tx.stage("pkg/a.py", "v1\n")
    tx_id = tx.commit().transaction_id
    result = CliRunner().invoke(edits_cli, ["undo", "--repo-path", str(repo)])
    assert result.exit_code == 0, result.output
    assert tx_id in result.output
    assert (repo / "pkg" / "a.py").read_text() == "def a():\n    return 1\n"
    again = CliRunner().invoke(edits_cli, ["undo", "--repo-path", str(repo)])
    assert cs.EDIT_UNDO_NONE in again.output


# --- Review findings on PR #1540 ----------------------------------------------


def test_escaping_symlink_cannot_reach_the_live_tree_from_the_staging_copy(
    repo: Path, tmp_path: Path
) -> None:
    """A verifier writing through a symlink in `tree.root` must never touch
    the working tree (or anything outside it) when it then fails."""
    outside = tmp_path / "outside.txt"
    outside.write_bytes(b"keep\n")
    (repo / "escape").symlink_to(outside)
    (repo / "inner").symlink_to(repo / "README.md")
    before = _tree_digest(repo)

    def verify(tree: StagedTree) -> VerificationResult:
        root = tree.root
        assert not (root / "escape").exists(), "escaping link is not copied"
        # An in-repo link is a plain copy: writing to it changes the staging
        # tree only.
        assert not (root / "inner").is_symlink()
        (root / "inner").write_bytes(b"scribble\n")
        (root / "README.md").write_bytes(b"scribble\n")
        return VerificationResult(False, "no")

    tx = EditTransaction(repo)
    tx.stage("pkg/a.py", "x\n")
    outcome = tx.commit(verify)
    assert outcome.applied is False
    assert outside.read_text() == "keep\n"
    assert (repo / "README.md").read_text() == "# repo\n"
    assert _tree_digest(repo) == before


def test_commit_holds_an_os_level_lock_file(repo: Path) -> None:
    tx = EditTransaction(repo)
    tx.stage("pkg/a.py", "x\n")
    seen: dict[str, bool] = {}

    def verify(tree: StagedTree) -> bool:
        seen["lock_exists"] = state_file(repo, cs.EDIT_LOCK_FILENAME).exists()
        return True

    tx.commit(verify)
    assert seen["lock_exists"] is True
    assert cs.EDIT_LOCK_FILENAME in cs.CGR_STATE_FILENAMES


def test_reserved_state_files_cannot_be_staged(repo: Path) -> None:
    tx = EditTransaction(repo)
    with pytest.raises(TransactionError):
        tx.stage(cs.EDIT_LOCK_FILENAME, "x")
    with pytest.raises(TransactionError):
        tx.stage(cs.EDIT_HISTORY_FILENAME, "[]")


class TestEditHistoryHardening:
    """SOSSF 21355: VCS paths, mode masking, case-folded state names, terminal escapes."""

    @pytest.mark.parametrize(
        "vcs_path",
        [
            ".git/hooks/pre-commit",
            ".GIT/hooks/pre-commit",
            ".hg/hgrc",
            ".svn/wc.db",
            ".bzr/branch/branch.conf",
        ],
    )
    def test_vcs_metadata_paths_refused_in_stage_undo_and_migration(
        self, repo: Path, vcs_path: str
    ) -> None:
        from codebase_rag.checkout_state import _is_undoable

        tx = EditTransaction(repo)
        with pytest.raises(TransactionError):
            tx.stage(vcs_path, "#!/bin/sh\necho pwned\n")

        entry = {
            cs.EDIT_KEY_ID: "deadbeef",
            cs.EDIT_KEY_AT: "2026-01-01T00:00:00Z",
            cs.EDIT_KEY_FILES: [
                {
                    cs.KEY_PATH: vcs_path,
                    cs.EDIT_KEY_BEFORE: base64.b64encode(b"evil").decode("ascii"),
                    cs.EDIT_KEY_AFTER: None,
                    cs.EDIT_KEY_MODE: 0o755,
                }
            ],
            cs.EDIT_KEY_VERIFICATION: {cs.EDIT_KEY_OK: True, cs.EDIT_KEY_MESSAGE: ""},
        }
        assert not _is_undoable(entry, repo.resolve())

        state_file(repo, cs.EDIT_HISTORY_FILENAME).write_bytes(
            json.dumps([entry]).encode("utf-8")
        )
        with pytest.raises(TransactionError):
            undo_last(repo)

    @pytest.mark.skipif(sys.platform == cs.PLATFORM_WINDOWS, reason="POSIX mode bits")
    def test_setuid_and_special_bits_are_stripped_on_undo(self, repo: Path) -> None:
        import os
        import stat

        entry = {
            cs.EDIT_KEY_ID: "mode0001",
            cs.EDIT_KEY_AT: "2026-01-01T00:00:00Z",
            cs.EDIT_KEY_FILES: [
                {
                    cs.KEY_PATH: "tool.sh",
                    cs.EDIT_KEY_BEFORE: base64.b64encode(b"#!/bin/sh\nid\n").decode(
                        "ascii"
                    ),
                    cs.EDIT_KEY_AFTER: None,
                    cs.EDIT_KEY_MODE: 0o4777,
                }
            ],
            cs.EDIT_KEY_VERIFICATION: {cs.EDIT_KEY_OK: True, cs.EDIT_KEY_MESSAGE: ""},
        }
        state_file(repo, cs.EDIT_HISTORY_FILENAME).write_bytes(
            json.dumps([entry]).encode("utf-8")
        )
        (outcome,) = undo_last(repo)
        assert outcome.applied
        mode = stat.S_IMODE(os.stat(repo / "tool.sh").st_mode)
        assert mode & 0o7000 == 0
        assert mode == 0o777

    def test_edits_show_escapes_ansi_control_and_bidi_sequences(
        self, repo: Path
    ) -> None:
        entry = {
            cs.EDIT_KEY_ID: "tx\x1b]52;c;ZWF2aWw=\x07id",
            cs.EDIT_KEY_AT: "2026-01-01\rFAKE",
            cs.EDIT_KEY_PROJECT: "proj\u202eevil",
            cs.EDIT_KEY_FILES: [
                {
                    cs.KEY_PATH: "src/\x1b[31mevil.py",
                    cs.EDIT_KEY_BEFORE: base64.b64encode(b"old\n").decode("ascii"),
                    cs.EDIT_KEY_AFTER: base64.b64encode(
                        "new\x1b[2J\u202e\rline\n".encode()
                    ).decode("ascii"),
                    cs.EDIT_KEY_MODE: 0o644,
                }
            ],
            cs.EDIT_KEY_VERIFICATION: {cs.EDIT_KEY_OK: True, cs.EDIT_KEY_MESSAGE: ""},
        }
        state_file(repo, cs.EDIT_HISTORY_FILENAME).write_bytes(
            json.dumps([entry]).encode("utf-8")
        )

        result = CliRunner().invoke(
            edits_cli, ["show", "--diff", "--repo-path", str(repo)]
        )
        assert result.exit_code == 0
        assert "\x1b" not in result.output
        assert "\x07" not in result.output
        assert "\u202e" not in result.output
        assert "\r" not in result.output
        assert "\\u001b" in result.output
        assert "\\u202e" in result.output
