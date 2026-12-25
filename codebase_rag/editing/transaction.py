"""Transactional multi-file edits (issue #1528).

An edit-algebra operation that touches twelve files must land completely or
not at all. `EditTransaction` collects the new content of every file it will
touch in an in-memory overlay keyed by repo-relative posix path (the delombok
overlay idiom), lets a verifier inspect the staged tree, and only then writes
to the real tree: each file through a temp sibling and `os.replace`, with the
originals held so a failure part-way restores what was already written.

Every committed transaction is appended to `.cgr-edit-history.json` in the
checkout's state directory under CGR_HOME (the patch set plus the
verification outcome), so `cgr edits show` can list the last N and
`cgr edits undo` can reverse them, each undo being a transaction itself that
refuses if the tree has moved on since.
"""

from __future__ import annotations

import base64
import difflib
import json
import os
import shutil
import tempfile
import threading
import uuid
from collections.abc import Callable, Generator, Iterator
from contextlib import contextmanager, nullcontext
from datetime import UTC, datetime
from pathlib import Path
from typing import NamedTuple

from loguru import logger

from .. import constants as cs
from .. import logs as ls
from .. import tool_errors as te
from ..checkout_state import EditLock, state_file, write_history
from ..config import load_ignore_patterns
from ..sensitive_paths import (
    is_cgr_state_name,
    is_cgr_state_path,
    is_git_internal,
    is_vcs_internal,
)
from ..utils.path_utils import should_skip_path
from ..utils.source_encoding import decode_source


class VerificationResult(NamedTuple):
    """What a verifier concluded about the staged tree."""

    ok: bool
    message: str = ""


Verifier = Callable[["StagedTree"], "VerificationResult | bool | None"]


class StagedFile(NamedTuple):
    """One file's before/after bytes; `None` means absent (create / delete).

    `mode` is the permission bits the file had when it was staged (`None`
    when absent), so a restore of a deleted executable is executable again.
    `after_mode` overrides the mode written on the forward apply (for example
    carrying a moved script's executable bits) while keeping `mode` for undo.
    """

    path: str
    before: bytes | None
    after: bytes | None
    mode: int | None = None
    after_mode: int | None = None


class TransactionOutcome(NamedTuple):
    """The result of `EditTransaction.commit` (or of an undo)."""

    transaction_id: str
    applied: bool
    files: tuple[str, ...]
    diff: str
    verification: VerificationResult
    message: str
    project: str | None = None


class _History(NamedTuple):
    """The edit history before a set of files is replaced, while it is, and
    once it has been."""

    original: list[dict]
    applying: list[dict]
    applied: list[dict]


class TransactionConflict(ValueError):
    """The working tree no longer matches what the transaction was staged on."""


class TransactionError(ValueError):
    """The transaction could not be prepared (bad path, unreadable file)."""


_THREAD_LOCKS = threading.local()


def _held_repo_locks() -> dict[Path, tuple[EditLock, int]]:
    held = getattr(_THREAD_LOCKS, "repo_locks", None)
    if held is None:
        held = {}
        _THREAD_LOCKS.repo_locks = held
    return held


@contextmanager
def _repo_lock(root: Path) -> Generator[EditLock]:
    """Hold the checkout's edit lock (see `EditLock`) until the block ends.

    Reentrant within the same thread for the same resolved checkout root so
    nested `repo_write_lock` callers share one OS-level lock without
    self-deadlocking, while other threads and processes still serialise on
    `EditLock`.
    """
    key = root.resolve()
    held = _held_repo_locks()
    if (existing := held.get(key)) is not None:
        lock, depth = existing
        held[key] = (lock, depth + 1)
        try:
            yield lock
        finally:
            held[key] = (lock, depth)
        return
    with EditLock(key) as lock:
        lock.acquire()
        held[key] = (lock, 1)
        try:
            yield lock
        finally:
            held.pop(key, None)


@contextmanager
def repo_write_lock(root: Path) -> Generator[None]:
    """Hold the tree's write lock: one read-modify-write in `root` at a time.

    The lock edit transactions take, for any other writer of a repository
    file that must not lose a concurrent writer's change (`.cgrignore` keeps
    saved by two interactive setups, review of PR 2510).
    """
    with _repo_lock(root):
        yield


def _decode(data: bytes | None, path: str) -> list[str]:
    if data is None:
        return []
    # A Python file shows in the encoding it declares (issue #2901).
    return decode_source(data, Path(path)).splitlines(keepends=True)


def unified_diff(staged: StagedFile) -> str:
    """A unified diff for one staged file, `/dev/null` for create and delete."""
    from_name = cs.DIFF_DEV_NULL if staged.before is None else f"a/{staged.path}"
    to_name = cs.DIFF_DEV_NULL if staged.after is None else f"b/{staged.path}"
    lines = difflib.unified_diff(
        _decode(staged.before, staged.path),
        _decode(staged.after, staged.path),
        fromfile=from_name,
        tofile=to_name,
    )
    return "".join(lines)


class StagedTree:
    """What a verifier sees: the working tree with the overlay applied.

    `read` and `exists` answer from the overlay first and the disk second,
    which is all a parse-level check needs. `root` materialises a copy of
    the tree (ignored directories excluded, the overlay written on top) for
    verifiers that must run a real tool against real files; the copy is
    made once, on first use, and removed when the transaction finishes.
    """

    def __init__(self, repo_root: Path, overlay: dict[str, StagedFile]) -> None:
        self.repo_root = repo_root
        self._overlay = overlay
        self._materialised: Path | None = None

    def exists(self, rel_path: str) -> bool:
        staged = self._overlay.get(rel_path)
        if staged is not None:
            return staged.after is not None
        return (self.repo_root / rel_path).is_file()

    def read(self, rel_path: str) -> bytes | None:
        staged = self._overlay.get(rel_path)
        if staged is not None:
            return staged.after
        path = self.repo_root / rel_path
        return path.read_bytes() if path.is_file() else None

    def staged_paths(self) -> tuple[str, ...]:
        return tuple(sorted(self._overlay))

    @property
    def root(self) -> Path:
        if self._materialised is None:
            self._materialised = self._materialise()
        return self._materialised

    def _materialise(self) -> Path:
        target = Path(tempfile.mkdtemp(prefix="cgr-edit-"))
        patterns = load_ignore_patterns(self.repo_root)
        exclude = patterns.exclude
        unignore = patterns.unignore
        repo_root = self.repo_root

        resolved_root = repo_root.resolve()

        def ignore(directory: str, names: list[str]) -> set[str]:
            here = Path(directory)
            skipped: set[str] = set()
            for name in names:
                candidate = here / name
                # State files never travel; a link out of the repo would let
                # a verifier write through the copy into the live tree or
                # beyond it; ignored directories are not part of the tree.
                if (
                    is_cgr_state_name(name)
                    or (
                        candidate.is_symlink() and not _inside(candidate, resolved_root)
                    )
                    or (
                        candidate.is_dir()
                        and should_skip_path(
                            candidate, repo_root, exclude, unignore, is_file=False
                        )
                    )
                ):
                    skipped.add(name)
            return skipped

        try:
            # symlinks=False: in-repo links are copied as the files they
            # point at, so nothing under `root` reaches outside the staging
            # copy; a dangling in-repo link is skipped rather than fatal.
            shutil.copytree(
                repo_root,
                target,
                ignore=ignore,
                symlinks=False,
                ignore_dangling_symlinks=True,
                dirs_exist_ok=True,
            )
            for rel_path, staged in self._overlay.items():
                path = target / rel_path
                if staged.after is None:
                    path.unlink(missing_ok=True)
                else:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(staged.after)
        except Exception:
            shutil.rmtree(target, ignore_errors=True)
            raise
        return target

    def cleanup(self) -> None:
        if self._materialised is not None:
            shutil.rmtree(self._materialised, ignore_errors=True)
            self._materialised = None


def _inside(path: Path, root: Path) -> bool:
    try:
        return path.resolve().is_relative_to(root)
    except OSError:
        return False


class _Unset:
    """Sentinel distinguishing an omitted baseline from an expected absent file (`None`)."""


_UNSET = _Unset()


class EditTransaction:
    """Stage, verify, then apply a set of file edits atomically."""

    def __init__(
        self, repo_root: Path, record: bool = True, project: str | None = None
    ) -> None:
        self.repo_root = repo_root.resolve()
        self.transaction_id = uuid.uuid4().hex[: cs.EDIT_TRANSACTION_ID_LENGTH]
        self.project = (
            project.strip() if isinstance(project, str) and project.strip() else None
        )
        self._overlay: dict[str, StagedFile] = {}
        self._read_dependencies: dict[str, bytes | None] = {}
        self._record = record
        # Set by an undo, which takes an entry out instead of adding one.
        self._history: _History | None = None
        self._finished = False

    # --- staging ----------------------------------------------------------------

    def _relative(self, rel_path: str | Path) -> str:
        path = Path(rel_path)
        if not path.is_absolute():
            path = self.repo_root / path
        try:
            resolved = path.resolve()
            inside = resolved.relative_to(self.repo_root)
        except (OSError, ValueError) as error:
            raise TransactionError(
                ls.FILE_OUTSIDE_ROOT.format(action=cs.FileAction.EDIT)
            ) from error
        if is_git_internal(resolved, self.repo_root):
            raise TransactionError(
                te.GIT_INTERNAL_WRITE_REFUSED.format(path=inside.as_posix())
            )
        if is_vcs_internal(resolved, self.repo_root):
            raise TransactionError(
                f"Refused to write inside VCS metadata directory: {inside.as_posix()}"
            )
        return inside.as_posix()

    def _current(self, rel_path: str) -> bytes | None:
        path = self.repo_root / rel_path
        if not path.exists():
            return None
        if not path.is_file():
            raise TransactionError(f"Staged path is not a regular file: {rel_path}")
        return path.read_bytes()

    def read(self, rel_path: str | Path) -> bytes | None:
        """The file as the transaction currently sees it (overlay first)."""
        key = self._relative(rel_path)
        staged = self._overlay.get(key)
        return staged.after if staged is not None else self._current(key)

    def stage(
        self,
        rel_path: str | Path,
        content: str | bytes | None,
        *,
        mode: int | None = None,
        expected_before: bytes | None | _Unset = _UNSET,
    ) -> StagedFile:
        """Set a file's full content; `None` deletes it. Later stages win.

        When `expected_before` is supplied for a path not yet in the overlay,
        staging confirms the current disk bytes still match it (`None` for a
        file expected not to exist) and raises `TransactionConflict` otherwise.
        """
        self._check_open()
        key = self._relative(rel_path)
        if is_cgr_state_path(key):
            # The lock file and the history are the transaction's own
            # machinery; replacing the lock's inode would let another
            # process lock the new one without waiting.
            raise TransactionError(cs.EDIT_RESERVED_PATH.format(path=key))
        after = (
            content.encode(cs.ENCODING_UTF8) if isinstance(content, str) else content
        )
        existing = self._overlay.get(key)
        if existing is not None:
            before, orig_mode = existing.before, existing.mode
        else:
            before = self._current(key)
            if not isinstance(expected_before, _Unset) and before != expected_before:
                raise TransactionConflict(cs.EDIT_CONFLICT.format(path=key))
            orig_mode = _mode_of(self.repo_root / key)
        after_mode = mode if mode is not None else orig_mode
        staged = StagedFile(key, before, after, orig_mode, after_mode)
        if before == after and after_mode == orig_mode:
            # Staging what is already there is not an edit; forgetting a
            # no-op also lets a later real stage of the same path start
            # from the disk state again.
            self._overlay.pop(key, None)
        else:
            self._overlay[key] = staged
        return staged

    def require_unchanged(
        self, rel_path: str | Path, expected_before: bytes | None
    ) -> str:
        """Record a read dependency that must still match `expected_before` at commit."""
        self._check_open()
        key = self._relative(rel_path)
        if self._current(key) != expected_before:
            raise TransactionConflict(cs.EDIT_CONFLICT.format(path=key))
        self._read_dependencies[key] = expected_before
        return key

    @property
    def staged(self) -> tuple[StagedFile, ...]:
        return tuple(self._overlay[k] for k in sorted(self._overlay))

    def diff(self) -> str:
        """The combined unified diff of everything staged."""
        return "".join(unified_diff(s) for s in self.staged)

    def tree(self) -> StagedTree:
        return StagedTree(self.repo_root, dict(self._overlay))

    # --- commit / rollback ------------------------------------------------------

    def rollback(self) -> None:
        """Discard the staging; the tree was never touched."""
        self._overlay.clear()
        self._read_dependencies.clear()
        self._finished = True

    def _check_open(self) -> None:
        if self._finished:
            raise TransactionError(
                "This transaction has already been committed or rolled back"
            )

    def _check_unchanged(self) -> None:
        # Verification and application read the tree as it is NOW; a file
        # that moved since it was staged would make the diff a lie and the
        # undo record wrong, so the whole transaction refuses.
        for staged in self._overlay.values():
            if self._current(staged.path) != staged.before:
                raise TransactionConflict(cs.EDIT_CONFLICT.format(path=staged.path))
        for path, expected in self._read_dependencies.items():
            if path not in self._overlay and self._current(path) != expected:
                raise TransactionConflict(cs.EDIT_CONFLICT.format(path=path))

    def commit(
        self, verify: Verifier | None = None, *, _lock: bool = True
    ) -> TransactionOutcome:
        """Verify the staged tree, then apply every file or none of them."""
        self._check_open()
        diff = self.diff()
        files = tuple(sorted(self._overlay))
        if not files:
            self._finished = True
            return TransactionOutcome(
                self.transaction_id,
                False,
                (),
                "",
                VerificationResult(True),
                cs.EDIT_NOTHING_STAGED,
                self.project,
            )
        with _repo_lock(self.repo_root) if _lock else nullcontext() as lock:
            self._check_unchanged()
            tree = self.tree()
            try:
                verification = _run_verifier(verify, tree)
            finally:
                tree.cleanup()
            if not verification.ok:
                self.rollback()
                logger.info(
                    "Edit transaction {tx} rejected by verification: {why}",
                    tx=self.transaction_id,
                    why=verification.message,
                )
                return TransactionOutcome(
                    self.transaction_id,
                    False,
                    files,
                    diff,
                    verification,
                    f"Verification failed; the working tree is untouched: {verification.message}",
                    self.project,
                )
            if lock is not None and lock.join_tree_lock():
                # An older cgr made its first edit of this tree while the
                # verifier ran, and it may have written a staged file.
                self._check_unchanged()
            self._apply_all(verification)
        self._finished = True
        logger.info(
            "Edit transaction {tx} applied {count} file(s)",
            tx=self.transaction_id,
            count=len(files),
        )
        return TransactionOutcome(
            self.transaction_id,
            True,
            files,
            diff,
            verification,
            f"Applied {len(files)} file(s)",
            self.project,
        )

    def _apply_all(self, verification: VerificationResult) -> None:
        # One recovery path for the writes AND the history record: a failure
        # anywhere after the first write restores every file already landed,
        # so a caller never sees changed files without their history entry
        # (a later undo could not know about them). A process killed on the
        # way restores nothing, so the edit is on record, marked as being
        # applied, before its first file is replaced: undo then puts back
        # those that landed, and an edit of one file that landed unrecorded
        # would have undo reverse the edit before it (#4230 review).
        history = self._history or self._recorded_history(verification)
        if history is not None:
            _save_history(self.repo_root, history.applying)
        done: list[StagedFile] = []
        try:
            for staged in self.staged:
                write_mode = (
                    staged.after_mode if staged.after_mode is not None else staged.mode
                )
                _write_file(
                    _contained(self.repo_root, staged.path), staged.after, write_mode
                )
                done.append(staged)
            if history is not None:
                _save_history(self.repo_root, history.applied)
        except Exception:
            # The mark goes only with the last changed file: one that could
            # not be put back stays undoable.
            if _restore(self.repo_root, done) and history is not None:
                self._unmark(history)
            raise

    def _unmark(self, history: _History) -> None:
        try:
            _save_history(self.repo_root, history.original)
        except OSError as error:
            # Every file is as it was, so undoing the entry left behind only
            # drops it.
            logger.warning(
                f"Edit transaction {self.transaction_id} was rolled back, but its history entry could not be removed: {error}"
            )

    def _recorded_history(self, verification: VerificationResult) -> _History | None:
        if not self._record:
            return None
        entries = load_history(self.repo_root)
        entry = _transaction_entry(
            self.transaction_id, self.staged, verification, self.project
        )
        return _History(
            original=entries,
            applying=[*entries, _applying(entry)],
            applied=[*entries, entry],
        )


def _restore(repo_root: Path, applied: list[StagedFile]) -> bool:
    # Best-effort, newest first, so the tree returns to what it was before
    # the first write; a disk that fails here is logged, not masked. Returns
    # whether every file went back.
    restored = True
    for staged in reversed(applied):
        try:
            _write_file(_contained(repo_root, staged.path), staged.before, staged.mode)
        except OSError as error:
            logger.error(ls.EDIT_TX_RESTORE_FAILED, path=staged.path, error=error)
            restored = False
    return restored


def _run_verifier(verify: Verifier | None, tree: StagedTree) -> VerificationResult:
    if verify is None:
        return VerificationResult(True)
    try:
        result = verify(tree)
    except Exception as error:
        return VerificationResult(False, f"verifier raised {error!r}")
    if result is None or result is True:
        return VerificationResult(True)
    if result is False:
        return VerificationResult(False, "verifier returned False")
    return result


def _sanitise_mode(raw: object) -> int | None:
    """Validate an edit-history permission mode and strip special bits (0o7000)."""
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise TransactionError(cs.EDIT_INVALID_MODE.format(mode=raw))
    if not 0 <= raw <= cs.EDIT_MODE_MASK:
        raise TransactionError(cs.EDIT_INVALID_MODE.format(mode=raw))
    return raw & cs.EDIT_SAFE_MODE_MASK


def _mode_of(path: Path) -> int | None:
    try:
        return path.stat().st_mode & cs.EDIT_SAFE_MODE_MASK
    except OSError:
        return None


def _contained(root: Path, rel_path: str) -> Path:
    # Every path written comes from a repo-relative key; resolving it and
    # checking containment again here means no caller (an undo replaying a
    # history file, a restore) can reach outside the root.
    real_root = os.path.realpath(root)
    candidate = os.path.realpath(os.path.join(real_root, rel_path))
    # A filesystem root already ends with the separator.
    root_prefix = real_root if real_root.endswith(os.sep) else real_root + os.sep
    if not candidate.startswith(root_prefix):
        raise TransactionError(ls.FILE_OUTSIDE_ROOT.format(action=cs.FileAction.EDIT))
    return Path(candidate)


def _write_file(path: Path, content: bytes | None, mode: int | None = None) -> None:
    if content is None:
        path.unlink(missing_ok=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(f"{path.name}{cs.TMP_EXTENSION}")
    # A leftover at the temp path (a stale sibling, or a planted symlink) is
    # removed by name, never followed, and the sibling is then created
    # exclusively: an `open("wb")` would write through a symlink to wherever
    # it points, and the replace below would then install the link itself.
    temp_path.unlink(missing_ok=True)
    try:
        fd = os.open(
            temp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, cs.EDIT_TEMP_FILE_MODE
        )
        with os.fdopen(fd, "wb") as handle:
            handle.write(content)
        # The replacement keeps the target's mode (an executable stays
        # executable); a re-created file takes the mode it was staged with,
        # stripped of setuid/setgid/sticky bits.
        current = _sanitise_mode(_mode_of(path) if mode is None else mode)
        if current is not None:
            os.chmod(temp_path, current)
        os.replace(temp_path, path)
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise


# --- history ------------------------------------------------------------------


def history_path(repo_root: Path) -> Path:
    return state_file(repo_root, cs.EDIT_HISTORY_FILENAME)


def _b64(data: bytes | None) -> str | None:
    return None if data is None else base64.b64encode(data).decode("ascii")


def _unb64(data: str | None) -> bytes | None:
    return None if data is None else base64.b64decode(data)


def load_history(repo_root: Path) -> list[dict]:
    path = history_path(repo_root)
    if not path.is_file():
        return []
    try:
        data = json.loads(path.read_text(encoding=cs.ENCODING_UTF8))
    except (OSError, ValueError):
        return []
    return data if isinstance(data, list) else []


def _save_history(repo_root: Path, entries: list[dict]) -> None:
    # Through the one writer, which settles every entry it drops (aged out,
    # or undone) so that no copy of the history in the tree brings it back.
    write_history(repo_root, entries)


def record_transaction(
    repo_root: Path,
    transaction_id: str,
    staged: tuple[StagedFile, ...],
    verification: VerificationResult,
    project: str | None = None,
) -> None:
    entry = _transaction_entry(transaction_id, staged, verification, project)
    _save_history(repo_root, [*load_history(repo_root), entry])


def _applying(entry: dict) -> dict:
    return {**entry, cs.EDIT_KEY_APPLYING: True}


def entry_interrupted(entry: dict) -> bool:
    """Whether the process stopped while it was replacing the entry's files."""
    return entry.get(cs.EDIT_KEY_APPLYING) is True


def _transaction_entry(
    transaction_id: str,
    staged: tuple[StagedFile, ...],
    verification: VerificationResult,
    project: str | None,
) -> dict:
    return {
        cs.EDIT_KEY_ID: transaction_id,
        cs.EDIT_KEY_AT: datetime.now(UTC).isoformat(timespec="seconds"),
        cs.EDIT_KEY_FILES: [
            {
                cs.KEY_PATH: s.path,
                cs.EDIT_KEY_BEFORE: _b64(s.before),
                cs.EDIT_KEY_AFTER: _b64(s.after),
                cs.EDIT_KEY_MODE: s.mode,
                **(
                    {cs.EDIT_KEY_AFTER_MODE: s.after_mode}
                    if s.after_mode is not None
                    else {}
                ),
            }
            for s in staged
        ],
        cs.EDIT_KEY_VERIFICATION: {
            cs.EDIT_KEY_OK: verification.ok,
            cs.EDIT_KEY_MESSAGE: verification.message,
        },
        **(
            {cs.EDIT_KEY_PROJECT: project.strip()}
            if project is not None and project.strip()
            else {}
        ),
    }


def record_file_mutation(
    repo_root: Path,
    rel_path: str,
    before: bytes | None,
    after: bytes | None,
    mode: int | None = None,
    *,
    _lock: bool = True,
    project: str | None = None,
) -> str | None:
    """Append an already-applied single-file write to edit history for undo (#3868)."""
    if before == after:
        return None
    root = repo_root.resolve()
    tx_id = uuid.uuid4().hex[: cs.EDIT_TRANSACTION_ID_LENGTH]
    staged = (StagedFile(rel_path, before, after, _sanitise_mode(mode)),)
    with _repo_lock(root) if _lock else nullcontext():
        record_transaction(
            root, tx_id, staged, VerificationResult(True), project=project
        )
    return tx_id


def entry_project(entry: dict) -> str | None:
    raw = entry.get(cs.EDIT_KEY_PROJECT)
    return raw.strip() if isinstance(raw, str) and raw.strip() else None


def _safe_mode_or_none(raw: object) -> int | None:
    if (
        isinstance(raw, int)
        and not isinstance(raw, bool)
        and 0 <= raw <= cs.EDIT_MODE_MASK
    ):
        return raw & cs.EDIT_SAFE_MODE_MASK
    return None


def entry_files(entry: dict) -> list[StagedFile]:
    return [
        StagedFile(
            f[cs.KEY_PATH],
            _unb64(f.get(cs.EDIT_KEY_BEFORE)),
            _unb64(f.get(cs.EDIT_KEY_AFTER)),
            _safe_mode_or_none(f.get(cs.EDIT_KEY_MODE)),
            _safe_mode_or_none(f.get(cs.EDIT_KEY_AFTER_MODE)),
        )
        for f in entry.get(cs.EDIT_KEY_FILES, [])
    ]


def entry_diff(entry: dict) -> str:
    return "".join(unified_diff(s) for s in entry_files(entry))


def undo_last(repo_root: Path, count: int = 1) -> list[TransactionOutcome]:
    """Reverse the last `count` recorded transactions, newest first.

    Each undo is itself a transaction staging `after -> before`; it refuses
    (and stops the run) if a file no longer holds what the transaction
    wrote, so an undo never clobbers later hand edits. A history entry
    naming a path outside the repo is rejected whole: the history file is
    data on disk, not a trusted instruction.
    """
    return list(undo_steps(repo_root, count))


def _undo_locked_step(
    root: Path, count: int, step: int, planned_ids: list[str] | None
) -> tuple[TransactionOutcome | None, list[str]]:
    with _repo_lock(root):
        if planned_ids is None:
            entries = load_history(root)
            if not entries:
                return None, []
            planned_ids = [
                str(e.get(cs.EDIT_KEY_ID, "")) for e in reversed(entries[-count:])
            ]
        outcome = _undo_newest(root, expected_id=planned_ids[step])
    return outcome, planned_ids


def undo_steps(repo_root: Path, count: int = 1) -> Iterator[TransactionOutcome]:
    """`undo_last`, one outcome at a time.

    A conflict raised by a later step would otherwise lose the outcomes of
    the steps that already landed, and a caller that must follow the
    restored files (the graph re-ingest of `cgr edits undo`) needs them.
    For multi-step undos, the remaining target transaction IDs are captured
    on the first locked step so a concurrent commit landing between steps
    raises `TransactionConflict` instead of being silently reversed.
    """
    root = repo_root.resolve()
    planned_ids: list[str] | None = None
    for step in range(count):
        # The history read, the reversal and the truncation share one lock
        # window: a commit landing in between would otherwise be dropped
        # from the history by a truncation of a stale snapshot.
        outcome, planned_ids = _undo_locked_step(root, count, step, planned_ids)
        if outcome is None:
            return
        yield outcome
        if not outcome.applied and outcome.message != cs.EDIT_NOTHING_STAGED:
            return
        if step + 1 >= len(planned_ids):
            return


def undo_transaction(repo_root: Path, transaction_id: str) -> TransactionOutcome:
    """Reverse the recorded transaction `transaction_id`, which must be the
    newest one: a later edit stacked on top would be clobbered by reversing
    an older entry, so that case refuses instead of undoing the wrong edit."""
    root = repo_root.resolve()
    with _repo_lock(root):
        outcome = _undo_newest(root, expected_id=transaction_id)
    assert outcome is not None
    return outcome


def _validate_entry_modes(entry: dict) -> None:
    raw_files = entry.get(cs.EDIT_KEY_FILES, [])
    if not isinstance(raw_files, list):
        return
    for raw_record in raw_files:
        if isinstance(raw_record, dict):
            _sanitise_mode(raw_record.get(cs.EDIT_KEY_MODE))
            _sanitise_mode(raw_record.get(cs.EDIT_KEY_AFTER_MODE))


def _undo_newest(
    root: Path, *, expected_id: str | None = None
) -> TransactionOutcome | None:
    """Reverse the newest history entry under the caller's lock; None if empty."""
    entries = load_history(root)
    entry = entries[-1] if entries else None
    newest = "" if entry is None else str(entry.get(cs.EDIT_KEY_ID, ""))
    if expected_id not in (None, newest):
        raise TransactionConflict(
            cs.EDIT_NOT_NEWEST.format(transaction_id=expected_id, newest=newest)
        )
    if entry is None:
        return None
    interrupted = entry_interrupted(entry)
    reverse = EditTransaction(root, record=False)
    _validate_entry_modes(entry)
    recorded = [
        _stage_reverse(reverse, root, staged, interrupted)
        for staged in entry_files(entry)
    ]
    # An undo stopped on the way leaves the same half-changed tree as an edit
    # does, and the same mark lets the next undo finish it.
    reverse._history = _History(
        original=entries,
        applying=[*entries[:-1], _applying(entry)],
        applied=entries[:-1],
    )
    already_restored = interrupted and not reverse.staged
    outcome = reverse.commit(_lock=False)
    if already_restored:
        # Every file is back as it was: only the stopped run's record is left.
        _save_history(root, entries[:-1])
    if already_restored or (interrupted and outcome.applied):
        # The stopped run ended before anyone followed the files it put back,
        # so they are reported with those this undo wrote: the graph may still
        # hold any of them as edited (CodeRabbit, PR #4295).
        outcome = outcome._replace(
            applied=True,
            files=tuple(sorted(set(recorded))),
            message=cs.EDIT_RECOVERED.format(count=len(set(recorded))),
        )
    return outcome._replace(
        transaction_id=newest,
        project=entry_project(entry),
    )


def _stage_reverse(
    reverse: EditTransaction, root: Path, staged: StagedFile, interrupted: bool
) -> str:
    """Stage what puts a recorded file back, unless a stopped run left it as
    it was; the file's path below `root`."""
    key = reverse._relative(staged.path)
    if is_cgr_state_path(key):
        # The history is data on disk: an entry naming the lock or the
        # history itself must not replace their inodes.
        raise TransactionError(cs.EDIT_RESERVED_PATH.format(path=key))
    safe_mode = _sanitise_mode(staged.mode)
    forward_mode = (
        _sanitise_mode(staged.after_mode)
        if staged.after_mode is not None
        else safe_mode
    )
    # A stopped run had not reached such a file, or put it back.
    if not (interrupted and _is_as_before(root / key, staged.before, safe_mode)):
        reverse._overlay[key] = StagedFile(
            key, staged.after, staged.before, mode=forward_mode, after_mode=safe_mode
        )
    return key


def _is_as_before(path: Path, before: bytes | None, mode: int | None) -> bool:
    if before is None:
        return not path.exists()
    try:
        return path.read_bytes() == before and mode in (None, _mode_of(path))
    except OSError:
        return False


@contextmanager
def transaction(
    repo_root: Path, project: str | None = None
) -> Generator[EditTransaction]:
    """`with transaction(root) as tx: tx.stage(...)`; rolls back on exception."""
    tx = EditTransaction(repo_root, project=project)
    try:
        yield tx
    except BaseException:
        if not tx._finished:
            tx.rollback()
        raise
