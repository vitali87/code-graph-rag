from __future__ import annotations

import ctypes
import errno
import gc
import os
import shutil
import stat
import struct
import sys
import threading
import weakref
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from codebase_rag import _win_secure_files as win_sf
from codebase_rag import secure_files
from codebase_rag.secure_files import ProjectFiles

requires_posix = pytest.mark.skipif(
    os.name != "posix",
    reason="requires POSIX descriptor-relative file access",
)
requires_windows = pytest.mark.skipif(
    sys.platform != "win32",
    reason="requires live Windows NTFS backend",
)


def _create_dir_link(link: Path, target: Path) -> None:
    if sys.platform == "win32":
        import _winapi

        _winapi.CreateJunction(str(target), str(link))
    else:
        link.symlink_to(target, target_is_directory=True)


@pytest.fixture
def project(tmp_path: Path) -> Iterator[ProjectFiles]:
    root = tmp_path / "project"
    root.mkdir()
    files = ProjectFiles(root)
    try:
        yield files
    finally:
        files.close()


def _patch_open(monkeypatch: pytest.MonkeyPatch, callback: Callable[..., int]) -> None:
    monkeypatch.setattr(os, "supports_dir_fd", {*os.supports_dir_fd, callback})
    monkeypatch.setattr(os, "open", callback)


def _run_file_op(
    files: ProjectFiles,
    operation: str,
    path: str | Path,
    *,
    content: str = "changed",
    create: bool = True,
    resolve: bool = True,
) -> None:
    if operation == "write_text":
        files.write_text(path, content, create=create, resolve=resolve)
    elif operation == "read_bytes":
        files.read_bytes(path, resolve=resolve)
    else:
        files.read_text(path, resolve=resolve)


def _enter_and_fail(cm: Any, message: str) -> None:
    with cm:
        pytest.fail(message)


def _open_and_raise(files: ProjectFiles, path: str) -> None:
    with files.open_text(path):
        raise RuntimeError("body failed")


def test_read_write_and_explicit_truncation(project: ProjectFiles) -> None:
    path = project.root / "text.txt"
    path.write_text("old content", encoding="utf-8")
    with project.open_text("text.txt", writable=True) as handle:
        assert handle.read() == "old content"
        handle.seek(0)
        handle.write("new")
        handle.flush()
        assert path.read_text(encoding="utf-8") == "new content"
        handle.truncate()
    assert project.read_text(path) == "new"
    project.write_text(path, "世界\n")
    assert project.read_bytes("text.txt") == f"世界{os.linesep}".encode()
    project.write_bytes("raw.bin", b"\x00\x01\x02", create=True)
    assert project.read_bytes("raw.bin") == b"\x00\x01\x02"


def test_write_truncate_failure_leaves_original_file_unchanged(
    project: ProjectFiles, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = project.root / "mapped.txt"
    path.write_text("original longer contents", encoding="utf-8")
    real_fdopen = os.fdopen

    class _FailTruncateWrapper:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def __enter__(self) -> _FailTruncateWrapper:
            self._inner.__enter__()
            return self

        def __exit__(self, *args: Any) -> Any:
            return self._inner.__exit__(*args)

        def seek(self, offset: int, whence: int = 0) -> int:
            return self._inner.seek(offset, whence)

        def truncate(self, size: int | None = None) -> int:
            raise OSError(errno.EACCES, "user-mapped section prevents resize")

        def write(self, data: Any) -> int:
            return self._inner.write(data)

    def wrapped_fdopen(*args: Any, **kwargs: Any) -> _FailTruncateWrapper:
        return _FailTruncateWrapper(real_fdopen(*args, **kwargs))

    with monkeypatch.context() as scoped:
        scoped.setattr(os, "fdopen", wrapped_fdopen)
        with pytest.raises(OSError, match="user-mapped"):
            project.write_text("mapped.txt", "short")
        with pytest.raises(OSError, match="user-mapped"):
            project.write_bytes("mapped.txt", b"short")
    assert path.read_text(encoding="utf-8") == "original longer contents"


def test_write_text_invalid_utf8_preserves_existing_file(
    project: ProjectFiles,
) -> None:
    path = project.root / "utf8.txt"
    path.write_text("ORIGINAL", encoding="utf-8")
    with pytest.raises(UnicodeEncodeError):
        project.write_text("utf8.txt", "broken \ud800 surrogate")
    assert path.read_text(encoding="utf-8") == "ORIGINAL"


def test_verify_root_unchanged_and_unlink(project: ProjectFiles) -> None:
    project.verify_root_unchanged()
    target = project.root / "sub" / "ephemeral.txt"
    project.write_text("sub/ephemeral.txt", "bye", create=True)
    assert target.exists()
    project.unlink("sub/ephemeral.txt")
    assert not target.exists()
    project.unlink("sub/ephemeral.txt", missing_ok=True)
    moved = project.root.with_name("moved-root")
    project.root.rename(moved)
    project.root.mkdir()
    with pytest.raises(PermissionError, match="root changed"):
        project.verify_root_unchanged()


def test_creation_is_explicit_and_creates_parents(project: ProjectFiles) -> None:
    with pytest.raises(FileNotFoundError):
        project.write_text("missing/child.txt", "no")
    assert not (project.root / "missing").exists()
    project.write_text("new/nested/file.txt", "contents", create=True)
    assert project.read_text("new/nested/file.txt") == "contents"
    project.write_text("new/nested/file.txt", "x", create=True)
    assert project.read_text("new/nested/file.txt") == "x"


def test_constructor_requires_existing_directory(tmp_path: Path) -> None:
    missing = tmp_path / "missing"
    with pytest.raises(FileNotFoundError):
        ProjectFiles(missing)
    assert not missing.exists()
    leaf = tmp_path / "file.txt"
    leaf.write_text("file", encoding="utf-8")
    with pytest.raises(NotADirectoryError):
        ProjectFiles(leaf)


def test_directory_is_not_a_readable_file(project: ProjectFiles) -> None:
    (project.root / "directory").mkdir()
    with pytest.raises(OSError, match="not a regular file"):
        project.read_bytes("directory")
    with pytest.raises(IsADirectoryError):
        project.read_text(".")


def test_open_handle_survives_close_and_close_is_idempotent(
    project: ProjectFiles,
) -> None:
    (project.root / "file.txt").write_text("before", encoding="utf-8")
    with project.open_text("file.txt", writable=True) as handle:
        project.close()
        project.close()
        assert handle.read() == "before"
        handle.seek(0)
        handle.write("after")
        handle.truncate()
    assert (project.root / "file.txt").read_text(encoding="utf-8") == "after"
    with pytest.raises(ValueError, match="closed"):
        project.read_bytes("file.txt")


def test_resolve_false_rejects_relative_and_parent_traversal(
    project: ProjectFiles,
) -> None:
    (project.root / "file.txt").write_text("inside", encoding="utf-8")
    with pytest.raises(PermissionError):
        project.read_text("file.txt", resolve=False)
    with pytest.raises(PermissionError):
        project.read_text(project.root / "sub" / ".." / "file.txt", resolve=False)
    assert project.read_text(project.root / "file.txt", resolve=False) == "inside"


@pytest.mark.parametrize("operation", ["read_text", "read_bytes", "write_text"])
@pytest.mark.parametrize("path_kind", ["absolute", "relative", "parent"])
def test_outside_paths_are_rejected(
    project: ProjectFiles, operation: str, path_kind: str
) -> None:
    outside = project.root.parent / "outside"
    outside.mkdir()
    target = outside / "file.txt"
    target.write_text("outside", encoding="utf-8")
    _create_dir_link(project.root / "parent", outside)
    paths = {
        "absolute": str(target),
        "relative": "../outside/file.txt",
        "parent": "parent/file.txt",
    }
    selected_path = paths[path_kind]
    with pytest.raises((ValueError, PermissionError)):
        _run_file_op(project, operation, selected_path)
    assert target.read_text(encoding="utf-8") == "outside"


@requires_posix
@pytest.mark.parametrize("operation", ["read_text", "read_bytes", "write_text"])
def test_outside_leaf_symlink_is_rejected(
    project: ProjectFiles, operation: str
) -> None:
    outside = project.root.parent / "outside"
    outside.mkdir()
    target = outside / "file.txt"
    target.write_text("outside", encoding="utf-8")
    (project.root / "leaf").symlink_to(target)
    with pytest.raises((ValueError, PermissionError)):
        _run_file_op(project, operation, "leaf")
    assert target.read_text(encoding="utf-8") == "outside"


@requires_posix
@pytest.mark.parametrize(
    ("path_flag", "search_flag", "expected"),
    [(1 << 28, 1 << 29, 1 << 28), (None, 1 << 29, 1 << 29), (None, None, os.O_RDONLY)],
    ids=["path-preferred", "search-only", "read-only-fallback"],
)
def test_directory_flags_preserve_no_follow(
    monkeypatch: pytest.MonkeyPatch,
    path_flag: int | None,
    search_flag: int | None,
    expected: int,
) -> None:
    for name, value in (("O_PATH", path_flag), ("O_SEARCH", search_flag)):
        if value is None:
            monkeypatch.delattr(os, name, raising=False)
        else:
            monkeypatch.setattr(os, name, value, raising=False)
    assert secure_files._directory_flags() == (
        expected | os.O_DIRECTORY | os.O_NOFOLLOW
    )


@requires_posix
@pytest.mark.skipif(
    not any(hasattr(os, name) for name in ("O_PATH", "O_SEARCH")),
    reason="requires search/path-only directory handles",
)
@pytest.mark.skipif(
    hasattr(os, "geteuid") and os.geteuid() == 0,
    reason="root bypasses directory permissions",
)
@pytest.mark.parametrize("location", ["ancestor", "root", "parent"])
def test_searchable_non_listable_directories_support_file_io(
    tmp_path: Path, location: str
) -> None:
    ancestor = tmp_path / "ancestor"
    root = ancestor / "project"
    parent = root / "nested"
    parent.mkdir(parents=True)
    target = parent / "file.txt"
    target.write_text("original content", encoding="utf-8")
    restricted = {"ancestor": ancestor, "root": root, "parent": parent}[location]
    restricted.chmod(0o300)
    files: ProjectFiles | None = None
    try:
        assert target.read_text(encoding="utf-8") == "original content"
        with pytest.raises(PermissionError):
            os.listdir(restricted)
        files = ProjectFiles(root)
        assert files.read_text("nested/file.txt") == "original content"
        files.write_text("nested/file.txt", "short")
        with files.open_text("nested/file.txt", writable=True) as handle:
            assert handle.read() == "short"
            handle.seek(0)
            handle.write("edited")
            handle.truncate()
        assert target.read_text(encoding="utf-8") == "edited"
        files.write_text("nested/new/file.txt", "created", create=True)
        assert (parent / "new" / "file.txt").read_text(encoding="utf-8") == "created"
    finally:
        if files is not None:
            files.close()
        restricted.chmod(0o700)


@requires_posix
@pytest.mark.skipif(
    hasattr(os, "geteuid") and os.geteuid() == 0,
    reason="root bypasses directory permissions",
)
def test_directory_search_permission_is_still_required(project: ProjectFiles) -> None:
    parent = project.root / "parent"
    parent.mkdir()
    target = parent / "file.txt"
    target.write_text("unchanged", encoding="utf-8")
    parent.chmod(0o600)
    try:
        with pytest.raises(PermissionError):
            target.read_text(encoding="utf-8")
        with pytest.raises(PermissionError):
            project.read_text("parent/file.txt")
        with pytest.raises(PermissionError):
            project.write_text("parent/file.txt", "changed")
    finally:
        parent.chmod(0o700)
    assert target.read_text(encoding="utf-8") == "unchanged"


@requires_posix
@pytest.mark.parametrize("create", [False, True])
def test_write_text_does_not_require_read_permission(
    project: ProjectFiles, monkeypatch: pytest.MonkeyPatch, create: bool
) -> None:
    target = project.root / "file.txt"
    if not create:
        target.write_text("old contents", encoding="utf-8")
        target.chmod(0o200)
    original_open = os.open
    write_opens: list[int] = []

    def require_write_only(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        if path == "file.txt":
            assert flags & os.O_ACCMODE == os.O_WRONLY
            assert not flags & os.O_TRUNC
            write_opens.append(flags)
        return original_open(path, flags, *args, **kwargs)

    _patch_open(monkeypatch, require_write_only)
    try:
        project.write_text("file.txt", "new", create=create)
    finally:
        if target.exists():
            target.chmod(0o600)
    assert len(write_opens) == 1
    assert target.read_text(encoding="utf-8") == "new"


@requires_posix
@pytest.mark.parametrize("directory_link", [False, True])
def test_in_root_symlinks_are_supported(
    project: ProjectFiles, directory_link: bool
) -> None:
    target = project.root / "actual"
    target.mkdir()
    (target / "file.txt").write_text("before", encoding="utf-8")
    link = project.root / "link"
    link.symlink_to(target if directory_link else target / "file.txt")
    path = "link/file.txt" if directory_link else "link"
    assert project.read_text(path) == "before"
    project.write_text(path, "after")
    assert (target / "file.txt").read_text(encoding="utf-8") == "after"


@requires_posix
def test_dangling_in_root_symlink_can_be_created(project: ProjectFiles) -> None:
    (project.root / "link").symlink_to(project.root / "nested" / "new.txt")
    project.write_text("link", "created", create=True)
    assert project.read_text("nested/new.txt") == "created"
    assert (project.root / "link").is_symlink()


@requires_posix
@pytest.mark.parametrize("swap_parent", [False, True])
@pytest.mark.parametrize("writable", [False, True])
def test_swap_at_open_never_follows_symlink(
    project: ProjectFiles,
    monkeypatch: pytest.MonkeyPatch,
    swap_parent: bool,
    writable: bool,
) -> None:
    parent = project.root / "parent"
    parent.mkdir()
    leaf = parent / "file.txt"
    leaf.write_text("inside", encoding="utf-8")
    outside = project.root.parent / "outside"
    outside.mkdir()
    target = outside / "file.txt"
    target.write_text("outside", encoding="utf-8")
    original_open = os.open
    swapped = False

    def swap(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        nonlocal swapped
        expected = "parent" if swap_parent else "file.txt"
        if path == expected and kwargs.get("dir_fd") is not None and not swapped:
            swapped = True
            victim = parent if swap_parent else leaf
            victim.rename(victim.with_name("saved"))
            victim.symlink_to(outside if swap_parent else target)
        return original_open(path, flags, *args, **kwargs)

    _patch_open(monkeypatch, swap)
    op_name = "write_text" if writable else "read_bytes"
    with pytest.raises(OSError):
        _run_file_op(project, op_name, "parent/file.txt")
    assert swapped
    assert target.read_text(encoding="utf-8") == "outside"


@requires_posix
@pytest.mark.parametrize("mkdir_loses_race", [False, True])
def test_mkdir_race_reopens_without_following_symlinks(
    project: ProjectFiles,
    monkeypatch: pytest.MonkeyPatch,
    mkdir_loses_race: bool,
) -> None:
    outside = project.root.parent / "outside"
    outside.mkdir()
    target = outside / "file.txt"
    target.write_text("outside", encoding="utf-8")
    original_mkdir = os.mkdir
    swapped = False

    def swap(path: Any, *args: Any, **kwargs: Any) -> None:
        nonlocal swapped
        if path == "new" and kwargs.get("dir_fd") is not None:
            swapped = True
            if not mkdir_loses_race:
                original_mkdir(path, *args, **kwargs)
                (project.root / "new").rmdir()
            (project.root / "new").symlink_to(outside, target_is_directory=True)
            if mkdir_loses_race:
                raise FileExistsError(errno.EEXIST, "competing mkdir")
            return
        original_mkdir(path, *args, **kwargs)

    monkeypatch.setattr(os, "mkdir", swap)
    with pytest.raises(OSError):
        project.write_text("new/file.txt", "changed", create=True)
    assert swapped
    assert target.read_text(encoding="utf-8") == "outside"


@requires_posix
def test_root_pathname_replacement_keeps_pinned_directory(
    project: ProjectFiles,
) -> None:
    (project.root / "file.txt").write_text("original", encoding="utf-8")
    moved = project.root.with_name("moved")
    project.root.rename(moved)
    project.root.mkdir()
    (project.root / "file.txt").write_text("replacement", encoding="utf-8")
    assert project.read_text("file.txt") == "original"
    project.write_text("file.txt", "updated")
    assert (moved / "file.txt").read_text(encoding="utf-8") == "updated"
    assert (project.root / "file.txt").read_text(encoding="utf-8") == "replacement"


@requires_posix
@pytest.mark.parametrize("swap_ancestor", [False, True])
def test_root_pinning_checks_every_ancestor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, swap_ancestor: bool
) -> None:
    ancestor = tmp_path / "ancestor"
    root = ancestor / "project"
    root.mkdir(parents=True)
    outside = tmp_path / "outside"
    (outside / "project").mkdir(parents=True)
    original_open = os.open
    swapped = False
    opened: list[int] = []
    closed: list[int] = []
    original_close = os.close

    def track_close(descriptor: int) -> None:
        closed.append(descriptor)
        original_close(descriptor)

    def swap(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        nonlocal swapped
        expected = "ancestor" if swap_ancestor else "project"
        if path == expected and kwargs.get("dir_fd") is not None and not swapped:
            swapped = True
            victim = ancestor if swap_ancestor else root
            victim.rename(victim.with_name("saved"))
            victim.symlink_to(outside if swap_ancestor else outside / "project")
        assert flags & os.O_NOFOLLOW
        assert flags & os.O_DIRECTORY
        descriptor = original_open(path, flags, *args, **kwargs)
        opened.append(descriptor)
        return descriptor

    _patch_open(monkeypatch, swap)
    monkeypatch.setattr(os, "close", track_close)
    with pytest.raises(OSError):
        ProjectFiles(root)
    assert swapped
    assert opened
    assert sorted(opened) == sorted(closed)


@requires_posix
@pytest.mark.parametrize("writable", [False, True])
def test_fifo_is_nonblocking_and_rejected_before_fdopen(
    project: ProjectFiles, monkeypatch: pytest.MonkeyPatch, writable: bool
) -> None:
    fifo = project.root / "fifo"
    os.mkfifo(fifo)
    original_open = os.open
    checked_nonblock = False

    def inspect_open(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        nonlocal checked_nonblock
        if path == "fifo":
            assert flags & os.O_NONBLOCK
            assert not flags & os.O_TRUNC
            checked_nonblock = True
        return original_open(path, flags, *args, **kwargs)

    def forbid_fdopen(*args: Any, **kwargs: Any) -> None:
        pytest.fail("non-regular descriptor reached fdopen")

    _patch_open(monkeypatch, inspect_open)
    monkeypatch.setattr(os, "fdopen", forbid_fdopen)
    cm = project.open_text("fifo", writable=writable)
    with pytest.raises(OSError, match="not a regular file"):
        _enter_and_fail(cm, "FIFO was accepted")
    assert checked_nonblock


@requires_posix
def test_regular_file_check_precedes_any_truncation(
    project: ProjectFiles, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = project.root / "file.txt"
    target.write_text("must survive", encoding="utf-8")
    checked: list[int] = []

    def reject(descriptor: int) -> os.stat_result:
        assert target.read_text(encoding="utf-8") == "must survive"
        checked.append(descriptor)
        return os.stat_result((stat.S_IFIFO, 0, 0, 0, 0, 0, 0, 0, 0, 0))

    with monkeypatch.context() as scoped:
        scoped.setattr(os, "fstat", reject)
        with pytest.raises(OSError, match="not a regular file"):
            project.write_text("file.txt", "bad", create=True)
    assert len(checked) == 1
    assert target.read_text(encoding="utf-8") == "must survive"


@requires_posix
def test_close_cannot_race_descriptor_duplication(
    project: ProjectFiles, monkeypatch: pytest.MonkeyPatch
) -> None:
    (project.root / "file.txt").write_text("contents", encoding="utf-8")
    original_dup = os.dup
    entered_dup = threading.Event()
    close_started = threading.Event()
    close_finished = threading.Event()
    errors: list[BaseException] = []

    def close() -> None:
        try:
            if not entered_dup.wait(timeout=5):
                errors.append(TimeoutError("timed out waiting for dup"))
                return
            close_started.set()
            project.close()
            close_finished.set()
        except BaseException as error:
            errors.append(error)

    def inspect_dup(descriptor: int) -> int:
        entered_dup.set()
        assert close_started.wait(timeout=5)
        assert project._lock.locked()
        assert not close_finished.is_set()
        return original_dup(descriptor)

    monkeypatch.setattr(os, "dup", inspect_dup)
    closer = threading.Thread(target=close)
    closer.start()
    try:
        assert project.read_text("file.txt") == "contents"
    finally:
        entered_dup.set()
        closer.join(timeout=5)
    assert not closer.is_alive()
    assert not errors
    assert close_finished.is_set()


@requires_posix
def test_garbage_collection_releases_root_descriptor(tmp_path: Path) -> None:
    files = ProjectFiles(tmp_path)
    descriptor = files._root_fd
    assert descriptor is not None
    reference = weakref.ref(files)
    del files
    gc.collect()
    assert reference() is None
    with pytest.raises(OSError) as error:
        os.fstat(descriptor)
    assert error.value.errno == errno.EBADF


@requires_posix
@pytest.mark.parametrize("failure", ["missing", "outside", "fstat", "fdopen", "body"])
def test_operation_errors_release_all_owned_descriptors(
    project: ProjectFiles, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    (project.root / "file.txt").write_text("contents", encoding="utf-8")
    owned: list[int] = []
    released: list[int] = []
    original_open = os.open
    original_dup = os.dup
    original_close = os.close
    original_fstat = os.fstat

    def track_open(*args: Any, **kwargs: Any) -> int:
        descriptor = original_open(*args, **kwargs)
        owned.append(descriptor)
        return descriptor

    def track_dup(descriptor: int) -> int:
        duplicate = original_dup(descriptor)
        owned.append(duplicate)
        return duplicate

    def track_close(descriptor: int) -> None:
        released.append(descriptor)
        original_close(descriptor)

    def fail_fdopen(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("fdopen failed")

    def fail_fstat(descriptor: int) -> os.stat_result:
        if descriptor in owned:
            raise OSError(errno.EIO, "fstat failed")
        return original_fstat(descriptor)

    path = {"missing": "missing/file.txt", "outside": "../outside.txt"}.get(
        failure, "file.txt"
    )
    with monkeypatch.context() as scoped:
        _patch_open(scoped, track_open)
        scoped.setattr(os, "dup", track_dup)
        scoped.setattr(os, "close", track_close)
        if failure == "fdopen":
            scoped.setattr(os, "fdopen", fail_fdopen)
        elif failure == "fstat":
            scoped.setattr(os, "fstat", fail_fstat)
        with pytest.raises((OSError, RuntimeError)):
            _open_and_raise(project, path)
    assert owned
    assert sorted(owned) == sorted(released)


@pytest.mark.parametrize(
    "missing",
    [
        "unknown-os",
        "win32-no-windll",
        "dir_fd",
        "O_NOFOLLOW",
        "O_DIRECTORY",
        "O_NONBLOCK",
    ],
)
@pytest.mark.parametrize("operation", ["read_text", "read_bytes", "write_text"])
def test_unsupported_platform_defers_explicit_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, missing: str, operation: str
) -> None:
    if missing == "unknown-os":
        monkeypatch.setattr(secure_files.sys, "platform", "plan9")
        monkeypatch.setattr(secure_files, "_os_name", lambda: "plan9")
    elif missing == "win32-no-windll":
        monkeypatch.setattr(secure_files.sys, "platform", "win32")
        monkeypatch.setattr(win_sf.sys, "platform", "win32")
        monkeypatch.delattr(ctypes, "WinDLL", raising=False)
    else:
        monkeypatch.setattr(secure_files.sys, "platform", "linux")
        monkeypatch.setattr(secure_files, "_os_name", lambda: "posix")
        if missing == "dir_fd":
            monkeypatch.setattr(os, "supports_dir_fd", set())
        else:
            monkeypatch.delattr(os, missing, raising=False)
    files = ProjectFiles(tmp_path)
    assert files.root == tmp_path.resolve()
    assert files._root_fd is None
    assert files._win_root_id is None
    with pytest.raises(OSError) as error:
        _run_file_op(files, operation, "new/file.txt", content="no")
    assert error.value.errno == errno.ENOTSUP
    assert "requires" in str(error.value)
    assert not (tmp_path / "new").exists()
    files.close()


class _FakeWinOps:
    """In-memory test double for `_WinHandleOps` to test Windows NT logic cross-platform."""

    def __init__(self, backing_file: Path) -> None:
        self.backing_file = backing_file
        self.next_handle = 100
        self.open_handles: dict[int, tuple[str, int, win_sf.RootIdentity]] = {}
        self.closed_handles: list[int] = []
        self.calls: list[tuple[str, int, int]] = []
        self.attrs_by_name: dict[str, int] = {}
        self.id_by_name: dict[str, win_sf.RootIdentity] = {}
        self.missing_once: set[str] = set()
        self.collide_create: dict[str, int] = {}
        self.file_type = win_sf._FILE_TYPE_DISK
        self.fail_osfhandle = False
        self.deleted: list[str] = []
        self.fail_rename = False
        self.renamed: list[tuple[str, str, str]] = []

    def _alloc(self, name: str, default_attrs: int) -> int:
        handle = self.next_handle
        self.next_handle += 1
        attrs = self.attrs_by_name.get(name, default_attrs)
        identity = self.id_by_name.get(name, (1, 0, hash(name) & 0xFFFFFFFF))
        self.open_handles[handle] = (name, attrs, identity)
        return handle

    def open_anchor(self, anchor_path: str) -> int:
        return self._alloc(anchor_path, win_sf._FILE_ATTRIBUTE_DIRECTORY)

    def nt_open_relative(
        self,
        parent_handle: int,
        component: str,
        desired_access: int,
        disposition: int,
        create_options: int,
        path_for_error: str,
    ) -> int:
        assert parent_handle in self.open_handles
        assert create_options & win_sf._FILE_OPEN_REPARSE_POINT
        self.calls.append((component, disposition, create_options))
        if component in self.missing_once and disposition == win_sf._FILE_OPEN:
            self.missing_once.remove(component)
            raise FileNotFoundError(errno.ENOENT, "missing", path_for_error)
        if component in self.collide_create and disposition == win_sf._FILE_CREATE:
            swapped_attrs = self.collide_create.pop(component)
            self.attrs_by_name[component] = swapped_attrs
            raise FileExistsError(errno.EEXIST, "collision", path_for_error)
        is_dir = bool(create_options & win_sf._FILE_DIRECTORY_FILE)
        default_attrs = (
            win_sf._FILE_ATTRIBUTE_DIRECTORY
            if is_dir
            else win_sf._FILE_ATTRIBUTE_NORMAL
        )
        return self._alloc(component, default_attrs)

    def query_info(
        self, handle: int, path_for_error: str
    ) -> tuple[int, win_sf.RootIdentity]:
        _, attrs, identity = self.open_handles[handle]
        return attrs, identity

    def get_file_type(self, handle: int) -> int:
        assert handle in self.open_handles
        return self.file_type

    def close_handle(self, handle: int) -> None:
        assert handle in self.open_handles
        del self.open_handles[handle]
        self.closed_handles.append(handle)

    def open_osfhandle(self, handle: int, crt_flags: int) -> int:
        assert handle in self.open_handles
        if self.fail_osfhandle:
            raise OSError(errno.EMFILE, "too many descriptors")
        del self.open_handles[handle]
        self.closed_handles.append(handle)
        return os.open(self.backing_file, os.O_RDWR | getattr(os, "O_BINARY", 0))

    def mark_delete(self, handle: int, path_for_error: str) -> None:
        assert handle in self.open_handles
        name, _, _ = self.open_handles[handle]
        self.deleted.append(name)

    def rename_over(
        self, handle: int, parent_handle: int, name: str, path_for_error: str
    ) -> None:
        if self.fail_rename:
            raise PermissionError(errno.EACCES, "in use", path_for_error)
        source, folder = self.open_handles[handle], self.open_handles[parent_handle]
        self.renamed.append((source[0], folder[0], name))


def test_win_ops_pins_root_and_walks_regular_file(tmp_path: Path) -> None:
    backing = tmp_path / "backing.txt"
    backing.write_text("hello windows", encoding="utf-8")
    root = tmp_path / "proj"
    root.mkdir()
    ops = _FakeWinOps(backing)
    root_id = win_sf.pin_root_identity(root, ops=ops)
    assert not ops.open_handles
    with win_sf.open_confined_fd_windows(
        root,
        root_id,
        ("sub", "file.txt"),
        "sub/file.txt",
        access_mode=os.O_RDONLY,
        create=False,
        ops=ops,
    ) as fd:
        with os.fdopen(fd, "r", encoding="utf-8", closefd=False) as handle:
            assert handle.read() == "hello windows"
    assert not ops.open_handles
    assert any(name == "sub" for name, _, _ in ops.calls)
    assert any(name == "file.txt" for name, _, _ in ops.calls)


@pytest.mark.parametrize("reparse_target", ["ancestor", "child_dir", "leaf"])
def test_win_ops_rejects_ancestor_and_child_reparse_points(
    tmp_path: Path, reparse_target: str
) -> None:
    backing = tmp_path / "backing.txt"
    backing.write_text("data", encoding="utf-8")
    root = tmp_path / "ancestor" / "proj"
    root.mkdir(parents=True)
    ops = _FakeWinOps(backing)
    if reparse_target == "ancestor":
        ops.attrs_by_name["ancestor"] = (
            win_sf._FILE_ATTRIBUTE_DIRECTORY | win_sf._FILE_ATTRIBUTE_REPARSE_POINT
        )
        with pytest.raises(OSError) as err:
            win_sf.pin_root_identity(root, ops=ops)
        assert err.value.errno == errno.ELOOP
        assert not ops.open_handles
        return
    root_id = win_sf.pin_root_identity(root, ops=ops)
    if reparse_target == "child_dir":
        ops.attrs_by_name["sub"] = (
            win_sf._FILE_ATTRIBUTE_DIRECTORY | win_sf._FILE_ATTRIBUTE_REPARSE_POINT
        )
    else:
        ops.attrs_by_name["file.txt"] = win_sf._FILE_ATTRIBUTE_REPARSE_POINT
    cm = win_sf.open_confined_fd_windows(
        root,
        root_id,
        ("sub", "file.txt"),
        "sub/file.txt",
        access_mode=os.O_RDONLY,
        create=False,
        ops=ops,
    )
    with pytest.raises(OSError) as err:
        _enter_and_fail(cm, "reparse point was accepted")
    assert err.value.errno == errno.ELOOP
    assert not ops.open_handles


def test_win_ops_rejects_changed_root_identity(tmp_path: Path) -> None:
    backing = tmp_path / "backing.txt"
    backing.write_text("data", encoding="utf-8")
    root = tmp_path / "proj"
    root.mkdir()
    ops = _FakeWinOps(backing)
    root_id = win_sf.pin_root_identity(root, ops=ops)
    ops.id_by_name["proj"] = (999, 0, 12345)
    cm = win_sf.open_confined_fd_windows(
        root,
        root_id,
        ("file.txt",),
        "file.txt",
        access_mode=os.O_RDONLY,
        create=False,
        ops=ops,
    )
    with pytest.raises(PermissionError, match="root changed"):
        _enter_and_fail(cm, "changed root was accepted")
    assert not ops.open_handles


@pytest.mark.parametrize("swapped_to_reparse", [False, True])
def test_win_ops_mkdir_collision_reopens_and_checks_reparse(
    tmp_path: Path, swapped_to_reparse: bool
) -> None:
    backing = tmp_path / "backing.txt"
    backing.write_text("ok", encoding="utf-8")
    root = tmp_path / "proj"
    root.mkdir()
    ops = _FakeWinOps(backing)
    root_id = win_sf.pin_root_identity(root, ops=ops)
    ops.missing_once.add("newdir")
    ops.collide_create["newdir"] = (
        win_sf._FILE_ATTRIBUTE_DIRECTORY | win_sf._FILE_ATTRIBUTE_REPARSE_POINT
        if swapped_to_reparse
        else win_sf._FILE_ATTRIBUTE_DIRECTORY
    )
    if swapped_to_reparse:
        cm = win_sf.open_confined_fd_windows(
            root,
            root_id,
            ("newdir", "file.txt"),
            "newdir/file.txt",
            access_mode=os.O_WRONLY,
            create=True,
            ops=ops,
        )
        with pytest.raises(OSError) as err:
            _enter_and_fail(cm, "reparse dir after collision was accepted")
        assert err.value.errno == errno.ELOOP
    else:
        with win_sf.open_confined_fd_windows(
            root,
            root_id,
            ("newdir", "file.txt"),
            "newdir/file.txt",
            access_mode=os.O_WRONLY,
            create=True,
            ops=ops,
        ):
            pass
    assert not ops.open_handles


@pytest.mark.parametrize(
    ("bad_parts", "file_type", "leaf_attrs", "expected_exc"),
    [
        (("file.txt:ads",), win_sf._FILE_TYPE_DISK, 0, PermissionError),
        (("..", "file.txt"), win_sf._FILE_TYPE_DISK, 0, PermissionError),
        (("a\\b",), win_sf._FILE_TYPE_DISK, 0, PermissionError),
        (("file.txt",), 0x0002, win_sf._FILE_ATTRIBUTE_NORMAL, OSError),
        (("file.txt",), win_sf._FILE_TYPE_DISK, win_sf._FILE_ATTRIBUTE_DEVICE, OSError),
        (
            ("file.txt",),
            win_sf._FILE_TYPE_DISK,
            win_sf._FILE_ATTRIBUTE_DIRECTORY,
            IsADirectoryError,
        ),
    ],
)
def test_win_ops_rejects_non_disk_device_and_ads_components(
    tmp_path: Path,
    bad_parts: tuple[str, ...],
    file_type: int,
    leaf_attrs: int,
    expected_exc: type[Exception],
) -> None:
    backing = tmp_path / "backing.txt"
    backing.write_text("ok", encoding="utf-8")
    root = tmp_path / "proj"
    root.mkdir()
    ops = _FakeWinOps(backing)
    root_id = win_sf.pin_root_identity(root, ops=ops)
    ops.file_type = file_type
    if leaf_attrs:
        ops.attrs_by_name[bad_parts[-1]] = leaf_attrs
    cm = win_sf.open_confined_fd_windows(
        root,
        root_id,
        bad_parts,
        "/".join(bad_parts),
        access_mode=os.O_RDONLY,
        create=False,
        ops=ops,
    )
    with pytest.raises(expected_exc):
        _enter_and_fail(cm, "invalid component or device was accepted")
    assert not ops.open_handles


def test_win_ops_open_osfhandle_failure_releases_handles(tmp_path: Path) -> None:
    backing = tmp_path / "backing.txt"
    backing.write_text("ok", encoding="utf-8")
    root = tmp_path / "proj"
    root.mkdir()
    ops = _FakeWinOps(backing)
    root_id = win_sf.pin_root_identity(root, ops=ops)
    ops.fail_osfhandle = True
    cm = win_sf.open_confined_fd_windows(
        root,
        root_id,
        ("file.txt",),
        "file.txt",
        access_mode=os.O_RDONLY,
        create=False,
        ops=ops,
    )
    with pytest.raises(OSError) as err:
        _enter_and_fail(cm, "open_osfhandle failure should abort")
    assert err.value.errno == errno.EMFILE
    assert not ops.open_handles


def test_win_ops_unlink_confined_rejects_reparse_and_releases_handles(
    tmp_path: Path,
) -> None:
    backing = tmp_path / "backing.txt"
    backing.write_text("ok", encoding="utf-8")
    root = tmp_path / "proj"
    root.mkdir()
    ops = _FakeWinOps(backing)
    root_id = win_sf.pin_root_identity(root, ops=ops)
    win_sf.unlink_confined_windows(
        root, root_id, ("sub", "victim.txt"), "sub/victim.txt", ops=ops
    )
    assert ops.deleted == ["victim.txt"]
    assert not ops.open_handles

    ops.attrs_by_name["link.txt"] = win_sf._FILE_ATTRIBUTE_REPARSE_POINT
    with pytest.raises(OSError) as err:
        win_sf.unlink_confined_windows(
            root, root_id, ("link.txt",), "link.txt", ops=ops
        )
    assert err.value.errno == errno.ELOOP
    assert ops.deleted == ["victim.txt"]
    assert not ops.open_handles


def _replace_on_windows(root: Path, ops: _FakeWinOps, *parts: str) -> None:
    root_id = win_sf.pin_root_identity(root, ops=ops)
    win_sf.replace_confined_windows(
        root, root_id, parts, "/".join(parts), b"new", "own.tmp", ops=ops
    )


def test_win_ops_replace_renames_a_new_file_inside_the_held_folder(
    tmp_path: Path,
) -> None:
    backing = tmp_path / "backing.txt"
    backing.write_bytes(b"")
    root = tmp_path / "proj"
    root.mkdir()
    ops = _FakeWinOps(backing)

    _replace_on_windows(root, ops, "sub", "file.txt")

    assert backing.read_bytes() == b"new"
    assert ops.renamed == [("own.tmp", "sub", "file.txt")]
    made = [call[:2] for call in ops.calls if call[1] == win_sf._FILE_CREATE]
    assert made == [("own.tmp", win_sf._FILE_CREATE)]
    assert ops.deleted == []
    assert not ops.open_handles


def test_win_ops_replace_deletes_no_file_it_did_not_make(tmp_path: Path) -> None:
    backing = tmp_path / "backing.txt"
    backing.write_bytes(b"")
    root = tmp_path / "proj"
    root.mkdir()
    ops = _FakeWinOps(backing)
    ops.collide_create = {"own.tmp": win_sf._FILE_ATTRIBUTE_NORMAL}

    with pytest.raises(FileExistsError):
        _replace_on_windows(root, ops, "sub", "file.txt")

    assert ops.deleted == []
    assert ops.renamed == []
    assert backing.read_bytes() == b""
    assert not ops.open_handles


def test_win_ops_replace_follows_no_reparse_point_and_leaves_no_temp_file(
    tmp_path: Path,
) -> None:
    backing = tmp_path / "backing.txt"
    backing.write_bytes(b"")
    root = tmp_path / "proj"
    root.mkdir()
    reparse = win_sf._FILE_ATTRIBUTE_REPARSE_POINT

    ops = _FakeWinOps(backing)
    ops.attrs_by_name["sub"] = win_sf._FILE_ATTRIBUTE_DIRECTORY | reparse
    with pytest.raises(OSError) as err:
        _replace_on_windows(root, ops, "sub", "file.txt")
    assert err.value.errno == errno.ELOOP
    assert ops.renamed == []
    assert backing.read_bytes() == b""
    assert not ops.open_handles

    ops = _FakeWinOps(backing)
    ops.fail_rename = True
    with pytest.raises(PermissionError):
        _replace_on_windows(root, ops, "sub", "file.txt")
    assert ops.deleted == ["own.tmp"]
    assert not ops.open_handles

    ops = _FakeWinOps(backing)
    with pytest.raises(PermissionError, match="Invalid path component"):
        _replace_on_windows(root, ops, "file.txt:stream")
    assert not ops.open_handles


@pytest.mark.skipif(sys.maxsize < 2**32, reason="the layout differs on 32 bits")
def test_win_ops_rename_information_is_laid_out_as_windows_reads_it() -> None:
    # A name beyond the 16-bit range takes two units.
    name = "a\U0001f600"
    encoded = name.encode("utf-16-le")
    raw = bytes(win_sf._rename_information(0x1234, name, 3))
    assert raw[:20] == struct.pack("<I4xQI", 3, 0x1234, len(encoded))
    assert raw[20 : 20 + len(encoded)] == encoded
    assert len(bytes(win_sf._rename_information(1, "a", 1))) >= 24


class _FakeNtdll:
    """Answers each rename request in turn, and notes its class and flags."""

    def __init__(self, *answers: int) -> None:
        self.answers = list(answers)
        self.asked: list[tuple[int, int]] = []

    def NtSetInformationFile(  # noqa: N802 - the name Windows gives it
        self, _handle: Any, _status: Any, info: Any, _size: int, kind: int
    ) -> int:
        self.asked.append((kind, bytes(info._obj)[0]))
        return self.answers.pop(0)

    def RtlNtStatusToDosError(self, _status: int) -> int:  # noqa: N802
        return 5


# FileRenameInformationEx, asked to replace a file that is open, and
# FileRenameInformation, asked to replace one.
_RENAME_ANY, _RENAME_CLOSED = (65, 3), (10, 1)


@pytest.mark.parametrize(
    ("answers", "asked"),
    [((0,), [_RENAME_ANY]), ((0xC000000D, 0), [_RENAME_ANY, _RENAME_CLOSED])],
)
def test_win_ops_rename_asks_for_more_only_where_it_is_supported(
    answers: tuple[int, ...], asked: list[tuple[int, int]]
) -> None:
    ops = win_sf._NativeWinOps.__new__(win_sf._NativeWinOps)
    ops._ntdll = ntdll = _FakeNtdll(*answers)

    ops.rename_over(1, 2, "file.txt", "file.txt")

    assert ntdll.asked == asked


def test_win_ops_rename_reports_a_file_windows_will_not_replace() -> None:
    ops = win_sf._NativeWinOps.__new__(win_sf._NativeWinOps)
    ops._ntdll = ntdll = _FakeNtdll(0xC000000D, win_sf._STATUS_ACCESS_DENIED)

    with pytest.raises(PermissionError):
        ops.rename_over(1, 2, "file.txt", "file.txt")

    assert ntdll.asked == [_RENAME_ANY, _RENAME_CLOSED]


@pytest.mark.parametrize(
    ("status", "expected_type"),
    [
        (win_sf._STATUS_OBJECT_NAME_NOT_FOUND, FileNotFoundError),
        (win_sf._STATUS_OBJECT_PATH_NOT_FOUND, FileNotFoundError),
        (win_sf._STATUS_OBJECT_NAME_COLLISION, FileExistsError),
        (win_sf._STATUS_FILE_IS_A_DIRECTORY, IsADirectoryError),
        (win_sf._STATUS_NOT_A_DIRECTORY, NotADirectoryError),
        (win_sf._STATUS_ACCESS_DENIED, PermissionError),
        (0xC0000001, OSError),
    ],
)
def test_win_ops_ntstatus_exception_mapping(
    status: int, expected_type: type[OSError]
) -> None:
    exc = win_sf._ntstatus_to_exception(status, "target.txt", dos_error=None)
    assert isinstance(exc, expected_type)


@pytest.mark.parametrize(
    ("anchor", "expected"),
    [
        ("C:\\", "\\\\?\\C:\\"),
        ("\\\\server\\share\\", "\\\\?\\UNC\\server\\share\\"),
        ("\\\\?\\C:\\", "\\\\?\\C:\\"),
    ],
)
def test_win_ops_extended_anchor_formatting(anchor: str, expected: str) -> None:
    assert win_sf._extended_anchor(anchor) == expected


def test_replace_writes_a_file_in_one_step(project: ProjectFiles) -> None:
    target = project.root / "new" / "folder" / "file.txt"

    project.replace_bytes("new/folder/file.txt", b"one")
    assert target.read_bytes() == b"one"
    with project.open_bytes("new/folder/file.txt") as reading:
        project.replace_bytes(target, b"two", resolve=False)
        assert reading.read() == b"one"

    assert target.read_bytes() == b"two"
    assert [path.name for path in target.parent.iterdir()] == ["file.txt"]


@requires_posix
def test_replace_keeps_or_sets_the_permission_bits(project: ProjectFiles) -> None:
    script = project.root / "script.sh"
    script.write_bytes(b"one")
    script.chmod(0o750)

    project.replace_bytes("script.sh", b"two")
    assert stat.S_IMODE(script.stat().st_mode) == 0o750
    project.replace_bytes("script.sh", b"three", mode=0o640)
    assert stat.S_IMODE(script.stat().st_mode) == 0o640


@pytest.mark.parametrize("path", ["../outside.txt", "."])
def test_replace_refuses_a_path_that_is_no_file_of_the_project(
    project: ProjectFiles, path: str
) -> None:
    with pytest.raises((PermissionError, IsADirectoryError)):
        project.replace_bytes(path, b"new")
    assert list(project.root.parent.iterdir()) == [project.root]
    assert list(project.root.iterdir()) == []


def test_a_failed_replace_leaves_the_file_and_no_other(project: ProjectFiles) -> None:
    folder = project.root / "taken"
    folder.mkdir()
    (folder / "kept.txt").write_bytes(b"kept")

    with pytest.raises(OSError):
        project.replace_bytes("taken", b"new")

    assert [path.name for path in project.root.iterdir()] == ["taken"]
    assert (folder / "kept.txt").read_bytes() == b"kept"


@pytest.mark.parametrize("swapped", ["parent", "temp"])
def test_replace_writes_through_no_link(
    project: ProjectFiles, swapped: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    outside = project.root.parent / "outside"
    outside.mkdir()
    (outside / "file.txt").write_bytes(b"outside")
    parent = project.root / "parent"
    parent.mkdir()
    (parent / "file.txt").write_bytes(b"inside")
    resolved = project.resolve_path("parent/file.txt")
    if swapped == "parent":
        parent.rename(project.root / "saved")
        _create_dir_link(parent, outside)
        with pytest.raises(OSError):
            project.replace_bytes(resolved, b"new", resolve=False)
    else:
        if sys.platform == "win32":
            pytest.skip("creating a file symlink needs a privilege on Windows")
        monkeypatch.setattr(secure_files, "_temp_name", lambda: "own.tmp")
        (parent / "own.tmp").symlink_to(outside / "file.txt")
        with pytest.raises(FileExistsError):
            project.replace_bytes(resolved, b"new", resolve=False)
        assert (parent / "own.tmp").is_symlink()
        assert (parent / "file.txt").read_bytes() == b"inside"

    assert (outside / "file.txt").read_bytes() == b"outside"
    assert [path.name for path in outside.iterdir()] == ["file.txt"]


@requires_posix
def test_replace_keeps_to_the_held_folder_when_its_name_is_swapped(
    project: ProjectFiles, monkeypatch: pytest.MonkeyPatch
) -> None:
    outside = project.root.parent / "outside"
    outside.mkdir()
    (outside / "file.txt").write_bytes(b"outside")
    parent = project.root / "parent"
    parent.mkdir()
    original_open = os.open

    def swap(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        if path == "own.tmp":
            parent.rename(project.root / "saved")
            parent.symlink_to(outside, target_is_directory=True)
        return original_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(secure_files, "_temp_name", lambda: "own.tmp")
    _patch_open(monkeypatch, swap)
    project.replace_bytes("parent/file.txt", b"new")

    assert (project.root / "saved" / "file.txt").read_bytes() == b"new"
    assert (outside / "file.txt").read_bytes() == b"outside"
    assert [path.name for path in outside.iterdir()] == ["file.txt"]


@requires_windows
def test_windows_live_in_root_junction_is_supported(project: ProjectFiles) -> None:
    actual = project.root / "actual"
    actual.mkdir()
    (actual / "file.txt").write_text("before", encoding="utf-8")
    _create_dir_link(project.root / "link", actual)
    assert project.read_text("link/file.txt") == "before"
    project.write_text("link/file.txt", "after")
    assert (actual / "file.txt").read_text(encoding="utf-8") == "after"


@requires_windows
@pytest.mark.parametrize("writable", [False, True])
def test_windows_live_junction_swap_after_resolution_is_rejected(
    project: ProjectFiles, writable: bool
) -> None:
    parent = project.root / "parent"
    parent.mkdir()
    (parent / "file.txt").write_text("inside", encoding="utf-8")
    outside = project.root.parent / "outside"
    outside.mkdir()
    target = outside / "file.txt"
    target.write_text("outside", encoding="utf-8")
    resolved = project.resolve_path("parent/file.txt")
    parent.rename(project.root / "saved")
    _create_dir_link(parent, outside)
    op_name = "write_text" if writable else "read_bytes"
    with pytest.raises(OSError) as err:
        _run_file_op(project, op_name, resolved, resolve=False)
    assert err.value.errno == errno.ELOOP
    assert target.read_text(encoding="utf-8") == "outside"


@requires_windows
def test_windows_live_root_replacement_is_rejected(project: ProjectFiles) -> None:
    (project.root / "file.txt").write_text("original", encoding="utf-8")
    moved = project.root.with_name("moved")
    project.root.rename(moved)
    project.root.mkdir()
    (project.root / "file.txt").write_text("replacement", encoding="utf-8")
    with pytest.raises(PermissionError, match="root changed"):
        project.read_text("file.txt")
    assert (moved / "file.txt").read_text(encoding="utf-8") == "original"
    assert (project.root / "file.txt").read_text(encoding="utf-8") == "replacement"


@requires_windows
def test_windows_project_files_allows_root_cleanup_without_explicit_close(
    tmp_path: Path,
) -> None:
    root = tmp_path / "ephemeral"
    root.mkdir()
    (root / "file.txt").write_text("hello", encoding="utf-8")
    files = ProjectFiles(root)
    assert files.read_text("file.txt") == "hello"
    shutil.rmtree(root)
    assert not root.exists()
