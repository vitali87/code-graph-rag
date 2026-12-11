"""Handle-relative access to regular files beneath a pinned project root."""

from __future__ import annotations

import errno
import os
import stat
import sys
import threading
import weakref
from collections.abc import Generator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import BinaryIO, TextIO

from . import _win_secure_files as _win

_WIN32 = "win32"
_ENCODING_UTF8 = "utf-8"
_ERR_OUTSIDE_ROOT = "Path is outside the project root"
_ERR_IS_ROOT = "Path is the project root"
_ERR_IS_DIR = "Path is a directory (not a regular file)"
_ERR_NOT_REGULAR = "Path is not a regular file"
_ERR_CLOSED = "ProjectFiles is closed"


def _posix_unsupported_reason() -> str | None:
    if any(
        not hasattr(os, flag) for flag in ("O_DIRECTORY", "O_NOFOLLOW", "O_NONBLOCK")
    ):
        return (
            "secure project file access requires O_DIRECTORY, O_NOFOLLOW and O_NONBLOCK"
        )
    if not {os.open, os.mkdir} <= os.supports_dir_fd:
        return "secure project file access requires dir_fd support for open and mkdir"
    return None


def _unsupported_reason() -> str | None:
    if sys.platform == _WIN32:
        return _win.windows_unsupported_reason()
    if os.name == "posix":
        return _posix_unsupported_reason()
    return "secure project file access requires POSIX dir_fd or Windows NT handle I/O"


def _directory_flags() -> int:
    access_mode = getattr(os, "O_PATH", getattr(os, "O_SEARCH", os.O_RDONLY))
    return access_mode | os.O_DIRECTORY | os.O_NOFOLLOW


def _pin_root(root: Path) -> int:
    """Open every canonical ancestor without following any replacement symlink."""
    descriptor = os.open(root.anchor, _directory_flags())
    try:
        for component in root.parts[1:]:
            child = os.open(component, _directory_flags(), dir_fd=descriptor)
            os.close(descriptor)
            descriptor = child
        return descriptor
    except BaseException:
        os.close(descriptor)
        raise


def _step_posix_dir(parent: int, component: str, *, create: bool) -> int:
    try:
        return os.open(component, _directory_flags(), dir_fd=parent)
    except FileNotFoundError:
        if not create:
            raise
        with suppress(FileExistsError):
            os.mkdir(component, dir_fd=parent)
        # Reopen even after successful mkdir: its name may be swapped.
        return os.open(component, _directory_flags(), dir_fd=parent)


class ProjectFiles:
    """Pin an existing root and confine file I/O to its directory handles.

    Safe symlinks/junctions inside the project are canonicalized before
    handle-relative traversal. A symlink or junction introduced after that
    resolution is rejected, never followed. Platforms lacking both POSIX
    descriptor-relative primitives and the Windows NT handle-relative backend
    retain ``root`` but fail all operations closed with ``ENOTSUP``.
    """

    def __init__(self, project_root: Path) -> None:
        self._root = Path(project_root).resolve()
        self._lock = threading.Lock()
        self._unsupported = _unsupported_reason()
        self._closed = False
        self._root_fd: int | None = None
        self._win_root_id: _win.RootIdentity | None = None
        self._finalizer: weakref.finalize | None = None
        if self._unsupported is not None:
            return
        if sys.platform == _WIN32:
            self._win_root_id = _win.pin_root_identity(self._root)
            return
        descriptor = _pin_root(self._root)
        try:
            self._finalizer = weakref.finalize(self, os.close, descriptor)
        except BaseException:
            os.close(descriptor)
            raise
        self._root_fd = descriptor

    @property
    def root(self) -> Path:
        return self._root

    def close(self) -> None:
        """Release the pinned root; already-open operations remain valid."""
        with self._lock:
            self._closed = True
            self._root_fd = None
            self._win_root_id = None
            if self._finalizer is not None:
                self._finalizer()

    def _dup_root(self) -> int:
        with self._lock:
            if self._unsupported is not None:
                raise OSError(errno.ENOTSUP, self._unsupported)
            if self._closed or self._root_fd is None:
                raise ValueError(_ERR_CLOSED)
            return os.dup(self._root_fd)

    def _get_win_root_id(self) -> _win.RootIdentity:
        with self._lock:
            if self._unsupported is not None:
                raise OSError(errno.ENOTSUP, self._unsupported)
            if self._closed or self._win_root_id is None:
                raise ValueError(_ERR_CLOSED)
            return self._win_root_id

    def _relative_path(self, path: str | Path, *, resolve: bool = True) -> Path:
        candidate = Path(path)
        if resolve:
            if not candidate.is_absolute():
                candidate = self._root / candidate
            resolved = candidate.resolve()
        else:
            if not candidate.is_absolute() or ".." in candidate.parts:
                raise PermissionError(errno.EACCES, _ERR_OUTSIDE_ROOT, str(path))
            resolved = candidate
        try:
            return resolved.relative_to(self._root)
        except ValueError:
            raise PermissionError(errno.EACCES, _ERR_OUTSIDE_ROOT, str(path)) from None

    def resolve_path(self, path: str | Path) -> Path:
        """Canonicalize `path` and verify it stays inside the pinned project root."""
        return self._root / self._relative_path(path)

    @contextmanager
    def _open_fd_posix(
        self,
        path: str | Path,
        *,
        access_mode: int,
        create: bool,
        resolve: bool,
    ) -> Generator[int]:
        parent = self._dup_root()
        descriptor: int | None = None
        try:
            parts = self._relative_path(path, resolve=resolve).parts
            if not parts:
                raise IsADirectoryError(errno.EISDIR, _ERR_IS_ROOT)
            for component in parts[:-1]:
                child = _step_posix_dir(parent, component, create=create)
                os.close(parent)
                parent = child
            flags = access_mode | os.O_NOFOLLOW | os.O_NONBLOCK
            if create:
                flags |= os.O_CREAT
            descriptor = os.open(parts[-1], flags, 0o666, dir_fd=parent)
            mode = os.fstat(descriptor).st_mode
            if stat.S_ISDIR(mode):
                raise IsADirectoryError(errno.EISDIR, _ERR_IS_DIR, str(path))
            if not stat.S_ISREG(mode):
                raise OSError(errno.EINVAL, _ERR_NOT_REGULAR, str(path))
            yield descriptor
        finally:
            if descriptor is not None:
                os.close(descriptor)
            os.close(parent)

    @contextmanager
    def _open_fd(
        self,
        path: str | Path,
        *,
        access_mode: int = os.O_RDONLY,
        create: bool = False,
        resolve: bool = True,
    ) -> Generator[int]:
        if sys.platform == _WIN32:
            root_id = self._get_win_root_id()
            parts = self._relative_path(path, resolve=resolve).parts
            if not parts:
                raise IsADirectoryError(errno.EISDIR, _ERR_IS_ROOT)
            with _win.open_confined_fd_windows(
                self._root,
                root_id,
                parts,
                str(path),
                access_mode=access_mode,
                create=create,
            ) as descriptor:
                yield descriptor
            return
        with self._open_fd_posix(
            path, access_mode=access_mode, create=create, resolve=resolve
        ) as descriptor:
            yield descriptor

    @contextmanager
    def open_bytes(
        self,
        path: str | Path,
        *,
        writable: bool = False,
        create: bool = False,
        resolve: bool = True,
    ) -> Generator[BinaryIO]:
        """Open raw bytes without truncation; writable handles support read/write."""
        access_mode = os.O_RDWR if writable else os.O_RDONLY
        with (
            self._open_fd(
                path, access_mode=access_mode, create=create, resolve=resolve
            ) as descriptor,
            os.fdopen(
                descriptor,
                "r+b" if writable else "rb",
                closefd=False,
            ) as handle,
        ):
            yield handle

    @contextmanager
    def open_text(
        self,
        path: str | Path,
        *,
        writable: bool = False,
        create: bool = False,
        resolve: bool = True,
    ) -> Generator[TextIO]:
        """Open UTF-8 text without truncation; writable handles support read/write."""
        access_mode = os.O_RDWR if writable else os.O_RDONLY
        with (
            self._open_fd(
                path, access_mode=access_mode, create=create, resolve=resolve
            ) as descriptor,
            os.fdopen(
                descriptor,
                "r+" if writable else "r",
                encoding=_ENCODING_UTF8,
                closefd=False,
            ) as handle,
        ):
            yield handle

    def read_bytes(self, path: str | Path, *, resolve: bool = True) -> bytes:
        with self.open_bytes(path, resolve=resolve) as handle:
            return handle.read()

    def read_text(self, path: str | Path, *, resolve: bool = True) -> str:
        with self.open_text(path, resolve=resolve) as handle:
            return handle.read()

    def write_bytes(
        self,
        path: str | Path,
        content: bytes,
        *,
        create: bool = False,
        resolve: bool = True,
    ) -> None:
        with (
            self._open_fd(
                path, access_mode=os.O_WRONLY, create=create, resolve=resolve
            ) as descriptor,
            os.fdopen(descriptor, "wb", closefd=False) as handle,
        ):
            handle.seek(0)
            handle.write(content)
            handle.truncate()

    def write_text(
        self,
        path: str | Path,
        content: str,
        *,
        create: bool = False,
        resolve: bool = True,
    ) -> None:
        with (
            self._open_fd(
                path, access_mode=os.O_WRONLY, create=create, resolve=resolve
            ) as descriptor,
            os.fdopen(
                descriptor, "w", encoding=_ENCODING_UTF8, closefd=False
            ) as handle,
        ):
            handle.seek(0)
            handle.write(content)
            handle.truncate()
