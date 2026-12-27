"""Handle-relative access to regular files beneath a pinned project root."""

from __future__ import annotations

import errno
import os
import secrets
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
_ERR_ROOT_CHANGED = "Pinned project root changed"
_TEMP_SUFFIX = ".tmp"
_TEMP_MODE = 0o600
_PERMISSION_BITS = 0o777


def _os_name() -> str:
    """Seam for backend selection tests so global `os.name` is never mutated."""
    return os.name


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
    if _os_name() == "posix":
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


def _permissions(name: str, parent: int) -> int | None:
    """The permission bits of the regular file `name`, None without one."""
    try:
        found = os.stat(name, dir_fd=parent, follow_symlinks=False).st_mode
    except FileNotFoundError:
        return None
    return found & _PERMISSION_BITS if stat.S_ISREG(found) else None


def _temp_name() -> str:
    """A name for a file cgr is about to create, and no other file has.

    Not made from the replaced file's: `a.py.tmp` may be the user's own, and
    a name near the length limit has no room for more.
    """
    return f".cgr-{secrets.token_hex(8)}{_TEMP_SUFFIX}"


def _replace_in(parent: int, leaf: str, content: bytes, mode: int | None) -> None:
    temp = _temp_name()
    # Created exclusively: a file or link that has the name is left alone.
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    descriptor = os.open(temp, flags, _TEMP_MODE, dir_fd=parent)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(content)
            if mode is None:
                mode = _permissions(leaf, parent)
            if mode is not None:
                os.fchmod(handle.fileno(), mode)
        os.replace(temp, leaf, src_dir_fd=parent, dst_dir_fd=parent)
    except BaseException:
        with suppress(OSError):
            os.unlink(temp, dir_fd=parent)
        raise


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

    def verify_root_unchanged(self) -> None:
        """Verify the configured root pathname still names the pinned directory."""
        if sys.platform == _WIN32:
            expected = self._get_win_root_id()
            try:
                current = _win.pin_root_identity(self._root)
            except OSError as exc:
                raise PermissionError(
                    errno.EACCES, _ERR_ROOT_CHANGED, str(self._root)
                ) from exc
            if current != expected:
                raise PermissionError(errno.EACCES, _ERR_ROOT_CHANGED, str(self._root))
            return
        pinned = self._dup_root()
        current_fd: int | None = None
        try:
            pinned_stat = os.fstat(pinned)
            try:
                current_fd = _pin_root(self._root)
            except OSError as exc:
                raise PermissionError(
                    errno.EACCES, _ERR_ROOT_CHANGED, str(self._root)
                ) from exc
            current_stat = os.fstat(current_fd)
            if (current_stat.st_dev, current_stat.st_ino) != (
                pinned_stat.st_dev,
                pinned_stat.st_ino,
            ):
                raise PermissionError(errno.EACCES, _ERR_ROOT_CHANGED, str(self._root))
        finally:
            if current_fd is not None:
                os.close(current_fd)
            os.close(pinned)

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
            # Truncate after regular-file verification and before writing so a
            # failed resize (e.g. Windows ERROR_USER_MAPPED_FILE) leaves the
            # original contents untouched instead of partially overwritten.
            handle.seek(0)
            handle.truncate(0)
            handle.write(content)

    def write_text(
        self,
        path: str | Path,
        content: str,
        *,
        create: bool = False,
        resolve: bool = True,
    ) -> None:
        # Encode before opening or truncating so invalid UTF-8 (e.g. lone
        # surrogates) raises without erasing existing file contents, while
        # preserving native text newline translation.
        encoded = content.replace("\n", os.linesep).encode(_ENCODING_UTF8)
        self.write_bytes(path, encoded, create=create, resolve=resolve)

    def replace_bytes(
        self,
        path: str | Path,
        content: bytes,
        *,
        mode: int | None = None,
        resolve: bool = True,
    ) -> None:
        """Put `content` at `path` in one step, by renaming a new file over it.

        Missing parent folders are created. `mode` is the permission bits the
        file gets; without it a replaced file keeps its own. Windows keeps no
        such bits, and `mode` is not used there.
        """
        if sys.platform == _WIN32:
            root_id = self._get_win_root_id()
            parts = self._relative_path(path, resolve=resolve).parts
            if not parts:
                raise IsADirectoryError(errno.EISDIR, _ERR_IS_ROOT)
            _win.replace_confined_windows(
                self._root, root_id, parts, str(path), content, _temp_name()
            )
            return
        if not {os.unlink, os.stat, os.rename} <= os.supports_dir_fd:
            raise OSError(
                errno.ENOTSUP, "secure project replace requires dir_fd support"
            )
        parent = self._dup_root()
        try:
            parts = self._relative_path(path, resolve=resolve).parts
            if not parts:
                raise IsADirectoryError(errno.EISDIR, _ERR_IS_ROOT)
            for component in parts[:-1]:
                child = _step_posix_dir(parent, component, create=True)
                os.close(parent)
                parent = child
            _replace_in(parent, parts[-1], content, mode)
        finally:
            os.close(parent)

    def unlink(
        self,
        path: str | Path,
        *,
        missing_ok: bool = False,
        resolve: bool = True,
    ) -> None:
        """Remove a confined regular file relative to the pinned root."""
        if sys.platform == _WIN32:
            root_id = self._get_win_root_id()
            parts = self._relative_path(path, resolve=resolve).parts
            if not parts:
                raise IsADirectoryError(errno.EISDIR, _ERR_IS_ROOT)
            _win.unlink_confined_windows(
                self._root, root_id, parts, str(path), missing_ok=missing_ok
            )
            return
        if os.unlink not in os.supports_dir_fd:
            raise OSError(
                errno.ENOTSUP, "secure project unlink requires dir_fd support"
            )
        parent = self._dup_root()
        try:
            parts = self._relative_path(path, resolve=resolve).parts
            if not parts:
                raise IsADirectoryError(errno.EISDIR, _ERR_IS_ROOT)
            for component in parts[:-1]:
                child = _step_posix_dir(parent, component, create=False)
                os.close(parent)
                parent = child
            os.unlink(parts[-1], dir_fd=parent)
        except FileNotFoundError:
            if not missing_ok:
                raise
        finally:
            os.close(parent)
