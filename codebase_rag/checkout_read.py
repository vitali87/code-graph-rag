"""Unified TOCTOU-safe read-only access to checkout files (issue #4297).

Every read of a file inside a checkout obeys one rule:

1. Open first, then decide from the open descriptor (``fstat``), never from
   the path again.
2. Below the checkout root, never follow a symbolic link unless the caller
   explicitly allows in-checkout links (where a walk admits one):
   - On Linux, use ``openat2`` with ``RESOLVE_BENEATH`` (and
     ``RESOLVE_NO_SYMLINKS`` when links are refused) when available.
   - Elsewhere on POSIX (or on fallback from ``openat2``), step from a
     descriptor pinned to the checkout root using ``O_NOFOLLOW`` on every
     component; an admitted in-checkout link is expanded via ``readlink`` and
     re-walked strictly beneath the root descriptor.
3. On Windows, open the handle and compare its final path
   (``GetFinalPathNameByHandleW``) with the root handle's final path.
"""

from __future__ import annotations

import ctypes
import errno
import os
import stat
import sys
from collections import deque
from collections.abc import Generator
from contextlib import contextmanager, suppress
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import BinaryIO, Literal

CheckoutRejectReason = Literal[
    "symlink", "escape", "non_regular", "too_large", "unsupported_platform"
]

_OS_OPEN = os.open
_MAX_SYMLINK_HOPS = 40

# Linux openat2(2) constants (universal syscall number 437 across Linux arches).
_SYS_OPENAT2 = 437
_RESOLVE_NO_SYMLINKS = 0x04
_RESOLVE_BENEATH = 0x08

_OPENAT2_STATE: list[bool | None] = [None]
_LIBC_REF: list[ctypes.CDLL | None] = [None]

# Windows Win32 constants for handle-based final path verification.
_GENERIC_READ = 0x80000000
_FILE_READ_ATTRIBUTES = 0x0080
_FILE_SHARE_ALL = 0x00000001 | 0x00000002 | 0x00000004
_OPEN_EXISTING = 3
_FILE_FLAG_BACKUP_SEMANTICS = 0x02000000
_FILE_FLAG_OPEN_REPARSE_POINT = 0x00200000
_FILE_ATTRIBUTE_DIRECTORY = 0x00000010
_FILE_ATTRIBUTE_REPARSE_POINT = 0x00000400
_FILE_TYPE_DISK = 0x0001
_FILE_NAME_NORMALIZED = 0x0
_INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value


class CheckoutPathRejected(OSError):
    """Raised when a checkout read rejects a symlink, root escape, or non-regular file."""

    def __init__(
        self,
        err: int,
        message: str,
        filename: str | None = None,
        *,
        reason: CheckoutRejectReason,
    ) -> None:
        super().__init__(err, message, filename)
        self.reason: CheckoutRejectReason = reason


class CheckoutFileTooLarge(CheckoutPathRejected):
    """Raised when an open checkout file exceeds the caller's byte limit."""

    def __init__(self, filename: str | None = None) -> None:
        super().__init__(
            errno.EFBIG,
            "file exceeds size limit",
            filename,
            reason="too_large",
        )


def _directory_refused(path: str) -> CheckoutPathRejected:
    return CheckoutPathRejected(
        errno.EISDIR, "path is a directory", path, reason="non_regular"
    )


def _not_regular(path: str) -> CheckoutPathRejected:
    return CheckoutPathRejected(
        errno.EINVAL, "path is not a regular file", path, reason="non_regular"
    )


def _escape_refused(path: str) -> CheckoutPathRejected:
    return CheckoutPathRejected(
        errno.EXDEV, "path escapes checkout root", path, reason="escape"
    )


def _link_refused(path: str) -> CheckoutPathRejected:
    return CheckoutPathRejected(
        errno.ELOOP, "symlink refused below checkout root", path, reason="symlink"
    )


class _OpenHow(ctypes.Structure):
    _fields_ = [
        ("flags", ctypes.c_uint64),
        ("mode", ctypes.c_uint64),
        ("resolve", ctypes.c_uint64),
    ]


class _FileTime(ctypes.Structure):
    _fields_ = [
        ("dwLowDateTime", ctypes.c_uint32),
        ("dwHighDateTime", ctypes.c_uint32),
    ]


class _ByHandleFileInformation(ctypes.Structure):
    _fields_ = [
        ("dwFileAttributes", ctypes.c_uint32),
        ("ftCreationTime", _FileTime),
        ("ftLastAccessTime", _FileTime),
        ("ftLastWriteTime", _FileTime),
        ("dwVolumeSerialNumber", ctypes.c_uint32),
        ("nFileSizeHigh", ctypes.c_uint32),
        ("nFileSizeLow", ctypes.c_uint32),
        ("nNumberOfLinks", ctypes.c_uint32),
        ("nFileIndexHigh", ctypes.c_uint32),
        ("nFileIndexLow", ctypes.c_uint32),
    ]


def _get_libc() -> ctypes.CDLL | None:
    if _LIBC_REF[0] is not None:
        return _LIBC_REF[0]
    try:
        libc = ctypes.CDLL(None, use_errno=True)
    except OSError:
        return None
    _LIBC_REF[0] = libc
    return libc


def _strip_prefix_parts(
    candidate: Path, prefixes: tuple[Path, ...]
) -> tuple[str, ...] | None:
    """Return raw path components below the first matching prefix without resolving links."""
    for prefix in prefixes:
        try:
            rel = candidate.relative_to(prefix)
        except ValueError:
            continue
        return rel.parts
    return None


def _match_root_alias_parts(candidate: Path, real_root: Path) -> tuple[str, ...] | None:
    """Strip an aliased ancestor prefix of ``candidate`` that resolves to ``real_root``.

    Handles OS-level path aliases above the checkout root (such as macOS
    ``/var`` -> ``/private/var`` or Windows 8.3 short paths) by scanning
    prefixes shallowest-to-deepest and stopping at the first ancestor whose
    ``os.path.realpath`` matches ``real_root``. Components below the root are
    returned verbatim without resolving links.
    """
    parts = candidate.parts
    if not parts:
        return None
    target_key = os.path.normcase(os.path.normpath(str(real_root)))
    for end in range(1, len(parts) + 1):
        ancestor = Path(*parts[:end])
        try:
            resolved = os.path.realpath(ancestor)
        except OSError:
            continue
        if os.path.normcase(os.path.normpath(resolved)) == target_key:
            return parts[end:]
    return None


def _strip_windows_prefix_parts(
    raw: str, prefixes: tuple[Path, ...]
) -> tuple[str, ...] | None:
    """As `_strip_prefix_parts`, whatever the letter case, as Windows compares paths."""
    parts = PureWindowsPath(os.path.normpath(raw)).parts
    folded = [part.casefold() for part in parts]
    for prefix in prefixes:
        head = PureWindowsPath(os.path.normpath(str(prefix))).parts
        if head and folded[: len(head)] == [part.casefold() for part in head]:
            return parts[len(head) :]
    return None


def _parts_below(raw: str, prefixes: tuple[Path, ...]) -> tuple[str, ...] | None:
    parts = _strip_prefix_parts(Path(raw), prefixes)
    if parts is None and sys.platform == "win32":
        return _strip_windows_prefix_parts(raw, prefixes)
    return parts


def _relative_parts(root: Path, real_root: Path, path: Path | str) -> tuple[str, ...]:
    raw = os.fspath(path)
    if "\x00" in raw:
        raise CheckoutPathRejected(
            errno.EINVAL, "path contains NUL byte", raw, reason="escape"
        )
    candidate = Path(raw)
    if not candidate.is_absolute():
        below = (
            None if root.is_absolute() or not root.parts else _parts_below(raw, (root,))
        )
        return candidate.parts if below is None else below
    parts = _parts_below(raw, (root, Path(os.path.abspath(root)), real_root))
    if parts is None:
        # On POSIX/Windows, an absolute path inside the checkout may spell a parent
        # above `root` through an alias (e.g. `/var` vs `/private/var`, or Windows
        # 8.3 short paths), while components below `root` must NOT be resolved.
        parts = _match_root_alias_parts(candidate, real_root)
    if parts is None:
        raise CheckoutPathRejected(
            errno.EXDEV, "path is outside checkout root", raw, reason="escape"
        )
    return parts


def _expand_symlink_target(
    target: str, root: Path, real_root: Path, path_for_error: str
) -> tuple[bool, tuple[str, ...]]:
    """Return ``(reset_to_root, parts)`` for a POSIX symlink target."""
    if "\x00" in target:
        raise CheckoutPathRejected(
            errno.EINVAL,
            "symlink target contains NUL byte",
            path_for_error,
            reason="escape",
        )
    if not target.startswith("/"):
        return False, PurePosixPath(target).parts
    target_path = Path(target)
    parts = _strip_prefix_parts(
        target_path, (real_root, root, Path(os.path.abspath(root)))
    )
    if parts is None:
        parts = _match_root_alias_parts(target_path, real_root)
    if parts is None:
        raise CheckoutPathRejected(
            errno.EXDEV,
            "symlink target escapes checkout root",
            path_for_error,
            reason="escape",
        )
    return True, parts


def _validate_open_fd(
    fd: int, path_for_error: str, max_bytes: int | None
) -> os.stat_result:
    fst = os.fstat(fd)
    if stat.S_ISDIR(fst.st_mode):
        raise _directory_refused(path_for_error)
    if not stat.S_ISREG(fst.st_mode):
        raise _not_regular(path_for_error)
    if max_bytes is not None and fst.st_size > max_bytes:
        raise CheckoutFileTooLarge(path_for_error)
    return fst


def _regular_or_closed(
    fd: int, path_for_error: str, max_bytes: int | None
) -> tuple[int, os.stat_result]:
    try:
        return fd, _validate_open_fd(fd, path_for_error, max_bytes)
    except BaseException:
        os.close(fd)
        raise


def _try_linux_openat2(
    root_fd: int,
    rel_parts: tuple[str, ...],
    path_for_error: str,
    *,
    allow_in_root_symlinks: bool,
    max_bytes: int | None,
) -> tuple[int, os.stat_result] | None:
    """Attempt Linux ``openat2`` with ``RESOLVE_BENEATH``; return None to fall back."""
    if not sys.platform.startswith("linux") or _OPENAT2_STATE[0] is False:
        return None
    if not rel_parts:
        raise _directory_refused(path_for_error)
    libc = _get_libc()
    if libc is None:
        _OPENAT2_STATE[0] = False
        return None
    rel_bytes = os.fsencode("/".join(rel_parts))
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0)
    resolve_flags = _RESOLVE_BENEATH
    if not allow_in_root_symlinks:
        resolve_flags |= _RESOLVE_NO_SYMLINKS
    how = _OpenHow(flags=flags, mode=0, resolve=resolve_flags)
    ctypes.set_errno(0)
    fd = int(
        libc.syscall(
            ctypes.c_long(_SYS_OPENAT2),
            ctypes.c_int(root_fd),
            ctypes.c_char_p(rel_bytes),
            ctypes.byref(how),
            ctypes.c_size_t(ctypes.sizeof(how)),
        )
    )
    if fd >= 0:
        _OPENAT2_STATE[0] = True
        return _regular_or_closed(fd, path_for_error, max_bytes)

    err = ctypes.get_errno()
    if err in (errno.ENOSYS, errno.EPERM, errno.EINVAL):
        _OPENAT2_STATE[0] = False
        return None
    _OPENAT2_STATE[0] = True
    if err == errno.EAGAIN:
        # A rename anywhere on the system while the kernel resolved a ".." of
        # an in-checkout link: it cannot tell, the stepper can.
        return None
    if err == errno.EXDEV:
        if allow_in_root_symlinks:
            # An in-checkout absolute symlink triggers EXDEV under RESOLVE_BENEATH;
            # let the confined O_NOFOLLOW stepper decide whether it stays inside root.
            return None
        raise _escape_refused(path_for_error)
    if err == errno.ELOOP:
        raise _link_refused(path_for_error)
    if err == errno.EISDIR:
        raise _directory_refused(path_for_error)
    raise OSError(err, os.strerror(err), path_for_error)


# What `open` answers for a link under O_NOFOLLOW: EMLINK on FreeBSD.
_LINK_ERRNOS = frozenset((errno.ELOOP, errno.EMLINK))
_SAME_FOLDER = frozenset(("", "."))


class _Descent:
    """A walk down from a checkout root's descriptor, one component at a time.

    Every folder on the way stays open, so ``..`` steps back to the one the
    walk came from, and no link is followed but by reading it and walking its
    target from there."""

    def __init__(
        self,
        root: Path,
        real_root: Path,
        rel_parts: tuple[str, ...],
        path_for_error: str,
        *,
        allow_in_root_symlinks: bool,
    ) -> None:
        o_directory = getattr(os, "O_DIRECTORY", None)
        o_nofollow = getattr(os, "O_NOFOLLOW", None)
        if o_directory is None or o_nofollow is None:
            raise CheckoutPathRejected(
                getattr(errno, "ENOTSUP", errno.ENOSYS),
                "platform lacks O_DIRECTORY/O_NOFOLLOW confinement primitives",
                path_for_error,
                reason="unsupported_platform",
            )
        common = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
        self._folder_flags = common | o_directory | o_nofollow
        self._file_flags = common | o_nofollow | getattr(os, "O_NONBLOCK", 0)
        self._root = root
        self._real_root = real_root
        self._path = path_for_error
        self._links_allowed = allow_in_root_symlinks
        self._links_followed = 0
        self._ahead: deque[str] = deque()
        self._walk_next(rel_parts)
        self._fds = [_OS_OPEN(real_root, common | o_directory)]

    @property
    def root_fd(self) -> int:
        return self._fds[0]

    def close(self) -> None:
        for fd in reversed(self._fds):
            with suppress(OSError):
                os.close(fd)

    def open_file(self) -> int:
        while self._ahead:
            name = self._ahead.popleft()
            if name == "..":
                self._step_back()
            elif self._ahead:
                self._enter(name)
            elif (fd := self._open_last(name)) is not None:
                return fd
        raise _directory_refused(self._path)

    def _walk_next(self, parts: tuple[str, ...]) -> None:
        self._ahead.extendleft(
            part for part in reversed(parts) if part not in _SAME_FOLDER
        )

    def _step_back(self) -> None:
        if len(self._fds) == 1:
            raise _escape_refused(self._path)
        os.close(self._fds.pop())

    def _enter(self, name: str) -> None:
        try:
            self._fds.append(_OS_OPEN(name, self._folder_flags, dir_fd=self._fds[-1]))
        except OSError as exc:
            if exc.errno not in _LINK_ERRNOS and exc.errno != errno.ENOTDIR:
                raise
            try:
                target = os.readlink(name, dir_fd=self._fds[-1])
            except OSError:
                raise exc from None
            self._admit_link(exc)
            self._follow(target)

    def _open_last(self, name: str) -> int | None:
        """The file's descriptor, or None when `name` is a link, now ahead."""
        try:
            return _OS_OPEN(name, self._file_flags, dir_fd=self._fds[-1])
        except OSError as exc:
            if exc.errno == errno.EISDIR:
                raise _directory_refused(self._path) from exc
            if exc.errno not in _LINK_ERRNOS:
                raise
            self._admit_link(exc)
        self._follow(os.readlink(name, dir_fd=self._fds[-1]))
        return None

    def _admit_link(self, cause: OSError) -> None:
        if not self._links_allowed:
            raise _link_refused(self._path) from cause
        self._links_followed += 1
        if self._links_followed > _MAX_SYMLINK_HOPS:
            raise CheckoutPathRejected(
                errno.ELOOP,
                "too many levels of symbolic links",
                self._path,
                reason="symlink",
            ) from cause

    def _follow(self, target: str) -> None:
        from_root, parts = _expand_symlink_target(
            target, self._root, self._real_root, self._path
        )
        if from_root:
            while len(self._fds) > 1:
                os.close(self._fds.pop())
        self._walk_next(parts)


def _open_posix_checkout_fd(
    root: Path,
    real_root: Path,
    rel_parts: tuple[str, ...],
    path_for_error: str,
    *,
    allow_in_root_symlinks: bool,
    max_bytes: int | None,
) -> tuple[int, os.stat_result]:
    descent = _Descent(
        root,
        real_root,
        rel_parts,
        path_for_error,
        allow_in_root_symlinks=allow_in_root_symlinks,
    )
    try:
        opened = _try_linux_openat2(
            descent.root_fd,
            rel_parts,
            path_for_error,
            allow_in_root_symlinks=allow_in_root_symlinks,
            max_bytes=max_bytes,
        )
        if opened is not None:
            return opened
        return _regular_or_closed(descent.open_file(), path_for_error, max_bytes)
    finally:
        descent.close()


def _raise_win_error(path_for_error: str) -> OSError:  # pragma: no cover - platform
    get_last_error = getattr(ctypes, "get_last_error", None)
    win_err = getattr(ctypes, "WinError", None)
    if get_last_error is not None and win_err is not None:
        return win_err(int(get_last_error()))
    return OSError(errno.EIO, "Windows file API failed", path_for_error)


def _win_final_path(
    kernel32: ctypes.CDLL, handle: int, path_for_error: str
) -> str:  # pragma: no cover - platform
    size = 260
    while True:
        buf = ctypes.create_unicode_buffer(size)
        written = int(
            kernel32.GetFinalPathNameByHandleW(
                ctypes.c_void_p(handle),
                buf,
                ctypes.c_uint32(size),
                ctypes.c_uint32(_FILE_NAME_NORMALIZED),
            )
        )
        if written == 0:
            raise _raise_win_error(path_for_error)
        if written < size:
            return buf.value
        size = written + 1


def _win_path_is_within(child_final: str, root_final: str) -> bool:
    child_cf = child_final.rstrip("\\").casefold()
    root_cf = root_final.rstrip("\\").casefold()
    if child_cf == root_cf:
        return False
    return child_cf.startswith(root_cf + "\\")


def _load_kernel32() -> ctypes.CDLL:  # pragma: no cover - platform
    win_dll = getattr(ctypes, "WinDLL")
    kernel32 = win_dll("kernel32", use_last_error=True)
    kernel32.CreateFileW.restype = ctypes.c_void_p
    kernel32.CreateFileW.argtypes = [
        ctypes.c_wchar_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
    ]
    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    kernel32.GetFileType.argtypes = [ctypes.c_void_p]
    kernel32.GetFileInformationByHandle.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_ByHandleFileInformation),
    ]
    kernel32.GetFinalPathNameByHandleW.argtypes = [
        ctypes.c_void_p,
        ctypes.c_wchar_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
    ]
    return kernel32


def _lexical_parts(rel_parts: tuple[str, ...], path_for_error: str) -> list[str]:
    """`rel_parts` with each ``..`` taken, without touching the filesystem."""
    stack: list[str] = []
    for part in rel_parts:
        if part in _SAME_FOLDER:
            continue
        if part != "..":
            stack.append(part)
        elif stack:
            stack.pop()
        else:
            raise _escape_refused(path_for_error)
    if not stack:
        raise _directory_refused(path_for_error)
    return stack


def _win_open(
    kernel32: ctypes.CDLL, path: Path, access: int, flags: int, path_for_error: str
) -> int:  # pragma: no cover - platform
    handle = int(
        kernel32.CreateFileW(
            str(path), access, _FILE_SHARE_ALL, None, _OPEN_EXISTING, flags, None
        )
    )
    if handle == _INVALID_HANDLE_VALUE:
        raise _raise_win_error(path_for_error)
    return handle


def _win_root_final_path(
    kernel32: ctypes.CDLL, root: Path, real_root: Path
) -> str:  # pragma: no cover - platform
    handle = _win_open(
        kernel32,
        real_root,
        _FILE_READ_ATTRIBUTES,
        _FILE_FLAG_BACKUP_SEMANTICS,
        str(root),
    )
    try:
        return _win_final_path(kernel32, handle, str(root))
    finally:
        kernel32.CloseHandle(ctypes.c_void_p(handle))


def _refuse_win_attributes(
    kernel32: ctypes.CDLL,
    handle: int,
    path_for_error: str,
    *,
    allow_in_root_symlinks: bool,
) -> None:  # pragma: no cover - platform
    if int(kernel32.GetFileType(ctypes.c_void_p(handle))) != _FILE_TYPE_DISK:
        raise _not_regular(path_for_error)
    info = _ByHandleFileInformation()
    if not kernel32.GetFileInformationByHandle(
        ctypes.c_void_p(handle), ctypes.byref(info)
    ):
        raise _raise_win_error(path_for_error)
    if (
        not allow_in_root_symlinks
        and info.dwFileAttributes & _FILE_ATTRIBUTE_REPARSE_POINT
    ):
        raise _link_refused(path_for_error)
    if info.dwFileAttributes & _FILE_ATTRIBUTE_DIRECTORY:
        raise _directory_refused(path_for_error)


def _open_windows_checkout_fd(
    root: Path,
    real_root: Path,
    rel_parts: tuple[str, ...],
    path_for_error: str,
    *,
    allow_in_root_symlinks: bool,
    max_bytes: int | None,
) -> tuple[int, os.stat_result]:  # pragma: no cover - platform
    import msvcrt

    kernel32 = _load_kernel32()
    parts = _lexical_parts(rel_parts, path_for_error)
    root_final = _win_root_final_path(kernel32, root, real_root)
    handle = _win_open(
        kernel32,
        real_root.joinpath(*parts),
        _GENERIC_READ,
        0 if allow_in_root_symlinks else _FILE_FLAG_OPEN_REPARSE_POINT,
        path_for_error,
    )
    try:
        _refuse_win_attributes(
            kernel32,
            handle,
            path_for_error,
            allow_in_root_symlinks=allow_in_root_symlinks,
        )
        file_final = _win_final_path(kernel32, handle, path_for_error)
        if not _win_path_is_within(file_final, root_final):
            raise _escape_refused(path_for_error)
        unlinked = "\\".join((root_final.rstrip("\\"), *parts))
        if (
            not allow_in_root_symlinks
            and file_final.rstrip("\\").casefold() != unlinked.casefold()
        ):
            raise _link_refused(path_for_error)
        open_osfhandle = getattr(msvcrt, "open_osfhandle")
        fd = int(open_osfhandle(handle, os.O_RDONLY | getattr(os, "O_BINARY", 0)))
    except BaseException:
        # `open_osfhandle` comes last: until it answers, the handle is ours.
        kernel32.CloseHandle(ctypes.c_void_p(handle))
        raise
    return _regular_or_closed(fd, path_for_error, max_bytes)


@contextmanager
def open_checkout_file(
    root: Path,
    path: Path | str,
    *,
    allow_in_root_symlinks: bool = False,
    max_bytes: int | None = None,
) -> Generator[tuple[BinaryIO, os.stat_result]]:
    """Open a regular file confined beneath ``root`` and yield ``(handle, fstat)``."""
    path_for_error = os.fspath(path)
    real_root = Path(os.path.realpath(root))
    rel_parts = _relative_parts(root, real_root, path)
    if sys.platform == "win32":
        fd, fst = _open_windows_checkout_fd(
            root,
            real_root,
            rel_parts,
            path_for_error,
            allow_in_root_symlinks=allow_in_root_symlinks,
            max_bytes=max_bytes,
        )
    else:
        fd, fst = _open_posix_checkout_fd(
            root,
            real_root,
            rel_parts,
            path_for_error,
            allow_in_root_symlinks=allow_in_root_symlinks,
            max_bytes=max_bytes,
        )
    with open(fd, "rb") as handle:
        yield handle, fst


def read_checkout_bytes_with_stat(
    root: Path,
    path: Path | str,
    *,
    allow_in_root_symlinks: bool = False,
    max_bytes: int | None = None,
) -> tuple[bytes, os.stat_result]:
    """Read raw bytes and ``fstat`` from one confined open descriptor."""
    path_for_error = os.fspath(path)
    with open_checkout_file(
        root,
        path,
        allow_in_root_symlinks=allow_in_root_symlinks,
        max_bytes=max_bytes,
    ) as (handle, fst):
        if max_bytes is None:
            return handle.read(), fst
        data = handle.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise CheckoutFileTooLarge(path_for_error)
        return data, fst


def read_checkout_bytes(
    root: Path,
    path: Path | str,
    *,
    allow_in_root_symlinks: bool = False,
    max_bytes: int | None = None,
) -> bytes:
    """Read raw bytes from one confined open descriptor beneath ``root``."""
    data, _ = read_checkout_bytes_with_stat(
        root,
        path,
        allow_in_root_symlinks=allow_in_root_symlinks,
        max_bytes=max_bytes,
    )
    return data


def read_checkout_text(
    root: Path,
    path: Path | str,
    *,
    encoding: str = "utf-8",
    errors: str = "strict",
    allow_in_root_symlinks: bool = False,
    max_bytes: int | None = None,
) -> str:
    """Read text from one confined open descriptor beneath ``root``."""
    raw = read_checkout_bytes(
        root,
        path,
        allow_in_root_symlinks=allow_in_root_symlinks,
        max_bytes=max_bytes,
    )
    return raw.decode(encoding, errors=errors)
