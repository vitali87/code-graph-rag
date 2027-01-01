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


def _relative_parts(root: Path, real_root: Path, path: Path | str) -> tuple[str, ...]:
    raw_str = os.fspath(path)
    if "\x00" in raw_str:
        raise CheckoutPathRejected(
            errno.EINVAL, "path contains NUL byte", raw_str, reason="escape"
        )
    candidate = Path(raw_str)
    if not candidate.is_absolute():
        if not root.is_absolute() and root.parts:
            parts = _strip_prefix_parts(candidate, (root,))
            if parts is not None:
                return parts
            if sys.platform == "win32":
                norm_cand = PureWindowsPath(os.path.normpath(raw_str))
                norm_root = PureWindowsPath(os.path.normpath(str(root)))
                if (
                    norm_root.parts
                    and norm_root.parts != (".",)
                    and len(norm_cand.parts) >= len(norm_root.parts)
                    and all(
                        a.casefold() == b.casefold()
                        for a, b in zip(norm_cand.parts, norm_root.parts, strict=False)
                    )
                ):
                    return norm_cand.parts[len(norm_root.parts) :]
        return candidate.parts
    abs_root = Path(os.path.abspath(root))
    parts = _strip_prefix_parts(candidate, (root, abs_root, real_root))
    if parts is not None:
        return parts
    # On POSIX/Windows, an absolute path inside the checkout may spell a parent
    # above `root` through an alias (e.g. `/var` vs `/private/var`, or Windows
    # 8.3 short paths), while components below `root` must NOT be resolved.
    if sys.platform == "win32":
        norm_cand = PureWindowsPath(os.path.normpath(raw_str))
        for prefix in (root, abs_root, real_root):
            norm_pref = PureWindowsPath(os.path.normpath(str(prefix)))
            if len(norm_cand.parts) >= len(norm_pref.parts) and all(
                a.casefold() == b.casefold()
                for a, b in zip(norm_cand.parts, norm_pref.parts, strict=False)
            ):
                return norm_cand.parts[len(norm_pref.parts) :]
    alias_parts = _match_root_alias_parts(candidate, real_root)
    if alias_parts is not None:
        return alias_parts
    raise CheckoutPathRejected(
        errno.EXDEV, "path is outside checkout root", raw_str, reason="escape"
    )


def _expand_symlink_target(
    target: str,
    root: Path,
    abs_root: Path,
    real_root: Path,
    path_for_error: str,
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
        rel = PurePosixPath(target).parts
        return False, tuple(p for p in rel if p not in ("", "/"))
    target_path = Path(target)
    parts = _strip_prefix_parts(target_path, (real_root, root, abs_root))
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
        raise CheckoutPathRejected(
            errno.EISDIR, "path is a directory", path_for_error, reason="non_regular"
        )
    if not stat.S_ISREG(fst.st_mode):
        raise CheckoutPathRejected(
            errno.EINVAL,
            "path is not a regular file",
            path_for_error,
            reason="non_regular",
        )
    if max_bytes is not None and fst.st_size > max_bytes:
        raise CheckoutFileTooLarge(path_for_error)
    return fst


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
        raise CheckoutPathRejected(
            errno.EISDIR,
            "path is the checkout root",
            path_for_error,
            reason="non_regular",
        )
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
        try:
            fst = _validate_open_fd(fd, path_for_error, max_bytes)
        except BaseException:
            os.close(fd)
            raise
        return fd, fst

    err = ctypes.get_errno()
    if err in (errno.ENOSYS, errno.EPERM, errno.EINVAL):
        _OPENAT2_STATE[0] = False
        return None
    _OPENAT2_STATE[0] = True
    if err == errno.EXDEV:
        if allow_in_root_symlinks:
            # An in-checkout absolute symlink triggers EXDEV under RESOLVE_BENEATH;
            # let the confined O_NOFOLLOW stepper decide whether it stays inside root.
            return None
        raise CheckoutPathRejected(
            errno.EXDEV,
            "path escapes checkout root",
            path_for_error,
            reason="escape",
        )
    if err == errno.ELOOP:
        raise CheckoutPathRejected(
            errno.ELOOP,
            "symlink refused below checkout root",
            path_for_error,
            reason="symlink",
        )
    if err == errno.EISDIR:
        raise CheckoutPathRejected(
            errno.EISDIR, "path is a directory", path_for_error, reason="non_regular"
        )
    raise OSError(err, os.strerror(err), path_for_error)


def _open_posix_checkout_fd(
    root: Path,
    real_root: Path,
    rel_parts: tuple[str, ...],
    path_for_error: str,
    *,
    allow_in_root_symlinks: bool,
    max_bytes: int | None,
) -> tuple[int, os.stat_result]:
    o_directory = getattr(os, "O_DIRECTORY", None)
    o_nofollow = getattr(os, "O_NOFOLLOW", None)
    if o_directory is None or o_nofollow is None:
        raise CheckoutPathRejected(
            getattr(errno, "ENOTSUP", errno.ENOSYS),
            "platform lacks O_DIRECTORY/O_NOFOLLOW confinement primitives",
            path_for_error,
            reason="unsupported_platform",
        )
    dir_flags = os.O_RDONLY | o_directory | getattr(os, "O_CLOEXEC", 0)
    step_dir_flags = dir_flags | o_nofollow
    leaf_flags = (
        os.O_RDONLY
        | o_nofollow
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    symlink_errnos = {errno.ELOOP}
    if hasattr(errno, "EMLINK"):
        symlink_errnos.add(errno.EMLINK)

    abs_root = Path(os.path.abspath(root))
    root_fd = _OS_OPEN(real_root, dir_flags)
    dir_fds: list[int] = [root_fd]
    try:
        fast = _try_linux_openat2(
            root_fd,
            rel_parts,
            path_for_error,
            allow_in_root_symlinks=allow_in_root_symlinks,
            max_bytes=max_bytes,
        )
        if fast is not None:
            return fast

        pending: deque[str] = deque(rel_parts)
        hops = 0
        while pending:
            comp = pending.popleft()
            if not comp or comp == ".":
                continue
            if comp == "..":
                if len(dir_fds) == 1:
                    raise CheckoutPathRejected(
                        errno.EXDEV,
                        "path escapes checkout root",
                        path_for_error,
                        reason="escape",
                    )
                os.close(dir_fds.pop())
                continue

            # Ignore trailing `.` segments so `a/b/.` knows whether `b` is last.
            while pending and pending[0] in ("", "."):
                pending.popleft()
            is_last = not pending
            cur_fd = dir_fds[-1]

            if not is_last:
                try:
                    child = _OS_OPEN(comp, step_dir_flags, dir_fd=cur_fd)
                except OSError as exc:
                    if exc.errno not in symlink_errnos and exc.errno != errno.ENOTDIR:
                        raise
                    try:
                        target = os.readlink(comp, dir_fd=cur_fd)
                    except OSError:
                        raise exc from None
                    if not allow_in_root_symlinks:
                        raise CheckoutPathRejected(
                            errno.ELOOP,
                            "symlink refused below checkout root",
                            path_for_error,
                            reason="symlink",
                        ) from exc
                    hops += 1
                    if hops > _MAX_SYMLINK_HOPS:
                        raise CheckoutPathRejected(
                            errno.ELOOP,
                            "too many levels of symbolic links",
                            path_for_error,
                            reason="symlink",
                        ) from exc
                    reset, extra = _expand_symlink_target(
                        target, root, abs_root, real_root, path_for_error
                    )
                    if reset:
                        while len(dir_fds) > 1:
                            os.close(dir_fds.pop())
                    pending.extendleft(reversed(extra))
                    continue
                dir_fds.append(child)
                continue

            try:
                leaf_fd = _OS_OPEN(comp, leaf_flags, dir_fd=cur_fd)
            except OSError as exc:
                if exc.errno not in symlink_errnos:
                    if exc.errno == errno.EISDIR:
                        raise CheckoutPathRejected(
                            errno.EISDIR,
                            "path is a directory",
                            path_for_error,
                            reason="non_regular",
                        ) from exc
                    raise
                if not allow_in_root_symlinks:
                    raise CheckoutPathRejected(
                        errno.ELOOP,
                        "symlink refused below checkout root",
                        path_for_error,
                        reason="symlink",
                    ) from exc
                hops += 1
                if hops > _MAX_SYMLINK_HOPS:
                    raise CheckoutPathRejected(
                        errno.ELOOP,
                        "too many levels of symbolic links",
                        path_for_error,
                        reason="symlink",
                    ) from exc
                target = os.readlink(comp, dir_fd=cur_fd)
                reset, extra = _expand_symlink_target(
                    target, root, abs_root, real_root, path_for_error
                )
                if reset:
                    while len(dir_fds) > 1:
                        os.close(dir_fds.pop())
                pending.extendleft(reversed(extra))
                continue

            try:
                fst = _validate_open_fd(leaf_fd, path_for_error, max_bytes)
            except BaseException:
                os.close(leaf_fd)
                raise
            return leaf_fd, fst

        raise CheckoutPathRejected(
            errno.EISDIR, "path is a directory", path_for_error, reason="non_regular"
        )
    finally:
        for fd in reversed(dir_fds):
            with suppress(OSError):
                os.close(fd)


def _raise_win_error(path_for_error: str) -> OSError:
    get_last_error = getattr(ctypes, "get_last_error", None)
    win_err = getattr(ctypes, "WinError", None)
    if get_last_error is not None and win_err is not None:
        return win_err(int(get_last_error()))
    return OSError(errno.EIO, "Windows file API failed", path_for_error)


def _win_final_path(kernel32: ctypes.CDLL, handle: int, path_for_error: str) -> str:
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


def _open_windows_checkout_fd(
    root: Path,
    real_root: Path,
    rel_parts: tuple[str, ...],
    path_for_error: str,
    *,
    allow_in_root_symlinks: bool,
    max_bytes: int | None,
) -> tuple[int, os.stat_result]:
    import msvcrt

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

    # Normalize lexical `..` without touching the filesystem to refuse climbs above root.
    stack: list[str] = []
    for comp in rel_parts:
        if not comp or comp == ".":
            continue
        if comp == "..":
            if not stack:
                raise CheckoutPathRejected(
                    errno.EXDEV,
                    "path escapes checkout root",
                    path_for_error,
                    reason="escape",
                )
            stack.pop()
            continue
        stack.append(comp)
    if not stack:
        raise CheckoutPathRejected(
            errno.EISDIR, "path is a directory", path_for_error, reason="non_regular"
        )

    root_handle = int(
        kernel32.CreateFileW(
            str(real_root),
            _FILE_READ_ATTRIBUTES,
            _FILE_SHARE_ALL,
            None,
            _OPEN_EXISTING,
            _FILE_FLAG_BACKUP_SEMANTICS,
            None,
        )
    )
    if root_handle == _INVALID_HANDLE_VALUE:
        raise _raise_win_error(str(root))
    try:
        root_final = _win_final_path(kernel32, root_handle, str(root))
    finally:
        kernel32.CloseHandle(ctypes.c_void_p(root_handle))

    target_path = real_root.joinpath(*stack)
    open_flags = 0 if allow_in_root_symlinks else _FILE_FLAG_OPEN_REPARSE_POINT
    file_handle = int(
        kernel32.CreateFileW(
            str(target_path),
            _GENERIC_READ,
            _FILE_SHARE_ALL,
            None,
            _OPEN_EXISTING,
            open_flags,
            None,
        )
    )
    if file_handle == _INVALID_HANDLE_VALUE:
        raise _raise_win_error(path_for_error)

    transferred = False
    try:
        if int(kernel32.GetFileType(ctypes.c_void_p(file_handle))) != _FILE_TYPE_DISK:
            raise CheckoutPathRejected(
                errno.EINVAL,
                "path is not a regular file",
                path_for_error,
                reason="non_regular",
            )
        info = _ByHandleFileInformation()
        if not kernel32.GetFileInformationByHandle(
            ctypes.c_void_p(file_handle), ctypes.byref(info)
        ):
            raise _raise_win_error(path_for_error)
        if (
            not allow_in_root_symlinks
            and info.dwFileAttributes & _FILE_ATTRIBUTE_REPARSE_POINT
        ):
            raise CheckoutPathRejected(
                errno.ELOOP,
                "symlink refused below checkout root",
                path_for_error,
                reason="symlink",
            )
        if info.dwFileAttributes & _FILE_ATTRIBUTE_DIRECTORY:
            raise CheckoutPathRejected(
                errno.EISDIR,
                "path is a directory",
                path_for_error,
                reason="non_regular",
            )
        file_final = _win_final_path(kernel32, file_handle, path_for_error)
        if not _win_path_is_within(file_final, root_final):
            raise CheckoutPathRejected(
                errno.EXDEV,
                "path escapes checkout root",
                path_for_error,
                reason="escape",
            )
        if not allow_in_root_symlinks:
            expected_final = root_final.rstrip("\\") + "\\" + "\\".join(stack)
            if file_final.rstrip("\\").casefold() != expected_final.casefold():
                raise CheckoutPathRejected(
                    errno.ELOOP,
                    "symlink refused below checkout root",
                    path_for_error,
                    reason="symlink",
                )
        open_osfhandle = getattr(msvcrt, "open_osfhandle")
        fd = int(open_osfhandle(file_handle, os.O_RDONLY | getattr(os, "O_BINARY", 0)))
        transferred = True
    except BaseException:
        if not transferred:
            kernel32.CloseHandle(ctypes.c_void_p(file_handle))
        raise

    try:
        fst = _validate_open_fd(fd, path_for_error, max_bytes)
    except BaseException:
        os.close(fd)
        raise
    return fd, fst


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
