"""Windows NT handle-relative file opening without following junctions or symlinks."""

from __future__ import annotations

import ctypes
import errno
import os
import sys
from collections.abc import Callable, Generator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Protocol

_INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value
_OBJ_CASE_INSENSITIVE = 0x00000040

_DELETE = 0x00010000
_SYNCHRONIZE = 0x00100000
_STANDARD_RIGHTS_READ = 0x00020000
_STANDARD_RIGHTS_WRITE = 0x00020000
_FILE_READ_DATA = 0x0001
_FILE_WRITE_DATA = 0x0002
_FILE_APPEND_DATA = 0x0004
_FILE_READ_EA = 0x0008
_FILE_WRITE_EA = 0x0010
_FILE_TRAVERSE = 0x0020
_FILE_READ_ATTRIBUTES = 0x0080
_FILE_WRITE_ATTRIBUTES = 0x0100

_DIR_ACCESS = _FILE_TRAVERSE | _FILE_READ_ATTRIBUTES | _SYNCHRONIZE
_DELETE_ACCESS = _DELETE | _FILE_READ_ATTRIBUTES | _SYNCHRONIZE
_READ_ACCESS = (
    _STANDARD_RIGHTS_READ
    | _FILE_READ_DATA
    | _FILE_READ_ATTRIBUTES
    | _FILE_READ_EA
    | _SYNCHRONIZE
)
_WRITE_ACCESS = (
    _STANDARD_RIGHTS_WRITE
    | _FILE_WRITE_DATA
    | _FILE_APPEND_DATA
    | _FILE_WRITE_EA
    | _FILE_WRITE_ATTRIBUTES
    | _FILE_READ_ATTRIBUTES
    | _SYNCHRONIZE
)
_RDWR_ACCESS = _READ_ACCESS | _WRITE_ACCESS

_FILE_SHARE_ALL = 0x00000001 | 0x00000002 | 0x00000004

_OPEN_EXISTING = 3
_FILE_OPEN = 1
_FILE_CREATE = 2
_FILE_OPEN_IF = 3

_FILE_DIRECTORY_FILE = 0x00000001
_FILE_SYNCHRONOUS_IO_NONALERT = 0x00000020
_FILE_NON_DIRECTORY_FILE = 0x00000040
_FILE_OPEN_REPARSE_POINT = 0x00200000

_DIR_OPEN_OPTIONS = (
    _FILE_DIRECTORY_FILE | _FILE_OPEN_REPARSE_POINT | _FILE_SYNCHRONOUS_IO_NONALERT
)
_LEAF_OPEN_OPTIONS = (
    _FILE_NON_DIRECTORY_FILE | _FILE_OPEN_REPARSE_POINT | _FILE_SYNCHRONOUS_IO_NONALERT
)

_FILE_FLAG_BACKUP_SEMANTICS = 0x02000000
_FILE_FLAG_OPEN_REPARSE_POINT = 0x00200000
_ANCHOR_FLAGS = _FILE_FLAG_BACKUP_SEMANTICS | _FILE_FLAG_OPEN_REPARSE_POINT

_FILE_ATTRIBUTE_DIRECTORY = 0x00000010
_FILE_ATTRIBUTE_DEVICE = 0x00000040
_FILE_ATTRIBUTE_NORMAL = 0x00000080
_FILE_ATTRIBUTE_REPARSE_POINT = 0x00000400
_FILE_TYPE_DISK = 0x0001
_FILE_DISPOSITION_INFO = 4
_FILE_RENAME_INFORMATION = 10
_FILE_RENAME_INFORMATION_EX = 65
_FILE_RENAME_REPLACE_IF_EXISTS = 0x00000001
_FILE_RENAME_POSIX_SEMANTICS = 0x00000002
# Only the first request replaces a file another program has open, where that
# program shares it for deletion. A file system without it (FAT, some network
# shares) or an older Windows refuses it.
_RENAME_REQUESTS = (
    (
        _FILE_RENAME_INFORMATION_EX,
        _FILE_RENAME_REPLACE_IF_EXISTS | _FILE_RENAME_POSIX_SEMANTICS,
    ),
    (_FILE_RENAME_INFORMATION, _FILE_RENAME_REPLACE_IF_EXISTS),
)

_STATUS_OBJECT_NAME_NOT_FOUND = 0xC0000034
_STATUS_OBJECT_NAME_COLLISION = 0xC0000035
_STATUS_OBJECT_PATH_NOT_FOUND = 0xC000003A
_STATUS_FILE_IS_A_DIRECTORY = 0xC00000BA
_STATUS_NOT_A_DIRECTORY = 0xC0000103
_STATUS_ACCESS_DENIED = 0xC0000022
_STATUS_HIGH_BIT = 0x80000000

_WIN32 = "win32"
_ERR_REPARSE_POINT = "Refusing to follow reparse point"
_ERR_NOT_REGULAR = "Path is not a regular file"
_ERR_IS_DIR = "Path is a directory (not a regular file)"
_ERR_NOT_DIR = "Not a directory"
_ERR_ROOT_CHANGED = "Pinned project root changed"
_ERR_INVALID_COMPONENT = "Invalid path component"

RootIdentity = tuple[int, int, int]


class _UnicodeString(ctypes.Structure):
    _fields_ = [
        ("Length", ctypes.c_uint16),
        ("MaximumLength", ctypes.c_uint16),
        ("Buffer", ctypes.c_wchar_p),
    ]


class _ObjectAttributes(ctypes.Structure):
    _fields_ = [
        ("Length", ctypes.c_uint32),
        ("RootDirectory", ctypes.c_void_p),
        ("ObjectName", ctypes.POINTER(_UnicodeString)),
        ("Attributes", ctypes.c_uint32),
        ("SecurityDescriptor", ctypes.c_void_p),
        ("SecurityQualityOfService", ctypes.c_void_p),
    ]


class _IoStatusBlock(ctypes.Structure):
    _fields_ = [
        ("Status", ctypes.c_void_p),
        ("Information", ctypes.c_size_t),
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


def _rename_information(parent_handle: int, name: str, flags: int) -> ctypes.Structure:
    """`FILE_RENAME_INFORMATION`: take `name` in the folder `parent_handle`.

    The older request has a boolean, `ReplaceIfExists`, in place of `Flags`.
    """
    units = memoryview(name.encode("utf-16-le")).cast("H").tolist()

    class _FileRenameInformation(ctypes.Structure):
        _fields_ = [
            ("Flags", ctypes.c_uint32),
            ("RootDirectory", ctypes.c_void_p),
            ("FileNameLength", ctypes.c_uint32),
            ("FileName", ctypes.c_uint16 * (len(units) + 1)),
        ]

    info = _FileRenameInformation(
        Flags=flags,
        RootDirectory=parent_handle,
        FileNameLength=2 * len(units),
    )
    info.FileName[: len(units)] = units
    return info


class _WinHandleOps(Protocol):
    def open_anchor(self, anchor_path: str) -> int: ...

    def nt_open_relative(
        self,
        parent_handle: int,
        component: str,
        desired_access: int,
        disposition: int,
        create_options: int,
        path_for_error: str,
    ) -> int: ...

    def query_info(
        self, handle: int, path_for_error: str
    ) -> tuple[int, RootIdentity]: ...

    def get_file_type(self, handle: int) -> int: ...

    def close_handle(self, handle: int) -> None: ...

    def open_osfhandle(self, handle: int, crt_flags: int) -> int: ...

    def mark_delete(self, handle: int, path_for_error: str) -> None: ...

    def rename_over(
        self, handle: int, parent_handle: int, name: str, path_for_error: str
    ) -> None: ...


def _extended_anchor(anchor: str) -> str:
    if anchor.startswith("\\\\?\\"):
        return anchor
    if anchor.startswith("\\\\"):
        return f"\\\\?\\UNC\\{anchor[2:]}"
    return f"\\\\?\\{anchor}"


def _ntstatus_to_exception(
    status: int, path_for_error: str, dos_error: int | None
) -> OSError:
    if status in (_STATUS_OBJECT_NAME_NOT_FOUND, _STATUS_OBJECT_PATH_NOT_FOUND):
        return FileNotFoundError(errno.ENOENT, "Path not found", path_for_error)
    if status == _STATUS_OBJECT_NAME_COLLISION:
        return FileExistsError(errno.EEXIST, "Path already exists", path_for_error)
    if status == _STATUS_FILE_IS_A_DIRECTORY:
        return IsADirectoryError(errno.EISDIR, _ERR_IS_DIR, path_for_error)
    if status == _STATUS_NOT_A_DIRECTORY:
        return NotADirectoryError(errno.ENOTDIR, _ERR_NOT_DIR, path_for_error)
    if status == _STATUS_ACCESS_DENIED:
        return PermissionError(errno.EACCES, "Access denied", path_for_error)
    if dos_error is not None and hasattr(ctypes, "WinError"):
        return ctypes.WinError(dos_error)
    return OSError(errno.EIO, f"NTSTATUS 0x{status:08X}", path_for_error)


def _raise_last_win_error(fallback_msg: str, path_for_error: str) -> OSError:
    win_err = getattr(ctypes, "WinError", None)
    get_last_error = getattr(ctypes, "get_last_error", None)
    if win_err is not None and get_last_error is not None:
        return win_err(get_last_error())
    return OSError(errno.EIO, fallback_msg, path_for_error)


class _NativeWinOps:
    """Thin wrapper around Windows kernel32, ntdll, and msvcrt handle APIs."""

    _kernel32: ctypes.CDLL
    _ntdll: ctypes.CDLL
    _open_osfhandle_fn: Callable[[int, int], int]

    def __init__(self) -> None:
        win_dll = getattr(ctypes, "WinDLL", None)
        if sys.platform != _WIN32 or win_dll is None:
            raise OSError(errno.ENOTSUP, "Windows NT APIs are unavailable")
        import msvcrt

        self._open_osfhandle_fn = msvcrt.open_osfhandle
        kernel32 = win_dll("kernel32", use_last_error=True)
        ntdll = win_dll("ntdll", use_last_error=False)
        self._configure_kernel32(kernel32)
        self._configure_ntdll(ntdll)
        self._kernel32 = kernel32
        self._ntdll = ntdll

    @staticmethod
    def _configure_kernel32(kernel32: ctypes.CDLL) -> None:
        kernel32.CreateFileW.argtypes = [
            ctypes.c_wchar_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_void_p,
        ]
        kernel32.CreateFileW.restype = ctypes.c_void_p
        kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
        kernel32.CloseHandle.restype = ctypes.c_int
        kernel32.GetFileInformationByHandle.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_ByHandleFileInformation),
        ]
        kernel32.GetFileInformationByHandle.restype = ctypes.c_int
        kernel32.GetFileType.argtypes = [ctypes.c_void_p]
        kernel32.GetFileType.restype = ctypes.c_uint32
        kernel32.SetFileInformationByHandle.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_uint32,
        ]
        kernel32.SetFileInformationByHandle.restype = ctypes.c_int

    @staticmethod
    def _configure_ntdll(ntdll: ctypes.CDLL) -> None:
        ntdll.NtCreateFile.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_uint32,
            ctypes.POINTER(_ObjectAttributes),
            ctypes.POINTER(_IoStatusBlock),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_uint32,
        ]
        ntdll.NtCreateFile.restype = ctypes.c_uint32
        ntdll.NtSetInformationFile.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_IoStatusBlock),
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
        ]
        ntdll.NtSetInformationFile.restype = ctypes.c_uint32
        ntdll.RtlNtStatusToDosError.argtypes = [ctypes.c_uint32]
        ntdll.RtlNtStatusToDosError.restype = ctypes.c_uint32

    def open_anchor(self, anchor_path: str) -> int:
        handle = self._kernel32.CreateFileW(
            _extended_anchor(anchor_path),
            _DIR_ACCESS,
            _FILE_SHARE_ALL,
            None,
            _OPEN_EXISTING,
            _ANCHOR_FLAGS,
            None,
        )
        if handle in (None, 0, _INVALID_HANDLE_VALUE):
            raise _raise_last_win_error("CreateFileW failed", anchor_path)
        return int(handle)

    def nt_open_relative(
        self,
        parent_handle: int,
        component: str,
        desired_access: int,
        disposition: int,
        create_options: int,
        path_for_error: str,
    ) -> int:
        encoded_len = len(component.encode("utf-16-le"))
        buf = ctypes.create_unicode_buffer(component)
        u_name = _UnicodeString(
            Length=encoded_len,
            MaximumLength=encoded_len + 2,
            Buffer=ctypes.cast(buf, ctypes.c_wchar_p),
        )
        obj_attr = _ObjectAttributes(
            Length=ctypes.sizeof(_ObjectAttributes),
            RootDirectory=ctypes.c_void_p(parent_handle),
            ObjectName=ctypes.pointer(u_name),
            Attributes=_OBJ_CASE_INSENSITIVE,
            SecurityDescriptor=None,
            SecurityQualityOfService=None,
        )
        io_status = _IoStatusBlock()
        out_handle = ctypes.c_void_p()
        file_attrs = (
            _FILE_ATTRIBUTE_DIRECTORY
            if create_options & _FILE_DIRECTORY_FILE
            else _FILE_ATTRIBUTE_NORMAL
        )
        status = int(
            self._ntdll.NtCreateFile(
                ctypes.byref(out_handle),
                desired_access,
                ctypes.byref(obj_attr),
                ctypes.byref(io_status),
                None,
                file_attrs,
                _FILE_SHARE_ALL,
                disposition,
                create_options,
                None,
                0,
            )
        )
        if status >= _STATUS_HIGH_BIT:
            dos_err = int(self._ntdll.RtlNtStatusToDosError(status))
            raise _ntstatus_to_exception(status, path_for_error, dos_err)
        if out_handle.value in (None, 0, _INVALID_HANDLE_VALUE):
            raise OSError(errno.EIO, "NtCreateFile returned invalid handle")
        return int(out_handle.value)

    def query_info(self, handle: int, path_for_error: str) -> tuple[int, RootIdentity]:
        info = _ByHandleFileInformation()
        ok = self._kernel32.GetFileInformationByHandle(
            ctypes.c_void_p(handle), ctypes.byref(info)
        )
        if not ok:
            raise _raise_last_win_error(
                "GetFileInformationByHandle failed", path_for_error
            )
        identity: RootIdentity = (
            int(info.dwVolumeSerialNumber),
            int(info.nFileIndexHigh),
            int(info.nFileIndexLow),
        )
        return int(info.dwFileAttributes), identity

    def get_file_type(self, handle: int) -> int:
        return int(self._kernel32.GetFileType(ctypes.c_void_p(handle)))

    def close_handle(self, handle: int) -> None:
        self._kernel32.CloseHandle(ctypes.c_void_p(handle))

    def open_osfhandle(self, handle: int, crt_flags: int) -> int:
        return int(self._open_osfhandle_fn(handle, crt_flags))

    def mark_delete(self, handle: int, path_for_error: str) -> None:
        flag = ctypes.c_uint8(1)
        ok = self._kernel32.SetFileInformationByHandle(
            ctypes.c_void_p(handle),
            _FILE_DISPOSITION_INFO,
            ctypes.byref(flag),
            ctypes.sizeof(flag),
        )
        if not ok:
            raise _raise_last_win_error(
                "SetFileInformationByHandle failed", path_for_error
            )

    def rename_over(
        self, handle: int, parent_handle: int, name: str, path_for_error: str
    ) -> None:
        status = 0
        for information_class, flags in _RENAME_REQUESTS:
            info = _rename_information(parent_handle, name, flags)
            io_status = _IoStatusBlock()
            status = int(
                self._ntdll.NtSetInformationFile(
                    ctypes.c_void_p(handle),
                    ctypes.byref(io_status),
                    ctypes.byref(info),
                    ctypes.sizeof(info),
                    information_class,
                )
            )
            if status < _STATUS_HIGH_BIT:
                return
        dos_err = int(self._ntdll.RtlNtStatusToDosError(status))
        raise _ntstatus_to_exception(status, path_for_error, dos_err)


_CACHED_OPS: _WinHandleOps | None = None


def _get_win_ops() -> _WinHandleOps:
    global _CACHED_OPS
    if _CACHED_OPS is None:
        _CACHED_OPS = _NativeWinOps()
    return _CACHED_OPS


def windows_unsupported_reason() -> str | None:
    if sys.platform != _WIN32:
        return "Windows handle-relative backend requires win32"
    if not hasattr(ctypes, "WinDLL"):
        return "Windows handle-relative backend requires ctypes.WinDLL"
    try:
        _get_win_ops()
    except OSError as exc:
        return str(exc)
    return None


def _validate_component(component: str, path_for_error: str) -> None:
    if (
        not component
        or component in (".", "..")
        or "/" in component
        or "\\" in component
        or ":" in component
        or "\x00" in component
    ):
        raise PermissionError(errno.EACCES, _ERR_INVALID_COMPONENT, path_for_error)


def _require_non_reparse_dir(
    ops: _WinHandleOps, handle: int, path_for_error: str
) -> RootIdentity:
    attrs, identity = ops.query_info(handle, path_for_error)
    if attrs & _FILE_ATTRIBUTE_REPARSE_POINT:
        raise OSError(errno.ELOOP, _ERR_REPARSE_POINT, path_for_error)
    if not (attrs & _FILE_ATTRIBUTE_DIRECTORY):
        raise NotADirectoryError(errno.ENOTDIR, _ERR_NOT_DIR, path_for_error)
    return identity


def _require_regular_disk_file(
    ops: _WinHandleOps, handle: int, path_for_error: str
) -> None:
    if ops.get_file_type(handle) != _FILE_TYPE_DISK:
        raise OSError(errno.EINVAL, _ERR_NOT_REGULAR, path_for_error)
    attrs, _ = ops.query_info(handle, path_for_error)
    if attrs & _FILE_ATTRIBUTE_REPARSE_POINT:
        raise OSError(errno.ELOOP, _ERR_REPARSE_POINT, path_for_error)
    if attrs & _FILE_ATTRIBUTE_DIRECTORY:
        raise IsADirectoryError(errno.EISDIR, _ERR_IS_DIR, path_for_error)
    if attrs & _FILE_ATTRIBUTE_DEVICE:
        raise OSError(errno.EINVAL, _ERR_NOT_REGULAR, path_for_error)


def _walk_root_handle(root: Path, ops: _WinHandleOps) -> tuple[int, RootIdentity]:
    anchor = root.anchor
    if not anchor:
        raise ValueError(f"Root path must be anchored: {root}")
    handle = ops.open_anchor(anchor)
    try:
        identity = _require_non_reparse_dir(ops, handle, anchor)
        for component in root.parts[1:]:
            child = ops.nt_open_relative(
                handle,
                component,
                _DIR_ACCESS,
                _FILE_OPEN,
                _DIR_OPEN_OPTIONS,
                str(root),
            )
            ops.close_handle(handle)
            handle = child
            identity = _require_non_reparse_dir(ops, handle, str(root))
        return handle, identity
    except BaseException:
        ops.close_handle(handle)
        raise


def pin_root_identity(root: Path, *, ops: _WinHandleOps | None = None) -> RootIdentity:
    """Walk every ancestor without following reparse points and return root ID."""
    active_ops = ops if ops is not None else _get_win_ops()
    handle, identity = _walk_root_handle(root, active_ops)
    active_ops.close_handle(handle)
    return identity


def _step_child_dir(
    ops: _WinHandleOps,
    parent: int,
    component: str,
    create: bool,
    path_for_error: str,
) -> int:
    _validate_component(component, path_for_error)
    try:
        child = ops.nt_open_relative(
            parent,
            component,
            _DIR_ACCESS,
            _FILE_OPEN,
            _DIR_OPEN_OPTIONS,
            path_for_error,
        )
    except FileNotFoundError:
        if not create:
            raise
        try:
            child = ops.nt_open_relative(
                parent,
                component,
                _DIR_ACCESS,
                _FILE_CREATE,
                _DIR_OPEN_OPTIONS,
                path_for_error,
            )
        except FileExistsError:
            child = ops.nt_open_relative(
                parent,
                component,
                _DIR_ACCESS,
                _FILE_OPEN,
                _DIR_OPEN_OPTIONS,
                path_for_error,
            )
    try:
        _require_non_reparse_dir(ops, child, path_for_error)
        return child
    except BaseException:
        ops.close_handle(child)
        raise


def _access_and_crt_flags(access_mode: int) -> tuple[int, int]:
    no_inherit = getattr(os, "O_NOINHERIT", 0)
    if access_mode == os.O_RDWR:
        return _RDWR_ACCESS, no_inherit
    if access_mode == os.O_WRONLY:
        return _WRITE_ACCESS, no_inherit
    return _READ_ACCESS, os.O_RDONLY | no_inherit


@contextmanager
def open_confined_fd_windows(
    root: Path,
    expected_root_id: RootIdentity,
    parts: tuple[str, ...],
    path_for_error: str,
    *,
    access_mode: int,
    create: bool,
    ops: _WinHandleOps | None = None,
) -> Generator[int]:
    """Open `parts` under `root` via handle-relative `NtCreateFile` without reparse traversal."""
    active_ops = ops if ops is not None else _get_win_ops()
    parent, identity = _walk_root_handle(root, active_ops)
    leaf_handle: int | None = None
    descriptor: int | None = None
    try:
        if identity != expected_root_id:
            raise PermissionError(errno.EACCES, _ERR_ROOT_CHANGED, str(root))
        for component in parts[:-1]:
            child = _step_child_dir(
                active_ops, parent, component, create, path_for_error
            )
            active_ops.close_handle(parent)
            parent = child
        leaf = parts[-1]
        _validate_component(leaf, path_for_error)
        desired_access, crt_flags = _access_and_crt_flags(access_mode)
        disposition = _FILE_OPEN_IF if create else _FILE_OPEN
        leaf_handle = active_ops.nt_open_relative(
            parent,
            leaf,
            desired_access,
            disposition,
            _LEAF_OPEN_OPTIONS,
            path_for_error,
        )
        _require_regular_disk_file(active_ops, leaf_handle, path_for_error)
        descriptor = active_ops.open_osfhandle(leaf_handle, crt_flags)
        leaf_handle = None
        yield descriptor
    finally:
        if descriptor is not None:
            os.close(descriptor)
        if leaf_handle is not None:
            active_ops.close_handle(leaf_handle)
        active_ops.close_handle(parent)


def unlink_confined_windows(
    root: Path,
    expected_root_id: RootIdentity,
    parts: tuple[str, ...],
    path_for_error: str,
    *,
    missing_ok: bool = False,
    ops: _WinHandleOps | None = None,
) -> None:
    """Unlink a regular file under `root` without following reparse points."""
    active_ops = ops if ops is not None else _get_win_ops()
    parent, identity = _walk_root_handle(root, active_ops)
    leaf_handle: int | None = None
    try:
        if identity != expected_root_id:
            raise PermissionError(errno.EACCES, _ERR_ROOT_CHANGED, str(root))
        for component in parts[:-1]:
            child = _step_child_dir(
                active_ops, parent, component, False, path_for_error
            )
            active_ops.close_handle(parent)
            parent = child
        leaf = parts[-1]
        _validate_component(leaf, path_for_error)
        leaf_handle = active_ops.nt_open_relative(
            parent,
            leaf,
            _DELETE_ACCESS,
            _FILE_OPEN,
            _LEAF_OPEN_OPTIONS,
            path_for_error,
        )
        _require_regular_disk_file(active_ops, leaf_handle, path_for_error)
        active_ops.mark_delete(leaf_handle, path_for_error)
    except FileNotFoundError:
        if not missing_ok:
            raise
    finally:
        if leaf_handle is not None:
            active_ops.close_handle(leaf_handle)
        active_ops.close_handle(parent)


def _delete_name(
    ops: _WinHandleOps, parent: int, name: str, path_for_error: str
) -> None:
    """Delete the file or link `name` itself, if there is one."""
    try:
        handle = ops.nt_open_relative(
            parent,
            name,
            _DELETE_ACCESS,
            _FILE_OPEN,
            _LEAF_OPEN_OPTIONS,
            path_for_error,
        )
    except FileNotFoundError:
        return
    try:
        ops.mark_delete(handle, path_for_error)
    finally:
        ops.close_handle(handle)


def _write_and_close(
    ops: _WinHandleOps, handle: int, content: bytes, path_for_error: str
) -> None:
    try:
        _require_regular_disk_file(ops, handle, path_for_error)
        descriptor = ops.open_osfhandle(handle, _access_and_crt_flags(os.O_WRONLY)[1])
    except BaseException:
        ops.close_handle(handle)
        raise
    with os.fdopen(descriptor, "wb") as stream:
        stream.write(content)


def replace_confined_windows(
    root: Path,
    expected_root_id: RootIdentity,
    parts: tuple[str, ...],
    path_for_error: str,
    content: bytes,
    temp: str,
    *,
    ops: _WinHandleOps | None = None,
) -> None:
    """Rename a new file holding `content` over `parts` under `root`, without
    following reparse points. Missing parent folders are created. The new file
    is `temp` until then, which must be a name no file has."""
    active_ops = ops if ops is not None else _get_win_ops()
    parent, identity = _walk_root_handle(root, active_ops)
    try:
        if identity != expected_root_id:
            raise PermissionError(errno.EACCES, _ERR_ROOT_CHANGED, str(root))
        for component in parts[:-1]:
            child = _step_child_dir(active_ops, parent, component, True, path_for_error)
            active_ops.close_handle(parent)
            parent = child
        leaf = parts[-1]
        _validate_component(leaf, path_for_error)
        # Outside the `try`: a file that already has the name is not cgr's to
        # delete.
        created = active_ops.nt_open_relative(
            parent,
            temp,
            _WRITE_ACCESS,
            _FILE_CREATE,
            _LEAF_OPEN_OPTIONS,
            path_for_error,
        )
        try:
            _write_and_close(active_ops, created, content, path_for_error)
            handle = active_ops.nt_open_relative(
                parent,
                temp,
                _DELETE_ACCESS,
                _FILE_OPEN,
                _LEAF_OPEN_OPTIONS,
                path_for_error,
            )
            try:
                _require_regular_disk_file(active_ops, handle, path_for_error)
                active_ops.rename_over(handle, parent, leaf, path_for_error)
            finally:
                active_ops.close_handle(handle)
        except BaseException:
            with suppress(OSError):
                _delete_name(active_ops, parent, temp, path_for_error)
            raise
    finally:
        active_ops.close_handle(parent)
