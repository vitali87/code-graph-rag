"""Isolated regex search worker run in a child process with a hard timeout (#3869).

Runs as `python -P -m codebase_rag.tools.regex_worker` from a normal install or
as `<binary> --regex-search-child` in a PyInstaller frozen build, mirroring
`codebase_rag.mgclient_probe`. Request arrives on stdin and matches leave on
stdout as JSON so catastrophic backtracking can be killed by the parent's
subprocess timeout without freezing the MCP server.
"""

from __future__ import annotations

import json
import os
import re
import stat
import sys
from pathlib import Path, PurePosixPath
from typing import TypedDict

DEFAULT_MAX_TEXT_FILE_BYTES = 2 * 1024 * 1024
DEFAULT_BINARY_PROBE_BYTES = 8192


class RegexWorkerRequest(TypedDict):
    pattern: str
    case_sensitive: bool
    max_results: int
    preview_cap: int
    repo_root: str
    files: list[str]
    max_bytes: int
    binary_probe_bytes: int


class RegexWorkerMatch(TypedDict):
    path: str
    line: int
    col: int
    text: str


class RegexWorkerResponse(TypedDict):
    matches: list[RegexWorkerMatch]
    total_matches: int
    files_searched: int
    truncated: bool


def _validated_rel_parts(rel_posix: str) -> tuple[str, ...] | None:
    if not rel_posix or "\x00" in rel_posix:
        return None
    pure = PurePosixPath(rel_posix)
    if pure.is_absolute():
        return None
    parts = pure.parts
    if not parts or any(part in ("", ".", "..") for part in parts):
        return None
    return parts


def _open_confined_posix(root: Path, parts: tuple[str, ...]) -> int | None:
    dir_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    leaf_flags = os.O_RDONLY | nofollow | getattr(os, "O_NONBLOCK", 0)
    dir_fd: int | None = None
    try:
        dir_fd = os.open(root, dir_flags)
        for part in parts[:-1]:
            next_fd = os.open(part, dir_flags | nofollow, dir_fd=dir_fd)
            os.close(dir_fd)
            dir_fd = next_fd
        return os.open(parts[-1], leaf_flags, dir_fd=dir_fd)
    except OSError:
        return None
    finally:
        if dir_fd is not None:
            os.close(dir_fd)


def _open_confined_fallback(root: Path, parts: tuple[str, ...]) -> int | None:
    current = root
    try:
        for part in parts:
            current = current / part
            if current.is_symlink():
                return None
        # Both sides resolved: the caller's root may itself be a link, a mapped
        # drive or a Windows short name (`RUNNER~1`), and every file under it
        # then looked as if it lay outside.
        current.resolve().relative_to(root.resolve())
        if not stat.S_ISREG(os.lstat(current).st_mode):
            return None
        return os.open(current, os.O_RDONLY | getattr(os, "O_BINARY", 0))
    except (OSError, ValueError):
        return None


def open_confined_regular_fd(
    root: Path, rel_posix: str, max_bytes: int = DEFAULT_MAX_TEXT_FILE_BYTES
) -> int | None:
    """Open `rel_posix` inside `root` without following symlinks or blocking on FIFOs.

    Returns an open read-only file descriptor verified via `fstat` to be a
    regular file within `max_bytes`, or `None` if skipped/unsafe.
    """
    parts = _validated_rel_parts(rel_posix)
    if parts is None:
        return None
    use_dir_fd = hasattr(os, "O_NOFOLLOW") and os.open in os.supports_dir_fd
    fd = (
        _open_confined_posix(root, parts)
        if use_dir_fd
        else _open_confined_fallback(root, parts)
    )
    if fd is None:
        return None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size > max_bytes:
            os.close(fd)
            return None
    except OSError:
        os.close(fd)
        return None
    return fd


def read_confined_text(
    root: Path,
    rel_posix: str,
    *,
    max_bytes: int = DEFAULT_MAX_TEXT_FILE_BYTES,
    binary_probe_bytes: int = DEFAULT_BINARY_PROBE_BYTES,
) -> str | None:
    """Read a regular, non-binary text file inside `root` from one validated fd."""
    fd = open_confined_regular_fd(root, rel_posix, max_bytes=max_bytes)
    if fd is None:
        return None
    try:
        with os.fdopen(fd, "rb") as fh:
            head = fh.read(binary_probe_bytes)
            if b"\x00" in head:
                return None
            remaining = max_bytes - len(head)
            tail = fh.read(remaining + 1)
            if len(tail) > remaining:
                return None
            return (head + tail).decode("utf-8", errors="replace")
    except OSError:
        return None


def _search_text_content(
    rel: str,
    text: str,
    compiled: re.Pattern[str],
    preview_cap: int,
    matches: list[RegexWorkerMatch],
    max_results: int,
) -> bool:
    """Append regex matches from `text`; return True once `max_results` is hit."""
    for lineno, line in enumerate(text.splitlines(), start=1):
        match = compiled.search(line)
        if match is None:
            continue
        if len(matches) >= max_results:
            return True
        preview = line[:preview_cap] + "..." if len(line) > preview_cap else line
        matches.append(
            RegexWorkerMatch(path=rel, line=lineno, col=match.start(), text=preview)
        )
    return False


def run(request: RegexWorkerRequest) -> RegexWorkerResponse:
    flags = 0 if request["case_sensitive"] else re.IGNORECASE
    compiled = re.compile(request["pattern"], flags)
    max_results = request["max_results"]
    preview_cap = request["preview_cap"]
    root = Path(request["repo_root"]).resolve()
    max_bytes = int(request.get("max_bytes", DEFAULT_MAX_TEXT_FILE_BYTES))
    probe_bytes = int(request.get("binary_probe_bytes", DEFAULT_BINARY_PROBE_BYTES))
    matches: list[RegexWorkerMatch] = []
    files_searched = 0
    truncated = False
    for rel in request["files"]:
        text = read_confined_text(
            root, rel, max_bytes=max_bytes, binary_probe_bytes=probe_bytes
        )
        if text is None:
            continue
        files_searched += 1
        if _search_text_content(rel, text, compiled, preview_cap, matches, max_results):
            truncated = True
            break
    return RegexWorkerResponse(
        matches=matches,
        total_matches=len(matches),
        files_searched=files_searched,
        truncated=truncated,
    )


def main() -> int:
    request: RegexWorkerRequest = json.loads(sys.stdin.read())
    response = run(request)
    sys.stdout.write(json.dumps(response))
    return 0


if __name__ == "__main__":
    sys.exit(main())
