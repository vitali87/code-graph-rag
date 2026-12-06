"""Deterministic, ignore-aware repository file discovery and text search (#3869)."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from fnmatch import fnmatch
from pathlib import Path, PurePosixPath
from typing import NamedTuple, TypedDict

from .. import constants as cs
from ..config import load_ignore_patterns
from ..sensitive_paths import is_git_internal, is_sensitive_path
from ..utils.path_utils import is_regular_file, should_skip_path

_MAX_TEXT_FILE_BYTES = 2 * 1024 * 1024
_BINARY_PROBE_BYTES = 8192
_MAX_LINE_PREVIEW = 300
_DEFAULT_FIND_MAX = 200
_DEFAULT_SEARCH_MAX = 100
REGEX_SEARCH_TIMEOUT_SECONDS = 5.0

# Pure-stdlib regex worker run in an isolated child process with a hard OS
# timeout so catastrophic backtracking patterns cannot freeze the MCP server.
_REGEX_WORKER_SCRIPT = (
    "import json, re, sys\n"
    "req = json.loads(sys.stdin.read())\n"
    "pat = re.compile(req['pattern'], 0 if req['case_sensitive'] else re.IGNORECASE)\n"
    "limit = req['max_results']\n"
    "cap = req['preview_cap']\n"
    "matches = []\n"
    "files_searched = 0\n"
    "truncated = False\n"
    "for rel, abs_path in req['files']:\n"
    "    files_searched += 1\n"
    "    try:\n"
    "        text = open(abs_path, encoding='utf-8', errors='replace').read()\n"
    "    except OSError:\n"
    "        continue\n"
    "    for lineno, line in enumerate(text.splitlines(), 1):\n"
    "        m = pat.search(line)\n"
    "        if m is None:\n"
    "            continue\n"
    "        if len(matches) >= limit:\n"
    "            truncated = True\n"
    "            break\n"
    "        preview = line[:cap] + '...' if len(line) > cap else line\n"
    "        matches.append({'path': rel, 'line': lineno, 'col': m.start(), 'text': preview})\n"
    "    if truncated:\n"
    "        break\n"
    "sys.stdout.write(json.dumps({'matches': matches, 'total_matches': len(matches), "
    "'files_searched': files_searched, 'truncated': truncated}))\n"
)


class FindFilesResult(TypedDict):
    files: list[str]
    total: int
    truncated: bool


class TextMatch(TypedDict):
    path: str
    line: int
    col: int
    text: str


class SearchTextResult(TypedDict):
    matches: list[TextMatch]
    total_matches: int
    files_searched: int
    truncated: bool


class SearchTextOptions(NamedTuple):
    directory: str = "."
    file_glob: str | None = None
    regex: bool = False
    case_sensitive: bool = True
    max_results: int = _DEFAULT_SEARCH_MAX
    allow_sensitive: bool = False


class RepoSearchError(ValueError):
    """Raised when a repository file or text search request is invalid."""


def _resolve_search_dir(
    repo_root: Path, directory: str, *, allow_sensitive: bool = False
) -> tuple[Path, Path]:
    resolved_root = repo_root.resolve()
    target = (resolved_root / directory).resolve()
    try:
        target.relative_to(resolved_root)
    except (OSError, ValueError) as error:
        raise RepoSearchError(
            cs.REPO_SEARCH_OUTSIDE_ROOT.format(path=directory)
        ) from error
    if is_git_internal(target, resolved_root) or (
        not allow_sensitive and is_sensitive_path(target)
    ):
        raise RepoSearchError(cs.REPO_SEARCH_OUTSIDE_ROOT.format(path=directory))
    if not target.is_dir():
        raise RepoSearchError(cs.REPO_SEARCH_NOT_DIR.format(path=directory))
    return resolved_root, target


def _matches_glob(rel_posix: str, pattern: str) -> bool:
    if pattern in ("*", "**", "**/*"):
        return True
    if PurePosixPath(rel_posix).match(pattern):
        return True
    if "**" in pattern:
        return fnmatch(rel_posix, pattern)
    return False


def _skip_dir(
    candidate: Path,
    resolved_root: Path,
    exclude: frozenset[str],
    unignore: frozenset[str],
    include_ignored: bool,
) -> bool:
    if candidate.is_symlink() or is_git_internal(candidate, resolved_root):
        return True
    return not include_ignored and should_skip_path(
        candidate, resolved_root, exclude, unignore, is_file=False
    )


def _skip_file(
    candidate: Path,
    resolved_root: Path,
    exclude: frozenset[str],
    unignore: frozenset[str],
    *,
    include_ignored: bool,
    allow_sensitive: bool,
) -> bool:
    # Reject symlinks, FIFOs/named pipes, sockets, and device nodes upfront so
    # nothing later can block on open() or escape the repo root.
    if (
        candidate.is_symlink()
        or not is_regular_file(candidate)
        or candidate.name in cs.CGR_STATE_FILENAMES
    ):
        return True
    if is_git_internal(candidate, resolved_root):
        return True
    if not allow_sensitive and is_sensitive_path(candidate):
        return True
    return not include_ignored and should_skip_path(
        candidate, resolved_root, exclude, unignore, is_file=True
    )


def _walk_repo_files(
    resolved_root: Path,
    search_dir: Path,
    *,
    include_ignored: bool = False,
    allow_sensitive: bool = False,
) -> list[tuple[str, Path]]:
    patterns = load_ignore_patterns(resolved_root)
    exclude = frozenset() if include_ignored else patterns.exclude
    unignore = patterns.unignore
    collected: list[tuple[str, Path]] = []

    for dirpath, dirnames, filenames in os.walk(search_dir, followlinks=False):
        current = Path(dirpath)
        dirnames[:] = [
            name
            for name in sorted(dirnames)
            if not _skip_dir(
                current / name, resolved_root, exclude, unignore, include_ignored
            )
        ]
        for name in sorted(filenames):
            candidate = current / name
            if _skip_file(
                candidate,
                resolved_root,
                exclude,
                unignore,
                include_ignored=include_ignored,
                allow_sensitive=allow_sensitive,
            ):
                continue
            collected.append(
                (candidate.relative_to(resolved_root).as_posix(), candidate)
            )
    collected.sort(key=lambda item: item[0])
    return collected


def find_files(
    repo_root: Path,
    pattern: str = "**/*",
    *,
    directory: str = ".",
    max_results: int = _DEFAULT_FIND_MAX,
    include_ignored: bool = False,
    allow_sensitive: bool = False,
) -> FindFilesResult:
    """List repo-relative file paths matching `pattern` under `directory`."""
    if max_results < 1:
        raise RepoSearchError(cs.REPO_SEARCH_LIMIT_INVALID.format(limit=max_results))
    resolved_root, search_dir = _resolve_search_dir(
        repo_root, directory, allow_sensitive=allow_sensitive
    )
    matched = [
        rel
        for rel, _ in _walk_repo_files(
            resolved_root,
            search_dir,
            include_ignored=include_ignored,
            allow_sensitive=allow_sensitive,
        )
        if _matches_glob(rel, pattern)
    ]
    return FindFilesResult(
        files=matched[:max_results],
        total=len(matched),
        truncated=len(matched) > max_results,
    )


def _is_binary_or_large(path: Path) -> bool:
    if not is_regular_file(path):
        return True
    try:
        if path.stat().st_size > _MAX_TEXT_FILE_BYTES:
            return True
        with path.open("rb") as fh:
            chunk = fh.read(_BINARY_PROBE_BYTES)
        return b"\x00" in chunk
    except OSError:
        return True


def _validate_regex(pattern: str, case_sensitive: bool) -> None:
    flags = 0 if case_sensitive else re.IGNORECASE
    try:
        re.compile(pattern, flags)
    except re.error as error:
        raise RepoSearchError(
            cs.REPO_SEARCH_BAD_REGEX.format(pattern=pattern, error=error)
        ) from error


def _search_literal_file(
    rel: str,
    path: Path,
    needle: str,
    case_sensitive: bool,
    matches: list[TextMatch],
    max_results: int,
) -> bool:
    """Append literal substring matches from `path`; return True if truncated."""
    try:
        text = path.read_text(encoding=cs.ENCODING_UTF8, errors="replace")
    except OSError:
        return False
    target = needle if case_sensitive else needle.lower()
    for lineno, line in enumerate(text.splitlines(), start=1):
        haystack = line if case_sensitive else line.lower()
        col = haystack.find(target)
        if col < 0:
            continue
        if len(matches) >= max_results:
            return True
        preview = (
            line[:_MAX_LINE_PREVIEW] + "..." if len(line) > _MAX_LINE_PREVIEW else line
        )
        matches.append(TextMatch(path=rel, line=lineno, col=col, text=preview))
    return False


def _search_regex_subprocess(
    pattern: str,
    files: list[tuple[str, Path]],
    case_sensitive: bool,
    max_results: int,
) -> SearchTextResult:
    """Run regex matching in a killable child process with a hard deadline."""
    payload = json.dumps(
        {
            "pattern": pattern,
            "case_sensitive": case_sensitive,
            "max_results": max_results,
            "preview_cap": _MAX_LINE_PREVIEW,
            "files": [[rel, str(path)] for rel, path in files],
        }
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-c", _REGEX_WORKER_SCRIPT],
            input=payload,
            capture_output=True,
            text=True,
            timeout=REGEX_SEARCH_TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired as error:
        raise RepoSearchError(
            cs.REPO_SEARCH_REGEX_TIMEOUT.format(
                pattern=pattern, seconds=REGEX_SEARCH_TIMEOUT_SECONDS
            )
        ) from error
    if proc.returncode != 0:
        raise RepoSearchError(
            cs.REPO_SEARCH_BAD_REGEX.format(
                pattern=pattern, error=proc.stderr.strip() or f"exit {proc.returncode}"
            )
        )
    data = json.loads(proc.stdout)
    return SearchTextResult(
        matches=data["matches"],
        total_matches=int(data["total_matches"]),
        files_searched=int(data["files_searched"]),
        truncated=bool(data["truncated"]),
    )


def search_text(
    repo_root: Path,
    pattern: str,
    options: SearchTextOptions | None = None,
) -> SearchTextResult:
    """Search repository text files deterministically for literal or regex matches."""
    opts = options or SearchTextOptions()
    if not pattern:
        raise RepoSearchError(cs.REPO_SEARCH_EMPTY_PATTERN)
    if opts.max_results < 1:
        raise RepoSearchError(
            cs.REPO_SEARCH_LIMIT_INVALID.format(limit=opts.max_results)
        )
    if opts.regex:
        _validate_regex(pattern, opts.case_sensitive)
    resolved_root, search_dir = _resolve_search_dir(
        repo_root, opts.directory, allow_sensitive=opts.allow_sensitive
    )
    candidates = [
        (rel, path)
        for rel, path in _walk_repo_files(
            resolved_root, search_dir, allow_sensitive=opts.allow_sensitive
        )
        if (not opts.file_glob or _matches_glob(rel, opts.file_glob))
        and not _is_binary_or_large(path)
    ]
    if opts.regex:
        return _search_regex_subprocess(
            pattern, candidates, opts.case_sensitive, opts.max_results
        )
    matches: list[TextMatch] = []
    files_searched = 0
    for rel, path in candidates:
        files_searched += 1
        if _search_literal_file(
            rel, path, pattern, opts.case_sensitive, matches, opts.max_results
        ):
            return SearchTextResult(
                matches=matches,
                total_matches=len(matches),
                files_searched=files_searched,
                truncated=True,
            )
    return SearchTextResult(
        matches=matches,
        total_matches=len(matches),
        files_searched=files_searched,
        truncated=False,
    )
