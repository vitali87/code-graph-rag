"""Deterministic, ignore-aware repository file discovery and text search (#3869)."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
from fnmatch import fnmatch
from pathlib import Path, PurePosixPath
from typing import NamedTuple, TypedDict

from .. import constants as cs
from ..config import load_ignore_patterns
from ..sensitive_paths import (
    _git_reported_dirs,
    _laid_out_as_git_dir,
    _linked_git_dirs,
    _within,
    is_git_internal,
    is_sensitive_path,
)
from ..utils.path_utils import is_regular_file, should_skip_path
from . import regex_worker

_MAX_TEXT_FILE_BYTES = regex_worker.DEFAULT_MAX_TEXT_FILE_BYTES
_BINARY_PROBE_BYTES = regex_worker.DEFAULT_BINARY_PROBE_BYTES
_MAX_LINE_PREVIEW = 300
_DEFAULT_FIND_MAX = 200
_DEFAULT_SEARCH_MAX = 100
REGEX_SEARCH_TIMEOUT_SECONDS = 5.0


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


def _is_git_name(name: str) -> bool:
    return name.lower().rstrip(cs.WINDOWS_IGNORED_NAME_TAIL) == cs.GIT_DIR_NAME


class _GitDirCache:
    """Walk-scoped cache of Git directories so a walk does not spawn git per file."""

    def __init__(self, resolved_root: Path) -> None:
        self._root = resolved_root
        self._linked: tuple[Path, ...] = tuple(_linked_git_dirs(resolved_root))
        self._by_dir: dict[Path, tuple[Path, ...]] = {}

    def git_dirs_for(
        self, current: Path, entries: list[str], *, force_probe: bool = False
    ) -> tuple[Path, ...]:
        if current in self._by_dir:
            return self._by_dir[current]
        has_git_entry = any(_is_git_name(name) for name in entries)
        if not force_probe and not has_git_entry and current.parent in self._by_dir:
            dirs = self._by_dir[current.parent]
        else:
            reported = _git_reported_dirs(current, self._root)
            dirs = tuple(dict.fromkeys([*self._linked, *reported]))
        self._by_dir[current] = dirs
        return dirs

    def is_internal_dir(
        self, candidate: Path, active_git_dirs: tuple[Path, ...]
    ) -> bool:
        if _is_git_name(candidate.name) or _laid_out_as_git_dir(candidate):
            return True
        return any(_within(candidate, git_dir) for git_dir in active_git_dirs)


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
        raise RepoSearchError(
            f"Directory {directory!r} does not exist or is not a directory"
        )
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
    *,
    include_ignored: bool,
    git_cache: _GitDirCache,
    active_git_dirs: tuple[Path, ...],
) -> bool:
    if candidate.is_symlink() or git_cache.is_internal_dir(candidate, active_git_dirs):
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
        or _is_git_name(candidate.name)
    ):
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
    git_cache = _GitDirCache(resolved_root)
    collected: list[tuple[str, Path]] = []

    for dirpath, dirnames, filenames in os.walk(search_dir, followlinks=False):
        current = Path(dirpath)
        active_git_dirs = git_cache.git_dirs_for(
            current,
            [*dirnames, *filenames],
            force_probe=current == search_dir,
        )
        dirnames[:] = [
            name
            for name in sorted(dirnames)
            if not _skip_dir(
                current / name,
                resolved_root,
                exclude,
                unignore,
                include_ignored=include_ignored,
                git_cache=git_cache,
                active_git_dirs=active_git_dirs,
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


def _validate_regex(pattern: str, case_sensitive: bool) -> None:
    flags = 0 if case_sensitive else re.IGNORECASE
    try:
        re.compile(pattern, flags)
    except re.error as error:
        raise RepoSearchError(
            cs.REPO_SEARCH_BAD_REGEX.format(pattern=pattern, error=error)
        ) from error


def _search_literal_text(
    rel: str,
    text: str,
    needle: str,
    case_sensitive: bool,
    matches: list[TextMatch],
    max_results: int,
) -> bool:
    """Append literal substring matches from `text`; return True if truncated."""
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


def _regex_worker_command() -> list[str]:
    if getattr(sys, "frozen", False):
        return [sys.executable, cs.REGEX_SEARCH_CHILD_ARG]
    # -P keeps the working directory off the child's sys.path so an untrusted
    # checkout's json.py or codebase_rag/ cannot execute.
    return [sys.executable, "-P", "-m", regex_worker.__name__]


def _search_regex_subprocess(
    resolved_root: Path,
    pattern: str,
    rel_paths: list[str],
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
            "repo_root": str(resolved_root),
            "files": rel_paths,
            "max_bytes": _MAX_TEXT_FILE_BYTES,
            "binary_probe_bytes": _BINARY_PROBE_BYTES,
        }
    )
    try:
        proc = subprocess.run(
            _regex_worker_command(),
            input=payload,
            capture_output=True,
            text=True,
            encoding=cs.ENCODING_UTF8,
            cwd=tempfile.gettempdir(),
            timeout=REGEX_SEARCH_TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired as error:
        raise RepoSearchError(
            f"Regular expression search for {pattern!r} exceeded {REGEX_SEARCH_TIMEOUT_SECONDS:.1f}s timeout; simplify the pattern or use literal search (regex=false)"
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
        raise RepoSearchError("Search pattern must not be empty")
    if opts.max_results < 1:
        raise RepoSearchError(
            cs.REPO_SEARCH_LIMIT_INVALID.format(limit=opts.max_results)
        )
    if opts.regex:
        _validate_regex(pattern, opts.case_sensitive)
    resolved_root, search_dir = _resolve_search_dir(
        repo_root, opts.directory, allow_sensitive=opts.allow_sensitive
    )
    rel_paths = [
        rel
        for rel, _ in _walk_repo_files(
            resolved_root, search_dir, allow_sensitive=opts.allow_sensitive
        )
        if not opts.file_glob or _matches_glob(rel, opts.file_glob)
    ]
    if opts.regex:
        return _search_regex_subprocess(
            resolved_root, pattern, rel_paths, opts.case_sensitive, opts.max_results
        )
    matches: list[TextMatch] = []
    files_searched = 0
    for rel in rel_paths:
        text = regex_worker.read_confined_text(
            resolved_root,
            rel,
            max_bytes=_MAX_TEXT_FILE_BYTES,
            binary_probe_bytes=_BINARY_PROBE_BYTES,
        )
        if text is None:
            continue
        files_searched += 1
        if _search_literal_text(
            rel, text, pattern, opts.case_sensitive, matches, opts.max_results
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
