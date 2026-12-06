"""Deterministic, ignore-aware repository file discovery and text search (#3869)."""

from __future__ import annotations

import os
import re
from fnmatch import fnmatch
from pathlib import Path, PurePosixPath
from typing import NamedTuple, TypedDict

from .. import constants as cs
from ..config import load_ignore_patterns
from ..sensitive_paths import is_git_internal, is_sensitive_path
from ..utils.path_utils import should_skip_path

_MAX_TEXT_FILE_BYTES = 2 * 1024 * 1024
_BINARY_PROBE_BYTES = 8192
_MAX_LINE_PREVIEW = 300
_DEFAULT_FIND_MAX = 200
_DEFAULT_SEARCH_MAX = 100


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
    if candidate.is_symlink() or candidate.name in cs.CGR_STATE_FILENAMES:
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
    try:
        if path.stat().st_size > _MAX_TEXT_FILE_BYTES:
            return True
        with path.open("rb") as fh:
            chunk = fh.read(_BINARY_PROBE_BYTES)
        return b"\x00" in chunk
    except OSError:
        return True


def _compile_matcher(
    pattern: str, regex: bool, case_sensitive: bool
) -> re.Pattern[str]:
    flags = 0 if case_sensitive else re.IGNORECASE
    source = pattern if regex else re.escape(pattern)
    try:
        return re.compile(source, flags)
    except re.error as error:
        raise RepoSearchError(
            cs.REPO_SEARCH_BAD_REGEX.format(pattern=pattern, error=error)
        ) from error


def _scan_file_matches(
    rel: str,
    path: Path,
    compiled: re.Pattern[str],
    matches: list[TextMatch],
    max_results: int,
) -> bool:
    """Append matches from `path`; return True when `max_results` was exceeded."""
    try:
        text = path.read_text(encoding=cs.ENCODING_UTF8, errors="replace")
    except OSError:
        return False
    for lineno, line in enumerate(text.splitlines(), start=1):
        found = compiled.search(line)
        if found is None:
            continue
        if len(matches) >= max_results:
            return True
        preview = (
            line[:_MAX_LINE_PREVIEW] + "..." if len(line) > _MAX_LINE_PREVIEW else line
        )
        matches.append(
            TextMatch(path=rel, line=lineno, col=found.start(), text=preview)
        )
    return False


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
    compiled = _compile_matcher(pattern, opts.regex, opts.case_sensitive)
    resolved_root, search_dir = _resolve_search_dir(
        repo_root, opts.directory, allow_sensitive=opts.allow_sensitive
    )
    files = _walk_repo_files(
        resolved_root, search_dir, allow_sensitive=opts.allow_sensitive
    )

    matches: list[TextMatch] = []
    files_searched = 0
    for rel, path in files:
        if opts.file_glob and not _matches_glob(rel, opts.file_glob):
            continue
        if _is_binary_or_large(path):
            continue
        files_searched += 1
        if _scan_file_matches(rel, path, compiled, matches, opts.max_results):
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
