import fnmatch
import hashlib
import os
import posixpath
import re
import shutil
import stat
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from functools import lru_cache
from itertools import chain
from pathlib import Path, PurePath, PurePosixPath
from typing import NamedTuple

from pathspec import GitIgnoreSpec, PathSpec
from pathspec.patterns.gitignore.spec import GitIgnoreSpecPattern
from pathspec.util import normalize_file

from .. import constants as cs

_PROJECT_NAME_INVALID_CHARS = re.compile(r"[^A-Za-z0-9_-]+")
_PROJECT_NAME_FALLBACK_BASE = "repo"
_PROJECT_NAME_SEPARATORS = re.compile(r"\.+")


def derive_project_name(repo_path: Path) -> str:
    resolved = repo_path.resolve()
    digest = hashlib.sha256(str(resolved).encode("utf-8")).hexdigest()[
        : cs.PROJECT_NAME_DIGEST_LEN
    ]
    # Strip `-` as well as `_`: a name like `мой-repo` would otherwise start
    # with `-`, and so would every qualified name under it, which Click then
    # reads as an option wherever a command takes one (issue #2638).
    base = _PROJECT_NAME_INVALID_CHARS.sub("_", resolved.name).strip("_-")
    if not base:
        base = _PROJECT_NAME_FALLBACK_BASE
    return f"{base}{cs.PROJECT_NAME_DIGEST_MARKER}{digest}"


def nested_project_names(project_name: str, projects: Iterable[str]) -> list[str]:
    """The projects whose names extend `project_name` (`svc.v2` for `svc`).

    `svc.` prefixes every qualified name of `svc.v2` too, but the longest
    registered name a symbol sits under owns it (issue #1970).
    """
    prefix = f"{project_name}{cs.SEPARATOR_DOT}"
    return [name for name in projects if name.startswith(prefix)]


def default_project_name(repo_path: Path) -> str:
    """Default project name: directory name, or digest-suffixed when it contains `.` (#2412).

    Dots separate qualified-name components, and simply replacing `.` with `_`
    would collide `acme.web/` with `acme_web/`.
    """
    directory = repo_path.resolve().name
    if cs.SEPARATOR_DOT not in directory:
        return directory
    return derive_project_name(repo_path)


def project_name_error(name: str) -> str | None:
    """Return why `name` cannot be stored as a project name, or None if valid (#2412)."""
    if cs.SEPARATOR_DOT not in name:
        return None
    return f"Project name '{name}' contains '.', which separates the parts of a qualified name: its nodes would merge with those of a package at the same path in another project. Use a name without '.', e.g. '{separator_free_project_name(name)}'."


def separator_free_project_name(name: str) -> str:
    if cs.SEPARATOR_DOT not in name:
        return name
    return (
        _PROJECT_NAME_SEPARATORS.sub("_", name.strip(cs.SEPARATOR_DOT))
        or _PROJECT_NAME_FALLBACK_BASE
    )


def normalize_project_name(project_name: str | None, repo_path: Path) -> str:
    # Strip whitespace so CLI ownership checks and sync writes use the same spelling.
    return (project_name and project_name.strip()) or default_project_name(repo_path)


def resolve_repo_path(repo_path: str | None, target_default: str) -> Path:
    if repo_path:
        return Path(repo_path).resolve()
    if target_default and target_default != ".":
        return Path(target_default).resolve()
    return Path.cwd().resolve()


def unwritable_output_reason(path: Path) -> str | None:
    """Return why no file can be written at `path`, or None if writable (#2410).

    Uses `stat()` directly so only missing-entry errors count as absent, while
    unsearchable parents or overlong components surface as a reason (#3688).
    """
    try:
        return _unwritable_output_reason(path)
    except OSError as error:
        return cs.CLI_ERR_OUTPUT_UNUSABLE.format(
            reason=error.strerror or str(error), path=path
        )


def program_on_path(name: str) -> str | None:
    """The installed program called `name`, never one in the current directory.

    `shutil.which` looks in the current directory first on Windows, and
    everywhere for an empty or relative PATH entry. That directory is often the
    checkout being indexed, which must not choose what runs. Nor may its drive:
    `Path` counts `\\tools` on Windows, which names none, as relative.
    """
    folders = (folder for folder in os.get_exec_path() if Path(folder).is_absolute())
    candidates = (shutil.which(os.path.join(folder, name)) for folder in folders)
    return next(filter(None, candidates), None)


def _stat_if_present(path: Path) -> os.stat_result | None:
    """Stat `path`, returning None only when the entry or a parent is missing."""
    try:
        return path.stat()
    except (FileNotFoundError, NotADirectoryError):
        return None


def _unwritable_output_reason(path: Path) -> str | None:
    entry = _stat_if_present(path)
    if entry is not None:
        if stat.S_ISDIR(entry.st_mode):
            return f"Error: --output is a directory, not a file: {path}"
        if os.access(path, os.W_OK):
            return None
        return cs.CLI_ERR_OUTPUT_NOT_WRITABLE.format(target=path)
    for ancestor in path.parents:
        ancestor_stat = _stat_if_present(ancestor)
        if ancestor_stat is None:
            continue
        if not stat.S_ISDIR(ancestor_stat.st_mode):
            return f"Error: --output cannot be created, this is not a directory: {ancestor}"
        if not os.access(ancestor, os.W_OK | os.X_OK):
            return cs.CLI_ERR_OUTPUT_NOT_WRITABLE.format(target=ancestor)
        return None
    return None


@lru_cache(maxsize=4096)
def cached_relative_path(file_path: Path, repo_path: Path) -> Path:
    return file_path.relative_to(repo_path)


@lru_cache(maxsize=4096)
def cached_resolve_posix(file_path: Path) -> str:
    return file_path.resolve().as_posix()


@lru_cache(maxsize=4096)
def cached_file_identity_posix(file_path: Path) -> str:
    """Absolute POSIX identity that survives leaf symlink deletion (#1154).

    Resolves only the parent and keeps the leaf name so ingestion and deletion
    agree on the key and links pointing outside the repo stay keyed inside it.
    """
    return (file_path.parent.resolve() / file_path.name).as_posix()


def portable_posix(path: str) -> str:
    """Normalise `path` to POSIX form across OSes (treats `\\` as a separator on all hosts)."""
    return posixpath.normpath(path.replace(cs.SEPARATOR_BACKSLASH, cs.SEPARATOR_SLASH))


# Wildcards and escapes, which make a pattern's text no literal path.
_PATTERN_MAGIC = re.compile(r"[*?\[\\]")


def ordered_ignore_block(lines: Iterable[str]) -> str:
    """Pack ordered `.gitignore` exclude/`!` lines into one exclude-set entry (#2835)."""
    return cs.IGNORE_BLOCK_SEPARATOR.join(lines)


def ordered_block_lines(pattern: str) -> list[str]:
    return pattern.split(cs.IGNORE_BLOCK_SEPARATOR)


class _BlockLine(NamedTuple):
    line: str
    pattern: GitIgnoreSpecPattern


# The patterns, or a block's line numbers, by the folder every match lies in.
# A nested ignore file's rules all name its folder, so a path is checked
# against those of the folders above it, not of the whole repository.
type _ByFolder[T] = dict[str, T]


def _pattern_folder(line: str) -> str:
    """The folder every match of an ignore line lies in, up to its first
    wildcard or escape; "" where a match can lie anywhere."""
    rule = line.removeprefix(cs.GITIGNORE_NEGATION).rstrip()
    parts = rule.removeprefix(cs.SEPARATOR_SLASH).rstrip(cs.SEPARATOR_SLASH)
    folder: list[str] = []
    for part in parts.split(cs.SEPARATOR_SLASH)[:-1]:
        if not part or _PATTERN_MAGIC.search(part):
            break
        folder.append(part)
    return cs.SEPARATOR_SLASH.join(folder)


def _lines_by_folder(lines: Iterable[str]) -> _ByFolder[list[str]]:
    grouped: _ByFolder[list[str]] = {}
    for line in lines:
        grouped.setdefault(_pattern_folder(line), []).append(line)
    return grouped


def _of_folders_above[T](by_folder: _ByFolder[T], rel_path_str: str) -> list[T]:
    """What `by_folder` holds for any path and for each folder above this one."""
    found = [by_folder[""]] if "" in by_folder else []
    if len(by_folder) == len(found):
        return found
    path = normalize_file(rel_path_str)
    end = path.find(cs.SEPARATOR_SLASH)
    while end >= 0:
        if (entry := by_folder.get(path[:end])) is not None:
            found.append(entry)
        end = path.find(cs.SEPARATOR_SLASH, end + 1)
    return found


class _OrderedBlock(NamedTuple):
    """An ordered run of `.gitignore` lines, the last matching one deciding."""

    lines: tuple[_BlockLine, ...]
    line_numbers: _ByFolder[list[int]]
    # Fast-path prefilter: paths matching no exclude line skip per-level evaluation.
    excludes: _ByFolder[GitIgnoreSpec]

    def may_ignore(self, rel_path_str: str) -> bool:
        return any(
            spec.match_file(rel_path_str)
            for spec in _of_folders_above(self.excludes, rel_path_str)
        )

    def lines_for(self, rel_path_str: str) -> list[_BlockLine]:
        """The lines that can match the path or a folder above it, in order."""
        numbers = _of_folders_above(self.line_numbers, rel_path_str)
        return [self.lines[number] for number in sorted(chain.from_iterable(numbers))]


class _IgnoreMatcher(NamedTuple):
    patterns: _ByFolder[PathSpec]
    ordered_blocks: tuple[_OrderedBlock, ...]

    def match_file(self, rel_path_str: str) -> bool:
        return any(
            spec.match_file(rel_path_str)
            for spec in _of_folders_above(self.patterns, rel_path_str)
        ) or any(_git_ignores(block, rel_path_str) for block in self.ordered_blocks)


def _compiled_lines(lines: Sequence[str]) -> tuple[_BlockLine, ...]:
    return tuple(
        _BlockLine(line, pattern)
        for line, pattern in zip(
            lines, GitIgnoreSpec.from_lines(lines).patterns, strict=True
        )
    )


def _ordered_block(lines: Sequence[str]) -> _OrderedBlock:
    compiled = _compiled_lines(lines)
    line_numbers: _ByFolder[list[int]] = {}
    for number, line in enumerate(lines):
        line_numbers.setdefault(_pattern_folder(line), []).append(number)
    excludes = {
        folder: [
            compiled[number].pattern
            for number in numbers
            if not lines[number].startswith(cs.GITIGNORE_NEGATION)
        ]
        for folder, numbers in line_numbers.items()
    }
    return _OrderedBlock(
        lines=compiled,
        line_numbers=line_numbers,
        excludes={
            folder: GitIgnoreSpec(patterns)
            for folder, patterns in excludes.items()
            if patterns
        },
    )


class IgnoreFileRules(NamedTuple):
    """One ignore file's lines as written, for the folders below its own."""

    # The file's folder from the root, ending in `/`, or "" at the root.
    prefix: str
    lines: tuple[_BlockLine, ...]

    def decision(self, rel_dir: str) -> bool | None:
        """Whether the last line matching a folder ignores it, None without
        one. The folders above it are known not to be ignored."""
        path = rel_dir[len(self.prefix) :]
        name = path.rsplit(cs.SEPARATOR_SLASH, 1)[-1]
        for entry in reversed(self.lines):
            # A line without an inner slash matches a name at any depth.
            anchored = cs.SEPARATOR_SLASH in entry.line.rstrip(cs.SEPARATOR_SLASH)
            if _matches_level(entry, path if anchored else name, is_dir=True):
                return entry.pattern.include
        return None


def ignore_file_rules(prefix: str, lines: Sequence[str]) -> IgnoreFileRules:
    return IgnoreFileRules(prefix, _compiled_lines(lines))


def _git_ignores(block: _OrderedBlock, rel_path_str: str) -> bool:
    """Evaluate ordered gitignore rules level by level; an excluded parent blocks re-inclusion."""
    if not block.may_ignore(rel_path_str):
        return False
    lines = block.lines_for(rel_path_str)
    is_dir = rel_path_str.endswith(cs.SEPARATOR_SLASH)
    parts = rel_path_str.rstrip(cs.SEPARATOR_SLASH).split(cs.SEPARATOR_SLASH)
    for depth in range(1, len(parts) + 1):
        level = cs.SEPARATOR_SLASH.join(parts[:depth])
        level_is_dir = is_dir or depth < len(parts)
        ignored = False
        for entry in lines:
            if entry.pattern.include is not None and _matches_level(
                entry, level, level_is_dir
            ):
                ignored = entry.pattern.include
        if ignored:
            return True
    return False


def _matches_level(entry: _BlockLine, level: str, is_dir: bool) -> bool:
    # Match `level` itself (not descendants beneath a matched directory).
    probe = f"{level}{cs.SEPARATOR_SLASH}" if is_dir else level
    found = entry.pattern.match_file(probe)
    if found is None:
        return False
    match = found.match
    if match.re.pattern == cs.PATHSPEC_ANY_DIR_REGEX:
        return is_dir
    mark = cs.PATHSPEC_DIR_MARK_GROUP
    start = match.start(mark) if mark in match.re.groupindex else -1
    if entry.line.endswith(cs.GITIGNORE_DIRS_INSIDE_SUFFIX):
        return is_dir and 0 <= start < len(level)
    if start >= 0:
        return start == len(level)
    # `x/**` matches contents of `x`, not the directory probe `x/`.
    return not (is_dir and match.end() == len(probe))


# Compile `.cgrignore` / `--exclude` patterns with gitwildmatch semantics (#495).
@lru_cache(maxsize=64)
def compiled_ignore_spec(patterns: frozenset[str]) -> _IgnoreMatcher:
    blocks = {p for p in patterns if cs.IGNORE_BLOCK_SEPARATOR in p}
    single = sorted(patterns - blocks)
    # A `!` line undoes the ones before it, so these stay one list in order.
    ordered = any(line.startswith(cs.GITIGNORE_NEGATION) for line in single)
    return _IgnoreMatcher(
        patterns={
            folder: PathSpec.from_lines(cs.GITWILDMATCH_STYLE, lines)
            for folder, lines in (
                {"": single} if ordered else _lines_by_folder(single)
            ).items()
        },
        ordered_blocks=tuple(
            _ordered_block(ordered_block_lines(b)) for b in sorted(blocks)
        ),
    )


def ignore_line_error(line: str) -> ValueError | re.error | None:
    """Validate one ignore line under both plain gitwildmatch and ordered GitIgnoreSpec (#3723)."""
    try:
        PathSpec.from_lines(cs.GITWILDMATCH_STYLE, [line])
        GitIgnoreSpec.from_lines([line])
    except (ValueError, re.error) as error:
        return error
    return None


def matches_ignore_patterns(rel_path_str: str, patterns: frozenset[str]) -> bool:
    return compiled_ignore_spec(patterns).match_file(rel_path_str)


def exclusions_matching(
    match_path: str, exclude_paths: frozenset[str]
) -> frozenset[str]:
    """Exclude lines matching `match_path` (directories end in `/`), expanding ordered blocks."""
    return frozenset(
        line
        for pattern in exclude_paths
        if matches_ignore_patterns(match_path, frozenset({pattern}))
        for line in ordered_block_lines(pattern)
        if not line.startswith(cs.GITIGNORE_NEGATION)
        and matches_ignore_patterns(match_path, frozenset({line}))
    )


_GLOB_MAGIC = re.compile(r"[*?\[]")


def unignore_names_this_file(rel_path_str: str, patterns: frozenset[str]) -> bool:
    """Whether a non-glob unignore pattern explicitly names `rel_path_str` or its filename (#1637).

    Keeps directory-level `!dir/` or `!dir/**` patterns from rescuing ignored bundles inside `dir`.
    """
    filename = rel_path_str.rsplit(cs.SEPARATOR_SLASH, 1)[-1]
    for pattern in patterns:
        candidate = pattern.strip().rstrip(cs.SEPARATOR_SLASH)
        if not candidate or _GLOB_MAGIC.search(candidate):
            continue
        if candidate.lstrip(cs.SEPARATOR_SLASH) in (rel_path_str, filename):
            return True
    return False


def unignore_could_match_within(pattern: str, rel_dir: str) -> bool:
    # Keep a pruned-by-default directory when an unignore pattern could match inside it.
    if "/" not in pattern.rstrip("/"):
        return True
    head, *glob_rest = _GLOB_MAGIC.split(pattern, 1)
    if glob_rest:
        head = head.rsplit("/", 1)[0]
    head = head.strip("/")
    return (
        not head
        or head == rel_dir
        or head.startswith(f"{rel_dir}/")
        or rel_dir.startswith(f"{head}/")
    )


def should_keep_dir(
    dirname: str,
    dir_prefix: str,
    exclude_paths: frozenset[str] | None = None,
    unignore_paths: frozenset[str] | None = None,
) -> bool:
    """Single directory-pruning predicate shared by every whole-repo walk (#1088)."""
    rel_dir = f"{dir_prefix}{dirname}"
    # Explicit excludes always win over unignore.
    if exclude_paths and matches_ignore_patterns(f"{rel_dir}/", exclude_paths):
        return False
    if dirname in cs.VCS_METADATA_DIRS:
        return unignore_names_vcs_dir(rel_dir, unignore_paths)
    if dirname not in cs.IGNORE_PATTERNS:
        return True
    # Cargo's `src/bin/` holds first-party binaries, not build output; mirrors has_ignored_dir_part.
    if (
        dirname == cs.DIR_BIN
        and dir_prefix.rstrip(cs.SEPARATOR_SLASH).rsplit(cs.SEPARATOR_SLASH, 1)[-1]
        == cs.DIR_SRC
    ):
        return True
    return bool(
        unignore_paths
        and any(unignore_could_match_within(u, rel_dir) for u in unignore_paths)
    )


def is_symlink_entry(path: str | os.PathLike[str]) -> bool:
    """Whether `path` is a symlink; walks never follow symlinks, dangling or live (#2451)."""
    return os.path.islink(path)


def is_junction_left_out(path: str | os.PathLike[str], repo_path: Path) -> bool:
    """Whether a Windows junction points outside `repo_path` or cycles to an ancestor (#3740).

    Always False off Windows; unreadable junction targets fail closed (left out).
    """
    if not os.path.isjunction(path):
        return False
    try:
        target = os.readlink(path)
        folder = Path(os.path.dirname(path))
        resolved = Path(folder, without_verbatim_prefix(target)).resolve()
        way_down = [entered.resolve() for entered in _way_down(folder, repo_path)]
        return junction_left_out(resolved, way_down, repo_path.resolve())
    except (OSError, RuntimeError, ValueError):
        return True


def junction_left_out(
    target: PurePath, way_down: Iterable[PurePath], root: PurePath
) -> bool:
    """Whether junction `target` escapes `root` or equals any ancestor in `way_down`."""
    spelled = _comparable(target)
    return not spelled.is_relative_to(_comparable(root)) or any(
        spelled == _comparable(entered) for entered in way_down
    )


def _comparable(path: PurePath) -> PurePath:
    return type(path)(without_verbatim_prefix(str(path)))


def _way_down(folder: Path, repo_path: Path) -> list[Path]:
    """Folders entered from `repo_path` down to `folder` inclusive."""
    try:
        parts = folder.relative_to(repo_path).parts
    except ValueError:
        return [folder]
    way_down = [repo_path]
    for part in parts:
        way_down.append(way_down[-1] / part)
    return way_down


def without_verbatim_prefix(path: str) -> str:
    """Strip `\\\\?\\` before a drive letter or UNC share so `Path.resolve()` paths compare."""
    if path.startswith(cs.WINDOWS_VERBATIM_UNC_PREFIX):
        return "\\\\" + path[len(cs.WINDOWS_VERBATIM_UNC_PREFIX) :]
    rest = path[len(cs.WINDOWS_VERBATIM_PREFIX) :]
    if path.startswith(cs.WINDOWS_VERBATIM_PREFIX) and rest[1:2] == ":":
        return rest
    return path


def walk_tree(
    top: str | os.PathLike[str],
) -> Iterator[tuple[str, list[str], list[str]]]:
    """`os.walk(top)` pruning escaping/cyclic Windows junctions (`is_junction_left_out`, #3740)."""
    root = Path(top)
    for dirpath, dirnames, filenames in os.walk(top):
        dirnames[:] = [
            name
            for name in dirnames
            if not is_junction_left_out(os.path.join(dirpath, name), root)
        ]
        yield dirpath, dirnames, filenames


def rglob_files(top: Path, pattern: str) -> Iterator[Path]:
    """Non-directory matches for `pattern` under `top`, via `walk_tree` to avoid junction loops."""
    for dirpath, _dirnames, filenames in walk_tree(top):
        for name in fnmatch.filter(filenames, pattern):
            yield Path(dirpath, name)


def is_special_file_entry(path: str | os.PathLike[str]) -> bool:
    """Whether `path` is a FIFO, socket, or device (via `lstat`, never opening; #3721)."""
    try:
        mode = os.lstat(path).st_mode
    except OSError:
        return False
    return not (stat.S_ISREG(mode) or stat.S_ISDIR(mode) or stat.S_ISLNK(mode))


def is_regular_file(path: str | os.PathLike[str]) -> bool:
    """Whether `path` resolves to a regular file (excludes FIFOs/devices that block on open; #3721)."""
    return os.path.isfile(path)


def is_enterable_dir(path: str | os.PathLike[str]) -> bool:
    """Whether `os.walk` can list and traverse `path` (readable and searchable; #3748, #3750)."""
    return os.path.isdir(path) and os.access(path, os.R_OK | os.X_OK)


def is_utf8_name(name: str) -> bool:
    """Whether `name` encodes as valid UTF-8 (rejects PEP 383 lone surrogates; #3722)."""
    try:
        name.encode(cs.ENCODING_UTF8)
    except UnicodeEncodeError:
        return False
    return True


def readable_name(name: str) -> str:
    """A path `is_utf8_name` rejects, spelled for a log: each bad byte as `\\xff`."""
    return os.fsencode(name).decode(cs.ENCODING_UTF8, cs.DECODE_ERRORS_BACKSLASHREPLACE)


def is_ignored_filename(name: str) -> bool:
    """Whether `name` ends with a generated-artefact suffix (tests full name for `.min.js`/`~`; #1636)."""
    return name.endswith(cs.IGNORE_FILENAME_ENDINGS)


def is_unconditionally_ignored_filename(name: str) -> bool:
    """Whether `name` is compiled output or an editor dropping that unignore never rescues (#1637)."""
    return name.endswith(cs.UNCONDITIONAL_IGNORE_FILENAME_ENDINGS)


def should_skip_path(
    path: Path,
    repo_path: Path,
    exclude_paths: frozenset[str] | None = None,
    unignore_paths: frozenset[str] | None = None,
    is_file: bool | None = None,
) -> bool:
    _is_file = path.is_file() if is_file is None else is_file
    # Unconditional ignores precede exclude/unignore; rescuable endings run before general unignore.
    if _is_file and is_unconditionally_ignored_filename(path.name):
        return True
    # Resolve before lexical containment so symlinks cannot escape `repo_path` (GHSA-85gg-2gfq-q95m).
    try:
        path.resolve().relative_to(repo_path.resolve())
    except ValueError:
        return True
    rel_path = cached_relative_path(path, repo_path)
    rel_path_str = rel_path.as_posix()
    match_path = rel_path_str if _is_file else f"{rel_path_str}/"
    if exclude_paths and matches_ignore_patterns(match_path, exclude_paths):
        return True
    dir_parts = rel_path.parent.parts if _is_file else rel_path.parts
    if (
        verdict := _vcs_metadata_verdict(
            dir_parts, rel_path_str, _is_file, unignore_paths
        )
    ) is not None:
        return verdict
    # Rescuable ignored filenames require an explicit file-naming `!` pattern, not a dir `!` (#1637).
    if _is_file and is_ignored_filename(path.name):
        return not (
            unignore_paths and unignore_names_this_file(rel_path_str, unignore_paths)
        )
    if _unignore_rescues(match_path, rel_path_str, _is_file, unignore_paths):
        return False
    return has_ignored_dir_part(dir_parts)


def _vcs_metadata_verdict(
    dir_parts: tuple[str, ...],
    rel_path_str: str,
    is_file: bool,
    unignore_paths: frozenset[str] | None,
) -> bool | None:
    if has_unrescued_vcs_part(dir_parts, unignore_paths):
        return True
    # Keep explicitly unignored VCS metadata directories so rescued files retain Folder ancestry (#3644).
    if (
        not is_file
        and not cs.VCS_METADATA_DIRS.isdisjoint(dir_parts)
        and unignore_names_vcs_dir(rel_path_str, unignore_paths)
    ):
        return False
    return None


def _unignore_rescues(
    match_path: str,
    rel_path_str: str,
    is_file: bool,
    unignore_paths: frozenset[str] | None,
) -> bool:
    if not unignore_paths:
        return False
    if matches_ignore_patterns(match_path, unignore_paths):
        return True
    # Descend into built-in-ignored dirs that an unignore can match beneath (mirrors should_keep_dir).
    return not is_file and any(
        unignore_could_match_within(u, rel_path_str) for u in unignore_paths
    )


def unignore_names_vcs_dir(rel_dir: str, unignore_paths: frozenset[str] | None) -> bool:
    """Whether an unignore explicitly names a path through this VCS metadata dir (#3642).

    Prevents broad patterns like `!*.[Cc]ache/` or `!**/build/` from walking into `.git/`.
    """
    if not unignore_paths:
        return False
    dir_parts = tuple(rel_dir.split(cs.SEPARATOR_SLASH))
    for pattern in unignore_paths:
        bare = pattern.strip(cs.SEPARATOR_SLASH)
        if cs.SEPARATOR_SLASH not in bare:
            # `!.git/` matches at any depth; `!/.git/` matches only at repo root.
            anchored = pattern.startswith(cs.SEPARATOR_SLASH)
            if bare == dir_parts[-1] and (not anchored or len(dir_parts) == 1):
                return True
            continue
        if _pattern_reaches_dir(tuple(bare.split(cs.SEPARATOR_SLASH)), dir_parts):
            return True
    return False


def _pattern_reaches_dir(
    pattern_parts: tuple[str, ...], dir_parts: tuple[str, ...]
) -> bool:
    # NFA simulation over `(pattern, dir)` positions so repeated `**` segments stay linear;
    # a trailing VCS metadata dir must match literally, never via wildcards or `**`.
    last = len(dir_parts) - 1
    positions = _past_empty_double_stars({0}, pattern_parts)
    for index, part in enumerate(dir_parts):
        literal = index == last and part in cs.VCS_METADATA_DIRS
        positions = _past_empty_double_stars(
            _positions_after(positions, pattern_parts, part, literal), pattern_parts
        )
        if not positions:
            return False
    return True


def _positions_after(
    positions: set[int], pattern_parts: tuple[str, ...], part: str, literal: bool
) -> set[int]:
    advanced: set[int] = set()
    for position in positions:
        if position == len(pattern_parts):
            continue
        segment = pattern_parts[position]
        if segment == cs.GLOB_DOUBLE_STAR:
            if not literal:
                advanced.add(position)
        elif segment == part if literal else fnmatch.fnmatchcase(part, segment):
            advanced.add(position + 1)
    return advanced


def _past_empty_double_stars(
    positions: set[int], pattern_parts: tuple[str, ...]
) -> set[int]:
    # A `**` may consume zero segments.
    reachable = set(positions)
    pending = list(positions)
    while pending:
        position = pending.pop()
        if (
            position < len(pattern_parts)
            and pattern_parts[position] == cs.GLOB_DOUBLE_STAR
            and position + 1 not in reachable
        ):
            reachable.add(position + 1)
            pending.append(position + 1)
    return reachable


def has_unrescued_vcs_part(
    dir_parts: tuple[str, ...], unignore_paths: frozenset[str] | None
) -> bool:
    # Mirrors `should_keep_dir` so file predicates and walks agree on VCS dirs (#3642).
    for index, part in enumerate(dir_parts):
        if part in cs.VCS_METADATA_DIRS and not unignore_names_vcs_dir(
            cs.SEPARATOR_SLASH.join(dir_parts[: index + 1]), unignore_paths
        ):
            return True
    return False


def has_ignored_dir_part(dir_parts: tuple[str, ...]) -> bool:
    # `bin` is ignored as build output except directly under `src/` (Cargo's `src/bin/`).
    for index, part in enumerate(dir_parts):
        if part not in cs.IGNORE_PATTERNS:
            continue
        if part == cs.DIR_BIN and index > 0 and dir_parts[index - 1] == cs.DIR_SRC:
            continue
        return True
    return False


def should_skip_rel_file(
    rel_path_str: str,
    dir_parts: tuple[str, ...],
    exclude_paths: frozenset[str] | None = None,
    unignore_paths: frozenset[str] | None = None,
) -> bool:
    # Precedence matches `should_skip_path`; full filename check catches compound endings like `.min.js` (#1636, #1637).
    filename = rel_path_str.rsplit(cs.SEPARATOR_SLASH, 1)[-1]
    if is_unconditionally_ignored_filename(filename):
        return True
    if exclude_paths and matches_ignore_patterns(rel_path_str, exclude_paths):
        return True
    if has_unrescued_vcs_part(dir_parts, unignore_paths):
        return True
    if is_ignored_filename(filename):
        return not (
            unignore_paths and unignore_names_this_file(rel_path_str, unignore_paths)
        )
    if unignore_paths and matches_ignore_patterns(rel_path_str, unignore_paths):
        return False
    return has_ignored_dir_part(dir_parts)


# Longest first so `.d.ts` matches before `.ts` (#1720).
_MODULE_EXTS_LONGEST_FIRST: tuple[str, ...] = tuple(
    sorted(cs.JS_TS_MODULE_EXTENSIONS, key=str.__len__, reverse=True)
)


def module_stem(filename: str) -> str:
    """Filename without its module extension, handling compound JS/TS endings like `.d.ts` (#1720)."""
    for ext in _MODULE_EXTS_LONGEST_FIRST:
        if filename.endswith(ext) and len(filename) > len(ext):
            return filename[: -len(ext)]
    return Path(filename).stem


def module_extension(filename: str) -> str:
    """The extension `module_stem` removes, dot included (`.py`, `.d.ts`)."""
    return filename[len(module_stem(filename)) :]


_DECLARATION_EXTS: tuple[str, ...] = tuple(
    ext
    for ext in _MODULE_EXTS_LONGEST_FIRST
    if ext.startswith(cs.DECLARATION_EXT_PREFIX)
)
_IMPLEMENTATION_EXTS: tuple[str, ...] = tuple(
    ext for ext in _MODULE_EXTS_LONGEST_FIRST if ext not in _DECLARATION_EXTS
)


def declaration_extension(filename: str) -> str | None:
    """The type-only JS/TS declaration extension on `filename` (e.g. `.d.ts`), or None."""
    for ext in _DECLARATION_EXTS:
        if filename.endswith(ext) and len(filename) > len(ext):
            return ext
    return None


def _indexed_implementation(
    path: Path,
    candidates: Iterable[Path],
    repo_path: Path,
    exclude_paths: frozenset[str] | None,
    unignore_paths: frozenset[str] | None,
) -> Path | None:
    """The first candidate that exists as an unlinked, non-skipped file.

    Checks disk + `should_skip_path` (not the parse registry) so tie-breaking
    is independent of walk order and never yields to excluded or symlinked files (#1720, #2451).
    """
    indexed = (
        candidate
        for candidate in candidates
        if candidate.is_file()
        and not is_symlink_entry(candidate)
        and not (candidate.parent != path.parent and is_symlink_entry(candidate.parent))
        and not should_skip_path(
            candidate,
            repo_path,
            exclude_paths=exclude_paths,
            unignore_paths=unignore_paths,
            is_file=True,
        )
    )
    return next(indexed, None)


def has_implementation_sibling(
    path: Path,
    repo_path: Path,
    exclude_paths: frozenset[str] | None = None,
    unignore_paths: frozenset[str] | None = None,
) -> bool:
    """Whether a same-stem non-declaration JS/TS module exists and will be indexed (#1720)."""
    stem = module_stem(path.name)
    found = _indexed_implementation(
        path,
        (path.parent / f"{stem}{ext}" for ext in _IMPLEMENTATION_EXTS),
        repo_path,
        exclude_paths,
        unignore_paths,
    )
    return found is not None


def python_stub_has_implementation(
    path: Path,
    repo_path: Path,
    exclude_paths: frozenset[str] | None = None,
    unignore_paths: frozenset[str] | None = None,
) -> bool:
    """Whether `path` is a `.pyi` stub whose `.py` or package `__init__.py` will be indexed (#2445)."""
    return (
        python_stub_implementation(path, repo_path, exclude_paths, unignore_paths)
        is not None
    )


def python_stub_implementation(
    path: Path,
    repo_path: Path,
    exclude_paths: frozenset[str] | None = None,
    unignore_paths: frozenset[str] | None = None,
) -> Path | None:
    """The file that will be indexed in place of the `.pyi` stub `path`, if any (#2445)."""
    return _indexed_implementation(
        path,
        python_stub_implementations(path),
        repo_path,
        exclude_paths,
        unignore_paths,
    )


def declaration_implementations[P: PurePath](path: P) -> list[P]:
    """Candidate implementation paths for a `.pyi` stub or JS/TS declaration file, else `[]`."""
    if declaration_extension(path.name) is None:
        return python_stub_implementations(path)
    stem = module_stem(path.name)
    return [path.with_name(f"{stem}{ext}") for ext in _IMPLEMENTATION_EXTS]


def python_stub_implementations[P: PurePath](path: P) -> list[P]:
    """Candidate implementation paths for `x.pyi` (`x.py`, `x/__init__.py`) or `__init__.pyi`."""
    if path.suffix != cs.EXT_PYI:
        return []
    if path.name == cs.INIT_PYI:
        return [path.with_name(cs.INIT_PY)]
    return [path.with_suffix(cs.EXT_PY), path.with_suffix("") / cs.INIT_PY]


def base_module_qn(rel_path: Path, project_name: str) -> str:
    """Module qualified name before collision disambiguation, shared by indexers (#1025).

    `__init__.py`, `__init__.pyi`, and `mod.rs` name their package and drop their filename.
    A script without an extension (`tool`) is `tool.script`: no import can load
    it, so `tool` belongs to `tool.py`, whether or not one exists yet.
    """
    if rel_path.name in (*cs.PY_PACKAGE_INIT_FILES, cs.MOD_RS):
        parts = rel_path.parent.parts
    elif not rel_path.suffix:
        parts = (*rel_path.parts, cs.SCRIPT_MODULE_SEGMENT)
    elif rel_path.suffix in cs.COMPONENT_EXTENSIONS:
        # An explicit `./Card.vue` import must never bind a sibling `Card.ts`.
        parts = rel_path.parts
    else:
        parts = (*rel_path.parent.parts, module_stem(rel_path.name))
    return cs.SEPARATOR_DOT.join([project_name, *parts])


def _walk_dir_keys(
    dirpath: str, repo_prefix_len: int
) -> tuple[tuple[str, ...], str, str]:
    """Derive a walked directory's `(dir_parts, cache_key, dir_prefix)`."""
    if len(dirpath) < repo_prefix_len:
        return (), cs.ROOT_DIR_KEY, ""
    rel_dir = dirpath[repo_prefix_len:].replace(os.sep, "/")
    dir_parts = tuple(rel_dir.split("/")) if rel_dir else ()
    return (
        dir_parts,
        rel_dir or cs.ROOT_DIR_KEY,
        f"{rel_dir}/" if rel_dir else "",
    )


def _report_skip(
    skip: bool, rel_path_str: str, callback: Callable[[str], None] | None
) -> bool:
    if skip and callback is not None:
        callback(rel_path_str)
    return skip


def _is_dir_link(dirpath: str, name: str, repo_path: Path) -> bool:
    path = os.path.join(dirpath, name)
    return is_symlink_entry(path) or is_junction_left_out(path, repo_path)


def walk_position(rel_path: str) -> tuple[tuple[str, ...], str]:
    """Sort key matching `walk_eligible_files` order: a directory's files, then its subdirs."""
    path = PurePosixPath(rel_path)
    return path.parent.parts, path.name


def _keep_walk_dir(
    dirpath: str,
    name: str,
    dir_prefix: str,
    repo_path: Path,
    exclude_paths: frozenset[str] | None,
    unignore_paths: frozenset[str] | None,
    on_symlink: Callable[[str], None] | None,
    on_undecodable: Callable[[str], None] | None,
) -> bool:
    rel_dir = f"{dir_prefix}{name}"
    return (
        should_keep_dir(name, dir_prefix, exclude_paths, unignore_paths)
        and not _report_skip(
            _is_dir_link(dirpath, name, repo_path), rel_dir, on_symlink
        )
        and not _report_skip(not is_utf8_name(name), rel_dir, on_undecodable)
    )


def walk_eligible_files(
    repo_path: Path,
    exclude_paths: frozenset[str] | None = None,
    unignore_paths: frozenset[str] | None = None,
    on_dir: Callable[[str, str], None] | None = None,
    on_symlink: Callable[[str], None] | None = None,
    on_special: Callable[[str], None] | None = None,
    on_undecodable: Callable[[str], None] | None = None,
) -> Iterator[tuple[str, str, str]]:
    """Yield `(dirpath, filename, rel_path)` for every indexable regular file in canonical order (#1025, #1099).

    Skips symlinks/escaping junctions (`on_symlink`), non-UTF-8 names (`on_undecodable`),
    and pipes/sockets/devices (`on_special`); notifies `on_dir(dir_key, dirpath)` per visited dir.
    """
    repo_str = str(repo_path)
    # Don't add a separator when `repo_str` already ends with one (e.g. "/").
    repo_prefix_len = len(repo_str) + (0 if repo_str.endswith(os.sep) else 1)
    state_filenames = cs.CGR_STATE_FILENAMES
    for dirpath, dirnames, filenames in os.walk(repo_str):
        dir_parts, dir_key, dir_prefix = _walk_dir_keys(dirpath, repo_prefix_len)
        if on_dir is not None:
            on_dir(dir_key, dirpath)
        dirnames[:] = sorted(
            d
            for d in dirnames
            if _keep_walk_dir(
                dirpath,
                d,
                dir_prefix,
                repo_path,
                exclude_paths,
                unignore_paths,
                on_symlink,
                on_undecodable,
            )
        )
        for fname in sorted(filenames):
            if fname in state_filenames:
                continue
            rel_path_str = f"{dir_prefix}{fname}"
            entry = os.path.join(dirpath, fname)
            if (
                should_skip_rel_file(
                    rel_path_str,
                    dir_parts,
                    exclude_paths=exclude_paths,
                    unignore_paths=unignore_paths,
                )
                or _report_skip(is_symlink_entry(entry), rel_path_str, on_symlink)
                or _report_skip(not is_utf8_name(fname), rel_path_str, on_undecodable)
                or _report_skip(is_special_file_entry(entry), rel_path_str, on_special)
            ):
                continue
            yield dirpath, fname, rel_path_str


def rescued_files(
    repo_path: Path,
    exclude_paths: frozenset[str] | None = None,
    unignore_paths: frozenset[str] | None = None,
) -> frozenset[str]:
    """Indexed files sitting under a default-excluded directory name (for compiler frontends)."""
    return frozenset(
        rel_path_str
        for _dirpath, _fname, rel_path_str in walk_eligible_files(
            repo_path, exclude_paths, unignore_paths
        )
        if any(
            part in cs.IGNORE_PATTERNS
            for part in rel_path_str.split(cs.SEPARATOR_SLASH)[:-1]
        )
    )


def frontend_ignored_dirs(rescued: frozenset[str]) -> frozenset[str]:
    """Default-excluded directory names safe for name-filtering frontends (gotypes/Roslyn) to skip."""
    return cs.IGNORE_PATTERNS - {
        part for rel in rescued for part in rel.split(cs.SEPARATOR_SLASH)[:-1]
    }


def is_walked_dir(
    dir_parts: tuple[str, ...],
    exclude_paths: frozenset[str] | None = None,
    unignore_paths: frozenset[str] | None = None,
) -> bool:
    """Whether `walk_eligible_files` descends through every level of `dir_parts`."""
    prefix = ""
    for part in dir_parts:
        if not is_utf8_name(part) or not should_keep_dir(
            part, prefix, exclude_paths, unignore_paths
        ):
            return False
        prefix = f"{prefix}{part}{cs.SEPARATOR_SLASH}"
    return True


def is_eligible_rel_file(
    rel_path_str: str,
    exclude_paths: frozenset[str] | None = None,
    unignore_paths: frozenset[str] | None = None,
) -> bool:
    """Single-path equivalent of `walk_eligible_files` (used by the real-time watcher)."""
    *dirs, filename = rel_path_str.split(cs.SEPARATOR_SLASH)
    if filename in cs.CGR_STATE_FILENAMES or not is_utf8_name(filename):
        return False
    dir_parts = tuple(dirs)
    if not is_walked_dir(dir_parts, exclude_paths, unignore_paths):
        return False
    return not should_skip_rel_file(
        rel_path_str,
        dir_parts,
        exclude_paths=exclude_paths,
        unignore_paths=unignore_paths,
    )


def project_roots_from_rows(
    rows: Iterable[Mapping[str, object]],
) -> dict[str, str | None]:
    """Build {project_name: root_path} from CYPHER_LIST_PROJECTS rows."""
    roots: dict[str, str | None] = {}
    for row in rows:
        name = row.get("name")
        if not isinstance(name, str):
            continue
        root = row.get("root_path")
        roots[name] = root if isinstance(root, str) else None
    return roots


def root_proven_missing(root_path: str) -> bool:
    """Whether `root_path` is provably absent or non-directory (not merely unreadable; #2479).

    Only `FileNotFoundError`, `NotADirectoryError`, or a non-dir stat prove
    absence; other `OSError`s (e.g. `EACCES`, `EIO`) treat the project as live.
    """
    try:
        st = os.stat(root_path)
    except (FileNotFoundError, NotADirectoryError):
        return True
    except OSError:
        return False
    return not stat.S_ISDIR(st.st_mode)


def _project_stem(project: str) -> str:
    # `user-service__2adc9027` deploys as host `user-service` (compose and
    # cluster DNS use the service name); underscores and dashes are
    # interchangeable across compose file and directory conventions. Only
    # the LAST separator is the hash suffix; a base name may contain `__`.
    base = project.rsplit(cs.PROJECT_NAME_DIGEST_MARKER, 1)[0]
    return base.lower().replace("_", "-")


def _owning_project(qualified_name: str, roots: dict[str, str | None]) -> str | None:
    owner = None
    for name in roots:
        if (qualified_name == name or qualified_name.startswith(name + ".")) and (
            owner is None or len(name) > len(owner)
        ):
            owner = name
    return owner


def project_root_for_qualified_name(
    qualified_name: str, roots: dict[str, str | None]
) -> Path | None:
    owner = _owning_project(qualified_name, roots)
    root = roots[owner] if owner is not None else None
    return Path(root).resolve() if root is not None else None


def projects_sharing_root(project_name: str, roots: dict[str, str | None]) -> list[str]:
    """Other projects indexed from the same directory as `project_name` (#2665)."""
    root = roots.get(project_name)
    if root is None:
        return []
    resolved = Path(root).resolve()
    return [
        name
        for name, other in roots.items()
        if name != project_name
        and other is not None
        and Path(other).resolve() == resolved
    ]


def absolute_path_within_project_root(
    qualified_name: str, absolute_path: str, roots: dict[str, str | None]
) -> bool:
    """Check `absolute_path` resolves inside its owning project's root; legacy rootless projects stay readable (#425)."""
    root = project_root_for_qualified_name(qualified_name, roots)
    if root is None:
        return True
    return Path(absolute_path).resolve().is_relative_to(root)


class SourceMiss(StrEnum):
    """Why a node's source file could not be located."""

    STALE_ROOT = "stale_root"
    OUTSIDE_ROOT = "outside_root"
    MISSING = "missing"


@dataclass(frozen=True)
class SourceLocation:
    """Resolved source path or miss reason, carrying owning `project` and `root` when known."""

    path: Path | None
    miss: SourceMiss | None = None
    project: str | None = None
    root: Path | None = None


def locate_node_source(
    qualified_name: str,
    absolute_path: str | None,
    relative_path: str | Path,
    roots: dict[str, str | None],
    unowned_root: Path | None,
) -> SourceLocation:
    """Resolve a node's source file: authoritative in-root absolute path, else relative under owning/unowned root (#2123, #1881)."""
    project = _owning_project(qualified_name, roots)
    recorded = roots.get(project) if project is not None else None
    owner_root = Path(recorded).resolve() if recorded is not None else None
    if (
        absolute_path
        and absolute_path_within_project_root(qualified_name, absolute_path, roots)
        and Path(absolute_path).is_file()
    ):
        return SourceLocation(Path(absolute_path), project=project, root=owner_root)
    if recorded is not None and owner_root is not None and not owner_root.is_dir():
        # Report the recorded path rather than a resolved path that may be rewritten on vanish.
        return SourceLocation(None, SourceMiss.STALE_ROOT, project, Path(recorded))
    base = owner_root or unowned_root
    if base is None:
        candidate = (
            Path(relative_path) if isinstance(relative_path, str) else relative_path
        )
    else:
        candidate = (base / relative_path).resolve()
    if base is not None and not candidate.is_relative_to(base):
        return SourceLocation(None, SourceMiss.OUTSIDE_ROOT, project, owner_root)
    if not candidate.is_file():
        return SourceLocation(None, SourceMiss.MISSING, project, owner_root)
    return SourceLocation(candidate, project=project, root=owner_root)
