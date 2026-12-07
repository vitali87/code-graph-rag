"""Source Map v3 support for remapping transpiled-JS trace frames to sources.

V8 CPU profiles reference the JavaScript that actually executed, so a TypeScript
project built to ``dist/`` produces frames pointing at ``dist/*.js`` rather than
the ``src/*.ts`` the graph indexes. When the build emits source maps (``tsc
--sourceMap``, bundlers by default), each generated ``(line, column)`` can be
mapped back to an original ``(source, line, column)``; this module parses the
``mappings`` VLQ payload and resolves a generated position to its source file
and line so the frame lands on the TypeScript node.

Only the subset needed to relocate a frame is implemented: the ``mappings``
grammar (semicolon-separated generated lines, comma-separated Base64-VLQ
segments) and nearest-preceding-segment lookup. ``names`` are irrelevant to
position resolution and ignored.
"""

from __future__ import annotations

import bisect
import json
import os
import stat
from dataclasses import dataclass
from enum import StrEnum
from os.path import normcase
from pathlib import Path, PureWindowsPath
from typing import TYPE_CHECKING, cast
from urllib.parse import unquote, urlsplit

from .. import constants as cs

if TYPE_CHECKING:
    from collections.abc import Iterable


class SourceMapOutcome(StrEnum):
    """The result of trying to relocate a generated frame to its source."""

    RESOLVED = "resolved"  # a source map covered the position
    NO_MAP = "no_map"  # no source map referenced or found beside the file
    UNCOVERED = "uncovered"  # a map loaded but no segment covers the position
    MALFORMED = "malformed"  # a map file was found but could not be parsed


_B64_ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
_B64_INDEX = {char: index for index, char in enumerate(_B64_ALPHABET)}
_VLQ_CONTINUATION = 0x20
_VLQ_VALUE_MASK = 0x1F
_VLQ_SHIFT = 5

# A source-mapping segment: the generated column and the original source file
# index, line, and column it maps to. Segments carrying only a generated column
# (no source) are unmapped and dropped.
_Segment = tuple[int, int, int, int]

_SOURCE_MAP_URL_MARKER = "//# sourceMappingURL="
_INLINE_MAP_PREFIX = "data:application/json"

# The shape of a decoded JSON object; source maps are plain JSON documents.
_JsonObject = dict[str, object]


def _decode_vlq(segment: str) -> list[int]:
    """Decode a Base64-VLQ segment into its signed integer fields."""
    values: list[int] = []
    accumulator = 0
    shift = 0
    for char in segment:
        digit = _B64_INDEX.get(char)
        if digit is None:
            raise ValueError(segment)
        accumulator += (digit & _VLQ_VALUE_MASK) << shift
        if digit & _VLQ_CONTINUATION:
            shift += _VLQ_SHIFT
            continue
        # The least significant bit of the assembled value is the sign.
        magnitude = accumulator >> 1
        values.append(-magnitude if accumulator & 1 else magnitude)
        accumulator = 0
        shift = 0
    if shift:
        # The final digit set the continuation bit but no digit followed: the
        # segment is truncated, so the whole map is malformed rather than a
        # field silently dropped.
        raise ValueError(segment)
    return values


def _parse_mappings(mappings: str) -> list[list[_Segment]]:
    """Per generated line, its sorted ``(gen_col, src, src_line, src_col)``.

    Source index, source line, and source column are delta-encoded across the
    whole payload; only the generated column resets at each line (spec v3).
    """
    lines: list[list[_Segment]] = []
    source_index = source_line = source_column = 0
    for line_field in mappings.split(";"):
        generated_column = 0
        segments: list[_Segment] = []
        for raw_segment in line_field.split(","):
            if not raw_segment:
                continue
            fields = _decode_vlq(raw_segment)
            generated_column += fields[0]
            if len(fields) >= 4:
                source_index += fields[1]
                source_line += fields[2]
                source_column += fields[3]
                segments.append(
                    (generated_column, source_index, source_line, source_column)
                )
        segments.sort()
        lines.append(segments)
    return lines


def _unc_host_share(posix_path: str) -> tuple[str, str] | None:
    if not posix_path.startswith(cs.TRACE_UNC_PREFIX):
        return None
    # Split on POSIX separators BEFORE normcase: on Windows, normcase turns
    # `/` into `\` before splitting, which would collapse the host/share parts.
    parts = posix_path[len(cs.TRACE_UNC_PREFIX) :].split("/")
    if len(parts) < 2 or not parts[0] or not parts[1]:
        return ("", "")
    return (normcase(parts[0]), normcase(parts[1]))


def _has_disallowed_unc_host(path: Path, resolved_root: Path | None) -> bool:
    """Reject UNC paths whose host/share does not match ``resolved_root``.

    Checked before any ``stat`` or ``resolve`` call so an untrusted path
    cannot trigger outbound Windows SMB/WebDAV requests.
    """
    host_share = _unc_host_share(path.as_posix())
    if host_share is None:
        return False
    if resolved_root is None or host_share == ("", ""):
        return True
    root_host_share = _unc_host_share(resolved_root.as_posix())
    return root_host_share is None or host_share != root_host_share


def _is_contained(resolved_path: Path, resolved_root: Path) -> bool:
    """Whether ``resolved_path`` lies strictly under ``resolved_root``."""
    root_str = normcase(os.path.normpath(str(resolved_root)))
    path_str = normcase(os.path.normpath(str(resolved_path)))
    root_prefix = root_str.rstrip(os.sep) + os.sep
    return path_str.startswith(root_prefix)


def _read_regular_file_bytes(
    path: Path,
    *,
    max_bytes: int,
    tail_only: bool = False,
    resolved_root: Path | None = None,
) -> tuple[bytes | None, bool]:
    """Safely read bytes from a contained, non-symlink regular file.

    Returns ``(data, exists_in_root)`` where ``exists_in_root`` is True when a
    regular in-root file was present (even if it exceeded ``max_bytes``) and
    False when missing, symlinked, non-regular, or outside ``resolved_root``.
    """
    if "\x00" in str(path) or _has_disallowed_unc_host(path, resolved_root):
        return None, False
    try:
        lst = os.lstat(path)
    except OSError:
        return None, False
    if stat.S_ISLNK(lst.st_mode) or not stat.S_ISREG(lst.st_mode):
        return None, False
    try:
        resolved = path.resolve()
    except OSError:
        return None, False
    if resolved_root is not None and not _is_contained(resolved, resolved_root):
        return None, False
    if not tail_only and lst.st_size > max_bytes:
        return None, True
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_BINARY", 0)
    )
    try:
        fd = os.open(resolved, flags)
    except OSError:
        return None, False
    try:
        fh = os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise
    try:
        with fh:
            fst = os.fstat(fh.fileno())
            if not stat.S_ISREG(fst.st_mode):
                return None, False
            if tail_only:
                if fst.st_size > max_bytes:
                    fh.seek(fst.st_size - max_bytes)
                return fh.read(max_bytes), True
            if fst.st_size > max_bytes:
                return None, True
            data = fh.read(max_bytes + 1)
            if len(data) > max_bytes:
                return None, True
            return data, True
    except OSError:
        return None, False


def _resolve_contained_source(
    base_dir: Path, source: str, resolved_root: Path | None
) -> Path | None:
    """Resolve a source-map ``sources`` entry without escaping ``resolved_root``."""
    if not source or "\x00" in source:
        return None
    joined = base_dir / source
    if _has_disallowed_unc_host(joined, resolved_root):
        return None
    try:
        resolved = joined.resolve()
    except OSError:
        return None
    if resolved_root is not None and not _is_contained(resolved, resolved_root):
        return None
    return resolved


@dataclass(slots=True)
class SourceMap:
    """A parsed source map able to relocate a generated position."""

    sources: list[str]
    lines: list[list[_Segment]]
    base_dir: Path
    resolved_root: Path | None = None

    def original_position(
        self, generated_line: int, generated_column: int
    ) -> tuple[str, int] | None:
        """The absolute source path and 1-based line for a 0-based position.

        Returns None when the line has no mapping at or before the column (the
        generated position is synthetic, e.g. runtime-injected glue).
        """
        if not 0 <= generated_line < len(self.lines):
            return None
        segments = self.lines[generated_line]
        if not segments:
            return None
        # Segments are sorted by generated column; bisect on that key directly
        # so a minified line's many segments cost no per-lookup allocation.
        index = (
            bisect.bisect_right(segments, generated_column, key=lambda seg: seg[0]) - 1
        )
        if index < 0:
            return None
        _column, source_index, source_line, _source_column = segments[index]
        if not 0 <= source_index < len(self.sources):
            return None
        source_path = _resolve_contained_source(
            self.base_dir, self.sources[source_index], self.resolved_root
        )
        if source_path is None:
            return None
        return source_path.as_posix(), source_line + 1


def _load_source_map_detailed(
    map_path: Path, resolved_root: Path | None = None
) -> tuple[SourceMap | None, bool]:
    data, exists = _read_regular_file_bytes(
        map_path,
        max_bytes=cs.TRACE_MAX_SOURCEMAP_BYTES,
        resolved_root=resolved_root,
    )
    if data is None:
        return None, exists
    try:
        raw = json.loads(data.decode("utf-8"))
    except ValueError:
        return None, True
    return _from_document(raw, map_path.parent, resolved_root), True


def load_source_map(map_path: Path, repo_root: Path | None = None) -> SourceMap | None:
    """Parse a source map file, or None if it is missing or malformed."""
    resolved_root = repo_root.resolve() if repo_root is not None else None
    loaded, _ = _load_source_map_detailed(map_path, resolved_root)
    return loaded


def _nonneg_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _parse_section(
    raw_section: object, base_dir: Path, resolved_root: Path | None = None
) -> tuple[int, int, SourceMap] | None:
    """The generated line, column, and inner map of one index-map section."""
    if not isinstance(raw_section, dict):
        return None
    section = cast(_JsonObject, raw_section)
    offset = section.get("offset")
    if not isinstance(offset, dict):
        return None
    offset_fields = cast(_JsonObject, offset)
    offset_line = offset_fields.get("line")
    offset_column = offset_fields.get("column")
    if not _nonneg_int(offset_line) or not _nonneg_int(offset_column):
        return None
    inner = _from_document(section.get("map"), base_dir, resolved_root)
    if inner is None:
        return None
    return cast("int", offset_line), cast("int", offset_column), inner


def _place_section(
    inner: SourceMap,
    offset_line: int,
    offset_column: int,
    source_base: int,
    combined_lines: list[list[_Segment]],
) -> None:
    """Copy ``inner``'s segments into ``combined_lines`` at the section offset.

    The column offset applies only to the section's first generated line; later
    lines start a fresh generated line and are unshifted.
    """
    for index, segments in enumerate(inner.lines):
        generated_line = offset_line + index
        while len(combined_lines) <= generated_line:
            combined_lines.append([])
        column_shift = offset_column if index == 0 else 0
        for generated_column, source_index, source_line, source_column in segments:
            combined_lines[generated_line].append(
                (
                    generated_column + column_shift,
                    source_base + source_index,
                    source_line,
                    source_column,
                )
            )


def _from_sections(
    sections: list[object], base_dir: Path, resolved_root: Path | None = None
) -> SourceMap | None:
    """Flatten a Source Map v3 index map's ``sections`` into one map.

    Each section places an inner map at a generated ``offset`` (line, column)
    and its sources are absolutised, so the combined map resolves a generated
    position exactly as a flat map would.
    """
    combined_sources: list[str] = []
    combined_lines: list[list[_Segment]] = []
    for raw_section in sections:
        parsed = _parse_section(raw_section, base_dir, resolved_root)
        if parsed is None:
            return None
        offset_line, offset_column, inner = parsed
        source_base = len(combined_sources)
        for source in inner.sources:
            resolved = _resolve_contained_source(inner.base_dir, source, resolved_root)
            combined_sources.append(resolved.as_posix() if resolved is not None else "")
        _place_section(inner, offset_line, offset_column, source_base, combined_lines)
    for line in combined_lines:
        line.sort()
    return SourceMap(
        sources=combined_sources,
        lines=combined_lines,
        base_dir=base_dir,
        resolved_root=resolved_root,
    )


def _from_document(
    raw: object, base_dir: Path, resolved_root: Path | None = None
) -> SourceMap | None:
    if not isinstance(raw, dict):
        return None
    document = cast(_JsonObject, raw)
    sections = document.get("sections")
    if isinstance(sections, list):
        # A Source Map v3 index map (bundler output) nests maps under sections.
        return _from_sections(cast("list[object]", sections), base_dir, resolved_root)
    mappings = document.get("mappings")
    sources = document.get("sources")
    if not isinstance(mappings, str) or not isinstance(sources, list):
        return None
    source_root = document.get("sourceRoot")
    resolved_base = base_dir
    if isinstance(source_root, str) and source_root:
        resolved_base = base_dir / source_root
    try:
        lines = _parse_mappings(mappings)
    except (ValueError, IndexError):
        return None
    return SourceMap(
        sources=[str(source) for source in sources],
        lines=lines,
        base_dir=resolved_base,
        resolved_root=resolved_root,
    )


def _sniff_map_reference(
    js_path: Path, resolved_root: Path | None = None
) -> Path | None:
    """The ``sourceMappingURL`` target of a generated file, if any.

    An inline ``data:`` map is not followed here (the profile's own file paths
    already point at the generated file on disk); only external relative
    ``.map`` files inside the repository are resolved.
    """
    raw_tail, _ = _read_regular_file_bytes(
        js_path,
        max_bytes=cs.TRACE_SOURCEMAP_TAIL_BYTES,
        tail_only=True,
        resolved_root=resolved_root,
    )
    if raw_tail is None:
        return None
    tail = raw_tail.decode("utf-8", errors="replace").splitlines()[-5:]
    for line in reversed(tail):
        stripped = line.strip()
        if stripped.startswith(_SOURCE_MAP_URL_MARKER):
            url = stripped[len(_SOURCE_MAP_URL_MARKER) :].strip()
            if url.startswith(_INLINE_MAP_PREFIX):
                return None
            # The reference is a URL: drop any ?query / #fragment and
            # percent-decode before treating it as a filesystem path. Reject
            # any explicit scheme/authority, absolute path, or drive prefix.
            try:
                parsed = urlsplit(url)
            except ValueError:
                return None
            if parsed.scheme or parsed.netloc:
                return None
            relative = unquote(parsed.path)
            if (
                not relative
                or "\x00" in relative
                or relative.startswith(("/", "\\"))
                or PureWindowsPath(relative).drive
            ):
                return None
            candidate = js_path.parent / relative
            if _has_disallowed_unc_host(candidate, resolved_root):
                return None
            if resolved_root is not None and not _is_contained(
                candidate, resolved_root
            ):
                return None
            try:
                lst = os.lstat(candidate)
            except OSError:
                return None
            if stat.S_ISLNK(lst.st_mode) or not stat.S_ISREG(lst.st_mode):
                return None
            try:
                resolved = candidate.resolve()
            except OSError:
                return None
            if resolved_root is not None and not _is_contained(resolved, resolved_root):
                return None
            return resolved
    return None


class SourceMapIndex:
    """Lazily loads and caches the source map for each generated file."""

    def __init__(self, repo_root: Path | None = None) -> None:
        self._resolved_root: Path | None = (
            repo_root.resolve() if repo_root is not None else None
        )
        self._cache: dict[str, tuple[SourceMap | None, SourceMapOutcome]] = {}

    def _map_for(self, js_path: str) -> tuple[SourceMap | None, SourceMapOutcome]:
        if js_path not in self._cache:
            self._cache[js_path] = self._load(Path(js_path))
        return self._cache[js_path]

    def _load(self, path: Path) -> tuple[SourceMap | None, SourceMapOutcome]:
        if "\x00" in str(path) or _has_disallowed_unc_host(path, self._resolved_root):
            return None, SourceMapOutcome.NO_MAP
        target = path
        if self._resolved_root is not None:
            try:
                lst = os.lstat(path)
            except OSError:
                return None, SourceMapOutcome.NO_MAP
            if stat.S_ISLNK(lst.st_mode) or not stat.S_ISREG(lst.st_mode):
                return None, SourceMapOutcome.NO_MAP
            try:
                resolved_js = path.resolve()
            except OSError:
                return None, SourceMapOutcome.NO_MAP
            if not _is_contained(resolved_js, self._resolved_root):
                return None, SourceMapOutcome.NO_MAP
            target = resolved_js
        referenced = _sniff_map_reference(target, self._resolved_root)
        candidates: Iterable[Path] = (
            [referenced] if referenced else [target.with_name(target.name + ".map")]
        )
        found = False
        for candidate in candidates:
            loaded, exists = _load_source_map_detailed(candidate, self._resolved_root)
            if exists:
                found = True
            if loaded is not None:
                return loaded, SourceMapOutcome.RESOLVED
        # A map file was present but every candidate failed to parse; otherwise
        # no map is referenced or sitting beside the generated file at all.
        return None, (SourceMapOutcome.MALFORMED if found else SourceMapOutcome.NO_MAP)

    def remap_detailed(
        self, path: str, line: int, column: int
    ) -> tuple[tuple[str, int] | None, SourceMapOutcome]:
        """Remap a generated ``(path, line, column)`` and report the outcome.

        ``line`` and ``column`` are 0-based (as V8 reports them); the returned
        line is 1-based. The position is None (and the caller keeps the generated
        frame) whenever the outcome is not ``RESOLVED``.
        """
        source_map, load_outcome = self._map_for(path)
        if source_map is None:
            return None, load_outcome
        position = source_map.original_position(line, column)
        if position is None:
            return None, SourceMapOutcome.UNCOVERED
        return position, SourceMapOutcome.RESOLVED

    def remap(self, path: str, line: int, column: int) -> tuple[str, int] | None:
        """The remapped source position, or None when no map covers it."""
        return self.remap_detailed(path, line, column)[0]
