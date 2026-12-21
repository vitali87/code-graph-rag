"""Convert Go pprof CPU profiles to the trace interchange format.

``go test -cpuprofile`` and ``runtime/pprof`` write gzipped protobuf
profiles whose samples are observed stacks: locations reference functions
with symbol names, source files, and declaration lines. Parent/child
adjacency within a sampled stack is a caller/callee relationship the
sampler actually saw, so dispatch through interface values and function
values appears whenever samples landed there. Counts are sample counts,
not call counts.

The wire decoding below is deliberately dependency-free: pprof's schema is
small and stable, and only samples, locations, lines, functions, and the
string table are needed. Frames outside the repository (the Go runtime,
the standard library, module cache) and vendored code are glue; edges see
through them to the nearest project frame.

Go symbol names carry package paths, receivers, and generic instantiations
(``example.com/pkg.(*Dog).Sound``, ``main.Map[go.shape.int]``); resolution
is span-first against declaration lines, so names normalise to their bare
member form and compiler-generated closure symbols (``runAll.func1``)
become ``<anonymous>``. Traced builds should disable inlining
(``-gcflags=all=-l``) or inlined callees vanish from the profile.
"""

from __future__ import annotations

import re
import zlib
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .. import constants as cs
from .records import (
    FramePoint,
    TraceFormatError,
    write_edge_trace,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence, Sized
    from pathlib import Path

_WIRE_VARINT = 0
_WIRE_FIXED64 = 1
_WIRE_LEN = 2
_WIRE_FIXED32 = 5

_GO_CLOSURE_SEGMENT = re.compile(r"^func\d+(\.\d+)*$")
_GO_EXCLUDED_DIR = "vendor"


def _fields(data: bytes) -> Iterator[tuple[int, int, bytes | int]]:
    position = 0
    length = len(data)
    while position < length:
        tag, position = _varint(data, position)
        field_num, wire = tag >> 3, tag & 0x7
        if wire == _WIRE_VARINT:
            value, position = _varint(data, position)
            yield field_num, wire, value
        elif wire == _WIRE_LEN:
            size, position = _varint(data, position)
            yield field_num, wire, data[position : position + size]
            position += size
        elif wire == _WIRE_FIXED64:
            yield (
                field_num,
                wire,
                int.from_bytes(data[position : position + 8], "little"),
            )
            position += 8
        elif wire == _WIRE_FIXED32:
            yield (
                field_num,
                wire,
                int.from_bytes(data[position : position + 4], "little"),
            )
            position += 4
        else:
            raise TraceFormatError(str(wire))


def _varint(data: bytes, position: int) -> tuple[int, int]:
    result = 0
    shift = 0
    while True:
        if position >= len(data):
            raise TraceFormatError("truncated varint")
        byte = data[position]
        position += 1
        result |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return result, position
        shift += 7


def _repeated_uint(wire: int, value: bytes | int) -> list[int]:
    """A repeated uint64 field arrives packed or one element at a time."""
    if wire == _WIRE_VARINT and isinstance(value, int):
        return [value]
    if wire == _WIRE_LEN and isinstance(value, bytes):
        out = []
        position = 0
        while position < len(value):
            element, position = _varint(value, position)
            out.append(element)
        return out
    return []


def _string_at(strings: list[str], index: int) -> str:
    return strings[index] if 0 <= index < len(strings) else ""


@dataclass(slots=True)
class _Function:
    name_index: int = 0
    filename_index: int = 0
    start_line: int = 0


@dataclass(slots=True)
class _Mapping:
    filename_index: int = 0
    build_id_index: int = 0


@dataclass(slots=True)
class _Location:
    mapping_id: int = 0
    function_ids: list[int] = field(default_factory=list)


@dataclass(slots=True)
class _Sample:
    location_ids: list[int]
    weight: int
    labels: dict[str, str]


@dataclass(slots=True)
class _Profile:
    strings: list[str]
    functions: dict[int, _Function]
    locations: dict[int, _Location]
    mappings: dict[int, _Mapping]
    samples: list[_Sample]


def _parse_function(payload: bytes) -> tuple[int, _Function]:
    function_id = 0
    function = _Function()
    for field_num, _wire, value in _fields(payload):
        if not isinstance(value, int):
            continue
        match field_num:
            case 1:
                function_id = value
            case 2:
                function.name_index = value
            case 4:
                function.filename_index = value
            case 5:
                function.start_line = value
    return function_id, function


def _parse_mapping(payload: bytes) -> tuple[int, _Mapping]:
    """A mapping's id, filename string index, and build-id string index."""
    mapping_id = 0
    mapping = _Mapping()
    for field_num, _wire, value in _fields(payload):
        if not isinstance(value, int):
            continue
        match field_num:
            case 1:
                mapping_id = value
            case 5:
                mapping.filename_index = value
            case 6:
                mapping.build_id_index = value
    return mapping_id, mapping


def _parse_line(payload: bytes) -> tuple[int, int]:
    """One `Line` record's function id and source line (0 when unknown)."""
    function_id = line = 0
    for field_num, _wire, value in _fields(payload):
        if not isinstance(value, int):
            continue
        if field_num == 1:
            function_id = value
        elif field_num == 2:
            line = value
    return function_id, line


def _parse_location(payload: bytes) -> tuple[int, int, list[tuple[int, int]]]:
    """A location's id, mapping id, and (function id, line) records (innermost first)."""
    location_id = 0
    mapping_id = 0
    lines: list[tuple[int, int]] = []
    for field_num, _wire, value in _fields(payload):
        if field_num == 1 and isinstance(value, int):
            location_id = value
        elif field_num == 2 and isinstance(value, int):
            mapping_id = value
        elif field_num == 4 and isinstance(value, bytes):
            function_id, line = _parse_line(value)
            if function_id:
                lines.append((function_id, line))
    return location_id, mapping_id, lines


def _add_sample_label(
    payload: bytes, strings: list[str], labels: dict[str, str]
) -> None:
    key_index = str_index = 0
    for field_num, _wire, value in _fields(payload):
        if not isinstance(value, int):
            continue
        if field_num == 1:
            key_index = value
        elif field_num == 2:
            str_index = value
    if key := _string_at(strings, key_index):
        labels[key] = _string_at(strings, str_index)


def _parse_sample(payload: bytes, strings: list[str] | None = None) -> _Sample:
    location_ids: list[int] = []
    weight = 0
    labels: dict[str, str] = {}
    for field_num, wire, value in _fields(payload):
        if field_num == 1:
            location_ids.extend(_repeated_uint(wire, value))
        elif field_num == 2 and not weight:
            values = _repeated_uint(wire, value)
            weight = values[0] if values else 0
        elif strings is not None and field_num == 3 and isinstance(value, bytes):
            _add_sample_label(value, strings, labels)
    return _Sample(location_ids, max(weight, 1), labels)


def _backfill_start_lines(
    functions: Mapping[int, _Function], sampled_lines: Mapping[int, int]
) -> None:
    """Fill missing `Function.start_line` from each function's smallest sampled line (#2877)."""
    for function_id, line in sampled_lines.items():
        function = functions.get(function_id)
        if function is not None and function.start_line <= 0:
            function.start_line = line


def _first_lines(
    records: Iterable[tuple[int, int]], into: dict[int, int] | None = None
) -> dict[int, int]:
    """The smallest known line of each function among `records`."""
    lines = {} if into is None else into
    for function_id, line in records:
        if line > 0 and (function_id not in lines or line < lines[function_id]):
            lines[function_id] = line
    return lines


def _matching_bracket(text: str, start: int) -> int:
    """Index of the ``]`` closing the ``[`` at ``start``, or -1 if unbalanced."""
    depth = 0
    for index in range(start, len(text)):
        if text[index] == "[":
            depth += 1
        elif text[index] == "]":
            depth -= 1
            if depth == 0:
                return index
    return -1


def _strip_generics(tail: str) -> str:
    """Drop balanced ``[...]`` generic instantiations, keeping what follows them."""
    while True:
        start = tail.find("[")
        if start < 0:
            return tail
        end = _matching_bracket(tail, start)
        if end < 0:
            return tail[:start]
        tail = tail[:start] + tail[end + 1 :]


def _bare_name(symbol: str) -> str:
    """``example.com/pkg.(*Dog).Sound`` as the member name ``Sound`` (closures -> `<anonymous>`)."""
    tail = _strip_generics(symbol.rsplit("/", 1)[-1])
    segments = [s for s in tail.split(".") if s and not s.startswith("(")]
    if not segments:
        return cs.TRACE_QUALNAME_ANONYMOUS
    # A nested closure surfaces as `main.runAll.func1.1`; check every trailing run.
    if any(
        _GO_CLOSURE_SEGMENT.fullmatch(".".join(segments[index:]))
        for index in range(len(segments))
    ):
        return cs.TRACE_QUALNAME_ANONYMOUS
    return segments[-1]


def _decompress(
    raw: bytes,
    profile_path: Path,
    *,
    bad_template: str = cs.TRACE_ERR_BAD_PPROF,
    too_large_template: str = "{path} decompresses to more than {limit} bytes; refusing to load it.",
) -> bytes:
    """Gunzip a gzipped profile under ``TRACE_MAX_DECOMPRESSED_BYTES`` (#2263)."""
    if raw[:2] != cs.TRACE_GZIP_MAGIC:
        return raw
    bad = TraceFormatError(bad_template.format(path=profile_path))
    view = memoryview(raw)
    out = bytearray()
    position = 0
    members = 0
    try:
        while position < len(raw):
            if raw[position] == 0:
                # Trailing NUL padding after the last member is valid in gzip.
                if raw.count(0, position) != len(raw) - position:
                    raise bad
                break
            members += 1
            if members > cs.TRACE_MAX_GZIP_MEMBERS:
                raise bad
            position = _inflate_member(
                view, position, out, bad, too_large_template, profile_path
            )
    except zlib.error as e:
        raise bad from e
    return bytes(out)


def _inflate_member(
    view: memoryview,
    position: int,
    out: bytearray,
    bad: TraceFormatError,
    too_large_template: str,
    profile_path: Path,
) -> int:
    """Inflate the gzip member at `position` into `out`; return where it ends."""
    limit = cs.TRACE_MAX_DECOMPRESSED_BYTES
    inflater = zlib.decompressobj(cs.TRACE_GZIP_WBITS)
    while not inflater.eof:
        if position >= len(view):
            raise bad
        chunk = view[position : position + cs.TRACE_GZIP_INPUT_CHUNK_BYTES]
        out += inflater.decompress(chunk, limit + 1 - len(out))
        if len(out) > limit:
            raise TraceFormatError(
                too_large_template.format(path=profile_path, limit=limit)
            )
        position += (
            len(chunk) - len(inflater.unconsumed_tail) - len(inflater.unused_data)
        )
    return position


def _decode_profile(raw: bytes, *, with_metadata: bool = False) -> _Profile:
    """Decode pprof tables, optionally preserving mappings and sample labels."""
    strings: list[str] = []
    functions: dict[int, _Function] = {}
    locations: dict[int, _Location] = {}
    mappings: dict[int, _Mapping] = {}
    sampled_lines: dict[int, int] = {}
    sample_payloads: list[bytes] = []
    for field_num, _wire, value in _fields(raw):
        if not isinstance(value, bytes):
            continue
        match field_num:
            case 2:
                # Defer sample decoding until the string table is complete (labels index into it).
                sample_payloads.append(value)
            case 3 if with_metadata:
                mapping_id, mapping = _parse_mapping(value)
                mappings[mapping_id] = mapping
            case 4:
                location_id, mapping_id, lines = _parse_location(value)
                locations[location_id] = _Location(
                    mapping_id=mapping_id,
                    function_ids=[function_id for function_id, _line in lines],
                )
                _first_lines(lines, into=sampled_lines)
            case 5:
                function_id, function = _parse_function(value)
                functions[function_id] = function
            case 6:
                strings.append(value.decode("utf-8", errors="replace"))
    label_strings = strings if with_metadata else None
    samples = [_parse_sample(payload, label_strings) for payload in sample_payloads]
    _backfill_start_lines(functions, sampled_lines)
    return _Profile(strings, functions, locations, mappings, samples)


def _load_profile(profile_path: Path, *, with_metadata: bool = False) -> _Profile:
    """Read, decompress, decode, and validate a non-empty pprof profile."""
    raw = _decompress(profile_path.read_bytes(), profile_path)
    try:
        profile = _decode_profile(raw, with_metadata=with_metadata)
    except TraceFormatError as e:
        raise TraceFormatError(cs.TRACE_ERR_BAD_PPROF.format(path=profile_path)) from e
    _require_profile_content(
        profile_path, profile.strings, profile.functions, profile.samples
    )
    return profile


def _build_frame(
    function: _Function | None,
    strings: list[str],
    root_prefix: str,
    excluded_dir: str,
    bare_name: Callable[[str], str],
) -> FramePoint | None:
    """A project FramePoint for the function, or None if out of scope."""
    if function is None or not (0 < function.filename_index < len(strings)):
        return None
    path = strings[function.filename_index]
    if not path.startswith(root_prefix):
        return None
    if excluded_dir in path[len(root_prefix) :].split("/"):
        return None
    name = (
        strings[function.name_index] if 0 < function.name_index < len(strings) else ""
    )
    return FramePoint(
        path=path, qualname=bare_name(name), line=max(function.start_line, 0)
    )


def _sample_function_ids(
    sample: _Sample, locations: dict[int, _Location]
) -> Iterator[int]:
    for location_id in reversed(sample.location_ids):
        location = locations.get(location_id)
        if location is not None:
            yield from reversed(location.function_ids)


def _accumulate_edges(
    samples: list[_Sample],
    locations: dict[int, _Location],
    resolve: Callable[[int], FramePoint | None],
) -> dict[tuple[FramePoint, FramePoint], int]:
    """Adjacent in-project frames across each leaf-first sampled stack (walked root-first)."""
    edges: dict[tuple[FramePoint, FramePoint], int] = {}
    for sample in samples:
        ancestor: FramePoint | None = None
        for function_id in _sample_function_ids(sample, locations):
            frame = resolve(function_id)
            if frame is None:
                continue
            if ancestor is not None:
                key = (ancestor, frame)
                edges[key] = edges.get(key, 0) + sample.weight
            ancestor = frame
    return edges


def _require_profile_content(
    profile_path: Path, strings: Sequence[str], functions: Sized, samples: Sized
) -> None:
    """Refuse a profile with nothing to convert, distinguishing short runs from corruption (#2887)."""
    if not strings:
        raise TraceFormatError(cs.TRACE_ERR_BAD_PPROF.format(path=profile_path))
    if not samples:
        # Valid pprof tables always start with ""; a non-empty entry 0 indicates corruption.
        message = (
            cs.TRACE_ERR_BAD_PPROF
            if strings[0]
            else "{path} is a valid pprof profile but has no samples: the workload ended before the profiler's first sample, one sampling period in (10 ms at Go's default 100 Hz). Profile a longer run, or raise the sampling rate."
        )
        raise TraceFormatError(message.format(path=profile_path))
    if not functions:
        raise TraceFormatError(cs.TRACE_ERR_BAD_PPROF.format(path=profile_path))


def convert_pprof_profile(
    profile_path: Path,
    repo_root: Path,
    output: Path,
    workload: str | None,
    *,
    excluded_dir: str,
    bare_name: Callable[[str], str],
    language: str,
    tracer: str,
) -> int:
    """Decode a pprof profile and write its project call edges to ``output`` (shared by Go/Rust)."""
    profile = _load_profile(profile_path)
    root_prefix = repo_root.resolve().as_posix() + "/"
    frames: dict[int, FramePoint | None] = {}

    def _frame(function_id: int) -> FramePoint | None:
        if function_id not in frames:
            frames[function_id] = _build_frame(
                profile.functions.get(function_id),
                profile.strings,
                root_prefix,
                excluded_dir,
                bare_name,
            )
        return frames[function_id]

    edges = _accumulate_edges(profile.samples, profile.locations, _frame)
    return write_edge_trace(
        output,
        edges,
        language=language,
        repo_root=repo_root,
        tracer=tracer,
        sampled=True,
        workload=workload,
    )


def convert_pprof(
    profile_path: Path,
    repo_root: Path,
    output: Path,
    workload: str | None = None,
) -> int:
    """Write ``profile_path``'s project call edges to ``output``; returns count."""
    return convert_pprof_profile(
        profile_path,
        repo_root,
        output,
        workload,
        excluded_dir=_GO_EXCLUDED_DIR,
        bare_name=_bare_name,
        language=cs.TRACE_LANGUAGE_GO,
        tracer=cs.TRACE_TOOL_NAME_PPROF,
    )
