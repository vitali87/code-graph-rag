"""Trace interchange format: JSONL records shared by every language tracer.

The first line of a trace file is a header record; every following line is an
aggregated call record. Paths are absolute as observed at runtime; ingestion
re-anchors them against the header's ``repo_root`` (or an override).
"""

from __future__ import annotations

import json
import os
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from .. import constants as cs

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence


class TraceFormatError(ValueError):
    """Raised when a trace file is malformed or has an unsupported version."""


@dataclass(frozen=True, slots=True)
class FramePoint:
    """One endpoint of an observed call, as reported by the runtime."""

    path: str
    qualname: str
    line: int


@dataclass(frozen=True, slots=True)
class TraceHeader:
    version: int
    language: str
    repo_root: str
    tracer: str
    sampled: bool = False


@dataclass(slots=True)
class CallRecord:
    """An aggregated caller/callee observation."""

    caller: FramePoint
    callee: FramePoint
    count: int
    workloads: tuple[str, ...]
    receiver_types: tuple[str, ...]


def _frame_to_json(point: FramePoint) -> dict[str, str | int]:
    return {
        cs.TRACE_KEY_PATH: point.path,
        cs.TRACE_KEY_QUALNAME: point.qualname,
        cs.TRACE_KEY_LINE: point.line,
    }


def _frame_from_json(raw: Mapping[str, object]) -> FramePoint:
    path = raw.get(cs.TRACE_KEY_PATH)
    qualname = raw.get(cs.TRACE_KEY_QUALNAME)
    line = raw.get(cs.TRACE_KEY_LINE)
    if (
        not isinstance(path, str)
        or not isinstance(qualname, str)
        or not isinstance(line, int)
        or isinstance(line, bool)
        or line < 0
    ):
        raise TraceFormatError(repr(raw))
    return FramePoint(path=path, qualname=qualname, line=line)


def write_trace_file(
    output: Path, header: TraceHeader, records: Iterable[CallRecord]
) -> None:
    with output.open("w", encoding="utf-8") as fh:
        header_row: dict[str, str | int | bool] = {
            cs.TRACE_KEY_KIND: cs.TRACE_KIND_HEADER,
            cs.TRACE_KEY_VERSION: header.version,
            cs.TRACE_KEY_LANGUAGE: header.language,
            cs.TRACE_KEY_REPO_ROOT: header.repo_root,
            cs.TRACE_KEY_TRACER: header.tracer,
            cs.TRACE_KEY_SAMPLED: header.sampled,
        }
        fh.write(json.dumps(header_row) + "\n")
        for record in records:
            row = {
                cs.TRACE_KEY_KIND: cs.TRACE_KIND_CALL,
                cs.TRACE_KEY_CALLER: _frame_to_json(record.caller),
                cs.TRACE_KEY_CALLEE: _frame_to_json(record.callee),
                cs.TRACE_KEY_COUNT: record.count,
                cs.TRACE_KEY_WORKLOADS: list(record.workloads),
                cs.TRACE_KEY_RECEIVER_TYPES: list(record.receiver_types),
            }
            fh.write(json.dumps(row) + "\n")


def write_trace_records(
    output: Path,
    records: Sequence[CallRecord],
    *,
    language: str,
    repo_root: str | Path,
    tracer: str,
    sampled: bool,
) -> int:
    """Write a versioned header and call records to ``output``; return count."""
    header = TraceHeader(
        version=cs.TRACE_FORMAT_VERSION,
        language=language,
        repo_root=str(repo_root),
        tracer=tracer,
        sampled=sampled,
    )
    write_trace_file(output, header, records)
    return len(records)


def write_edge_trace(
    output: Path,
    edges: Mapping[tuple[FramePoint, FramePoint], int],
    *,
    language: str,
    repo_root: str | Path,
    tracer: str,
    sampled: bool,
    workload: str | None = None,
    receiver_types_fn: Callable[[FramePoint], tuple[str, ...]] | None = None,
) -> int:
    """Build CallRecords from ``(caller, callee) -> count`` edges and write them."""
    workloads = (workload,) if workload else ()
    records = [
        CallRecord(
            caller=caller,
            callee=callee,
            count=count,
            workloads=workloads,
            receiver_types=receiver_types_fn(callee) if receiver_types_fn else (),
        )
        for (caller, callee), count in edges.items()
    ]
    return write_trace_records(
        output,
        records,
        language=language,
        repo_root=repo_root,
        tracer=tracer,
        sampled=sampled,
    )


def _parse_header(trace_path: Path, line: str) -> TraceHeader:
    from ..utils.json_io import loads_json

    try:
        raw = loads_json(line)
    except json.JSONDecodeError as e:
        raise TraceFormatError(cs.TRACE_ERR_BAD_HEADER.format(path=trace_path)) from e
    if not isinstance(raw, dict) or raw.get(cs.TRACE_KEY_KIND) != cs.TRACE_KIND_HEADER:
        raise TraceFormatError(cs.TRACE_ERR_BAD_HEADER.format(path=trace_path))
    version = raw.get(cs.TRACE_KEY_VERSION)
    if (
        not isinstance(version, int)
        or isinstance(version, bool)
        or version != cs.TRACE_FORMAT_VERSION
    ):
        raise TraceFormatError(
            f"Trace file {trace_path} has format version {version}; this build reads version {cs.TRACE_FORMAT_VERSION}."
        )
    language = raw.get(cs.TRACE_KEY_LANGUAGE)
    repo_root = raw.get(cs.TRACE_KEY_REPO_ROOT)
    tracer = raw.get(cs.TRACE_KEY_TRACER)
    # Pre-flag trace files omit `sampled`; they read back as exact. A present
    # value must be a real boolean, not a truthy string or number.
    sampled = raw.get(cs.TRACE_KEY_SAMPLED, False)
    if (
        not isinstance(language, str)
        or not isinstance(repo_root, str)
        or not isinstance(tracer, str)
        or not isinstance(sampled, bool)
    ):
        raise TraceFormatError(cs.TRACE_ERR_BAD_HEADER.format(path=trace_path))
    return TraceHeader(
        version=version,
        language=language,
        repo_root=repo_root,
        tracer=tracer,
        sampled=sampled,
    )


def _parse_record(trace_path: Path, line_no: int, line: str) -> CallRecord:
    from ..utils.json_io import loads_json

    try:
        raw = loads_json(line)
    except json.JSONDecodeError as e:
        raise TraceFormatError(
            cs.TRACE_ERR_BAD_RECORD.format(path=trace_path, line=line_no)
        ) from e
    caller = raw.get(cs.TRACE_KEY_CALLER) if isinstance(raw, dict) else None
    callee = raw.get(cs.TRACE_KEY_CALLEE) if isinstance(raw, dict) else None
    count = raw.get(cs.TRACE_KEY_COUNT) if isinstance(raw, dict) else None
    workloads = raw.get(cs.TRACE_KEY_WORKLOADS, []) if isinstance(raw, dict) else None
    receivers = (
        raw.get(cs.TRACE_KEY_RECEIVER_TYPES, []) if isinstance(raw, dict) else None
    )
    if (
        not isinstance(caller, dict)
        or not isinstance(callee, dict)
        or not isinstance(count, int)
        or isinstance(count, bool)
        or count < 1
        or not isinstance(workloads, list)
        or not isinstance(receivers, list)
    ):
        raise TraceFormatError(
            cs.TRACE_ERR_BAD_RECORD.format(path=trace_path, line=line_no)
        )
    try:
        return CallRecord(
            caller=_frame_from_json(caller),
            callee=_frame_from_json(callee),
            count=count,
            workloads=tuple(str(w) for w in workloads),
            receiver_types=tuple(str(r) for r in receivers),
        )
    except TraceFormatError as e:
        raise TraceFormatError(
            cs.TRACE_ERR_BAD_RECORD.format(path=trace_path, line=line_no)
        ) from e


def ensure_regular_trace_file(trace_path: Path) -> os.stat_result:
    """Stat ``trace_path`` and reject FIFOs, devices, or directories."""
    st = trace_path.stat()
    if not stat.S_ISREG(st.st_mode):
        raise TraceFormatError(cs.TRACE_ERR_NOT_REGULAR_FILE.format(path=trace_path))
    return st


def read_bounded_trace_text(trace_path: Path, max_bytes: int | None = None) -> str:
    """Read a regular UTF-8 trace file up to ``max_bytes`` without hanging."""
    limit = cs.TRACE_MAX_DECOMPRESSED_BYTES if max_bytes is None else max_bytes
    st = ensure_regular_trace_file(trace_path)
    if st.st_size > limit:
        raise TraceFormatError(
            cs.TRACE_ERR_FILE_TOO_LARGE.format(path=trace_path, limit=limit)
        )
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    fd = os.open(trace_path, flags)
    try:
        fh = os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise
    with fh:
        fst = os.fstat(fh.fileno())
        if not stat.S_ISREG(fst.st_mode):
            raise TraceFormatError(
                cs.TRACE_ERR_NOT_REGULAR_FILE.format(path=trace_path)
            )
        if fst.st_size > limit:
            raise TraceFormatError(
                cs.TRACE_ERR_FILE_TOO_LARGE.format(path=trace_path, limit=limit)
            )
        data = fh.read(limit + 1)
    if len(data) > limit:
        raise TraceFormatError(
            cs.TRACE_ERR_FILE_TOO_LARGE.format(path=trace_path, limit=limit)
        )
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as e:
        raise TraceFormatError(cs.TRACE_ERR_BAD_HEADER.format(path=trace_path)) from e


def read_trace_file(trace_path: Path) -> tuple[TraceHeader, Iterator[CallRecord]]:
    """Parse a trace file, returning its header and a lazy record iterator."""
    # Lines are read as bytes and decoded one at a time so bad bytes later in
    # the file never fail the header and decode errors become TraceFormatError.
    with trace_path.open("rb") as fh:
        first = fh.readline()
    try:
        first_text = first.decode("utf-8")
    except UnicodeDecodeError as e:
        raise TraceFormatError(cs.TRACE_ERR_BAD_HEADER.format(path=trace_path)) from e
    if not first_text.strip():
        raise TraceFormatError(cs.TRACE_ERR_BAD_HEADER.format(path=trace_path))
    header = _parse_header(trace_path, first_text)

    def _records() -> Iterator[CallRecord]:
        with trace_path.open("rb") as fh:
            fh.readline()
            for line_no, raw_line in enumerate(fh, start=2):
                try:
                    line = raw_line.decode("utf-8")
                except UnicodeDecodeError as e:
                    raise TraceFormatError(
                        cs.TRACE_ERR_BAD_RECORD.format(path=trace_path, line=line_no)
                    ) from e
                if line.strip():
                    yield _parse_record(trace_path, line_no, line)

    return header, _records()
