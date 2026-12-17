"""Trace interchange parser validation and round-trip tests (issue #1246)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag.trace.records import (
    CallRecord,
    FramePoint,
    TraceFormatError,
    TraceHeader,
    read_trace_file,
    write_trace_file,
)


def _header_line(**overrides: object) -> str:
    header: dict[str, object] = {
        cs.TRACE_KEY_KIND: cs.TRACE_KIND_HEADER,
        cs.TRACE_KEY_VERSION: cs.TRACE_FORMAT_VERSION,
        cs.TRACE_KEY_LANGUAGE: cs.TRACE_LANGUAGE_PYTHON,
        cs.TRACE_KEY_REPO_ROOT: "/repo",
        cs.TRACE_KEY_TRACER: cs.TRACE_TOOL_NAME,
    }
    header.update(overrides)
    return json.dumps(header)


def _call_line(count: object = 1, line: object = 3) -> str:
    frame = {
        cs.TRACE_KEY_PATH: "/repo/pkg/mod.py",
        cs.TRACE_KEY_QUALNAME: "fn",
        cs.TRACE_KEY_LINE: 3,
    }
    callee = {**frame, cs.TRACE_KEY_LINE: line}
    return json.dumps(
        {
            cs.TRACE_KEY_KIND: cs.TRACE_KIND_CALL,
            cs.TRACE_KEY_CALLER: frame,
            cs.TRACE_KEY_CALLEE: callee,
            cs.TRACE_KEY_COUNT: count,
            cs.TRACE_KEY_WORKLOADS: [],
            cs.TRACE_KEY_RECEIVER_TYPES: [],
        }
    )


def test_trace_records_valid_roundtrip_blank_lines_and_sampled_flag(
    tmp_path: Path,
) -> None:
    p = tmp_path / "valid.jsonl"
    p.write_text(_header_line() + "\n" + _call_line() + "\n\n", encoding="utf-8")
    hdr, recs = read_trace_file(p)
    assert hdr.sampled is False
    assert [r.count for r in recs] == [1]

    for sampled in (True, False):
        rt = tmp_path / f"rt_{sampled}.jsonl"
        write_trace_file(
            rt,
            TraceHeader(
                version=cs.TRACE_FORMAT_VERSION,
                language=cs.TRACE_LANGUAGE_GO,
                repo_root="/repo",
                tracer=cs.TRACE_TOOL_NAME_PPROF,
                sampled=sampled,
            ),
            [
                CallRecord(
                    caller=FramePoint(path="/repo/a.go", qualname="a", line=1),
                    callee=FramePoint(path="/repo/b.go", qualname="b", line=2),
                    count=1,
                    workloads=(),
                    receiver_types=(),
                )
            ],
        )
        parsed_hdr, parsed_recs = read_trace_file(rt)
        assert parsed_hdr.sampled is sampled
        assert len(list(parsed_recs)) == 1


def test_trace_records_rejects_malformed_headers_and_records(tmp_path: Path) -> None:
    p = tmp_path / "bad.jsonl"
    p.write_text("", encoding="utf-8")
    with pytest.raises(TraceFormatError):
        read_trace_file(p)

    for bad_header in (
        "not json at all",
        json.dumps({"kind": "call"}),
        json.dumps([1, 2, 3]),
        _header_line(**{cs.TRACE_KEY_LANGUAGE: 7}),
        _header_line(**{cs.TRACE_KEY_VERSION: True}),
        _header_line(**{cs.TRACE_KEY_VERSION: float(cs.TRACE_FORMAT_VERSION)}),
        *(_header_line(**{cs.TRACE_KEY_SAMPLED: v}) for v in ("true", 1, 0, None)),
    ):
        p.write_text(bad_header + "\n", encoding="utf-8")
        with pytest.raises(TraceFormatError):
            read_trace_file(p)

    p.write_text(
        _header_line(**{cs.TRACE_KEY_VERSION: cs.TRACE_FORMAT_VERSION + 1}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(TraceFormatError, match=str(cs.TRACE_FORMAT_VERSION + 1)):
        read_trace_file(p)

    for bad_rec in ("{broken", "42", json.dumps({"kind": "call"})):
        p.write_text(_header_line() + "\n" + bad_rec + "\n", encoding="utf-8")
        _, recs = read_trace_file(p)
        with pytest.raises(TraceFormatError, match="line 2"):
            list(recs)

    for bad_count in (True, False, 0, -1, "3", None, 1.5):
        p.write_text(
            _header_line() + "\n" + _call_line(count=bad_count) + "\n", encoding="utf-8"
        )
        _, recs = read_trace_file(p)
        with pytest.raises(TraceFormatError):
            list(recs)

    for bad_line in (True, -1, "3", None):
        p.write_text(
            _header_line() + "\n" + _call_line(line=bad_line) + "\n", encoding="utf-8"
        )
        _, recs = read_trace_file(p)
        with pytest.raises(TraceFormatError):
            list(recs)


def test_non_utf8_trace_file_is_a_format_error(tmp_path: Path) -> None:
    p = tmp_path / "trace.jsonl"
    p.write_bytes(_header_line().encode("utf-16"))
    with pytest.raises(TraceFormatError):
        read_trace_file(p)

    p.write_bytes(_header_line().encode() + b"\n\xff\xfe\n")
    _, recs = read_trace_file(p)
    with pytest.raises(TraceFormatError, match="line 2"):
        list(recs)


def test_deeply_nested_json_is_a_format_error(tmp_path: Path) -> None:
    deep = "[" * 100000 + "]" * 100000
    p = tmp_path / "trace.jsonl"
    p.write_text(deep + "\n", encoding="utf-8")
    with pytest.raises(TraceFormatError):
        read_trace_file(p)

    p.write_text(_header_line() + "\n" + deep + "\n", encoding="utf-8")
    _, recs = read_trace_file(p)
    with pytest.raises(TraceFormatError, match="line 2"):
        list(recs)
