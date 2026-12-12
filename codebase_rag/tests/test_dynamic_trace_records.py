# The trace interchange parser must reject malformed records instead of
# letting corrupted values (bool masquerading as int, non-positive counts)
# flow into graph edge properties (issue #1246).

from __future__ import annotations

import json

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


def _frame(line: object = 3) -> dict[str, object]:
    return {
        cs.TRACE_KEY_PATH: "/repo/pkg/mod.py",
        cs.TRACE_KEY_QUALNAME: "fn",
        cs.TRACE_KEY_LINE: line,
    }


def _write_trace(tmp_path, count: object = 1, line: object = 3):
    header = {
        cs.TRACE_KEY_KIND: cs.TRACE_KIND_HEADER,
        cs.TRACE_KEY_VERSION: cs.TRACE_FORMAT_VERSION,
        cs.TRACE_KEY_LANGUAGE: cs.TRACE_LANGUAGE_PYTHON,
        cs.TRACE_KEY_REPO_ROOT: "/repo",
        cs.TRACE_KEY_TRACER: cs.TRACE_TOOL_NAME,
    }
    record = {
        cs.TRACE_KEY_KIND: cs.TRACE_KIND_CALL,
        cs.TRACE_KEY_CALLER: _frame(),
        cs.TRACE_KEY_CALLEE: _frame(line),
        cs.TRACE_KEY_COUNT: count,
        cs.TRACE_KEY_WORKLOADS: [],
        cs.TRACE_KEY_RECEIVER_TYPES: [],
    }
    trace_path = tmp_path / "trace.jsonl"
    trace_path.write_text(json.dumps(header) + "\n" + json.dumps(record) + "\n")
    return trace_path


def test_valid_record_parses(tmp_path):
    _header, records = read_trace_file(_write_trace(tmp_path))
    assert [r.count for r in records] == [1]


@pytest.mark.parametrize("count", [True, False, 0, -1, "3", None, 1.5])
def test_non_positive_or_non_int_count_is_rejected(tmp_path, count):
    _header, records = read_trace_file(_write_trace(tmp_path, count=count))
    with pytest.raises(TraceFormatError):
        list(records)


@pytest.mark.parametrize("line", [True, -1, "3", None])
def test_bool_or_negative_line_is_rejected(tmp_path, line):
    _header, records = read_trace_file(_write_trace(tmp_path, line=line))
    with pytest.raises(TraceFormatError):
        list(records)


def _write_raw(tmp_path, *lines: str):
    trace_path = tmp_path / "trace.jsonl"
    trace_path.write_text("\n".join(lines) + "\n")
    return trace_path


def _header_line(**overrides) -> str:
    header = {
        cs.TRACE_KEY_KIND: cs.TRACE_KIND_HEADER,
        cs.TRACE_KEY_VERSION: cs.TRACE_FORMAT_VERSION,
        cs.TRACE_KEY_LANGUAGE: cs.TRACE_LANGUAGE_PYTHON,
        cs.TRACE_KEY_REPO_ROOT: "/repo",
        cs.TRACE_KEY_TRACER: cs.TRACE_TOOL_NAME,
    }
    header.update(overrides)
    return json.dumps(header)


def test_empty_file_is_rejected(tmp_path):
    trace_path = tmp_path / "trace.jsonl"
    trace_path.write_text("")

    with pytest.raises(TraceFormatError):
        read_trace_file(trace_path)


@pytest.mark.parametrize(
    "first_line",
    [
        "not json at all",
        json.dumps({"kind": "call"}),
        json.dumps([1, 2, 3]),
    ],
)
def test_malformed_header_is_rejected(tmp_path, first_line):
    trace_path = _write_raw(tmp_path, first_line)
    with pytest.raises(TraceFormatError):
        read_trace_file(trace_path)


def test_unsupported_version_is_rejected(tmp_path):
    trace_path = _write_raw(
        tmp_path, _header_line(**{cs.TRACE_KEY_VERSION: cs.TRACE_FORMAT_VERSION + 1})
    )

    with pytest.raises(TraceFormatError) as excinfo:
        read_trace_file(trace_path)
    assert str(cs.TRACE_FORMAT_VERSION + 1) in str(excinfo.value)


def test_non_string_header_field_is_rejected(tmp_path):
    trace_path = _write_raw(tmp_path, _header_line(**{cs.TRACE_KEY_LANGUAGE: 7}))
    with pytest.raises(TraceFormatError):
        read_trace_file(trace_path)


@pytest.mark.parametrize("record_line", ["{broken", "42", json.dumps({"kind": "call"})])
def test_malformed_record_line_is_rejected(tmp_path, record_line):
    _header, records = read_trace_file(
        _write_raw(tmp_path, _header_line(), record_line)
    )

    with pytest.raises(TraceFormatError) as excinfo:
        list(records)
    assert "line 2" in str(excinfo.value)


def test_blank_lines_are_skipped(tmp_path):
    trace_path = _write_raw(tmp_path, _header_line(), "")

    _header, records = read_trace_file(trace_path)

    assert list(records) == []


@pytest.mark.parametrize("sampled", [True, False])
def test_sampled_flag_round_trips(tmp_path, sampled):
    trace_path = tmp_path / "trace.jsonl"
    header = TraceHeader(
        version=cs.TRACE_FORMAT_VERSION,
        language=cs.TRACE_LANGUAGE_GO,
        repo_root="/repo",
        tracer=cs.TRACE_TOOL_NAME_PPROF,
        sampled=sampled,
    )
    record = CallRecord(
        caller=FramePoint(path="/repo/a.go", qualname="a", line=1),
        callee=FramePoint(path="/repo/b.go", qualname="b", line=2),
        count=1,
        workloads=(),
        receiver_types=(),
    )
    write_trace_file(trace_path, header, [record])
    parsed, _records = read_trace_file(trace_path)
    assert parsed.sampled is sampled


def test_header_without_sampled_key_reads_as_exact(tmp_path):
    # Pre-flag trace files omit `sampled`; they must remain readable and be
    # treated as exact rather than rejected.
    trace_path = _write_raw(tmp_path, _header_line())
    header, _records = read_trace_file(trace_path)
    assert header.sampled is False


@pytest.mark.parametrize("sampled", ["true", 1, 0, None])
def test_non_bool_sampled_is_rejected(tmp_path, sampled):
    trace_path = _write_raw(tmp_path, _header_line(**{cs.TRACE_KEY_SAMPLED: sampled}))
    with pytest.raises(TraceFormatError):
        read_trace_file(trace_path)


def test_lua_language_tag_constant():
    # The Lua tracer's subprocess tests skip without an interpreter, and a
    # module-level constant only executes at import (before this test runs), so
    # reload the module here to record the definition line under coverage.
    import importlib

    from codebase_rag.constants import trace as trace_constants

    importlib.reload(trace_constants)
    assert trace_constants.TRACE_LANGUAGE_LUA == "lua"
    assert trace_constants.TRACE_LANGUAGE_GO == "go"
    assert trace_constants.TRACE_LANGUAGE_DART == "dart"
    assert trace_constants.TRACE_LANGUAGE_RUST == "rust"
    assert trace_constants.TRACE_LANGUAGE_CPP == "cpp"


def test_non_utf8_trace_file_is_a_format_error(tmp_path):
    trace_path = tmp_path / "trace.jsonl"
    trace_path.write_bytes(_header_line().encode("utf-16"))

    with pytest.raises(TraceFormatError):
        read_trace_file(trace_path)


def test_non_utf8_record_line_is_a_format_error(tmp_path):
    trace_path = tmp_path / "trace.jsonl"
    trace_path.write_bytes(_header_line().encode() + b"\n\xff\xfe\n")

    _header, records = read_trace_file(trace_path)

    with pytest.raises(TraceFormatError) as excinfo:
        list(records)
    assert "line 2" in str(excinfo.value)


def test_deeply_nested_header_is_a_format_error(tmp_path):
    trace_path = _write_raw(tmp_path, "[" * 100000 + "]" * 100000)

    with pytest.raises(TraceFormatError):
        read_trace_file(trace_path)


def test_deeply_nested_record_line_is_a_format_error(tmp_path):
    _header, records = read_trace_file(
        _write_raw(tmp_path, _header_line(), "[" * 100000 + "]" * 100000)
    )

    with pytest.raises(TraceFormatError) as excinfo:
        list(records)
    assert "line 2" in str(excinfo.value)
