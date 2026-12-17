"""`cgr trace` CLI: ingest summary, multi-format convert sniffing, and error handling."""

from __future__ import annotations

import gzip
import json
from contextlib import contextmanager
from pathlib import Path

import pytest
from click.testing import CliRunner

from codebase_rag import constants as cs
from codebase_rag.trace.cli import cli
from codebase_rag.trace.records import TraceHeader, read_trace_file, write_trace_file

_XDEBUG_TRACE = (
    "Version: 3.5.3\nFile format: 4\nTRACE START [2026-08-14 02:07:42]\n"
    "1\t0\t0\t0.001\t480000\t{main}\t1\t\t/app/main.php\t0\t0\n"
    "2\t1\t0\t0.001\t480000\trun\t1\t\t/app/main.php\t9\t0\n"
    "2\t1\t1\t0.002\t480000\n1\t0\t1\t0.002\t480000\n"
    "TRACE END   [2026-08-14 02:07:42]\n"
)


class _RecordingGraph:
    def __init__(self) -> None:
        self.queries: list[str] = []

    def fetch_all(self, query: str, params=None) -> list[dict]:
        self.queries.append(query)
        return []

    def ensure_relationship_batch(self, *_a, **_kw) -> None:
        raise AssertionError("an empty trace must not write edges")

    def flush_all(self) -> None:
        pass


def test_trace_ingest_cli_summary_and_malformed_trace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    graph = _RecordingGraph()

    @contextmanager
    def _connect(*_args: object, **_kwargs: object):
        yield graph

    monkeypatch.setattr("codebase_rag.cli_runtime.connect_memgraph", _connect)

    trace = tmp_path / "trace.jsonl"
    write_trace_file(
        trace,
        TraceHeader(
            cs.TRACE_FORMAT_VERSION,
            cs.TRACE_LANGUAGE_PYTHON,
            str(tmp_path),
            cs.TRACE_TOOL_NAME,
        ),
        [],
    )
    res = CliRunner().invoke(
        cli, ["ingest", str(trace), "--repo-path", str(repo), "--project-name", "proj"]
    )
    assert res.exit_code == 0
    assert "records:          0" in res.output
    assert "edges written:    0" in res.output
    assert len(graph.queries) == 2

    bad = tmp_path / "bad.jsonl"
    bad.write_text("not a trace\n", encoding="utf-8")
    res_bad = CliRunner().invoke(cli, ["ingest", str(bad), "--repo-path", str(repo)])
    assert res_bad.exit_code == 1
    assert "header" in res_bad.output.lower()


def test_trace_convert_cli_sniffs_formats_and_validates_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner = CliRunner()
    repo = tmp_path / "repo"
    repo.mkdir()

    # V8 cpuprofile conversion + missing --repo-path + malformed JSON + non-UTF-8.
    cpu = tmp_path / "main.cpuprofile"
    cpu.write_text(
        json.dumps(
            {
                "nodes": [
                    {
                        "id": 1,
                        "callFrame": {
                            "functionName": "runAll",
                            "url": (repo / "main.js").as_uri(),
                            "lineNumber": 2,
                            "columnNumber": 0,
                        },
                        "hitCount": 1,
                        "children": [2],
                    },
                    {
                        "id": 2,
                        "callFrame": {
                            "functionName": "helper",
                            "url": (repo / "main.js").as_uri(),
                            "lineNumber": 6,
                            "columnNumber": 0,
                        },
                        "hitCount": 3,
                        "children": [],
                    },
                ],
                "startTime": 0,
                "endTime": 1,
                "samples": [],
                "timeDeltas": [],
            }
        ),
        encoding="utf-8",
    )
    out_cpu = tmp_path / "cpu.jsonl"
    r_cpu = runner.invoke(
        cli,
        [
            "convert",
            str(cpu),
            "--repo-path",
            str(repo),
            "--output",
            str(out_cpu),
            "--workload",
            "suite",
        ],
    )
    assert r_cpu.exit_code == 0
    hdr, recs = read_trace_file(out_cpu)
    (rec,) = list(recs)
    assert hdr.language == cs.TRACE_LANGUAGE_JS
    assert (
        rec.caller.qualname,
        rec.callee.qualname,
        rec.workloads,
    ) == ("runAll", "helper", ("suite",))
    assert runner.invoke(cli, ["convert", str(cpu)]).exit_code == 1

    broken = tmp_path / "broken.cpuprofile"
    broken.write_text("{}", encoding="utf-8")
    assert (
        "cpuprofile"
        in runner.invoke(
            cli, ["convert", str(broken), "--repo-path", str(repo)]
        ).output.lower()
    )
    raw_bad = tmp_path / "invalid.profile"
    raw_bad.write_bytes(b"\xff\xfe\x00\x01")
    assert (
        runner.invoke(
            cli, ["convert", str(raw_bad), "--repo-path", str(repo)]
        ).exit_code
        == 1
    )

    # Speedscope requires non-empty --include and converts cleanly.
    ss = tmp_path / "trace.speedscope.json"
    ss.write_text(
        json.dumps(
            {
                "shared": {
                    "frames": [
                        {"name": "MyApp!MyApp.Program.Main()"},
                        {"name": "MyApp!MyApp.Registry.Handle()"},
                    ]
                },
                "profiles": [{"type": "sampled", "samples": [[0, 1]], "weights": [3]}],
            }
        ),
        encoding="utf-8",
    )
    out_ss = tmp_path / "ss.jsonl"
    assert (
        "--include"
        in runner.invoke(cli, ["convert", str(ss), "--output", str(out_ss)]).output
    )
    assert (
        "--include"
        in runner.invoke(
            cli, ["convert", str(ss), "--include", " , ", "--output", str(out_ss)]
        ).output
    )
    assert (
        runner.invoke(
            cli, ["convert", str(ss), "--include", "MyApp", "--output", str(out_ss)]
        ).exit_code
        == 0
    )
    assert read_trace_file(out_ss)[0].language == cs.TRACE_LANGUAGE_DOTNET

    # Xdebug plain & .xt.gz traces convert without --repo-path; unreadable .xt fails cleanly.
    for name, comp in [
        ("run.xt", False),
        ("run.xt.gz", True),
        ("trace.1234567.xt.gz", True),
    ]:
        xt = tmp_path / name
        data = _XDEBUG_TRACE.encode(cs.ENCODING_UTF8)
        xt.write_bytes(gzip.compress(data) if comp else data)
        out_xt = tmp_path / f"{name}.jsonl"
        assert (
            runner.invoke(cli, ["convert", str(xt), "--output", str(out_xt)]).exit_code
            == 0
        )
        assert read_trace_file(out_xt)[0].tracer == cs.TRACE_TOOL_NAME_XDEBUG

    with monkeypatch.context() as mp:
        mp.setattr(
            "codebase_rag.trace.xdebug.convert_xdebug_trace",
            lambda *a, **kw: (_ for _ in ()).throw(PermissionError("denied")),
        )
        r_perm = runner.invoke(cli, ["convert", str(tmp_path / "run.xt")])
        assert r_perm.exit_code == 1
        assert "denied" in r_perm.output

    # pprof (Go/Rust/unknown language) & .addrs sniffing + error paths.
    pprof = tmp_path / "cpu.pb.gz"
    pprof.write_bytes(gzip.compress(b"\x00"))
    assert "--repo-path" in runner.invoke(cli, ["convert", str(pprof)]).output
    assert (
        "--repo-path"
        in runner.invoke(cli, ["convert", str(pprof), "--language", "rust"]).output
    )
    assert (
        "cobol"
        in runner.invoke(cli, ["convert", str(pprof), "--language", "cobol"]).output
    )

    addrs = tmp_path / "cgr-trace.addrs"
    addrs.write_text("exe /bin/app\nslide 0\nZZZZ 2000 1\n", encoding="utf-8")
    assert "--repo-path" in runner.invoke(cli, ["convert", str(addrs)]).output
    assert (
        runner.invoke(cli, ["convert", str(addrs), "--repo-path", str(repo)]).exit_code
        == 1
    )


def test_convert_command_fails_cleanly_on_deeply_nested_json(tmp_path: Path) -> None:
    profile_path = tmp_path / "deep.json"
    profile_path.write_text("[" * 100000 + "]" * 100000)

    result = CliRunner().invoke(cli, ["convert", str(profile_path)])

    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
