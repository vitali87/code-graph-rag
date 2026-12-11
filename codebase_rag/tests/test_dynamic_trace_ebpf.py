"""eBPF pprof conversion (native, Python, JVM), path-map security, HTTP pull, and ingest."""

from __future__ import annotations

import contextlib
import gzip
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from click.testing import CliRunner
from loguru import logger

from codebase_rag import constants as cs
from codebase_rag.cypher_queries import (
    CYPHER_TRACE_CALLABLES,
)
from codebase_rag.trace import cli as cli_mod
from codebase_rag.trace.ebpf_pprof import (
    _jvm_source_stem,
    _jvm_symbol_parts,
    _prefix_matches,
    _reanchor,
    convert_ebpf_pprof,
)
from codebase_rag.trace.ingest import ingest_trace
from codebase_rag.trace.records import TraceFormatError, read_trace_file


def _varint(value: int) -> bytes:
    out = bytearray()
    while True:
        bits = value & 0x7F
        value >>= 7
        out.append(bits | 0x80 if value else bits)
        if not value:
            return bytes(out)


def _uint(field: int, value: int) -> bytes:
    return _varint(field << 3) + _varint(value)


def _msg(field: int, payload: bytes) -> bytes:
    return _varint((field << 3) | 2) + _varint(len(payload)) + payload


def _string(value: str) -> bytes:
    return _msg(6, value.encode())


def _function(fid: int, name: int, filename: int, start_line: int) -> bytes:
    return _msg(
        5, _uint(1, fid) + _uint(2, name) + _uint(4, filename) + _uint(5, start_line)
    )


def _mapping(mid: int, filename: int, build_id: int) -> bytes:
    return _msg(3, _uint(1, mid) + _uint(5, filename) + _uint(6, build_id))


def _location(lid: int, mapping_id: int, entries: list[tuple[int, int]]) -> bytes:
    payload = _uint(1, lid) + _uint(2, mapping_id)
    for fid, line in entries:
        payload += _msg(4, _uint(1, fid) + _uint(2, line))
    return _msg(4, payload)


def _label(key: int, value: int) -> bytes:
    return _msg(3, _uint(1, key) + _uint(2, value))


def _sample(location_ids: list[int], value: int, labels: list[bytes]) -> bytes:
    return _msg(
        2,
        b"".join(_uint(1, lid) for lid in location_ids)
        + _uint(2, value)
        + b"".join(labels),
    )


def _native_profile_bytes() -> bytes:
    s = {
        "": 0,
        "main.handle": 1,
        "main.greet": 2,
        "/build/src/app/service.go": 3,
        "abc123": 4,
        "/app/service": 5,
        "libc_internal": 6,
        "/usr/lib/libc.so": 7,
        "libc": 8,
        "endpoint": 9,
        "/api/greet": 10,
        "service": 11,
        "checkout": 12,
    }
    return (
        b"".join(_string(k) for k in s)
        + _function(1, s["main.handle"], s["/build/src/app/service.go"], 10)
        + _function(2, s["main.greet"], s["/build/src/app/service.go"], 20)
        + _function(3, s["libc_internal"], s["/usr/lib/libc.so"], 1)
        + _mapping(1, s["/app/service"], s["abc123"])
        + _mapping(2, s["/usr/lib/libc.so"], s["libc"])
        + _location(1, 1, [(1, 12)])
        + _location(2, 1, [(2, 22)])
        + _location(3, 2, [(3, 5)])
        + _location(4, 1, [])
        + _sample(
            [2, 3, 1],
            7,
            [
                _label(s["endpoint"], s["/api/greet"]),
                _label(s["service"], s["checkout"]),
            ],
        )
        + _sample(
            [4, 1],
            3,
            [
                _label(s["endpoint"], s["/api/greet"]),
                _label(s["service"], s["checkout"]),
            ],
        )
    )


def _py_profile_bytes(src_abs: str) -> bytes:
    strings = [
        "",
        "py::Service.handle_request",
        "leaf_compute",
        "<module>",
        "_find_and_load",
        src_abs,
        "<frozen importlib._bootstrap>",
        "endpoint",
        "/api/checkout",
        "/opt/py/interp",
    ]
    idx = {s: i for i, s in enumerate(strings)}
    return (
        b"".join(_string(s) for s in strings)
        + _function(1, idx["py::Service.handle_request"], idx[src_abs], 12)
        + _function(2, idx["leaf_compute"], idx[src_abs], 4)
        + _function(3, idx["<module>"], idx[src_abs], 1)
        + _function(4, idx["_find_and_load"], idx["<frozen importlib._bootstrap>"], 900)
        + _mapping(1, idx["/opt/py/interp"], 0)
        + _location(1, 1, [(1, 14)])
        + _location(2, 1, [(2, 5)])
        + _location(3, 1, [(3, 25)])
        + _location(4, 1, [(4, 950)])
        + _sample([2, 4, 1, 3], 9, [_label(idx["endpoint"], idx["/api/checkout"])])
    )


def _jvm_profile_bytes() -> bytes:
    strings = [
        "",
        "long workload.Service$Inner.spin(workload.Service, int)",
        "long workload.Service.handleRequest(int)",
        "long workload.Service.leafCompute(int)",
        "int java.lang.Object.hashCode()",
        "Interpreter",
        "void workload.Service$$Lambda$1/0x00007d62f8000c20.run()",
        "Service.java",
        "[anon:jit]",
    ]
    return (
        b"".join(_string(s) for s in strings)
        + _function(1, 1, 0, 0)
        + _function(2, 2, 7, 6)
        + _function(3, 3, 0, 0)
        + _function(4, 4, 0, 0)
        + _function(5, 5, 0, 0)
        + _function(6, 6, 0, 0)
        + _mapping(1, 8, 0)
        + _location(1, 1, [(1, 0)])
        + _location(2, 1, [(2, 9)])
        + _location(3, 1, [(3, 0)])
        + _location(4, 1, [(4, 0)])
        + _location(5, 1, [(5, 0)])
        + _location(6, 1, [(6, 0)])
        + _sample([3, 4, 2, 5, 1], 11, [])
        + _sample([6, 1], 2, [])
    )


class _FakeGraph:
    def __init__(self, callable_rows: list[dict]) -> None:
        self._callable_rows = callable_rows
        self.edges: list[tuple[str, str, dict]] = []

    def fetch_all(self, query: str, params=None) -> list[dict]:
        return self._callable_rows if query == CYPHER_TRACE_CALLABLES else []

    def ensure_relationship_batch(
        self, from_spec, rel_type, to_spec, properties=None
    ) -> None:
        self.edges.append((from_spec[2], to_spec[2], properties or {}))

    def flush_all(self) -> None:
        return None


@contextlib.contextmanager
def _pprof_server(payload: bytes, require_auth: str | None = None):
    class _H(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            if require_auth and self.headers.get("Authorization") != require_auth:
                self.send_response(401)
                self.end_headers()
                return
            self.send_response(200)
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *_a):
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _H)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/profile.pb.gz"
    finally:
        server.shutdown()


def test_native_ebpf_conversion_filtering_and_path_traversal_guards(
    tmp_path: Path,
) -> None:
    profile = tmp_path / "cpu.pb.gz"
    profile.write_bytes(gzip.compress(_native_profile_bytes()))
    out = tmp_path / "trace.jsonl"
    pmap = [("/build/src/", tmp_path.as_posix() + "/src/")]

    # Re-anchoring, libc seen-through edge, workload label, and unsymbolised location count.
    msgs: list[str] = []
    sink = logger.add(msgs.append, level="INFO", format="{message}")
    try:
        count = convert_ebpf_pprof(
            profile,
            repo_root=tmp_path,
            output=out,
            path_map=pmap,
            build_id="abc123",
            workload_label="endpoint",
        )
    finally:
        logger.remove(sink)
    hdr, recs = read_trace_file(out)
    recs = list(recs)
    assert (
        hdr.language == cs.TRACE_LANGUAGE_GO
        and hdr.sampled is True
        and count == len(recs) == 1
    )
    assert (
        recs[0].caller.qualname,
        recs[0].callee.qualname,
        recs[0].count,
        recs[0].workloads,
    ) == ("handle", "greet", 7, ("/api/greet",))
    assert recs[0].caller.path == (tmp_path / "src/app/service.go").as_posix()
    assert "eBPF symbolisation: 1 unsymbolised locations" in "\n".join(
        msgs
    ) and "unsymbolised[/app/service]=1" in "\n".join(msgs)

    # Fallback workload, non-matching service filter, and unmapped build paths.
    convert_ebpf_pprof(
        profile,
        repo_root=tmp_path,
        output=out,
        path_map=pmap,
        build_id="abc123",
        workload="prod-overlay",
    )
    assert list(read_trace_file(out)[1])[0].workloads == ("prod-overlay",)
    assert (
        convert_ebpf_pprof(
            profile,
            repo_root=tmp_path,
            output=out,
            path_map=pmap,
            build_id="abc123",
            service=("service", "billing"),
        )
        == 0
    )
    assert (
        convert_ebpf_pprof(
            profile, repo_root=tmp_path, output=out, path_map=[], build_id="abc123"
        )
        == 0
    )

    # Component boundary check & `..` traversal rejection.
    assert _prefix_matches("/build/src/app.go", "/build/src") and not _prefix_matches(
        "/build/src-other/app.go", "/build/src"
    )
    assert (
        _reanchor("/build/src-other/app.go", [("/build/src", "/repo/src")])
        == "/build/src-other/app.go"
    )

    esc_prof = tmp_path / "esc.pb.gz"
    esc_prof.write_bytes(
        gzip.compress(
            b"".join(
                _string(x)
                for x in [
                    "",
                    "main.caller",
                    "main.callee",
                    "/build/src/caller.go",
                    "/build/src/../../outside.go",
                    "/svc",
                    "bid",
                ]
            )
            + _function(1, 1, 3, 10)
            + _function(2, 2, 4, 20)
            + _mapping(1, 5, 6)
            + _location(1, 1, [(1, 12)])
            + _location(2, 1, [(2, 22)])
            + _sample([2, 1], 5, [])
        )
    )
    assert (
        convert_ebpf_pprof(esc_prof, repo_root=tmp_path, output=out, path_map=pmap) == 0
    )

    # Unsupported language & malformed profile raise TraceFormatError.
    with pytest.raises(TraceFormatError):
        convert_ebpf_pprof(profile, repo_root=tmp_path, output=out, language="cobol")
    bad = tmp_path / "broken.pb.gz"
    bad.write_bytes(gzip.compress(b"not a pprof"))
    with pytest.raises(TraceFormatError):
        convert_ebpf_pprof(bad, repo_root=tmp_path, output=out)


def test_ebpf_cli_convert_and_pull_http_security(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner = CliRunner()
    payload = gzip.compress(_native_profile_bytes())
    profile = tmp_path / "cpu.pb.gz"
    profile.write_bytes(payload)
    out = tmp_path / "trace.jsonl"
    pmap = f"/build/src/={tmp_path.as_posix()}/src/"

    res = runner.invoke(
        cli_mod.cli,
        [
            "convert",
            str(profile),
            "--format",
            "ebpf",
            "--repo-path",
            str(tmp_path),
            "-o",
            str(out),
            "--path-map",
            pmap,
            "--build-id",
            "abc123",
            "--label",
            "endpoint",
        ],
    )
    assert res.exit_code == 0 and ("handle", "greet") in {
        (r.caller.qualname, r.callee.qualname) for r in read_trace_file(out)[1]
    }

    # CLI validation errors.
    for args, expected in [
        (
            ["convert", str(profile), "--format", "perf", "--repo-path", str(tmp_path)],
            "Unknown --format",
        ),
        (
            [
                "convert",
                str(profile),
                "--format",
                "ebpf",
                "--repo-path",
                str(tmp_path),
                "--path-map",
                "no-equals",
            ],
            "Invalid --path-map",
        ),
        (
            [
                "convert",
                str(profile),
                "--format",
                "ebpf",
                "--repo-path",
                str(tmp_path),
                "--path-map",
                "=val",
            ],
            "path-map",
        ),
        (
            [
                "convert",
                str(profile),
                "--format",
                "ebpf",
                "--repo-path",
                str(tmp_path),
                "--service",
                "=val",
            ],
            "service",
        ),
        (
            ["pull", "file:///etc/passwd", "--repo-path", str(tmp_path)],
            "Unsupported URL",
        ),
        (
            [
                "pull",
                "http://127.0.0.1:1/x",
                "--repo-path",
                str(tmp_path),
                "--timeout",
                "5",
            ],
            "Could not download",
        ),
        (
            [
                "pull",
                "http://127.0.0.1:1/x",
                "--repo-path",
                str(tmp_path),
                "-o",
                str(out),
                "--save",
                str(out),
            ],
            "--save and --output",
        ),
    ]:
        r = runner.invoke(cli_mod.cli, args)
        assert r.exit_code == 1 and expected in r.output

    # `pull` downloads with auth, saves profile, enforces size cap, and strips credentials across redirects.
    saved = tmp_path / "prod.pb.gz"
    with _pprof_server(payload, require_auth="Bearer tok") as url:
        r = runner.invoke(
            cli_mod.cli,
            [
                "pull",
                url,
                "--repo-path",
                str(tmp_path),
                "-o",
                str(out),
                "--save",
                str(saved),
                "--path-map",
                pmap,
                "--build-id",
                "abc123",
                "--header",
                "Authorization=Bearer tok",
            ],
        )
        assert r.exit_code == 0 and saved.is_file()
        with monkeypatch.context() as mp:
            mp.setattr(cli_mod, "_MAX_PROFILE_BYTES", 16)
            with pytest.raises(cli_mod._ConvertUsageError):
                cli_mod._download_pprof(url, ("Authorization=Bearer tok",), 10.0)

    received: dict[str, str | None] = {}

    class _Target(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            received["auth"] = self.headers.get("Authorization")
            received["apikey"] = self.headers.get("X-Api-Key")
            self.send_response(200)
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *_a):
            return

    target = ThreadingHTTPServer(("127.0.0.1", 0), _Target)
    threading.Thread(target=target.serve_forever, daemon=True).start()
    target_url = f"http://127.0.0.1:{target.server_address[1]}/target.pb.gz"

    class _Redirect(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            self.send_response(302)
            self.send_header("Location", target_url)
            self.end_headers()

        def log_message(self, *_a):
            return

    redir = ThreadingHTTPServer(("127.0.0.1", 0), _Redirect)
    threading.Thread(target=redir.serve_forever, daemon=True).start()
    try:
        data = cli_mod._download_pprof(
            f"http://127.0.0.1:{redir.server_address[1]}/start",
            ("Authorization=Bearer secret", "X-Api-Key=vendor-token"),
            10.0,
        )
    finally:
        target.shutdown()
        redir.shutdown()
    assert data == payload and received == {"auth": None, "apikey": None}


def test_interpreted_python_ebpf_frames_and_ingest(tmp_path: Path) -> None:
    src = tmp_path / "app" / "service.py"
    src.parent.mkdir(parents=True)
    src.write_text("x = 1\n", encoding="utf-8")
    profile = tmp_path / "py.pb.gz"
    profile.write_bytes(gzip.compress(_py_profile_bytes(src.as_posix())))
    out = tmp_path / "py_trace.jsonl"

    msgs: list[str] = []
    sink = logger.add(msgs.append, level="INFO", format="{message}")
    try:
        count = convert_ebpf_pprof(
            profile,
            repo_root=tmp_path,
            output=out,
            language=cs.TRACE_LANGUAGE_PYTHON,
            build_id="native-only-xyz",
        )
    finally:
        logger.remove(sink)
    hdr, recs = read_trace_file(out)
    recs = list(recs)
    assert (
        hdr.language == cs.TRACE_LANGUAGE_PYTHON
        and hdr.sampled is True
        and hdr.tracer == cs.TRACE_TOOL_NAME_EBPF
        and count == 2
    )
    edges = {(r.caller.qualname, r.callee.qualname): (r.caller, r.callee) for r in recs}
    assert set(edges) == {
        ("<module>", "Service.handle_request"),
        ("Service.handle_request", "leaf_compute"),
    }
    assert edges[("<module>", "Service.handle_request")][1].line == 12
    assert edges[("Service.handle_request", "leaf_compute")][1].line == 4
    assert any("unmapped build paths" in m for m in msgs)

    project = "svc__deadbeef"
    callables = [
        {
            cs.KEY_LABEL: cs.NodeLabel.MODULE,
            cs.KEY_QUALIFIED_NAME: f"{project}.app.service",
            cs.KEY_PATH: "app/service.py",
            cs.KEY_START_LINE: None,
            cs.KEY_END_LINE: None,
        },
        {
            cs.KEY_LABEL: cs.NodeLabel.METHOD,
            cs.KEY_QUALIFIED_NAME: f"{project}.app.service.Service.handle_request",
            cs.KEY_PATH: "app/service.py",
            cs.KEY_START_LINE: 12,
            cs.KEY_END_LINE: 18,
        },
        {
            cs.KEY_LABEL: cs.NodeLabel.FUNCTION,
            cs.KEY_QUALIFIED_NAME: f"{project}.app.service.leaf_compute",
            cs.KEY_PATH: "app/service.py",
            cs.KEY_START_LINE: 4,
            cs.KEY_END_LINE: 6,
        },
    ]
    graph = _FakeGraph(callables)
    summary = ingest_trace(out, graph, tmp_path, project)
    assert summary.unresolved == 0 and all(
        p[cs.TRACE_PROP_SAMPLED] for _, _, p in graph.edges
    )
    assert {(f, t) for f, t, _ in graph.edges} == {
        (f"{project}.app.service", f"{project}.app.service.Service.handle_request"),
        (
            f"{project}.app.service.Service.handle_request",
            f"{project}.app.service.leaf_compute",
        ),
    }


def test_jvm_ebpf_frames_grammar_scala_ambiguity_and_ingest(tmp_path: Path) -> None:
    # Symbol grammar checks.
    assert _jvm_symbol_parts("void workload.Service.<init>()") == (
        "workload",
        "Service",
        "<init>",
    )
    assert _jvm_symbol_parts("long demo.Util$.free(int)") == ("demo", "Util$", "free")
    assert _jvm_source_stem("demo", "Util$") == "demo/Util"
    assert _jvm_symbol_parts(
        "void workload.Service$$Lambda$1.0x00007d62f8000c20.run()"
    ) == ("workload", "Service$$Lambda$1", "run")
    assert (
        _jvm_symbol_parts("int Main.run()") == ("", "Main", "run")
        and _jvm_source_stem("", "Main") == "Main"
    )
    assert all(
        _jvm_symbol_parts(x) is None
        for x in (
            "Interpreter",
            "StubRoutines (1)",
            "JavaCalls::call_helper(JavaValue*)",
        )
    )

    # Java conversion + ingest.
    java_repo = tmp_path / "java_repo"
    java_src = java_repo / "src/main/java/workload/Service.java"
    java_src.parent.mkdir(parents=True)
    java_src.write_text("class Service {}\n", encoding="utf-8")
    prof = java_repo / "jvm.pb.gz"
    prof.write_bytes(gzip.compress(_jvm_profile_bytes()))
    out = java_repo / "trace.jsonl"
    count = convert_ebpf_pprof(
        prof, repo_root=java_repo, output=out, language=cs.TRACE_LANGUAGE_JVM
    )
    hdr, recs = read_trace_file(out)
    recs = list(recs)
    assert hdr.language == cs.TRACE_LANGUAGE_JVM and count == 3
    edges = {(r.caller.qualname, r.callee.qualname): (r.caller, r.callee) for r in recs}
    assert set(edges) == {
        ("Service$Inner.spin", "Service.handleRequest"),
        ("Service.handleRequest", "Service.leafCompute"),
        ("Service$Inner.spin", "Service$$Lambda$1.run"),
    }
    assert edges[("Service$Inner.spin", "Service.handleRequest")][1].line == 6

    project = "svc__cafebabe"
    mod = f"{project}.src.main.java.workload.Service"
    node_path = "src/main/java/workload/Service.java"
    graph = _FakeGraph(
        [
            {
                cs.KEY_LABEL: cs.NodeLabel.METHOD,
                cs.KEY_QUALIFIED_NAME: f"{mod}.Service.Inner.spin(Service, int)",
                cs.KEY_PATH: node_path,
                cs.KEY_START_LINE: 24,
                cs.KEY_END_LINE: 31,
            },
            {
                cs.KEY_LABEL: cs.NodeLabel.METHOD,
                cs.KEY_QUALIFIED_NAME: f"{mod}.Service.handleRequest(int)",
                cs.KEY_PATH: node_path,
                cs.KEY_START_LINE: 6,
                cs.KEY_END_LINE: 14,
            },
            {
                cs.KEY_LABEL: cs.NodeLabel.METHOD,
                cs.KEY_QUALIFIED_NAME: f"{mod}.Service.leafCompute(int)",
                cs.KEY_PATH: node_path,
                cs.KEY_START_LINE: 16,
                cs.KEY_END_LINE: 22,
            },
        ]
    )
    summary = ingest_trace(out, graph, java_repo, project)
    assert summary.unresolved == 1 and {(f, t) for f, t, _ in graph.edges} == {
        (
            f"{mod}.Service.Inner.spin(Service, int)",
            f"{mod}.Service.handleRequest(int)",
        ),
        (f"{mod}.Service.handleRequest(int)", f"{mod}.Service.leafCompute(int)"),
    }

    # Scala-only attribution; Java + Scala stem collision is ambiguous (unmapped).
    scala_repo = tmp_path / "scala_repo"
    scala_src = scala_repo / "src/main/scala/workload/Service.scala"
    scala_src.parent.mkdir(parents=True)
    scala_src.write_text("class Service\n", encoding="utf-8")
    s_out = scala_repo / "trace.jsonl"
    convert_ebpf_pprof(
        prof, repo_root=scala_repo, output=s_out, language=cs.TRACE_LANGUAGE_JVM
    )
    s_recs = list(read_trace_file(s_out)[1])
    assert {r.caller.path for r in s_recs} | {r.callee.path for r in s_recs} == {
        "workload/Service.scala"
    }

    both_java = scala_repo / "src/main/java/workload/Service.java"
    both_java.parent.mkdir(parents=True)
    both_java.write_text("class Service {}\n", encoding="utf-8")
    msgs: list[str] = []
    sink = logger.add(msgs.append, level="INFO", format="{message}")
    try:
        assert (
            convert_ebpf_pprof(
                prof, repo_root=scala_repo, output=s_out, language=cs.TRACE_LANGUAGE_JVM
            )
            == 0
        )
    finally:
        logger.remove(sink)
    assert any(cs.TRACE_MSG_EBPF_UNMAPPED.format(count=6, paths=3) in m for m in msgs)
