"""V8 .cpuprofile conversion, URL/UNC path handling, validation, and containment security."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag.trace.cpuprofile import _url_to_path, convert_cpuprofile
from codebase_rag.trace.records import TraceFormatError, read_trace_file
from codebase_rag.trace.sourcemap import SourceMapIndex


def _frame(function_name: str, url: str, line: int) -> dict:
    return {
        "functionName": function_name,
        "scriptId": "1",
        "url": url,
        "lineNumber": line,
        "columnNumber": 0,
    }


def _node(node_id: int, frame: dict, children=(), hit_count: int = 0) -> dict:
    return {
        "id": node_id,
        "callFrame": frame,
        "hitCount": hit_count,
        "children": list(children),
    }


def _profile(root: Path, dependency_directory: str = "node_modules") -> dict:
    main = (root / "main.js").as_uri()
    registry = (root / "src" / "registry.js").as_uri()
    vendored = (root / dependency_directory / "lib" / "index.js").as_uri()
    return {
        "nodes": [
            _node(1, _frame("(root)", "", 0), children=[2]),
            _node(2, _frame("", main, 0), children=[3], hit_count=1),
            _node(3, _frame("runAll", main, 2), children=[4, 6, 8], hit_count=2),
            _node(4, _frame("handle", registry, 6), children=[5], hit_count=3),
            _node(5, _frame("greet", registry, 10), hit_count=7),
            _node(6, _frame("forEach", "node:internal/per_context", 40), children=[7]),
            _node(7, _frame("callback", main, 8), hit_count=4),
            _node(8, _frame("vendored", vendored, 1), hit_count=9),
        ],
        "startTime": 0,
        "endTime": 1000,
        "samples": [],
        "timeDeltas": [],
    }


def _convert_raw(
    tmp_path: Path,
    profile: dict,
    repo_root: Path | None = None,
    workload: str | None = None,
) -> int:
    p = tmp_path / "raw.cpuprofile"
    p.write_text(json.dumps(profile), encoding="utf-8")
    return convert_cpuprofile(
        p,
        repo_root=repo_root or tmp_path,
        output=tmp_path / "out.jsonl",
        workload=workload,
    )


def test_cpuprofile_edges_counts_filtering_deep_trees_and_case_rules(
    tmp_path: Path,
) -> None:
    count = _convert_raw(tmp_path, _profile(tmp_path), workload="suite")
    hdr, recs = read_trace_file(tmp_path / "out.jsonl")
    recs = list(recs)
    assert (
        hdr.language == cs.TRACE_LANGUAGE_JS
        and hdr.repo_root == str(tmp_path)
        and count == len(recs)
    )
    edges = {(r.caller.qualname, r.callee.qualname): r for r in recs}

    # 1-based lines, subtree counts, module toplevel, walked-through node:internal, excluded node_modules, workload.
    assert (
        edges[("handle", "greet")].caller.line,
        edges[("handle", "greet")].callee.line,
    ) == (7, 11)
    assert (edges[("runAll", "handle")].count, edges[("handle", "greet")].count) == (
        10,
        7,
    )
    assert (cs.TRACE_QUALNAME_MODULE, "runAll") in edges and (
        "runAll",
        "callback",
    ) in edges
    assert not any("forEach" in e for e in edges)
    assert all(
        r.workloads == ("suite",)
        and "node_modules" not in r.caller.path
        and "node_modules" not in r.callee.path
        for r in recs
    )

    # HTTP/remote frames are walked through without becoming endpoints.
    local_url = (tmp_path / "main.js").as_uri()
    assert (
        _convert_raw(
            tmp_path,
            {
                "nodes": [
                    _node(1, _frame("caller", local_url, 1), children=[2]),
                    _node(
                        2,
                        _frame("remote", "https://example.invalid/main.js", 1),
                        children=[3],
                    ),
                    _node(3, _frame("callee", local_url, 5), hit_count=3),
                ]
            },
        )
        == 1
    )
    assert [
        (r.caller.qualname, r.callee.qualname)
        for r in read_trace_file(tmp_path / "out.jsonl")[1]
    ] == [("caller", "callee")]

    # Dependency directory case rules follow platform; POSIX repo root is case-sensitive.
    for directory, excluded_on_posix in [
        ("node_modules", True),
        ("NODE_MODULES", False),
        ("site-packages", True),
        (".venv", True),
        (".VENV", False),
    ]:
        _convert_raw(tmp_path, _profile(tmp_path, directory))
        found = {
            (r.caller.qualname, r.callee.qualname)
            for r in read_trace_file(tmp_path / "out.jsonl")[1]
        }
        assert (("runAll", "vendored") in found) is (
            os.name != "nt" and not excluded_on_posix
        )

    if os.name != "nt":
        case_repo = tmp_path / "project"
        case_repo.mkdir()
        assert (
            _convert_raw(tmp_path, _profile(tmp_path / "PROJECT"), repo_root=case_repo)
            == 0
        )

    # Deep 5000-node tree converts iteratively without hitting RecursionError.
    depth = 5000
    nodes = [
        _node(i, _frame(f"f{i}", local_url, i), children=[i + 1], hit_count=1)
        for i in range(1, depth)
    ]
    nodes.append(_node(depth, _frame(f"f{depth}", local_url, depth), hit_count=1))
    assert (
        _convert_raw(tmp_path, {"nodes": nodes, "samples": [], "timeDeltas": []})
        == depth - 1
    )


def test_cpuprofile_url_decoding_and_validation_errors(tmp_path: Path) -> None:
    for url, expected in [
        ("file:///C:/repo/main.js", "C:/repo/main.js"),
        ("file:///repo/my%20dir/main.js", "/repo/my dir/main.js"),
        ("file://nas/share/my%20repo/main.js", "//nas/share/my repo/main.js"),
        (
            "file://nas/share/%E4%BD%A0%E5%A5%BD%20repo/main.js",
            "//nas/share/你好 repo/main.js",
        ),
        ("file:////nas/share/my%20repo/main.js", "//nas/share/my repo/main.js"),
        ("file://localhost/C:/repo/main.js", "C:/repo/main.js"),
        ("file://LOCALHOST/repo/main.js", "/repo/main.js"),
        ((tmp_path / "main.js").as_uri(), (tmp_path / "main.js").as_posix()),
    ]:
        assert _url_to_path(url) == expected

    bad_json = tmp_path / "bad.cpuprofile"
    bad_json.write_text("{invalid", encoding="utf-8")
    with pytest.raises(ValueError):
        convert_cpuprofile(bad_json, repo_root=tmp_path, output=tmp_path / "out.jsonl")

    url = (tmp_path / "main.js").as_uri()
    for bad_profile in [
        {},
        {"nodes": [_node(1, _frame("(root)", "", 0), children=[99])]},
        {
            "nodes": [
                _node(1, _frame("a", url, 1), children=[2]),
                _node(2, _frame("b", url, 2), children=[1]),
            ]
        },
        {"nodes": ["not-an-object"]},
        {"nodes": [{"id": 1, "callFrame": _frame("a", "", 0), "children": 3}]},
        {"nodes": [_node(1, _frame("(root)", "", 0)), _node(1, _frame("dup", "", 0))]},
        {"nodes": [{"id": 1, "callFrame": _frame("a", "", 0), "children": ["x"]}]},
    ]:
        with pytest.raises(ValueError):
            _convert_raw(tmp_path, bad_profile)


def test_cpuprofile_containment_size_cap_and_fifo_security(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "app.ts").write_text("export const x = 1;\n", encoding="utf-8")
    outside = tmp_path / "outside"
    outside.mkdir()
    evil_js = outside / "evil.js"
    evil_js.write_text(
        "console.log(1)\n//# sourceMappingURL=evil.js.map\n", encoding="utf-8"
    )
    (outside / "evil.js.map").write_text(
        json.dumps(
            {
                "version": 3,
                "sources": [(repo / "src" / "app.ts").as_posix()],
                "names": [],
                "mappings": "AAAA",
            }
        ),
        encoding="utf-8",
    )

    seen: list[str] = []
    orig = SourceMapIndex.remap_detailed
    monkeypatch.setattr(
        SourceMapIndex,
        "remap_detailed",
        lambda self, p, ln, c: (seen.append(p), orig(self, p, ln, c))[1],
    )
    traversal_url = f"file://{repo.resolve().as_posix()}/dist/../../outside/evil.js"
    attack = {
        "nodes": [
            _node(1, _frame("root", evil_js.as_uri(), 0), children=[2]),
            _node(2, _frame("trav", traversal_url, 0), children=[3]),
            _node(
                3,
                _frame("unc", "file://attacker.invalid/share/evil.js", 0),
                hit_count=5,
            ),
        ]
    }
    assert _convert_raw(tmp_path, attack, repo_root=repo) == 0 and seen == []

    # Oversized profile and POSIX FIFO are refused.
    with monkeypatch.context() as mp:
        mp.setattr(cs, "TRACE_MAX_DECOMPRESSED_BYTES", 64)
        big = tmp_path / "big.cpuprofile"
        big.write_text("{" + " " * 128 + "}", encoding="utf-8")
        with pytest.raises(TraceFormatError, match="exceeds the"):
            convert_cpuprofile(big, repo, tmp_path / "out.jsonl")

    if os.name != "nt":
        fifo = tmp_path / "pipe.cpuprofile"
        os.mkfifo(fifo)
        with pytest.raises(TraceFormatError, match="not a regular file"):
            convert_cpuprofile(fifo, repo, tmp_path / "out.jsonl")
