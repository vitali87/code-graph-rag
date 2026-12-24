"""Reference CLI and MCP answers: case validation, formatting, diffing, MCP client, and coverage."""

from __future__ import annotations

import json
import shlex
import sys
import textwrap
from pathlib import Path

import pytest
import yaml

from codebase_rag import constants as cs
from codebase_rag.types_defs import ReferenceCase, ReferenceRepo
from scripts import reference_answers
from scripts.reference_answers import (
    ANSWERS_DIR,
    McpSession,
    Placeholders,
    _Arguments,
    _query_env,
    answer_path,
    call_answer,
    cases_path,
    cli_answer,
    compare,
    difference,
    load_cases,
    read_answer,
    record,
    recorded_names,
    tools_answer,
    write_answer,
)
from scripts.reference_graphs import Indexed, load_manifest

ROOT = Path("/work/checkout/demo")
WORK = Path("/scratch/cgr-reference-abc")
REPO = ReferenceRepo(name="demo", language="python", repository="o/demo", commit="0")
WORKFLOW = reference_answers.PROJECT_ROOT / ".github" / "workflows" / "ci.yml"
EXPORT = {
    "nodes": [
        {
            "node_id": 41,
            "labels": ["Function"],
            "properties": {"qualified_name": "demo.f"},
        },
        {
            "node_id": 7,
            "labels": ["Method"],
            "properties": {"qualified_name": "demo.C.m"},
        },
        {
            "node_id": 8,
            "labels": ["Method"],
            "properties": {"qualified_name": "demo.C.m"},
        },
    ],
    "relationships": [],
}
_FAKE_SERVER = textwrap.dedent(
    """
    import json, sys
    for line in sys.stdin:
        message = json.loads(line)
        if "id" not in message:
            continue
        if message["method"] == "exit-now":
            sys.exit(3)
        sys.stderr.write("log line\\n" * 20000)
        print(json.dumps({"jsonrpc": "2.0", "method": "notifications/message"}))
        print(json.dumps({"jsonrpc": "2.0", "id": 999, "result": {}}))
        print(json.dumps({"jsonrpc": "2.0", "id": message["id"],
                          "result": {"echo": message}}), flush=True)
    """
)


def _write_cases(directory: Path, cases: object) -> None:
    path = cases_path(REPO, directory)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cases), encoding="utf-8")


def test_case_loading_validation_and_argument_expansion(tmp_path: Path) -> None:
    _write_cases(
        tmp_path / "valid",
        [
            {"name": "graph-callers", "cli": ["graph", "callers", "demo.f"]},
            {
                "name": "mcp-callers",
                "tool": "callers",
                "arguments": {"qualified_name": "demo.f"},
            },
            {"name": "mcp-tools-list", "tool": "tools/list"},
        ],
    )
    assert load_cases(REPO, tmp_path / "valid") == [
        ReferenceCase(name="graph-callers", cli=["graph", "callers", "demo.f"]),
        ReferenceCase(
            name="mcp-callers", tool="callers", arguments={"qualified_name": "demo.f"}
        ),
        ReferenceCase(name="mcp-tools-list", tool="tools/list"),
    ]

    for idx, bad in enumerate(
        [
            {"name": "x", "cli": []},
            [{"name": "Upper Case", "cli": ["stats"]}],
            [{"name": "../escape", "cli": ["stats"]}],
            [{"name": "twice", "cli": ["stats"]}, {"name": "twice", "tool": "callers"}],
            [{"name": "both", "cli": ["stats"], "tool": "callers"}],
            [{"name": "neither"}],
            [{"name": "typo", "cli": ["stats"], "argument": {}}],
            [{"name": "args-on-cli", "cli": ["stats"], "arguments": {}}],
            [{"name": "cli-text", "cli": "stats"}],
            [{"name": "args-list", "tool": "callers", "arguments": ["demo.f"]}],
        ]
    ):
        d = tmp_path / f"bad_{idx}"
        _write_cases(d, bad)
        with pytest.raises(SystemExit):
            load_cases(REPO, d)

    args = _Arguments(ROOT, EXPORT)
    assert args.text("--repo-path=<root>/src") == f"--repo-path={ROOT}/src"
    assert args.json(
        {"node_id": "<node_id:demo.f>", "paths": ["<root>", 3], "flag": True}
    ) == {
        "node_id": 41,
        "paths": [str(ROOT), 3],
        "flag": True,
    }
    assert args.used_ids == [41]
    for ambiguous_or_missing in ("demo.C.m", "demo.missing"):
        with pytest.raises(SystemExit, match=ambiguous_or_missing):
            args.text(f"<node_id:{ambiguous_or_missing}>")


def test_search_hits_mask_only_the_row_of_the_reported_symbol() -> None:
    args = _Arguments(ROOT, EXPORT)
    hit = json.dumps(
        {"qualified_name": "demo.f", "node_id": 41, "steps": [41]}, indent=2
    )
    assert args.search_hits(hit) == hit.replace('"node_id": 41', '"node_id": <node_id>')
    for name, row in (("demo.f", 7), ("demo.C.m", 7), ("missing", 41)):
        mismatch = json.dumps({"qualified_name": name, "node_id": row}, indent=2)
        assert args.search_hits(mismatch) == mismatch


def test_answer_formatting_placeholders_and_byte_exact_diff(tmp_path: Path) -> None:
    root = tmp_path / "cache" / "demo"
    root.mkdir(parents=True)
    work = tmp_path / "scratch"
    text = f"read {root}/src/app.py, {root.as_posix()}/x, {json.dumps(str(root))}, home {work}/home/graph.sqlite"
    applied = Placeholders.build(root, work).apply(text)
    assert str(tmp_path) not in applied
    assert f"read {cs.REFERENCE_ROOT_PLACEHOLDER}/src/app.py" in applied
    assert f"home {cs.REFERENCE_ANSWERS_TMP_PLACEHOLDER}/home/graph.sqlite" in applied

    assert Placeholders.build(ROOT, WORK).apply(f"{ROOT}-old/a {ROOT}2 {ROOT}.") == (
        f"{ROOT}-old/a {ROOT}2 {cs.REFERENCE_ROOT_PLACEHOLDER}."
    )
    node_ph = cs.REFERENCE_ANSWERS_NODE_ID_PLACEHOLDER
    ph = Placeholders.build(ROOT, WORK, [41])
    assert ph.apply("node ID 41. 41: 1410 41.5 x41 v1.41 41") == (
        f"node ID {node_ph}. {node_ph}: 1410 41.5 x41 v1.41 {node_ph}"
    )
    untouched = "2026-11-22 line 41 took 0.64s in /usr/lib/python3"
    assert Placeholders.build(ROOT, WORK).apply(untouched) == untouched

    assert cli_answer(
        ["graph", "callers", "x", "--repo-path", "<root>"],
        4,
        "",
        "'x' is not in the graph.",
    ) == (
        "$ cgr -q graph callers x --repo-path '<root>'\nstatus: 4\n--- stdout\n--- stderr\n'x' is not in the graph.\n"
    )
    assert cli_answer(["stats"], 0, "a\n\n", "").endswith("a\n\n--- stderr\n")

    resp = {
        "jsonrpc": "2.0",
        "id": 3,
        "result": {
            "content": [
                {
                    "type": "text",
                    "text": '{\n  "error": "nothing under ' + str(ROOT) + '"\n}',
                }
            ],
            "isError": True,
        },
    }
    assert call_answer(
        "endpoints", {"b": 1, "a": "<root>"}, resp, Placeholders.build(ROOT, WORK)
    ) == (
        '> tools/call endpoints {"a": "<root>", "b": 1}\nisError: true\n--- text\n{\n  "error": "nothing under <root>"\n}\n'
    )
    assert (
        call_answer(
            "callers",
            {},
            {"jsonrpc": "2.0", "id": 3, "error": {"code": -32602, "message": "bad"}},
            Placeholders.build(ROOT, WORK),
        )
        == "> tools/call callers {}\nerror: -32602 bad\n"
    )

    tools_resp = {
        "jsonrpc": "2.0",
        "id": 2,
        "result": {
            "tools": [
                {
                    "name": "callers",
                    "description": "Who calls it.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "depth": {"type": "integer", "description": "How far."}
                        },
                    },
                },
                {"name": "semantic_search", "inputSchema": {"type": "object"}},
            ]
        },
    }
    assert json.loads(tools_answer(tools_resp).split("--- tools\n", 1)[1]) == [
        {
            "name": "callers",
            "inputSchema": {
                "type": "object",
                "properties": {"depth": {"type": "integer"}},
            },
        }
    ]

    # Exact byte round-trip & line-ending diffs.
    raw = "> tools/call read_file {}\nisError: false\n--- text\nline\r\nnext\u2028\n"
    ans_p = tmp_path / "demo" / "answer.txt"
    write_answer(ans_p, raw)
    assert read_answer(ans_p) == raw
    assert difference("a\nb\n", "a\nb\n") == []
    assert [ln for ln in difference("a\nb\n", "a\nc\n") if ln[:1] in "+-"] == [
        "--- recorded",
        "+++ answered",
        "-b",
        "+c",
    ]
    for rec, ans in [
        ("a\r\nb\n", "a\nb\n"),
        ("a\nb\n", "a\nb"),
        ("a\u2028b\n", "a\nb\n"),
    ]:
        diff = difference(rec, ans)
        assert diff
        assert all("\r" not in ln for ln in diff)


def test_compare_record_run_and_query_env(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cases = [
        ReferenceCase(name="same", cli=["stats"]),
        ReferenceCase(name="changed", cli=["stats"]),
        ReferenceCase(name="new", cli=["stats"]),
    ]
    cmp_dir = tmp_path / "cmp"
    write_answer(answer_path(REPO, "same", cmp_dir), "a\n")
    write_answer(answer_path(REPO, "changed", cmp_dir), "a\n")
    write_answer(answer_path(REPO, "gone", cmp_dir), "a\n")
    status, lines = compare(
        REPO, cases, {"same": "a\n", "changed": "b\n", "new": "c\n"}, cmp_dir
    )
    text = "\n".join(lines)
    assert status == cs.REFERENCE_EXIT_DIFFERENT
    assert "same" not in text
    assert "changed differs" in text
    assert "new: no recorded answer" in text
    assert "gone.txt answers no case" in text

    record(REPO, {"kept": "new\n"}, cmp_dir)
    assert recorded_names(REPO, cmp_dir) == {"kept"}
    assert read_answer(answer_path(REPO, "kept", cmp_dir)) == "new\n"

    # Environment gate closed fails before fetch.
    monkeypatch.setattr(
        reference_answers, "environment_gate", lambda *a, **kw: ([], False)
    )
    monkeypatch.setattr(
        reference_answers,
        "fetch",
        lambda *_: (_ for _ in ()).throw(AssertionError("fetched")),
    )
    assert (
        reference_answers.run("check", [REPO], ["cgr"], tmp_path, 1, tmp_path / "empty")
        == cs.REFERENCE_EXIT_FAILED
    )

    # Gate open: missing cases fail, check passes/fails, disagreeing record keeps previous answer.
    monkeypatch.setattr(
        reference_answers, "environment_gate", lambda *a, **kw: ([], True)
    )
    assert (
        reference_answers.run("check", [REPO], ["cgr"], tmp_path, 1, tmp_path / "empty")
        == cs.REFERENCE_EXIT_DIFFERENT
    )

    run_dir = tmp_path / "run"
    _write_cases(run_dir, [{"name": "stats", "cli": ["stats"]}])
    write_answer(answer_path(REPO, "stats", run_dir), "same\n")
    monkeypatch.setattr(reference_answers, "fetch", lambda _r, _c: tmp_path)
    monkeypatch.setattr(
        reference_answers, "_answers", lambda *_a: ({"stats": "same\n"}, [])
    )
    assert reference_answers.run("check", [REPO], ["cgr"], tmp_path, 1, run_dir) == 0
    monkeypatch.setattr(
        reference_answers, "_answers", lambda *_a: ({"stats": "other\n"}, [])
    )
    assert (
        reference_answers.run("check", [REPO], ["cgr"], tmp_path, 1, run_dir)
        == cs.REFERENCE_EXIT_DIFFERENT
    )

    monkeypatch.setattr(
        reference_answers,
        "_answers",
        lambda *_a: ({"stats": "first\n"}, [(1, {"stats": "second\n"})]),
    )
    assert (
        reference_answers.run("record", [REPO], ["cgr"], tmp_path, 2, run_dir)
        == cs.REFERENCE_EXIT_DIFFERENT
    )
    assert read_answer(answer_path(REPO, "stats", run_dir)) == "same\n"
    assert "PYTHONHASHSEED=1" in capsys.readouterr().out

    env = _query_env(
        Indexed(
            EXPORT,
            WORK,
            {"CGR_HOME": f"{WORK}/home", "FORCE_COLOR": "1", "tty_compatible": "1"},
        ),
        ROOT,
    )
    assert env["CGR_HOME"] == f"{WORK}/home"
    assert "FORCE_COLOR" not in env
    assert "tty_compatible" not in env
    assert env["COLUMNS"] == cs.REFERENCE_ANSWERS_CONSOLE_ENV["COLUMNS"]
    assert env[cs.REFERENCE_ANSWERS_TARGET_REPO_ENV] == str(ROOT)


def test_mcp_session_protocol_drains_stderr_and_detects_server_exit(
    tmp_path: Path,
) -> None:
    script = tmp_path / "server.py"
    script.write_text(_FAKE_SERVER, encoding="utf-8")
    cmd = [sys.executable, str(script)]

    session = McpSession(cmd, {}, tmp_path)
    try:
        session.notify("notifications/initialized")
        first = session.request("tools/list")
        second = session.request("tools/call", {"name": "callers", "arguments": {}})
        with pytest.raises(SystemExit, match="exited before answering exit-now"):
            session.request("exit-now")
    finally:
        session.close()

    assert first["id"] == 1
    assert first["result"] == {
        "echo": {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
    }
    assert second["result"]["echo"] == {  # type: ignore[index]
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": {"name": "callers", "arguments": {}},
    }


def test_recorded_answers_manifest_surface_coverage_and_ci_job() -> None:
    repos = load_manifest()
    assert {p.name for p in ANSWERS_DIR.iterdir() if p.is_dir()} == {
        r["name"] for r in repos
    }

    asked_cli: set[str] = set()
    asked_mcp: set[str] = set()
    statuses: set[str] = set()
    markers = (cs.REFERENCE_CACHE_DIRNAME, "cgr-reference-", str(Path.home()))
    for repo in repos:
        cases = load_cases(repo)
        names = {c["name"] for c in cases}
        assert cases, repo["name"]
        assert recorded_names(repo, ANSWERS_DIR) == names, repo["name"]
        for case in cases:
            if "cli" in case:
                words = case["cli"]
                asked_cli.add(" ".join(words[:2]) if words[0] == "graph" else words[0])
            else:
                asked_mcp.add(case["tool"])
        for name in names:
            text = read_answer(answer_path(repo, name, ANSWERS_DIR))
            statuses.update(
                ln for ln in text.splitlines()[1:2] if ln.startswith("status:")
            )
            for marker in markers:
                assert marker not in text, (repo["name"], name, marker)

    graph_cmds = (
        "callers",
        "callees",
        "definition",
        "implementors",
        "importers",
        "overrides",
        "resolve",
        "tests-reaching",
    )
    assert {f"graph {c}" for c in graph_cmds} | {
        "stats",
        "dead-code",
        "duplicates",
        "context",
    } <= asked_cli
    read_only_tools = set(cs.MCPToolName) - {
        cs.MCPToolName.DELETE_PROJECT,
        cs.MCPToolName.WIPE_DATABASE,
        cs.MCPToolName.INDEX_REPOSITORY,
        cs.MCPToolName.UPDATE_REPOSITORY,
        cs.MCPToolName.REINGEST,
        cs.MCPToolName.RENAME,
        cs.MCPToolName.CHANGE_SIGNATURE,
        cs.MCPToolName.MOVE,
        cs.MCPToolName.EXTRACT,
        cs.MCPToolName.INLINE,
        cs.MCPToolName.ADD_SYMBOL,
        cs.MCPToolName.REPLACE_SYMBOL,
        cs.MCPToolName.DELETE_SYMBOL,
        cs.MCPToolName.SURGICAL_REPLACE_CODE,
        cs.MCPToolName.WRITE_FILE,
        cs.MCPToolName.DELETE_FILE,
        cs.MCPToolName.MOVE_FILE,
        cs.MCPToolName.EDITS_UNDO,
        cs.MCPToolName.STRUCTURAL_REPLACE,
        cs.MCPToolName.ANNOTATE,
        cs.MCPToolName.DELETE_GLOSS,
        cs.MCPToolName.CHECK,
        cs.MCPToolName.ASK_AGENT,
        cs.MCPToolName.QUERY_CODE_GRAPH,
        cs.MCPToolName.SEMANTIC_SEARCH,
        cs.MCPToolName.EXPLAIN_TRACEBACK,
        cs.MCPToolName.RANK_ROOT_CAUSES,
    }
    assert {str(t) for t in read_only_tools} | {
        cs.REFERENCE_ANSWERS_TOOLS_LIST
    } <= asked_mcp
    for code in (
        cs.GRAPH_EXIT_UNKNOWN_PROJECT,
        cs.GRAPH_EXIT_UNKNOWN_TARGET,
        cs.GRAPH_EXIT_AMBIGUOUS_TARGET,
    ):
        assert cs.REFERENCE_ANSWERS_STATUS.format(code=code) in statuses

    workflow = yaml.safe_load(WORKFLOW.read_text(encoding=cs.ENCODING_UTF8))
    commands = [
        shlex.split(s["run"])
        for s in workflow["jobs"]["reference-graphs"]["steps"]
        if "run" in s
    ]
    assert [
        "uv",
        "run",
        "--no-sync",
        "python",
        "-m",
        "scripts.reference_answers",
        "check",
        "--runs",
        "2",
    ] in commands
    assert shlex.split(cs.REFERENCE_ANSWERS_REGENERATE)[-3:] == [
        "-m",
        "scripts.reference_answers",
        "record",
    ]
