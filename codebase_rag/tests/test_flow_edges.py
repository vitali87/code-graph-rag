from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.capture import CaptureSelection, resolve_capture
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.flow_access import FlowKind

FLOWS_TO = cs.RelationshipType.FLOWS_TO.value
_CAPTURE_IO = resolve_capture([cs.CaptureGroup.IO.value])

# One FLOWS_TO edge as (from_qn, to_qn, properties).
FlowEdge = tuple[str, str, dict[str, str]]


def _run_flow(
    tmp_path: Path,
    files: dict[str, str],
    capture: CaptureSelection = _CAPTURE_IO,
) -> list[FlowEdge]:
    parsers, queries = load_parsers()
    if "python" not in parsers:
        pytest.skip("python parser not available")
    for rel, content in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    mock = MagicMock()
    GraphUpdater(
        ingestor=mock,
        repo_path=tmp_path,
        parsers=parsers,
        queries=queries,
        capture=capture,
    ).run()
    edges: list[FlowEdge] = []
    for c in mock.ensure_relationship_batch.call_args_list:
        if str(c.args[1]) != FLOWS_TO:
            continue
        props = c.kwargs.get("properties")
        if props is None and len(c.args) > 3:
            props = c.args[3]
        edges.append((c.args[0][2], c.args[2][2], dict(props or {})))
    return edges


def _node_qns(mock: MagicMock) -> set[str]:
    return {
        c.args[1].get(cs.KEY_QUALIFIED_NAME)
        for c in mock.ensure_node_batch.call_args_list
        if len(c.args) >= 2
    }


def _has(edges: list[FlowEdge], frm: str, to: str, **props: str) -> bool:
    return any(
        a.endswith(frm)
        and b.endswith(to)
        and all(p.get(k) == v for k, v in props.items())
        for a, b, p in edges
    )


def _has_env_to_stdout(edges: list[FlowEdge], key: str = "K") -> bool:
    return _has(
        edges,
        f"resource::ENV::{key}",
        "resource::STDOUT::<dynamic>",
        kind=FlowKind.RESOURCE.value,
    )


def test_basic_resource_flow_taint_kill_and_capture_controls(tmp_path: Path) -> None:
    files = {
        "direct.py": "import os\n\ndef leak():\n    x = os.getenv('K_DIR')\n    print(x)\n",
        "assign.py": "import os\n\ndef leak():\n    a = os.getenv('K_ASN')\n    b = a\n    print(b)\n",
        "untainted.py": (
            "import os\n\ndef helper(v):\n    pass\n\n"
            "def caller():\n    u = 1\n    helper(u)\n    os.getenv('K_UN')\n"
        ),
        "kill_lit.py": (
            "import os\n\ndef leak():\n"
            "    x = os.getenv('K_LIT')\n    x = 'safe'\n    print(x)\n"
        ),
        "kill_var.py": (
            "import os\n\ndef leak():\n"
            "    x = os.getenv('K_VAR')\n    y = 1\n    x = y\n    print(x)\n"
        ),
    }
    sub_io = tmp_path / "io"
    sub_io.mkdir()
    edges = _run_flow(sub_io, files)
    assert _has_env_to_stdout(edges, "K_DIR")
    assert _has_env_to_stdout(edges, "K_ASN")
    assert not any(b.endswith("untainted.helper") for _, b, _ in edges)
    assert not _has_env_to_stdout(edges, "K_LIT")
    assert not _has_env_to_stdout(edges, "K_VAR")

    sub_default = tmp_path / "default"
    sub_default.mkdir()
    assert (
        _run_flow(
            sub_default, {"m.py": files["direct.py"]}, capture=resolve_capture([])
        )
        == []
    )

    # FLOWS_TO enabled alone still ensures resource endpoint nodes.
    capture = resolve_capture(
        [cs.CAPTURE_TOKEN_NONE, f"{cs.CAPTURE_ADD_PREFIX}{FLOWS_TO}"]
    )
    parsers, queries = load_parsers()
    sub_only = tmp_path / "flow_only"
    sub_only.mkdir()
    (sub_only / "m.py").write_text(
        "import os\n\ndef leak():\n    x = os.getenv('K')\n    print(x)\n",
        encoding="utf-8",
    )
    mock = MagicMock()
    GraphUpdater(
        ingestor=mock,
        repo_path=sub_only,
        parsers=parsers,
        queries=queries,
        capture=capture,
    ).run()
    node_qns = _node_qns(mock)
    assert "resource::ENV::K" in node_qns
    assert "resource::STDOUT::<dynamic>" in node_qns


def test_python_os_environ_subscript_sources(tmp_path: Path) -> None:
    files = {
        "local.py": "import os\n\ndef leak():\n    x = os.environ['K_LOC']\n    print(x)\n",
        "inline.py": "import os\n\nprint(os.environ['K_INL'])\n",
        "aliased.py": "import os as o\n\nprint(o.environ['K_ALI'])\n",
        "from_imp.py": "from os import environ\n\nprint(environ['K_FRM'])\n",
        "dynamic.py": "import os\n\nk = 'K'\nprint(os.environ[k])\n",
        "returned.py": (
            "import os\n\n"
            "def build():\n    return os.environ['K_RET']\n\n"
            "def caller():\n    v = build()\n    print(v)\n"
        ),
        "global_pre.py": (
            "import os\n\nclass Fake:\n    environ = {'K_GPRE': 'x'}\n\n"
            "def leak():\n    global os\n    print(os.environ['K_GPRE'])\n    os = Fake()\n"
        ),
        "global_rhs.py": (
            "import os\n\ndef leak():\n"
            "    global os\n    os = os.environ['K_GRHS']\n    print(os)\n"
        ),
    }
    edges = _run_flow(tmp_path, files)
    for key in (
        "K_LOC",
        "K_INL",
        "K_ALI",
        "K_FRM",
        "<dynamic>",
        "K_RET",
        "K_GPRE",
        "K_GRHS",
    ):
        assert _has_env_to_stdout(edges, key), key
    assert _has(edges, "returned.build", "returned.caller", kind=FlowKind.RETURN.value)


def test_python_os_environ_subscript_shadowing_and_lhs_controls(tmp_path: Path) -> None:
    files = {
        "no_imp.py": (
            "class Fake:\n    environ = {'K1': 'x'}\n\n"
            "def leak():\n    os = Fake()\n    print(os.environ['K1'])\n"
        ),
        "local_rebind.py": (
            "import os\n\nclass Fake:\n    environ = {'K2': 'x'}\n\n"
            "def leak():\n    os = Fake()\n    print(os.environ['K2'])\n"
        ),
        "param.py": "import os\n\ndef leak(os):\n    print(os.environ['K3'])\n",
        "typed_param.py": "import os\n\ndef leak(os: dict):\n    print(os.environ['K4'])\n",
        "global_rebind.py": (
            "import os\n\nclass Fake:\n    environ = {'K5': 'x'}\n\n"
            "def leak():\n    global os\n    os = Fake()\n    print(os.environ['K5'])\n"
        ),
        "aug.py": "import os\n\ndef leak(v):\n    os += v\n    print(os.environ['K6'])\n",
        "walrus.py": "import os\n\ndef leak():\n    (os := source())\n    print(os.environ['K7'])\n",
        "read_before.py": (
            "import os\n\nclass Fake:\n    environ = {'K8': 'x'}\n\n"
            "def leak():\n    print(os.environ['K8'])\n    os = Fake()\n"
        ),
        "mod_rebind.py": (
            "import os\n\nclass Fake:\n    environ = {'K9': 'x'}\n\n"
            "global os\nos = Fake()\nprint(os.environ['K9'])\n"
        ),
        "destruct.py": (
            "import os\n\ndef leak():\n    os, _ = split()\n    print(os.environ['K10'])\n"
        ),
        "for_destruct.py": (
            "import os\n\ndef leak():\n    for os, _ in pairs():\n        print(os.environ['K11'])\n"
        ),
        "lhs_write.py": (
            "import os\n\ndef store(v):\n    os.environ['K12'] = v\n    print('stored')\n"
        ),
    }
    edges = _run_flow(tmp_path, files)
    assert not any(a.startswith("resource::ENV") for a, _b, _p in edges)


def test_interprocedural_arg_and_return_edges(tmp_path: Path) -> None:
    files = {
        "pos.py": (
            "import os\n\ndef helper(v):\n    pass\n\n"
            "def caller():\n    t = os.getenv('K_POS')\n    helper(t)\n"
        ),
        "kw.py": (
            "import os\n\ndef helper(v):\n    pass\n\n"
            "def caller():\n    t = os.getenv('K_KW')\n    helper(v=t)\n"
        ),
        "ret.py": (
            "import os\n\ndef build():\n    return os.getenv('K_RET')\n\n"
            "def caller():\n    v = build()\n    print(v)\n"
        ),
        "direct_ret.py": (
            "import os\n\ndef inner():\n    return os.getenv('K_DRET')\n\n"
            "def outer():\n    return inner()\n"
        ),
        "paren.py": (
            "import os\n\ndef build():\n    return (os.getenv('K_PAR'))\n\n"
            "def caller():\n    v = build()\n    print(v)\n"
        ),
        "tup.py": (
            "import os\n\ndef build():\n    t = os.getenv('K_TUP')\n    return t, 1\n\n"
            "def caller():\n    v = build()\n    print(v)\n"
        ),
        "multi.py": (
            "import os\n\ndef build(flag):\n"
            "    if flag:\n        return os.getenv('K_A')\n"
            "    return os.getenv('K_B')\n\n"
            "def caller(flag):\n    v = build(flag)\n    print(v)\n"
        ),
        "chain.py": (
            "import os\n\ndef c():\n    return os.getenv('K_CHAIN')\n\n"
            "def b():\n    return c()\n\ndef a():\n    return b()\n\n"
            "def caller():\n    x = a()\n    print(x)\n"
        ),
    }
    edges = _run_flow(tmp_path, files)
    assert _has(edges, "pos.caller", "pos.helper", via="arg:0", kind=FlowKind.ARG.value)
    assert _has(edges, "kw.caller", "kw.helper", via="kw:v", kind=FlowKind.ARG.value)
    assert _has(
        edges, "ret.build", "ret.caller", via="return", kind=FlowKind.RETURN.value
    )
    assert _has(
        edges,
        "direct_ret.inner",
        "direct_ret.outer",
        via="return",
        kind=FlowKind.RETURN.value,
    )
    assert _has(
        edges, "paren.build", "paren.caller", via="return", kind=FlowKind.RETURN.value
    )
    assert _has(
        edges, "tup.build", "tup.caller", via="return", kind=FlowKind.RETURN.value
    )
    for key in ("K_RET", "K_PAR", "K_A", "K_B", "K_CHAIN"):
        assert _has_env_to_stdout(edges, key), key


def test_param_taint_python_wrappers_and_controls(tmp_path: Path) -> None:
    files = {
        "wrap_mod.py": "def log_it(msg):\n    print(msg)\n",
        "cross_file.py": (
            "import os\nfrom wrap_mod import log_it\n\n"
            "def caller():\n    secret = os.getenv('K_XFILE')\n    log_it(secret)\n"
        ),
        "basic.py": (
            "import os\n\ndef log_it(msg):\n    print(msg)\n\n"
            "def c1():\n    secret = os.getenv('K_VAR')\n    log_it(secret)\n"
            "def c2():\n    log_it(os.getenv('K_POS_INL'))\n"
            "def c3():\n    log_it(msg=os.getenv('K_KW_INL'))\n"
            "def c4():\n    s = os.getenv('K_KW_VAR')\n    log_it(msg=s)\n"
        ),
        "two_hops.py": (
            "import os\n\ndef inner(x):\n    print(x)\n\n"
            "def log_it(msg):\n    inner(msg)\n\n"
            "def caller():\n    log_it(os.getenv('K_HOPS'))\n"
        ),
        "after.py": (
            "import os\n\ndef caller():\n    log_it(os.getenv('K_AFTER'))\n\n"
            "def log_it(msg):\n    print(msg)\n"
        ),
        "pending.py": (
            "import os\n\ndef build():\n    return os.getenv('K_PEND')\n\n"
            "def log_it(msg):\n    print(msg)\n\n"
            "def caller():\n    secret = build()\n    log_it(secret)\n"
        ),
        "neg_nosink.py": (
            "import os\n\ndef keep(msg):\n    store = msg\n\n"
            "def caller():\n    secret = os.getenv('K_NOSINK')\n    keep(secret)\n"
        ),
        "neg_clean.py": (
            "def log_it(msg):\n    print(msg)\n\ndef caller():\n    log_it('literal')\n"
        ),
    }
    edges = _run_flow(tmp_path, files)
    for key in (
        "K_XFILE",
        "K_VAR",
        "K_POS_INL",
        "K_KW_INL",
        "K_KW_VAR",
        "K_HOPS",
        "K_AFTER",
        "K_PEND",
    ):
        assert _has_env_to_stdout(edges, key), key
    assert not _has_env_to_stdout(edges, "K_NOSINK")
    assert _has(
        edges,
        "neg_nosink.caller",
        "neg_nosink.keep",
        via="arg:0",
        kind=FlowKind.ARG.value,
    )


def test_param_taint_python_signatures_and_comments(tmp_path: Path) -> None:
    files = {
        "kwonly_pos.py": (
            "import os\n\ndef target(prefix, *args, sink):\n    print(sink)\n\n"
            "def caller():\n    target('p', os.getenv('K_KWPOS_NEG'))\n"
        ),
        "kwonly_kw.py": (
            "import os\n\ndef target(prefix, *args, sink):\n    print(sink)\n\n"
            "def caller():\n    target('p', sink=os.getenv('K_KWOK'))\n"
        ),
        "posonly.py": (
            "import os\n\ndef target(prefix, /, sink):\n    print(sink)\n\n"
            "def caller():\n    target('p', os.getenv('K_POSONLY'))\n"
        ),
        "comment_param.py": (
            "import os\n\ndef target(prefix,  # first\n           sink):\n    print(sink)\n\n"
            "def caller():\n    target('p', os.getenv('K_CPARAM'))\n"
        ),
        "comment_arg.py": (
            "import os\n\ndef target(prefix, sink):\n    print(sink)\n\n"
            "def caller():\n    secret = os.getenv('K_CARG')\n"
            "    target('p',  # note\n           secret)\n"
        ),
    }
    edges = _run_flow(tmp_path, files)
    assert not _has_env_to_stdout(edges, "K_KWPOS_NEG")
    for key in ("K_KWOK", "K_POSONLY", "K_CPARAM", "K_CARG"):
        assert _has_env_to_stdout(edges, key), key


def test_param_taint_python_passthrough_returns_and_isolation(tmp_path: Path) -> None:
    files = {
        "helpers.py": "def redact(v):\n    return v\n",
        "xfile.py": (
            "import os\nfrom helpers import redact\n\n"
            "def caller():\n    y = redact(os.getenv('K_XFILE'))\n    print(y)\n"
        ),
        "basic.py": (
            "import os\n\ndef redact(v):\n    return v\n\n"
            "def wrap_pos(x):\n    return redact(x)\n"
            "def wrap_kw(x):\n    return redact(v=x)\n"
            "def wrap_par(x):\n    return redact((x))\n"
            "def wrap_cond(x, y, flag):\n    return redact(x if flag else y)\n"
            "def wrap_bool(x):\n    return redact(x or 'd')\n"
            "def build():\n    return os.getenv('K_PEND')\n\n"
            "def caller():\n"
            "    print(redact(os.getenv('K_POS')))\n"
            "    print(redact(v=os.getenv('K_KW')))\n"
            "    print(redact(build()))\n"
            "    print(wrap_pos(os.getenv('K_TRANS')))\n"
            "    print(wrap_kw(os.getenv('K_WKW')))\n"
            "    print(wrap_par(os.getenv('K_WPAR')))\n"
            "    print(wrap_cond(os.getenv('K_WCOND'), 'clean', True))\n"
            "    print(wrap_bool(os.getenv('K_WBOOL')))\n"
        ),
        "after.py": (
            "import os\n\ndef caller():\n"
            "    y = redact(os.getenv('K_AFTER'))\n    print(y)\n\n"
            "def redact(v):\n    return v\n"
        ),
        "nosink.py": (
            "import os\n\ndef redact(v):\n    return v\n\n"
            "def caller():\n    y = redact(os.getenv('K_NOSINK'))\n"
        ),
        "iso.py": (
            "import os\n\ndef passthrough(v):\n    return v\n\n"
            "def caller():\n"
            "    passthrough(os.getenv('K_ISO'))\n"
            "    print(passthrough('clean'))\n"
        ),
        "fresh.py": (
            "import os\n\ndef redact(v):\n    return 'clean'\n\n"
            "def caller():\n    y = redact(os.getenv('K_FRESH'))\n    print(y)\n"
        ),
    }
    edges = _run_flow(tmp_path, files)
    for key in (
        "K_XFILE",
        "K_POS",
        "K_KW",
        "K_PEND",
        "K_TRANS",
        "K_WKW",
        "K_WPAR",
        "K_WCOND",
        "K_WBOOL",
        "K_AFTER",
    ):
        assert _has_env_to_stdout(edges, key), key
    for key in ("K_NOSINK", "K_ISO", "K_FRESH"):
        assert not _has_env_to_stdout(edges, key), key


def test_param_taint_go_wrappers_and_signatures(tmp_path: Path) -> None:
    files = {
        "xpkg/log.go": 'package xpkg\n\nimport "fmt"\n\nfunc logIt(msg string) {\n\tfmt.Println(msg)\n}\n',
        "xpkg/caller.go": (
            'package xpkg\n\nimport "os"\n\n'
            'func caller() {\n\tlogIt(os.Getenv("K_GXFILE"))\n}\n'
        ),
        "p1/main.go": (
            'package p1\n\nimport (\n\t"fmt"\n\t"os"\n)\n\n'
            "func inner(a string, b string) {\n\tfmt.Println(b)\n}\n"
            "func swap(x string, y string) {\n\tinner(y, x)\n}\n"
            "func varLog(prefix string, rest ...string) {\n\tfmt.Println(rest)\n}\n"
            'func noSink(msg string) {\n\tfmt.Println("static")\n}\n'
            "func caller() {\n"
            '\tafter(os.Getenv("K_GAFTER"))\n'
            '\tswap(os.Getenv("K_GSWAP"), "safe")\n'
            '\tvarLog("p", "a", os.Getenv("K_GVAR"))\n'
            '\tnoSink(os.Getenv("K_GNOSINK"))\n'
            '\tafter("clean")\n'
            "}\n"
            "func after(msg string) {\n\tfmt.Println(msg)\n}\n"
        ),
    }
    edges = _run_flow(tmp_path, files)
    for key in ("K_GXFILE", "K_GAFTER", "K_GSWAP", "K_GVAR"):
        assert _has_env_to_stdout(edges, key), key
    assert not _has_env_to_stdout(edges, "K_GNOSINK")


def test_param_taint_js_ts_and_cpp_wrappers_and_slots(tmp_path: Path) -> None:
    files = {
        "ok.js": (
            'const fs = require("fs");\n'
            "function logIt(msg) { console.log(msg); }\n"
            'function caller() { logIt(fs.readFileSync("ok.txt")); }\n'
        ),
        "destruct.js": (
            'const fs = require("fs");\n'
            "function logIt({a}, msg) { console.log(msg); }\n"
            'function caller() { logIt(fs.readFileSync("no.txt"), "safe"); }\n'
        ),
        "this_param.ts": (
            'const fs = require("fs");\n'
            "function logIt(this: Ctx, msg: string) { console.log(msg); }\n"
            'function caller() { logIt(fs.readFileSync("this.txt")); }\n'
        ),
        "rest.ts": (
            'const fs = require("fs");\n'
            "function logIt(prefix: string, ...vals: string[]) { console.log(vals); }\n"
            'function caller() { logIt("p", fs.readFileSync("rest.txt")); }\n'
        ),
        "ok.cpp": (
            "#include <cstdlib>\n#include <iostream>\n"
            "void logIt(const char* msg) { std::cout << msg; }\n"
            "void log2(const char*, const char* msg) { std::cout << msg; }\n"
            "void caller() {\n"
            '    logIt(getenv("K_CPP_OK"));\n'
            '    log2(getenv("K_CPP_UNNAMED_NEG"), "safe");\n'
            '    log2("safe", getenv("K_CPP_UNNAMED_OK"));\n'
            "}\n"
        ),
    }
    edges = _run_flow(tmp_path, files)
    for fname in ("ok.txt", "this.txt", "rest.txt"):
        assert _has(
            edges,
            f"resource::FILE::{fname}",
            "resource::STDOUT::<dynamic>",
            kind=FlowKind.RESOURCE.value,
        ), fname
    assert not _has(
        edges,
        "resource::FILE::no.txt",
        "resource::STDOUT::<dynamic>",
        kind=FlowKind.RESOURCE.value,
    )
    assert _has_env_to_stdout(edges, "K_CPP_OK")
    assert _has_env_to_stdout(edges, "K_CPP_UNNAMED_OK")
    assert not _has_env_to_stdout(edges, "K_CPP_UNNAMED_NEG")


def test_closure_capture_positive_and_escape_semantics(tmp_path: Path) -> None:
    files = {
        "nested.py": (
            "import os\n\ndef handler():\n"
            "    token = os.getenv('K_NEST')\n"
            "    def send():\n        print(token)\n"
            "    send()\n"
        ),
        "before_clean.py": (
            "import os\n\ndef handler():\n"
            "    token = os.getenv('K_BEFORE')\n"
            "    def send():\n        print(token)\n"
            "    send()\n    token = 'clean'\n"
        ),
        "escaped_list.py": (
            "import os\ncallbacks = []\n\ndef handler():\n"
            "    token = os.getenv('K_ESCLIST')\n"
            "    def send():\n        print(token)\n"
            "    token = 'clean'\n    callbacks.append(send)\n"
        ),
        "branch_clean.py": (
            "import os\n\ndef handler(flag):\n"
            "    token = os.getenv('K_BRANCH')\n"
            "    def send():\n        print(token)\n"
            "    if flag:\n        token = 'clean'\n    send()\n"
        ),
        "never_called.py": (
            "import os\n\ndef handler():\n"
            "    token = os.getenv('K_NEVER')\n"
            "    def send():\n        print(token)\n"
            "    token = 'clean'\n"
        ),
        "two_levels.py": (
            "import os\n\ndef handler():\n"
            "    token = os.getenv('K_TWO')\n"
            "    def middle():\n"
            "        def inner():\n            print(token)\n"
            "        inner()\n    middle()\n"
        ),
        "match_val.py": (
            "import os\nsentinel = object()\n\ndef handler():\n"
            "    token = os.getenv('K_MVAL')\n"
            "    def send(x):\n"
            "        match x:\n            case sentinel.token:\n                print(token)\n"
            "    send(1)\n"
        ),
        "dup_defs.py": (
            "import os\n\ndef factory():\n"
            "    token = os.getenv('K_DUP')\n"
            "    def send():\n        print('safe')\n"
            "    def send():\n        print(token)\n"
            "    send()\n"
        ),
        "attr_esc.py": (
            "import os\nclass H:\n    pass\n\ndef handler(holder):\n"
            "    token = os.getenv('K_ATTR')\n"
            "    def send():\n        print(token)\n"
            "    token = 'clean'\n    holder.callback = send\n    send()\n"
        ),
        "ret_esc.py": (
            "import os\n\ndef handler():\n"
            "    token = os.getenv('K_RET')\n"
            "    def send():\n        print(token)\n"
            "    token = 'clean'\n    return send\n"
        ),
        "cond_ret_esc.py": (
            "import os\n\ndef handler(flag):\n"
            "    token = os.getenv('K_CRET')\n"
            "    def send():\n        print(token)\n"
            "    token = 'clean'\n    return send if flag else None\n"
        ),
    }
    edges = _run_flow(tmp_path, files)
    for key in (
        "K_NEST",
        "K_BEFORE",
        "K_ESCLIST",
        "K_BRANCH",
        "K_NEVER",
        "K_TWO",
        "K_MVAL",
        "K_DUP",
        "K_ATTR",
        "K_RET",
        "K_CRET",
    ):
        assert _has_env_to_stdout(edges, key), key


def test_closure_capture_negative_and_non_capture_controls(tmp_path: Path) -> None:
    files = {
        "after_clean.py": (
            "import os\n\ndef handler():\n"
            "    token = os.getenv('K_AFTER')\n"
            "    def send():\n        print(token)\n"
            "    token = 'clean'\n    send()\n"
        ),
        "untainted.py": (
            "def handler():\n    token = 'literal'\n"
            "    def send():\n        print(token)\n    send()\n"
        ),
        "for_local.py": (
            "import os\n\ndef handler():\n"
            "    token = os.getenv('K_FOR')\n"
            "    def send():\n        for token in ('clean',):\n            print(token)\n"
            "    send()\n"
        ),
        "imp_local.py": (
            "import os\n\ndef handler():\n"
            "    token = os.getenv('K_IMP')\n"
            "    def send():\n        import token\n        print(token)\n"
            "    send()\n"
        ),
        "with_local.py": (
            "import os\n\ndef handler():\n"
            "    token = os.getenv('K_WITH')\n"
            "    def send():\n        with open('x') as token:\n            print(token)\n"
            "    send()\n"
        ),
        "except_local.py": (
            "import os\n\ndef handler():\n"
            "    token = os.getenv('K_EXC')\n"
            "    def send():\n        try:\n            pass\n"
            "        except Exception as token:\n            print(token)\n"
            "    send()\n"
        ),
        "match_cap.py": (
            "import os\n\ndef handler():\n"
            "    token = os.getenv('K_MCAP')\n"
            "    def send(x):\n        match x:\n            case token:\n                print(token)\n"
            "    send(1)\n"
        ),
        "assigned_call.py": (
            "import os\n\ndef handler():\n"
            "    token = os.getenv('K_ACALL')\n"
            "    def send():\n        print(token)\n"
            "    token = 'clean'\n    x = send()\n    return x\n"
        ),
        "kw_label.py": (
            "import os\n\ndef other(send=None):\n    return send\n\n"
            "def handler():\n"
            "    token = os.getenv('K_KWLBL')\n"
            "    def send():\n        print(token)\n"
            "    token = 'clean'\n    other(send=None)\n    send()\n"
        ),
    }
    edges = _run_flow(tmp_path, files)
    for key in (
        "K_AFTER",
        "K_FOR",
        "K_IMP",
        "K_WITH",
        "K_EXC",
        "K_MCAP",
        "K_ACALL",
        "K_KWLBL",
    ):
        assert not _has_env_to_stdout(edges, key), key


def test_client_url_flows_use_the_same_resource_as_the_request(tmp_path: Path) -> None:
    if "javascript" not in load_parsers()[0]:
        pytest.skip("javascript parser not available")
    files = {
        "config.js": """export const API = "https://service";
""",
        "web.js": """import { API } from "./config";
import axios from "axios";
const client = axios.create({baseURL: API});
function write() { const input = process.env.INPUT; return axios.post(API + "/jobs", input); }
function submit() { const input = process.env.OTHER; return client.post("/batch", input); }
""",
        "settings.py": """API = "https://service"
""",
        "app.py": """import requests, httpx, os
from settings import API
client = httpx.Client(base_url=API)
def send():
    requests.post(API + "/upload", data=os.getenv("SECRET"))
def push():
    client.post("/data", data=os.getenv("TOKEN"))
def read():
    print(requests.get(f"{API}/read"))
""",
    }
    pairs = {(src, dst) for src, dst, _ in _run_flow(tmp_path, files)}
    api = "resource::NETWORK::https://service"
    assert pairs == {
        ("resource::ENV::INPUT", f"{api}/jobs"),
        ("resource::ENV::OTHER", f"{api}/batch"),
        ("resource::ENV::SECRET", f"{api}/upload"),
        ("resource::ENV::TOKEN", f"{api}/data"),
        (f"{api}/read", "resource::STDOUT::<dynamic>"),
    }


def test_literal_request_methods_follow_the_same_flows_as_named_calls(
    tmp_path: Path,
) -> None:
    pairs = {
        (src, dst)
        for src, dst, _ in _run_flow(
            tmp_path,
            {
                "app.py": """
import httpx, os, requests
def read(): print(requests.request("GET", "http://svc/read", data=os.getenv("IGNORED")))
def write(): print(requests.request("POST", "http://svc/write", data=os.getenv("DATA")))
def put():
    client = httpx.Client(base_url="http://svc")
    client.request("PUT", "/put", data=os.getenv("VALUE"))
"""
            },
        )
    }
    assert pairs == {
        ("resource::NETWORK::http://svc/read", "resource::STDOUT::<dynamic>"),
        ("resource::ENV::DATA", "resource::NETWORK::http://svc/write"),
        ("resource::ENV::VALUE", "resource::NETWORK::http://svc/put"),
    }
