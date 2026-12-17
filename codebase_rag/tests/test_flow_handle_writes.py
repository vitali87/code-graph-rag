"""Handle-based writes in the lean FLOWS_TO walk (issue #1204). A tainted value
written through a resource handle (`f := os.Create(..); f.Write(secret)`) must
emit a flow edge to the handle's resource, instead of the false NO_FLOW the walk
produced when it modelled only direct call sinks."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.capture import resolve_capture
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers

FLOWS_TO = cs.RelationshipType.FLOWS_TO.value
_CAPTURE_IO = resolve_capture([cs.CaptureGroup.IO.value])

_LANG_BY_EXT = {
    ".go": "go",
    ".rs": "rust",
    ".java": "java",
    ".cs": "c_sharp",
    ".js": "javascript",
    ".ts": "typescript",
    ".lua": "lua",
    ".c": "c",
    ".cpp": "cpp",
}


def _run_flow(tmp_path: Path, files: dict[str, str]) -> set[tuple[str, str]]:
    parsers, queries = load_parsers()
    needed = {
        _LANG_BY_EXT[Path(rel).suffix]
        for rel in files
        if Path(rel).suffix in _LANG_BY_EXT
    }
    missing = [lang for lang in needed if lang not in parsers]
    if missing:
        pytest.skip(f"parser(s) not available: {missing}")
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
        capture=_CAPTURE_IO,
    ).run()
    return {
        (c.args[0][2], c.args[2][2])
        for c in mock.ensure_relationship_batch.call_args_list
        if str(c.args[1]) == FLOWS_TO
    }


def test_go_handle_writes_rebinds_branches_and_controls(tmp_path: Path) -> None:
    files = {
        "main.go": (
            'package main\n\nimport "os"\n\n'
            'func wBytes() { s := os.Getenv("K1"); f, _ := os.Create("w1.txt"); f.Write([]byte(s)) }\n'
            'func wStr() { s := os.Getenv("K2"); f, _ := os.Create("w2.txt"); f.WriteString(s) }\n'
            'func clean() { f, _ := os.Create("clean.txt"); f.WriteString("literal") }\n'
            'func rebind() { s := os.Getenv("K3"); f, _ := os.Create("old.txt"); f, _ = os.Create("new.txt"); f.WriteString(s) }\n'
            'func readSink() { s := os.Getenv("K4"); f, _ := os.Create("rd.txt"); f.Read([]byte(s)) }\n'
            'func readOnly() { s := os.Getenv("K5"); f, _ := os.Open("ro.txt"); f.Write([]byte(s)) }\n'
            'func ifRebind(c bool) { s := os.Getenv("K6"); f, _ := os.Create("if1.txt"); if c { f, _ = os.Create("if2.txt") }; f.WriteString(s) }\n'
            'func forRebind(xs []int) { s := os.Getenv("K7"); f, _ := os.Create("for1.txt"); for range xs { f, _ = os.Create("for2.txt") }; f.WriteString(s) }\n'
            'func swRebind(n int) { s := os.Getenv("K8"); f, _ := os.Create("sw1.txt"); switch n { case 1: f, _ = os.Create("sw2.txt") }; f.WriteString(s) }\n'
        )
    }
    flows = _run_flow(tmp_path, files)
    assert ("resource::ENV::K1", "resource::FILE::w1.txt") in flows
    assert ("resource::ENV::K2", "resource::FILE::w2.txt") in flows
    assert ("resource::ENV::K3", "resource::FILE::new.txt") in flows
    assert ("resource::ENV::K3", "resource::FILE::old.txt") not in flows
    assert ("resource::ENV::K4", "resource::FILE::rd.txt") not in flows
    assert ("resource::ENV::K5", "resource::FILE::ro.txt") not in flows
    assert not any(dst == "resource::FILE::clean.txt" for _, dst in flows)
    for k, a, b in (
        ("K6", "if1.txt", "if2.txt"),
        ("K7", "for1.txt", "for2.txt"),
        ("K8", "sw1.txt", "sw2.txt"),
    ):
        assert (f"resource::ENV::{k}", f"resource::FILE::{a}") in flows
        assert (f"resource::ENV::{k}", f"resource::FILE::{b}") in flows


def test_rust_handle_writes_unwrap_try_branches_and_controls(tmp_path: Path) -> None:
    files = {
        "m.rs": (
            "use std::fs::File;\nuse std::io::Write;\n"
            'fn unwrap_w() { let s = std::env::var("K1").unwrap(); let mut f = std::fs::File::create("u.txt").unwrap(); f.write_all(s.as_bytes()).unwrap(); }\n'
            'fn try_w() -> std::io::Result<()> { let s = std::env::var("K2").unwrap(); let mut f = std::fs::File::create("t.txt")?; f.write_all(s.as_bytes())?; Ok(()) }\n'
            'fn imp_w() { let s = std::env::var("K3").unwrap(); let mut f = File::create("i.txt").unwrap(); f.write_all(s.as_bytes()).unwrap(); }\n'
            'fn paren_w() { let s = std::env::var("K4").unwrap(); let mut f = (std::fs::File::create("p.txt").unwrap()); f.write_all(s.as_bytes()).unwrap(); }\n'
            'fn ro_w() { let s = std::env::var("K5").unwrap(); let mut f = std::fs::File::open("ro.txt").unwrap(); f.write_all(s.as_bytes()).unwrap(); }\n'
            'fn clean_w() { let mut f = std::fs::File::create("cl.txt").unwrap(); f.write_all("literal".as_bytes()).unwrap(); }\n'
            'fn term_w() { let s = std::env::var("K6").unwrap(); let mut f = std::fs::File::create("tm.txt").unwrap(); f.write_all(&[s.as_bytes().len() as u8]).unwrap(); }\n'
            'fn br_w(c: bool) { let s = std::env::var("K7").unwrap(); let mut f = std::fs::File::create("b1.txt").unwrap(); if c { f = std::fs::File::create("b2.txt").unwrap(); } f.write_all(s.as_bytes()).unwrap(); }\n'
        )
    }
    flows = _run_flow(tmp_path, files)
    assert ("resource::ENV::K1", "resource::FILE::u.txt") in flows
    assert ("resource::ENV::K2", "resource::FILE::t.txt") in flows
    assert ("resource::ENV::K3", "resource::FILE::i.txt") in flows
    assert ("resource::ENV::K4", "resource::FILE::p.txt") in flows
    assert ("resource::ENV::K5", "resource::FILE::ro.txt") not in flows
    assert ("resource::ENV::K6", "resource::FILE::tm.txt") not in flows
    assert not any(dst == "resource::FILE::cl.txt" for _, dst in flows)
    assert ("resource::ENV::K7", "resource::FILE::b1.txt") in flows
    assert ("resource::ENV::K7", "resource::FILE::b2.txt") in flows


def test_java_handle_writes_wrappers_factories_branches_and_controls(
    tmp_path: Path,
) -> None:
    files = {
        "A.java": (
            "import java.io.*;\nimport java.nio.file.*;\n"
            "class A {\n"
            '  void fw() throws Exception { String s = System.getenv("K1"); FileWriter w = new FileWriter("fw.txt"); w.write(s); }\n'
            '  void pw() throws Exception { String s = System.getenv("K2"); PrintWriter w = new PrintWriter("pw.txt"); w.println(s); }\n'
            '  void nested() throws Exception { String s = System.getenv("K3"); BufferedWriter w = new BufferedWriter(new FileWriter("nest.txt")); w.write(s); }\n'
            '  void bound() throws Exception { String s = System.getenv("K4"); FileWriter fw = new FileWriter("bnd.txt"); BufferedWriter w = new BufferedWriter(fw); w.write(s); }\n'
            '  void pwFile() throws Exception { String s = System.getenv("K5"); PrintWriter w = new PrintWriter(new File("pwf.txt")); w.println(s); }\n'
            '  void pathOf() throws Exception { String s = System.getenv("K6"); BufferedWriter w = Files.newBufferedWriter(Path.of("po.txt")); w.write(s); }\n'
            '  void ro() throws Exception { String s = System.getenv("K7"); FileReader r = new FileReader("ro.txt"); r.write(s); }\n'
            '  void clean() throws Exception { FileWriter w = new FileWriter("cl.txt"); w.write("literal"); }\n'
            '  void br(boolean c) throws Exception { String s = System.getenv("K8"); FileWriter w = new FileWriter("b1.txt"); if (c) { w = new FileWriter("b2.txt"); } w.write(s); }\n'
            "}\n"
        ),
        "StaticImp.java": (
            "import static java.nio.file.Path.of;\nimport java.nio.file.Files;\nimport java.io.BufferedWriter;\n"
            "class StaticImp {\n"
            '  void leak() throws Exception { String s = System.getenv("K9"); BufferedWriter w = Files.newBufferedWriter(of("si.txt")); w.write(s); }\n'
            "}\n"
        ),
        "ShadMethod.java": (
            "import static java.nio.file.Path.of;\nimport java.nio.file.Files;\nimport java.nio.file.Path;\nimport java.io.BufferedWriter;\n"
            "class ShadMethod {\n"
            "  static Path of(String p) { return null; }\n"
            '  void leak() throws Exception { String s = System.getenv("K10"); BufferedWriter w = Files.newBufferedWriter(of("sm.txt")); w.write(s); }\n'
            "}\n"
        ),
        "ShadClass.java": (
            "import java.nio.file.Files;\nimport java.io.BufferedWriter;\n"
            "class ShadClass {\n"
            "  static class Path { static java.nio.file.Path of(String p) { return null; } }\n"
            '  void leak() throws Exception { String s = System.getenv("K11"); BufferedWriter w = Files.newBufferedWriter(Path.of("sc.txt")); w.write(s); }\n'
            "}\n"
        ),
    }
    flows = _run_flow(tmp_path, files)
    for k, fname in (
        ("K1", "fw.txt"),
        ("K2", "pw.txt"),
        ("K3", "nest.txt"),
        ("K4", "bnd.txt"),
        ("K5", "pwf.txt"),
        ("K6", "po.txt"),
        ("K8", "b1.txt"),
        ("K8", "b2.txt"),
        ("K9", "si.txt"),
        ("K10", "sm.txt"),
        ("K11", "sc.txt"),
    ):
        assert (f"resource::ENV::{k}", f"resource::FILE::{fname}") in flows, (k, fname)
    assert ("resource::ENV::K7", "resource::FILE::ro.txt") not in flows
    assert not any(dst == "resource::FILE::cl.txt" for _, dst in flows)


def test_csharp_handle_writes_async_controls_and_merged_sql_connection(
    tmp_path: Path,
) -> None:
    files = {
        "A.cs": (
            "using System;\nusing System.IO;\nusing Microsoft.Data.SqlClient;\n"
            "class A {\n"
            '  void Sw() { var s = Environment.GetEnvironmentVariable("K1"); var w = new StreamWriter("sw.txt"); w.Write(s); }\n'
            '  async void SwAsync() { var s = Environment.GetEnvironmentVariable("K2"); var w = new StreamWriter("swa.txt"); await w.WriteLineAsync(s); }\n'
            '  async void Fs() { var s = Environment.GetEnvironmentVariable("K3"); var w = new FileStream("fs.txt", FileMode.Create); await w.WriteAsync(s); }\n'
            '  void Ro() { var s = Environment.GetEnvironmentVariable("K4"); var r = new StreamReader("ro.txt"); r.Write(s); }\n'
            '  void Clean() { var w = new StreamWriter("cl.txt"); w.Write("literal"); }\n'
            '  void SqlMerge(bool c) { var s = Environment.GetEnvironmentVariable("K5"); var conn = new SqlConnection("db1"); if (c) { conn = new SqlConnection("db2"); } var cmd = new SqlCommand("q", conn); cmd.ExecuteNonQuery(s); }\n'
            "}\n"
        )
    }
    flows = _run_flow(tmp_path, files)
    assert ("resource::ENV::K1", "resource::FILE::sw.txt") in flows
    assert ("resource::ENV::K2", "resource::FILE::swa.txt") in flows
    assert ("resource::ENV::K3", "resource::FILE::fs.txt") in flows
    assert ("resource::ENV::K4", "resource::FILE::ro.txt") not in flows
    assert not any(dst == "resource::FILE::cl.txt" for _, dst in flows)
    assert ("resource::ENV::K5", "resource::DATABASE::db1") in flows
    assert ("resource::ENV::K5", "resource::DATABASE::db2") in flows


def test_js_and_ts_write_stream_handles(tmp_path: Path) -> None:
    files = {
        "a.js": (
            "function leak() { const s = process.env.K_JS; const ws = fs.createWriteStream('js.txt'); ws.write(s); }\n"
            "function clean() { const ws = fs.createWriteStream('cl.txt'); ws.write('literal'); }\n"
        ),
        "a.ts": (
            "function leak() { const s = process.env.K_TS; const ws = fs.createWriteStream('ts.txt'); ws.write(s); }\n"
        ),
    }
    flows = _run_flow(tmp_path, files)
    assert ("resource::ENV::K_JS", "resource::FILE::js.txt") in flows
    assert ("resource::ENV::K_TS", "resource::FILE::ts.txt") in flows
    assert not any(dst == "resource::FILE::cl.txt" for _, dst in flows)


def test_c_and_cpp_handle_and_stream_writes(tmp_path: Path) -> None:
    files = {
        "c.c": (
            "#include <stdio.h>\n#include <stdlib.h>\n#include <string.h>\n"
            'void fw() { const char* s = getenv("K1"); FILE* f = fopen("fw.txt", "w"); fwrite(s, 1, strlen(s), f); }\n'
            'void fp() { const char* s = getenv("K2"); FILE* f = fopen("fp.txt", "w"); fprintf(f, "%s", s); }\n'
            'void err() { const char* s = getenv("K3"); fprintf(stderr, "%s", s); }\n'
            'void cl() { FILE* f = fopen("cl.txt", "w"); fwrite("literal", 1, 7, f); }\n'
            'void meta() { FILE* f = fopen("meta.txt", "w"); fwrite("literal", 1, getenv("K4"), f); }\n'
            'void rd() { char* s = getenv("K5"); FILE* f = fopen("rd.txt", "w"); fread(s, 1, 10, f); }\n'
        ),
        "a.cpp": (
            "#include <cstdio>\n#include <cstdlib>\n#include <cstring>\n#include <fstream>\n#include <iostream>\n"
            'void fw() { const char* s = std::getenv("K7"); FILE* f = std::fopen("cppfw.txt", "w"); std::fwrite(s, 1, std::strlen(s), f); }\n'
            'void ins() { const char* s = std::getenv("K8"); std::ofstream out("ins.txt"); out << s; }\n'
            'void chn() { const char* s = std::getenv("K9"); std::ofstream out("chn.txt"); out << "p" << s << "\\n"; }\n'
            'void mth() { const char* s = std::getenv("K10"); std::ofstream out("mth.txt"); out.write(s, strlen(s)); }\n'
            'void mov() { const char* s = std::getenv("K11"); std::ofstream out; out = std::ofstream("mov.txt"); out << s; }\n'
            'void co() { const char* s = std::getenv("K12"); std::cout << s; }\n'
            'void cl() { std::ofstream out("cppcl.txt"); out << "literal"; }\n'
        ),
    }
    flows = _run_flow(tmp_path / "main", files)
    for k, fname in (
        ("K1", "fw.txt"),
        ("K2", "fp.txt"),
        ("K7", "cppfw.txt"),
        ("K8", "ins.txt"),
        ("K9", "chn.txt"),
        ("K10", "mth.txt"),
        ("K11", "mov.txt"),
    ):
        assert (f"resource::ENV::{k}", f"resource::FILE::{fname}") in flows, (k, fname)
    assert ("resource::ENV::K3", "resource::STDERR::<dynamic>") in flows
    assert ("resource::ENV::K12", "resource::STDOUT::<dynamic>") in flows
    assert not any(src == "resource::ENV::K4" and "FILE" in dst for src, dst in flows)
    assert ("resource::ENV::K5", "resource::FILE::rd.txt") not in flows
    assert not any(
        dst in ("resource::FILE::cl.txt", "resource::FILE::cppcl.txt")
        for _, dst in flows
    )

    shadow_flows = _run_flow(
        tmp_path / "shadow",
        {
            "shadow.c": (
                "#include <stdlib.h>\n"
                "void fwrite(const char* data, int a, int b, void* f) { }\n"
                'void leak() { const char* s = getenv("K6"); fwrite(s, 1, 2, 0); }\n'
            )
        },
    )
    assert ("resource::ENV::K6", "resource::FILE::<dynamic>") not in shadow_flows


def test_lua_handle_writes_branches_and_controls(tmp_path: Path) -> None:
    files = {
        "ok.lua": 'local s = os.getenv("K1")\nlocal f = io.open("ok.txt", "w")\nf:write(s)\n',
        "clean.lua": 'local f = io.open("cl.txt", "w")\nf:write("literal")\n',
        "read.lua": 'local s = os.getenv("K2")\nlocal f = io.open("rd.txt", "w")\nf:read(s)\n',
        "branch.lua": (
            'local s = os.getenv("K3")\nlocal f = io.open("b1.txt", "w")\n'
            'if cond then\n  f = io.open("b2.txt", "w")\nend\nf:write(s)\n'
        ),
    }
    flows = _run_flow(tmp_path, files)
    assert ("resource::ENV::K1", "resource::FILE::ok.txt") in flows
    assert ("resource::ENV::K2", "resource::FILE::rd.txt") not in flows
    assert not any(dst == "resource::FILE::cl.txt" for _, dst in flows)
    assert ("resource::ENV::K3", "resource::FILE::b1.txt") in flows
    assert ("resource::ENV::K3", "resource::FILE::b2.txt") in flows
