# Path-sensitivity completion for the lean non-Python flow walk (issue #714),
# Lua flows (#1175), and TypeScript parameter decorator scopes (#1196).
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from codebase_rag import constants as cs
from codebase_rag.capture import resolve_capture
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers

FLOWS_TO = cs.RelationshipType.FLOWS_TO.value
_CAPTURE_IO = resolve_capture([cs.CaptureGroup.IO.value])


def _run_flow(tmp_path: Path, files: dict[str, str]) -> set[tuple[str, str]]:
    parsers, queries = load_parsers()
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


def test_go_and_rust_loops_if_and_match_branches(tmp_path: Path) -> None:
    files = {
        "main.go": (
            'package main\n\nimport "os"\n\n'
            'func carried(s string) { for i := 0; i < 2; i++ { os.WriteFile("g1.txt", []byte(s), 0644); s = os.Getenv("KG1") } }\n'
            'func skipKill(xs []string) { s := os.Getenv("KG2"); for range xs { s = "safe" }; os.WriteFile("g2.txt", []byte(s), 0644) }\n'
            'func postKill(n int) { s := os.Getenv("KG3"); for i := 0; i < n; s = "safe" {}; os.WriteFile("g3.txt", []byte(s), 0644) }\n'
        ),
        "main.rs": (
            'fn if_br(c: bool) { let mut s = std::env::var("KR1").unwrap(); if c { s = String::new(); } std::fs::write("r1.txt", &s).unwrap(); }\n'
            'fn match_br(n: u8) { let mut s = std::env::var("KR2").unwrap(); match n { 1 => { s = String::new(); } _ => {} } std::fs::write("r2.txt", &s).unwrap(); }\n'
            'fn loop_kill() { let mut s = std::env::var("KR3").unwrap(); loop { s = String::new(); break; } std::fs::write("r3.txt", &s).unwrap(); }\n'
        ),
    }
    flows = _run_flow(tmp_path, files)
    for k, fn in (
        ("KG1", "g1.txt"),
        ("KG2", "g2.txt"),
        ("KG3", "g3.txt"),
        ("KR1", "r1.txt"),
        ("KR2", "r2.txt"),
    ):
        assert (f"resource::ENV::{k}", f"resource::FILE::{fn}") in flows, k
    assert ("resource::ENV::KR3", "resource::FILE::r3.txt") not in flows


def test_java_and_cpp_try_catch_twr_and_loops(tmp_path: Path) -> None:
    files = {
        "A.java": (
            "class A {\n"
            "  void risky() {}\n"
            '  void catchPre() { String s = System.getenv("KJ1"); try { s = "safe"; risky(); } catch (Exception e) { System.out.println(s); } }\n'
            '  void whileSkip(boolean c) { String s = System.getenv("KJ2"); while (c) { s = "safe"; } System.out.println(s); }\n'
            '  void forUpd(int n) { String s = System.getenv("KJ3"); for (int i = 0; i < n; s = "safe") { System.out.println(s); } }\n'
            '  void twr() throws Exception { try (String s = System.getenv("KJ4")) { System.out.println(s); } }\n'
            '  void doKill(boolean c) { String s = System.getenv("KJ5"); do { s = "safe"; } while (c); System.out.println(s); }\n'
            "}\n"
        ),
        "main.cpp": (
            "#include <cstdio>\n#include <cstdlib>\n#include <iostream>\n"
            'void catchPre() { const char* s = getenv("KC1"); try { s = "safe"; risky(); } catch (...) { std::cout << s; } }\n'
            'void forCarried() { const char* s = ""; for (int i = 0; i < 2; i++) { printf(s); s = getenv("KC2"); } }\n'
            'void forUpd(int n) { const char* s = getenv("KC3"); for (int i = 0; i < n; s = "") {} printf(s); }\n'
            'void doCond() { const char* s = ""; do { s = getenv("KC4"); } while (printf(s) > 0); }\n'
        ),
    }
    flows = _run_flow(tmp_path, files)
    for k in ("KJ1", "KJ2", "KJ3", "KJ4", "KC1", "KC2", "KC3", "KC4"):
        assert (f"resource::ENV::{k}", "resource::STDOUT::<dynamic>") in flows, k
    assert ("resource::ENV::KJ5", "resource::STDOUT::<dynamic>") not in flows


def test_lua_flows_and_ts_parameter_decorator_scopes(tmp_path: Path) -> None:
    files = {
        "m.lua": (
            'function f1()\n  print(os.getenv("KL1"))\nend\n'
            'function f2()\n  io.write(os.getenv("KL2"))\nend\n'
            'function f3()\n  local s = os.getenv("KL3")\n  print(s)\nend\n'
            'function f4()\n  local s = os.getenv("KL4")\n  s = "safe"\n  print(s)\nend\n'
        ),
        "dec_pos.ts": (
            "const t = process.env.KT_POS;\n"
            "class C { m(@inject(t) x: any) {} }\n"
            "function inject(x: any) { console.log(x); return (a: any, b: any, c: any) => {}; }\n"
        ),
        "dec_def.ts": (
            "const t = process.env.KT_DEF;\n"
            "class C { m(x: any = process.env.KT_DEF) {} }\n"
        ),
        "dec_both.ts": (
            "const t = process.env.KT_BOTH;\n"
            "class C { m(@inject(1) x: any = process.env.KT_BOTH) {} }\n"
            "function inject(x: any) { console.log(x); return (a: any, b: any, c: any) => {}; }\n"
        ),
        "dec_clean.ts": (
            'class C { m(@inject("lit") x: any) {} }\n'
            "function inject(x: any) { console.log(x); return (a: any, b: any, c: any) => {}; }\n"
        ),
        "dec_defcls.ts": (
            "const t = process.env.KT_DEFCLS;\n"
            "class C { m(x: any = class { n(@inject(t) y: any) {} }) {} }\n"
            "function inject(x: any) { console.log(x); return (a: any, b: any, c: any) => {}; }\n"
        ),
        "dec_arrow.ts": (
            "const t = process.env.KT_ARROW;\n"
            "const f = () => class { n(@inject(t) y: any) {} };\n"
            "function inject(x: any) { console.log(x); return (a: any, b: any, c: any) => {}; }\n"
        ),
    }
    flows = _run_flow(tmp_path, files)
    for k in ("KL1", "KL2", "KL3", "KT_POS"):
        assert (f"resource::ENV::{k}", "resource::STDOUT::<dynamic>") in flows, k
    for k in ("KL4", "KT_DEF", "KT_BOTH", "KT_DEFCLS", "KT_ARROW"):
        assert (f"resource::ENV::{k}", "resource::STDOUT::<dynamic>") not in flows, k
