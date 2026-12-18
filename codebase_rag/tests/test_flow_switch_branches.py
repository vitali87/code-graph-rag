# Switch-family path-sensitivity for Python match and the lean non-Python flow walk.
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


def test_python_match_arm_isolation_and_irrefutable_patterns(tmp_path: Path) -> None:
    files = {
        "m.py": (
            "import os\n\n"
            "def f_other_arm(x):\n    s = os.getenv('K_OTHER')\n"
            "    match x:\n        case 1: s = 'clean'\n        case 2: pass\n    print(s)\n"
            "def f_wild(x):\n    s = os.getenv('K_WILD')\n"
            "    match x:\n        case 1: s = 'clean'\n        case _: s = 'clean'\n    print(s)\n"
            "def f_cap(x):\n    s = os.getenv('K_CAP')\n"
            "    match x:\n        case 1: s = 'clean'\n        case other: s = 'clean'\n    print(s)\n"
            "def f_as(x):\n    s = os.getenv('K_AS')\n"
            "    match x:\n        case _ as y: s = 'clean'\n    print(s)\n"
            "def f_or_wild(x):\n    s = os.getenv('K_ORW')\n"
            "    match x:\n        case 1 | _: s = 'clean'\n    print(s)\n"
            "def f_or_cap(x):\n    s = os.getenv('K_ORC')\n"
            "    match x:\n        case 1 | other: s = 'clean'\n    print(s)\n"
            "def f_or_ref(x):\n    s = os.getenv('K_ORR')\n"
            "    match x:\n        case 1 | 2: s = 'clean'\n    print(s)\n"
            "def f_seq(x):\n    s = os.getenv('K_SEQ')\n"
            "    match x:\n        case [a, b]: s = 'clean'\n    print(s)\n"
            "def f_guard(x, cond):\n    s = os.getenv('K_GRD')\n"
            "    match x:\n        case _ if cond: s = 'clean'\n    print(s)\n"
            "def f_excl(x):\n    s = 'clean'\n"
            "    match x:\n        case 1: s = os.getenv('K_EXCL')\n        case 2: print(s)\n"
        )
    }
    flows = _run_flow(tmp_path, files)
    for k in ("K_OTHER", "K_ORR", "K_SEQ", "K_GRD"):
        assert (f"resource::ENV::{k}", "resource::STDOUT::<dynamic>") in flows, k
    for k in ("K_WILD", "K_CAP", "K_AS", "K_ORW", "K_ORC", "K_EXCL"):
        assert (f"resource::ENV::{k}", "resource::STDOUT::<dynamic>") not in flows, k


def test_go_switch_type_switch_select_and_fallthrough(tmp_path: Path) -> None:
    files = {
        "main.go": (
            'package main\n\nimport "os"\n\n'
            'func otherArm(x int) { s := os.Getenv("K1"); switch x { case 1: s = "clean"; case 2: _ = x }; os.WriteFile("f1.txt", []byte(s), 0644) }\n'
            'func allDef(x int) { s := os.Getenv("K2"); switch x { case 1: s = "clean"; default: s = "clean" }; os.WriteFile("f2.txt", []byte(s), 0644) }\n'
            'func excl(x int) { s := "clean"; switch x { case 1: s = os.Getenv("K3"); case 2: os.WriteFile("f3.txt", []byte(s), 0644) } }\n'
            'func fall(x int) { s := "clean"; switch x { case 1: s = os.Getenv("K4"); fallthrough; case 2: os.WriteFile("f4.txt", []byte(s), 0644) } }\n'
            'func typeSw(x any) { s := os.Getenv("K5"); switch v := x.(type) { case int: s = "clean"; _ = v; case string: _ = v }; os.WriteFile("f5.txt", []byte(s), 0644) }\n'
            'func sel(ch chan int) { s := os.Getenv("K6"); select { case <-ch: s = "clean"; default: }; os.WriteFile("f6.txt", []byte(s), 0644) }\n'
        )
    }
    flows = _run_flow(tmp_path, files)
    for k, fn in (
        ("K1", "f1.txt"),
        ("K4", "f4.txt"),
        ("K5", "f5.txt"),
        ("K6", "f6.txt"),
    ):
        assert (f"resource::ENV::{k}", f"resource::FILE::{fn}") in flows, k
    for k, fn in (("K2", "f2.txt"), ("K3", "f3.txt")):
        assert (f"resource::ENV::{k}", f"resource::FILE::{fn}") not in flows, k


def test_java_switch_colon_arrow_break_and_fallthrough(tmp_path: Path) -> None:
    files = {
        "A.java": (
            "class A {\n"
            '  void colon(int x) { String s = System.getenv("K1"); switch (x) { case 1: s = "safe"; break; case 2: break; } System.out.println(s); }\n'
            '  void arrow(int x) { String s = System.getenv("K2"); switch (x) { case 1 -> { s = "safe"; } default -> {} } System.out.println(s); }\n'
            '  void stacked(int x) { String s = System.getenv("K3"); switch (x) { case 1: default: s = "safe"; break; } System.out.println(s); }\n'
            '  void condBrk(int x, boolean c) { String s = System.getenv("K4"); switch (x) { case 1: if (c) break; s = "safe"; break; default: s = "safe"; break; } System.out.println(s); }\n'
            '  void loopBrk(int x) { String s = System.getenv("K5"); switch (x) { case 1: while (true) { break; } s = "safe"; break; default: s = "safe"; break; } System.out.println(s); }\n'
            '  void noFall(int x) { String s = "clean"; switch (x) { case 1: s = System.getenv("K6"); break; case 2: System.out.println(s); break; } }\n'
            '  void fall(int x) { String s = "clean"; switch (x) { case 1: s = System.getenv("K7"); case 2: System.out.println(s); break; } }\n'
            "}\n"
        )
    }
    flows = _run_flow(tmp_path, files)
    for k in ("K1", "K2", "K4", "K7"):
        assert (f"resource::ENV::{k}", "resource::STDOUT::<dynamic>") in flows, k
    for k in ("K3", "K5", "K6"):
        assert (f"resource::ENV::{k}", "resource::STDOUT::<dynamic>") not in flows, k


def test_cpp_and_js_switch_and_do_while_taint(tmp_path: Path) -> None:
    files = {
        "main.cpp": (
            "#include <cstdlib>\n#include <iostream>\n"
            'void work(int x) { const char* s = getenv("K_CPP"); switch (x) { case 1: s = "safe"; break; default: break; } std::cout << s; }\n'
        ),
        "m.js": (
            "export function swKill(x) { let s = process.env.K_JS1; switch (x) { case 1: s = 'safe'; break; default: break } console.log(s) }\n"
            "export function swFall(x) { let s = 'clean'; switch (x) { case 1: s = process.env.K_JS2; case 2: console.log(s); break } }\n"
            "export function doWhile(x) { let s = ''; do { console.log(s); s = process.env.K_JS3 } while (x) }\n"
        ),
    }
    flows = _run_flow(tmp_path, files)
    for k in ("K_CPP", "K_JS1", "K_JS2", "K_JS3"):
        assert (f"resource::ENV::{k}", "resource::STDOUT::<dynamic>") in flows, k
