"""A callback binding can hide a same-named declaration (#3142)."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag.tests.conftest import get_relationships, run_updater


@pytest.mark.parametrize(
    ("language", "filename", "source"),
    [
        (
            "c_sharp",
            "M.cs",
            """
using System;
class M {
    static int Each(int i) => i;
    static int Apply(Func<int,int> Each) => Each(2);
    static int Local() { Func<int,int> Each = i => i + 1; return Each(3); }
    static int Direct() => Each(4);
    static int Qualified(Func<int,int> Each) => M.Each(1);
    static int Nested() { int Each(int n) => n; return Each(2); }
    static Func<int> Capture(Func<int,int> Each) => () => Each(3);
}
""",
        ),
        (
            "cpp",
            "m.cpp",
            """
#include <functional>
int Each(int n) { return n; }
int Apply(std::function<int(int)> Each) { return Each(1); }
int Pointer(int (*Each)(int)) { return Each(1); }
int Local() { auto Each = [](int n) { return n; }; return Each(3); }
int Direct() { return Each(4); }
int Qualified(int (*Each)(int)) { return ::Each(1); }
""",
        ),
        (
            "rust",
            "lib.rs",
            """
fn Each(i: i32) -> i32 { i }
fn Apply(Each: impl Fn(i32) -> i32) -> i32 { Each(1) }
fn Local() -> i32 { let Each = |i: i32| i * 2; Each(2) }
fn Direct() -> i32 { Each(3) }
fn Nested() -> i32 { fn Each(i: i32) -> i32 { i + 2 } Each(4) }
fn Capture(Each: fn(i32) -> i32) -> i32 { (|| Each(1))() }
""",
        ),
        (
            "lua",
            "m.lua",
            """
local M = {}
local function Each(i) return i end
function M.Apply(Each) return Each(1) end
function M.Direct() return Each(2) end
function M.Capture(Each) return function() return Each(3) end end
function M.Local() local Each = function(i) return i+1 end return Each(4) end
return M
""",
        ),
    ],
)
def test_bare_callbacks_and_real_declarations(
    temp_repo: Path, mock_ingestor: MagicMock, language: str, filename: str, source: str
) -> None:
    (temp_repo / filename).write_text(source, encoding="utf-8")
    run_updater(temp_repo, mock_ingestor, skip_if_missing=language)
    calls = {
        (str(c.args[0][2]), str(c.args[2][2]))
        for c in get_relationships(mock_ingestor, "CALLS")
    }
    outer = {dst for src, dst in calls if ".Direct" in src and ".Each" in dst}
    assert len(outer) == 1, calls
    assert not {
        (src, dst)
        for src, dst in calls
        if dst in outer and ".Direct" not in src and ".Qualified" not in src
    }
    if language in ("c_sharp", "rust"):
        assert any(
            ".Nested" in src and ".Each" in dst and dst not in outer
            for src, dst in calls
        )
    if language == "lua":
        assert any(".Local" in src and dst not in outer for src, dst in calls)
    if language == "c_sharp":
        assert any(".Qualified" in src and dst in outer for src, dst in calls)


def test_rust_block_and_closure_parameter_hide_import_only_in_scope(
    temp_repo: Path,
    mock_ingestor: MagicMock,
) -> None:
    (temp_repo / "other.rs").write_text(
        "pub fn parse(s: &str) -> usize { s.len() }\n", encoding="utf-8"
    )
    (temp_repo / "lib.rs").write_text(
        "mod other;\nuse other::parse;\nfn run() {\n"
        '    parse("before");\n'
        '    { let parse = |s: &str| s.len(); parse("inner"); }\n'
        '    let invoke = |parse: fn(&str) -> usize| parse("arg");\n'
        '    parse("after");\n}\n',
        encoding="utf-8",
    )
    run_updater(temp_repo, mock_ingestor, skip_if_missing="rust")
    calls = [
        c
        for c in get_relationships(mock_ingestor, "CALLS")
        if c.args[2][2].endswith(".parse")
    ]
    assert len(calls) == 2, calls


def test_lua_forward_declaration_and_parameter_are_distinct(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    (temp_repo / "app.lua").write_text(
        "local visit\n"
        "local function later() return visit(1) end\n"
        "local function apply(visit) return visit(2) end\n"
        "visit = function(i) return i end\n"
        "return {later, apply}\n",
        encoding="utf-8",
    )
    run_updater(temp_repo, mock_ingestor, skip_if_missing="lua")
    callers = {
        c.args[0][2].split(".")[-1]
        for c in get_relationships(mock_ingestor, "CALLS")
        if c.args[2][2].endswith(".visit")
    }
    assert callers == {"later"}


def test_cpp_local_prototype_still_calls_the_declared_function(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    (temp_repo / "app.cpp").write_text(
        "int each(int i) { return i; }\nint run() { int each(int); return each(1); }\n",
        encoding="utf-8",
    )
    run_updater(temp_repo, mock_ingestor, skip_if_missing="cpp")
    assert any(
        c.args[0][2].endswith(".run") and c.args[2][2].endswith(".each")
        for c in get_relationships(mock_ingestor, "CALLS")
    )
