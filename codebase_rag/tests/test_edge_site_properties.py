# Edge-site locations on CALLS / REFERENCES / INSTANTIATES / IMPORTS (issue #1522).
#
# The graph knew THAT `f` calls `g`, not WHERE. Every call edge now carries the
# span of the call expression plus its argument shape, one edge per site, and
# every IMPORTS edge the span of its statement plus the bound alias and the
# imported symbol, so a consumer can jump to, check, or rewrite the exact site.
from __future__ import annotations

import re
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

import codec.schema_pb2 as pb
from codebase_rag import constants as cs
from codebase_rag.cypher_queries import build_merge_relationship_query
from codebase_rag.services.graph_diff import _rel_map
from codebase_rag.services.protobuf_service import ProtobufFileIngestor
from codebase_rag.tests.conftest import create_and_run_updater
from codebase_rag.types_defs import PropertyDict


def _span(text: str, needle: str, occurrence: int = 0) -> tuple[int, int, int, int]:
    """(line, col, end_line, end_col) of the n-th `needle` in `text`."""
    idx = -1
    for _ in range(occurrence + 1):
        idx = text.index(needle, idx + 1)
    line = text.count("\n", 0, idx) + 1
    col = idx - (text.rfind("\n", 0, idx) + 1)
    end = idx + len(needle)
    end_line = text.count("\n", 0, end) + 1
    end_col = end - (text.rfind("\n", 0, end) + 1)
    return line, col, end_line, end_col


def _edges(
    mock: MagicMock, rel_type: str
) -> list[tuple[str, str, PropertyDict | None]]:
    out = []
    for c in mock.ensure_relationship_batch.call_args_list:
        if c.args[1] != rel_type:
            continue
        props = c.kwargs.get("properties")
        if props is None and len(c.args) > 3:
            props = c.args[3]
        out.append((str(c.args[0][2]), str(c.args[2][2]), props))
    return out


def _site(props: PropertyDict | None) -> tuple[Any, ...]:
    assert props is not None
    return (
        props[cs.KEY_LINE],
        props[cs.KEY_COL],
        props[cs.KEY_END_LINE],
        props[cs.KEY_END_COL],
    )


def _calls_between(
    mock: MagicMock, caller_suffix: str, callee_suffix: str
) -> list[PropertyDict]:
    out = []
    for src, dst, props in _edges(mock, cs.RelationshipType.CALLS):
        if src.endswith(caller_suffix) and dst.endswith(callee_suffix):
            assert props is not None, (src, dst)
            out.append(props)
    return out


def _imports_from(
    mock: MagicMock, module_suffix: str
) -> list[tuple[str, PropertyDict]]:
    return [
        (dst, props)
        for src, dst, props in _edges(mock, cs.RelationshipType.IMPORTS)
        if src.endswith(module_suffix) and props is not None
    ]


# --- Python --------------------------------------------------------------------

PY_UTIL = "def f():\n    return 1\n"
PY_MAIN = (
    "import os\n"
    "from json import loads as jl\n"
    "from .util import f\n"
    "\n"
    "\n"
    "def helper(a, b=1):\n"
    "    return a\n"
    "\n"
    "\n"
    "def caller():\n"
    "    helper(1)\n"
    "    return helper(2, b=3) + f()\n"
)


def _write_python_repo(root: Path) -> None:
    pkg = root / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "util.py").write_text(PY_UTIL, encoding="utf-8")
    (pkg / "main.py").write_text(PY_MAIN, encoding="utf-8")


TS_A = "export function helper(x: number): number {\n  return x;\n}\n"
TS_B = (
    'import { helper as h } from "./a";\n'
    'import * as ns from "./a";\n'
    "\n"
    "export function caller(): number {\n"
    "  return h(1) + h(2, 3) + ns.helper(4);\n"
    "}\n"
)
GO_M = (
    "package p\n"
    "\n"
    'import (\n\t"fmt"\n\tstr "strings"\n)\n'
    "\n"
    "func free(a int) int { return a }\n"
    "\n"
    "func caller() int {\n"
    '\tfmt.Println(str.ToUpper("x"))\n'
    "\treturn free(1) + free(2)\n"
    "}\n"
)
JAVA_A = (
    "package com.x;\n"
    "\n"
    "import java.util.List;\n"
    "\n"
    "public class A {\n"
    "    static int helper(int a) { return a; }\n"
    "    static int caller() { return helper(1) + helper(2); }\n"
    "}\n"
)
RUST_MAIN = (
    "use std::collections::HashMap as Map;\n"
    "\n"
    "fn helper(a: i32) -> i32 {\n"
    "    a\n"
    "}\n"
    "\n"
    "fn main() {\n"
    "    let _m: Map<i32, i32> = Map::new();\n"
    "    helper(1);\n"
    "    helper(2);\n"
    "}\n"
)


def test_core_language_call_and_import_sites(tmp_path: Path) -> None:
    # Python calls and imports
    py_repo = tmp_path / "py"
    py_repo.mkdir()
    _write_python_repo(py_repo)
    py_mock = MagicMock()
    create_and_run_updater(py_repo, py_mock)

    py_sites = sorted(
        (_site(p), p[cs.KEY_ARG_COUNT], p[cs.KEY_KWARG_NAMES])
        for p in _calls_between(py_mock, "pkg.main.caller", "pkg.main.helper")
    )
    assert py_sites == [
        (_span(PY_MAIN, "helper(1)"), 1, []),
        (_span(PY_MAIN, "helper(2, b=3)"), 2, ["b"]),
    ]
    (f_props,) = _calls_between(py_mock, "pkg.main.caller", "pkg.util.f")
    assert _site(f_props) == _span(PY_MAIN, "f()")
    assert f_props[cs.KEY_ARG_COUNT] == 0

    by_alias = {
        props[cs.KEY_ALIAS]: (dst, props)
        for dst, props in _imports_from(py_mock, "pkg.main")
    }
    assert set(by_alias) == {"os", "jl", "f"}
    assert _site(by_alias["os"][1]) == _span(PY_MAIN, "import os")
    assert cs.KEY_IMPORTED_NAME not in by_alias["os"][1]
    assert _site(by_alias["jl"][1]) == _span(PY_MAIN, "from json import loads as jl")
    assert by_alias["jl"][1][cs.KEY_IMPORTED_NAME] == "loads"
    assert by_alias["f"][0].endswith("pkg.util")
    assert _site(by_alias["f"][1]) == _span(PY_MAIN, "from .util import f")
    assert by_alias["f"][1][cs.KEY_IMPORTED_NAME] == "f"

    # TypeScript
    ts_repo = tmp_path / "ts"
    (ts_repo / "src").mkdir(parents=True)
    (ts_repo / "src" / "a.ts").write_text(TS_A, encoding="utf-8")
    (ts_repo / "src" / "b.ts").write_text(TS_B, encoding="utf-8")
    ts_mock = MagicMock()
    create_and_run_updater(ts_repo, ts_mock)
    assert sorted(
        (_site(p), p[cs.KEY_ARG_COUNT])
        for p in _calls_between(ts_mock, "src.b.caller", "src.a.helper")
    ) == [
        (_span(TS_B, "h(1)"), 1),
        (_span(TS_B, "h(2, 3)"), 2),
        (_span(TS_B, "helper(4)"), 1),
    ]
    ts_imports = {
        props[cs.KEY_ALIAS]: props for _dst, props in _imports_from(ts_mock, "src.b")
    }
    assert _site(ts_imports["h"]) == _span(TS_B, 'import { helper as h } from "./a";')
    assert ts_imports["h"][cs.KEY_IMPORTED_NAME] == "helper"
    assert _site(ts_imports["ns"]) == _span(TS_B, 'import * as ns from "./a";')
    assert ts_imports["ns"][cs.KEY_IMPORTED_NAME] == cs.IMPORTED_NAME_WILDCARD

    # Go
    go_repo = tmp_path / "go"
    (go_repo / "p").mkdir(parents=True)
    (go_repo / "p" / "m.go").write_text(GO_M, encoding="utf-8")
    go_mock = MagicMock()
    create_and_run_updater(go_repo, go_mock)
    assert sorted(
        _site(p) for p in _calls_between(go_mock, "p.m.caller", "p.m.free")
    ) == [_span(GO_M, "free(1)"), _span(GO_M, "free(2)")]
    go_imports = {
        props[cs.KEY_ALIAS]: props for _dst, props in _imports_from(go_mock, "p.m")
    }
    assert _site(go_imports["fmt"]) == _span(GO_M, '"fmt"')
    assert _site(go_imports["str"]) == _span(GO_M, 'str "strings"')

    # Java
    java_repo = tmp_path / "repo_java"
    java_pkg = java_repo / "src" / "main" / "java" / "com" / "x"
    java_pkg.mkdir(parents=True)
    (java_pkg / "A.java").write_text(JAVA_A, encoding="utf-8")
    java_mock = MagicMock()
    create_and_run_updater(java_repo, java_mock)
    assert sorted(
        _site(p) for p in _calls_between(java_mock, ".A.caller()", ".A.helper(int)")
    ) == [_span(JAVA_A, "helper(1)"), _span(JAVA_A, "helper(2)")]
    ((_dst, java_props),) = _imports_from(java_mock, "com.x.A")
    assert _site(java_props) == _span(JAVA_A, "import java.util.List;")
    assert java_props[cs.KEY_ALIAS] == "List"
    assert java_props[cs.KEY_IMPORTED_NAME] == "List"

    # Rust
    rs_repo = tmp_path / "repo_rs"
    (rs_repo / "src").mkdir(parents=True)
    (rs_repo / "Cargo.toml").write_text(
        '[package]\nname = "app"\nversion = "0.1.0"\n', encoding="utf-8"
    )
    (rs_repo / "src" / "main.rs").write_text(RUST_MAIN, encoding="utf-8")
    rs_mock = MagicMock()
    create_and_run_updater(rs_repo, rs_mock)
    assert sorted(
        _site(p) for p in _calls_between(rs_mock, "main.main", "main.helper")
    ) == [_span(RUST_MAIN, "helper(1)"), _span(RUST_MAIN, "helper(2)")]
    (rs_props,) = [props for _dst, props in _imports_from(rs_mock, "src.main")]
    assert _site(rs_props) == _span(RUST_MAIN, "use std::collections::HashMap as Map;")
    assert rs_props[cs.KEY_ALIAS] == "Map"
    assert rs_props[cs.KEY_IMPORTED_NAME] == "HashMap"


def _call_row(
    line: int, col: int
) -> tuple[tuple[str, str, str], str, tuple[str, str, str], PropertyDict]:
    return (
        ("Function", "qualified_name", "p.m.caller"),
        "CALLS",
        ("Function", "qualified_name", "p.m.helper"),
        {
            cs.KEY_LINE: line,
            cs.KEY_COL: col,
            cs.KEY_END_LINE: line,
            cs.KEY_END_COL: col + 9,
            cs.KEY_ARG_COUNT: 1,
            cs.KEY_KWARG_NAMES: [],
        },
    )


def test_sink_merge_key_protobuf_export_and_inbound_edge_restore(
    tmp_path: Path,
) -> None:
    from codebase_rag.graph_updater import GraphUpdater
    from codebase_rag.parser_loader import load_parsers

    for rel in (
        cs.RelationshipType.CALLS,
        cs.RelationshipType.REFERENCES,
        cs.RelationshipType.INSTANTIATES,
    ):
        assert cs.MERGE_KEY_PROPS_BY_REL[rel.value] == (cs.KEY_LINE, cs.KEY_COL)
    assert cs.MERGE_KEY_PROPS_BY_REL[cs.RelationshipType.IMPORTS.value] == (
        cs.KEY_LINE,
        cs.KEY_COL,
        cs.KEY_ALIAS,
    )
    query = build_merge_relationship_query(
        "Function",
        "qualified_name",
        "CALLS",
        "Function",
        "qualified_name",
        has_props=True,
        merge_key_props=cs.MERGE_KEY_PROPS_BY_REL["CALLS"],
    )
    assert (
        "MERGE (a)-[r:CALLS {line: row.props.line, col: row.props.col}]->(b)" in query
    )

    out = tmp_path / "out"
    out.mkdir()
    ingestor = ProtobufFileIngestor(str(out), split_index=False)
    for spec in ("p.m.caller", "p.m.helper"):
        ingestor.ensure_node_batch(
            "Function", {"qualified_name": spec, "name": spec.rsplit(".", 1)[-1]}
        )
    ingestor.ensure_relationship_batch(*_call_row(11, 4))
    ingestor.ensure_relationship_batch(*_call_row(12, 11))
    ingestor.ensure_relationship_batch(*_call_row(11, 4)[:3])
    ingestor.ensure_relationship_batch(*_call_row(11, 4)[:3])
    ingestor.flush_all()

    index = pb.GraphCodeIndex()
    index.ParseFromString((out / "index.bin").read_bytes())
    calls = [r for r in index.relationships if r.type == pb.Relationship.CALLS]
    assert len(calls) == 3
    sited = sorted(
        (int(p["line"]), int(p["col"]), int(p["arg_count"]))
        for p in (dict(r.properties) for r in calls)
        if "line" in p
    )
    assert sited == [(11, 4, 1), (12, 11, 1)]
    (bare,) = [r for r in calls if "line" not in r.properties]
    assert bare.source_id == "p.m.caller"
    assert _rel_map([index]) == {("p.m.caller", "CALLS", "p.m.helper"): {}}

    # Incremental update restores inbound edges with their original site properties.
    sink = MagicMock()
    site = {cs.KEY_LINE: 5, cs.KEY_COL: 4, cs.KEY_END_LINE: 5, cs.KEY_END_COL: 9}
    parsers, queries = load_parsers()
    repo = tmp_path / "restore_repo"
    repo.mkdir()
    updater = GraphUpdater(sink, repo, parsers, queries, project_name="proj")
    updater.function_registry["proj.pkg.util.helper"] = cs.NodeLabel.FUNCTION.value
    updater._restore_inbound_edges(
        [
            {
                cs.KEY_CALLER_LABEL: cs.NodeLabel.FUNCTION.value,
                cs.KEY_CALLER_QN: "proj.main.main",
                cs.KEY_REL: cs.RelationshipType.CALLS.value,
                cs.KEY_TARGET_LABEL: cs.NodeLabel.FUNCTION.value,
                cs.KEY_TARGET_QN: "proj.pkg.util.helper",
                cs.KEY_PROPS: dict(site),
            },
            {
                cs.KEY_CALLER_LABEL: cs.NodeLabel.MODULE.value,
                cs.KEY_CALLER_QN: "proj.main",
                cs.KEY_REL: cs.RelationshipType.IMPORTS.value,
                cs.KEY_TARGET_LABEL: cs.NodeLabel.MODULE.value,
                cs.KEY_TARGET_QN: "proj.pkg.util",
                cs.KEY_PROPS: {},
            },
        ]
    )
    restore_calls = sink.ensure_relationship_batch.call_args_list
    assert len(restore_calls) == 2
    assert restore_calls[0].kwargs[cs.KEY_PROPERTIES] == site
    assert restore_calls[1].kwargs[cs.KEY_PROPERTIES] is None
    assert "properties(r) AS props" in cs.CYPHER_INBOUND_EDGES


def _import_props(mock: MagicMock, module_suffix: str) -> dict[str, PropertyDict]:
    """alias -> site props for every sited IMPORTS edge out of one module."""
    return {
        str(props[cs.KEY_ALIAS]): props
        for _dst, props in _imports_from(mock, module_suffix)
        if cs.KEY_ALIAS in props
    }


CSHARP_SRC = "using System.Text;\nusing IO = System.IO;\n\nclass A { }\n"
CPP_SRC = '#include <vector>\n#include "util.h"\n\nint main() { return 0; }\n'
PHP_SRC = "<?php\nuse App\\Models\\User as U;\nuse App\\Helpers\\Fmt;\n\nclass A {}\n"
DART_SRC = (
    "import 'package:flutter/material.dart';\nimport 'util.dart';\n\nclass A {}\n"
)
DART_PREFIXED_SRC = "import 'util.dart' as u;\n\nclass A {}\n"
LUA_SRC = "local Person = require('person')\nlocal json = require('json')\n"
SCALA_SRC = (
    "package com.example\n"
    "import scala.collection.mutable.{Map => MMap}\n"
    "import scala.util.Try\n"
    "import scala.io._\n\n"
    "object Solo { def run(): Int = 1 }\n"
)

_OTHER_IMPORT_CASES: list[
    tuple[str, str, str, dict[str, str], dict[str, tuple[str, str]]]
] = [
    (
        "c_sharp",
        "A.cs",
        CSHARP_SRC,
        {},
        {"Text": ("using System.Text;", "Text"), "IO": ("using IO = System.IO;", "IO")},
    ),
    (
        "cpp",
        "main.cpp",
        CPP_SRC,
        {"util.h": "int util();\n"},
        {
            "vector": ("#include <vector>\n", "vector"),
            "util": ('#include "util.h"\n', "util.h"),
        },
    ),
    (
        "php",
        "a.php",
        PHP_SRC,
        {},
        {
            "U": ("use App\\Models\\User as U;", "User"),
            "Fmt": ("use App\\Helpers\\Fmt;", "Fmt"),
        },
    ),
    (
        "dart",
        "a.dart",
        DART_SRC,
        {"util.dart": "int util() => 1;\n"},
        {
            "material": (
                "import 'package:flutter/material.dart';",
                "package:flutter/material.dart",
            ),
            "util": ("import 'util.dart';", "util.dart"),
        },
    ),
    (
        "lua",
        "main.lua",
        LUA_SRC,
        {"person.lua": "local Person = {}\nreturn Person\n"},
        {
            "Person": ("require('person')", "person"),
            "json": ("require('json')", "json"),
        },
    ),
    (
        "scala",
        "a.scala",
        SCALA_SRC,
        {},
        {
            "MMap": ("import scala.collection.mutable.{Map => MMap}", "Map"),
            "Try": ("import scala.util.Try", "Try"),
        },
    ),
]


def test_every_other_import_handler_wildcard_and_prefix_records_site(
    tmp_path: Path,
) -> None:
    for grammar, filename, src, extra_files, expected in _OTHER_IMPORT_CASES:
        repo = tmp_path / f"repo_{grammar}"
        repo.mkdir()
        for name, body in extra_files.items():
            (repo / name).write_text(body, encoding="utf-8")
        (repo / filename).write_text(src, encoding="utf-8")
        mock = MagicMock()
        try:
            create_and_run_updater(repo, mock, skip_if_missing=grammar)
        except pytest.skip.Exception:
            continue
        sited = _import_props(mock, Path(filename).stem)
        for alias, (needle, imported_name) in expected.items():
            assert alias in sited, (grammar, alias, sorted(sited))
            assert _site(sited[alias]) == _span(src, needle), (grammar, alias)
            assert sited[alias][cs.KEY_IMPORTED_NAME] == imported_name, (grammar, alias)
        if grammar == "scala":
            wildcard = [
                props
                for dst, props in _imports_from(mock, ".a")
                if dst.rpartition(".")[2] == "io" and "scala" in dst.split(".")
            ]
            (w_props,) = wildcard
            assert _site(w_props) == _span(SCALA_SRC, "import scala.io._")
            assert cs.KEY_ALIAS not in w_props

    # Dart `as u` prefix binding carries its site too.
    dart_pref = tmp_path / "dart_prefix"
    dart_pref.mkdir()
    (dart_pref / "util.dart").write_text("int util() => 1;\n", encoding="utf-8")
    (dart_pref / "a.dart").write_text(DART_PREFIXED_SRC, encoding="utf-8")
    dart_mock = MagicMock()
    try:
        create_and_run_updater(dart_pref, dart_mock, skip_if_missing="dart")
    except pytest.skip.Exception:
        return
    out_of_a = [
        props
        for src, _dst, props in _edges(dart_mock, cs.RelationshipType.IMPORTS)
        if src.endswith(".a")
    ]
    assert out_of_a
    assert all(props is not None and cs.KEY_LINE in props for props in out_of_a)
    assert _site(_import_props(dart_mock, ".a")["u"]) == _span(
        DART_PREFIXED_SRC, "import 'util.dart' as u;"
    )


CPP_CONSTRUCTIONS = (
    "class Point {\n"
    " public:\n"
    "  Point(int x, int y) : x_(x), y_(y) {}\n"
    "  int x_;\n"
    "  int y_;\n"
    "};\n"
    "\n"
    "class Line : public Point {\n"
    " public:\n"
    "  Line() : Point(0, 0) {}\n"
    "};\n"
    "\n"
    "Point make() { return {1, 2}; }\n"
    "\n"
    "int main() {\n"
    "  Point origin(3, 4);\n"
    "  return origin.x_;\n"
    "}\n"
)


def test_cpp_constructions_and_value_reference_sites(tmp_path: Path) -> None:
    # Dict-value reference carries span only (no arg_count).
    ref_repo = tmp_path / "ref"
    ref_repo.mkdir()
    src = 'def helper():\n    return 1\n\n\ndef build():\n    return {"k": helper}\n'
    (ref_repo / "m.py").write_text(src, encoding="utf-8")
    ref_mock = MagicMock()
    create_and_run_updater(ref_repo, ref_mock)
    found_any = False
    for rel_type in (cs.RelationshipType.CALLS, cs.RelationshipType.REFERENCES):
        matches = [
            props
            for s, d, props in _edges(ref_mock, rel_type)
            if s.endswith("m.build") and d.endswith("m.helper") and props is not None
        ]
        if matches:
            found_any = True
            (props,) = matches
            assert _site(props) == _span(src, "helper", occurrence=1)
            assert cs.KEY_ARG_COUNT not in props
    assert found_any

    # C++ declaration, member-initializer and braced-return constructions carry sites.
    cpp_repo = tmp_path / "cpp"
    cpp_repo.mkdir()
    (cpp_repo / "main.cpp").write_text(CPP_CONSTRUCTIONS, encoding="utf-8")
    cpp_mock = MagicMock()
    create_and_run_updater(cpp_repo, cpp_mock, skip_if_missing="cpp")

    def sites(caller_suffix: str) -> set[tuple[Any, ...]]:
        found = set()
        for rel in (cs.RelationshipType.CALLS, cs.RelationshipType.INSTANTIATES):
            for src_id, dst_id, props in _edges(cpp_mock, rel):
                if (
                    re.search(rf"{re.escape(caller_suffix)}(\(|$)", src_id)
                    and "Point" in dst_id
                ):
                    assert props is not None, (src_id, dst_id)
                    found.add(_site(props))
        return found

    assert sites(".main") == {_span(CPP_CONSTRUCTIONS, "Point origin(3, 4);")}
    assert sites(".Line.Line") == {_span(CPP_CONSTRUCTIONS, "Point(0, 0)")}
    assert sites(".make") == {_span(CPP_CONSTRUCTIONS, "return {1, 2};")}


def test_rust_sub_scope_reparse_and_call_site_cache_identity(temp_repo: Path) -> None:
    from codebase_rag.parser_loader import load_parsers
    from codebase_rag.parsers.call_processor import CallProcessor
    from codebase_rag.parsers.import_processor import ImportProcessor

    parsers, queries = load_parsers()

    # Call-site cache must key by node object, not recycled node.id.
    if cs.SupportedLanguage.PYTHON in parsers:
        py_parser = parsers[cs.SupportedLanguage.PYTHON]

        def first_call(source: str) -> Any:
            tree = py_parser.parse(source.encode())
            stack = [tree.root_node]
            while stack:
                node = stack.pop()
                if node.type == "call":
                    return node
                stack.extend(node.children)
            raise AssertionError("no call node")

        ingestor = MagicMock()
        cp = CallProcessor.__new__(CallProcessor)
        cp.ingestor = ingestor
        cp._site_node = None
        cp._site_cache = None
        cp._resolution = cs.EdgeResolution.EXACT
        src_a, src_b = "f(1)\n", "g(1, 2, k=3)\n"
        call_a, call_b = first_call(src_a), first_call(src_b)
        cp._site_node = call_a
        cp._emit_rel(
            ("Function", "qualified_name", "x"),
            "CALLS",
            ("Function", "qualified_name", "f"),
        )
        cp._site_node = call_b
        cp._emit_rel(
            ("Function", "qualified_name", "x"),
            "CALLS",
            ("Function", "qualified_name", "g"),
        )
        (first, second) = ingestor.ensure_relationship_batch.call_args_list
        assert first.kwargs["properties"][cs.KEY_ARG_COUNT] == 1
        assert second.kwargs["properties"][cs.KEY_ARG_COUNT] == 3
        assert second.kwargs["properties"][cs.KEY_KWARG_NAMES] == ["k"]
        assert _site(second.kwargs["properties"]) == _span(src_b, "g(1, 2, k=3)")
        assert cp._site_cache is not None
        assert cp._site_cache[0] is call_b

    # Rust sub-scope reparse retracts own entries and preserves sibling writers' entries.
    if cs.SupportedLanguage.RUST not in parsers:
        pytest.skip("rust parser not available")

    def run_parse(proc: ImportProcessor, mod_qn: str, source: str) -> None:
        tree = parsers[cs.SupportedLanguage.RUST].parse(source.encode())
        proc.parse_imports(tree.root_node, mod_qn, cs.SupportedLanguage.RUST, queries)

    p1 = ImportProcessor(repo_path=temp_repo, project_name="p")
    run_parse(
        p1, "p.src.worker", "mod nested {\n    use std::fmt::Display as Inline;\n}\n"
    )
    assert set(p1._import_sites["p.src.worker.nested"]) == {"Inline"}
    run_parse(
        p1, "p.src.worker", "mod nested {\n    use std::fmt::Debug as Replacement;\n}\n"
    )
    assert set(p1._import_sites["p.src.worker.nested"]) == {"Replacement"}
    run_parse(p1, "p.src.worker", "fn main() {}\n")
    assert "p.src.worker.nested" not in p1._import_sites

    p2 = ImportProcessor(repo_path=temp_repo, project_name="p")
    scope = "p.src.a.b"
    run_parse(p2, "p.src.a", "mod b {\n    use std::fmt::Display as Shared;\n}\n")
    run_parse(p2, scope, "use std::fmt::Debug as Shared;\n")
    child_site = p2._import_sites[scope]["Shared"]
    assert child_site[cs.KEY_IMPORTED_NAME] == "Debug"
    run_parse(p2, "p.src.a", "fn main() {}\n")
    assert p2._import_sites[scope]["Shared"] is child_site

    p3 = ImportProcessor(repo_path=temp_repo, project_name="p")
    run_parse(p3, scope, "use std::fmt::Debug as Own;\n")
    run_parse(p3, "p.src.a", "mod b {\n    use std::fmt::Display as Inline;\n}\n")
    inline_site = p3._import_sites[scope]["Inline"]
    run_parse(p3, scope, "use std::fmt::Write as Own2;\n")
    assert p3._import_sites[scope]["Inline"] is inline_site
    assert "Own" not in p3._import_sites[scope]
    assert "Own2" in p3._import_sites[scope]
