"""Calls that name their target in a string argument."""

from __future__ import annotations

import random
from collections import defaultdict
from pathlib import Path

import pytest
from cgr_graph_rs import Engine

from codebase_rag.function_registry import FunctionRegistryTrie
from codebase_rag.parsers.string_call import (
    StringCallSpec,
    literal_target,
    load_string_call_specs,
    string_call_target,
)
from codebase_rag.types_defs import NodeType

SPECS = (StringCallSpec(callee="callSp", arg_index=0),)


def _write_config(tmp_path: Path, body: str) -> Path:
    (tmp_path / ".cgr.toml").write_text(body, encoding="utf-8")
    return tmp_path


def _ts_call_node(source: str):
    tree_sitter = pytest.importorskip("tree_sitter")
    tree_sitter_typescript = pytest.importorskip("tree_sitter_typescript")

    language = tree_sitter.Language(tree_sitter_typescript.language_typescript())
    tree = tree_sitter.Parser(language).parse(source.encode())

    def walk(node):
        if node.type == "call_expression":
            yield node
        for child in node.children:
            yield from walk(child)

    return next(walk(tree.root_node))


def test_load_string_call_specs_and_config_edge_cases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert load_string_call_specs(tmp_path) == ()

    root = _write_config(
        tmp_path,
        '[[string_calls]]\ncallee = "callSp"\narg_index = 0\n'
        '[[string_calls]]\ncallee = "callProc"\narg_index = 1\n',
    )
    assert load_string_call_specs(root) == (
        StringCallSpec(callee="callSp", arg_index=0),
        StringCallSpec(callee="callProc", arg_index=1),
    )

    assert load_string_call_specs(
        _write_config(tmp_path, '[[string_calls]]\ncallee = "callSp"\n')
    ) == (StringCallSpec("callSp", 0),)
    assert load_string_call_specs(
        _write_config(
            tmp_path, '[[string_calls]]\ncallee = "callSp"\narg_index = true\n'
        )
    ) == (StringCallSpec("callSp", 0),)

    for invalid in (
        "[[string_calls]\ncallee =",
        "[[string_calls]]\narg_index = 2\n",
        "string_calls = 5\n",
    ):
        assert load_string_call_specs(_write_config(tmp_path, invalid)) == ()

    external = tmp_path / "external.toml"
    external.write_text('[[string_calls]]\ncallee = "fromEnv"\n', encoding="utf-8")
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setenv("CGR_CONFIG_PATH", str(external))
    assert load_string_call_specs(repo) == (StringCallSpec("fromEnv", 0),)


def test_string_call_target_matching_escapes_case_and_jdbc() -> None:
    for src, call_name, specs, expected in (
        ('callSp("usp_invoice_list", params);', "callSp", SPECS, "usp_invoice_list"),
        (
            'await callSp("usp_invoice_list");',
            "await callSp",
            SPECS,
            "usp_invoice_list",
        ),
        ('db.callSp("usp_invoice_list");', "db.callSp", SPECS, "usp_invoice_list"),
        ('callSp("app.usp_invoice_list");', "callSp", SPECS, "app.usp_invoice_list"),
        (
            'conn.prepareCall("{call usp_invoice_list(?)}");',
            "conn.prepareCall",
            (StringCallSpec(callee="prepareCall", arg_index=0),),
            "usp_invoice_list",
        ),
        (
            'conn.prepareCall("{?= call app.usp_total(?, ?)}");',
            "conn.prepareCall",
            (StringCallSpec(callee="prepareCall", arg_index=0),),
            "app.usp_total",
        ),
        ('callSp("usp_\\u0069nvoice_list");', "callSp", SPECS, "usp_invoice_list"),
        ('callSp("usp\\u{005f}invoice_list");', "callSp", SPECS, "usp_invoice_list"),
        (
            'callSp("usp\\\\u{005f}invoice_list");',
            "callSp",
            SPECS,
            "usp\\u{005f}invoice_list",
        ),
        ('callSp("MyFunc");', "callSp", SPECS, "myfunc"),
        ("callSp('\"MyFunc\"');", "callSp", SPECS, "MyFunc"),
        ('callSp<Procedure>("usp_invoice_list");', "callSp", SPECS, "usp_invoice_list"),
        (
            'callProc(conn, "usp_invoice_list");',
            "callProc",
            (StringCallSpec(callee="callProc", arg_index=1),),
            "usp_invoice_list",
        ),
    ):
        assert string_call_target(_ts_call_node(src), call_name, specs) == expected, src


def test_string_call_target_rejects_non_literals_missing_and_undeclared() -> None:
    for src, call_name, specs in (
        ('someOtherCall("usp_invoice_list");', "someOtherCall", SPECS),
        ("callSp(spName);", "callSp", SPECS),
        ("callSp(`usp_${entity}_list`);", "callSp", SPECS),
        ("callSp();", "callSp", SPECS),
        ('callSp("usp_invoice_list");', "callSp", ()),
    ):
        assert string_call_target(_ts_call_node(src), call_name, specs) is None, src


def test_qualified_and_unqualified_registry_lookup() -> None:
    registry = FunctionRegistryTrie(simple_name_lookup=defaultdict(set))
    registry.insert("proj.db.app.usp_invoice_list", NodeType.FUNCTION)
    registry.insert("proj.db.audit.usp_invoice_list", NodeType.FUNCTION)

    assert registry.find_ending_with("app.usp_invoice_list") == [
        "proj.db.app.usp_invoice_list"
    ]
    assert registry.find_ending_with("usp_invoice_list") == [
        "proj.db.app.usp_invoice_list",
        "proj.db.audit.usp_invoice_list",
    ]


# What a literal is made of, weighted to what the reading turns on: quotes,
# escapes whole and cut short, a JDBC expression's parts, the spaces Python
# strips and the characters that fold or are encoded.
_PIECES = [
    *"'\"`\\uUxN{}()?=. \n\t\x1c\x85\xa0aB0%$",
    *("5f", "137", "d800", "110000", "0000005f", "é", "中", "😀", "İ", "Σ"),
    *("\u2024", "\u2025", "${", "%s", "call", "CALL", "u{5f}", "\\u005f"),
    *("{call usp(?)}", "{? = call f}", '"App"."My.Fn"'),
]


@pytest.mark.filterwarnings("ignore:.*invalid (octal )?escape sequence")
def test_the_engine_reads_a_literal_as_python_does() -> None:
    rng = random.Random(3629)
    named = 0
    for _ in range(40_000):
        quote = rng.choice("'\"`")
        body = "".join(rng.choice(_PIECES) for _ in range(rng.randrange(9)))
        written = quote + body + (quote if rng.random() < 0.95 else "")
        expected = literal_target(written)
        if expected is not None and any("\ud800" <= c <= "\udfff" for c in expected):
            # Half of a surrogate pair is in no routine's name.
            expected = None
        assert Engine.string_call_target(written) == expected, repr(written)
        named += expected is not None
    assert named > 10_000
