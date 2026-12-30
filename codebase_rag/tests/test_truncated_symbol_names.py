"""Issue #1810: a bad byte inside an identifier truncates the indexed name.

tree-sitter treats an invalid byte as a token boundary, so the `name` node
covers only the bytes on one side of it and the extractor decodes that
shortened node without error. `calculate_total` is indexed as `calculate_t`
with nothing raised and nothing logged. The production remedy is a WARNING
keyed on the name's own bytes; these tests pin both directions of that.
"""

from __future__ import annotations

import ast
import re
import tempfile
from pathlib import Path

import pytest
from loguru import logger

from codebase_rag import constants as cs
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.index_engine import IndexEngineSelection, parse_index_engine
from codebase_rag.tests.js_ts_calls_harness import ON_PYTHON, SELECTION
from evals.cgr_graph import _StatefulIngestor


def _index(
    parsers_and_queries: tuple[dict, dict],
    filename: str,
    source: bytes,
    index_engine: IndexEngineSelection | None = None,
) -> tuple[set[str], list[str]]:
    """Index one file, returning (symbol names, #1810 warnings)."""
    parsers, queries = parsers_and_queries
    root = Path(tempfile.mkdtemp()) / "proj"
    root.mkdir()
    (root / filename).write_bytes(source)

    captured: list[str] = []
    sink = logger.add(lambda m: captured.append(str(m)), level="WARNING")
    store = _StatefulIngestor()
    try:
        GraphUpdater(
            ingestor=store,
            repo_path=root,
            parsers=parsers,
            queries=queries,
            project_name="proj",
            index_engine=index_engine,
        ).run(force=True)
    finally:
        logger.remove(sink)

    names = {
        str(uid)
        for (label, uid) in store.nodes
        if label
        in (
            cs.NodeLabel.FUNCTION.value,
            cs.NodeLabel.METHOD.value,
            cs.NodeLabel.CLASS.value,
        )
    }
    return names, [c for c in captured if "#1810" in c]


# One case per language that TRUNCATES rather than drops the symbol. cpp and
# lua are deliberately absent: measured, they remove the definition entirely
# and invent no wrong-named symbol, so there is no truncated name to warn
# about and a missing entry is the honest failure.
TRUNCATING = {
    "python": ("a.py", b"class Greeter:\n    def greet(self):\n        return 1\n"),
    "javascript": ("a.js", b"class Greeter { greet() { return 1; } }\n"),
    "typescript": ("a.ts", b"class Greeter { greet(): number { return 1; } }\n"),
    "go": ("a.go", b"package a\n\nfunc greet() int { return 1 }\n"),
    "java": (
        "a.java",
        b"public class Greeter { public String greet(String n) { return n; } }\n",
    ),
    "rust": (
        "a.rs",
        b"pub struct Greeter;\nimpl Greeter {\n"
        b"    pub fn greet(&self) -> i32 { 1 }\n}\n",
    ),
}


LEADING_PADDING = (b"\n", b"\n\n  \n")


def test_truncated_names_reported_across_languages_padding_fields_and_replacement(
    parsers_and_queries: tuple[dict, dict],
) -> None:
    for language, (filename, clean) in sorted(TRUNCATING.items()):
        assert b"greet" in clean
        dirty = clean.replace(b"greet", b"gr\xffeet", 1)
        _clean_names, clean_warnings = _index(parsers_and_queries, filename, clean)
        assert not clean_warnings, f"{language}: warned on clean source"
        for lead in (b"", *LEADING_PADDING):
            dirty_names, dirty_warnings = _index(
                parsers_and_queries, filename, lead + dirty
            )
            assert dirty_warnings, (
                f"{language}: missed truncation after {lead!r}; indexed {sorted(dirty_names)}"
            )

    # TS class-field arrow named by enclosing field definition.
    ts_clean = b"class Greeter {\n  greet = (n: string) => n;\n}\n"
    ts_dirty = b"class Greeter {\n  gr\xffeet = (n: string) => n;\n}\n"
    clean_names, clean_w = _index(parsers_and_queries, "a.ts", ts_clean)
    _dirty_names, dirty_w = _index(parsers_and_queries, "a.ts", ts_dirty)
    assert "proj.a.Greeter.greet" in clean_names
    assert not clean_w
    assert dirty_w

    # JS stores the same key under `property`, above the arrow.
    js_clean = b"class Greeter { greet = (n) => n; }"
    clean_names, clean_w = _index(parsers_and_queries, "a.js", js_clean)
    _, dirty_w = _index(parsers_and_queries, "a.js", js_clean.replace(b"gr", b"gr\xff"))
    assert "proj.a.Greeter.greet" in clean_names
    assert not clean_w
    assert dirty_w

    # Lua dotted name keeps U+FFFD inside the extracted name.
    lua_clean = b"function Greeter.greet(n) return n end\n"
    lua_dirty = b"function Greeter.gr\xffeet(n) return n end\n"
    lua_names, lua_clean_w = _index(parsers_and_queries, "a.lua", lua_clean)
    _, lua_dirty_w = _index(parsers_and_queries, "a.lua", lua_dirty)
    assert "proj.a.Greeter.greet" in lua_names
    assert not lua_clean_w
    assert lua_dirty_w


def test_valid_non_ascii_and_harmless_bad_bytes_not_reported(
    parsers_and_queries: tuple[dict, dict],
) -> None:
    for identifier in ("alpha", "café", "élan", "函数"):
        source = f"def {identifier}():\n    return 1\n".encode()
        names, warnings = _index(parsers_and_queries, "a.py", source)
        assert not warnings, identifier
        assert f"proj.a.{identifier}" in names, identifier

    # Bad bytes outside identifier spans (header, comment, nested string body).
    for label, source in (
        ("module_header", b"# Copyright \xa9 2003\ndef alpha():\n    return 1\n"),
        ("body_comment", b"def alpha():\n    # \xa9 Sun\n    return 1\n"),
    ):
        names, warnings = _index(parsers_and_queries, "a.py", source)
        assert not warnings, label
        assert "proj.a.alpha" in names, label

    nested = (
        b"class Outer:\n"
        b"    class Mid:\n"
        b"        class Inner:\n"
        b'            def deep(self):\n                return "\xa9"\n'
    )
    names, warnings = _index(parsers_and_queries, "a.py", nested)
    assert not warnings
    assert "proj.a.Outer.Mid.Inner" in names

    # Valid multibyte char directly beside a name does not trigger false positive.
    for lead in (b"", *LEADING_PADDING):
        _names, warnings = _index(
            parsers_and_queries,
            "a.py",
            lead + "def alpha\u00a9():\n    return 1\n".encode(),
        )
        assert not warnings, lead


def test_synthesized_name_span_and_probe_buffer_alignment(
    parsers_and_queries: tuple[dict, dict],
) -> None:
    from codebase_rag.parsers.utils import _name_span, _node_source_bytes

    parsers, _queries = parsers_and_queries

    # Synthesized C# destructor name `~Gr` resolves to its source span.
    cs_tree = parsers[cs.SupportedLanguage.CSHARP].parse(
        b"class Greeter {\n  ~Gr\xffeeter() { }\n}\n"
    )
    stack = [cs_tree.root_node]
    destructor = None
    while stack:
        node = stack.pop()
        if "destructor" in node.type:
            destructor = node
            break
        stack.extend(node.children)
    assert destructor is not None
    assert _name_span(destructor, "~Gr") is not None

    # Probe buffer aligns with file offsets when leading whitespace precedes root.
    py_source = b"\n\n  \nx = 1\n"
    py_tree = parsers[cs.SupportedLanguage.PYTHON].parse(py_source)
    at = py_source.index(b"1")
    leaf = py_tree.root_node.descendant_for_byte_range(at, at + 1)
    assert py_tree.root_node.start_byte > 0
    buf = _node_source_bytes(leaf)
    assert buf is not None
    assert buf[leaf.start_byte : leaf.end_byte] == b"1"
    assert buf[: py_tree.root_node.start_byte].isspace()


def _cut_names(warnings: list[str]) -> set[str]:
    return {
        ast.literal_eval(found.group(1))
        for warning in warnings
        if (found := re.search(r"the name (.+) was extracted", warning))
    }


# A bad byte in a name of each kind, in others that name nothing of the graph
# (a local, a call, a string), and beside valid non-ASCII ones.
JS_TS_CUT_SOURCE = b"""
function func\xfftion_one() { const lo\xffcal = 1; return cal\xffled("te\xffxt"); }
export function expor\xffted() { return 1; }
class Pla\xffin {
  meth\xffod() { return 1; }
  static sta\xfftic_one() { return 1; }
  fie\xffld = (n) => n;
  "quo\xffted"() { return 1; }
}
const literal = { mem\xffber() { return 1; } };
function caf\xc3\xa9() { return 1; }
"""
JS_TS_CUT_NAMES = {
    "tion_one",
    "expor",
    "Pla",
    "meth",
    "tic_one",
    "fie",
    '"quo\ufffdted"',
    "ber",
}


@pytest.mark.parametrize("filename", ["a.js", "a.ts", "a.tsx"])
def test_the_rust_engine_warns_of_the_js_and_ts_names_python_warns_of(
    parsers_and_queries: tuple[dict, dict], filename: str
) -> None:
    found = {}
    for engine, selection in (
        (cs.IndexEngine.PYTHON, ON_PYTHON),
        (cs.IndexEngine.RUST, SELECTION),
    ):
        _names, warnings = _index(
            parsers_and_queries,
            filename,
            JS_TS_CUT_SOURCE,
            parse_index_engine(selection),
        )
        found[engine] = _cut_names(warnings)
    assert found[cs.IndexEngine.RUST] == found[cs.IndexEngine.PYTHON]
    assert found[cs.IndexEngine.RUST] == JS_TS_CUT_NAMES


def test_go_names_cut_short_are_reported(
    parsers_and_queries: tuple[dict, dict],
) -> None:
    """Go is indexed by the Rust engine alone: each kind of declaration."""
    source = b"""package a

// Copyright \xa9 2003
type Rea\xffder interface { Rea\xffd() int }
type Fi\xffle struct { na\xffme string }
type Ali\xffas = int
func (f File) Clo\xffse() int { return cal\xffled("te\xffxt") }
func op\xffen() int { return 1 }
func caf\xc3\xa9() int { return 1 }
"""
    _names, warnings = _index(parsers_and_queries, "a.go", source)
    assert _cut_names(warnings) == {"Rea", "Fi", "Ali", "Clo", "op"}
