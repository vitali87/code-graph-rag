"""Doc comments reach the definition they document across languages (issue #1809)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag.constants import SupportedLanguage as Lang
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.definition_docstring import (
    extract_definition_docstring,
    libclang_docstring,
)
from codebase_rag.parsers.module_docstring import extract_module_docstring
from codebase_rag.types_defs import ASTNode

CASES: tuple[tuple[Lang, str, str, str], ...] = (
    (Lang.RUST, "fn f() {}", "function_item", "/// DOC"),
    (Lang.GO, "func F() {}", "function_declaration", "// DOC"),
    (Lang.JAVA, "class C {}", "class_declaration", "/** DOC */"),
    (Lang.SCALA, "class C", "class_definition", "/** DOC */"),
    (Lang.C, "struct S { int a; };", "struct_specifier", "/** DOC */"),
    (Lang.CPP, "class C { };", "class_specifier", "/** DOC */"),
    (Lang.CSHARP, "class C {}", "class_declaration", "/// DOC"),
    (Lang.LUA, "local function f() end", "function_declaration", "--- DOC"),
    (Lang.DART, "class C {}", "class_definition", "/// DOC"),
    (Lang.JS, "class C {}", "class_declaration", "/** DOC */"),
    (Lang.TS, "interface I {}", "interface_declaration", "/** DOC */"),
    (Lang.TSX, "class C {}", "class_declaration", "/** DOC */"),
)


@pytest.fixture(scope="module")
def parsers() -> dict:
    loaded, _ = load_parsers()
    return loaded


def _first_descendant_of_type(node: ASTNode, node_type: str) -> ASTNode | None:
    if node.type == node_type:
        return node
    for child in node.children:
        found = _first_descendant_of_type(child, node_type)
        if found is not None:
            return found
    return None


def _all_descendants_of_type(node: ASTNode, node_type: str) -> list[ASTNode]:
    found = [node] if node.type == node_type else []
    for child in node.children:
        found.extend(_all_descendants_of_type(child, node_type))
    return found


def _parse(parsers: dict, language: Lang, source: str) -> ASTNode:
    parser = parsers.get(language.value)
    if parser is None:
        pytest.skip(f"{language.value} parser not available")
    return parser.parse(source.encode()).root_node


def _declaration(parsers: dict, language: Lang, source: str, node_type: str) -> ASTNode:
    node = _first_descendant_of_type(_parse(parsers, language, source), node_type)
    assert node is not None, f"missing {node_type!r} in {language.value}"
    return node


def test_attached_absent_and_ordinary_comments_across_all_languages(
    parsers: dict,
) -> None:
    for language, decl, node_type, marker in CASES:
        prologue = "package m\n\n" if language is Lang.GO else ""
        attached = _declaration(
            parsers, language, f"{prologue}{marker}\n{decl}\n", node_type
        )
        assert extract_definition_docstring(attached, language) == "DOC", language

        absent = _declaration(parsers, language, f"{prologue}{decl}\n", node_type)
        assert extract_definition_docstring(absent, language) is None, language

        if language is not Lang.GO:
            plain = "-- ordinary" if language is Lang.LUA else "// ordinary"
            ordinary = _declaration(parsers, language, f"{plain}\n{decl}\n", node_type)
            assert extract_definition_docstring(ordinary, language) is None, language

    # PHP opening tag and Go detached comment.
    php_node = _declaration(
        parsers, Lang.PHP, "<?php\n/** DOC */\nclass C {}\n", "class_declaration"
    )
    assert extract_definition_docstring(php_node, Lang.PHP) == "DOC"
    go_detached = _declaration(
        parsers,
        Lang.GO,
        "package m\n\n// detached note\n\nfunc F() {}\n",
        "function_declaration",
    )
    assert extract_definition_docstring(go_detached, Lang.GO) is None


def test_module_and_definition_levels_partition_comments_coherently(
    parsers: dict,
) -> None:
    # Java attached -> definition; detached -> module.
    java_att = "/** DOC */\nclass C {}\n"
    assert (
        extract_definition_docstring(
            _declaration(parsers, Lang.JAVA, java_att, "class_declaration"), Lang.JAVA
        )
        == "DOC"
    )
    assert (
        extract_module_docstring(_parse(parsers, Lang.JAVA, java_att), Lang.JAVA)
        is None
    )

    java_det = "/** DOC */\n\nclass C {}\n"
    assert (
        extract_definition_docstring(
            _declaration(parsers, Lang.JAVA, java_det, "class_declaration"), Lang.JAVA
        )
        is None
    )
    assert (
        extract_module_docstring(_parse(parsers, Lang.JAVA, java_det), Lang.JAVA)
        == "DOC"
    )

    # Rust inner markers (`//!`, `/*!`) always belong to module; outer (`///`) only when attached.
    for source in (
        "//! FILEDOC\nfn f() {}\n",
        "//! FILEDOC\n\nfn f() {}\n",
        "/*! FILEDOC */\nfn f() {}\n",
        "/*! FILEDOC */\n\nfn f() {}\n",
    ):
        assert (
            extract_definition_docstring(
                _declaration(parsers, Lang.RUST, source, "function_item"), Lang.RUST
            )
            is None
        )
        assert (
            extract_module_docstring(_parse(parsers, Lang.RUST, source), Lang.RUST)
            == "FILEDOC"
        )

    orphan = "/// ORPHAN\n\nfn f() {}\n"
    assert (
        extract_definition_docstring(
            _declaration(parsers, Lang.RUST, orphan, "function_item"), Lang.RUST
        )
        is None
    )
    assert (
        extract_module_docstring(_parse(parsers, Lang.RUST, orphan), Lang.RUST) is None
    )


def test_interleaved_attributes_multiline_noise_and_unsupported_languages(
    parsers: dict,
) -> None:
    # Interleaved Rust attribute and Java/C# annotations.
    assert (
        extract_definition_docstring(
            _declaration(
                parsers,
                Lang.RUST,
                "/// DOC\n#[derive(Debug)]\nstruct S;\n",
                "struct_item",
            ),
            Lang.RUST,
        )
        == "DOC"
    )
    assert (
        extract_definition_docstring(
            _declaration(
                parsers,
                Lang.JAVA,
                "class C {\n  /** DOC */\n  @Override\n  void g() {}\n}\n",
                "method_declaration",
            ),
            Lang.JAVA,
        )
        == "DOC"
    )
    assert (
        extract_definition_docstring(
            _declaration(
                parsers,
                Lang.CSHARP,
                "class C {\n  /// DOC\n  [Obsolete]\n  void G() {}\n}\n",
                "method_declaration",
            ),
            Lang.CSHARP,
        )
        == "DOC"
    )

    # Multiline, separator rules, Go directives, CRLF.
    assert (
        extract_definition_docstring(
            _declaration(
                parsers, Lang.RUST, "/// One.\n/// Two.\nfn f() {}\n", "function_item"
            ),
            Lang.RUST,
        )
        == "One.\nTwo."
    )
    assert (
        extract_definition_docstring(
            _declaration(
                parsers, Lang.RUST, "////////\n/// Real.\nfn f() {}\n", "function_item"
            ),
            Lang.RUST,
        )
        == "Real."
    )
    assert (
        extract_definition_docstring(
            _declaration(
                parsers,
                Lang.GO,
                "package m\n\n//go:generate stringer\nfunc F() {}\n",
                "function_declaration",
            ),
            Lang.GO,
        )
        is None
    )
    assert (
        extract_definition_docstring(
            _declaration(
                parsers,
                Lang.RUST,
                "/// One.\r\n/// Two.\r\nfn f() {}\r\n",
                "function_item",
            ),
            Lang.RUST,
        )
        == "One.\nTwo."
    )

    # Unsupported languages (Python uses body string literals; SQL has no convention).
    py_node = _declaration(
        parsers,
        Lang.PYTHON,
        '# not a doc\ndef f():\n    """D."""\n',
        "function_definition",
    )
    assert extract_definition_docstring(py_node, Lang.PYTHON) is None
    sql_root = _parse(parsers, Lang.SQL, "-- note\nSELECT 1;\n")
    sql_stmt = [c for c in sql_root.children if c.type != "comment"][0]
    assert extract_definition_docstring(sql_stmt, Lang.SQL) is None


def test_wrapped_declarations_and_go_grouped_types(parsers: dict) -> None:
    wrapped = [
        (Lang.TS, "/** DOC */\nexport class C {}\n", "class_declaration"),
        (
            Lang.TS,
            "/** DOC */\nexport default function f() {}\n",
            "function_declaration",
        ),
        (Lang.JS, "/** DOC */\nconst f = () => {};\n", "arrow_function"),
        (
            Lang.JS,
            "/** DOC */\nmodule.exports.f = function () {};\n",
            "function_expression",
        ),
        (Lang.JS, "/** DOC */\nconst f = (() => {});\n", "arrow_function"),
        (
            Lang.TS,
            "/** DOC */\nexport const f = (() => {}) as Handler;\n",
            "arrow_function",
        ),
        (Lang.TS, "/** DOC */\nconst g = (() => {}) satisfies Fn;\n", "arrow_function"),
        (Lang.GO, "package m\n\n// DOC\ntype S struct{}\n", "type_spec"),
        (Lang.DART, "class C {\n  /// DOC\n  void m() {}\n}\n", "function_signature"),
    ]
    for lang, src, node_type in wrapped:
        assert (
            extract_definition_docstring(
                _declaration(parsers, lang, src, node_type), lang
            )
            == "DOC"
        ), (lang, src)

    # Grouped Go type declarations do not climb to the group comment.
    grouped_root = _parse(
        parsers,
        Lang.GO,
        "package m\n\n// GROUP\ntype (\n\t// DOC\n\tA struct{}\n\tB struct{}\n)\n",
    )
    specs = _all_descendants_of_type(grouped_root, "type_spec")
    assert len(specs) == 2
    assert extract_definition_docstring(specs[0], Lang.GO) == "DOC"
    assert extract_definition_docstring(specs[1], Lang.GO) is None


def test_trailing_end_of_line_comments_never_attach_to_next_declaration(
    parsers: dict,
) -> None:
    for lang, src, node_type in [
        (
            Lang.CPP,
            "class K {\n  int a; ///< The a field\n  void m() {}\n};\n",
            "function_definition",
        ),
        (
            Lang.GO,
            "package m\n\nvar x = 1 // trailing note\nfunc Trail() {}\n",
            "function_declaration",
        ),
        (
            Lang.JAVA,
            "class C {\n  int a; /** trailing */\n  void g() {}\n}\n",
            "method_declaration",
        ),
    ]:
        assert (
            extract_definition_docstring(
                _declaration(parsers, lang, src, node_type), lang
            )
            is None
        ), lang

    # A real doc after a trailing line still attaches without absorbing the trailer.
    cpp_mixed = _declaration(
        parsers,
        Lang.CPP,
        "class K {\n  int a; ///< trailer\n  /// Real.\n  void m() {}\n};\n",
        "function_definition",
    )
    assert extract_definition_docstring(cpp_mixed, Lang.CPP) == "Real."


def test_csharp_doc_lines_belong_to_what_each_stands_above(parsers: dict) -> None:
    """The grammar gives a run of `///` lines as one node, whatever is in it."""
    source = (
        "/// About C.\n"
        "/// Its second line.\n"
        "class C\n"
        "{\n"
        "    int F; /// about F\n"
        "    /// About M.\n"
        "    ///\n"
        "    ///   Its third line.\n"
        "    void M() { }\n"
        "    int G; /// about G\n"
        "    void N() { }\n"
        "}\n"
    )
    root = _parse(parsers, Lang.CSHARP, source)
    found: dict[str, str | None] = {}
    stack = [root]
    while stack:
        node = stack.pop()
        if node.type in ("class_declaration", "method_declaration"):
            name = node.child_by_field_name("name")
            assert name is not None
            assert name.text is not None
            found[name.text.decode()] = extract_definition_docstring(node, Lang.CSHARP)
        stack.extend(node.children)
    assert found == {
        "C": "About C.\nIts second line.",
        "M": "About M.\n\nIts third line.",
        "N": None,
    }


def test_definition_docstrings_reach_graph_nodes_end_to_end(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    (temp_repo / "lib.rs").write_text(
        "/// Adds two numbers.\nfn add() {}\n\nfn bare() {}\n"
    )
    (temp_repo / "C.java").write_text("/** A class. */\nclass C {}\n")
    (temp_repo / "m.py").write_text('def f():\n    """Py doc."""\n    pass\n')
    (temp_repo / "a.ts").write_text(
        "/** EC doc */\nexport class EC {}\n\n"
        "/** ef doc */\nexport function ef() {}\n\n"
        "/** EI doc */\nexport interface EI {}\n"
    )
    (temp_repo / "e.go").write_text(
        "package m\n\n// S doc\ntype S struct{}\n\nvar x = 1 // trailing note\nfunc Trail() {}\n"
    )
    (temp_repo / "i.dart").write_text("class DartC {\n  /// m doc\n  void m() {}\n}\n")

    loaded, queries = load_parsers()
    updater = GraphUpdater(
        ingestor=mock_ingestor, repo_path=temp_repo, parsers=loaded, queries=queries
    )
    updater.run()

    def node_props(label: str, name: str) -> dict:
        calls = updater.ingestor.ensure_node_batch.call_args_list
        found = [
            c[0][1] for c in calls if c[0][0] == label and c[0][1].get("name") == name
        ]
        assert len(found) == 1, f"expected one {label} named {name!r}, got {len(found)}"
        return found[0]

    assert node_props("Function", "add")["docstring"] == "Adds two numbers."
    assert node_props("Function", "bare").get("docstring") is None
    assert node_props("Class", "C")["docstring"] == "A class."
    assert node_props("Function", "f")["docstring"] == "Py doc."
    assert node_props("Class", "EC")["docstring"] == "EC doc"
    assert node_props("Function", "ef")["docstring"] == "ef doc"
    assert node_props("Interface", "EI")["docstring"] == "EI doc"
    assert node_props("Class", "S")["docstring"] == "S doc"
    assert node_props("Method", "m")["docstring"] == "m doc"
    assert node_props("Function", "Trail").get("docstring") is None


def test_libclang_docstring_cleaning_and_empty_inputs() -> None:
    for raw, expected in [
        ("/** Adds. */", "Adds."),
        ("/*! Adds. */", "Adds."),
        ("/**\n * Adds two.\n * Second line.\n */", "Adds two.\nSecond line."),
        ("/// Adds.\n/// Second.", "Adds.\nSecond."),
        ("//! Inner-style. ", "Inner-style."),
        ("////////\n/// Real.", "Real."),
    ]:
        assert libclang_docstring(raw) == expected, raw

    for raw in (
        None,
        "",
        "   ",
        "/**/",
        "// ordinary comment",
        MagicMock().raw_comment,
    ):
        assert libclang_docstring(raw) is None, raw
