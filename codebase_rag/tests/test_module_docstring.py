"""Module-level docstrings reach the `Module` node across all supported languages (issue #1789)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag.constants import SupportedLanguage
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.module_docstring import (
    MODULE_DOC_SPECS,
    extract_module_docstring,
)
from codebase_rag.schema_parse import parsed_node_schemas
from codebase_rag.types_defs import NodeLabel


@pytest.fixture(scope="module")
def loaded_parsers() -> dict:
    parsers, _ = load_parsers()
    return parsers


def _extract(loaded_parsers: dict, lang_name: str, source: bytes) -> str | None:
    language = SupportedLanguage(lang_name)
    parser = loaded_parsers.get(language) or loaded_parsers.get(lang_name)
    if parser is None:
        pytest.skip(f"{lang_name} parser not available")
    return extract_module_docstring(parser.parse(source).root_node, language)


def _module_props(updater: GraphUpdater, name: str) -> dict:
    calls = updater.ingestor.ensure_node_batch.call_args_list
    modules = [
        c[0][1] for c in calls if c[0][0] == "Module" and c[0][1].get("name") == name
    ]
    assert len(modules) == 1, f"expected one Module node for {name}, got {len(modules)}"
    return modules[0]


def test_python_module_docstrings_on_graph_nodes(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    (temp_repo / "documented.py").write_text(
        '"""What this module is for."""\n\nimport os\n', encoding="utf-8"
    )
    (temp_repo / "single.py").write_text(
        "'Single quoted module doc'\n\nimport os\n", encoding="utf-8"
    )
    (temp_repo / "bare.py").write_text("# comment only\nimport os\n", encoding="utf-8")
    (temp_repo / "both.py").write_text(
        '"""Module level."""\n\n\ndef f():\n    """Function level."""\n    pass\n',
        encoding="utf-8",
    )
    parsers, queries = load_parsers()
    updater = GraphUpdater(
        ingestor=mock_ingestor, repo_path=temp_repo, parsers=parsers, queries=queries
    )
    updater.run()

    assert (
        _module_props(updater, "documented.py")["docstring"]
        == "What this module is for."
    )
    assert (
        _module_props(updater, "single.py")["docstring"] == "Single quoted module doc"
    )
    assert _module_props(updater, "bare.py").get("docstring") is None
    assert _module_props(updater, "both.py")["docstring"] == "Module level."


def test_module_schema_and_language_spec_coverage() -> None:
    specs = parsed_node_schemas()[NodeLabel.MODULE]
    docstring = [s for s in specs if s.name == "docstring"]
    assert docstring
    assert docstring[0].type_name == "string"
    assert docstring[0].optional

    handled_elsewhere = {SupportedLanguage.PYTHON, SupportedLanguage.SQL}
    assert not (set(SupportedLanguage) - set(MODULE_DOC_SPECS) - handled_elsewhere)


def test_module_docstring_conventions_across_languages(loaded_parsers: dict) -> None:
    cases = [
        (
            "rust",
            b"//! Crate docs.\n//! Second line.\n\nfn f() {}\n",
            "Crate docs.\nSecond line.",
        ),
        ("rust", b"/*! Crate docs. */\nfn f() {}\n", "Crate docs."),
        ("rust", b"#![no_std]\n//! Crate docs.\n", "Crate docs."),
        (
            "go",
            b"// Package m does things.\n// More.\npackage m\n",
            "Package m does things.\nMore.",
        ),
        (
            "java",
            b"/**\n * Package docs.\n * More.\n */\npackage com.x;\n",
            "Package docs.\nMore.",
        ),
        (
            "javascript",
            b'/**\n * Module docs.\n */\n\nimport os from "os";\n',
            "Module docs.",
        ),
        (
            "typescript",
            b'/**\n * Module docs.\n */\n\nimport os from "os";\n',
            "Module docs.",
        ),
        ("c", b"/**\n * File docs.\n */\n#include <stdio.h>\n", "File docs."),
        ("cpp", b"/**\n * File docs.\n */\n#include <cstdio>\n", "File docs."),
        (
            "c_sharp",
            b"/// <summary>File docs.</summary>\nnamespace N;\n",
            "<summary>File docs.</summary>",
        ),
        ("scala", b"/**\n * Package docs.\n */\npackage x\n", "Package docs."),
        ("dart", b"/// Library docs.\n/// More.\nlibrary x;\n", "Library docs.\nMore."),
        ("dart", b"/**\n * Library docs.\n */\nlibrary x;\n", "Library docs."),
        ("lua", b"--- Module docs.\nlocal M = {}\n", "Module docs."),
        (
            "php",
            b"<?php\n/**\n * File docs.\n */\ndeclare(strict_types=1);\n",
            "File docs.",
        ),
    ]
    for lang, src, expected in cases:
        assert _extract(loaded_parsers, lang, src) == expected, lang


def test_plain_comments_licences_empty_files_and_sql_are_not_module_docs(
    loaded_parsers: dict,
) -> None:
    negatives = [
        ("rust", b"/// Docs for the function.\nfn f() {}\n"),
        ("rust", b"// just a note\nfn f() {}\n"),
        ("go", b"// Copyright 2020 the authors.\n\npackage m\n"),
        ("javascript", b'// eslint-disable-next-line\nimport x from "y";\n'),
        ("javascript", b'/* Copyright 2020 Foo Inc. */\nimport x from "y";\n'),
        ("lua", b"-- a note\nlocal M = {}\n"),
        ("dart", b"// a note\nlibrary x;\n"),
        ("c", b"// a note\n#include <stdio.h>\n"),
        ("sql", b"-- File docs.\nSELECT 1;\n"),
        ("rust", b""),
        ("go", b"package m\n"),
        ("java", b"/**/\npackage p;\n"),
        ("java", b"/***/\npackage p;\n"),
        ("java", b"/* */\npackage p;\n"),
    ]
    for lang, src in negatives:
        assert _extract(loaded_parsers, lang, src) is None, (lang, src)


def test_blank_lines_shebangs_directives_separators_and_crlf(
    loaded_parsers: dict,
) -> None:
    # Blank lines split blocks, while bare marker lines preserve paragraphs.
    assert (
        _extract(
            loaded_parsers, "rust", b"//! First para.\n\n//! Second para.\nfn f() {}\n"
        )
        == "First para."
    )
    assert (
        _extract(loaded_parsers, "rust", b"//! A.\n//! B.\n//! C.\nfn f() {}\n")
        == "A.\nB.\nC."
    )
    assert (
        _extract(loaded_parsers, "rust", b"//! First para.\n//!\n//! Second para.\n")
        == "First para.\n\nSecond para."
    )
    assert _extract(loaded_parsers, "dart", b"/// A.\n\n/// B.\nlibrary x;\n") == "A."
    assert _extract(loaded_parsers, "go", b"// A.\n\n// B.\npackage m\n") is None
    assert (
        _extract(
            loaded_parsers,
            "go",
            b"// Package m does things.\n//\n// More details.\npackage m\n",
        )
        == "Package m does things.\n\nMore details."
    )

    # Shebangs never suppress module docs.
    for lang, src in [
        ("javascript", b"#!/usr/bin/env node\n/**\n * Docs.\n */\nlet x = 1;\n"),
        ("typescript", b"#!/usr/bin/env ts-node\n/**\n * Docs.\n */\nlet x = 1;\n"),
        ("rust", b"#!/usr/bin/env rust\n//! Docs.\nfn f() {}\n"),
        ("lua", b"#!/usr/bin/env lua\n--- Docs.\nlocal M = {}\n"),
        ("php", b"#!/usr/bin/env php\n<?php\n/** Docs. */\n"),
        ("c_sharp", b"#!/usr/bin/env dotnet\n/// Docs.\nnamespace N;\n"),
    ]:
        assert _extract(loaded_parsers, lang, src) == "Docs.", lang

    # Directives and separator rules are skipped, not treated as docs.
    assert (
        _extract(
            loaded_parsers, "go", b"//go:generate mockgen -source=x.go\npackage t\n"
        )
        is None
    )
    assert (
        _extract(loaded_parsers, "go", b"//nolint:gochecknoglobals\npackage t\n")
        is None
    )
    assert (
        _extract(
            loaded_parsers,
            "go",
            b"// Code generated by protoc-gen-go. DO NOT EDIT.\npackage gen\n",
        )
        is None
    )
    assert (
        _extract(
            loaded_parsers,
            "go",
            b"//go:generate x\n// Package tool does things.\npackage tool\n",
        )
        == "Package tool does things."
    )
    assert (
        _extract(
            loaded_parsers,
            "typescript",
            b'/// <reference types="node" />\nexport const x = 1;\n',
        )
        is None
    )
    assert (
        _extract(
            loaded_parsers, "lua", b"--------------------\n-- ordinary\nlocal M = {}\n"
        )
        is None
    )
    assert (
        _extract(loaded_parsers, "lua", b"---------\n--- Real docs.\nlocal M = {}\n")
        == "Real docs."
    )
    assert (
        _extract(loaded_parsers, "c_sharp", b"////////////////\nnamespace N;\n") is None
    )

    # CRLF does not shift row arithmetic.
    assert (
        _extract(loaded_parsers, "dart", b"/// A.\r\n/// B.\r\nvar x = 1;\r\n")
        == "A.\nB."
    )
    assert (
        _extract(loaded_parsers, "dart", b"/// Class docs.\r\nclass C {}\r\n") is None
    )


def test_declaration_doc_vs_detached_and_ordinary_code(loaded_parsers: dict) -> None:
    # Attached to declarations (including exported, same-line, and less common forms) -> None.
    denied = [
        ("java", b"/** Class docs */\nclass C {}\n"),
        ("java", b"/** Class docs */ class C {}\n"),
        ("java", b"/** Module docs */\nmodule m {}\n"),
        ("scala", b"/** Class docs */\nclass C\n"),
        ("scala", b"/** Ext docs */\nextension (x: Int) { def double = x * 2 }\n"),
        ("c", b"/** Func docs */\nint f(void) { return 0; }\n"),
        ("cpp", b'/** Linkage docs */\nextern "C" { int h(); }\n'),
        ("c_sharp", b"/** Class docs */\nclass C {}\n"),
        ("c_sharp", b"/** Ns docs */\nnamespace N {}\n"),
        ("php", b"<?php\n/** Class docs */\nclass C {}\n"),
        ("javascript", b"/** Class docs */\nexport class C {}\n"),
        ("javascript", b"/** Fn docs */\nexport function f() {}\n"),
        ("typescript", b"/** Iface docs */\nexport interface I {}\n"),
        ("typescript", b"/** Type docs */\nexport type T = number;\n"),
        ("dart", b"/// Ext docs.\nextension type ET(int i) {}\n"),
    ]
    for lang, src in denied:
        assert _extract(loaded_parsers, lang, src) is None, (lang, src)

    # Detached or above ordinary statements / file-scoped namespace / non-decl export -> file doc.
    kept = [
        ("java", b"/** File docs */\n\nclass C {}\n", "File docs"),
        ("javascript", b"/** File docs */\n\nclass C {}\n", "File docs"),
        ("dart", b"/// File docs.\n\nclass C {}\n", "File docs."),
        ("javascript", b"/** File docs */ let x = 1;\n", "File docs"),
        ("javascript", b"/** File docs */\nexport const x = 1;\n", "File docs"),
        ("typescript", b"/** File docs */\nexport {};\n", "File docs"),
        ("c_sharp", b"/** File docs */\nnamespace N;\n", "File docs"),
    ]
    for lang, src, expected in kept:
        assert _extract(loaded_parsers, lang, src) == expected, (lang, src)


def test_function_valued_bindings_own_their_adjacent_docs(
    loaded_parsers: dict,
) -> None:
    owned_by_binding = [
        ("javascript", b"/** Arrow doc */\nconst arrow = () => {};\n"),
        ("typescript", b"/** Arrow doc */\nconst arrow = () => {};\n"),
        ("javascript", b"/** Fn doc */\nconst f = function () {};\n"),
        ("javascript", b"/** Cls doc */\nconst C = class {};\n"),
        ("javascript", b"/** CJS doc */\nmodule.exports.f = function () {};\n"),
        ("typescript", b"/** Exported arrow */\nexport const g = () => {};\n"),
        ("javascript", b"/** Default fn */\nexport default function () {}\n"),
        ("javascript", b"/** Default arrow */\nexport default () => {};\n"),
        ("typescript", b"/** Default class */\nexport default class {}\n"),
        ("javascript", b"/** Paren arrow */\nconst f = (() => {});\n"),
        ("typescript", b"/** Cast arrow */\nexport const f = (() => {}) as Handler;\n"),
        ("typescript", b"/** Satisfies */\nconst g = (() => {}) satisfies Fn;\n"),
        ("typescript", b"/** Non-null */\nconst h = (function () {})!;\n"),
        ("javascript", b"/** Default paren */\nexport default (() => {});\n"),
        ("typescript", b"/** Assert doc */\nconst f = <Fn>(() => {});\n"),
        ("javascript", b"/** Mixed */\nconst a = 1, f = () => {};\n"),
    ]
    for lang, src in owned_by_binding:
        assert _extract(loaded_parsers, lang, src) is None, (lang, src)

    assert (
        _extract(
            loaded_parsers,
            "javascript",
            b"/** File docs */\n\nconst arrow = () => {};\n",
        )
        == "File docs"
    )
    assert (
        _extract(loaded_parsers, "javascript", b"/** File docs */\nconst c = (1);\n")
        == "File docs"
    )
    assert (
        _extract(loaded_parsers, "javascript", b"/** File docs */\nconst c = 1;\n")
        == "File docs"
    )
