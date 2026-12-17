"""Lean 4 is a language cgr parses, with the grammar cgr-graph-rs compiles in.

Lean has no grammar package on PyPI, so the crate's copy is the only one
(issue #3838): py-tree-sitter is handed the grammar compiled into the Rust
extension, as it is for C and C++, on every install. These hold the
registration (the name, the extension, the tier), where the loader takes the
grammar from, and what the loader does without it.
"""

from __future__ import annotations

import importlib
import tomllib
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import pytest
from tree_sitter import Parser, QueryCursor

from codebase_rag import constants as cs
from codebase_rag import crate_grammars, parser_loader
from codebase_rag.crate_grammars import crate_grammar, crate_language
from codebase_rag.language_spec import (
    LANGUAGE_FQN_SPECS,
    LANGUAGE_SPECS,
    get_language_for_extension,
    get_language_spec,
)

LEAN = "lean"

LIBRARY = b"""import Init.Data.Nat.Basic

namespace Geometry

/-- A point. -/
structure Point where
  x : Nat
  y : Nat

def Point.add (p q : Point) : Point :=
  { x := p.x + q.x, y := p.y + q.y }

theorem add_comm' (p q : Point) : Point.add p q = Point.add q p := by
  simp [Point.add, Nat.add_comm]

end Geometry
"""


@pytest.fixture
def fresh_store() -> Iterator[None]:
    parser_loader._reset_parser_cache()
    with patch.dict(parser_loader._loader_cache, clear=True):
        yield
    parser_loader._reset_parser_cache()


class TestRegistration:
    def test_lean_is_a_supported_language(self) -> None:
        assert cs.SupportedLanguage.LEAN == LEAN
        assert cs.SupportedLanguage(LEAN) is cs.SupportedLanguage.LEAN
        assert cs.SupportedLanguage.LEAN in LANGUAGE_SPECS
        assert cs.SupportedLanguage.LEAN in LANGUAGE_FQN_SPECS
        assert cs.LEAN_EXTENSIONS == (".lean",)
        assert get_language_for_extension(".lean") is cs.SupportedLanguage.LEAN
        spec = get_language_spec(".lean")
        assert spec is not None
        assert spec.language is cs.SupportedLanguage.LEAN
        for extension in (".lea", ".lean4", ".LEAN", "lean", ".olean"):
            assert (
                get_language_for_extension(extension) is not cs.SupportedLanguage.LEAN
            )
        metadata = cs.LANGUAGE_METADATA[cs.SupportedLanguage.LEAN]
        assert metadata.status is cs.LanguageStatus.FULL
        assert metadata.display_name == "Lean 4"
        assert metadata.additional_features
        engines = {
            language: engine
            for family, engine in cs.INDEX_ENGINE_DEFAULTS.items()
            for language in family
        }
        assert engines[cs.SupportedLanguage.LEAN] is cs.IndexEngine.PYTHON

    def test_the_spec_names_node_types_the_grammar_has(self) -> None:
        language = crate_language(LEAN)
        assert language is not None
        spec = LANGUAGE_SPECS[cs.SupportedLanguage.LEAN]
        kinds = {
            language.node_kind_for_id(kind_id)
            for kind_id in range(language.node_kind_count)
            if language.node_kind_is_named(kind_id)
        }
        named = (
            *spec.function_node_types,
            *spec.class_node_types,
            *spec.module_node_types,
            *spec.call_node_types,
            *spec.import_node_types,
            *spec.import_from_node_types,
        )
        assert named, "the spec names no node type at all"
        assert set(named) <= kinds, sorted(set(named) - kinds)
        assert spec.function_node_types
        assert spec.class_node_types
        assert spec.module_node_types == ("module",)
        assert spec.call_node_types
        assert spec.import_node_types


class TestLoader:
    def test_lean_loads_without_any_grammar_package(self, fresh_store: None) -> None:
        assert cs.SupportedLanguage.LEAN in cs.CRATE_GRAMMAR_LANGUAGES
        assert cs.SupportedLanguage.LEAN not in parser_loader._IMPORT_SPECS
        assert not hasattr(cs.TreeSitterModule, "LEAN")
        grammar = crate_grammar(LEAN)
        assert grammar is not None, "cgr_graph_rs compiles no Lean; rebuild the crate"
        assert grammar.name == LEAN
        assert grammar.pin == "0.3.0"

        real = importlib.import_module

        def no_grammar_package(module: str, *args: str | None) -> ModuleType:
            if module.startswith(cs.TREE_SITTER_MODULE_PREFIX):
                raise ImportError(module)
            return real(module, *args)

        with patch.object(parser_loader.importlib, "import_module", no_grammar_package):
            assert parser_loader.grammar_installed(LEAN)
            assert cs.SupportedLanguage.LEAN not in parser_loader.missing_grammars()
            parsers, queries = parser_loader.load_parsers()
            assert cs.SupportedLanguage.LEAN in parsers
            crate = crate_language(LEAN)
            lean = queries[cs.SupportedLanguage.LEAN]
            assert lean[cs.QUERY_LANGUAGE] == crate
            assert parsers[cs.SupportedLanguage.LEAN].language == crate
            assert lean[cs.QUERY_FUNCTIONS] is not None
            assert lean[cs.QUERY_CLASSES] is not None
            assert lean[cs.QUERY_CALLS] is not None
            assert lean[cs.QUERY_IMPORTS] is not None
            assert lean[cs.QUERY_HIGHLIGHTS] is None

    def test_an_extension_without_grammars_gives_no_lean(
        self, fresh_store: None
    ) -> None:
        with patch.object(crate_grammars, "rust_extension", return_value=None):
            assert (
                parser_loader._get_language_library(cs.SupportedLanguage.LEAN) is None
            )
            assert not parser_loader.grammar_installed(LEAN)
            assert cs.SupportedLanguage.LEAN in parser_loader.missing_grammars()
            parsers, _ = parser_loader.load_parsers()
            assert cs.SupportedLanguage.LEAN not in parsers


class TestNonAsciiTokens:
    """The grammar names `→`, `×` and `·` with universal character names
    (`"\\u2192"`), which MSVC encodes in the system code page unless told to
    use UTF-8: on Windows the names came out as bytes py-tree-sitter could not
    decode. The repository's Cargo config gives every MSVC build `/utf-8`."""

    def test_a_non_ascii_token_is_named_in_utf8(self) -> None:
        language = crate_language(LEAN)
        assert language is not None
        kinds = {
            language.node_kind_for_id(kind_id)
            for kind_id in range(language.node_kind_count)
        }
        for token in ("→", "←", "×", "·", "≤", "≠"):
            assert token in kinds

    def test_every_msvc_build_reads_c_strings_as_utf8(self) -> None:
        config = Path(__file__).resolve().parents[2] / ".cargo" / "config.toml"
        assert config.is_file(), config
        env = tomllib.loads(config.read_text(encoding="utf-8")).get("env", {})
        for target in (
            "x86_64_pc_windows_msvc",
            "aarch64_pc_windows_msvc",
            "i686_pc_windows_msvc",
        ):
            flags = env.get(f"CFLAGS_{target}")
            assert isinstance(flags, str), sorted(env)
            assert "/utf-8" in flags.split()

    def test_no_other_target_is_given_an_msvc_flag(self) -> None:
        # Negative: GCC and Clang reject `/utf-8`, so it stays per target.
        config = Path(__file__).resolve().parents[2] / ".cargo" / "config.toml"
        env = tomllib.loads(config.read_text(encoding="utf-8")).get("env", {})
        assert "CFLAGS" not in env
        assert all(name.endswith("_msvc") for name in env if "CFLAGS" in name)


class TestParsing:
    def test_the_loaded_parser_parses_lean(self, fresh_store: None) -> None:
        parsers, queries = parser_loader.load_parsers()
        root = parsers[cs.SupportedLanguage.LEAN].parse(LIBRARY).root_node
        assert not root.has_error, str(root)
        assert root.type == "module"
        assert [child.type for child in root.named_children] == [
            "import",
            "namespace",
            "comment",
            "structure",
            "definition",
            "definition",
            "end",
        ]
        lean = queries[cs.SupportedLanguage.LEAN]
        functions = QueryCursor(lean[cs.QUERY_FUNCTIONS]).captures(root)
        classes = QueryCursor(lean[cs.QUERY_CLASSES]).captures(root)
        imports = QueryCursor(lean[cs.QUERY_IMPORTS]).captures(root)
        assert len(functions[cs.CAPTURE_FUNCTION]) == 2
        assert len(classes[cs.CAPTURE_CLASS]) == 1
        assert len(imports[cs.CAPTURE_IMPORT]) == 1

    def test_py_tree_sitter_and_the_crate_parse_lean_alike(self) -> None:
        from codebase_rag.parsers.native_trees import describe

        grammar = crate_grammar(LEAN)
        language = crate_language(LEAN)
        assert grammar is not None
        assert language is not None
        for source in (
            LIBRARY,
            b"",
            b"def broken (x : Nat :=\n",
            "def π := 3\n".encode(),
        ):
            python = describe(Parser(language).parse(source).root_node)
            assert grammar.describe(source) == python, source
        for invalid in (
            b"def broken (x : Nat :=\n",
            b"structure where where where\n",
            b"#include <stdio.h>\nint main(void) { return 0; }\n",
        ):
            assert Parser(language).parse(invalid).root_node.has_error
