"""Rust `module::item` calls resolve through the module's own namespace.

A module-qualified call names its function through the module path, so it
must bind inside that module: a direct item, or the module's re-export
(`pub use`), and NEVER an unrelated same-named function found by bare-name
search (issue #1009: ripgrep's `flags::parse()` bound `config.parse`).
"""

from pathlib import Path
from unittest.mock import MagicMock

from codebase_rag.tests.test_rust_crate_path_trait_linking import (
    _calls,
    _write,
    create_and_run_updater,
)


def test_module_qualified_call_follows_mod_rs_reexport(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # main calls flags::parse(); flags/mod.rs re-exports parse::parse.
    # The re-export is the module's namespace entry for `parse`, so the
    # edge lands on flags.parse.parse; config.rs's unrelated parse must
    # not be bound by the simple-name fallback.
    project = temp_repo / "rs_modqual_reexport"
    _write(
        project,
        {
            "Cargo.toml": '[package]\nname = "rs_modqual_reexport"\nversion = "0.1.0"\n',
            "src/main.rs": (
                "mod flags;\n\nfn main() {\n    let _ = flags::parse();\n}\n"
            ),
            "src/flags/mod.rs": (
                "pub(crate) mod config;\n"
                "pub(crate) mod parse;\n\n"
                "pub(crate) use crate::flags::parse::{ParseResult, parse};\n"
            ),
            "src/flags/parse.rs": (
                "pub(crate) struct ParseResult;\n\n"
                "pub(crate) fn parse() -> i32 {\n    parse_low()\n}\n\n"
                "fn parse_low() -> i32 {\n    1\n}\n"
            ),
            "src/flags/config.rs": "pub(crate) fn parse() -> i32 {\n    2\n}\n",
        },
    )
    create_and_run_updater(project, mock_ingestor, skip_if_missing="rust")

    base = "rs_modqual_reexport.src"
    calls = _calls(mock_ingestor)
    assert (f"{base}.main.main", f"{base}.flags.parse.parse") in calls, calls
    assert (f"{base}.main.main", f"{base}.flags.config.parse") not in calls, calls


def test_module_qualified_call_with_deep_path(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # flags::defs::build() names the function through two module segments.
    project = temp_repo / "rs_modqual_deep"
    _write(
        project,
        {
            "Cargo.toml": '[package]\nname = "rs_modqual_deep"\nversion = "0.1.0"\n',
            "src/main.rs": (
                "mod flags;\n\nfn main() {\n    let _ = flags::defs::build();\n}\n"
            ),
            "src/flags/mod.rs": "pub mod defs;\n",
            "src/flags/defs.rs": "pub fn build() -> i32 {\n    3\n}\n",
            "src/other.rs": "",
        },
    )
    create_and_run_updater(project, mock_ingestor, skip_if_missing="rust")

    base = "rs_modqual_deep.src"
    calls = _calls(mock_ingestor)
    assert (f"{base}.main.main", f"{base}.flags.defs.build") in calls, calls


def test_inline_mod_qualified_call_binds_inner_module(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # A caller inside an inline mod sees THAT mod's child module first;
    # the file-level module of the same name must not steal the edge.
    project = temp_repo / "rs_modqual_inline"
    _write(
        project,
        {
            "Cargo.toml": '[package]\nname = "rs_modqual_inline"\nversion = "0.1.0"\n',
            "src/main.rs": (
                "mod util;\n\n"
                "mod inner {\n"
                "    pub mod util {\n"
                "        pub fn go() -> i32 {\n            1\n        }\n"
                "    }\n"
                "    pub fn call() -> i32 {\n        util::go()\n    }\n"
                "}\n\n"
                "fn main() {\n    let _ = inner::call();\n}\n"
            ),
            "src/util.rs": "pub fn go() -> i32 {\n    2\n}\n",
        },
    )
    create_and_run_updater(project, mock_ingestor, skip_if_missing="rust")

    base = "rs_modqual_inline.src"
    calls = _calls(mock_ingestor)
    assert (f"{base}.main.inner.call", f"{base}.main.inner.util.go") in calls, calls
    assert (f"{base}.main.inner.call", f"{base}.util.go") not in calls, calls


def test_crate_prefixed_qualified_call_follows_reexport(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # The crate::-prefixed spelling of issue #1009's exact failure mode.
    project = temp_repo / "rs_modqual_crateprefix"
    _write(
        project,
        {
            "Cargo.toml": (
                '[package]\nname = "rs_modqual_crateprefix"\nversion = "0.1.0"\n'
            ),
            "src/main.rs": (
                "mod flags;\n\nfn main() {\n    let _ = crate::flags::parse();\n}\n"
            ),
            "src/flags/mod.rs": (
                "pub(crate) mod config;\n"
                "pub(crate) mod parse;\n\n"
                "pub(crate) use crate::flags::parse::parse;\n"
            ),
            "src/flags/parse.rs": "pub(crate) fn parse() -> i32 {\n    1\n}\n",
            "src/flags/config.rs": "pub(crate) fn parse() -> i32 {\n    2\n}\n",
        },
    )
    create_and_run_updater(project, mock_ingestor, skip_if_missing="rust")

    base = "rs_modqual_crateprefix.src"
    calls = _calls(mock_ingestor)
    assert (f"{base}.main.main", f"{base}.flags.parse.parse") in calls, calls
    assert (f"{base}.main.main", f"{base}.flags.config.parse") not in calls, calls
