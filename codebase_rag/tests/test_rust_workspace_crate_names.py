"""Workspace member crate names resolve to project qns in Rust use paths.

A `use` whose head names another workspace crate kept its raw `::` path in
the import mapping: only crate::/super::/self:: paths were rewritten at
parse time, so a cross-crate call reached its target only by trie luck and
an external import shadowing a first-party sibling still yielded a
fabricated edge (issue #1033: ripgrep's `use grep_searcher::sinks;` then
`sinks::UTF8(...)`).
"""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.tests.conftest import get_relationships
from codebase_rag.tests.test_rust_crate_path_trait_linking import (
    _calls,
    _write,
    create_and_run_updater,
)


def test_glob_member_module_qualified_call_binds_cross_crate(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # Members declared by glob; the crate name is hyphenated, spoken with
    # underscores in code. sinks::utf8() must bind the searcher crate's
    # function, never the caller crate's same-named decoy.
    project = temp_repo / "rs_ws_glob"
    _write(
        project,
        {
            "Cargo.toml": '[workspace]\nmembers = ["crates/*"]\n',
            "crates/searcher/Cargo.toml": (
                '[package]\nname = "grep-searcher"\nversion = "0.1.0"\n'
            ),
            "crates/searcher/src/lib.rs": "pub mod sinks;\n",
            "crates/searcher/src/sinks.rs": "pub fn utf8() -> i32 {\n    1\n}\n",
            "crates/core/Cargo.toml": (
                '[package]\nname = "core"\nversion = "0.1.0"\n\n'
                '[dependencies]\ngrep-searcher = { path = "../searcher" }\n'
            ),
            "crates/core/src/main.rs": (
                "mod decoy;\n\n"
                "use grep_searcher::sinks;\n\n"
                "fn main() {\n    let _ = sinks::utf8();\n}\n"
            ),
            "crates/core/src/decoy.rs": "pub fn utf8() -> i32 {\n    2\n}\n",
        },
    )
    create_and_run_updater(project, mock_ingestor, skip_if_missing="rust")

    calls = _calls(mock_ingestor)
    caller = "rs_ws_glob.crates.core.src.main.main"
    assert (caller, "rs_ws_glob.crates.searcher.src.sinks.utf8") in calls, calls
    assert (caller, "rs_ws_glob.crates.core.src.decoy.utf8") not in calls, calls


def test_listed_member_direct_item_import_binds(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # Members listed literally; `use util::helper;` imports an item
    # declared in the member's lib.rs itself.
    project = temp_repo / "rs_ws_listed"
    _write(
        project,
        {
            "Cargo.toml": '[workspace]\nmembers = ["app", "util"]\n',
            "util/Cargo.toml": '[package]\nname = "util"\nversion = "0.1.0"\n',
            "util/src/lib.rs": "pub fn helper() -> i32 {\n    1\n}\n",
            "app/Cargo.toml": (
                '[package]\nname = "app"\nversion = "0.1.0"\n\n'
                '[dependencies]\nutil = { path = "../util" }\n'
            ),
            "app/src/main.rs": (
                "mod decoy;\n\n"
                "use util::helper;\n\n"
                "fn main() {\n    let _ = helper();\n}\n"
            ),
            "app/src/decoy.rs": "pub fn helper() -> i32 {\n    2\n}\n",
        },
    )
    create_and_run_updater(project, mock_ingestor, skip_if_missing="rust")

    calls = _calls(mock_ingestor)
    caller = "rs_ws_listed.app.src.main.main"
    assert (caller, "rs_ws_listed.util.src.lib.helper") in calls, calls
    assert (caller, "rs_ws_listed.app.src.decoy.helper") not in calls, calls


def test_lib_path_override_roots_member_crate(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # A member whose lib target is repointed by `[lib] path`: the crate
    # name maps to the named file's crate, whose submodules sit beside
    # it. Module-qualified with a decoy, so a wrong root cannot pass by
    # trie luck.
    project = temp_repo / "rs_ws_libpath"
    _write(
        project,
        {
            "Cargo.toml": '[workspace]\nmembers = ["engine", "app"]\n',
            "engine/Cargo.toml": (
                '[package]\nname = "engine"\nversion = "0.1.0"\n\n'
                '[lib]\npath = "src/custom.rs"\n'
            ),
            "engine/src/custom.rs": "pub mod gear;\n",
            "engine/src/gear.rs": "pub fn spin() -> i32 {\n    1\n}\n",
            "app/Cargo.toml": (
                '[package]\nname = "app"\nversion = "0.1.0"\n\n'
                '[dependencies]\nengine = { path = "../engine" }\n'
            ),
            "app/src/main.rs": (
                "mod decoy;\n\n"
                "use engine::gear;\n\n"
                "fn main() {\n    let _ = gear::spin();\n}\n"
            ),
            "app/src/decoy.rs": "pub fn spin() -> i32 {\n    2\n}\n",
        },
    )
    create_and_run_updater(project, mock_ingestor, skip_if_missing="rust")

    calls = _calls(mock_ingestor)
    caller = "rs_ws_libpath.app.src.main.main"
    assert (caller, "rs_ws_libpath.engine.src.gear.spin") in calls, calls
    assert (caller, "rs_ws_libpath.app.src.decoy.spin") not in calls, calls


def test_lib_name_override_binds_by_target_name(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # `[lib] name` overrides the import spelling: dependents must write
    # the lib target's name, not the package name, so the map keys on it.
    project = temp_repo / "rs_ws_libname"
    _write(
        project,
        {
            "Cargo.toml": '[workspace]\nmembers = ["searcher", "app"]\n',
            "searcher/Cargo.toml": (
                '[package]\nname = "grep-searcher"\nversion = "0.1.0"\n\n'
                '[lib]\nname = "searcher"\n'
            ),
            "searcher/src/lib.rs": "pub mod sinks;\n",
            "searcher/src/sinks.rs": "pub fn utf8() -> i32 {\n    1\n}\n",
            "app/Cargo.toml": (
                '[package]\nname = "app"\nversion = "0.1.0"\n\n'
                '[dependencies]\ngrep-searcher = { path = "../searcher" }\n'
            ),
            "app/src/main.rs": (
                "mod decoy;\n\n"
                "use searcher::sinks;\n\n"
                "fn main() {\n    let _ = sinks::utf8();\n}\n"
            ),
            "app/src/decoy.rs": "pub fn utf8() -> i32 {\n    2\n}\n",
        },
    )
    create_and_run_updater(project, mock_ingestor, skip_if_missing="rust")

    calls = _calls(mock_ingestor)
    caller = "rs_ws_libname.app.src.main.main"
    assert (caller, "rs_ws_libname.searcher.src.sinks.utf8") in calls, calls
    assert (caller, "rs_ws_libname.app.src.decoy.utf8") not in calls, calls


def test_external_import_shadowing_sibling_is_dropped(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # `use std::fmt;` binds `fmt` to std in worker.rs; the sibling
    # src/fmt.rs must not receive the call by bare-name fallback. With
    # workspace crates resolved at parse time, an import-bound head that
    # still resolves to no project qn is genuinely external: a decided
    # drop, not a trie guess.
    project = temp_repo / "rs_ws_shadow"
    _write(
        project,
        {
            "Cargo.toml": '[package]\nname = "shadow"\nversion = "0.1.0"\n',
            "src/main.rs": (
                "mod fmt;\nmod worker;\n\nfn main() {\n"
                "    let _ = worker::run();\n    let _ = fmt::format();\n}\n"
            ),
            "src/worker.rs": (
                "use std::fmt;\n\n"
                "pub fn run() -> String {\n"
                '    fmt::format(format_args!("hi"))\n'
                "}\n"
            ),
            "src/fmt.rs": "pub fn format() -> i32 {\n    2\n}\n",
        },
    )
    create_and_run_updater(project, mock_ingestor, skip_if_missing="rust")

    calls = _calls(mock_ingestor)
    assert (
        "rs_ws_shadow.src.worker.run",
        "rs_ws_shadow.src.fmt.format",
    ) not in calls, calls
    # main's own unshadowed module-qualified call keeps its edge.
    assert (
        "rs_ws_shadow.src.main.main",
        "rs_ws_shadow.src.fmt.format",
    ) in calls, calls


@pytest.mark.parametrize(
    ("package", "lib", "head"),
    [
        ("app", "", "app"),
        ("my-lib", "", "my_lib"),
        ("pkg", '[lib]\nname = "tools"\n', "tools"),
    ],
)
def test_crate_name_calls_in_tests_and_examples(
    temp_repo: Path, mock_ingestor: MagicMock, package: str, lib: str, head: str
) -> None:
    project = temp_repo / "paths"
    _write(
        project,
        {
            "Cargo.toml": f'[package]\nname = "{package}"\nversion = "0.1.0"\nedition = "2021"\n{lib}',
            "src/lib.rs": "pub mod aaa;\npub mod text;\npub use text::pad;\n",
            "src/text.rs": "pub fn pad(s: &str) -> &str { s }\npub fn trim(s: &str) -> &str { s }\n",
            "src/aaa.rs": "pub fn pad(n: u32) -> u32 { n }\npub fn trim(n: u32) -> u32 { n }\n",
            "tests/it.rs": (
                "#[test]\nfn via_name() {\n"
                f'    {head}::pad("x");\n'
                f'    {head}::text::pad("y");\n'
                f'    {head}::text::trim("z");\n'
                "}\n"
            ),
            "examples/demo.rs": f'fn main() {{ {head}::text::trim("e"); }}\n',
            "examples/local.rs": f"mod {head} {{ pub fn pad() {{}} }}\nfn main() {{ {head}::pad(); }}\n",
        },
    )
    create_and_run_updater(project, mock_ingestor, skip_if_missing="rust")
    calls = {
        (call.args[0][2], call.kwargs["properties"][cs.KEY_LINE]): (
            call.args[2][2],
            call.kwargs["properties"][cs.KEY_RESOLUTION],
        )
        for call in get_relationships(mock_ingestor, cs.RelationshipType.CALLS)
    }
    assert calls == {
        ("paths.tests.it.via_name", 3): ("paths.src.text.pad", cs.EdgeResolution.EXACT),
        ("paths.tests.it.via_name", 4): ("paths.src.text.pad", cs.EdgeResolution.EXACT),
        ("paths.tests.it.via_name", 5): (
            "paths.src.text.trim",
            cs.EdgeResolution.EXACT,
        ),
        ("paths.examples.demo.main", 1): (
            "paths.src.text.trim",
            cs.EdgeResolution.EXACT,
        ),
        ("paths.examples.local.main", 2): (
            f"paths.examples.local.{head}.pad",
            cs.EdgeResolution.EXACT,
        ),
    }


def test_crate_name_call_keeps_dependency_type(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    project = temp_repo / "paths"
    registry = "pub struct Registry;\nimpl Registry { pub fn new() -> Self { Self } }\n"
    _write(
        project,
        {
            "Cargo.toml": '[workspace]\nmembers = ["a", "b"]\n',
            "a/Cargo.toml": (
                '[package]\nname = "a"\nversion = "0.1.0"\nedition = "2021"\n'
                '[dependencies]\nb = { path = "../b" }\n'
            ),
            "a/src/lib.rs": registry + "pub fn run() { let _ = b::Registry::new(); }\n",
            "b/Cargo.toml": '[package]\nname = "b"\nversion = "0.1.0"\n',
            "b/src/lib.rs": registry,
        },
    )
    create_and_run_updater(project, mock_ingestor, skip_if_missing="rust")
    assert _calls(mock_ingestor) == {
        ("paths.a.src.lib.run", "paths.b.src.lib.Registry.new")
    }


def test_local_mod_with_intermediate_alias_shadows_crate_name(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # CodeRabbit, PR #4094: a local `mod app` with an intermediate `pub use`
    # alias shadows the Cargo library `app`, so `app::text::trim()` must not
    # fall back to the Cargo library's `src/text.rs::trim`.
    project = temp_repo / "paths"
    _write(
        project,
        {
            "Cargo.toml": '[package]\nname = "app"\nversion = "0.1.0"\nedition = "2021"\n',
            "src/lib.rs": "pub mod text;\n",
            "src/text.rs": "pub fn trim(s: &str) -> &str { s }\n",
            "examples/shadow.rs": (
                "mod app {\n"
                "    pub mod local { pub fn trim() {} }\n"
                "    pub use self::local as text;\n"
                "}\n"
                "fn main() { app::text::trim(); }\n"
            ),
            "examples/unshadowed.rs": 'fn main() { app::text::trim("ok"); }\n',
        },
    )
    create_and_run_updater(project, mock_ingestor, skip_if_missing="rust")
    calls = {
        (call.args[0][2], call.kwargs["properties"][cs.KEY_LINE]): (
            call.args[2][2],
            call.kwargs["properties"][cs.KEY_RESOLUTION],
        )
        for call in get_relationships(mock_ingestor, cs.RelationshipType.CALLS)
    }
    assert calls == {
        ("paths.examples.shadow.main", 5): (
            "paths.examples.shadow.app.local.trim",
            cs.EdgeResolution.EXACT,
        ),
        ("paths.examples.unshadowed.main", 1): (
            "paths.src.text.trim",
            cs.EdgeResolution.EXACT,
        ),
    }


def test_glob_imported_local_module_shadows_crate_name(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    project = temp_repo / "paths"
    _write(
        project,
        {
            "Cargo.toml": '[package]\nname = "app"\nversion = "0.1.0"\nedition = "2021"\n',
            "src/lib.rs": "pub fn trim(s: &str) -> &str { s }\n",
            "examples/glob_shadow.rs": (
                "mod local {\n"
                "    pub mod app {\n"
                "        pub fn trim() {}\n"
                "    }\n"
                "}\n"
                "use self::local::*;\n"
                "fn main() { app::trim(); }\n"
            ),
            "examples/no_glob.rs": 'fn main() { app::trim("ok"); }\n',
        },
    )
    create_and_run_updater(project, mock_ingestor, skip_if_missing="rust")
    calls = {
        (call.args[0][2], call.kwargs["properties"][cs.KEY_LINE]): (
            call.args[2][2],
            call.kwargs["properties"][cs.KEY_RESOLUTION],
        )
        for call in get_relationships(mock_ingestor, cs.RelationshipType.CALLS)
    }
    assert calls == {
        ("paths.examples.glob_shadow.main", 7): (
            "paths.examples.glob_shadow.local.app.trim",
            cs.EdgeResolution.EXACT,
        ),
        ("paths.examples.no_glob.main", 1): (
            "paths.src.lib.trim",
            cs.EdgeResolution.EXACT,
        ),
    }


def test_private_child_module_is_not_glob_imported_over_crate_name(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    project = temp_repo / "paths"
    _write(
        project,
        {
            "Cargo.toml": '[package]\nname = "app"\nversion = "0.1.0"\nedition = "2021"\n',
            "src/lib.rs": "pub fn trim(s: &str) -> &str { s }\n",
            "examples/private_mod.rs": (
                "mod local {\n"
                "    mod app {\n"
                "        pub fn trim() {}\n"
                "    }\n"
                "}\n"
                "use self::local::*;\n"
                'fn main() { app::trim("ok"); }\n'
            ),
            "examples/pub_super_mod.rs": (
                "mod local {\n"
                "    pub(super) mod app {\n"
                "        pub fn trim() {}\n"
                "    }\n"
                "}\n"
                "use self::local::*;\n"
                "fn main() { app::trim(); }\n"
            ),
        },
    )
    create_and_run_updater(project, mock_ingestor, skip_if_missing="rust")
    calls = {
        (call.args[0][2], call.kwargs["properties"][cs.KEY_LINE]): (
            call.args[2][2],
            call.kwargs["properties"][cs.KEY_RESOLUTION],
        )
        for call in get_relationships(mock_ingestor, cs.RelationshipType.CALLS)
    }
    assert calls == {
        ("paths.examples.private_mod.main", 7): (
            "paths.src.lib.trim",
            cs.EdgeResolution.EXACT,
        ),
        ("paths.examples.pub_super_mod.main", 7): (
            "paths.examples.pub_super_mod.local.app.trim",
            cs.EdgeResolution.EXACT,
        ),
    }


def test_private_named_use_blocks_nested_glob_export_but_not_other_globs(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    project = temp_repo / "paths"
    _write(
        project,
        {
            "Cargo.toml": '[package]\nname = "app"\nversion = "0.1.0"\nedition = "2021"\n',
            "src/lib.rs": "pub fn trim(s: &str) -> &str { s }\n",
            "examples/shadowed.rs": (
                "mod local {\n"
                "    pub mod exported { pub mod app { pub fn trim() {} } }\n"
                "    pub mod hidden { pub mod app { pub fn trim() {} } }\n"
                "    pub use self::exported::*;\n"
                "    use self::hidden::app;\n"
                "}\n"
                "use self::local::*;\n"
                'fn main() { app::trim("ok"); }\n'
            ),
            "examples/second_glob.rs": (
                "mod local {\n"
                "    pub mod exported { pub mod app { pub fn trim() {} } }\n"
                "    pub mod hidden { pub mod app { pub fn trim() {} } }\n"
                "    pub use self::exported::*;\n"
                "    use self::hidden::app;\n"
                "}\n"
                "mod other {\n"
                "    pub mod app { pub fn trim() {} }\n"
                "}\n"
                "use self::local::*;\n"
                "use self::other::*;\n"
                "fn main() { app::trim(); }\n"
            ),
        },
    )
    create_and_run_updater(project, mock_ingestor, skip_if_missing="rust")
    calls = {
        (call.args[0][2], call.kwargs["properties"][cs.KEY_LINE]): (
            call.args[2][2],
            call.kwargs["properties"][cs.KEY_RESOLUTION],
        )
        for call in get_relationships(mock_ingestor, cs.RelationshipType.CALLS)
    }
    assert calls == {
        ("paths.examples.shadowed.main", 8): (
            "paths.src.lib.trim",
            cs.EdgeResolution.EXACT,
        ),
        ("paths.examples.second_glob.main", 12): (
            "paths.examples.second_glob.other.app.trim",
            cs.EdgeResolution.EXACT,
        ),
    }


def test_fn_body_and_inline_mod_globs_take_precedence(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    project = temp_repo / "paths"
    _write(
        project,
        {
            "Cargo.toml": '[package]\nname = "app"\nversion = "0.1.0"\nedition = "2021"\n',
            "src/lib.rs": "pub fn trim(s: &str) -> &str { s }\n",
            "examples/fn_glob.rs": (
                "mod app { pub fn trim() {} }\n"
                "mod other { pub mod app { pub fn trim() {} } }\n"
                "fn main() {\n"
                "    use self::other::*;\n"
                "    app::trim();\n"
                "}\n"
            ),
            "examples/inline_glob.rs": (
                "mod inner {\n"
                "    mod local { pub mod app { pub fn trim() {} } }\n"
                "    use self::local::*;\n"
                "    pub fn run() { app::trim(); }\n"
                "}\n"
            ),
        },
    )
    create_and_run_updater(project, mock_ingestor, skip_if_missing="rust")
    calls = {
        (call.args[0][2], call.kwargs["properties"][cs.KEY_LINE]): (
            call.args[2][2],
            call.kwargs["properties"][cs.KEY_RESOLUTION],
        )
        for call in get_relationships(mock_ingestor, cs.RelationshipType.CALLS)
    }
    assert calls == {
        ("paths.examples.fn_glob.main", 5): (
            "paths.examples.fn_glob.other.app.trim",
            cs.EdgeResolution.EXACT,
        ),
        ("paths.examples.inline_glob.inner.run", 4): (
            "paths.examples.inline_glob.inner.local.app.trim",
            cs.EdgeResolution.EXACT,
        ),
    }


def test_glob_blocked_route_does_not_suppress_visible_route(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    project = temp_repo / "paths"
    _write(
        project,
        {
            "Cargo.toml": '[package]\nname = "app"\nversion = "0.1.0"\nedition = "2021"\n',
            "src/lib.rs": "pub fn trim(s: &str) -> &str { s }\n",
            "examples/blocked_first.rs": (
                "mod allowed {\n"
                "    pub mod source {\n"
                "        pub(super) mod app { pub fn trim() {} }\n"
                "    }\n"
                "    pub mod bridge { pub use super::source::*; }\n"
                "    pub fn run() {\n"
                "        use crate::outside::*;\n"
                "        use self::bridge::*;\n"
                "        app::trim();\n"
                "    }\n"
                "}\n"
                "mod outside { pub use crate::allowed::source::*; }\n"
                "fn main() { allowed::run(); }\n"
            ),
            "examples/visible_first.rs": (
                "mod allowed {\n"
                "    pub mod source {\n"
                "        pub(super) mod app { pub fn trim() {} }\n"
                "    }\n"
                "    pub mod bridge { pub use super::source::*; }\n"
                "    pub fn run() {\n"
                "        use self::bridge::*;\n"
                "        use crate::outside::*;\n"
                "        app::trim();\n"
                "    }\n"
                "}\n"
                "mod outside { pub use crate::allowed::source::*; }\n"
                "fn main() { allowed::run(); }\n"
            ),
        },
    )
    create_and_run_updater(project, mock_ingestor, skip_if_missing="rust")
    calls = {
        (call.args[0][2], call.kwargs["properties"][cs.KEY_LINE]): (
            call.args[2][2],
            call.kwargs["properties"][cs.KEY_RESOLUTION],
        )
        for call in get_relationships(mock_ingestor, cs.RelationshipType.CALLS)
    }
    assert calls[("paths.examples.blocked_first.allowed.run", 9)] == (
        "paths.examples.blocked_first.allowed.source.app.trim",
        cs.EdgeResolution.EXACT,
    )
    assert calls[("paths.examples.visible_first.allowed.run", 9)] == (
        "paths.examples.visible_first.allowed.source.app.trim",
        cs.EdgeResolution.EXACT,
    )


def test_restore_unparsed_imports_preserves_and_updates_rust_mod_visibility(
    temp_repo: Path,
) -> None:
    from codebase_rag.parser_loader import load_parsers
    from codebase_rag.parsers.import_processor import ImportProcessor

    parsers, queries = load_parsers()
    rust_parser = parsers.get(cs.SupportedLanguage.RUST)
    if rust_parser is None:
        pytest.skip("rust parser unavailable")

    processor = ImportProcessor(
        repo_path=temp_repo,
        project_name="paths",
        ingestor=None,
        function_registry={},
    )
    module_qn = "paths.examples.private_mod"

    private_tree = rust_parser.parse(
        b"mod local {\n    mod app {\n        pub fn trim() {}\n    }\n}\n"
    )
    processor.restore_unparsed_imports(
        private_tree.root_node,
        module_qn,
        cs.SupportedLanguage.RUST,
        queries,
        {},
    )
    assert processor.rust_restricted_mod_names[f"{module_qn}.local"]["app"] == (
        f"{module_qn}.local"
    )

    public_tree = rust_parser.parse(
        b"mod local {\n    pub mod app {\n        pub fn trim() {}\n    }\n}\n"
    )
    processor.restore_unparsed_imports(
        public_tree.root_node,
        module_qn,
        cs.SupportedLanguage.RUST,
        queries,
        {},
    )
    assert "app" not in processor.rust_restricted_mod_names.get(
        f"{module_qn}.local", {}
    )


def test_glob_validates_every_intermediate_importer(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    project = temp_repo / "paths"
    _write(
        project,
        {
            "Cargo.toml": '[package]\nname = "app"\nversion = "0.1.0"\nedition = "2021"\n',
            "src/lib.rs": "pub fn trim(s: &str) -> &str { s }\n",
            "examples/blocked_hop.rs": (
                "mod local { pub fn do_trim(_s: &str) {} }\n"
                "mod allowed {\n"
                "    pub mod source {\n"
                "        pub(super) mod app { pub use crate::local::do_trim as trim; }\n"
                "    }\n"
                "    pub mod bridge { pub use super::source::*; }\n"
                "    pub fn run() {\n"
                "        use crate::outside::*;\n"
                '        app::trim("x");\n'
                "    }\n"
                "}\n"
                "mod outside { pub use crate::allowed::bridge::*; }\n"
                "fn main() { allowed::run(); }\n"
            ),
            "examples/blocked_then_visible_hop.rs": (
                "mod local { pub fn do_trim(_s: &str) {} }\n"
                "mod allowed {\n"
                "    pub mod source {\n"
                "        pub(super) mod app { pub use crate::local::do_trim as trim; }\n"
                "    }\n"
                "    pub mod bridge { pub use super::source::*; }\n"
                "    pub fn run() {\n"
                "        use crate::outside::*;\n"
                "        use self::bridge::*;\n"
                '        app::trim("x");\n'
                "    }\n"
                "}\n"
                "mod outside { pub use crate::allowed::bridge::*; }\n"
                "fn main() { allowed::run(); }\n"
            ),
        },
    )
    create_and_run_updater(project, mock_ingestor, skip_if_missing="rust")
    calls = {
        (call.args[0][2], call.kwargs["properties"][cs.KEY_LINE]): (
            call.args[2][2],
            call.kwargs["properties"][cs.KEY_RESOLUTION],
        )
        for call in get_relationships(mock_ingestor, cs.RelationshipType.CALLS)
    }
    assert calls[("paths.examples.blocked_hop.allowed.run", 9)] == (
        "paths.src.lib.trim",
        cs.EdgeResolution.EXACT,
    )
    assert calls[("paths.examples.blocked_then_visible_hop.allowed.run", 10)] == (
        "paths.examples.blocked_then_visible_hop.local.do_trim",
        cs.EdgeResolution.EXACT,
    )
