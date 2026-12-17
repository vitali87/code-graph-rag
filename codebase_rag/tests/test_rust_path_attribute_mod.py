"""A `#[path]` attribute redirects a Rust mod declaration to another file.

The qn scheme is path-derived, so the target keys under where the FILE
sits, while every declaration-side resolution used to compute the
name-derived spelling: a qn no module owns. Both consumers now read the
attribute, so a `#[cfg(test)]` gate reaches the file it names and a crate
path through the declared name lands on that file too (issue #1035).
"""

import time
from pathlib import Path
from unittest.mock import MagicMock

from codebase_rag.parsers.import_processor import (
    RustEntryDecls,
    _rs_entry_decls_of,
    _rs_strip_comments_and_strings,
    _rs_top_level_only,
)
from codebase_rag.tests.test_rust_cfg_test_mod_declarations import _declared_gates
from codebase_rag.tests.test_rust_crate_path_trait_linking import (
    _calls,
    _write,
    create_and_run_updater,
)


def test_path_attribute_gate_names_the_target_file_module(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # `#[path = "support/helpers.rs"] mod helpers;` in src/lib.rs backs
    # src/support/helpers.rs, which indexes as src.support.helpers. The
    # name-derived src.helpers owns nothing, so recording it leaves the
    # gate inert and `fixture` reads as production code.
    project = temp_repo / "rs_path_attr"
    _write(
        project,
        {
            "Cargo.toml": '[package]\nname = "rs_path_attr"\nversion = "0.1.0"\n',
            "src/lib.rs": (
                "#[cfg(test)]\n"
                '#[path = "support/helpers.rs"]\n'
                "mod helpers;\n"
                "\n"
                "pub fn add(a: i32, b: i32) -> i32 {\n"
                "    a + b\n"
                "}\n"
            ),
            "src/support/helpers.rs": ("pub(crate) fn fixture() -> i32 {\n    7\n}\n"),
        },
    )
    create_and_run_updater(project, mock_ingestor, skip_if_missing="rust")
    gates = _declared_gates(mock_ingestor, "rs_path_attr.src.lib")
    assert "rs_path_attr.src.support.helpers" in gates, gates


def test_crate_path_resolves_through_a_redirected_module(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # `crate::helpers::fixture()` names the module by its DECLARED name
    # while the module keys under the redirected file, so the crate path
    # has to land on the file's qn to reach anything at all.
    project = temp_repo / "rs_path_attr_call"
    _write(
        project,
        {
            "Cargo.toml": (
                '[package]\nname = "rs_path_attr_call"\nversion = "0.1.0"\n'
            ),
            "src/lib.rs": (
                '#[path = "support/helpers.rs"]\n'
                "mod helpers;\n"
                "pub mod a;\n"
                "pub mod decoy;\n"
            ),
            "src/support/helpers.rs": "pub(crate) fn fixture() -> i32 {\n    7\n}\n",
            "src/decoy.rs": "pub fn fixture() -> i32 {\n    1\n}\n",
            "src/a.rs": ("pub fn run() -> i32 {\n    crate::helpers::fixture()\n}\n"),
        },
    )
    create_and_run_updater(project, mock_ingestor, skip_if_missing="rust")
    calls = _calls(mock_ingestor)
    assert (
        "rs_path_attr_call.src.a.run",
        "rs_path_attr_call.src.support.helpers.fixture",
    ) in calls, calls
    assert (
        "rs_path_attr_call.src.a.run",
        "rs_path_attr_call.src.decoy.fixture",
    ) not in calls, calls


def test_super_inside_a_redirect_target_climbs_the_module_tree(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # `#[path]` moves the FILE, not the module's place in the tree. `rig` is
    # `crate::engine::rig`, so `super` is `engine` and `super::sib` is backed
    # by src/engine/sib.rs. Popping a segment off the file's own qn lands on
    # src/fixtures instead, where an undeclared shadow answers (issue #1083).
    project = temp_repo / "rs_path_attr_super_target"
    _write(
        project,
        {
            "Cargo.toml": (
                '[package]\nname = "rs_path_attr_super_target"\nversion = "0.1.0"\n'
            ),
            "src/lib.rs": "pub mod engine;\n",
            "src/engine.rs": '#[path = "fixtures/rig.rs"]\npub mod rig;\npub mod sib;\n',
            "src/engine/sib.rs": "pub fn run() -> i32 {\n    1\n}\n",
            "src/fixtures/sib.rs": "pub fn run() -> i32 {\n    9\n}\n",
            "src/fixtures/rig.rs": (
                "pub fn build() -> i32 {\n    super::sib::run()\n}\n"
            ),
        },
    )
    create_and_run_updater(project, mock_ingestor, skip_if_missing="rust")
    calls = _calls(mock_ingestor)
    caller = "rs_path_attr_super_target.src.fixtures.rig.build"
    assert (caller, "rs_path_attr_super_target.src.engine.sib.run") in calls, calls
    assert (caller, "rs_path_attr_super_target.src.fixtures.sib.run") not in calls, (
        calls
    )


def test_super_super_from_a_redirect_target_climbs_declarer_by_declarer(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # `b` is `crate::a::b` and `a` is `crate::a`, both moved, so the two
    # climbs are one hop each through the declaring module and land on the
    # crate root. Popping segments off the declarer's own path instead stops
    # inside src/fx, where a shadow answers.
    project = temp_repo / "rs_path_attr_super_nested"
    _write(
        project,
        {
            "Cargo.toml": (
                '[package]\nname = "rs_path_attr_super_nested"\nversion = "0.1.0"\n'
            ),
            "src/lib.rs": '#[path = "fx/a.rs"]\npub mod a;\npub mod top;\n',
            "src/fx/a.rs": '#[path = "b.rs"]\npub mod b;\n',
            "src/fx/b.rs": ("pub fn build() -> i32 {\n    super::super::top::f()\n}\n"),
            "src/top.rs": "pub fn f() -> i32 {\n    1\n}\n",
            "src/fx/top.rs": "pub fn f() -> i32 {\n    9\n}\n",
        },
    )
    create_and_run_updater(project, mock_ingestor, skip_if_missing="rust")
    calls = _calls(mock_ingestor)
    caller = "rs_path_attr_super_nested.src.fx.b.build"
    assert (caller, "rs_path_attr_super_nested.src.top.f") in calls, calls
    assert (caller, "rs_path_attr_super_nested.src.fx.top.f") not in calls, calls


def test_a_redirect_under_cargos_src_bin_still_moves_its_target(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # `bin` is a build-output ignore EXCEPT directly under src/, where cargo
    # keeps first-party binaries. The graph holds those files, so the sweep
    # that reads their declarations has to walk there too.
    project = temp_repo / "rs_path_attr_super_bin"
    _write(
        project,
        {
            "Cargo.toml": (
                '[package]\nname = "rs_path_attr_super_bin"\nversion = "0.1.0"\n'
            ),
            "src/lib.rs": "pub fn lib_root() -> i32 {\n    0\n}\n",
            "src/bin/tool.rs": (
                '#[path = "fx/rig.rs"]\nmod rig;\nmod sib;\nfn main() {}\n'
            ),
            "src/bin/tool/sib.rs": "pub fn run() -> i32 {\n    1\n}\n",
            "src/bin/fx/sib.rs": "pub fn run() -> i32 {\n    9\n}\n",
            "src/bin/fx/rig.rs": (
                "pub fn build() -> i32 {\n    super::sib::run()\n}\n"
            ),
        },
    )
    create_and_run_updater(project, mock_ingestor, skip_if_missing="rust")
    calls = _calls(mock_ingestor)
    caller = "rs_path_attr_super_bin.src.bin.fx.rig.build"
    assert (caller, "rs_path_attr_super_bin.src.bin.tool.sib.run") in calls, calls
    assert (caller, "rs_path_attr_super_bin.src.bin.fx.sib.run") not in calls, calls


def test_a_new_redirect_moves_its_target_for_the_watcher(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # The realtime watcher re-parses without entering _process_files, so the
    # per-run reset never fires. An edit that adds or drops a redirect
    # changes who declares the target, and a stale map keeps `super::` in
    # that file pointing where it no longer belongs.
    project = temp_repo / "rs_path_attr_super_watch"
    _write(
        project,
        {
            "Cargo.toml": (
                '[package]\nname = "rs_path_attr_super_watch"\nversion = "0.1.0"\n'
            ),
            "src/lib.rs": "pub mod engine;\n",
            "src/engine.rs": "pub mod sib;\n",
            "src/engine/sib.rs": "pub fn run() -> i32 {\n    1\n}\n",
            "src/fixtures/rig.rs": (
                "pub fn build() -> i32 {\n    super::sib::run()\n}\n"
            ),
        },
    )
    updater = create_and_run_updater(project, mock_ingestor, skip_if_missing="rust")
    processor = updater.factory.import_processor
    target = "rs_path_attr_super_watch.src.fixtures.rig"
    assert processor._rust_logical_parent(target) is None
    engine = project / "src" / "engine.rs"
    engine.write_text(
        '#[path = "fixtures/rig.rs"]\npub mod rig;\npub mod sib;\n', encoding="utf-8"
    )
    processor.refresh_rust_path_caches_for(engine, created=False)
    assert (
        processor._rust_logical_parent(target) == "rs_path_attr_super_watch.src.engine"
    )


def test_a_commented_out_redirect_does_not_hijack_a_live_declaration(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # The declaration scan reads comment-and-string-blanked source so that
    # no comment or literal can present a declaration. The `#[path]` value
    # has to survive that blanking to be read at all, and keeping it must
    # not reopen the door: an attribute inside a comment is not one.
    project = temp_repo / "rs_path_attr_comment"
    _write(
        project,
        {
            "Cargo.toml": (
                '[package]\nname = "rs_path_attr_comment"\nversion = "0.1.0"\n'
            ),
            "src/lib.rs": (
                "/* previous layout:\n"
                '#[path = "decoy.rs"]\n'
                "mod helpers;\n"
                "*/\n"
                "mod helpers;\n"
                "pub mod decoy;\n"
                "pub mod a;\n"
            ),
            "src/helpers.rs": "pub fn fixture() -> i32 {\n    7\n}\n",
            "src/decoy.rs": "pub fn fixture() -> i32 {\n    1\n}\n",
            "src/a.rs": "pub fn run() -> i32 {\n    crate::helpers::fixture()\n}\n",
        },
    )
    create_and_run_updater(project, mock_ingestor, skip_if_missing="rust")
    calls = _calls(mock_ingestor)
    caller = "rs_path_attr_comment.src.a.run"
    assert (caller, "rs_path_attr_comment.src.helpers.fixture") in calls, calls
    assert (caller, "rs_path_attr_comment.src.decoy.fixture") not in calls, calls


def test_an_absolute_redirect_claims_nothing(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # An absolute path names a file outside the indexed tree, so both the
    # gate and the crate path stand down rather than inventing a spelling.
    project = temp_repo / "rs_path_attr_abs"
    _write(
        project,
        {
            "Cargo.toml": ('[package]\nname = "rs_path_attr_abs"\nversion = "0.1.0"\n'),
            "src/lib.rs": (
                "#[cfg(test)]\n"
                '#[path = "/nowhere/helpers.rs"]\n'
                "mod helpers;\n"
                "\n"
                "pub fn add() -> i32 {\n    1\n}\n"
            ),
        },
    )
    create_and_run_updater(project, mock_ingestor, skip_if_missing="rust")
    gates = _declared_gates(mock_ingestor, "rs_path_attr_abs.src.lib")
    assert not any("nowhere" in gate for gate in gates), gates


def _scan_cost_per_char(source: str) -> tuple[float, RustEntryDecls]:
    """Best-of-three seconds per scanned character, and what was found."""
    top_level = _rs_top_level_only(_rs_strip_comments_and_strings(source))
    best = None
    for _ in range(3):
        start = time.perf_counter()
        decls = _rs_entry_decls_of(top_level)
        elapsed = time.perf_counter() - start
        best = elapsed if best is None else min(best, elapsed)
    assert best is not None
    return best / len(top_level), decls


def test_the_declaration_scan_stays_linear_in_blank_source() -> None:
    # Every declaration pattern opened `^\s*`, and `\s` matches newlines, so
    # under MULTILINE each line start rescanned the whole run of whitespace
    # after it. Comment blanking turns a licence header or a doc block into
    # exactly that run, and every crate entry file is scanned in full with no
    # prescan in front of it (issue #1087).
    #
    # The comparison is against DENSE source through the same code path, so
    # the machine's speed cancels and what is left is the property itself:
    # whether blanked text costs more per character than real code. It did,
    # by about 59000x; it now costs about 4x, and no absolute wall-clock
    # budget has to be guessed for the slowest CI worker.
    blank = "pub mod a;\n" + "// a line of an ordinary doc block\n" * 20000
    dense = "pub mod a;\n" + "pub fn f(a: i32) -> i32 { a + 1 }\n" * 20000
    blank_cost, decls = _scan_cost_per_char(blank)
    dense_cost, _ = _scan_cost_per_char(dense)
    assert "a" in decls.mods, decls
    assert blank_cost < dense_cost * 50, (
        f"blank {blank_cost * 1e9:.1f}ns/char vs dense {dense_cost * 1e9:.1f}ns/char"
    )
