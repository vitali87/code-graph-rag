"""Rust attribute arguments are not call sites (issue #2541).

tree-sitter-rust gives an attribute's arguments the same `token_tree` node a
macro body gets, so the macro-internal call pattern (`ident` followed by a
`(...)` group) also matched `skip(self)` in `#[instrument(skip(self))]` and
`all(..)`/`not(..)` in `#[cfg(all(not(test)))]`. Each bound heuristically to
any same-named project function, from the enclosing module, even when the
function was private to another module and never imported.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from unittest.mock import MagicMock

from codebase_rag import constants as cs
from codebase_rag.tests.conftest import create_and_run_updater
from evals.dead_code import cgr_dead_code, default_dead_code_config

RUST_AVAILABLE = importlib.util.find_spec("tree_sitter_rust") is not None


_CARGO = '[package]\nname = "rsattr"\nversion = "0.1.0"\n'


_UTIL = (
    "pub fn skip(n: usize) -> usize { n + 1 }\n"
    "pub fn all(v: &[bool]) -> bool { v.iter().all(|b| *b) }\n"
    "pub fn not(b: bool) -> bool { !b }\n"
)


def _write(project: Path, files: dict[str, str]) -> None:
    for rel_path, source in files.items():
        target = project / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(source, encoding="utf-8")


def _index(project: Path, mock_ingestor: MagicMock, files: dict[str, str]) -> None:
    _write(project, {"Cargo.toml": _CARGO, **files})
    create_and_run_updater(project, mock_ingestor, skip_if_missing="rust")


def _calls(mock_ingestor: MagicMock) -> set[tuple[str, str, str]]:
    return {
        (str(c.args[0][0]), str(c.args[0][2]), str(c.args[2][2]))
        for c in mock_ingestor.ensure_relationship_batch.call_args_list
        if c.args[1] == cs.RelationshipType.CALLS
    }


def _callers_of(mock_ingestor: MagicMock, callee_suffix: str) -> set[str]:
    return {
        caller
        for _, caller, callee in _calls(mock_ingestor)
        if callee.endswith(callee_suffix)
    }


def _dead_code_repo(tmp_path: Path) -> Path:
    root = tmp_path / "rsattr_dead"
    _write(
        root,
        {
            "Cargo.toml": _CARGO,
            "src/main.rs": (
                "mod frame;\n"
                "mod server;\n"
                "\n"
                "#[tokio::main]\n"
                "async fn main() {\n"
                "    server::Handler { n: 1 }.run();\n"
                "}\n"
            ),
            "src/frame.rs": "fn skip(n: usize) -> usize { n + 1 }\n",
            "src/server.rs": (
                "use tracing::instrument;\n"
                "\n"
                "pub struct Handler { pub n: usize }\n"
                "\n"
                "impl Handler {\n"
                "    #[instrument(skip(self))]\n"
                "    pub fn run(&self) -> usize { self.n }\n"
                "}\n"
                "\n"
                "#[cfg(test)]\n"
                "mod tests {\n"
                "    fn fixture() -> usize { 3 }\n"
                "\n"
                "    #[test]\n"
                "    fn plain() { assert_eq!(fixture(), 3); }\n"
                "\n"
                "    #[tokio::test]\n"
                "    async fn scoped() {}\n"
                "}\n"
            ),
        },
    )
    return root


class TestAttributeArgumentsAreNotCalls:
    def test_issue_repro_records_no_calls(
        self, temp_repo: Path, mock_ingestor: MagicMock
    ) -> None:
        # The issue's repro verbatim: app.rs never imports util, and nothing
        # in either file calls anything, so the graph must hold no CALLS.
        project = temp_repo / "rsattr"
        _index(
            project,
            mock_ingestor,
            {
                "src/lib.rs": "pub mod app;\npub mod util;\n",
                "src/util.rs": _UTIL,
                "src/app.rs": (
                    "use tracing::instrument;\n"
                    "\n"
                    "#[derive(Debug, Clone)]\n"
                    "pub struct App { n: usize }\n"
                    "\n"
                    "impl App {\n"
                    "    #[instrument(skip(self))]\n"
                    "    pub fn step(&self, k: usize) -> usize { self.n + k }\n"
                    "\n"
                    '    #[cfg(all(not(test), target_os = "linux"))]\n'
                    "    pub fn only_linux(&self) -> usize { self.n }\n"
                    "}\n"
                ),
            },
        )
        calls = _calls(mock_ingestor)
        assert calls == set(), f"attribute arguments indexed as calls: {sorted(calls)}"

    def test_cfg_combinators_on_a_function_are_not_calls(
        self, temp_repo: Path, mock_ingestor: MagicMock
    ) -> None:
        project = temp_repo / "rsattr_cfg"
        _index(
            project,
            mock_ingestor,
            {
                "src/lib.rs": "pub mod util;\npub mod gated;\n",
                "src/util.rs": _UTIL,
                "src/gated.rs": (
                    "use crate::util::{all, not};\n"
                    "\n"
                    '#[cfg(any(all(unix, not(test)), target_os = "wasi"))]\n'
                    "pub fn unix_only() -> u8 { 1 }\n"
                ),
            },
        )
        calls = _calls(mock_ingestor)
        assert not _callers_of(mock_ingestor, ".util.all"), sorted(calls)
        assert not _callers_of(mock_ingestor, ".util.not"), sorted(calls)

    def test_function_named_only_by_attributes_is_reported_dead(
        self, tmp_path: Path
    ) -> None:
        # The attribute "callers" kept a never-called private fn alive.
        dead = cgr_dead_code(
            _dead_code_repo(tmp_path), "proj", default_dead_code_config(True, False)
        )
        assert "proj.src.frame.skip" in dead, sorted(dead)


class TestNeighbouringBehaviourIsUnchanged:
    def test_same_named_real_call_in_the_body_still_resolves(
        self, temp_repo: Path, mock_ingestor: MagicMock
    ) -> None:
        # `skip` appears both in the attribute and as a real, imported call
        # in the body: only the body call is an edge, from the method.
        project = temp_repo / "rsattr_real_call"
        _index(
            project,
            mock_ingestor,
            {
                "src/lib.rs": "pub mod app;\npub mod util;\n",
                "src/util.rs": _UTIL,
                "src/app.rs": (
                    "use crate::util::skip;\n"
                    "use tracing::instrument;\n"
                    "\n"
                    "pub struct App { n: usize }\n"
                    "\n"
                    "impl App {\n"
                    "    #[instrument(skip(self))]\n"
                    "    pub fn step(&self) -> usize { skip(self.n) }\n"
                    "}\n"
                ),
            },
        )
        edges = {
            (label, caller)
            for label, caller, callee in _calls(mock_ingestor)
            if callee.endswith(".util.skip")
        }
        assert len(edges) == 1, sorted(edges)
        ((label, caller),) = edges
        assert label == cs.NodeLabel.METHOD
        assert caller.endswith(".app.App.step")

    def test_calls_inside_macro_bodies_are_still_captured(
        self, temp_repo: Path, mock_ingestor: MagicMock
    ) -> None:
        # The macro-internal pattern exists for these: a call at the top of a
        # macro's token_tree and one nested a group deeper.
        project = temp_repo / "rsattr_macro_body"
        _index(
            project,
            mock_ingestor,
            {
                "src/lib.rs": (
                    "pub fn describe(x: i32) -> i32 { x }\n"
                    "pub fn inner(x: i32) -> i32 { x }\n"
                    "pub fn outer(x: i32) -> i32 { x }\n"
                    "\n"
                    "pub fn caller() {\n"
                    '    println!("{}", describe(5));\n'
                    '    println!("{}", outer(inner(1)));\n'
                    "}\n"
                ),
            },
        )
        for name in ("describe", "inner", "outer"):
            callers = _callers_of(mock_ingestor, f".{name}")
            assert any(c.endswith(".caller") for c in callers), (
                name,
                sorted(_calls(mock_ingestor)),
            )

    def test_test_and_entry_attributes_still_root_dead_code(
        self, tmp_path: Path
    ) -> None:
        dead = cgr_dead_code(
            _dead_code_repo(tmp_path), "proj", default_dead_code_config(True, False)
        )
        for alive in (
            "proj.src.main.main",
            "proj.src.server.Handler.run",
            "proj.src.server.tests.plain",
            "proj.src.server.tests.scoped",
            "proj.src.server.tests.fixture",
        ):
            assert alive not in dead, (alive, sorted(dead))
