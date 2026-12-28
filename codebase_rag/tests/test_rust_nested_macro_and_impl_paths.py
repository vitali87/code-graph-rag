"""Macros nested in macro arguments, and impls on a generic type's full path."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag.tests.conftest import (
    get_node_names,
    get_relationships,
    run_updater,
)

_MANIFEST = '[package]\nname="engine"\nversion="0.1.0"\nedition="2021"\n'


def _graph(root: Path, source: str) -> MagicMock:
    (root / "src").mkdir(parents=True)
    (root / "Cargo.toml").write_text(_MANIFEST)
    (root / "src/lib.rs").write_text(source)
    graph = MagicMock()
    run_updater(root, graph, skip_if_missing="rust")
    return graph


def _callees(graph: MagicMock, caller: str) -> set[str]:
    return {
        c.args[2][2]
        for c in get_relationships(graph, "CALLS")
        if c.args[0][2] == caller
    }


def test_a_macro_nested_in_a_macro_is_not_a_function_call(tmp_path: Path) -> None:
    graph = _graph(
        tmp_path / "proj",
        """pub struct Filters;
impl Filters { pub fn matches(&self) -> bool { true } }
pub fn env() -> bool { true }
pub fn real() -> bool { true }
pub fn run(x: Option<u8>) {
    assert!(matches!(x, Some(_)));
    assert!(matches /* note */ !(x, Some(_)) && real());
    println!("{}", env!("HOME"));
}
""",
    )
    assert _callees(graph, "proj.src.lib.run") == {"proj.src.lib.real"}


def test_a_macro_token_before_other_parentheses_is_not_a_call(tmp_path: Path) -> None:
    graph = _graph(
        tmp_path / "proj",
        """pub mod decoy { pub fn start() {} pub fn row() {} pub fn d() {} }
pub struct Span { pub start: (u8, u8) }
pub fn real(_x: (u8, u8)) -> u8 { 1 }
pub fn run(row: (u8, u8), d: u8) {
    let _ = vec![Span { start: (0, 0) }];
    assert_eq!(row, (1, 2));
    assert_eq!(d - (1), real((0, 0)));
    assert_eq!(real /* note */ ((0, 0)), 1);
}
""",
    )
    assert _callees(graph, "proj.src.lib.run") == {"proj.src.lib.real"}


@pytest.mark.parametrize(
    ("target", "name"),
    [
        ("std::sync::mpsc::Sender<T>", "std.sync.mpsc.Sender"),
        ("&std::sync::mpsc::Sender<T>", "std.sync.mpsc.Sender"),
        ("Vec<std::sync::mpsc::Sender<T>>", "Vec"),
    ],
)
def test_impl_on_a_generic_type_path_keeps_its_methods(
    tmp_path: Path, target: str, name: str
) -> None:
    graph = _graph(
        tmp_path / "proj",
        f"""pub fn notify() {{}}
pub trait Post<T> {{ fn post(&self, value: T); }}
impl<T> Post<T> for {target} {{
    fn post(&self, _value: T) {{ notify(); }}
}}
""",
    )
    method = f"proj.src.lib.{name}.post"
    assert method in get_node_names(graph, "Method")
    assert _callees(graph, method) == {"proj.src.lib.notify"}


def test_impl_on_an_unnamed_type_adds_no_method(tmp_path: Path) -> None:
    graph = _graph(
        tmp_path / "proj",
        """pub trait Post { fn post(&self); }
impl Post for fn(u8) { fn post(&self) {} }
""",
    )
    assert get_node_names(graph, "Method") == {"proj.src.lib.Post.post"}
