"""Associated calls name a bound or a specific impl, never a nearby impl (#3107)."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.tests.conftest import (
    force_mtime_after_cache,
    get_relationships,
    run_updater,
)
from evals.cgr_graph import _StatefulIngestor

SHAPES = """pub trait Shape {
    fn unit() -> Self where Self: Sized;
    fn width() -> f64;
    fn area(&self) -> f64;
    fn doubled() -> f64 where Self: Sized { Self::width() * 2.0 }
}
pub struct Square(pub f64);
pub struct Circle(pub f64);
impl Shape for Square {
    fn unit() -> Self { Square(1.0) }
    fn width() -> f64 { 1.0 }
    fn area(&self) -> f64 { self.0 * self.0 }
}
impl Shape for Circle {
    fn unit() -> Self { Circle(1.0) }
    fn width() -> f64 { 2.0 }
    fn area(&self) -> f64 { 3.14 * self.0 * self.0 }
}
pub fn bound<T: Shape>() -> f64 { T::width() }
pub fn where_bound<T>() -> T where T: Shape { T::unit() }
pub fn qualified(s: &Square) -> f64 { <Square as Shape>::area(s) }
pub fn trait_path(s: &Square) -> f64 { Shape::area(s) }
pub fn concrete() -> f64 { Square::width() }
pub fn nested<T: Shape>() -> String { format!("{}", T::width()) }
"""

CRATE = {
    "Cargo.toml": """[package]
name="bound"
version="0.1.0"
edition="2021"
""",
    "src/lib.rs": """pub mod model;
pub mod other;
mod imp;
use model::{Thing, Key};
use model::Value as Stored;
use other::Other;
pub fn width<K: Key>() -> usize { K::fixed_width() }
pub fn create<V: Stored>() -> usize { V::fixed_width() }
pub fn stored() -> usize { <Thing as Stored>::fixed_width() }
pub fn other() -> usize { <Thing as Other>::fixed_width() }
pub fn defaulted() -> usize { <Thing as Stored>::missing() }
pub fn generic<T: Stored>() -> usize { <T as Stored>::fixed_width() }
pub fn path<T: crate::model::Value>() -> usize { T::fixed_width() }
pub fn qualified() -> usize { <model::Thing as model::Value>::fixed_width() }
pub fn unknown<T: Default>() -> T { T::default() }
pub struct Tree<T>(pub T);
impl<K: Key> Tree<K> { pub fn run() -> usize { K::fixed_width() } }
""",
    "src/model.rs": """pub struct Thing;
pub struct Backup;
pub trait Value {
    fn fixed_width() -> usize;
    fn missing() -> usize { 12 }
}
pub trait Key: Value {}
impl Value for Backup { fn fixed_width() -> usize { 2 } }
impl Key for Backup {}
impl Thing { pub fn missing() -> usize { 3 } }
impl Default for Thing { fn default() -> Self { Thing } }
""",
    "src/other.rs": """pub trait Other { fn fixed_width() -> usize; }""",
    "src/imp.rs": """use crate::model::Thing;
impl crate::other::Other for Thing { fn fixed_width() -> usize { 7 } }
impl crate::model::Value for Thing { fn fixed_width() -> usize { 5 } }
""",
}


def _write(repo: Path, files: dict[str, str]) -> None:
    for name, src in files.items():
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(src, encoding="utf-8")


def _calls(ingestor: MagicMock, source: str) -> set[tuple[str, str]]:
    return {
        (edge.args[2][2].split(".", 1)[1], edge.kwargs["properties"][cs.KEY_RESOLUTION])
        for edge in get_relationships(ingestor, cs.RelationshipType.CALLS)
        if edge.args[0][2].endswith(f".{source}")
    }


def test_parameter_qualified_and_ordinary_paths_in_the_same_file(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    _write(temp_repo, {"lib.rs": SHAPES})
    run_updater(temp_repo, mock_ingestor)
    for source, target in {
        "bound": "Shape.width",
        "nested": "Shape.width",
        "where_bound": "Shape.unit",
        "qualified": "Square.area",
        "trait_path": "Shape.area",
        "concrete": "Square.width",
        "Shape.doubled": "Shape.width",
    }.items():
        assert _calls(mock_ingestor, f"lib.{source}") == {(f"lib.{target}", "exact")}


def test_supertraits_generic_impls_disjoint_impls_and_defaults(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    _write(temp_repo, CRATE)
    run_updater(temp_repo, mock_ingestor)
    for source in ("width", "create", "generic", "path", "Tree.run"):
        assert _calls(mock_ingestor, f"src.lib.{source}") == {
            ("src.model.Value.fixed_width", "exact")
        }
    for source in ("stored", "qualified"):
        assert _calls(mock_ingestor, f"src.lib.{source}") == {
            ("src.imp.Thing.fixed_width@3", "exact")
        }
    assert _calls(mock_ingestor, "src.lib.other") == {
        ("src.imp.Thing.fixed_width", "exact")
    }
    assert _calls(mock_ingestor, "src.lib.defaulted") == {
        ("src.model.Value.missing", "exact")
    }
    assert not _calls(mock_ingestor, "src.lib.unknown")


def test_only_bound_declarations_can_answer_even_for_incomplete_code(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    _write(
        temp_repo,
        {
            "lib.rs": """trait A { fn run<T>(); }
trait B { fn run<T>(); }
struct Decoy;
impl Decoy { fn run<T>() {} }
fn ambiguous<T: A + B>() { T::run::<i32>(); }
fn another<T>() where T: B { T::run::<i32>(); }
fn missing<T: Send>() { T::run(); }
fn unbounded<T>() { T::run(); }
fn external() { <Decoy as std::fmt::Debug>::run(); }
"""
        },
    )
    run_updater(temp_repo, mock_ingestor)
    assert _calls(mock_ingestor, "lib.ambiguous") == {
        ("lib.A.run", "overload"),
        ("lib.B.run", "overload"),
    }
    assert _calls(mock_ingestor, "lib.another") == {("lib.B.run", "exact")}
    for caller in ("missing", "unbounded", "external"):
        assert not _calls(mock_ingestor, f"lib.{caller}")


@pytest.mark.parametrize("scoped", [False, True])
def test_cold_caller_edit_keeps_the_impl_trait_and_supertrait(
    tmp_path: Path, scoped: bool
) -> None:
    root = tmp_path / "bound"
    _write(root, CRATE)
    parsers, queries = load_parsers()
    store = _StatefulIngestor()
    caller = root / "src/lib.rs"

    def sync(force: bool) -> set[tuple[str, str]]:
        updater = GraphUpdater(
            ingestor=store, repo_path=root, parsers=parsers, queries=queries
        )
        if force:
            updater.run(force=True)
        elif scoped:
            updater.reingest([caller])
        else:
            force_mtime_after_cache(root, caller)
            updater.run()
        return {
            (str(src), str(dst))
            for _, src, kind, _, dst in store.edges
            if kind == cs.RelationshipType.CALLS
            and str(src).startswith("bound.src.lib.")
        }

    original = sync(True)
    caller.write_text(CRATE["src/lib.rs"] + "// caller changed\n", encoding="utf-8")
    assert ("bound.src.lib.stored", "bound.src.imp.Thing.fixed_width@3") in original
    assert ("bound.src.lib.width", "bound.src.model.Value.fixed_width") in original
    assert sync(False) == original == sync(True)


def test_fixed_arrays_and_tuples_keep_the_generic_caller(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    _write(
        temp_repo,
        {
            "lib.rs": """pub trait Value { fn width() -> usize; }
impl<const N: usize, T: Value> Value for [T; N] {
    fn width() -> usize { T::width() * N }
}
impl<T: Value> Value for (T,) {
    fn width() -> usize { T::width() }
}
impl Value for u8 { fn width() -> usize { 1 } }
pub fn primitive() -> usize { <u8 as Value>::width() }
pub struct One;
impl Default for One { fn default() -> Self { One } }
pub fn explicit() -> One { <One as Default>::default() }
macro_rules! width { () => { Self::width() }; }
"""
        },
    )
    run_updater(temp_repo, mock_ingestor)
    for owner in ("[T; N]", "(T,)"):
        assert _calls(mock_ingestor, f"lib.{owner}.width") == {
            ("lib.Value.width", "exact")
        }
    assert _calls(mock_ingestor, "lib.primitive") == {("lib.u8.width", "exact")}
    assert _calls(mock_ingestor, "lib.explicit") == {("lib.One.default", "exact")}
    assert not _calls(mock_ingestor, "lib.width")
