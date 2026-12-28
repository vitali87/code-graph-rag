"""Operators reach the method their operands select, never a namesake (#3062)."""

from pathlib import Path
from unittest.mock import MagicMock

from codebase_rag import constants as cs
from codebase_rag.tests.conftest import create_and_run_updater, get_relationships
from codebase_rag.tests.test_incremental_duplicate_variants import (
    _calls as _indexed_calls,
)
from codebase_rag.tests.test_incremental_duplicate_variants import (
    _index,
    _touch_after_cache,
    _write,
)
from evals.cgr_graph import _StatefulIngestor

CPP = """struct Vec {
  double x;
  double at(int i) const { return x * i; }
  Vec operator+(const Vec& o) const { return Vec{x + o.x}; }
  double operator[](int i) const { return at(i); }
  double operator()() const { return x; }
};
double use_cpp(const Vec& a, const Vec& b) {
  Vec c = a + b;
  return c[2] + c();
}

double builtin(Vec *p, const Vec (&arr)[3], int x, int y) {
  return p[0].x + arr[2].x + (x + y);
}
"""

RS = """use std::ops::{Add, Index};

pub struct Vec2 {
    pub x: f64,
}

impl Add for Vec2 {
    type Output = Vec2;
    fn add(self, o: Vec2) -> Vec2 {
        Vec2 { x: self.x + o.x }
    }
}

impl Index<usize> for Vec2 {
    type Output = f64;
    fn index(&self, _i: usize) -> &f64 {
        &self.x
    }
}

pub fn use_rs(a: Vec2, b: Vec2) -> f64 {
    let c: Vec2 = a + b;
    c[0]
}

impl std::ops::AddAssign for Vec2 {
    fn add_assign(&mut self, other: Vec2) { self.x += other.x; }
}
impl std::ops::IndexMut<usize> for Vec2 {
    fn index_mut(&mut self, _i: usize) -> &mut f64 { &mut self.x }
}
pub fn update(mut v: Vec2, delta: Vec2) {
    v += delta;
    v[0] = 4.0;
}
pub struct Plain;
impl Plain {
    pub fn add(&self, _: Plain) {}
    pub fn index(&self, _: usize) {}
}
pub fn builtin(mut i: usize, a: &[usize]) -> usize {
    i += a[0];
    i + a[1]
}
"""

SCALA = """package demo

class Vec(val x: Double) {
  private def at(i: Int): Double = x * i
  def +(o: Vec): Vec = new Vec(x + o.x)
  def apply(i: Int): Double = at(i)
}

object UseVec {
  def useScala(a: Vec, b: Vec): Double = {
    val c = a + b
    c(2)
  }
}

class Alt {
  def +(o: Alt): Alt = this
  def apply(i: Int): Int = i
  def use(a: Alt, b: Alt): Int = { val c: Alt = a + b; c(1) }
  def builtin(i: Int, j: Int): Int = i + j
  def box[A](x: A): Vec = new Vec(1.0)
  def mix(v: Vec): Vec = box[Int](1) + v
}
"""

CS = """namespace Shop;
public readonly struct Vec {
    public double X {get;}
    public Vec(double x){X=x;}
    public static Vec operator +(Vec a, Vec b) => new Vec(a.X+b.X);
    public static Vec operator +(int i, Vec v) => new Vec(i+v.X);
    public static Vec operator -(Vec v) => new Vec(-v.X);
    public double this[string key] => X;
    public static double Other(Vec x) { Vec y=2+x; Vec z=-x; return z["k"]; }
    public static int Builtin(int[] a, int i) => a[i]+i;
    public double this[int i] => X*i;
    public static double Use(Vec a, Vec b){
        Vec c=a+b;
        return c[2];
    }
}
"""


def _calls(
    root: Path, store: MagicMock, file: str, source: str, language: cs.SupportedLanguage
) -> set[tuple[str, str, str]]:
    root.mkdir()
    (root / file).write_text(source, encoding="utf-8")
    create_and_run_updater(root, store, skip_if_missing=language)
    return {
        (edge.args[0][2], edge.args[2][2], edge.kwargs["properties"][cs.KEY_RESOLUTION])
        for edge in get_relationships(store, cs.RelationshipType.CALLS)
    }


def test_cpp_subscript_and_functor_use_values_not_arrays_or_pointers(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    calls = _calls(
        tmp_path / "p", mock_ingestor, "vec.cpp", CPP, cs.SupportedLanguage.CPP
    )
    assert calls == {
        ("p.vec.use_cpp", "p.vec.Vec.operator_plus", "exact"),
        ("p.vec.use_cpp", "p.vec.Vec.operator_subscript", "exact"),
        ("p.vec.use_cpp", "p.vec.Vec.operator_call", "exact"),
        ("p.vec.Vec.operator_subscript", "p.vec.Vec.at", "exact"),
    }


def test_rust_binary_assignment_and_index_select_trait_methods(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    calls = _calls(
        tmp_path / "p", mock_ingestor, "lib.rs", RS, cs.SupportedLanguage.RUST
    )
    assert calls == {
        ("p.lib.use_rs", "p.lib.Vec2.add", "exact"),
        ("p.lib.use_rs", "p.lib.Vec2.index", "exact"),
        ("p.lib.update", "p.lib.Vec2.add_assign", "exact"),
        ("p.lib.update", "p.lib.Vec2.index_mut", "exact"),
    }


def test_csharp_overloads_on_either_operand_and_indexers(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    calls = _calls(
        tmp_path / "p", mock_ingestor, "Vec.cs", CS, cs.SupportedLanguage.CSHARP
    )
    owner = "p.Vec.Shop.Vec"
    assert {row for row in calls if not row[1].endswith(".Vec(double)")} == {
        (f"{owner}.Use(Vec, Vec)", f"{owner}.operator_+(Vec, Vec)", "exact"),
        (f"{owner}.Use(Vec, Vec)", f"{owner}.this[](int)", "exact"),
        (f"{owner}.Other(Vec)", f"{owner}.operator_+(int, Vec)", "exact"),
        (f"{owner}.Other(Vec)", f"{owner}.operator_-(Vec)", "exact"),
        (f"{owner}.Other(Vec)", f"{owner}.this[](string)", "exact"),
    }


def test_scala_infix_and_apply_use_the_receiver_without_a_self_call(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    calls = _calls(
        tmp_path / "p", mock_ingestor, "Vec.scala", SCALA, cs.SupportedLanguage.SCALA
    )
    assert calls == {
        ("p.Vec.UseVec.useScala", "p.Vec.Vec.+", "exact"),
        ("p.Vec.UseVec.useScala", "p.Vec.Vec.apply", "exact"),
        ("p.Vec.Vec.apply", "p.Vec.Vec.at", "exact"),
        ("p.Vec.Alt.use", "p.Vec.Alt.+", "exact"),
        ("p.Vec.Alt.use", "p.Vec.Alt.apply", "exact"),
        ("p.Vec.Alt.mix", "p.Vec.Alt.box", "exact"),
        ("p.Vec.Alt.mix", "p.Vec.Vec.+", "exact"),
    }


def test_rust_operators_require_the_standard_trait_on_the_exact_receiver(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    root = tmp_path / "p"
    root.mkdir()
    (root / "model.rs").write_text("pub struct V; pub struct Other;", encoding="utf-8")
    (root / "ops.rs").write_text(
        """use crate::model::V;
use std::ops::Add as Plus;
impl Plus for V {
    type Output = V;
    fn add(self, _rhs: V) -> V { self }
}
""",
        encoding="utf-8",
    )
    (root / "lib.rs").write_text(
        """mod model;
mod ops;
use crate::model::{V, Other};
pub fn plus(a: V, b: V) -> V { a + b }
trait Add { fn add(self, rhs: Self) -> Self; }
impl Add for Other { fn add(self, _rhs: Other) -> Other { self } }
impl Other { fn index(&self, _: usize) -> f64 { 0.0 } }
// Incomplete source. Neither a local Add nor an inherent index implements an operator.
fn editing(a: Other, b: Other) { let _ = a + b; let _ = a[0]; }
""",
        encoding="utf-8",
    )
    create_and_run_updater(
        root, mock_ingestor, skip_if_missing=cs.SupportedLanguage.RUST
    )
    assert {
        (edge.args[0][2], edge.args[2][2])
        for edge in get_relationships(mock_ingestor, cs.RelationshipType.CALLS)
    } == {("p.lib.plus", "p.ops.V.add")}


TOTAL = """use std::ops::AddAssign;
pub struct Total(pub u32);
impl AddAssign for Total {
    fn add_assign(&mut self, rhs: Total) { *self += &rhs; }
}
impl<'a> AddAssign<&'a Total> for Total {
    fn add_assign(&mut self, rhs: &'a Total) { self.0 += rhs.0; }
}
"""
TOTAL_UPDATE = "pub fn update(total: &mut Total, rhs: Total) { *total += &rhs; }\n"


def test_rust_delegating_to_a_borrowed_rhs_selects_only_that_impl(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    source = TOTAL + TOTAL_UPDATE
    calls = _calls(
        tmp_path / "p", mock_ingestor, "lib.rs", source, cs.SupportedLanguage.RUST
    )
    assert calls == {
        ("p.lib.Total.add_assign", "p.lib.Total.add_assign@7", "exact"),
        ("p.lib.update", "p.lib.Total.add_assign@7", "exact"),
    }


def test_unchanged_rust_operators_survive_reindexing_the_caller(tmp_path: Path) -> None:
    root = tmp_path / "proj"
    caller = "src/lib.rs"
    _write(
        root,
        {
            caller: "mod model; use model::Total;\n" + TOTAL_UPDATE,
            "src/model.rs": TOTAL,
        },
    )
    store = _StatefulIngestor()
    _index(store, root, force=True)
    initial = _indexed_calls(store)
    assert (
        "proj.src.lib.update",
        "proj.src.model.Total.add_assign@7",
        "exact",
    ) in initial
    _touch_after_cache(root / caller, root, "//")
    _index(store, root, force=False)
    assert _indexed_calls(store) == initial


def test_rust_compound_assignment_reads_what_the_right_operand_borrows(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    calls = _calls(
        tmp_path / "p",
        mock_ingestor,
        "lib.rs",
        TOTAL.replace("*self += &rhs;", "")
        + """fn owned(total: &mut Total, rhs: Total) { *total += rhs; }
fn borrowed(total: &mut Total, rhs: &Total) { *total += rhs; }
fn built(total: &mut Total) { let x = Total(1); let y = x; *total += y; }
fn lent(total: &mut Total, rhs: Total) { let x = &rhs; *total += x; }
fn generic<T>(total: &mut Total, rhs: T) { *total += rhs; }
fn made(total: &mut Total) { let x = make(); *total += x; }
""",
        cs.SupportedLanguage.RUST,
    )
    owned, borrowed = "p.lib.Total.add_assign", "p.lib.Total.add_assign@7"
    assert calls == {
        ("p.lib.owned", owned, "exact"),
        ("p.lib.built", owned, "exact"),
        ("p.lib.borrowed", borrowed, "exact"),
        ("p.lib.lent", borrowed, "exact"),
    }


def test_rust_mutably_borrowed_index_calls_index_mut(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    calls = _calls(
        tmp_path / "p",
        mock_ingestor,
        "lib.rs",
        """use std::ops::{Index, IndexMut};
pub struct Cell { pub total: u32 }
pub struct Row(Cell);
impl Index<usize> for Row { type Output = Cell; fn index(&self, _: usize) -> &Cell { &self.0 } }
impl IndexMut<usize> for Row { fn index_mut(&mut self, _: usize) -> &mut Cell { &mut self.0 } }
fn lend(mut row: Row) { let _ = &mut row[0]; }
fn field(mut row: Row) { row[0].total = 1; }
fn inner(mut row: Row) { let _ = &mut (row[0]).total; }
fn read(row: Row) -> u32 { let _ = &row[0]; row[0].total }
""",
        cs.SupportedLanguage.RUST,
    )
    assert calls == {
        ("p.lib.lend", "p.lib.Row.index_mut", "exact"),
        ("p.lib.field", "p.lib.Row.index_mut", "exact"),
        ("p.lib.inner", "p.lib.Row.index_mut", "exact"),
        ("p.lib.read", "p.lib.Row.index", "exact"),
    }
