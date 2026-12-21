"""Scala inherited calls and Rust trait defaults complete the cases in #3169."""

from pathlib import Path

from codebase_rag.tests.test_inherited_bare_calls import _callees, _calls


def test_scala_unqualified_inherited_calls_respect_local_bindings(
    tmp_path: Path,
) -> None:
    edges = _calls(
        tmp_path,
        {
            "Shapes.scala": """package s
class Archive { def label(): String = "archive" }
class Base { def label(): String = "base" }
class Circle extends Base {
  def implicitCall(): String = label()
  def thisCall(): String = this.label()
  def hidden(label: () => String): String = label()
  def explicit(label: () => String): String = this.label()
  def nested(): String = { def label(): String = "inner"; label() }
}
trait Named extends Base { override def label(): String = "trait" }
class NamedCircle extends Base with Named {
  def mixed(): String = label()
  def selected(): String = this.label()
}
"""
        },
        "scala",
    )
    for caller in ("implicitCall", "thisCall", "explicit"):
        assert _callees(edges, f"Shapes.Circle.{caller}") == {
            "Shapes.Base.label": "exact"
        }
    assert not _callees(edges, "Shapes.Circle.hidden")
    assert _callees(edges, "Shapes.Circle.nested") == {"Shapes.Circle.label": "exact"}
    for caller in ("mixed", "selected"):
        assert _callees(edges, f"Shapes.NamedCircle.{caller}") == {
            "Shapes.Named.label": "exact"
        }


def test_trait_default_for_self_and_a_typed_receiver(tmp_path: Path) -> None:
    edges = _calls(
        tmp_path,
        {
            "Cargo.toml": '[package]\nname = "shapes"\nversion = "0.1.0"\nedition = "2021"\n',
            "src/lib.rs": """pub trait Labelled { fn label(&self) -> u32 { 1 } }
pub struct Archive;
impl Archive { pub fn label(&self) -> u32 { 0 } }
pub struct Circle;
impl Labelled for Circle {}
impl Circle { pub fn self_call(&self) -> u32 { self.label() } }
pub fn param_call(c: &Circle) -> u32 { c.label() }
pub struct Square;
impl Labelled for Square { fn label(&self) -> u32 { 2 } }
pub fn override_call(s: &Square) -> u32 { s.label() }
pub struct Line;
impl Labelled for Line {}
impl Line { pub fn label(&self) -> u32 { 3 } }
pub fn inherent_call(l: &Line) -> u32 { l.label() }
""",
        },
        "rust",
    )
    for caller in ("Circle.self_call", "param_call"):
        assert _callees(edges, f"src.lib.{caller}") == {
            "src.lib.Labelled.label": "exact"
        }
    assert _callees(edges, "src.lib.override_call") == {"src.lib.Square.label": "exact"}
    assert _callees(edges, "src.lib.inherent_call") == {"src.lib.Line.label": "exact"}
