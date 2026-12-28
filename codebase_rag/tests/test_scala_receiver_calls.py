"""Scala receiver calls must use the selected member and its owner (#3030)."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag.tests.test_bare_call_unrelated_method import _callees
from codebase_rag.tests.test_rename_op import _index, _write

pytest.importorskip("tree_sitter_scala")


def test_companion_selection_needs_arguments_to_construct(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "Nested.scala",
        """class Outer
object Outer {
  case class Box(n: Int)
  object Box { def apply(n: Int): Box = new Box(n) }
}
object App {
  def factory = Outer.Box
  def made = Outer.Box(1)
}
""",
    )
    graph = _index(tmp_path, MagicMock())
    assert _callees(graph, "Nested.App.made") == {"Nested.Outer$.Box$.apply": "exact"}
    assert not _callees(graph, "Nested.App.factory")
    assert {
        src
        for src, rel, dst, _ in graph.edges
        if rel == "INSTANTIATES"
        and dst == f"{graph.project}.Nested.Outer$.Box"
        and src.startswith(f"{graph.project}.Nested.App.")
    } == {f"{graph.project}.Nested.App.made"}


def test_constructor_parameters_objects_and_super(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "Stores.scala",
        """package shop
class Cache { def find(id: Int): String = "cached"; def save(v: String): Unit = () }
class Repo { def find(id: Int): String = "db"; def save(v: String): Unit = () }
object Audit { def log(msg: String): Unit = () }
object Metrics { def log(msg: String): Unit = () }
class Base { def render(): String = "base" }
class Child extends Base { override def render(): String = "<" + super.render() + ">" }
""",
    )
    _write(
        tmp_path,
        "Service.scala",
        """package shop
class Service(repo: Repo, cache: Cache) {
  def load(id: Int): String = {
    Metrics.log("load")
    val hit = cache.find(id)
    repo.save(hit)
    repo.find(id)
  }
}
""",
    )
    graph = _index(tmp_path, MagicMock())
    assert _callees(graph, "Service.Service.load") == {
        "Stores.Metrics.log": "exact",
        "Stores.Cache.find": "exact",
        "Stores.Repo.save": "exact",
        "Stores.Repo.find": "exact",
    }
    assert _callees(graph, "Stores.Child.render") == {"Stores.Base.render": "exact"}


def test_local_shadowing_and_explicit_this_select_distinct_fields(
    tmp_path: Path,
) -> None:
    _write(
        tmp_path,
        "App.scala",
        """class First { def get(): Int = 1 }
class Second { def get(): Int = 2 }
class App(val repo: First) {
  val store: Second = new Second()
  def local(repo: Second): Int = repo.get()
  def field(repo: Second): Int = this.repo.get()
  def member(): Int = store.get()
  def scoped(): Int = { val store = new First(); store.get() }
  def inline(): Int = new Second().get()
}
""",
    )
    graph = _index(tmp_path, MagicMock())
    for method in ("local", "member", "inline"):
        assert _callees(graph, f"App.App.{method}") == {"App.Second.get": "exact"}
    for method in ("field", "scoped"):
        assert _callees(graph, f"App.App.{method}") == {"App.First.get": "exact"}


def test_unknown_or_synthesized_member_never_steals_a_call(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "App.scala",
        """case class Config(name: String)
class Other {
  def copy(name: String): Config = Config(name)
  def trim(): String = "trim"
}
object App {
  def change(c: Config): Config = c.copy(name = "new")
  def clean(s: String): String = s.trim()
  def unknown[T](x: T): String = x.toString.trim()
}
""",
    )
    graph = _index(tmp_path, MagicMock())
    for method in ("change", "clean", "unknown"):
        assert not _callees(graph, f"App.App.{method}")


def test_super_qualifier_and_generic_method_keep_the_owner(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "Base.scala",
        """trait Left { def read(): Int = 1 }
trait Right { def read(): Int = 2 }
class Child extends Left with Right {
  override def read(): Int = super[Right].read()
}
object A { def log[T](v: T): T = v }
object B { def log[T](v: T): T = v }
object Use { def run(): Int = B.log[Int](1) }
""",
    )
    graph = _index(tmp_path, MagicMock())
    assert _callees(graph, "Base.Child.read") == {"Base.Right.read": "exact"}
    assert _callees(graph, "Base.Use.run") == {"Base.B.log": "exact"}


def _traits_graph(tmp_path: Path, source: str):
    _write(tmp_path, "Traits.scala", source)
    return _index(tmp_path, MagicMock())


def test_a_shared_ancestor_comes_after_both_parents(tmp_path: Path) -> None:
    # `Right` adds nothing to `Root.f`, so what `Left` overrides it with stays.
    graph = _traits_graph(
        tmp_path,
        """trait Root { def f(): Int = 0 }
trait Left extends Root { override def f(): Int = 1 }
trait Right extends Root
class Child extends Left with Right {
  def own(): Int = this.f()
  def bare(): Int = f()
  def above(): Int = super.f()
  def named(): Int = super[Right].f()
}
""",
    )
    for caller, callee in {
        "own": "Left.f",
        "bare": "Left.f",
        "above": "Left.f",
        "named": "Root.f",
    }.items():
        assert _callees(graph, f"Traits.Child.{caller}") == {
            f"Traits.{callee}": "exact"
        }, caller


def test_overloads_of_every_parent_are_weighed(tmp_path: Path) -> None:
    graph = _traits_graph(
        tmp_path,
        """trait Left { def f(): Int = 1 }
trait Right { def f(x: Int): Int = x }
class Child extends Left with Right {
  def own(): Int = this.f()
  def bare(): Int = f()
  def above(): Int = super.f()
  def one(): Int = f(2)
}
class Adds extends Left {
  def f(x: Int): Int = x
  def none(): Int = f()
  def one(): Int = f(1)
}
""",
    )
    for caller, callee in {
        "Child.own": "Left.f",
        "Child.bare": "Left.f",
        "Child.above": "Left.f",
        "Child.one": "Right.f",
        "Adds.none": "Left.f",
        "Adds.one": "Adds.f",
    }.items():
        assert _callees(graph, f"Traits.{caller}") == {f"Traits.{callee}": "exact"}, (
            caller
        )


def test_an_override_takes_the_defaults_it_inherits(tmp_path: Path) -> None:
    graph = _traits_graph(
        tmp_path,
        """trait Base { def g(x: Int = 1): Int = x }
class Child extends Base {
  override def g(x: Int): Int = x + 1
  def run(): Int = g()
}
""",
    )
    assert _callees(graph, "Traits.Child.run") == {"Traits.Child.g": "exact"}


def test_what_an_enclosing_def_binds_hides_a_field(tmp_path: Path) -> None:
    graph = _traits_graph(
        tmp_path,
        """class First { def get(): Int = 1 }
class Second { def get(): Int = 2 }
class App(val repo: First) {
  def parameter(repo: Second) = { def inParameter() = repo.get(); inParameter() }
  def value() = { val repo = new Second(); def inValue() = repo.get(); inValue() }
  def lambda() = List(new Second()).map { (repo: Second) =>
    def inLambda() = repo.get()
    inLambda()
  }
  def pattern(x: Any) = x match {
    case repo: Second =>
      def inPattern() = repo.get()
      inPattern()
  }
  def field() = { def inField() = repo.get(); inField() }
}
""",
    )
    for caller, callee in {
        "inParameter": "Second.get",
        "inValue": "Second.get",
        "inLambda": "Second.get",
        "inPattern": "Second.get",
        "inField": "First.get",
    }.items():
        assert _callees(graph, f"Traits.App.{caller}") == {
            f"Traits.{callee}": "exact"
        }, caller
