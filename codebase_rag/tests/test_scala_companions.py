"""Scala objects and classes share a source name but occupy separate scopes (#3330)."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

import codec.schema_pb2 as pb
from codebase_rag import constants as cs
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.services.protobuf_service import ProtobufFileIngestor
from codebase_rag.tests.test_rename_op import RecordedGraph, _index, _write

pytest.importorskip("tree_sitter_scala")


def _targets(graph: RecordedGraph, caller: str) -> set[tuple[str, str, str]]:
    prefix = f"{graph.project}."
    return {
        (rel, dst.removeprefix(prefix), props["resolution"])
        for src, rel, dst, props in graph.edges
        if src == prefix + caller and rel in {"CALLS", "INSTANTIATES"}
    }


@pytest.mark.parametrize("object_first", [False, True])
def test_a_companion_is_never_a_constructor_overload(
    tmp_path: Path, object_first: bool
) -> None:
    definitions = [
        "case class Circle(r: Double) { def area: Double = r * r }",
        "object Circle { def unit(): Circle = Circle(1.0) }",
    ]
    if object_first:
        definitions.reverse()
    _write(
        tmp_path,
        "Shapes.scala",
        "\n".join(
            [
                "package app",
                *definitions,
                "object Main { def run(): Double = Circle.unit().area + Circle(2.0).area }",
            ]
        ),
    )
    graph = _index(tmp_path, MagicMock())
    module = f"{graph.project}.Shapes."
    assert {
        qn.removeprefix(module)
        for qn, labels in graph.labels.items()
        if "Class" in labels
    } == {"Circle", "Circle$", "Main"}
    companion = graph.nodes[module + "Circle$"]
    assert companion[cs.KEY_NAME] == "Circle"
    assert companion[cs.KEY_KIND] == "object"
    assert _targets(graph, "Shapes.Circle$.unit") == {
        ("INSTANTIATES", "Shapes.Circle", "exact"),
    }
    assert _targets(graph, "Shapes.Main.run") == {
        ("INSTANTIATES", "Shapes.Circle", "exact"),
        ("CALLS", "Shapes.Circle$.unit", "exact"),
    }


def test_explicit_apply_and_trait_companions_across_files(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "Shapes.scala",
        """package app
class Box(val n: Int)
object Box { def apply(n: Int): Box = new Box(n) }
trait Key { def value: Int }
object Key {
  def value: Int = 1
  def read(): Int = value
}
""",
    )
    _write(
        tmp_path,
        "Use.scala",
        """package other
import app.{Box, Key}
object Use {
  def make(): Box = Box(1)
  def direct(): Box = new Box(2)
  def read(): Int = Key.read() + Key.value
  def instance(k: Key): Int = k.value
}
""",
    )
    graph = _index(tmp_path, MagicMock())
    ctor = ("INSTANTIATES", "Shapes.Box", "exact")
    assert _targets(graph, "Use.Use.make") == {
        ctor,
        ("CALLS", "Shapes.Box$.apply", "exact"),
    }
    assert _targets(graph, "Use.Use.direct") == {ctor}
    assert _targets(graph, "Shapes.Box$.apply") == {ctor}
    assert _targets(graph, "Use.Use.read") == {
        ("CALLS", "Shapes.Key$.read", "exact"),
        ("CALLS", "Shapes.Key$.value", "exact"),
    }
    assert _targets(graph, "Use.Use.instance") == {
        ("CALLS", "Shapes.Key.value", "exact")
    }


def test_companions_are_paired_in_their_own_lexical_scope(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "Nested.scala",
        """package app
object Nest {
  case class Item(n: Int)
  object Item {
    def first(): Item = Item(1)
    def last: Item = Item(2)
  }
  def build(): Item = Item.first()
  def other(): Item = Item.last
}
object Item { def first(): Int = 0 }
""",
    )
    graph = _index(tmp_path, MagicMock())
    assert f"{graph.project}.Nested.Item" in graph.nodes
    assert f"{graph.project}.Nested.Item$" not in graph.nodes
    assert _targets(graph, "Nested.Nest.build") == {
        ("CALLS", "Nested.Nest.Item$.first", "exact")
    }
    assert _targets(graph, "Nested.Nest.other") == {
        ("CALLS", "Nested.Nest.Item$.last", "exact")
    }


def test_singleton_kind_survives_protobuf_export(tmp_path: Path) -> None:
    project = tmp_path / "shapes"
    project.mkdir()
    _write(project, "Shapes.scala", "class Circle {}\nobject Circle {}\n")
    output = tmp_path / "out"
    output.mkdir()
    ingestor = ProtobufFileIngestor(str(output), split_index=False)
    parsers, queries = load_parsers()
    GraphUpdater(ingestor, project, parsers, queries).run()
    index = pb.GraphCodeIndex.FromString((output / "index.bin").read_bytes())
    assert {
        node.class_node.qualified_name: node.class_node.kind
        for node in index.nodes
        if node.HasField("class_node")
    } == {"shapes.Shapes.Circle": "", "shapes.Shapes.Circle$": "object"}


def test_companion_member_renamed_and_wildcard_imports(tmp_path: Path) -> None:
    # Greptile P1, PR #4075: member, renamed, and wildcard imports from a
    # companion object must resolve to `C$`, even when `class C` defines an
    # instance method of the same name.
    _write(
        tmp_path,
        "Items.scala",
        """package app
class C {
  def make(): Int = 0
}
object C {
  def make(): Int = 1
  def helper(): Int = 2
}
""",
    )
    _write(
        tmp_path,
        "Direct.scala",
        """package other
import app.C.make
object Direct {
  def run(): Int = make()
}
""",
    )
    _write(
        tmp_path,
        "Renamed.scala",
        """package other
import app.C.{make => factory}
object Renamed {
  def run(): Int = factory()
}
""",
    )
    _write(
        tmp_path,
        "Wildcard.scala",
        """package other
import app.C._
object Wildcard {
  def run(): Int = make() + helper()
}
""",
    )
    _write(
        tmp_path,
        "BlockImport.scala",
        """package other {
  import app.C.{make => factory}
  object BlockRenamed {
    def run(): Int = factory()
  }
}
package other2 {
  import app.C._
  object BlockWildcard {
    def run(): Int = make()
  }
}
""",
    )
    graph = _index(tmp_path, MagicMock())
    assert _targets(graph, "Direct.Direct.run") == {("CALLS", "Items.C$.make", "exact")}
    assert _targets(graph, "Renamed.Renamed.run") == {
        ("CALLS", "Items.C$.make", "exact")
    }
    assert _targets(graph, "Wildcard.Wildcard.run") == {
        ("CALLS", "Items.C$.make", "heuristic"),
        ("CALLS", "Items.C$.helper", "heuristic"),
    }
    assert _targets(graph, "BlockImport.BlockRenamed.run") == {
        ("CALLS", "Items.C$.make", "exact")
    }
    assert _targets(graph, "BlockImport.BlockWildcard.run") == {
        ("CALLS", "Items.C$.make", "exact")
    }


def test_nested_case_class_construction_through_companion(tmp_path: Path) -> None:
    # Codex P2, PR #4075: `Outer.Inner(1)` must preserve INSTANTIATES on nested
    # case classes defined inside a companion object (and invoke Inner$.apply
    # when Inner also defines its own companion factory), while still rejecting
    # instance methods on `class Outer`.
    _write(
        tmp_path,
        "NestCase.scala",
        """package app
object Outer {
  case class Inner(n: Int)
  class Box(n: Int)
  object Box {
    def apply(n: Int): Box = new Box(n)
  }
}
class Outer {
  def instanceOnly(): Int = 0
}
object Caller {
  def build(): Outer.Inner = Outer.Inner(1)
  def box(): Outer.Box = Outer.Box(2)
  def invalid(): Int = Outer.instanceOnly()
}
""",
    )
    graph = _index(tmp_path, MagicMock())
    assert _targets(graph, "NestCase.Caller.build") == {
        ("INSTANTIATES", "NestCase.Outer$.Inner", "exact")
    }
    assert _targets(graph, "NestCase.Caller.box") == {
        ("INSTANTIATES", "NestCase.Outer$.Box", "exact"),
        ("CALLS", "NestCase.Outer$.Box$.apply", "exact"),
    }
    assert not _targets(graph, "NestCase.Caller.invalid")
