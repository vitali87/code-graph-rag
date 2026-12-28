"""Multi-clause definitions and their per-type owners, issue #2668."""

from pathlib import Path

from codebase_rag import constants as cs
from codebase_rag.tests.test_ast_grep_scoped_names import (
    CLASS,
    FUNCTION,
    METHOD,
    _index,
    _short,
)

HASKELL = """module Shapes where
data Circle = Circle Double
data Square = Square Double
class Shape a where
  area :: a -> Double
  name, label :: a -> String
instance Shape Circle where
  area (Circle r) = pi * r * r
instance Shape Square where
  area (Square x) = x * x
instance Show Circle where
  show _ = "Circle"
instance Show Square where
  show _ = "Square"
"""

ELIXIR = """defprotocol Shape do
  def area(x)
end
defimpl Shape, for: Circle do
  def area(nil), do: 0
  def area(x), do: x.r * x.r
end
defimpl Shape, for: Square do
  def area(x), do: x.s * x.s
end
"""


def _definitions(
    tmp_path: Path, path: str, src: str
) -> tuple[dict[str, tuple[str, int, int]], set[tuple[str, str]]]:
    g, module = _index(tmp_path, path, src)
    definitions = {}
    for c in g.ensure_node_batch.call_args_list:
        d = c.args[1]
        if c.args[0] == cs.NodeLabel.MODULE:
            continue
        name = _short(d[cs.KEY_QUALIFIED_NAME], module)
        assert name
        assert name not in definitions
        definitions[name] = str(c.args[0]), d[cs.KEY_START_LINE], d[cs.KEY_END_LINE]
    links = {
        (a, b)
        for c in g.ensure_relationship_batch.call_args_list
        if c.args[1] == cs.RelationshipType.IMPLEMENTS
        and (a := _short(c.args[0][2], module))
        and (b := _short(c.args[2][2], module))
    }
    return definitions, links


def test_adjacent_haskell_signature_and_equations(tmp_path: Path) -> None:
    definitions, _ = _definitions(
        tmp_path,
        "Fact.hs",
        """module Fact where

fact :: Integer -> Integer
fact 0 = 1
fact n = n * fact (n - 1)

describe :: Int -> String
describe 0 = "zero"
describe 1 = "one"
describe _ = "many"
absent :: Int
other = 42
""",
    )
    assert definitions == {
        "fact": (FUNCTION, 3, 5),
        "describe": (FUNCTION, 7, 10),
        "other": (FUNCTION, 12, 12),
    }


def test_haskell_instances_and_class_signatures(tmp_path: Path) -> None:
    definitions, links = _definitions(tmp_path, "Shapes.hs", HASKELL)
    assert definitions["Shape.area"] == (METHOD, 5, 5)
    assert definitions["Shape.name"] == definitions["Shape.label"] == (METHOD, 6, 6)
    assert definitions["Shape[Circle].area"] == (METHOD, 8, 8)
    assert definitions["Shape[Square].area"] == (METHOD, 10, 10)
    assert definitions["Show[Circle].show"] == (METHOD, 12, 12)
    assert definitions["Show[Square].show"] == (METHOD, 14, 14)
    assert links == {("Circle", "Shape"), ("Square", "Shape")}


def test_elixir_protocol_implementations(tmp_path: Path) -> None:
    definitions, links = _definitions(tmp_path, "shapes.ex", ELIXIR)
    assert definitions["Shape.Circle"] == (CLASS, 4, 7)
    assert definitions["Shape.Circle.area/1"] == (FUNCTION, 5, 6)
    assert definitions["Shape.Square.area/1"] == (FUNCTION, 9, 9)
    assert links == {("Shape.Circle", "Shape"), ("Shape.Square", "Shape")}


def test_three_elixir_clauses_span_the_first_through_the_last(tmp_path: Path) -> None:
    definitions, _ = _definitions(
        tmp_path,
        "fmt.ex",
        """defmodule Fmt do
  def label(nil), do: "none"
  def label(x) when is_binary(x), do: x
  def label(x), do: inspect(x)
end
""",
    )
    assert definitions["Fmt.label/1"] == (FUNCTION, 2, 4)


def test_detached_defaults_and_local_signatures(tmp_path: Path) -> None:
    definitions, links = _definitions(
        tmp_path,
        "Lib.hs",
        """module Lib where
class Render a where
  display :: a -> String
  count :: a -> Int
  display _ = "ok"
outer xs = go xs where
  go :: [a] -> Int
  go [] = 0
  go (_:rest) = 1 + go rest
""",
    )
    assert definitions["Render.count"] == (METHOD, 4, 4)
    assert definitions["Render.display"] == (METHOD, 5, 5)
    assert definitions["outer.go"] == (FUNCTION, 7, 9)
    assert len(definitions) == 5
    assert not links


def test_a_function_between_two_clauses_is_not_nested_in_them(tmp_path: Path) -> None:
    definitions, _ = _definitions(
        tmp_path,
        "m.ex",
        """defmodule M do
  def f(0), do: 0
  def g(x), do: x
  def f(x), do: x
  def h(x), do: x
end
""",
    )
    assert definitions == {
        "M": (CLASS, 1, 6),
        "M.f/1": (FUNCTION, 2, 4),
        "M.g/1": (FUNCTION, 3, 3),
        "M.h/1": (FUNCTION, 5, 5),
    }


def test_every_clause_owns_its_local_bindings(tmp_path: Path) -> None:
    definitions, _ = _definitions(
        tmp_path,
        "M.hs",
        """module M where
f 0 = a where
  a = 1
f n = go n where
  go 0 = 0
  go m = h m where
    h x = x
g = 1
""",
    )
    assert definitions == {
        "f": (FUNCTION, 2, 7),
        "f.a": (FUNCTION, 3, 3),
        "f.go": (FUNCTION, 5, 7),
        "f.go.h": (FUNCTION, 7, 7),
        "g": (FUNCTION, 8, 8),
    }


def test_a_nested_protocol_is_implemented_where_it_is_declared(tmp_path: Path) -> None:
    protocol = "defprotocol Shape do\n  def area(s)\nend\n"
    implementation = "defimpl Shape, for: Circle do\n  def area(s), do: s.r\nend\n"
    _, links = _definitions(
        tmp_path,
        "o.ex",
        f"defmodule Outer do\n{protocol}{implementation}end\n"
        f"defmodule Alone do\n{implementation}end\n"
        f"{protocol}{implementation}"
        "defimpl Outer.Shape, for: Square do\n  def area(s), do: 1\nend\n",
    )
    assert links == {
        ("Outer.Shape.Circle", "Outer.Shape"),
        ("Alone.Shape.Circle", "Shape"),
        ("Shape.Circle", "Shape"),
        ("Outer.Shape.Square", "Outer.Shape"),
    }
