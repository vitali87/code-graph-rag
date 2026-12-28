"""Elixir definition macros declare name/arity pairs, including keyword forms."""

from pathlib import Path

from codebase_rag import constants as cs
from codebase_rag.tests.test_ast_grep_scoped_names import (
    CLASS,
    DEFINES,
    FUNCTION,
    _edges,
    _index,
    _nodes,
    _short,
)


def test_guarded_clauses_and_overloaded_arities(tmp_path: Path) -> None:
    graph, module = _index(
        tmp_path,
        "shapes.ex",
        """defmodule Shapes do
  def valid_types, do: [:circle, :square]
  def area({:circle, r}) when is_number(r), do: 3.14 * r * r
  def area({:square, s}) when is_number(s), do: s * s
  defp check(shape, types) when is_list(types),
    do: elem(shape, 0) in types
  def scale(shape), do: scale(shape, 2)
  def scale(shape, k), do: {shape, k}
end
defmodule More do
  def scale(x), do: x
end
""",
    )
    assert [
        (
            _short(d[cs.KEY_QUALIFIED_NAME], module),
            d[cs.KEY_NAME],
            d[cs.KEY_START_LINE],
            d[cs.KEY_END_LINE],
        )
        for c in graph.ensure_node_batch.call_args_list
        if c.args[0] == FUNCTION
        for d in (c.args[1],)
    ] == [
        ("Shapes.valid_types/0", "valid_types", 2, 2),
        ("Shapes.area/1", "area", 3, 4),
        ("Shapes.check/2", "check", 5, 6),
        ("Shapes.scale/1", "scale", 7, 7),
        ("Shapes.scale/2", "scale", 8, 8),
        ("More.scale/1", "scale", 11, 11),
    ]
    assert (CLASS, "Shapes", DEFINES, FUNCTION, "Shapes.area/1") in _edges(
        graph, module
    )


def test_macros_guards_and_delegates(tmp_path: Path) -> None:
    graph, module = _index(
        tmp_path,
        "util.exs",
        r"""defmodule Util do
  defguard is_even(x) when rem(x, 2) == 0
  defguardp ascii?(x) when is_integer(x)
  defdelegate size(list), to: Enum, as: :count
  defmacro init, do: :ok
  defmacrop wrap!(x, opts \\ []) when is_list(opts) do
    x
  end
  def add x, y, do: x + y
  def compute(x, # ignored
              {a, b}), do: x + a + b
  def unquote(name)(x), do: x
  Other.def ignored(x)
  "def fake(z), do: 2"
end
""",
    )
    assert _nodes(graph, module) == [
        (CLASS, "Util", 1),
        (FUNCTION, "Util.is_even/1", 2),
        (FUNCTION, "Util.ascii?/1", 3),
        (FUNCTION, "Util.size/1", 4),
        (FUNCTION, "Util.init/0", 5),
        (FUNCTION, "Util.wrap!/2", 6),
        (FUNCTION, "Util.add/2", 9),
        (FUNCTION, "Util.compute/2", 10),
    ]


def test_operator_heads_use_the_operator_as_name(tmp_path: Path) -> None:
    graph, module = _index(
        tmp_path,
        "ops.ex",
        """defmodule Ops do
  def left == right, do: compare(left, right)
  def left != right, do: not compare(left, right)
  def not value, do: invert(value)
end
""",
    )
    assert _nodes(graph, module) == [
        (CLASS, "Ops", 1),
        (FUNCTION, "Ops.==/2", 2),
        (FUNCTION, "Ops.!=/2", 3),
        (FUNCTION, "Ops.not/1", 4),
    ]
