"""Ruby method ownership and singleton scopes (#3155)."""

from pathlib import Path

from codebase_rag.tests.test_ast_grep_scoped_names import (
    CLASS,
    DEFINES_METHOD,
    METHOD,
    _edges,
    _index,
    _nodes,
)


def test_methods_belong_to_their_enclosing_type(tmp_path: Path) -> None:
    graph, module = _index(
        tmp_path,
        "shapes.rb",
        """module Shapes
  class Circle
    def initialize(r) = @r = r
    def area = 3.14 * @r * @r
  end

  class Square
    def initialize(s) = @s = s
    def area = @s * @s
  end
end
""",
    )
    assert _nodes(graph, module) == [
        (CLASS, "Shapes", 1),
        (CLASS, "Shapes.Circle", 2),
        (METHOD, "Shapes.Circle.initialize", 3),
        (METHOD, "Shapes.Circle.area", 4),
        (CLASS, "Shapes.Square", 7),
        (METHOD, "Shapes.Square.initialize", 8),
        (METHOD, "Shapes.Square.area", 9),
    ]
    for owner in ("Shapes.Circle", "Shapes.Square"):
        for method in ("initialize", "area"):
            assert (
                CLASS,
                owner,
                DEFINES_METHOD,
                METHOD,
                f"{owner}.{method}",
            ) in _edges(graph, module)


def test_singletons_and_qualified_constants(tmp_path: Path) -> None:
    graph, module = _index(
        tmp_path,
        "helpers.rb",
        """module ::Outer
  class Nested::Worker < Base
    def self.build = new
    def build = self
    class << self
      def create = new
    end
    def create = self
  end
  module ::Root
    def run; end
  end
end
def Root.open; end
""",
    )
    assert _nodes(graph, module) == [
        (CLASS, "Outer", 1),
        (CLASS, "Outer.Nested.Worker", 2),
        (METHOD, "Outer.Nested.Worker.self.build", 3),
        (METHOD, "Outer.Nested.Worker.build", 4),
        (METHOD, "Outer.Nested.Worker.self.create", 6),
        (METHOD, "Outer.Nested.Worker.create", 8),
        (CLASS, "Root", 10),
        (METHOD, "Root.run", 11),
        (METHOD, "Root.self.open", 14),
    ]
    assert (CLASS, "Root", DEFINES_METHOD, METHOD, "Root.self.open") in _edges(
        graph, module
    )


def test_relative_singleton_receiver_in_namespace(tmp_path: Path) -> None:
    graph, module = _index(
        tmp_path,
        "worker.rb",
        """module Jobs
  class Worker; end
  def Worker.run; end
  class << Worker
    def start; end
  end
end
""",
    )
    for method in ("run", "start"):
        assert (
            CLASS,
            "Jobs.Worker",
            DEFINES_METHOD,
            METHOD,
            f"Jobs.Worker.self.{method}",
        ) in _edges(graph, module)


def test_reopening_a_type_and_qualified_singleton_share_one_owner(
    tmp_path: Path,
) -> None:
    graph, module = _index(
        tmp_path,
        "jobs.rb",
        """module Jobs
  class Worker
    def start; end
  end
  class Worker
    def setup
      def run; end
    end
  end
  class << Jobs::Worker; def stop; end; end
end
""",
    )
    assert _nodes(graph, module) == [
        (CLASS, "Jobs", 1),
        (CLASS, "Jobs.Worker", 2),
        (METHOD, "Jobs.Worker.start", 3),
        (METHOD, "Jobs.Worker.setup", 6),
        (METHOD, "Jobs.Worker.run", 7),
        (METHOD, "Jobs.Worker.self.stop", 10),
    ]
    for method in ("start", "setup", "run", "self.stop"):
        assert (
            CLASS,
            "Jobs.Worker",
            DEFINES_METHOD,
            METHOD,
            f"Jobs.Worker.{method}",
        ) in _edges(graph, module)
