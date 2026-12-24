"""A callback inside an assigned Lua function has its own identity (#3326)."""

from pathlib import Path
from unittest.mock import MagicMock

from codebase_rag import constants as cs
from codebase_rag.tests.conftest import get_relationships
from codebase_rag.tests.test_lua_colon_method_calls import _calls, _edges_from
from codebase_rag.tests.test_lua_table_constructor_functions import _functions


def test_assignment_names_its_value_only(tmp_path: Path) -> None:
    (tmp_path / "m.lua").write_text(
        """local M = {}
local function compare(a,b) return a > b end
M.run = (function(xs)
  table.sort(xs, function(a,b) return compare(a,b) end)
  vim.schedule(function()
    vim.schedule(function() compare(3,4) end)
  end)
  local g = function() return compare(1,2) end
  return g()
end)
function M.walk(xs)
  table.sort(xs, function(a,b) return compare(a,b) end)
end
local callback = register(function() return compare(6,7) end)
return M
""",
        encoding="utf-8",
    )
    (tmp_path / "use.lua").write_text(
        """local m = require("m")
local function main() return m.run({3,1,2}), m.walk({}) end
return main
""",
        encoding="utf-8",
    )

    calls = _calls(tmp_path, MagicMock())
    assert _edges_from(calls, "use.main", 2) == {
        ("m.M.run", "exact"),
        ("m.M.walk", "exact"),
    }
    functions = _functions(tmp_path)
    assert "proj.m.callback" not in functions
    assert "proj.m.M.run.anonymous_4_15" in functions
    assert _edges_from(calls, "m.M.run", 9) == {("m.M.run.g", "exact")}
    assert {(src, line) for src, dst, line, _ in calls if dst == "m.compare"} == {
        ("m.M.run.anonymous_3_17", 4),
        ("m.M.run.anonymous_4_15.anonymous_5_17", 6),
        ("m.M.run.g", 8),
        ("m.M.walk.anonymous_11_17", 12),
        ("m.anonymous_13_26", 14),
    }


def test_callback_locals_are_not_available_outside_their_scope(tmp_path: Path) -> None:
    (tmp_path / "m.lua").write_text(
        """local M = {}
M.setup = function()
  local f = function() return 1 end
  local concat = function() return 2 end
  local print = function() return 3 end
  return f(), concat(), print()
end
function M.other(f)
  print(table.concat({ f() }))
end
return M
""",
        encoding="utf-8",
    )
    calls = _calls(tmp_path, MagicMock())
    assert _edges_from(calls, "m.M.setup", 6) == {
        ("m.M.setup.f", "exact"),
        ("m.M.setup.concat", "exact"),
        ("m.M.setup.print", "exact"),
    }
    assert not _edges_from(calls, "m.M.other", 9)


def test_returned_callback_is_referenced_by_the_factory(tmp_path: Path) -> None:
    (tmp_path / "m.lua").write_text(
        """local M = {}
M.factory = function()
  return (function() return 1 end)
end
return M
""",
        encoding="utf-8",
    )
    graph = MagicMock()
    _calls(tmp_path, graph)
    assert {
        (edge.args[0][2], edge.args[2][2])
        for edge in get_relationships(graph, cs.RelationshipType.REFERENCES)
    } == {
        (f"{tmp_path.name}.m.M.factory", f"{tmp_path.name}.m.M.factory.anonymous_2_10")
    }
