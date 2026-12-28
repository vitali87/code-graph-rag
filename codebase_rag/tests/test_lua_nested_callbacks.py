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


def _references(tmp_path: Path, source: str) -> set[tuple[str, str]]:
    (tmp_path / "m.lua").write_text(source, encoding="utf-8")
    graph = MagicMock()
    _calls(tmp_path, graph)
    module = f"{tmp_path.name}.m."
    return {
        (edge.args[0][2].removeprefix(module), edge.args[2][2].removeprefix(module))
        for edge in get_relationships(graph, cs.RelationshipType.REFERENCES)
    }


def test_a_closure_called_where_it_is_written_is_called_by_its_maker(
    tmp_path: Path,
) -> None:
    (tmp_path / "m.lua").write_text(
        """local function helper(cb) return cb end
local function done() end
function entry() return (function(cb) helper(cb) end)(done) end
""",
        encoding="utf-8",
    )
    graph = MagicMock()
    calls = _calls(tmp_path, graph)
    assert _edges_from(calls, "m.entry", 3) == {("m.entry.anonymous_2_25", "exact")}
    assert _edges_from(calls, "m.entry.anonymous_2_25", 3) == {("m.helper", "exact")}
    assert {
        edge.args[2][2].rpartition(".")[2]
        for edge in get_relationships(graph, cs.RelationshipType.REFERENCES)
    } == {"done"}


def test_a_function_returned_by_name_is_referenced_by_its_factory(
    tmp_path: Path,
) -> None:
    assert _references(
        tmp_path,
        """local function helper() end
local function count() end
function factory()
  local g = function() helper() end
  return g
end
function pair(size)
  local count = size + 1
  local function g() helper() end
  return { run = g, count = count, size = size.count }, helper
end
function either(cb)
  return cb or function() helper() end
end
""",
    ) == {
        ("factory", "factory.g"),
        ("pair", "g"),
        ("pair", "helper"),
        ("either", "either.anonymous_12_15"),
    }


def test_a_callback_inside_a_passed_table_is_referenced_by_the_caller(
    tmp_path: Path,
) -> None:
    assert _references(
        tmp_path,
        """local function helper() end
function setup()
  register({ run = function() helper() end, hooks = { helper } })
  register { stop = function() helper() end }
end
register({ start = function() helper() end })
""",
    ) == {
        ("setup", "setup.run"),
        ("setup", "setup.stop"),
        ("setup", "helper"),
        (tmp_path.name + ".m", "start"),
    }


def test_a_member_function_calls_the_locals_of_the_function_around_it(
    tmp_path: Path,
) -> None:
    # Kong's `new(self)` fills `local is_trusted_ip` in a `do` block, and the
    # `function _REQUEST.get_scheme()` after it calls that local.
    (tmp_path / "request.lua").write_text(
        """local _M = {}
local function new(self)
  local trusted do
    local function helper() return 1 end
    trusted = function() return helper() end
  end
  local held = function() return 2 end
  local later
  function _M.scheme()
    return trusted() + held() + later()
  end
  later = function() return 3 end
end
local function unrelated()
  held()
  return trusted()
end
return _M
""",
        encoding="utf-8",
    )

    calls = _calls(tmp_path, MagicMock())
    assert _edges_from(calls, "request._M.scheme", 10) == {
        ("request.new.trusted", "exact"),
        ("request.new.held", "exact"),
        ("request.new.later", "exact"),
    }
    assert not _edges_from(calls, "request.unrelated", 15)
    assert not _edges_from(calls, "request.unrelated", 16)
