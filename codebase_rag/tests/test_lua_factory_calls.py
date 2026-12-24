"""Lua constructor and factory results carry their methods (#3328)."""

from pathlib import Path

from codebase_rag.tests.test_inherited_bare_calls import _callees, _calls


def test_lua_results_inline_and_bound(tmp_path: Path) -> None:
    calls = _calls(
        tmp_path,
        {
            "box.lua": """local Box = {}
Box.__index = Box
function Box.new(x) return setmetatable({ x = x }, Box) end
function Box:twice() return self.x * 2 end
function Box:size() return 1 end
local Other = {}
function Other:size() return 0 end
local function make(x) return Box.new(x) end
local function wrap(x) return setmetatable({ x = x }, Box) end
local function mixed(x)
  if x then return Box.new(x) end
  return setmetatable({}, Other)
end
local function main()
  local ignored, c = 0, make(3)
  return Box.new(2):twice() + c:size()
end
local function direct() return wrap(4):size() end
local function uncertain(x) return mixed(x):size() end
local function shadow(make) return make(2):size() end
return { main = main, direct = direct, uncertain = uncertain, shadow = shadow }
""",
        },
        "lua",
    )
    assert _callees(calls, "box.main") == {
        "box.Box.new": "exact",
        "box.Box:twice": "exact",
        "box.make": "exact",
        "box.Box:size": "exact",
    }
    assert _callees(calls, "box.direct") == {
        "box.wrap": "exact",
        "box.Box:size": "exact",
    }
    for caller in ("box.uncertain", "box.shadow"):
        assert not any(":size" in target for target in _callees(calls, caller))


def test_lua_module_factory_result_is_the_constructed_table(tmp_path: Path) -> None:
    calls = _calls(
        tmp_path,
        {
            "pickers.lua": """local Picker = {}
function Picker:new(opts) return setmetatable(opts, self) end
function Picker:find() return self.name end
local pickers = {}
pickers.new = function(opts)
  opts.callback = function() return Other:new() end
  return Picker:new(opts)
end
return pickers
""",
            "run.lua": """local builders = require("pickers")
local function show()
  return builders
    .new({ name = 'test' })
    :find()
end
local function saved()
  local value = builders.new({})
  return value:find()
end
return { show = show, saved = saved }
""",
        },
        "lua",
    )
    for caller in ("run.show", "run.saved"):
        assert _callees(calls, caller) == {
            "pickers.pickers.new": "exact",
            "pickers.Picker:find": "exact",
        }


def test_imported_factory_table_resolves_in_either_parse_order(
    tmp_path: Path,
) -> None:
    # Greptile P1, PR #4080: `builder` (parsed before `zbox` alphabetically)
    # constructs an imported table from `zbox`; both inline and assigned calls
    # must resolve to `zbox`'s returned table, not `builder.Box`.
    calls = _calls(
        tmp_path,
        {
            "builder.lua": """local Box = require("zbox")
local M = {}
function M.new() return Box.new() end
function M.direct() return M.new():size() end
function M.saved()
  local b = M.new()
  return b:size()
end
return M
""",
            "zbox.lua": """local Impl = {}
Impl.__index = Impl
function Impl.new() return setmetatable({}, Impl) end
function Impl:size() return 1 end
return Impl
""",
            "app.lua": """local builder = require("builder")
local function direct() return builder.new():size() end
local function saved()
  local b = builder.new()
  return b:size()
end
return { direct = direct, saved = saved }
""",
        },
        "lua",
    )
    for caller in ("builder.M.direct", "builder.M.saved", "app.direct", "app.saved"):
        assert _callees(calls, caller) == {
            "builder.M.new": "exact",
            "zbox.Impl:size": "exact",
        }, caller


def test_inline_call_with_unknown_return_does_not_assume_receiver_type(
    tmp_path: Path,
) -> None:
    # Greptile P1, PR #4080: `T:pick()` returns an unknown value, so
    # `T:pick():run()` must not bind to `T:run` as exact.
    calls = _calls(
        tmp_path,
        {
            "chain.lua": """local Other = {}
function Other:run() return 2 end
local T = {}
function T:new() return setmetatable({}, self) end
function T:pick(other) return other end
function T:run() return 1 end
local function unknown_chain(other) return T:pick(other):run() end
local function known_chain() return T:new():run() end
return { unknown_chain = unknown_chain, known_chain = known_chain }
""",
        },
        "lua",
    )
    assert _callees(calls, "chain.known_chain") == {
        "chain.T:new": "exact",
        "chain.T:run": "exact",
    }
    assert _callees(calls, "chain.unknown_chain").get("chain.T:run") != "exact"


def test_delegated_constructor_follows_actual_return_table(tmp_path: Path) -> None:
    # Codex P2, PR #4080: `Builder.new()` constructs `Actual` via `setmetatable`,
    # so a delegating factory `make()` returning `Builder.new()` must resolve to
    # `Actual:run` rather than `Builder:run`, regardless of declaration or file order.
    calls = _calls(
        tmp_path,
        {
            "app.lua": """local Remote = require("zbuilder")
local Actual = {}
function Actual:run() return 1 end
local Builder = {}
function Builder:run() return 2 end
local function make_before() return Builder.new() end
function Builder.new() return setmetatable({}, Actual) end
local function make_after() return Builder.new() end
local function make_remote() return Remote.new() end
local function use_before() return make_before():run() end
local function use_after()
  local x = make_after()
  return x:run()
end
local function use_remote() return make_remote():run() end
return { use_before = use_before, use_after = use_after, use_remote = use_remote }
""",
            "zbuilder.lua": """local Product = {}
function Product:run() return 3 end
local Builder = {}
function Builder:run() return 4 end
function Builder.new() return setmetatable({}, Product) end
return Builder
""",
        },
        "lua",
    )
    assert _callees(calls, "app.use_before") == {
        "app.make_before": "exact",
        "app.Actual:run": "exact",
    }
    assert _callees(calls, "app.use_after") == {
        "app.make_after": "exact",
        "app.Actual:run": "exact",
    }
    assert _callees(calls, "app.use_remote") == {
        "app.make_remote": "exact",
        "zbuilder.Product:run": "exact",
    }
