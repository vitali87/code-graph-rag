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
