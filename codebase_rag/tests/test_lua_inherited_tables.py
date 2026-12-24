"""Lua table inheritance follows __index, preserving the declaring owner (#3066)."""

from pathlib import Path

from codebase_rag.tests.test_inherited_bare_calls import _callees, _calls


def test_lua_inherited_instance_and_self_calls(tmp_path: Path) -> None:
    calls = _calls(
        tmp_path,
        {
            "shapes.lua": """local Other = {}
function Other:hello() return "wrong" end
local Base = {}
Base.__index = Base
function Base.new(name) return setmetatable({name=name}, Base) end
function Base:hello() return "hi " .. self.name end
local Derived = setmetatable({}, { __index = Base })
Derived.__index = Derived
function Derived.new(name)
    local self = Base.new(name)
    return setmetatable(self, Derived)
end
function Derived:run() return self:hello() end
local function main()
    local d = Derived.new("x")
    return d:run() .. d:hello()
end
print(main())
"""
        },
        "lua",
    )
    assert _callees(calls, "shapes.Derived:run") == {"shapes.Base:hello": "exact"}
    assert _callees(calls, "shapes.main") == {
        "shapes.Derived.new": "exact",
        "shapes.Derived:run": "exact",
        "shapes.Base:hello": "exact",
    }


def test_lua_named_metatable_chain_prefers_nearest_override(tmp_path: Path) -> None:
    calls = _calls(
        tmp_path,
        {
            "hierarchy.lua": """local Root = {}
function Root:describe() return "root" end
function Root:other() return "other" end
local Meta = {}
Meta.__index = Root
local Parent = {}
setmetatable(Parent, Meta)
Parent.__index = Parent
function Parent.describe(self) return "parent" end
local Child = setmetatable({}, Parent)
Child.__index = Child
function Child:run() return self:describe() .. self:other() end
print(Child:run())
"""
        },
        "lua",
    )
    assert _callees(calls, "hierarchy.Child:run") == {
        "hierarchy.Parent.describe": "exact",
        "hierarchy.Root:other": "exact",
    }


def test_lua_inheritance_across_required_tables(tmp_path: Path) -> None:
    calls = _calls(
        tmp_path,
        {
            "a.lua": """local Parent = require('z')
local Derived = setmetatable({}, {["__index"]=Parent})
Derived.__index = Derived
function Derived.new() return setmetatable({}, Derived) end
return Derived
""",
            "z.lua": """local M = {}
function M:say() return "parent" end
return M
""",
            "user.lua": """local Item = require("a")
local function launch()
    local obj = Item.new()
    return obj:say()
end
print(launch())
""",
        },
        "lua",
    )
    assert _callees(calls, "user.launch") == {
        "a.Derived.new": "exact",
        "z.M:say": "exact",
    }


def test_lua_dynamic_index_and_cycles_cannot_prove_an_inherited_target(
    tmp_path: Path,
) -> None:
    calls = _calls(
        tmp_path,
        {
            "cycle.lua": """local Other = {}
function Other:missing() end
local A, B = {}, {}
setmetatable(A, {__index=B})
setmetatable(B, {__index=A})
function A:search() self:missing() end
local Dynamic = setmetatable({}, {__index = function(_, key) return Other[key] end})
function Dynamic:search() self:missing() end
"""
        },
        "lua",
    )
    for name in ("A", "Dynamic"):
        assert "exact" not in _callees(calls, f"cycle.{name}:search").values()


def test_lua_constructor_returning_a_self_metatable(tmp_path: Path) -> None:
    calls = _calls(
        tmp_path,
        {
            "classic.lua": """local Base = {}
Base.__index = Base
function Base:hello() return "base" end
function Base:extend()
    local child = {}
    child.__index = child
    setmetatable(child, self);
    return child
end
function Base:new() return setmetatable({}, self) end
function Base:other() return {} end
local Derived = Base:extend()
function Derived:run() return self:hello() end
local Second = Base:new()
function Second:run() return self:hello() end
local Empty = Base:other()
function Empty:run() return self:hello() end
print(Derived:run(), Second:run())
"""
        },
        "lua",
    )
    for name in ("Derived", "Second"):
        assert _callees(calls, f"classic.{name}:run") == {"classic.Base:hello": "exact"}
    assert "exact" not in _callees(calls, "classic.Empty:run").values()


def test_lua_replaced_and_shadowed_metatables(tmp_path: Path) -> None:
    calls = _calls(
        tmp_path,
        {
            "local.lua": """local Parent = {}
function Parent:f() end
local Reset = setmetatable({}, {__index = Parent})
Reset = {}
function Reset:call() self:f() end
local function setmetatable(obj, _) return obj end
local Fake = setmetatable({}, {__index = Parent})
function Fake:call() self:f() end
"""
        },
        "lua",
    )
    for name in ("Reset", "Fake"):
        assert "exact" not in _callees(calls, f"local.{name}:call").values()


def test_alternative_return_does_not_prove_inheritance(tmp_path: Path) -> None:
    calls = _calls(
        tmp_path,
        {
            "tables.lua": """local Base = {}
Base.__index = Base
function Base:hello() end
function Base:extend(empty)
    if empty then return {} end
    return setmetatable({}, self)
end
local Child = Base:extend(true)
function Child:run() self:hello() end
"""
        },
        "lua",
    )
    # A unique name can still give a heuristic match, never an exact parent.
    assert "exact" not in _callees(calls, "tables.Child:run").values()


def test_replaced_metatable_has_no_previous_index(tmp_path: Path) -> None:
    calls = _calls(
        tmp_path,
        {
            "tables.lua": """local Base = {}
function Base:hello() end
local Meta = {__index = Base}
Meta = {}
local Child = setmetatable({}, Meta)
function Child:run() self:hello() end
"""
        },
        "lua",
    )
    # A unique name can still give a heuristic match, never an exact parent.
    assert "exact" not in _callees(calls, "tables.Child:run").values()


def test_copied_method_precedes_grandparent(tmp_path: Path) -> None:
    calls = _calls(
        tmp_path,
        {
            "tables.lua": """local Base = {}
function Base:f() end
local Other = {}
function Other.f(self) end
local Parent = setmetatable({}, {__index = Base})
Parent.f = Other.f
local Child = setmetatable({}, {__index = Parent})
function Child:run() self:f() end
"""
        },
        "lua",
    )
    assert _callees(calls, "tables.Child:run") == {"tables.Other.f": "exact"}
