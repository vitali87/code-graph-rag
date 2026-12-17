from pathlib import Path
from unittest.mock import MagicMock

from codebase_rag.tests.conftest import run_updater
from codebase_rag.types_defs import NodeType


def test_lua_arithmetic_metamethods(temp_repo: Path, mock_ingestor: MagicMock) -> None:
    """Test arithmetic metamethods (__add, __sub, __mul, etc.)."""
    project = temp_repo / "lua_arithmetic_meta"
    project.mkdir()

    (project / "vector.lua").write_text(
        encoding="utf-8",
        data="""
local Vector = {}
Vector.__index = Vector

function Vector:new(x, y)
    local obj = setmetatable({x = x or 0, y = y or 0}, Vector)
    return obj
end

function Vector.__add(a, b)
    return Vector:new(a.x + b.x, a.y + b.y)
end

function Vector.__sub(a, b)
    return Vector:new(a.x - b.x, a.y - b.y)
end

function Vector.__mul(a, b)
    if type(b) == "number" then
        return Vector:new(a.x * b, a.y * b)
    elseif type(a) == "number" then
        return Vector:new(a * b.x, a * b.y)
    else
        -- Dot product
        return a.x * b.x + a.y * b.y
    end
end

function Vector.__div(a, b)
    if type(b) == "number" then
        return Vector:new(a.x / b, a.y / b)
    else
        error("Cannot divide vector by vector")
    end
end

function Vector.__unm(a)
    return Vector:new(-a.x, -a.y)
end

function Vector.__len(a)
    return math.sqrt(a.x * a.x + a.y * a.y)
end

function Vector.__tostring(a)
    return string.format("Vector(%g, %g)", a.x, a.y)
end

function Vector:magnitude()
    return #self
end

function Vector:normalize()
    local mag = #self
    if mag > 0 then
        return self / mag
    end
    return Vector:new(0, 0)
end

return Vector
""",
    )

    (project / "main.lua").write_text(
        encoding="utf-8",
        data="""
local Vector = require('vector')

local v1 = Vector:new(3, 4)
local v2 = Vector:new(1, 2)

local sum = v1 + v2
local diff = v1 - v2
local scaled = v1 * 2
local divided = v1 / 2
local negated = -v1
local dot_product = v1 * v2
local magnitude = #v1

print(tostring(sum))
print(tostring(diff))
print(tostring(scaled))
""",
    )

    run_updater(project, mock_ingestor)

    created_functions = [
        c
        for c in mock_ingestor.ensure_node_batch.call_args_list
        if c[0][0] == NodeType.FUNCTION
    ]
    fn_qns = {c[0][1]["qualified_name"] for c in created_functions}

    vector_qn = f"{project.name}.vector"

    assert f"{vector_qn}.Vector:new" in fn_qns or f"{vector_qn}.Vector.new" in fn_qns
    assert f"{vector_qn}.Vector.__add" in fn_qns
    assert f"{vector_qn}.Vector.__sub" in fn_qns
    assert f"{vector_qn}.Vector.__mul" in fn_qns
    assert f"{vector_qn}.Vector.__div" in fn_qns
    assert f"{vector_qn}.Vector.__unm" in fn_qns
    assert f"{vector_qn}.Vector.__len" in fn_qns
    assert f"{vector_qn}.Vector.__tostring" in fn_qns
    assert (
        f"{vector_qn}.Vector:magnitude" in fn_qns
        or f"{vector_qn}.Vector.magnitude" in fn_qns
    )
    assert (
        f"{vector_qn}.Vector:normalize" in fn_qns
        or f"{vector_qn}.Vector.normalize" in fn_qns
    )


def test_lua_index_metamethods(temp_repo: Path, mock_ingestor: MagicMock) -> None:
    """Test __index and __newindex metamethods."""
    project = temp_repo / "lua_index_meta"
    project.mkdir()

    (project / "proxy.lua").write_text(
        encoding="utf-8",
        data="""
local Proxy = {}

function Proxy.create_readonly(target)
    local proxy = {}
    local mt = {
        __index = target,
        __newindex = function(t, k, v)
            error("Attempt to modify readonly table")
        end
    }
    return setmetatable(proxy, mt)
end

function Proxy.create_logged(target)
    local proxy = {}
    local mt = {
        __index = function(t, k)
            print("Reading:", k)
            return target[k]
        end,
        __newindex = function(t, k, v)
            print("Writing:", k, "=", v)
            target[k] = v
        end
    }
    return setmetatable(proxy, mt)
end

function Proxy.create_default(target, default_value)
    local proxy = {}
    local mt = {
        __index = function(t, k)
            local val = target[k]
            if val == nil then
                return default_value
            end
            return val
        end,
        __newindex = target
    }
    return setmetatable(proxy, mt)
end

-- Property system using metamethods
local Properties = {}
Properties.__index = Properties

function Properties:new()
    local obj = setmetatable({
        _values = {},
        _getters = {},
        _setters = {}
    }, Properties)
    return obj
end

function Properties:define_property(name, getter, setter)
    self._getters[name] = getter
    self._setters[name] = setter
end

function Properties.__index(obj, key)
    local getter = obj._getters[key]
    if getter then
        return getter(obj)
    end
    return obj._values[key]
end

function Properties.__newindex(obj, key, value)
    local setter = obj._setters[key]
    if setter then
        setter(obj, value)
    else
        obj._values[key] = value
    end
end

return {
    Proxy = Proxy,
    Properties = Properties
}
""",
    )

    (project / "main.lua").write_text(
        encoding="utf-8",
        data="""
local lib = require('proxy')
local Proxy = lib.Proxy
local Properties = lib.Properties

-- Test readonly proxy
local data = {a = 1, b = 2}
local readonly = Proxy.create_readonly(data)

print("Readonly a:", readonly.a)

-- Test logged proxy
local logged = Proxy.create_logged({})
logged.x = 10
local val = logged.x

-- Test default proxy
local with_defaults = Proxy.create_default({name = "test"}, "default")
print("Name:", with_defaults.name)
print("Missing:", with_defaults.missing)

-- Test properties
local props = Properties:new()
props:define_property("computed",
    function(self) return (self._values.x or 0) * 2 end,
    function(self, val) self._values.x = val / 2 end
)

props.computed = 20
print("Computed:", props.computed)
""",
    )

    run_updater(project, mock_ingestor)

    created_functions = [
        c
        for c in mock_ingestor.ensure_node_batch.call_args_list
        if c[0][0] == NodeType.FUNCTION
    ]
    fn_qns = {c[0][1]["qualified_name"] for c in created_functions}

    proxy_qn = f"{project.name}.proxy"

    assert f"{proxy_qn}.Proxy.create_readonly" in fn_qns
    assert f"{proxy_qn}.Proxy.create_logged" in fn_qns
    assert f"{proxy_qn}.Proxy.create_default" in fn_qns
    assert (
        f"{proxy_qn}.Properties:new" in fn_qns or f"{proxy_qn}.Properties.new" in fn_qns
    )
    assert (
        f"{proxy_qn}.Properties:define_property" in fn_qns
        or f"{proxy_qn}.Properties.define_property" in fn_qns
    )
    assert f"{proxy_qn}.Properties.__index" in fn_qns
    assert f"{proxy_qn}.Properties.__newindex" in fn_qns


def test_lua_call_metamethod(temp_repo: Path, mock_ingestor: MagicMock) -> None:
    """Test __call metamethod."""
    project = temp_repo / "lua_call_meta"
    project.mkdir()

    (project / "callable.lua").write_text(
        encoding="utf-8",
        data="""
-- Function factory using __call
local FunctionFactory = {}
FunctionFactory.__index = FunctionFactory

function FunctionFactory:new(base_func)
    local obj = setmetatable({
        base = base_func,
        call_count = 0
    }, FunctionFactory)
    return obj
end

function FunctionFactory.__call(obj, ...)
    obj.call_count = obj.call_count + 1
    return obj.base(...)
end

function FunctionFactory:get_call_count()
    return self.call_count
end

-- Memoization using __call
local Memoizer = {}
Memoizer.__index = Memoizer

function Memoizer:new(func)
    local obj = setmetatable({
        func = func,
        cache = {}
    }, Memoizer)
    return obj
end

function Memoizer.__call(obj, ...)
    local key = table.concat({...}, ",")
    if obj.cache[key] == nil then
        obj.cache[key] = obj.func(...)
    end
    return obj.cache[key]
end

-- Partial application using __call
local Partial = {}
Partial.__index = Partial

function Partial:new(func, ...)
    local obj = setmetatable({
        func = func,
        args = {...}
    }, Partial)
    return obj
end

function Partial.__call(obj, ...)
    local all_args = {}
    for _, v in ipairs(obj.args) do
        table.insert(all_args, v)
    end
    for _, v in ipairs({...}) do
        table.insert(all_args, v)
    end
    return obj.func(unpack(all_args))
end

-- Event emitter using __call
local EventEmitter = {}
EventEmitter.__index = EventEmitter

function EventEmitter:new()
    local obj = setmetatable({
        listeners = {}
    }, EventEmitter)
    return obj
end

function EventEmitter:on(event, callback)
    if not self.listeners[event] then
        self.listeners[event] = {}
    end
    table.insert(self.listeners[event], callback)
end

function EventEmitter.__call(obj, event, ...)
    local callbacks = obj.listeners[event]
    if callbacks then
        for _, callback in ipairs(callbacks) do
            callback(...)
        end
    end
end

return {
    FunctionFactory = FunctionFactory,
    Memoizer = Memoizer,
    Partial = Partial,
    EventEmitter = EventEmitter
}
""",
    )

    (project / "main.lua").write_text(
        encoding="utf-8",
        data="""
local lib = require('callable')
local FunctionFactory = lib.FunctionFactory
local Memoizer = lib.Memoizer
local Partial = lib.Partial
local EventEmitter = lib.EventEmitter

-- Test function factory
local counter = FunctionFactory:new(function(x) return x + 1 end)
print("Result:", counter(5))
print("Call count:", counter:get_call_count())

-- Test memoization
local fib = Memoizer:new(function(n)
    if n <= 1 then return n end
    return fib(n-1) + fib(n-2)
end)

print("Fib(10):", fib(10))

-- Test partial application
local add = function(a, b, c) return a + b + c end
local add5 = Partial:new(add, 5)
print("Partial result:", add5(3, 2))

-- Test event emitter
local emitter = EventEmitter:new()
emitter:on("test", function(msg) print("Received:", msg) end)
emitter("test", "Hello World")
""",
    )

    run_updater(project, mock_ingestor)

    created_functions = [
        c
        for c in mock_ingestor.ensure_node_batch.call_args_list
        if c[0][0] == NodeType.FUNCTION
    ]
    fn_qns = {c[0][1]["qualified_name"] for c in created_functions}

    callable_qn = f"{project.name}.callable"

    assert (
        f"{callable_qn}.FunctionFactory:new" in fn_qns
        or f"{callable_qn}.FunctionFactory.new" in fn_qns
    )
    assert f"{callable_qn}.FunctionFactory.__call" in fn_qns
    assert (
        f"{callable_qn}.FunctionFactory:get_call_count" in fn_qns
        or f"{callable_qn}.FunctionFactory.get_call_count" in fn_qns
    )

    assert (
        f"{callable_qn}.Memoizer:new" in fn_qns
        or f"{callable_qn}.Memoizer.new" in fn_qns
    )
    assert f"{callable_qn}.Memoizer.__call" in fn_qns

    assert (
        f"{callable_qn}.Partial:new" in fn_qns or f"{callable_qn}.Partial.new" in fn_qns
    )
    assert f"{callable_qn}.Partial.__call" in fn_qns

    assert (
        f"{callable_qn}.EventEmitter:new" in fn_qns
        or f"{callable_qn}.EventEmitter.new" in fn_qns
    )
    assert (
        f"{callable_qn}.EventEmitter:on" in fn_qns
        or f"{callable_qn}.EventEmitter.on" in fn_qns
    )
    assert f"{callable_qn}.EventEmitter.__call" in fn_qns
