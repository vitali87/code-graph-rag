from pathlib import Path
from unittest.mock import MagicMock

from codebase_rag.tests.conftest import run_updater


def test_lua_pcall_patterns(temp_repo: Path, mock_ingestor: MagicMock) -> None:
    """Test pcall error handling patterns."""
    project = temp_repo / "lua_pcall"
    project.mkdir()

    (project / "error_handler.lua").write_text(
        encoding="utf-8",
        data="""
local ErrorHandler = {}

function ErrorHandler.safe_divide(a, b)
    if b == 0 then
        error("Division by zero")
    end
    return a / b
end

function ErrorHandler.try_divide(a, b)
    local success, result = pcall(ErrorHandler.safe_divide, a, b)
    if success then
        return result
    else
        return nil, result
    end
end

function ErrorHandler.with_retry(func, max_attempts)
    for attempt = 1, max_attempts do
        local success, result = pcall(func)
        if success then
            return result
        elseif attempt == max_attempts then
            error("Function failed after " .. max_attempts .. " attempts")
        end
    end
end

return ErrorHandler
""",
    )

    run_updater(project, mock_ingestor)


def test_lua_string_patterns(temp_repo: Path, mock_ingestor: MagicMock) -> None:
    """Test Lua string pattern matching."""
    project = temp_repo / "lua_strings"
    project.mkdir()

    (project / "string_utils.lua").write_text(
        encoding="utf-8",
        data="""
local StringUtils = {}

function StringUtils.extract_emails(text)
    local emails = {}
    for email in string.gmatch(text, "[%w%.%-_]+@[%w%.%-_]+%.%w+") do
        table.insert(emails, email)
    end
    return emails
end

function StringUtils.validate_phone(phone)
    return string.match(phone, "^%d%d%d%-%d%d%d%-%d%d%d%d$") ~= nil
end

function StringUtils.capitalize_words(text)
    return string.gsub(text, "(%a)([%w_']*)", function(first, rest)
        return string.upper(first) .. string.lower(rest)
    end)
end

function StringUtils.strip_html(text)
    return string.gsub(text, "<[^>]*>", "")
end

function StringUtils.word_count(text)
    local count = 0
    for word in string.gmatch(text, "%S+") do
        count = count + 1
    end
    return count
end

return StringUtils
""",
    )

    run_updater(project, mock_ingestor)


def test_lua_table_operations(temp_repo: Path, mock_ingestor: MagicMock) -> None:
    """Test advanced table operations."""
    project = temp_repo / "lua_tables"
    project.mkdir()

    (project / "table_ops.lua").write_text(
        encoding="utf-8",
        data="""
local TableOps = {}

function TableOps.deep_copy(orig)
    local copy
    if type(orig) == 'table' then
        copy = {}
        for k, v in next, orig, nil do
            copy[TableOps.deep_copy(k)] = TableOps.deep_copy(v)
        end
        setmetatable(copy, TableOps.deep_copy(getmetatable(orig)))
    else
        copy = orig
    end
    return copy
end

function TableOps.merge(t1, t2)
    local result = TableOps.deep_copy(t1)
    for k, v in pairs(t2) do
        result[k] = v
    end
    return result
end

function TableOps.keys(t)
    local keys = {}
    for k in pairs(t) do
        table.insert(keys, k)
    end
    return keys
end

function TableOps.values(t)
    local values = {}
    for _, v in pairs(t) do
        table.insert(values, v)
    end
    return values
end

function TableOps.find(t, predicate)
    for k, v in pairs(t) do
        if predicate(v, k) then
            return v, k
        end
    end
    return nil
end

return TableOps
""",
    )

    run_updater(project, mock_ingestor)


def test_lua_module_system(temp_repo: Path, mock_ingestor: MagicMock) -> None:
    """Test advanced module system patterns."""
    project = temp_repo / "lua_modules"
    project.mkdir()

    (project / "module_loader.lua").write_text(
        encoding="utf-8",
        data="""
local ModuleLoader = {}

function ModuleLoader.create_module(name, init_func)
    local module = {_NAME = name, _VERSION = "1.0"}
    if init_func then
        init_func(module)
    end
    return module
end

function ModuleLoader.lazy_require(module_name)
    local cached_module = nil
    return function()
        if not cached_module then
            cached_module = require(module_name)
        end
        return cached_module
    end
end

function ModuleLoader.conditional_require(module_name, condition)
    if condition then
        return require(module_name)
    else
        return nil
    end
end

function ModuleLoader.safe_require(module_name)
    local success, module = pcall(require, module_name)
    if success then
        return module
    else
        return nil, module
    end
end

return ModuleLoader
""",
    )

    run_updater(project, mock_ingestor)


def test_lua_factory_pattern(temp_repo: Path, mock_ingestor: MagicMock) -> None:
    """Test factory design pattern."""
    project = temp_repo / "lua_factory"
    project.mkdir()

    (project / "factory.lua").write_text(
        encoding="utf-8",
        data="""
local ShapeFactory = {}

local Circle = {}
Circle.__index = Circle

function Circle:new(radius)
    return setmetatable({radius = radius, type = "circle"}, Circle)
end

function Circle:area()
    return math.pi * self.radius * self.radius
end

local Rectangle = {}
Rectangle.__index = Rectangle

function Rectangle:new(width, height)
    return setmetatable({width = width, height = height, type = "rectangle"}, Rectangle)
end

function Rectangle:area()
    return self.width * self.height
end

local Triangle = {}
Triangle.__index = Triangle

function Triangle:new(base, height)
    return setmetatable({base = base, height = height, type = "triangle"}, Triangle)
end

function Triangle:area()
    return 0.5 * self.base * self.height
end

function ShapeFactory.create_shape(shape_type, ...)
    if shape_type == "circle" then
        return Circle:new(...)
    elseif shape_type == "rectangle" then
        return Rectangle:new(...)
    elseif shape_type == "triangle" then
        return Triangle:new(...)
    else
        error("Unknown shape type: " .. tostring(shape_type))
    end
end

function ShapeFactory.get_available_types()
    return {"circle", "rectangle", "triangle"}
end

return {
    ShapeFactory = ShapeFactory,
    Circle = Circle,
    Rectangle = Rectangle,
    Triangle = Triangle
}
""",
    )

    run_updater(project, mock_ingestor)


def test_lua_final_comprehensive_check(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    """Final comprehensive test to ensure we've covered major Lua features."""
    project = temp_repo / "lua_final_check"
    project.mkdir()

    (project / "comprehensive.lua").write_text(
        encoding="utf-8",
        data="""
-- This file demonstrates comprehensive Lua feature coverage
local Comprehensive = {}

-- Basic function
function Comprehensive.basic_function()
    return "basic"
end

-- Function with varargs
function Comprehensive.vararg_function(...)
    local args = {...}
    return #args
end

-- Function returning multiple values
function Comprehensive.multiple_returns()
    return 1, 2, 3
end

-- Closure example
function Comprehensive.create_closure(x)
    return function(y)
        return x + y
    end
end

-- Table as object
Comprehensive.TableObject = {}
Comprehensive.TableObject.__index = Comprehensive.TableObject

function Comprehensive.TableObject:new(value)
    return setmetatable({value = value}, Comprehensive.TableObject)
end

function Comprehensive.TableObject:get_value()
    return self.value
end

-- Metatable example
function Comprehensive.create_metatable_example()
    local t = {}
    local mt = {
        __index = function(table, key)
            return "default"
        end
    }
    return setmetatable(t, mt)
end

-- Coroutine example
function Comprehensive.create_coroutine()
    return coroutine.create(function()
        for i = 1, 3 do
            coroutine.yield(i)
        end
    end)
end

-- Error handling
function Comprehensive.safe_operation(x)
    local success, result = pcall(function()
        if x < 0 then error("Negative value") end
        return x * 2
    end)
    return success, result
end

return Comprehensive
""",
    )

    run_updater(project, mock_ingestor)
