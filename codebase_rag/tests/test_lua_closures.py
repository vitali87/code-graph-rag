from pathlib import Path
from unittest.mock import MagicMock

from codebase_rag.tests.conftest import run_updater
from codebase_rag.types_defs import NodeType


def test_lua_basic_closures(temp_repo: Path, mock_ingestor: MagicMock) -> None:
    """Test basic closure creation and upvalue access."""
    project = temp_repo / "lua_basic_closures"
    project.mkdir()

    (project / "closures.lua").write_text(
        encoding="utf-8",
        data="""
local ClosureFactory = {}

function ClosureFactory.create_counter(initial)
    local count = initial or 0

    return function()
        count = count + 1
        return count
    end
end

function ClosureFactory.create_accumulator(initial)
    local total = initial or 0

    return {
        add = function(value)
            total = total + value
            return total
        end,

        subtract = function(value)
            total = total - value
            return total
        end,

        get = function()
            return total
        end,

        reset = function()
            total = initial or 0
            return total
        end
    }
end

function ClosureFactory.create_multiplier(factor)
    return function(x)
        return x * factor
    end
end

function ClosureFactory.create_adder(addend)
    return function(x)
        return x + addend
    end
end

-- Closure composition
function ClosureFactory.compose(f, g)
    return function(x)
        return f(g(x))
    end
end

-- Partial application using closures
function ClosureFactory.partial(func, ...)
    local args = {...}
    return function(...)
        local all_args = {}
        for _, v in ipairs(args) do
            table.insert(all_args, v)
        end
        for _, v in ipairs({...}) do
            table.insert(all_args, v)
        end
        return func(unpack(all_args))
    end
end

return ClosureFactory
""",
    )

    (project / "main.lua").write_text(
        encoding="utf-8",
        data="""
local ClosureFactory = require('closures')

-- Test counter
local counter = ClosureFactory.create_counter(10)
print("Count 1:", counter())
print("Count 2:", counter())

-- Test accumulator
local acc = ClosureFactory.create_accumulator(0)
print("Add 5:", acc.add(5))
print("Add 3:", acc.add(3))
print("Subtract 2:", acc.subtract(2))
print("Current:", acc.get())
acc.reset()
print("After reset:", acc.get())

-- Test function composition
local double = ClosureFactory.create_multiplier(2)
local add_one = ClosureFactory.create_adder(1)
local double_then_add_one = ClosureFactory.compose(add_one, double)

print("Compose result:", double_then_add_one(5))  -- (5 * 2) + 1 = 11

-- Test partial application
local add = function(a, b, c) return a + b + c end
local add_5_10 = ClosureFactory.partial(add, 5, 10)
print("Partial result:", add_5_10(3))  -- 5 + 10 + 3 = 18
""",
    )

    run_updater(project, mock_ingestor)

    created_functions = [
        c
        for c in mock_ingestor.ensure_node_batch.call_args_list
        if c[0][0] == NodeType.FUNCTION
    ]
    fn_qns = {c[0][1]["qualified_name"] for c in created_functions}

    closures_qn = f"{project.name}.closures"

    assert f"{closures_qn}.ClosureFactory.create_counter" in fn_qns
    assert f"{closures_qn}.ClosureFactory.create_accumulator" in fn_qns
    assert f"{closures_qn}.ClosureFactory.create_multiplier" in fn_qns
    assert f"{closures_qn}.ClosureFactory.create_adder" in fn_qns
    assert f"{closures_qn}.ClosureFactory.compose" in fn_qns
    assert f"{closures_qn}.ClosureFactory.partial" in fn_qns


def test_lua_functional_programming(temp_repo: Path, mock_ingestor: MagicMock) -> None:
    """Test functional programming patterns with closures."""
    project = temp_repo / "lua_functional"
    project.mkdir()

    (project / "functional.lua").write_text(
        encoding="utf-8",
        data="""
local Functional = {}

-- Higher-order functions
function Functional.map(list, func)
    local result = {}
    for i, v in ipairs(list) do
        result[i] = func(v)
    end
    return result
end

function Functional.filter(list, predicate)
    local result = {}
    for _, v in ipairs(list) do
        if predicate(v) then
            table.insert(result, v)
        end
    end
    return result
end

function Functional.reduce(list, func, initial)
    local accumulator = initial
    for _, v in ipairs(list) do
        accumulator = func(accumulator, v)
    end
    return accumulator
end

function Functional.fold_right(list, func, initial)
    local accumulator = initial
    for i = #list, 1, -1 do
        accumulator = func(list[i], accumulator)
    end
    return accumulator
end

-- Currying functions
function Functional.curry2(func)
    return function(a)
        return function(b)
            return func(a, b)
        end
    end
end

function Functional.curry3(func)
    return function(a)
        return function(b)
            return function(c)
                return func(a, b, c)
            end
        end
    end
end

-- Function composition
function Functional.compose(...)
    local functions = {...}
    return function(x)
        local result = x
        for i = #functions, 1, -1 do
            result = functions[i](result)
        end
        return result
    end
end

function Functional.pipe(...)
    local functions = {...}
    return function(x)
        local result = x
        for _, func in ipairs(functions) do
            result = func(result)
        end
        return result
    end
end

-- Lazy evaluation
function Functional.lazy(func)
    local cached = false
    local value = nil

    return function()
        if not cached then
            value = func()
            cached = true
        end
        return value
    end
end

-- Maybe monad pattern
function Functional.maybe(value)
    local maybe = {}

    function maybe:map(func)
        if value == nil then
            return Functional.maybe(nil)
        else
            return Functional.maybe(func(value))
        end
    end

    function maybe:flat_map(func)
        if value == nil then
            return Functional.maybe(nil)
        else
            return func(value)
        end
    end

    function maybe:get_or_else(default)
        if value == nil then
            return default
        else
            return value
        end
    end

    function maybe:is_some()
        return value ~= nil
    end

    function maybe:is_none()
        return value == nil
    end

    return maybe
end

-- Predicate combinators
function Functional.all(...)
    local predicates = {...}
    return function(value)
        for _, predicate in ipairs(predicates) do
            if not predicate(value) then
                return false
            end
        end
        return true
    end
end

function Functional.any(...)
    local predicates = {...}
    return function(value)
        for _, predicate in ipairs(predicates) do
            if predicate(value) then
                return true
            end
        end
        return false
    end
end

function Functional.not_pred(predicate)
    return function(value)
        return not predicate(value)
    end
end

return Functional
""",
    )

    (project / "main.lua").write_text(
        encoding="utf-8",
        data="""
local Functional = require('functional')

-- Test map, filter, reduce
local numbers = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10}

local doubled = Functional.map(numbers, function(x) return x * 2 end)
print("Doubled:", table.concat(doubled, ", "))

local evens = Functional.filter(numbers, function(x) return x % 2 == 0 end)
print("Evens:", table.concat(evens, ", "))

local sum = Functional.reduce(numbers, function(acc, x) return acc + x end, 0)
print("Sum:", sum)

-- Test currying
local add = function(a, b) return a + b end
local curried_add = Functional.curry2(add)
local add_5 = curried_add(5)
print("Curried add:", add_5(3))

-- Test composition
local add_1 = function(x) return x + 1 end
local multiply_2 = function(x) return x * 2 end
local composed = Functional.compose(multiply_2, add_1)
print("Composed (add 1, then multiply 2):", composed(5))

-- Test pipe
local piped = Functional.pipe(add_1, multiply_2)
print("Piped (add 1, then multiply 2):", piped(5))

-- Test maybe monad
local safe_divide = function(a, b)
    if b == 0 then
        return Functional.maybe(nil)
    else
        return Functional.maybe(a / b)
    end
end

local result1 = safe_divide(10, 2):map(function(x) return x * 2 end)
print("Safe divide result:", result1:get_or_else("undefined"))

local result2 = safe_divide(10, 0):map(function(x) return x * 2 end)
print("Safe divide by zero:", result2:get_or_else("undefined"))

-- Test predicates
local is_positive = function(x) return x > 0 end
local is_even = function(x) return x % 2 == 0 end
local is_positive_and_even = Functional.all(is_positive, is_even)

print("Is 4 positive and even?", is_positive_and_even(4))
print("Is -2 positive and even?", is_positive_and_even(-2))
""",
    )

    run_updater(project, mock_ingestor)

    created_functions = [
        c
        for c in mock_ingestor.ensure_node_batch.call_args_list
        if c[0][0] == NodeType.FUNCTION
    ]
    fn_qns = {c[0][1]["qualified_name"] for c in created_functions}

    functional_qn = f"{project.name}.functional"

    assert f"{functional_qn}.Functional.map" in fn_qns
    assert f"{functional_qn}.Functional.filter" in fn_qns
    assert f"{functional_qn}.Functional.reduce" in fn_qns
    assert f"{functional_qn}.Functional.fold_right" in fn_qns

    assert f"{functional_qn}.Functional.curry2" in fn_qns
    assert f"{functional_qn}.Functional.curry3" in fn_qns

    assert f"{functional_qn}.Functional.compose" in fn_qns
    assert f"{functional_qn}.Functional.pipe" in fn_qns

    assert f"{functional_qn}.Functional.lazy" in fn_qns

    assert f"{functional_qn}.Functional.maybe" in fn_qns

    assert f"{functional_qn}.Functional.all" in fn_qns
    assert f"{functional_qn}.Functional.any" in fn_qns
    assert f"{functional_qn}.Functional.not_pred" in fn_qns
