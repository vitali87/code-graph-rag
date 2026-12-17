from pathlib import Path
from unittest.mock import MagicMock

from codebase_rag.tests.conftest import create_and_run_updater, get_relationships
from codebase_rag.types_defs import NodeType


def test_lua_class_pattern_basic(temp_repo: Path, mock_ingestor: MagicMock) -> None:
    """Test basic Lua class pattern with constructor and methods."""
    project = temp_repo / "lua_oop_test"
    project.mkdir()

    (project / "person.lua").write_text(
        encoding="utf-8",
        data="""
-- Define a Person "class"
local Person = {}
Person.__index = Person

function Person:new(name, age)
    local obj = setmetatable({}, Person)
    obj.name = name
    obj.age = age
    return obj
end

function Person:greet()
    print("Hello, my name is " .. self.name)
end

function Person:getAge()
    return self.age
end

return Person
""",
    )

    (project / "main.lua").write_text(
        encoding="utf-8",
        data="""
local Person = require('person')

local alice = Person:new("Alice", 30)
alice:greet()
local age = alice:getAge()

local bob = Person:new("Bob", 25)
bob:greet()
""",
    )

    updater = create_and_run_updater(project, mock_ingestor)

    person_qn = f"{project.name}.person"
    main_qn = f"{project.name}.main"

    defines_rels = get_relationships(mock_ingestor, "DEFINES")

    calls_rels = get_relationships(mock_ingestor, "CALLS")

    imports_rels = get_relationships(mock_ingestor, "IMPORTS")

    assert len(defines_rels) >= 3, (
        f"Expected at least 3 DEFINES relationships, got {len(defines_rels)}"
    )

    assert len(calls_rels) >= 2, (
        f"Expected at least 2 CALLS relationships, got {len(calls_rels)}"
    )

    assert len(imports_rels) >= 1, (
        f"Expected at least 1 IMPORTS relationship, got {len(imports_rels)}"
    )

    import_map = updater.factory.import_processor.import_mapping.get(main_qn, {})
    assert "Person" in import_map
    assert import_map["Person"] == person_qn


def test_lua_inheritance_pattern(temp_repo: Path, mock_ingestor: MagicMock) -> None:
    """Test Lua inheritance pattern using metatables."""
    project = temp_repo / "lua_inheritance_test"
    project.mkdir()

    (project / "animal.lua").write_text(
        encoding="utf-8",
        data="""
local Animal = {}
Animal.__index = Animal

function Animal:new(name)
    local obj = setmetatable({}, Animal)
    obj.name = name
    return obj
end

function Animal:speak()
    print(self.name .. " makes a sound")
end

function Animal:getName()
    return self.name
end

return Animal
""",
    )

    (project / "dog.lua").write_text(
        encoding="utf-8",
        data="""
local Animal = require('animal')

local Dog = {}
Dog.__index = Dog
setmetatable(Dog, {__index = Animal})  -- Inheritance

function Dog:new(name, breed)
    local obj = Animal.new(self, name)  -- Call parent constructor
    setmetatable(obj, Dog)
    obj.breed = breed
    return obj
end

function Dog:speak()
    print(self.name .. " barks!")
end

function Dog:getBreed()
    return self.breed
end

return Dog
""",
    )

    (project / "main.lua").write_text(
        encoding="utf-8",
        data="""
local Dog = require('dog')

local myDog = Dog:new("Buddy", "Golden Retriever")
myDog:speak()  -- Should call Dog's speak
local name = myDog:getName()  -- Should call inherited Animal's getName
local breed = myDog:getBreed()  -- Should call Dog's getBreed
""",
    )

    updater = create_and_run_updater(project, mock_ingestor)

    animal_qn = f"{project.name}.animal"
    dog_qn = f"{project.name}.dog"
    main_qn = f"{project.name}.main"

    created_functions = [
        c
        for c in mock_ingestor.ensure_node_batch.call_args_list
        if c[0][0] == NodeType.FUNCTION
    ]
    fn_qns = {c[0][1]["qualified_name"] for c in created_functions}

    assert f"{animal_qn}.Animal:new" in fn_qns or f"{animal_qn}.Animal.new" in fn_qns
    assert (
        f"{animal_qn}.Animal:speak" in fn_qns or f"{animal_qn}.Animal.speak" in fn_qns
    )
    assert (
        f"{animal_qn}.Animal:getName" in fn_qns
        or f"{animal_qn}.Animal.getName" in fn_qns
    )

    assert f"{dog_qn}.Dog:new" in fn_qns or f"{dog_qn}.Dog.new" in fn_qns
    assert f"{dog_qn}.Dog:speak" in fn_qns or f"{dog_qn}.Dog.speak" in fn_qns
    assert f"{dog_qn}.Dog:getBreed" in fn_qns or f"{dog_qn}.Dog.getBreed" in fn_qns

    dog_imports = updater.factory.import_processor.import_mapping.get(dog_qn, {})
    assert "Animal" in dog_imports

    main_imports = updater.factory.import_processor.import_mapping.get(main_qn, {})
    assert "Dog" in main_imports


def test_lua_module_pattern(temp_repo: Path, mock_ingestor: MagicMock) -> None:
    """Test Lua module pattern with encapsulation."""
    project = temp_repo / "lua_module_test"
    project.mkdir()

    (project / "calculator.lua").write_text(
        encoding="utf-8",
        data="""
local Calculator = {}

-- Private function (local)
local function validate(x, y)
    if type(x) ~= "number" or type(y) ~= "number" then
        error("Arguments must be numbers")
    end
end

-- Public functions
function Calculator.add(x, y)
    validate(x, y)
    return x + y
end

function Calculator.subtract(x, y)
    validate(x, y)
    return x - y
end

function Calculator.multiply(x, y)
    validate(x, y)
    return x * y
end

-- Another way to define methods
Calculator.divide = function(x, y)
    validate(x, y)
    if y == 0 then
        error("Division by zero")
    end
    return x / y
end

return Calculator
""",
    )

    (project / "main.lua").write_text(
        encoding="utf-8",
        data="""
local calc = require('calculator')

local sum = calc.add(5, 3)
local diff = calc.subtract(10, 4)
local product = calc.multiply(6, 7)
local quotient = calc.divide(20, 5)
""",
    )

    updater = create_and_run_updater(project, mock_ingestor)

    calc_qn = f"{project.name}.calculator"
    main_qn = f"{project.name}.main"

    created_functions = [
        c
        for c in mock_ingestor.ensure_node_batch.call_args_list
        if c[0][0] == NodeType.FUNCTION
    ]
    fn_qns = {c[0][1]["qualified_name"] for c in created_functions}

    assert f"{calc_qn}.Calculator.add" in fn_qns
    assert f"{calc_qn}.Calculator.subtract" in fn_qns
    assert f"{calc_qn}.Calculator.multiply" in fn_qns
    assert f"{calc_qn}.Calculator.divide" in fn_qns

    assert f"{calc_qn}.validate" in fn_qns

    import_map = updater.factory.import_processor.import_mapping.get(main_qn, {})
    assert "calc" in import_map
