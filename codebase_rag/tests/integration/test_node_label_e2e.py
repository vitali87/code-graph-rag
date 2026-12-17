from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from codebase_rag.constants import NodeLabel
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers

if TYPE_CHECKING:
    from codebase_rag.services.graph_service import MemgraphIngestor

pytestmark = [pytest.mark.integration]


PYTHON_CODE = """\
class MyClass:
    def method1(self):
        pass

    def method2(self):
        self.method1()

class AnotherClass(MyClass):
    def override_method(self):
        pass

def standalone_function():
    obj = MyClass()
    obj.method1()
"""

TYPESCRIPT_CODE = """\
interface MyInterface {
    value: number;
    getValue(): number;
}

enum Status {
    Active = "active",
    Inactive = "inactive",
}

type MyType = string | number;

class MyTsClass implements MyInterface {
    value: number = 0;

    getValue(): number {
        return this.value;
    }
}

function createInstance(): MyTsClass {
    return new MyTsClass();
}
"""

JAVASCRIPT_CODE = """\
class MyJsClass {
    constructor() {
        this.value = 0;
    }

    getValue() {
        return this.value;
    }
}

function createInstance() {
    return new MyJsClass();
}

module.exports = { MyJsClass, createInstance };
"""

RUST_CODE = """\
pub struct MyStruct {
    value: i32,
}

impl MyStruct {
    pub fn new() -> Self {
        MyStruct { value: 0 }
    }

    pub fn get_value(&self) -> i32 {
        self.value
    }
}

pub enum Status {
    Active,
    Inactive,
}

pub trait MyTrait {
    fn do_something(&self);
}

impl MyTrait for MyStruct {
    fn do_something(&self) {
        println!("{}", self.value);
    }
}

pub fn standalone_fn() -> MyStruct {
    MyStruct::new()
}
"""

GO_CODE = """\
package main

type MyStruct struct {
    Value int
}

func (m *MyStruct) GetValue() int {
    return m.Value
}

type MyInterface interface {
    DoSomething()
}

func NewMyStruct() *MyStruct {
    return &MyStruct{Value: 0}
}

func main() {
    s := NewMyStruct()
    _ = s.GetValue()
}
"""

SCALA_CODE = """\
class MyScalaClass {
  def getValue: Int = 42
}

trait MyTrait {
  def doSomething(): Unit
}

object MyObject {
  def create(): MyScalaClass = new MyScalaClass()
}

sealed trait Status
case object Active extends Status
case object Inactive extends Status
"""

JAVA_CODE = """\
public class Example {
    private int value;

    public Example() {
        this.value = 0;
    }

    public int getValue() {
        return this.value;
    }
}

interface MyInterface {
    void doSomething();
}

enum Status {
    ACTIVE,
    INACTIVE
}
"""

CPP_CODE = """\
class MyCppClass {
public:
    MyCppClass() : value(0) {}

    int getValue() {
        return value;
    }

private:
    int value;
};

enum Status {
    Active,
    Inactive
};

union DataUnion {
    int intValue;
    float floatValue;
    char charValue;
};

void standaloneFunction() {
    MyCppClass obj;
    obj.getValue();
}
"""

CPP_MODULE_INTERFACE_CODE = """\
export module mymodule;

export int add(int a, int b) {
    return a + b;
}

export class ExportedClass {
public:
    int value;
};
"""

CPP_MODULE_IMPL_CODE = """\
module mymodule;

int multiply(int a, int b) {
    return a * b;
}
"""

PHP_CODE = """\
<?php

class MyPhpClass {
    private $value;

    public function __construct() {
        $this->value = 0;
    }

    public function getValue() {
        return $this->value;
    }
}

interface MyInterface {
    public function doSomething();
}

enum Status {
    case Active;
    case Inactive;
}

function standaloneFunction() {
    $obj = new MyPhpClass();
    return $obj->getValue();
}
"""

LUA_CODE = """\
local MyClass = {}
MyClass.__index = MyClass

function MyClass.new()
    local self = setmetatable({}, MyClass)
    self.value = 0
    return self
end

function MyClass:getValue()
    return self.value
end

local function standaloneFunction()
    local obj = MyClass.new()
    return obj:getValue()
end

return MyClass
"""


def index_project(ingestor: MemgraphIngestor, project_path: Path) -> None:
    parsers, queries = load_parsers()
    updater = GraphUpdater(
        ingestor=ingestor,
        repo_path=project_path,
        parsers=parsers,
        queries=queries,
    )
    updater.run()


def get_node_labels(ingestor: MemgraphIngestor) -> set[str]:
    result = ingestor.fetch_all("MATCH (n) RETURN DISTINCT labels(n) AS labels")
    labels: set[str] = set()
    for row in result:
        for label in row["labels"]:
            labels.add(label)
    return labels


def get_nodes_by_label(ingestor: MemgraphIngestor, label: str) -> list[dict]:
    return ingestor.fetch_all(f"MATCH (n:{label}) RETURN n.name AS name")


def get_relationship_types(ingestor: MemgraphIngestor) -> set[str]:
    result = ingestor.fetch_all("MATCH ()-[r]->() RETURN DISTINCT type(r) AS type")
    return {row["type"] for row in result}


@pytest.fixture
def python_project(tmp_path: Path) -> Path:
    project = tmp_path / "python_project"
    project.mkdir()
    (project / "example.py").write_text(PYTHON_CODE, encoding="utf-8")
    return project


@pytest.fixture
def typescript_project(tmp_path: Path) -> Path:
    project = tmp_path / "typescript_project"
    project.mkdir()
    (project / "example.ts").write_text(TYPESCRIPT_CODE, encoding="utf-8")
    return project


@pytest.fixture
def javascript_project(tmp_path: Path) -> Path:
    project = tmp_path / "javascript_project"
    project.mkdir()
    (project / "example.js").write_text(JAVASCRIPT_CODE, encoding="utf-8")
    return project


@pytest.fixture
def rust_project(tmp_path: Path) -> Path:
    project = tmp_path / "rust_project"
    project.mkdir()
    (project / "example.rs").write_text(RUST_CODE, encoding="utf-8")
    return project


@pytest.fixture
def go_project(tmp_path: Path) -> Path:
    project = tmp_path / "go_project"
    project.mkdir()
    (project / "example.go").write_text(GO_CODE, encoding="utf-8")
    return project


@pytest.fixture
def scala_project(tmp_path: Path) -> Path:
    project = tmp_path / "scala_project"
    project.mkdir()
    (project / "Example.scala").write_text(SCALA_CODE, encoding="utf-8")
    return project


@pytest.fixture
def java_project(tmp_path: Path) -> Path:
    project = tmp_path / "java_project"
    project.mkdir()
    (project / "Example.java").write_text(JAVA_CODE, encoding="utf-8")
    return project


@pytest.fixture
def cpp_project(tmp_path: Path) -> Path:
    project = tmp_path / "cpp_project"
    project.mkdir()
    (project / "example.cpp").write_text(CPP_CODE, encoding="utf-8")
    return project


@pytest.fixture
def cpp_module_interface_project(tmp_path: Path) -> Path:
    project = tmp_path / "cpp_module_interface_project"
    project.mkdir()
    (project / "mymodule.cppm").write_text(CPP_MODULE_INTERFACE_CODE, encoding="utf-8")
    return project


@pytest.fixture
def cpp_module_impl_project(tmp_path: Path) -> Path:
    project = tmp_path / "cpp_module_impl_project"
    project.mkdir()
    (project / "mymodule_impl.cpp").write_text(CPP_MODULE_IMPL_CODE, encoding="utf-8")
    return project


@pytest.fixture
def php_project(tmp_path: Path) -> Path:
    project = tmp_path / "php_project"
    project.mkdir()
    (project / "example.php").write_text(PHP_CODE, encoding="utf-8")
    return project


@pytest.fixture
def lua_project(tmp_path: Path) -> Path:
    project = tmp_path / "lua_project"
    project.mkdir()
    (project / "example.lua").write_text(LUA_CODE, encoding="utf-8")
    return project


def _assert_label_names(
    ingestor: MemgraphIngestor, label: NodeLabel, expected: set[str]
) -> None:
    labels = get_node_labels(ingestor)
    assert label.value in labels, f"{label.value} label missing. Got labels: {labels}"
    names = {n["name"] for n in get_nodes_by_label(ingestor, label.value)}
    assert expected.issubset(names), f"Missing {expected - names} in {names}"


class TestPythonNodeLabels:
    def test_python_node_labels_and_relationships(
        self, memgraph_ingestor: MemgraphIngestor, python_project: Path
    ) -> None:
        index_project(memgraph_ingestor, python_project)

        _assert_label_names(
            memgraph_ingestor, NodeLabel.CLASS, {"MyClass", "AnotherClass"}
        )
        _assert_label_names(
            memgraph_ingestor, NodeLabel.FUNCTION, {"standalone_function"}
        )
        _assert_label_names(memgraph_ingestor, NodeLabel.METHOD, {"method1", "method2"})
        rel_types = get_relationship_types(memgraph_ingestor)
        assert {"DEFINES", "INHERITS"}.issubset(rel_types)


class TestTypeScriptNodeLabels:
    def test_typescript_node_labels_and_defines(
        self, memgraph_ingestor: MemgraphIngestor, typescript_project: Path
    ) -> None:
        index_project(memgraph_ingestor, typescript_project)

        _assert_label_names(memgraph_ingestor, NodeLabel.INTERFACE, {"MyInterface"})
        _assert_label_names(memgraph_ingestor, NodeLabel.ENUM, {"Status"})
        _assert_label_names(memgraph_ingestor, NodeLabel.TYPE, {"MyType"})
        _assert_label_names(memgraph_ingestor, NodeLabel.CLASS, {"MyTsClass"})
        _assert_label_names(memgraph_ingestor, NodeLabel.FUNCTION, {"createInstance"})
        assert "DEFINES" in get_relationship_types(memgraph_ingestor)


class TestJavaScriptNodeLabels:
    def test_javascript_node_labels_and_defines(
        self, memgraph_ingestor: MemgraphIngestor, javascript_project: Path
    ) -> None:
        index_project(memgraph_ingestor, javascript_project)

        _assert_label_names(memgraph_ingestor, NodeLabel.CLASS, {"MyJsClass"})
        _assert_label_names(memgraph_ingestor, NodeLabel.FUNCTION, {"createInstance"})
        assert "DEFINES" in get_relationship_types(memgraph_ingestor)


class TestRustNodeLabels:
    def test_rust_node_labels_and_defines(
        self, memgraph_ingestor: MemgraphIngestor, rust_project: Path
    ) -> None:
        index_project(memgraph_ingestor, rust_project)

        _assert_label_names(memgraph_ingestor, NodeLabel.CLASS, {"MyStruct"})
        _assert_label_names(memgraph_ingestor, NodeLabel.FUNCTION, {"standalone_fn"})
        _assert_label_names(memgraph_ingestor, NodeLabel.ENUM, {"Status"})
        _assert_label_names(memgraph_ingestor, NodeLabel.INTERFACE, {"MyTrait"})
        assert "DEFINES" in get_relationship_types(memgraph_ingestor)


class TestGoNodeLabels:
    def test_go_node_labels_and_defines(
        self, memgraph_ingestor: MemgraphIngestor, go_project: Path
    ) -> None:
        index_project(memgraph_ingestor, go_project)

        _assert_label_names(memgraph_ingestor, NodeLabel.CLASS, {"MyStruct"})
        _assert_label_names(memgraph_ingestor, NodeLabel.INTERFACE, {"MyInterface"})
        _assert_label_names(
            memgraph_ingestor, NodeLabel.FUNCTION, {"NewMyStruct", "main"}
        )
        assert "DEFINES" in get_relationship_types(memgraph_ingestor)


class TestJavaNodeLabels:
    def test_java_node_labels_and_defines(
        self, memgraph_ingestor: MemgraphIngestor, java_project: Path
    ) -> None:
        index_project(memgraph_ingestor, java_project)

        _assert_label_names(memgraph_ingestor, NodeLabel.CLASS, {"Example"})
        _assert_label_names(memgraph_ingestor, NodeLabel.INTERFACE, {"MyInterface"})
        _assert_label_names(memgraph_ingestor, NodeLabel.ENUM, {"Status"})
        assert "DEFINES" in get_relationship_types(memgraph_ingestor)


class TestCppNodeLabels:
    def test_cpp_node_labels_and_defines(
        self, memgraph_ingestor: MemgraphIngestor, cpp_project: Path
    ) -> None:
        index_project(memgraph_ingestor, cpp_project)

        _assert_label_names(memgraph_ingestor, NodeLabel.CLASS, {"MyCppClass"})
        _assert_label_names(memgraph_ingestor, NodeLabel.ENUM, {"Status"})
        _assert_label_names(
            memgraph_ingestor, NodeLabel.FUNCTION, {"standaloneFunction"}
        )
        _assert_label_names(memgraph_ingestor, NodeLabel.UNION, {"DataUnion"})
        assert "DEFINES" in get_relationship_types(memgraph_ingestor)

    def test_cpp_creates_module_interface_and_implementation_nodes(
        self,
        memgraph_ingestor: MemgraphIngestor,
        cpp_module_interface_project: Path,
        cpp_module_impl_project: Path,
    ) -> None:
        index_project(memgraph_ingestor, cpp_module_interface_project)
        _assert_label_names(memgraph_ingestor, NodeLabel.MODULE_INTERFACE, {"mymodule"})

        index_project(memgraph_ingestor, cpp_module_impl_project)
        _assert_label_names(
            memgraph_ingestor, NodeLabel.MODULE_IMPLEMENTATION, {"mymodule_impl"}
        )


class TestPhpNodeLabels:
    def test_php_node_labels_and_defines(
        self, memgraph_ingestor: MemgraphIngestor, php_project: Path
    ) -> None:
        index_project(memgraph_ingestor, php_project)

        _assert_label_names(memgraph_ingestor, NodeLabel.CLASS, {"MyPhpClass"})
        _assert_label_names(memgraph_ingestor, NodeLabel.INTERFACE, {"MyInterface"})
        _assert_label_names(
            memgraph_ingestor, NodeLabel.FUNCTION, {"standaloneFunction"}
        )
        _assert_label_names(memgraph_ingestor, NodeLabel.ENUM, {"Status"})
        assert "DEFINES" in get_relationship_types(memgraph_ingestor)


class TestLuaNodeLabels:
    def test_lua_node_labels_and_defines(
        self, memgraph_ingestor: MemgraphIngestor, lua_project: Path
    ) -> None:
        index_project(memgraph_ingestor, lua_project)

        _assert_label_names(memgraph_ingestor, NodeLabel.FUNCTION, {"new", "getValue"})
        assert "DEFINES" in get_relationship_types(memgraph_ingestor)
