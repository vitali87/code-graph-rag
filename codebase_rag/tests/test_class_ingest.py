from pathlib import Path
from unittest.mock import MagicMock

from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.tests.conftest import get_node_names, get_relationships, run_updater
from codebase_rag.types_defs import NodeType


def test_typescript_mixin_inheritance_and_interfaces(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    proj = temp_repo / "ts_mixin_test"
    proj.mkdir()
    (proj / "mixins.ts").write_text(
        """\
interface Printable { print(): void; }
interface Loggable { log(message: string): void; }
interface Serializable { serialize(): string; }
class BaseClass { constructor(public name: string) {} greet(): string { return this.name; } }
function Timestamped<TBase extends new (...args: any[]) => {}>(Base: TBase) {
    return class extends Base { timestamp = Date.now(); };
}
class User extends Timestamped(BaseClass) { constructor(name: string, public email: string) { super(name); } }
class Admin extends User { grantPermission(p: string): void {} }
class Document extends BaseClass implements Serializable, Printable { serialize() { return ""; } print() {} }
""",
        encoding="utf-8",
    )
    run_updater(proj, mock_ingestor, skip_if_missing="typescript")
    inherits = get_relationships(mock_ingestor, "INHERITS")
    assert any(
        c.args[0][2] == f"{proj.name}.mixins.Admin"
        and c.args[2][2] == f"{proj.name}.mixins.User"
        for c in inherits
    )
    interfaces = get_node_names(mock_ingestor, "Interface")
    assert {
        f"{proj.name}.mixins.Printable",
        f"{proj.name}.mixins.Loggable",
        f"{proj.name}.mixins.Serializable",
    } & interfaces


def test_rust_impl_methods_calls_and_inline_modules(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    proj = temp_repo / "rust_impl_test"
    proj.mkdir()
    (proj / "lib.rs").write_text(
        """\
pub struct Point { x: f64, y: f64 }
impl Point {
    pub fn new(x: f64, y: f64) -> Self { Point { x, y } }
    pub fn distance(&self, other: &Point) -> f64 { self.x - other.x }
    pub fn translate(&mut self, dx: f64, dy: f64) { self.x += dx; }
}
pub trait Drawable { fn draw(&self); fn area(&self) -> f64; }
impl Drawable for Point { fn draw(&self) {} fn area(&self) -> f64 { 0.0 } }
pub struct Rectangle { width: f64, height: f64 }
impl Rectangle {
    pub fn new(w: f64, h: f64) -> Self { Rectangle { width: w, height: h } }
    pub fn contains(&self, p: &Point) -> bool { p.x >= 0.0 }
}
impl Drawable for Rectangle { fn draw(&self) {} fn area(&self) -> f64 { self.width * self.height } }
pub fn demo() {
    let p1 = Point::new(0.0, 0.0);
    let p2 = Point::new(3.0, 4.0);
    p1.distance(&p2);
    p1.draw();
    let r = Rectangle::new(10.0, 5.0);
    r.draw();
    r.area();
    r.contains(&p1);
}
""",
        encoding="utf-8",
    )
    (proj / "main.rs").write_text(
        """\
mod utils { pub fn helper() -> i32 { 42 } pub mod nested { pub fn deep() -> i32 { 1 } } }
struct Calculator { value: i32 }
impl Calculator { fn new() -> Calculator { Calculator { value: 0 } } fn add(&mut self, x: i32) { self.value += x; } }
fn main() { let _ = utils::helper(); let _ = utils::nested::deep(); }
""",
        encoding="utf-8",
    )
    run_updater(proj, mock_ingestor, skip_if_missing="rust")
    methods = get_node_names(mock_ingestor, "Method")
    for expected in (
        "lib.Point.new",
        "lib.Point.distance",
        "lib.Point.translate",
        "lib.Point.draw",
        "lib.Point.area",
        "lib.Rectangle.new",
        "lib.Rectangle.contains",
        "lib.Rectangle.draw",
        "lib.Rectangle.area",
    ):
        assert f"{proj.name}.{expected}" in methods, expected
    assert any("Calculator" in m and "new" in m for m in methods)
    assert any("Calculator" in m and "add" in m for m in methods)
    calls = [
        c for c in get_relationships(mock_ingestor, "CALLS") if "lib" in c.args[0][2]
    ]
    assert len(calls) >= 3
    modules = {
        c.args[1].get("name", "")
        for c in mock_ingestor.ensure_node_batch.call_args_list
        if c.args[0] == "Module"
    }
    assert any("main" in name for name in modules)


def test_java_interface_nodes_and_implementations(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    proj = temp_repo / "java_iface_test"
    proj.mkdir()
    (proj / "Animal.java").write_text(
        "package animals; public interface Animal { void makeSound(); }\n"
    )
    (proj / "Flyable.java").write_text(
        "package animals; public interface Flyable { void fly(); }\n"
    )
    (proj / "Dog.java").write_text(
        "package animals; public class Dog implements Animal { public void makeSound() {} }\n"
    )
    (proj / "Duck.java").write_text(
        "package animals; public class Duck implements Animal, Flyable { public void makeSound() {} public void fly() {} }\n"
    )
    run_updater(proj, mock_ingestor, skip_if_missing="java")
    implements = get_relationships(mock_ingestor, "IMPLEMENTS")
    assert any(f"{proj.name}.Dog" in c.args[0][2] for c in implements)
    assert any(f"{proj.name}.Duck" in c.args[0][2] for c in implements)
    assert len(get_node_names(mock_ingestor, "Interface")) >= 2


def test_python_overrides_nested_abstract_multiple_circular_and_edge_cases(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    proj = temp_repo / "py_classes"
    proj.mkdir()
    (proj / "__init__.py").write_text("")
    (proj / "empty.py").write_text("")
    (proj / "comments.py").write_text("# comment only\n")
    (proj / "base.py").write_text(
        """\
from abc import ABC, abstractmethod
class BaseClass:
    def method_a(self): return 1
    def method_b(self): return 2
class MiddleClass(BaseClass):
    def method_a(self): return 3
class DerivedClass(MiddleClass):
    def method_a(self): return 4
    def method_e(self): return 5
class Shape(ABC):
    @abstractmethod
    def area(self): pass
    def describe(self): return "shape"
class Circle(Shape):
    def area(self): return 1
    def describe(self): return "circle"
class OuterClass:
    class InnerClass:
        class DeepNestedClass:
            def deep_method(self): pass
    def outer_method(self): pass
class A(C):
    def m(self): pass
class B(A):
    def m(self): pass
class C(B):
    def m(self): pass
class ClassWith_Underscore:
    def __dunder_method__(self): pass
class Mixin1: pass
class Mixin2: pass
class Multi(BaseClass, Mixin1, Mixin2):
    def handle(self): pass
"""
    )
    run_updater(proj, mock_ingestor, skip_if_missing="python")
    p = proj.name
    overrides = get_relationships(mock_ingestor, "OVERRIDES")
    derived_a = [
        c for c in overrides if c.args[0][2] == f"{p}.base.DerivedClass.method_a"
    ]
    assert len(derived_a) == 1
    assert derived_a[0].args[2][2] == f"{p}.base.MiddleClass.method_a"
    assert not [
        c for c in overrides if c.args[0][2] == f"{p}.base.DerivedClass.method_e"
    ]
    assert len([c for c in overrides if c.args[0][2] == f"{p}.base.Circle.area"]) == 1
    assert (
        len([c for c in overrides if c.args[0][2] == f"{p}.base.Circle.describe"]) == 1
    )

    classes = get_node_names(mock_ingestor, "Class")
    methods = get_node_names(mock_ingestor, "Method")
    assert {
        f"{p}.base.OuterClass",
        f"{p}.base.A",
        f"{p}.base.B",
        f"{p}.base.C",
        f"{p}.base.ClassWith_Underscore",
    } <= classes
    assert f"{p}.base.OuterClass.outer_method" in methods
    assert f"{p}.base.Multi.handle" in methods
    assert any(
        f"{p}.base.Multi" in c.args[0][2]
        for c in get_relationships(mock_ingestor, "INHERITS")
    )


def test_js_class_expressions_cpp_templates_and_go_structs(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # JS class expressions.
    js_proj = temp_repo / "js_expr"
    js_proj.mkdir()
    (js_proj / "expr.js").write_text(
        "const Animal = class { speak() {} };\n"
        "const Dog = class extends Animal { speak() {} fetch() {} };\n"
    )
    js_mock = MagicMock()
    run_updater(js_proj, js_mock, skip_if_missing="javascript")
    assert len(get_node_names(js_mock, "Class")) >= 1
    assert any(
        m.endswith((".speak", ".fetch")) for m in get_node_names(js_mock, "Method")
    )

    # C++ template classes & inheritance.
    cpp_proj = temp_repo / "cpp_tmpl"
    cpp_proj.mkdir()
    (cpp_proj / "t.cpp").write_text(
        "template<typename T> class Container { public: void add(const T& x) {} };\n"
        "template<typename T> class SortedContainer : public Container<T> { public: void addSorted(const T& x) {} };\n"
    )
    cpp_mock = MagicMock()
    run_updater(cpp_proj, cpp_mock, skip_if_missing="cpp")
    assert any("Container" in m for m in get_node_names(cpp_mock, "Method"))
    assert any(
        "Container" in c.args[0][2] or "Container" in c.args[2][2]
        for c in get_relationships(cpp_mock, "INHERITS")
    )

    # Go structs, interfaces, and methods.
    go_proj = temp_repo / "go_structs"
    go_proj.mkdir()
    (go_proj / "models.go").write_text(
        "package models\n"
        "type Animal interface { Speak() string }\n"
        "type Mammal interface { Animal; Breathe() string }\n"
        "type Dog struct { Name string }\n"
        "func (d *Dog) Speak() string { return d.Name }\n"
    )
    run_updater(go_proj, mock_ingestor, skip_if_missing="go")
    assert f"{go_proj.name}.models.Dog.Speak" in get_node_names(mock_ingestor, "Method")
    assert len(get_node_names(mock_ingestor, "Interface")) >= 1
    assert any(
        c.args[0] in ("Class", "Struct")
        and c.args[1]["qualified_name"] == f"{go_proj.name}.models.Dog"
        for c in mock_ingestor.ensure_node_batch.call_args_list
    )


def test_class_ingest_resolution_helpers(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    parsers, queries = load_parsers()
    updater = GraphUpdater(
        ingestor=mock_ingestor, repo_path=temp_repo, parsers=parsers, queries=queries
    )
    dp = updater.factory.definition_processor
    updater.factory.import_processor.import_mapping["test.module"] = {
        "MyClass": "other.module.MyClass",
    }
    assert dp._resolve_to_qn("MyClass", "test.module") == "other.module.MyClass"
    assert (
        dp._resolve_to_qn("UnknownClass", "test.module") == "test.module.UnknownClass"
    )
    assert dp._resolve_to_qn("Local", "my.pkg.sub") == "my.pkg.sub.Local"

    for raw, exp in (
        ("BaseClass", "BaseClass"),
        ("Container<int>", "Container"),
        ("Container<std::vector<int>>", "Container"),
        ("std::vector", "vector"),
        ("std::vector<std::string>", "vector"),
        ("boost::asio::ip::tcp", "tcp"),
    ):
        assert dp._extract_cpp_base_class_name(raw) == exp

    updater.factory.function_registry["my.module.BaseClass"] = NodeType.CLASS
    updater.factory.function_registry["my.module.IInterface"] = NodeType.INTERFACE
    assert dp._get_node_type_for_inheritance("my.module.BaseClass") == "Class"
    assert dp._get_node_type_for_inheritance("my.module.IInterface") == "Interface"
    assert dp._get_node_type_for_inheritance("unknown.SomeClass") == "Class"


_MIXIN_SOURCE = (
    "class Base {}\n"
    "function Timestamped(B) { return class extends B {}; }\n"
    "function Activatable(B) { return class extends B {}; }\n"
    "class User extends Timestamped(Activatable(Base)) {}\n"
)


def test_a_mixin_call_gives_typescript_the_parents_it_gives_javascript(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # `class User extends Timestamped(Activatable(Base))`: JavaScript reads
    # the classes among the mixin call's arguments as the parents. TypeScript
    # wraps the same expression in an `extends_clause`, which once read only
    # a plain name there and left User with no parent at all.
    project = temp_repo / "mixed"
    project.mkdir()
    (project / "a.js").write_text(_MIXIN_SOURCE, encoding="utf-8")
    (project / "b.ts").write_text(_MIXIN_SOURCE, encoding="utf-8")
    run_updater(project, mock_ingestor, skip_if_missing="typescript")

    inherits = {
        (str(call.args[0][2]), str(call.args[2][2]))
        for call in get_relationships(mock_ingestor, "INHERITS")
        if str(call.args[0][2]).endswith(".User")
    }

    assert inherits == {
        ("mixed.a.User", "mixed.a.Base"),
        ("mixed.b.User", "mixed.b.Base"),
    }
