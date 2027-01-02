"""Substitute class type arguments at the call site, not on the declaration (#3151)."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag import graph_updater as gu
from codebase_rag.parsers import receiver_scopes
from codebase_rag.tests.test_rename_op import _index, _write
from codebase_rag.tests.time_bounds import cpu_time

SOURCES = {
    "demo.ts": """class Widget { render(): string {return "w";} }
class Other { render(): string {return "o";} }
class Box<T> { constructor(private item:T) {} get():T {return this.item;} }
class WidgetBox extends Box<Widget> {}
export function chained(b:Box<Widget>) {return b.get().render();}
export function local(b:Box<Widget>) {const w=b.get(); return w.render();}
export function sub(b:WidgetBox) {return b.get().render();}
export function second(b:Box<Other>) {return b.get().render();}
""",
    "demo.py": """from typing import Generic, TypeVar
T = TypeVar("T")
class Widget:
    def render(self) -> str: return "w"
class Other:
    def render(self) -> str: return "o"
class Box(Generic[T]):
    def __init__(self, item: T) -> None: self.item = item
    def get(self) -> T: return self.item
    def size(self) -> int: return 1
class WidgetBox(Box[Widget]): pass
def chained(b: Box[Widget]): return b.get().render()
def local(b: Box[Widget]):
    w = b.get()
    return w.render()
def sub(b: WidgetBox): return b.get().render()
def second(b: Box[Other]): return b.get().render()
def create():
    b = Box[Widget](Widget())
    return b.get().render()
def size(b: Box[Widget]): return b.size()
class Crate:
    def get(self) -> int: return 0
""",
    "Demo.java": """class Widget { String render(){return "w";} }
class Other { String render(){return "o";} }
class Box<T> { T item; T get(){return item;} }
class WidgetBox extends Box<Widget> {}
class Demo {
    String chained(Box<Widget> b) {return b.get().render();}
    String local(Box<Widget> b) {var w = b.get(); return w.render();}
    String declared(Box<Widget> b) {Widget w = b.get(); return w.render();}
    String sub(WidgetBox b) {return b.get().render();}
    String second(Box<Other> b) {return b.get().render();}
}
""",
    "Demo.cs": """class Widget { public string Render() => "w"; }
class Other { public string Render() => "o"; }
class Box<T> { private T item; public T Get() => item; }
class WidgetBox : Box<Widget> {}
class Demo {
    string Chained(Box<Widget> b) {return b.Get().Render();}
    string Local(Box<Widget> b) {var w = b.Get(); return w.Render();}
    string Sub(WidgetBox b) {return b.Get().Render();}
    string Second(Box<Other> b) {return b.Get().Render();}
}
""",
    "demo.dart": """class Widget { String render() => "w"; }
class Other { String render() => "o"; }
class Box<T> { late T item; T getValue() => item; }
class WidgetBox extends Box<Widget> {}
String chained(Box<Widget> b) => b.getValue().render();
String local(Box<Widget> b) {final w = b.getValue(); return w.render();}
String sub(WidgetBox b) => b.getValue().render();
String second(Box<Other> b) => b.getValue().render();
""",
    "src/lib.rs": """pub struct Widget;
impl Widget { pub fn render(&self) -> u32 {1} }
pub struct Other;
impl Other { pub fn render(&self) -> u32 {2} }
pub struct Holder<T> {item:T}
impl<T> Holder<T> {pub fn get(&self) -> &T {&self.item}}
pub fn chained(b: &Holder<Widget>) -> u32 {b.get().render()}
pub fn local(b: &Holder<Widget>) -> u32 {let w = b.get(); w.render()}
pub fn second(b: &Holder<Other>) -> u32 {b.get().render()}
""",
    "box/demo.go": """package box

type Widget struct{}
func (w Widget) Render() string {return "w"}
type Other struct{}
func (o Other) Render() string {return "o"}
type Box[T any] struct{ item T }
func (b *Box[T]) Get() T { return b.item }
func Chained(b *Box[Widget]) string {return b.Get().Render()}
func Local(b *Box[Widget]) string { w := b.Get(); return w.Render() }
func Second(b *Box[Other]) string {return b.Get().Render()}
""",
}


@pytest.mark.parametrize(("filename", "source"), SOURCES.items(), ids=list(SOURCES))
def test_specialized_receivers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, filename: str, source: str
) -> None:
    monkeypatch.setattr(gu.settings, "GO_FRONTEND", cs.GoFrontend.TREESITTER)
    root = tmp_path / "project"
    _write(root, filename, source)
    if filename.endswith(".go"):
        _write(root, "go.mod", "module test\n\ngo 1.22\n")
    if filename.endswith(".rs"):
        _write(
            root,
            "Cargo.toml",
            '[package]\nname="demo"\nversion="0.1.0"\nedition="2021"\n',
        )
    graph = _index(root, MagicMock())
    actual = {
        (src.split("(")[0].split(".")[-1].lower(), dst.split(".")[-2], p["resolution"])
        for src, rel, dst, p in graph.edges
        if rel == "CALLS" and dst.split(".")[-1].split("(")[0].lower() == "render"
    }
    expected = {
        ("chained", "Widget", "exact"),
        ("local", "Widget", "exact"),
        ("second", "Other", "exact"),
    }
    if "WidgetBox" in source:
        expected.add(("sub", "Widget", "exact"))
    if filename.endswith(".java"):
        expected.add(("declared", "Widget", "exact"))
    if filename.endswith(".py"):
        expected.add(("create", "Widget", "exact"))
    assert actual == expected


def test_python_parameterized_constructor_and_regular_method(tmp_path: Path) -> None:
    _write(tmp_path, "demo.py", SOURCES["demo.py"])
    graph = _index(tmp_path, MagicMock())
    targets = {
        (src.split(".")[-1], rel, dst.split(".demo.")[-1])
        for src, rel, dst, _ in graph.edges
    }
    assert {
        ("create", "INSTANTIATES", "Box"),
        ("create", "CALLS", "Box.__init__"),
        ("create", "CALLS", "Box.get"),
        ("size", "CALLS", "Box.size"),
    } <= targets


def test_pep695_constructor_and_rebound_result(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "demo.py",
        """
class Widget:
    def render(self): pass
class Other:
    def render(self): pass
class Pair[K,V]:
    def __init__(self, x: K, y: V): self.y = y
    def get(self) -> V: return self.y
class Crate:
    def get(self): pass
def use():
    b = Pair[Other, Widget](Other(), Widget())
    b.get().render()
""",
    )
    graph = _index(tmp_path, MagicMock())
    assert {
        (rel, dst.split(".demo.")[-1])
        for src, rel, dst, _ in graph.edges
        if src.endswith(".use")
    } >= {
        ("INSTANTIATES", "Pair"),
        ("CALLS", "Pair.__init__"),
        ("CALLS", "Pair.get"),
        ("CALLS", "Widget.render"),
    }


def test_independent_java_declarations_and_argument_overloads(tmp_path: Path) -> None:
    for name, source in {
        "Box": "class Box<T> { T item; T get(){return item;} }",
        "Widget": "class Widget { void render(int x){} void render(String x){} }",
        "Demo": "class Demo { void run(Box<Widget> b){b.get().render(1);} }",
    }.items():
        _write(tmp_path, f"p/{name}.java", f"package p;\n{source}\n")
    graph = _index(tmp_path, MagicMock())
    assert {
        dst.rsplit(".Widget.", 1)[-1]
        for _, rel, dst, _ in graph.edges
        if rel == "CALLS" and ".render(" in dst
    } == {"render(int)"}


def test_method_type_parameter_shadows_owner(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "demo.ts",
        """
class Widget {render(){}}
class Other {render(){}}
class Box<T> { get<T>(item:T):T { return item; } }
export function run(b:Box<Widget>, o:Other){ b.get(o).render(); }
""",
    )
    graph = _index(tmp_path, MagicMock())
    assert not any(
        rel == "CALLS" and dst.endswith(".Widget.render")
        for _, rel, dst, _ in graph.edges
    )


def test_go_unbound_type_argument_is_not_a_project_class(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(gu.settings, "GO_FRONTEND", cs.GoFrontend.TREESITTER)
    _write(tmp_path, "go.mod", "module test\n\ngo 1.22\n")
    _write(
        tmp_path,
        "main.go",
        """package test
type Other struct{}
func (Other) Render() {}
type Box[T any] struct{v T}
func (b Box[V]) Get() V {return b.v}
func Run[T interface{ Render() }](b Box[T]) { w := b.Get(); w.Render() }
""",
    )
    graph = _index(tmp_path, MagicMock())
    assert not any(
        rel == "CALLS" and dst.endswith("Other.Render")
        for _, rel, dst, _ in graph.edges
    )


def test_explicit_java_type_outweighs_unbound_return(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "Demo.java",
        """class Widget { void render(){} }
class Other { void render(){} }
class Factory { <T> T create() { return null; } }
class Demo { void run(Factory f) { Widget w = f.create(); w.render(); } }
""",
    )
    graph = _index(tmp_path, MagicMock())
    assert any(
        rel == "CALLS"
        and dst.endswith("Widget.render()")
        and p["resolution"] == "exact"
        for _, rel, dst, p in graph.edges
    )


def test_specialized_locals_stay_in_their_blocks(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "demo.ts",
        """
class Widget { render() {} }
class Other { render() {} }
class Pair<K,V> { constructor(private v:V) {} get(): V { return this.v; } }
function run() {
    { const b:Pair<Other,Widget> = new Pair(new Widget()); const w = b.get(); w.render(); }
    { const b:Pair<Widget,Other> = new Pair(new Other()); const w = b.get(); w.render(); }
}
""",
    )
    graph = _index(tmp_path, MagicMock())
    assert {
        (p["line"], dst.split(".")[-2], p["resolution"])
        for _, rel, dst, p in graph.edges
        if rel == "CALLS" and dst.endswith(".render")
    } == {(6, "Widget", "exact"), (7, "Other", "exact")}


def _renders(root: Path, filename: str, source: str) -> set[tuple[str, str]]:
    """The classes whose `render` each function calls exactly."""
    _write(root, filename, source)
    graph = _index(root, MagicMock())
    return {
        (src.split("(")[0].split(".")[-1], dst.split("(")[0].split(".")[-2])
        for src, rel, dst, p in graph.edges
        if rel == "CALLS"
        and dst.split("(")[0].split(".")[-1].lower() == "render"
        and p["resolution"] == "exact"
    }


TWO = """
class Widget { render() {} }
class Other { render() {} }
class T { render() {} }
class Box<T> { constructor(private item: T) {} get(): T { return this.item; } }
"""


def test_a_type_parameter_of_the_caller_is_no_class(tmp_path: Path) -> None:
    assert _renders(
        tmp_path,
        "demo.ts",
        TWO
        + """
function named(b: Box<Widget>) { b.get().render(); }
function open<T>(b: Box<T>) { b.get().render(); }
class Holder<T> { hold(b: Box<T>) { b.get().render(); } }
class Sub<T> extends Box<T> {}
function raw(b: Sub) { b.get().render(); }
""",
    ) == {("named", "Widget")}


def test_an_impl_names_the_structs_parameters_by_position(tmp_path: Path) -> None:
    _write(tmp_path, "Cargo.toml", '[package]\nname="demo"\nversion="0.1.0"\n')
    assert _renders(
        tmp_path,
        "src/lib.rs",
        """pub struct Widget;
impl Widget { pub fn render(&self) {} }
pub struct Other;
impl Other { pub fn render(&self) {} }
impl<A, B> Pair<B, A> { pub fn get(&self) -> &A { &self.b } }
pub struct Pair<K, V> { a: K, b: V }
impl Pair<Other, Widget> { pub fn own(&self) -> &Other { &self.a } }
pub fn second(p: &Pair<Other, Widget>) { p.get().render() }
pub fn first(p: &Pair<Widget, Other>) { p.get().render() }
""",
    ) == {("second", "Widget"), ("first", "Other")}


def test_an_assignment_lasts_as_long_as_its_variable(tmp_path: Path) -> None:
    assert _renders(
        tmp_path,
        "demo.ts",
        TWO
        + """
function block(a: Box<Widget>, b: Box<Other>) {
    let w = a.get(); { w = b.get(); } w.render();
}
function maybe(a: Box<Widget>, b: Box<Other>, c: boolean) {
    let w = a.get(); if (c) { w = b.get(); } w.render();
}
function branch(a: Box<Widget>, b: Box<Other>, c: boolean) {
    let w = a.get(); if (c) { w = b.get(); w.render(); }
}
function inner(a: Box<Widget>, b: Box<Other>) {
    const w = a.get(); { const w = b.get(); } w.render();
}
function hoisted(b: Box<Other>) { { var w = b.get(); } w.render(); }
function callback(b: Box<Widget>, xs: any) { xs.each(b => b.get().render()); }
""",
    ) == {
        ("block", "Other"),
        ("branch", "Other"),
        ("inner", "Widget"),
        ("hoisted", "Other"),
    }


def test_python_names_outlive_the_block_they_are_written_in(tmp_path: Path) -> None:
    assert _renders(
        tmp_path,
        "demo.py",
        """from typing import Generic, TypeVar
K = TypeVar("K")
class Widget:
    def render(self): ...
class Other:
    def render(self): ...
class Box(Generic[K]):
    def get(self) -> K: ...
def held(a: Box[Widget], lock):
    with lock:
        w = a.get()
    w.render()
def either(a: Box[Widget], b: Box[Other], c):
    if c:
        w = a.get()
    else:
        w = b.get()
    w.render()
""",
    ) == {("held", "Widget")}


@pytest.mark.parametrize(
    ("filename", "source"),
    [
        (
            "Demo.java",
            """class Widget { void render(){} }
class Other { void render(){} }
class Pair<K,V> { K get(){return null;} }
class Outer {
    static class Pair<K,V> { V get(){return null;} }
    void inner(Pair<Other,Widget> p) { p.get().render(); }
}
class Demo {
    void named(Outer.Pair<Other,Widget> p) { p.get().render(); }
    void top(Pair<Widget,Other> p) { p.get().render(); }
}
""",
        ),
        (
            "Demo.cs",
            """namespace Shop.Core;
class Widget { public void render(){} }
class Other { public void render(){} }
class Pair<K,V> { public K get() => default; }
class Outer {
    public class Pair<K,V> { public V get() => default; }
    void inner(Pair<Other,Widget> p) { p.get().render(); }
}
class Demo {
    void named(Outer.Pair<Other,Widget> p) { p.get().render(); }
    void top(Pair<Widget,Other> p) { p.get().render(); }
}
""",
        ),
    ],
)
def test_a_nested_class_has_its_own_returns(
    tmp_path: Path, filename: str, source: str
) -> None:
    assert _renders(tmp_path, filename, source) == {
        ("inner", "Widget"),
        ("named", "Widget"),
        ("top", "Widget"),
    }


def test_a_long_base_name_is_read_once() -> None:
    header = "A" * 200_000
    with cpu_time() as spent:
        assert list(receiver_scopes.applied(f"({header}, {header}<")) == []
        assert spent() < 5
