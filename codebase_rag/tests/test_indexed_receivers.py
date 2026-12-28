"""Calls on declared collection elements must not bind to the caller (#3013)."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag import graph_updater as gu
from codebase_rag.tests.test_rename_op import _index, _write

COMPOSITES = {
    "tree.ts": """
export abstract class Node { abstract render():void; }
export class Group extends Node {children: Node[]=[]; render(){this.children[0].render();}}
export class Leaf extends Node {render() {}}
""",
    "tree.py": """
class Node:
    def render(self): pass
class Group(Node):
    def __init__(self):
        self.children: list[Node] = []
    def render(self):
        self.children[0].render()
class Leaf(Node):
    def render(self): pass
""",
    "Tree.java": """
package demo;
abstract class Node { abstract void render(); }
class Group extends Node { Node[] children; void render() { children[0].render(); } }
class Leaf extends Node {void render() {}}
""",
    "Tree.cs": """
using System.Collections.Generic;
namespace Demo;
abstract class Node { public abstract void Render(); }
class Group : Node { Node[] _children;
    List<Node> _list;
    public override void Render() { _children[0].Render();
        _list[1].Render(); } }
class Leaf : Node {public override void Render() {}}
""",
    "tree.dart": """
abstract class Node { void render(); }
class Group extends Node { List<Node> children=[]; void render(){children[0].render();} }
class Leaf extends Node { void render(){} }
""",
    "tree.go": """
package tree
type Node interface { Render() }
type Group struct { children []Node }
func (g Group) Render() { g.children[0].Render() }
type Leaf struct {}
func (l Leaf) Render() {}
""",
    "tree.cpp": """
#include <vector>
struct Node { virtual void Render()=0; };
struct Group:Node { std::vector<Node*> children_; Node* arr_[4]; void Render() override {
 children_[0]->Render();
 arr_[0]->Render();
} };
struct Leaf:Node {void Render() override {}};
""",
    "tree.rs": """
trait Node { fn render(&self); }
struct Group { children: Vec<Box<dyn Node>> }
impl Node for Group { fn render(&self) { self.children[0].render(); } }
struct Leaf;
impl Node for Leaf { fn render(&self) {} }
""",
}


@pytest.mark.parametrize(
    ("filename", "source"), COMPOSITES.items(), ids=list(COMPOSITES)
)
def test_indexed_children(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, filename: str, source: str
) -> None:
    monkeypatch.setattr(gu.settings, "GO_FRONTEND", cs.GoFrontend.TREESITTER)
    root = tmp_path / "project"
    _write(root, filename, source)
    if filename.endswith(".go"):
        _write(root, "go.mod", "module example.com/tree\n\ngo 1.22\n")
    if filename.endswith(".rs"):
        _write(
            root,
            "Cargo.toml",
            '[package]\nname="tree"\nversion="0.1.0"\nedition="2021"\n',
        )
    graph = _index(root, MagicMock())
    calls = [
        (dst.lower().split(".")[-2], p["resolution"])
        for src, rel, dst, p in graph.edges
        if rel == "CALLS" and ".Group." in src and "render" in dst.lower()
    ]
    count = 2 if filename.endswith((".cpp", ".cs")) else 1
    if filename.endswith(".go"):
        assert ("leaf", "heuristic") in calls
        calls = [call for call in calls if call[0] != "leaf"]
    assert calls == [("node", "exact")] * count


def test_array_parameters_and_literal_loops(tmp_path: Path) -> None:
    root = tmp_path / "project"
    _write(
        root,
        "models.ts",
        "export class Repo { find() {} }\nexport class Cache { find() {} }",
    )
    _write(
        root,
        "app.ts",
        """
import {Repo, Cache} from './models';
export function direct(repos: Repo[]) { for(const r of repos) r.find() }
export function applied(repos: Array<Repo>) { for(const r of repos) r.find() }
export function frozen(repos: ReadonlyArray<Repo>) { for(const r of repos) r.find() }
export function local() { const repos = [new Repo(), new Repo()]; for(const r of repos) r.find() }
export function index(repos:Repo[]) {repos[0].find()}
export function genericIndex(repos:Array<Repo>) {repos[0].find()}
export function literalIndex() { const repos = [new Repo()]; repos[0].find() }
export function mixed() {const repos = [new Repo(),new Cache()];for(const r of repos) r.find()}
""",
    )
    graph = _index(root, MagicMock())
    assert {
        (src.split(".")[-1], dst.split(".")[-2])
        for src, rel, dst, p in graph.edges
        if rel == "CALLS" and dst.endswith(".find") and p["resolution"] == "exact"
    } == {
        (name, "Repo")
        for name in (
            "direct",
            "applied",
            "frozen",
            "local",
            "index",
            "genericIndex",
            "literalIndex",
        )
    }


def test_jdk_elements_and_first_party_get(tmp_path: Path) -> None:
    root = tmp_path / "project"
    _write(
        root,
        "Repo.java",
        "package service; public class Repo { public void find(String k) {} public void find() {} }",
    )
    _write(
        root,
        "Box.java",
        "package service; public class Box<T> { public T get() {return null;} }",
    )
    _write(
        root,
        "App.java",
        """
package service;
import java.util.List;
import java.util.Map;
class App {
    void viaBox(Box<Repo> box){box.get().find("box");}
    void viaList(List<Repo> list){list.get(0).find("list");}
    void viaMap(Map<String, Repo> map){map.get("k").find("map");}
    void other(List<String> text){text.get(0).length();}
}
""",
    )
    graph = _index(root, MagicMock())
    assert {
        src.split("(")[0].split(".")[-1]
        for src, rel, dst, p in graph.edges
        if rel == "CALLS"
        and dst.endswith(".Repo.find(String)")
        and p["resolution"] == "exact"
    } == {"viaBox", "viaList", "viaMap"}


def test_shadowed_array_is_not_a_platform_container(tmp_path: Path) -> None:
    root = tmp_path / "project"
    _write(
        root,
        "items.ts",
        """
type Array<T> = { [n: number]: Other, [Symbol.iterator](): Iterator<Other> };
class Box { render() {} }
class Other { render() {} }
function use(items: Array<Box>) {
    for (const x of items) x.render()
    items[0].render()
}
""",
    )
    graph = _index(root, MagicMock())
    assert not any(
        src.endswith(".use")
        and rel == "CALLS"
        and dst.endswith(".Box.render")
        and props["resolution"] == "exact"
        for src, rel, dst, props in graph.edges
    )


def test_field_element_keeps_csharp_overload_resolution(tmp_path: Path) -> None:
    root = tmp_path / "project"
    _write(
        root,
        "Value.cs",
        """
namespace Events;
public abstract class Value {
    public abstract void Render(string format);
    public abstract void Render(int number);
}
""",
    )
    _write(
        root,
        "Sequence.cs",
        """
namespace Events;
public abstract class Sequence : Value {
    readonly Value[] elements;
    public override void Render(string format) {
        elements[0].Render(format);
        this.elements[elements.Length - 1].Render(7);
    }
}
""",
    )
    graph = _index(root, MagicMock())
    assert {
        dst.rsplit(".", 1)[-1]
        for src, rel, dst, props in graph.edges
        if ".Sequence.Render" in src
        and rel == "CALLS"
        and ".Value.Render" in dst
        and props["resolution"] == "exact"
    } == {"Render(string)", "Render(int)"}


def test_unknown_element_is_not_recursion(tmp_path: Path) -> None:
    root = tmp_path / "project"
    _write(
        root,
        "app.cpp",
        """
struct Group { void render(External* children) {
    children[0].render();
} };
""",
    )
    graph = _index(root, MagicMock())
    assert not any(
        src == dst and rel == "CALLS" and src.endswith(".Group.render")
        for src, rel, dst, _ in graph.edges
    )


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


def test_a_hidden_class_gives_an_array_no_element(tmp_path: Path) -> None:
    assert _renders(
        tmp_path,
        "app.js",
        """
class Box { render() {} }
function given(Box) { const items = [new Box()]; items[0].render(); }
function walked(Box) { for (const item of [new Box()]) item.render(); }
function block() {
    { const Box = pick(); const items = [new Box()]; items[0].render(); }
}
function own() { const items = [new Box()]; items[0].render(); }
""",
    ) == {("own", "Box")}


def test_a_local_hides_the_parameter_it_is_named_after(tmp_path: Path) -> None:
    assert _renders(
        tmp_path,
        "app.ts",
        """
class Node { render() {} }
class Leaf { render() {} }
class T { render() {} }
function given(nodes: Node[]) { nodes[0].render(); }
function hidden(nodes: Node[]) { { const nodes = load(); nodes[0].render(); } }
function typed(nodes: Node[]) { { const nodes = [new Leaf()]; nodes[0].render(); } }
function after(nodes: Node[]) { { const nodes = load(); } nodes[0].render(); }
function written(nodes: Node[]) { nodes = load(); nodes[0].render(); }
function open<T>(items: T[]) { items[0].render(); }
function callback(nodes: Node[]) { each(nodes => nodes[0].render()); }
""",
    ) == {
        ("given", "Node"),
        ("typed", "Leaf"),
        ("after", "Node"),
        # A write leaves the annotation the parameter's type.
        ("written", "Node"),
    }


def test_only_java_and_dart_read_a_bare_name_as_a_field(tmp_path: Path) -> None:
    assert (
        _renders(
            tmp_path,
            "app.py",
            """
nodes = load()
class Node:
    def render(self): ...
class Group:
    def __init__(self):
        self.nodes: list[Node] = []
    def run(self):
        nodes[0].render()
""",
        )
        == set()
    )
    java = tmp_path / "java"
    assert _renders(
        java,
        "App.java",
        """class Node { void render() {} }
class Leaf { void render() {} }
class Group {
    Node[] nodes;
    class Inner { Leaf[] nodes; void inner() { nodes[0].render(); } }
    void field() { nodes[0].render(); }
    void hidden() { var nodes = load(); nodes[0].render(); }
    void rest(Object... nodes) { nodes[0].render(); }
}
""",
    ) == {("inner", "Leaf"), ("field", "Node")}


def test_an_indexed_property_reads_its_indexer(tmp_path: Path) -> None:
    assert _renders(
        tmp_path,
        "App.cs",
        """
namespace App;
public class Worker { public void Render() {} }
public class Workers { public Worker this[int at] => null; }
public class Base { protected Workers Held; }
public class Pool : Base {
    public Workers Items { get; set; }
    void Own() { this.Items[0].Render(); }
    void Inherited() { this.Held[0].Render(); }
}
""",
    ) == {("Own", "Worker"), ("Inherited", "Worker")}


def test_an_array_of_a_member_type_calls_the_class_around_it(tmp_path: Path) -> None:
    # Three test classes of commons-lang's builder package each have a
    # `TestObject`; an array of one holds that class's own. The folder's name
    # is in every class's full name, and need not be an identifier.
    root = tmp_path / "my-project"
    names = ("Compare", "Equals", "Hash")
    for name in names:
        _write(
            root,
            f"{name}Test.java",
            f"""
package demo;
class {name}Test {{
    static class TestObject {{ void setA(int a) {{}} }}
    void run() {{
        final TestObject[] made = new TestObject[2];
        made[1].setA(6);
    }}
    void all(TestObject... given) {{ given[0].setA(1); }}
}}
""",
        )
    graph = _index(root, MagicMock())
    calls = {
        (src.partition("(")[0].split(".", 1)[1], dst.split(".", 1)[1])
        for src, rel, dst, p in graph.edges
        if rel == "CALLS" and "setA" in dst and p["resolution"] == "exact"
    }
    assert calls == {
        (
            f"{name}Test.{name}Test.{caller}",
            f"{name}Test.{name}Test.TestObject.setA(int)",
        )
        for name in names
        for caller in ("run", "all")
    }
