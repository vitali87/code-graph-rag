"""Loop variables carry the iterable's element type inside the body (#3158)."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag import graph_updater as gu
from codebase_rag.tests.test_rename_op import _index, _write


def _calls(root: Path) -> set[tuple[int, str, str]]:
    return {
        (p["line"], dst, p["resolution"])
        for _, rel, dst, p in _index(root, MagicMock()).edges
        if rel == "CALLS"
    }


def _renders(root: Path) -> set[tuple[int, str, str]]:
    return {
        (line, dst.split(".")[-2], kind)
        for line, dst, kind in _calls(root)
        if dst.split(".")[-1].split("(")[0].lower() == "render"
    }


def test_dart_for_in_bindings_and_sibling_scopes(tmp_path: Path) -> None:
    root = tmp_path / "project"
    _write(
        root,
        "lib/api.dart",
        """class Widget { void render() {} }
class Other { void render() {} }
class Routes { List<Widget> load() => []; }
""",
    )
    _write(
        root,
        "lib/app.dart",
        """import 'api.dart';
class Router {
    final _routes = Routes();
    final List<Widget> entries = [];
    Iterable<Widget> get widgets => entries;
    void run(Set<Widget> values, List<Other> others) {
        for (Widget w in values) w.render();
        for (final w in entries) w.render();
        for (var w in _routes.load()) { w.render(); }
        for (var w in widgets) { w.render(); }
        for (final w in others) w.render();
        for (final w in values) w.render();
    }
}
List<Widget> loadAll() => [];
void local(List<Widget> items) {
    final Iterable<Widget> copy = items;
    for (final w in copy) w.render();
    for (final w in loadAll()) w.render();
}
""",
    )
    assert _renders(root) == {
        (n, "Other" if n == 11 else "Widget", "exact")
        for n in (7, 8, 9, 10, 11, 12, 18, 19)
    }


def test_java_var_loops_on_arrays_collections_fields_and_locals(tmp_path: Path) -> None:
    root = tmp_path / "project"
    _write(
        root,
        "p/Loops.java",
        """package p;
import java.util.*;
class Widget { void render(){} }
class Other { void render(){} }
class Loops {
    List<Widget> entries;
    void run(Widget[] arr, Collection<Other> others, Set<Widget> many, Iterable<Widget> all) {
        List<Widget> local = entries;
        for (var w : arr) w.render();
        for (var w : entries) w.render();
        for (var w : local) w.render();
        for (var w : others) w.render();
        for (var w : many) w.render();
        for (var w : all) w.render();
        for (Widget w : arr) w.render();
    }
}
""",
    )
    assert _renders(root) == {
        (n, "Other" if n == 12 else "Widget", "exact") for n in range(9, 16)
    }


def test_go_pointer_to_array_map_keys_and_slice_elements(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(gu.settings, "GO_FRONTEND", cs.GoFrontend.TREESITTER)
    root = tmp_path / "project"
    _write(root, "go.mod", "module lm\n\ngo 1.22\n")
    _write(
        root,
        "loops.go",
        """package lm
type Widget struct{}
func (w Widget) Render() {}
type Other struct{}
func (o Other) Render() {}
func run(arr *[2]Widget, items []*Widget, m map[Other]Widget) {
    for _, w := range arr {w.Render()}
    for _, w := range items {w.Render()}
    for k,w := range m {
        k.Render()
        w.Render()
    }
}
""",
    )
    assert _renders(root) == {
        (n, "Other" if n == 10 else "Widget", "exact") for n in (7, 8, 10, 11)
    }


def test_java_var_map_entries_retain_key_and_value_types(tmp_path: Path) -> None:
    root = tmp_path / "project"
    _write(
        root,
        "p/Loops.java",
        """package p;
class Widget { void render(){} }
class Other { void render(){} }
class Loops {
    void run(java.util.Map<Other, Widget> entries) {
        for (var e : entries.entrySet()) {
            e.getValue().render();
            e.getKey().render();
        }
    }
}
""",
    )
    assert _renders(root) == {(7, "Widget", "exact"), (8, "Other", "exact")}


def test_dart_untyped_parameter_hides_an_iterable_field(tmp_path: Path) -> None:
    root = tmp_path / "project"
    _write(
        root,
        "lib/api.dart",
        """class Widget { void render() {} }
class Other { void render() {} }
class View {
    final List<Widget> entries = [];
    void run(dynamic entries) {
        for (var item in entries) item.render();
    }
}
""",
    )
    assert not _renders(root)


_DART_API = """class Widget { void render() {} }
class Other { void render() {} }
class Routes { List<Widget> load() => []; List<Other> get rest => []; }
"""


def test_dart_loop_variables_give_way_to_a_nearer_declaration(tmp_path: Path) -> None:
    root = tmp_path / "project"
    _write(root, "lib/api.dart", _DART_API)
    _write(
        root,
        "lib/app.dart",
        """import 'api.dart';
void run(List<Widget> widgets, List<List<Other>> groups) {
    for (final w in widgets) { { final w = Other(); w.render(); } w.render(); }
    for (final w in widgets) { final w = Other(); w.render(); }
    for (final w in widgets) { groups.forEach((w) => w.render()); }
    for (List<Other> widgets in groups) for (final w in widgets) w.render();
    for (final w in widgets) w.render();
    final all = (List<Other> widgets) { for (final w in widgets) w.render(); };
    final drawn = [for (final w in widgets) w.render()];
}
""",
    )
    assert _renders(root) >= {
        (3, "Other", "exact"),
        (3, "Widget", "exact"),
        (4, "Other", "exact"),
        (6, "Other", "exact"),
        (7, "Widget", "exact"),
        (8, "Other", "exact"),
        (9, "Widget", "exact"),
    }
    exact = [(line, owner) for line, owner, kind in _renders(root) if kind == "exact"]
    assert (4, "Widget") not in exact
    assert not [line for line, _ in exact if line == 5]


def test_dart_loop_reads_only_chains_that_end_at_the_typed_member(
    tmp_path: Path,
) -> None:
    root = tmp_path / "project"
    _write(root, "lib/api.dart", _DART_API)
    _write(
        root,
        "lib/app.dart",
        """import 'api.dart';
class View {
    final Routes routes = Routes();
    final List<Widget> entries = [];
    void run({required dynamic entries}) {
        for (var w in routes.load()) w.render();
        for (var w in routes.load().map((x) => Other())) w.render();
        for (var w in routes.rest) w.render();
        for (var w in this.entries) w.render();
        for (var w in entries) w.render();
    }
}
class T { void render() {} }
class Box<T extends Widget> {
    final List<T> held = [];
    void run() { for (var w in held) w.render(); }
}
class Bag<T> {
    final List<T> held = [];
    void run() { for (var w in held) w.render(); }
}
""",
    )
    exact = {(line, owner) for line, owner, kind in _renders(root) if kind == "exact"}
    assert exact == {(6, "Widget"), (8, "Other"), (9, "Widget"), (16, "Widget")}


def test_java_var_loops_follow_scopes_overloads_and_dimensions(tmp_path: Path) -> None:
    root = tmp_path / "project"
    _write(
        root,
        "p/Loops.java",
        """package p;
import java.util.*;
class Widget { void render(){} }
class Other { void render(){} }
class Loops {
    List<Widget> items;
    List<Widget> load() { return items; }
    List<Other> load(int n) { return null; }
    void use(int one) {}
    void use(int[] row) {}
    void run(List<List<Other>> groups, int[][] rows, List<Widget> arrays[]) {
        for (var w : load()) w.render();
        for (var w : load(1)) w.render();
        for (List<Other> items : groups) { for (var x : items) x.render(); }
        for (var x : this.items) x.render();
        for (var row : rows) use(row);
        for (var w : arrays) w.render();
    }
}
""",
    )
    calls = _calls(root)
    assert {
        (line, dst.split(".")[-2])
        for line, dst, kind in calls
        if ".render" in dst and kind == "exact"
    } == {(12, "Widget"), (13, "Other"), (14, "Other"), (15, "Widget")}
    assert [dst.rpartition(".")[2] for line, dst, _ in calls if line == 16] == [
        "use(int[])"
    ]


@pytest.mark.parametrize(
    ("project", "folder"),
    [("shop", "lib"), ("my-shop", "lib"), ("3shop", "lib"), ("shop", "my-lib")],
)
def test_python_element_types_do_not_depend_on_the_folder_name(
    tmp_path: Path, project: str, folder: str
) -> None:
    # The element of `self.items` is stored as a qualified name, which starts
    # with the folders' names, and those need not be Python identifiers (#4360).
    root = tmp_path / project
    _write(
        root,
        f"{folder}/loops.py",
        """class Widget:
    def render(self): pass
class Other:
    def render(self): pass
class Page:
    def __init__(self):
        self.items: list[Widget] = [Widget()]
    def run(self):
        for w in self.items:
            w.render()
        [w.render() for w in self.items]
        for _, w in enumerate(self.items):
            w.render()
        next(iter(self.items)).render()
""",
    )
    assert _renders(root) == {(n, "Widget", "exact") for n in (10, 11, 13, 14)}
