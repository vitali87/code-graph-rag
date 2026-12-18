"""Loop variables carry the iterable's element type inside the body (#3158)."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag import graph_updater as gu
from codebase_rag.tests.test_rename_op import _index, _write


def _renders(root: Path) -> set[tuple[int, str, str]]:
    graph = _index(root, MagicMock())
    return {
        (p["line"], dst.split(".")[-2], p["resolution"])
        for _, rel, dst, p in graph.edges
        if rel == "CALLS" and dst.split(".")[-1].split("(")[0].lower() == "render"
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
