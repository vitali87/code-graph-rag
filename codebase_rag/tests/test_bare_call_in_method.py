"""Bare calls in a method skip non-lexical class scopes (#3337)."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag.editing.rename import rename
from codebase_rag.tests.test_bare_call_unrelated_method import _callees
from codebase_rag.tests.test_rename_op import _index, _write


def test_rename_follows_the_import_but_leaves_the_method_alone(tmp_path: Path) -> None:
    _write(tmp_path, "pkg/__init__.py", "")
    _write(tmp_path, "pkg/nodes.py", 'def is_import(leaf): return leaf == "import"\n')
    lines = """from pkg.nodes import is_import

class Line:
    def is_import(self):
        return is_import("import")
    def explicit(self):
        return self.is_import()
"""
    _write(tmp_path, "pkg/lines.py", lines)
    graph = _index(tmp_path, MagicMock())
    assert _callees(graph, "pkg.lines.Line.is_import") == {
        "pkg.nodes.is_import": "exact"
    }
    assert _callees(graph, "pkg.lines.Line.explicit") == {
        "pkg.lines.Line.is_import": "exact"
    }

    report = rename(
        tmp_path,
        graph.fetch_all,
        graph.project,
        f"{graph.project}.pkg.nodes.is_import",
        "is_import_stmt",
    )
    assert report.applied, report.message
    assert (tmp_path / "pkg/lines.py").read_text() == lines.replace(
        "import is_import", "import is_import_stmt"
    ).replace("return is_import(", "return is_import_stmt(")


def test_python_builtins_and_enclosing_functions_skip_class_members(
    tmp_path: Path,
) -> None:
    _write(
        tmp_path,
        "reader.py",
        """class Reader:
    def getattr(self, obj, key):
        return getattr(obj, key)
    def get(self, obj, key):
        return getattr(obj, key)

def build():
    def render():
        return 1
    class Text:
        def render(self):
            return render()
        def shadow(self, render):
            return render()
    return Text
""",
    )
    graph = _index(tmp_path, MagicMock())
    assert not _callees(graph, "reader.Reader.getattr")
    assert not _callees(graph, "reader.Reader.get")
    assert _callees(graph, "reader.build.Text.render") == {
        "reader.build.render": "exact"
    }
    assert not _callees(graph, "reader.build.Text.shadow")


def test_class_body_and_method_defaults_can_still_call_class_members(
    tmp_path: Path,
) -> None:
    _write(
        tmp_path,
        "defaults.py",
        """class Defaults:
    def create(): return 1
    alias = create()
    def evaluate(self, name=create()): return name
""",
    )
    graph = _index(tmp_path, MagicMock())
    # Check the two exact sites independently. A default runs while the
    # class body is executing, even when the graph also records the method.
    sites = {
        (props["line"], target.removeprefix(f"{graph.project}."), props["resolution"])
        for _, rel, target, props in graph.edges
        if rel == "CALLS"
    }
    assert sites == {
        (3, "defaults.Defaults.create", "exact"),
        (4, "defaults.Defaults.create", "exact"),
    }
    assert _callees(graph, "defaults") == {"defaults.Defaults.create": "exact"}


def test_class_namespace_is_visible_only_after_definition_and_outside_method_bodies(
    tmp_path: Path,
) -> None:
    _write(
        tmp_path,
        "settings.py",
        """def make(): return "global"
class Settings:
    first = make()
    def make(): return "local"
    second = make()
    def get(self, default=make()):
        return make()
    del make
    last = make()
""",
    )
    graph = _index(tmp_path, MagicMock())
    assert {
        (props["line"], target.removeprefix(f"{graph.project}."), props["resolution"])
        for _, rel, target, props in graph.edges
        if rel == "CALLS"
    } == {
        (3, "settings.make", "exact"),
        (5, "settings.Settings.make", "exact"),
        (6, "settings.Settings.make", "exact"),
        (7, "settings.make", "exact"),
        (9, "settings.make", "exact"),
    }


@pytest.mark.parametrize(
    ("filename", "grammar", "source"),
    [
        (
            "view.js",
            "tree_sitter_javascript",
            """
function render(s) { return s; }
class View {
  render() { return render('x'); }
  explicit() { return this.render(); }
}
""",
        ),
        (
            "view.ts",
            "tree_sitter_typescript",
            """
function render(s: string) { return s; }
class View {
  render() { return render('x'); }
  explicit() { return this.render(); }
}
""",
        ),
        (
            "view.php",
            "tree_sitter_php",
            """<?php
function render($s) { return $s; }
class View {
  function render() { return render('x'); }
  function explicit() { return $this->render(); }
}
""",
        ),
    ],
)
def test_only_member_syntax_calls_the_method(
    tmp_path: Path, filename: str, grammar: str, source: str
) -> None:
    pytest.importorskip(grammar)
    _write(tmp_path, filename, source)
    graph = _index(tmp_path, MagicMock())
    assert _callees(graph, "view.View.render") == {"view.render": "exact"}
    assert _callees(graph, "view.View.explicit") == {"view.View.render": "exact"}


def test_a_global_declaration_skips_the_enclosing_functions(tmp_path: Path) -> None:
    # Review of PR 4073.
    pytest.importorskip("tree_sitter_python")
    _write(
        tmp_path,
        "scopes.py",
        """def target(): pass

def outer():
    def target(): pass
    class Box:
        def declared(self):
            global target
            target()
        def inner(self):
            global target
            def nested(): target()
            return nested
        def plain(self): target()
    return Box

def rebinding():
    def target(): pass
    def change():
        nonlocal target
        target()
    return change
""",
    )
    graph = _index(tmp_path, MagicMock())
    box = "scopes.outer.Box"
    assert _callees(graph, f"{box}.declared") == {"scopes.target": "exact"}
    assert _callees(graph, f"{box}.inner.nested") == {"scopes.target": "exact"}
    assert _callees(graph, f"{box}.plain") == {"scopes.outer.target": "exact"}
    assert _callees(graph, "scopes.rebinding.change") == {
        "scopes.rebinding.target": "exact"
    }
