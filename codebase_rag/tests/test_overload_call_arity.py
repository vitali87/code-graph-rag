"""Keep C++ and Scala overloads whose parameter lists fit the call (#3048)."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag.editing.rename import rename
from codebase_rag.tests.test_bare_call_unrelated_method import _callees
from codebase_rag.tests.test_cpp_method_overloads import _updater
from codebase_rag.tests.test_rename_op import _index, _write
from evals.cgr_graph import _StatefulIngestor


@pytest.mark.parametrize(
    ("language", "filename", "source", "scope", "short"),
    [
        (
            "tree_sitter_cpp",
            "geo.cpp",
            """int area(int w, int h) { return w * h; }
int area(int side) { return area(side, side); }
int square() { return area(3); }
int rectangle() { return area(2, 4); }
""",
            "geo",
            "area@2",
        ),
        (
            "tree_sitter_scala",
            "Geo.scala",
            """package geo
object Geo {
  def area(w: Int, h: Int): Int = w * h
  def area(side: Int): Int = area(side, side)
  def square(): Int = area(3)
  def rectangle(): Int = area(2, 4)
}
""",
            "Geo.Geo",
            "area@4",
        ),
    ],
)
def test_a_delegating_overload_does_not_call_itself(
    tmp_path: Path, language: str, filename: str, source: str, scope: str, short: str
) -> None:
    pytest.importorskip(language)
    _write(tmp_path, filename, source)
    graph = _index(tmp_path, MagicMock())
    assert _callees(graph, f"{scope}.square") == {f"{scope}.{short}": "exact"}
    for caller in ("rectangle", short):
        assert _callees(graph, f"{scope}.{caller}") == {f"{scope}.area": "exact"}

    report = rename(
        tmp_path,
        lambda query, params: graph.fetch_all(query, dict(params or {})),
        graph.project,
        f"{graph.project}.{scope}.{short}",
        "single",
        allow_heuristic=True,
    )
    assert report.applied, report.message
    assert (tmp_path / filename).read_text() == source.replace(
        "area(3)", "single(3)"
    ).replace("area(int side)", "single(int side)").replace(
        "area(side: Int)", "single(side: Int)"
    )


def test_cpp_member_defaults_live_on_the_declaration(tmp_path: Path) -> None:
    pytest.importorskip("tree_sitter_cpp")
    _write(
        tmp_path,
        "size.h",
        """class Size {
public:
  int get(int x, int y = 0);
  int get(int a, int b, int c);
};
""",
    )
    _write(
        tmp_path,
        "size.cpp",
        """#include "size.h"
int Size::get(int x, int y) { return x + y; }
int Size::get(int a, int b, int c) { return a + b + c; }
int small(Size &x) { return x.get(1); }
int big(Size &x) { return x.get(1, 2, 3); }
""",
    )
    graph = _index(tmp_path, MagicMock())
    assert _callees(graph, "size.small") == {"size.h.Size.get": "exact"}
    assert _callees(graph, "size.big") == {"size.h.Size.get@4": "exact"}


def test_cpp_variadics_void_and_unknown_pack_size(tmp_path: Path) -> None:
    pytest.importorskip("tree_sitter_cpp")
    _write(
        tmp_path,
        "log.cpp",
        """int send(void) { return 0; }
int send(int n, ...) { return n; }
int empty() { return send(); }
int many() { return send(3, 4, 5); }
template<class... Args> int forward(Args... xs) { return send(xs...); }
""",
    )
    graph = _index(tmp_path, MagicMock())
    assert _callees(graph, "log.empty") == {"log.send": "exact"}
    assert _callees(graph, "log.many") == {"log.send@2": "exact"}
    assert _callees(graph, "log.forward") == {
        "log.send": "overload",
        "log.send@2": "overload",
    }


def test_scala_defaults_varargs_spreads_and_no_fit(tmp_path: Path) -> None:
    pytest.importorskip("tree_sitter_scala")
    _write(
        tmp_path,
        "Log.scala",
        """object Log {
  def write(n: Int, extra: Int = 1): Int = n + extra
  def write(a: String, b: String, xs: String*): Int = 0
  def one(): Int = write(1)
  def two(): Int = write(1, 2)
  def many(): Int = write("a", "b", "c")
  def spread(xs: Seq[String]): Int = write(xs: _*)
  def unknown(): Int = write()
}
""",
    )
    graph = _index(tmp_path, MagicMock())
    assert _callees(graph, "Log.Log.one") == {"Log.Log.write": "exact"}
    assert _callees(graph, "Log.Log.many") == {"Log.Log.write@3": "exact"}
    for caller in ("two", "spread", "unknown"):
        assert _callees(graph, f"Log.Log.{caller}") == {
            "Log.Log.write": "overload",
            "Log.Log.write@3": "overload",
        }


def test_caller_only_sync_keeps_the_header_default(tmp_path: Path) -> None:
    root = tmp_path / "ovl"
    _write(
        root,
        "size.h",
        """class Size {
public:
  int get(int x, int y = 0);
  int get(int a, int b, int c);
};
""",
    )
    _write(
        root,
        "size.cpp",
        """#include "size.h"
int Size::get(int x, int y) { return x + y; }
int Size::get(int a, int b, int c) { return a + b + c; }
""",
    )
    store = _StatefulIngestor()
    for args, expected in (("1", "get"), ("1, 2, 3", "get@4"), ("2", "get")):
        _write(
            root,
            "call.cpp",
            f'#include "size.h"\nint use(Size &x) {{ return x.get({args}); }}\n',
        )
        _updater(store, root).run()
        assert {
            dst
            for _, src, rel, _, dst in store.edges
            if src == "ovl.call.use" and rel == "CALLS"
        } == {f"ovl.size.h.Size.{expected}"}
