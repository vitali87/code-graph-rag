"""Issue #2769: a Dart call site spans its callee, so `rename` can find it.

tree-sitter-dart has no call-expression node: `dhelper(1)` is an identifier
followed by a `selector(argument_part)`, and the call processor uses that
selector as the call node. The edge's site therefore covered only `(1)`.
`rename` found no name inside it, took it for an aliased call and dropped it:
the plan listed the definition alone, and every applied rename of a Dart
symbol with callers was rolled back for the dangling caller.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag.editing.rename import QueryFn, rename
from codebase_rag.tests.test_rename_op import RecordedGraph, _index, _write
from codebase_rag.types_defs import PropertyParams, ResultRow

DART = """int dhelper(int x) {
  return x + 1;
}

int dcaller() {
  return dhelper(1);
}

class Box {
  int v = 0;

  int grow(int n) {
    v += n;
    return v;
  }

  int twice() {
    grow(2);
    return this.grow(3) + dhelper(4);
  }
}
"""


CHAIN = """int grow(int n) {
  return n;
}

class Box {
  Box grow(int n) {
    return this;
  }
}

int f(int x) {
  return x;
}

class Other {
  int f(int x) {
    return x;
  }
}

void use(Box box, Other other) {
  box.grow(grow(1));
  box.grow(1).grow(2);
  f(other.f(1));
  f(other.f("("));
}
"""


PY = "def helper(x):\n    return x\n\n\ndef caller():\n    return helper(1)\n"


def _fetch(graph: RecordedGraph) -> QueryFn:
    def fetch(query: str, params: PropertyParams | None) -> list[ResultRow]:
        return graph.fetch_all(query, dict(params) if params is not None else None)

    return fetch


@pytest.fixture
def dart_repo(tmp_path: Path) -> tuple[Path, RecordedGraph]:
    root = tmp_path / "dartren"
    _write(root, "dmod.dart", DART)
    _write(root, "pymod.py", PY)
    _write(root, "chain.dart", CHAIN)
    return root, _index(root, MagicMock())


def _call_sites(graph: RecordedGraph, callee_suffix: str) -> set[tuple[int, int, int]]:
    return {
        (int(props["line"]), int(props["col"]), int(props["end_col"]))
        for _src, rel, dst, props in graph.edges
        if rel == "CALLS" and dst.endswith(callee_suffix) and "line" in props
    }


def test_a_dart_function_call_site_starts_at_the_callee(
    dart_repo: tuple[Path, RecordedGraph],
) -> None:
    _root, graph = dart_repo

    assert _call_sites(graph, ".dmod.dhelper") == {(6, 9, 19), (19, 26, 36)}


def test_a_dart_method_call_site_starts_at_the_method_name(
    dart_repo: tuple[Path, RecordedGraph],
) -> None:
    _root, graph = dart_repo

    assert _call_sites(graph, ".dmod.Box.grow") == {(18, 4, 11), (19, 16, 23)}


def test_an_applied_dart_rename_rewrites_the_callers(
    dart_repo: tuple[Path, RecordedGraph],
) -> None:
    root, graph = dart_repo

    report = rename(
        root, _fetch(graph), graph.project, f"{graph.project}.dmod.dhelper", "bump"
    )

    assert report.applied, report.message
    text = (root / "dmod.dart").read_text()
    assert "dhelper" not in text
    assert "return bump(1);" in text
    assert "this.grow(3) + bump(4);" in text


def test_the_dart_definition_is_still_in_the_plan(
    dart_repo: tuple[Path, RecordedGraph],
) -> None:
    root, graph = dart_repo

    report = rename(
        root,
        _fetch(graph),
        graph.project,
        f"{graph.project}.dmod.dhelper",
        "bump",
        dry_run=True,
    )

    assert [s for s in report.sites if s.kind == "definition" and s.line == 1]


def test_dart_null_assertions_keep_the_receiver_and_site(tmp_path: Path) -> None:
    root = tmp_path / "assertions"
    source = """class Repo { String load() => 'user'; }
class Other { String load() => 'other'; }
class Holder {
  Repo? repo;
  String viaField() => repo!.load();
}
class Widget { Holder? holder; }
Repo? provide() => Repo();
String local() { Repo? r = provide(); return r!.load(); }
String param(Repo? r) => r!.load();
String field(Holder widget) => widget.repo!.load();
String chain(Holder? h) => h!.repo!.load();
String nested(Widget? w) => w!.holder!.repo!.load();
String result() => provide()!.load();
String aware(Repo? r) => r?.load() ?? '';
String other(Other? r) => r!.load();
String index(List<Repo?> rs) => rs[0]!.load();
"""
    _write(root, "app.dart", source)
    graph = _index(root, MagicMock())
    assert {
        (src.rsplit(".", 1)[1], dst, props["resolution"])
        for src, rel, dst, props in graph.edges
        if rel == "CALLS" and dst.endswith(".load")
    } == {
        *(
            (name, "assertions.app.Repo.load", "exact")
            for name in (
                "viaField",
                "local",
                "param",
                "field",
                "chain",
                "nested",
                "result",
                "aware",
            )
        ),
        ("other", "assertions.app.Other.load", "exact"),
    }
    for line, start, end in _call_sites(graph, ".Repo.load"):
        assert source.splitlines()[line - 1][start:end] == "load()"


def test_dart_rename_preserves_null_assertions(tmp_path: Path) -> None:
    root = tmp_path / "assertions"
    _write(
        root,
        "app.dart",
        """class Repo { String load() => 'user'; }
class Holder { Repo? repo; }
String call(Holder? holder) => holder!.repo!.load();
""",
    )
    graph = _index(root, MagicMock())
    report = rename(
        root, _fetch(graph), graph.project, "assertions.app.Repo.load", "fetch"
    )
    assert report.applied, report.message
    assert "holder!.repo!.fetch()" in (root / "app.dart").read_text()
