"""Dart property reads and writes select the accessor that runs (#3059)."""

from pathlib import Path
from unittest.mock import MagicMock

from codebase_rag import constants as cs
from codebase_rag.tests.conftest import create_and_run_updater, get_relationships
from codebase_rag.tests.test_incremental_duplicate_variants import (
    _index,
    _touch_after_cache,
    _write,
)
from evals.cgr_graph import _StatefulIngestor

THERMO = """class Thermo {
  int _c = 0;
  int get celsius => _c;
  set celsius(int v) { _c = v; }
  void reset() { celsius = 0; }
  void up() { ++celsius; }
  void explicit(int celsius) { this.celsius = celsius; }
  void local(int celsius) { celsius++; }
}
"""

SITES = """int read(Thermo t) => t.celsius;
void write(Thermo t) { t.celsius = 5; }
void bump(Thermo t) { t.celsius += 1; }
void post(Thermo t) { t.celsius++; }
void pre(Thermo t) { --t.celsius; }
void maybe(Thermo? t) { t?.celsius = 0; }
void cascaded(Thermo t) { t..celsius = 7..celsius += 2; }
void twice(Thermo t) {
  t.celsius = 0;
  t.celsius = t.celsius + 1;
}
"""

GETTER = "Thermo.celsius"
SETTER = "Thermo.celsius@4"


def _references(
    tmp_path: Path, store: MagicMock, source: str
) -> list[tuple[str, str, int, str]]:
    root = tmp_path / "p"
    root.mkdir()
    (root / "app.dart").write_text(source, encoding="utf-8")
    create_and_run_updater(root, store, skip_if_missing=cs.SupportedLanguage.DART)
    return sorted(
        (
            edge.args[0][2].removeprefix("p.app."),
            edge.args[2][2].removeprefix("p.app."),
            edge.kwargs["properties"][cs.KEY_LINE],
            edge.kwargs["properties"][cs.KEY_RESOLUTION],
        )
        for edge in get_relationships(store, cs.RelationshipType.REFERENCES)
    )


def test_writes_updates_and_bare_names_choose_each_accessor_per_site(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    assert _references(tmp_path, mock_ingestor, THERMO + SITES) == sorted(
        [
            ("Thermo.reset", SETTER, 5, "exact"),
            ("Thermo.up", SETTER, 6, "exact"),
            ("Thermo.up", GETTER, 6, "exact"),
            ("Thermo.explicit", SETTER, 7, "exact"),
            ("read", GETTER, 10, "exact"),
            ("write", SETTER, 11, "exact"),
            ("bump", GETTER, 12, "exact"),
            ("bump", SETTER, 12, "exact"),
            ("post", GETTER, 13, "exact"),
            ("post", SETTER, 13, "exact"),
            ("pre", GETTER, 14, "exact"),
            ("pre", SETTER, 14, "exact"),
            ("maybe", SETTER, 15, "exact"),
            ("cascaded", SETTER, 16, "exact"),
            ("cascaded", SETTER, 16, "exact"),
            ("cascaded", GETTER, 16, "exact"),
            ("twice", SETTER, 18, "exact"),
            ("twice", SETTER, 19, "exact"),
            ("twice", GETTER, 19, "exact"),
        ]
    )


def test_write_only_property_and_setter_first_pair(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    source = """class Box {
  int? _v;
  set value(int? x) { _v = x; }
  int? get value => _v;
  set sink(int x) {}
}
class Other { int value = 0; }
void setDefault(Box b) { b.value ??= 5; }
void feed(Box b) { b.sink = 3; }
int? getValue(Box b) => b.value;
void unrelated(Other t) { t.value = 0; }
"""
    assert _references(tmp_path, mock_ingestor, source) == sorted(
        [
            ("setDefault", "Box.value", 8, "exact"),
            ("setDefault", "Box.value@4", 8, "exact"),
            ("feed", "Box.sink", 9, "exact"),
            ("getValue", "Box.value@4", 10, "exact"),
        ]
    )


def test_setter_only_project_keeps_writes_on_incremental_sync(tmp_path: Path) -> None:
    root = tmp_path / "proj"
    caller = "main.dart"
    _write(
        root,
        {
            "sink.dart": "class Sink { set input(int x) {} }\n",
            caller: "import 'sink.dart';\nvoid send(Sink s) { s.input = 1; }\n",
        },
    )
    store = _StatefulIngestor()
    for first in (True, False):
        if not first:
            _touch_after_cache(root / caller, root, "//")
        _index(store, root, force=first)
        assert {
            (edge[1], edge[4])
            for edge in store.keyed_edges
            if edge[2] == cs.RelationshipType.REFERENCES
        } == {("proj.main.send", "proj.sink.Sink.input")}


def test_super_update_and_nested_index_choose_only_their_accessors(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    source = (
        THERMO
        + """class Child extends Thermo {
  @override set celsius(int value) { super.celsius = value; }
  void bump() { super.celsius += 1; }
  List<int> get items => [0];
  set items(List<int> xs) {}
  void updateItem() { items[0] = 2; }
}
void unknown(dynamic t) { t.celsius = 1; }
"""
    )
    refs = _references(tmp_path, mock_ingestor, source)
    assert [r for r in refs if not r[0].startswith("Thermo.")] == sorted(
        [
            ("Child.celsius", SETTER, 11, "exact"),
            ("Child.bump", GETTER, 12, "exact"),
            ("Child.bump", SETTER, 12, "exact"),
            ("Child.updateItem", "Child.items", 15, "exact"),
        ]
    )


def test_an_overridden_accessor_leaves_the_other_one_inherited(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    source = """class Base { set value(int v) {} int get size => 0; }
class Child extends Base {
  int get value => 0;
  set size(int v) {}
  void bump() { value += 1; }
  void grow() { size++; }
}
void outside(Child c) { c.value += 1; }
"""
    refs = _references(tmp_path, mock_ingestor, source)
    assert {r[:2] for r in refs} == {
        ("Child.bump", "Child.value"),
        ("Child.bump", "Base.value"),
        ("Child.grow", "Child.size"),
        ("Child.grow", "Base.size"),
        ("outside", "Child.value"),
        ("outside", "Base.value"),
    }


def test_a_call_through_a_field_read_with_super(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    root = tmp_path / "p"
    root.mkdir()
    (root / "main.dart").write_text(
        """class Leaf { void run() {} Leaf me() => this; }
class Product { Leaf leaf = Leaf(); void run() {} }
class Base { Product child = Product(); Product get got => child; void plain() {} }
class Child extends Base {
  Leaf get child => Leaf();
  void field() { super.child.run(); }
  void deep() { super.child.leaf.run(); }
  void getter() { super.got.run(); }
  void chain() { super.child.leaf.me().run(); }
  void plain() { super.plain(); }
  void missing() { super.nothing.run(); }
}
""",
        encoding="utf-8",
    )
    create_and_run_updater(
        root, mock_ingestor, skip_if_missing=cs.SupportedLanguage.DART
    )
    assert {
        (
            edge.args[0][2].removeprefix("p.main.Child."),
            edge.args[2][2].removeprefix("p.main."),
        )
        for edge in get_relationships(mock_ingestor, cs.RelationshipType.CALLS)
        if edge.args[0][2].startswith("p.main.Child.")
        and not edge.args[2][2].endswith(".Leaf")
    } == {
        ("field", "Product.run"),
        ("deep", "Leaf.run"),
        ("getter", "Product.run"),
        ("chain", "Leaf.me"),
        ("chain", "Leaf.run"),
        ("plain", "Base.plain"),
    }
