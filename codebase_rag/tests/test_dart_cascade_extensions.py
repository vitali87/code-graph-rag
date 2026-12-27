"""Dart cascade receivers and extension dispatch on SDK values (#3021)."""

from pathlib import Path
from unittest.mock import MagicMock

from codebase_rag import constants as cs
from codebase_rag.tests.conftest import create_and_run_updater, get_relationships

_MODELS = """class Builder {
  Builder();
  Builder.named();
  void add(String s) {}
  String build() => "";
}
class Other { void add(String s) {} }
Builder make() => Builder();
class Point {}
extension PointOps on Point { int doubled() => 2; }
extension Shout on String { String shout() => toUpperCase(); }
extension Twice on int { int twice() => this * 2; }
extension Halve on double { double half() => this / 2; }
extension Flip on bool { bool flip() => !this; }
"""


def _calls(
    tmp_path: Path, store: MagicMock, source: str, extra: str = ""
) -> list[tuple[str, str, int, str]]:
    root = tmp_path / "p"
    root.mkdir()
    (root / "models.dart").write_text(_MODELS)
    (root / "extra.dart").write_text(extra)
    (root / "app.dart").write_text(source)
    create_and_run_updater(root, store, skip_if_missing=cs.SupportedLanguage.DART)
    return sorted(
        (
            edge.args[0][2].removeprefix("p.app."),
            edge.args[2][2].removeprefix("p."),
            edge.kwargs["properties"][cs.KEY_LINE],
            edge.kwargs["properties"][cs.KEY_RESOLUTION],
        )
        for edge in get_relationships(store, cs.RelationshipType.CALLS)
        if edge.args[0][2].startswith("p.app.")
    )


def test_cascade_on_a_construction_keeps_both_sites_and_the_local_type(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    edges = _calls(
        tmp_path,
        mock_ingestor,
        """import 'models.dart';
String onVar(Builder b) {
  b..add("a")..add("b");
  return b.build();
}
String onNew() {
  final b = Builder()
    ..add("a")
    ..add("b");
  return b.build();
}
void onNamed() { new Builder.named()..add("x"); }
void onFactory() { make()..add("x"); }
void unknown(dynamic makeOther) { makeOther()..add("x"); }
""",
    )
    assert [edge for edge in edges if edge[1].endswith((".add", ".build"))] == [
        ("onFactory", "models.Builder.add", 13, "exact"),
        ("onNamed", "models.Builder.add", 12, "exact"),
        ("onNew", "models.Builder.add", 8, "exact"),
        ("onNew", "models.Builder.add", 9, "exact"),
        ("onNew", "models.Builder.build", 10, "exact"),
        ("onVar", "models.Builder.add", 3, "exact"),
        ("onVar", "models.Builder.add", 3, "exact"),
        ("onVar", "models.Builder.build", 4, "exact"),
    ]


def test_core_extensions_on_declared_inferred_and_literal_receivers(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    assert _calls(
        tmp_path,
        mock_ingestor,
        """import 'models.dart';
int onClass(Point p) => p.doubled();
String inferred() { var s = "hi"; return s.shout(); }
String typed(String s) => s.shout();
int integer(int n) => n.twice();
String literal() => "hi".shout();
int hex() => 0xff.twice();
bool boolean() => false.flip();
double decimal() => 4.0.half();
String local() { final String s = "hi"; return s.shout(); }
""",
    ) == [
        ("boolean", "models.Flip.flip", 8, "exact"),
        ("decimal", "models.Halve.half", 9, "exact"),
        ("hex", "models.Twice.twice", 7, "exact"),
        ("inferred", "models.Shout.shout", 3, "exact"),
        ("integer", "models.Twice.twice", 5, "exact"),
        ("literal", "models.Shout.shout", 6, "exact"),
        ("local", "models.Shout.shout", 10, "exact"),
        ("onClass", "models.PointOps.doubled", 2, "exact"),
        ("typed", "models.Shout.shout", 4, "exact"),
    ]


def test_core_extension_visibility_and_ambiguous_imports(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    assert _calls(
        tmp_path,
        mock_ingestor,
        """import 'models.dart' hide Twice;
import 'extra.dart';
String ambiguous(String s) => s.shout();
int hidden(int n) => n.twice();
int wrongType(String value) => value.twice();
double seen() => 2.0.half();
""",
        "extension Rival on String { String shout() => this; }",
    ) == [
        ("seen", "models.Halve.half", 6, "exact"),
    ]


def test_prefixed_extension_and_call_chain_ignore_an_unimported_rival(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    edges = _calls(
        tmp_path,
        mock_ingestor,
        """import 'models.dart' as m show Shout, Builder;
String chain() => 'hi'.shout().shout();
void add() { new m.Builder.named()..add("x"); }
String value() { final s = 'hi'; return s.shout(); }
""",
        "extension Rival on String { String shout() => this; }",
    )
    assert [edge for edge in edges if edge[1].endswith((".shout", ".add"))] == [
        ("add", "models.Builder.add", 3, "exact"),
        ("chain", "models.Shout.shout", 2, "exact"),
        ("chain", "models.Shout.shout", 2, "exact"),
        ("value", "models.Shout.shout", 4, "exact"),
    ]


def test_sdk_members_and_hidden_extensions_cannot_bind_same_named_functions(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    assert _calls(
        tmp_path,
        mock_ingestor,
        """import 'models.dart' hide Twice;
import 'extra.dart';
int twice() => 1;
String trim(String s) => s.trim();
String builtin() => "text".trim();
int hidden(int n) => n.twice();
int fromNum(int n) => n.count();
""",
        """extension StringOps on String { String trim() => this; }
extension Counter on num { int count() => 0; }
""",
    ) == [("fromNum", "extra.Counter.count", 7, "exact")]


def test_a_literal_is_never_of_a_project_class_named_like_its_type(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    calls = _calls(
        tmp_path,
        mock_ingestor,
        """class String { void ping() {} String copy() => this; }
extension Ping on Object { void ping() {} int code() => 1; }
void bound() { var s = 'hi'; s.ping(); }
void direct() { 'hi'.ping(); 'hi'.code().ping(); }
void own() { String s = String(); s.ping(); s.copy().ping(); }
""",
    )
    assert {row[:3] for row in calls} == {
        ("bound", "app.Ping.ping", 3),
        ("direct", "app.Ping.ping", 4),
        ("direct", "app.Ping.code", 4),
        ("own", "app.String.ping", 5),
        ("own", "app.String.copy", 5),
    }


def test_sdk_collection_members_win_over_an_extension_of_the_name(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    calls = _calls(
        tmp_path,
        mock_ingestor,
        """extension ListOps on List { void clear() {} void swap() {} }
extension Each on Iterable { void map() {} void pairs() {} }
void run(List items, Set seen, Map table) {
  items.clear();
  items.swap();
  items.map();
  items.pairs();
  seen.pairs();
  table.pairs();
}
""",
    )
    assert {row[:3] for row in calls} == {
        ("run", "app.ListOps.swap", 5),
        ("run", "app.Each.pairs", 7),
        ("run", "app.Each.pairs", 8),
    }
