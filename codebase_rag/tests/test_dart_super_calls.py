"""Dart super invocations start above the caller's class (#3031)."""

from pathlib import Path
from unittest.mock import MagicMock

from codebase_rag import constants as cs
from codebase_rag.tests.conftest import create_and_run_updater, get_relationships


def _calls(tmp_path: Path, store: MagicMock, source: str) -> set[tuple[str, str]]:
    root = tmp_path / "p"
    root.mkdir()
    (root / "app.dart").write_text(source, encoding="utf-8")
    create_and_run_updater(root, store, skip_if_missing=cs.SupportedLanguage.DART)
    return {
        (edge.args[0][2].removeprefix("p.app."), edge.args[2][2].removeprefix("p.app."))
        for edge in get_relationships(store, cs.RelationshipType.CALLS)
    }


def test_super_skips_the_override_but_this_keeps_it(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    assert _calls(
        tmp_path,
        mock_ingestor,
        """
class Base { String render() => "b"; }
class Parent extends Base {}
class Child extends Parent {
  @override String render() => "<" + super.render() + ">";
  String again() => this.render();
}
class Recursive extends Base {
  @override String render() => this.render();
}
""",
    ) == {
        ("Child.render", "Base.render"),
        ("Child.again", "Child.render"),
        ("Recursive.render", "Recursive.render"),
    }


def test_external_super_never_falls_back_to_an_override_or_a_free_function(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    assert not _calls(
        tmp_path,
        mock_ingestor,
        """
void dispose() {}
class App extends State {
  @override void initState() { super.initState(); }
  @override void dispose() { super.dispose(); }
}
""",
    )


def test_super_follows_mixin_order_including_the_first_hop_of_a_chain(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    assert _calls(
        tmp_path,
        mock_ingestor,
        """
class Product { void run() {} }
class Special extends Product { @override void run() {} }
class Local extends Special { @override void run() {} }
class Base { Product make() => throw 0; }
mixin First { Product make() => throw 0; }
mixin Last { Special make() => throw 0; }
class Child extends Base with First, Last {
  @override Local make() => super.make() as Local;
  void start() => super.make().run();
}
""",
    ) == {
        ("Child.make", "Last.make"),
        ("Child.start", "Last.make"),
        ("Child.start", "Special.run"),
    }
