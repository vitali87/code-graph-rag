"""C# and Dart operator and indexer bodies belong to their methods (#3060)."""

from pathlib import Path
from unittest.mock import MagicMock

from codebase_rag import constants as cs
from codebase_rag.tests.conftest import (
    create_and_run_updater,
    get_nodes,
    get_qualified_names,
    get_relationships,
)

MONEY_CS = """namespace Shop {
    public readonly struct Money {
        public decimal Amount { get; }
        public Money(decimal amount) { Amount = amount; }
        private static decimal Round(decimal v) { return System.Math.Round(v, 2); }
        private decimal Scale(int k) { return Amount * k; }
        private static double Convert(decimal amount) => (double)amount;
        public static implicit operator double(Money m) => Convert(m.Amount);
        private decimal ByText(string name) => name.Length;
        public decimal this[string key] => ByText(key);
        public static Money operator +(Money a, Money b) { return new Money(Round(a.Amount + b.Amount)); }
        public decimal this[int k] { get { return Scale(k); } }
    }
}
"""

MONEY_DART = """class Money {
  final double amount;
  Money(this.amount);
  double _round(double v) => (v * 100).roundToDouble() / 100;
  bool _same(Object o) => o is Money && o.amount == amount;
  double _scale(int k) => amount * k;
  Money operator +(Money o) => Money(_round(amount + o.amount));
  @override
  bool operator ==(Object o) => _same(o);
  @override
  int get hashCode => amount.hashCode;
  Money _flip() => this;
  Money _minus(Money m) => m;
  Money operator -() => _flip();
  Money operator -(Money m) { return _minus(m); }
  void _store(int i, double v) {}
  void operator []=(int i, double v) { _store(i, v); }
  double operator [](int k) => _scale(k);
}
"""

BOX_CS = """namespace Shop;
class Box {
    private int Read(int i) => i;
    private void Write(int i, int v) {}
    public int this[int i] { get => Read(i); set => Write(i, value); }
}
"""


def _calls(store: MagicMock, owner: str) -> set[tuple[str, str, str]]:
    return {
        (edge.args[0][2], edge.args[2][2], edge.kwargs["properties"][cs.KEY_RESOLUTION])
        for edge in get_relationships(store, cs.RelationshipType.CALLS)
        if edge.args[2][2].startswith(owner)
    }


def test_csharp_operators_and_overloaded_indexers_own_calls(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    root = tmp_path / "shop"
    root.mkdir()
    (root / "Money.cs").write_text(MONEY_CS, encoding="utf-8")
    (root / "Box.cs").write_text(BOX_CS, encoding="utf-8")
    create_and_run_updater(
        root, mock_ingestor, skip_if_missing=cs.SupportedLanguage.CSHARP
    )
    money = "shop.Money.Shop.Money"
    box = "shop.Box.Shop.Box"
    members = get_qualified_names(get_nodes(mock_ingestor, cs.NodeLabel.METHOD))
    assert {
        f"{money}.this[](int)",
        f"{money}.this[](string)",
        f"{box}.this[](int)",
    } <= members
    assert _calls(mock_ingestor, money + ".") == {
        (f"{money}.operator_+(Money, Money)", f"{money}.Round(decimal)", "exact"),
        (f"{money}.operator_+(Money, Money)", f"{money}.Money(decimal)", "exact"),
        (f"{money}.operator_double(Money)", f"{money}.Convert(decimal)", "exact"),
        (f"{money}.this[](int)", f"{money}.Scale(int)", "exact"),
        (f"{money}.this[](string)", f"{money}.ByText(string)", "exact"),
    }
    assert _calls(mock_ingestor, box + ".") == {
        (f"{box}.this[](int)", f"{box}.Read(int)", "exact"),
        (f"{box}.this[](int)", f"{box}.Write(int, int)", "exact"),
    }
    assert {
        (edge.args[0][2], edge.args[2][2])
        for edge in get_relationships(mock_ingestor, cs.RelationshipType.INSTANTIATES)
    } == {(f"{money}.operator_+(Money, Money)", money)}


def test_dart_operators_use_the_signature_and_the_sibling_body(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    root = tmp_path / "shop"
    root.mkdir()
    (root / "money.dart").write_text(MONEY_DART, encoding="utf-8")
    create_and_run_updater(
        root, mock_ingestor, skip_if_missing=cs.SupportedLanguage.DART
    )
    money = "shop.money.Money"
    expected = {
        ("operator_plus", "_round"),
        ("operator_plus", "Money"),
        ("operator_equal", "_same"),
        ("operator_negate", "_flip"),
        ("operator_minus", "_minus"),
        ("operator_subscript_assign", "_store"),
        ("operator_subscript", "_scale"),
    }
    methods = get_qualified_names(get_nodes(mock_ingestor, cs.NodeLabel.METHOD))
    assert {f"{money}.{source}" for source, _ in expected} <= methods
    assert _calls(mock_ingestor, money + ".") == {
        (f"{money}.{source}", f"{money}.{target}", "exact")
        for source, target in expected
    }
    assert {
        (edge.args[0][2], edge.args[2][2])
        for edge in get_relationships(mock_ingestor, cs.RelationshipType.INSTANTIATES)
    } == {(f"{money}.operator_plus", money)}


def test_mixin_operator_has_no_class_body_field(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    root = tmp_path / "shop"
    root.mkdir()
    (root / "lookup.dart").write_text(
        """mixin Lookup {
  int _value(int i) => i;
  int operator [](int i) { return _value(i); }
}
class Values with Lookup {}
""",
        encoding="utf-8",
    )
    create_and_run_updater(
        root, mock_ingestor, skip_if_missing=cs.SupportedLanguage.DART
    )
    assert _calls(mock_ingestor, "shop.lookup.") == {
        ("shop.lookup.Lookup.operator_subscript", "shop.lookup.Lookup._value", "exact")
    }
