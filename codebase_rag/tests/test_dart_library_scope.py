from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.tests.conftest import run_updater


def _index(
    root: Path, ingestor: MagicMock, files: dict[str, str]
) -> dict[str, set[tuple[str, str]]]:
    for path, code in files.items():
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(code, encoding="utf-8")
    run_updater(root, ingestor)
    seen: dict[str, set[tuple[str, str]]] = {}
    for edge in ingestor.ensure_relationship_batch.call_args_list:
        source, rel, dest = edge.args[:3]
        if rel in (cs.RelationshipType.CALLS, cs.RelationshipType.INSTANTIATES):
            seen.setdefault(str(source[2]).split(".", 1)[-1], set()).add(
                (
                    str(dest[2]).split(".", 1)[-1],
                    edge.kwargs["properties"][cs.KEY_RESOLUTION],
                )
            )
    return seen


_ITEM = "class Item { String label() => 'item'; }"


@pytest.mark.parametrize("python_twin", [False, True])
def test_only_the_imported_model_types_receivers(
    temp_repo: Path, mock_ingestor: MagicMock, python_twin: bool
) -> None:
    files = {
        "lib/admin/models.dart": _ITEM,
        "lib/shop/models.dart": _ITEM,
        "lib/shop/cart.dart": """import 'models.dart';
import 'models.dart' as shop;
String describe(Item item) => item.label();
String prefixed(shop.Item item) => item.label();
String fresh() { final item = Item(); return item.label(); }
""",
    }
    if python_twin:
        files["api/models.py"] = "class Item:\n    def label(self): return 'other'\n"
    seen = _index(temp_repo, mock_ingestor, files)
    label = ("lib.shop.models.Item.label", cs.EdgeResolution.EXACT)
    assert seen["lib.shop.cart.describe"] == {label}
    assert seen["lib.shop.cart.prefixed"] == {label}
    assert seen["lib.shop.cart.fresh"] == {
        label,
        ("lib.shop.models.Item", cs.EdgeResolution.EXACT),
    }


def test_only_prefix_exposes_reexported_class(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    seen = _index(
        temp_repo,
        mock_ingestor,
        {
            "models.dart": _ITEM,
            "admin.dart": _ITEM,
            "barrel.dart": "export 'models.dart' show Item;",
            "cart.dart": """import 'admin.dart';
import 'barrel.dart' as shop show Item;
String plain(Item a) => a.label();
String prefixed(shop.Item a) => a.label();
String typed(shop.Item a) { shop.Item b = a; return b.label(); }
String inferred() { final b = shop.Item(); return b.label(); }
""",
        },
    )
    assert seen["cart.plain"] == {("admin.Item.label", cs.EdgeResolution.EXACT)}
    for source in ("cart.prefixed", "cart.typed", "cart.inferred"):
        assert ("models.Item.label", cs.EdgeResolution.EXACT) in seen[source]
        assert all(not name.startswith("admin.") for name, _ in seen[source])


@pytest.mark.parametrize("own", ["barrel", "piece"])
def test_a_librarys_own_class_hides_the_one_it_exports(
    temp_repo: Path, mock_ingestor: MagicMock, own: str
) -> None:
    in_part = own == "piece"
    seen = _index(
        temp_repo,
        mock_ingestor,
        {
            "other.dart": _ITEM,
            "barrel.dart": "export 'other.dart';\n"
            + ("part 'piece.dart';" if in_part else _ITEM),
            "piece.dart": f"part of 'barrel.dart';\n{_ITEM}" if in_part else "",
            "cart.dart": """import 'barrel.dart' as p;
String typed(p.Item a) => a.label();
String inferred() { final b = p.Item(); return b.label(); }
""",
            "bare.dart": "import 'barrel.dart';\nString typed(Item a) => a.label();\n",
        },
    )
    label = (f"{own}.Item.label", cs.EdgeResolution.EXACT)
    assert seen["cart.typed"] == {label}
    assert label in seen["cart.inferred"]
    assert seen["bare.typed"] == {label}


def test_bare_callbacks_shadow_imported_functions(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    seen = _index(
        temp_repo,
        mock_ingestor,
        {
            "tools.dart": "String handler(String x) => x;",
            "pipeline.dart": """import 'tools.dart';
String run(String Function(String) handler) => handler('x');
String local() {
  final handler = (String s) => s;
  return handler('x');
}
String direct() => handler('ok');
""",
        },
    )
    assert not seen.get("pipeline.run")
    assert not seen.get("pipeline.local")
    assert seen["pipeline.direct"] == {("tools.handler", cs.EdgeResolution.EXACT)}


def test_hidden_missing_and_external_calls_have_no_first_party_target(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    seen = _index(
        temp_repo,
        mock_ingestor,
        {
            "models.dart": """class Card { Card(); }
void test() {}
void hidden() {}
class Service { void handler() {} }""",
            "ios/Tests.swift": "class Tests { func setUp() {} }",
            "test.dart": """import 'models.dart' hide Card, hidden, test;
import 'package:flutter/material.dart';
import 'package:test/test.dart';
void run() { Card(); setUp(); test(); hidden(); handler(); }
""",
        },
    )
    assert not seen.get("test.run")


def test_hidden_constructor_cannot_type_a_temporary(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    seen = _index(
        temp_repo,
        mock_ingestor,
        {
            "models.dart": _ITEM,
            "barrel.dart": "export 'models.dart' hide Item;",
            "cart.dart": """import 'models.dart' as shop hide Item;
import 'barrel.dart';
import 'package:external/models.dart';
String temporary() => Item().label();
String viaParameter(Item item) => item.label();
String hidden(shop.Item item) => item.label();
""",
        },
    )
    assert not seen.get("cart.temporary")
    assert not seen.get("cart.viaParameter")
    assert not seen.get("cart.hidden")
