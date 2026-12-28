"""Issue #2667: renaming either accessor of a Python property renames the property.

A property with a setter is two methods with one name, `Account.balance` and
`Account.balance@10`. `cgr rename` only followed OVERRIDES edges, so the plan
for the getter missed the setter's `def` and its `@balance.setter` decorator:
the rename was refused, or with `--allow-heuristic` rewritten half way and
rolled back. Starting from the setter renamed the setter alone, which made a
second property and left `balance` read-only.
"""

from __future__ import annotations

import importlib.util
import sys
import uuid
from pathlib import Path
from types import ModuleType

import pytest

from codebase_rag import constants as cs
from codebase_rag.editing.rename import (
    QueryFn,
    RenameRefused,
    reindexed_names,
    rename,
)
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.types_defs import PropertyParams, ResultRow
from evals.cgr_graph import _StatefulIngestor

PROJECT = "propproj"
GETTER = f"{PROJECT}.bank.Account.balance"
SETTER = f"{PROJECT}.bank.Account.balance@10"

BANK = """class Account:
    def __init__(self, amount):
        self._amount = amount

    @property
    def balance(self):
        return self._amount

    @balance.setter
    def balance(self, v):
        if v < 0:
            raise ValueError("negative")
        self._amount = v


def audit(acct: Account):
    return acct.balance
"""

RENAMED = """class Account:
    def __init__(self, amount):
        self._amount = amount

    @property
    def funds(self):
        return self._amount

    @funds.setter
    def funds(self, v):
        if v < 0:
            raise ValueError("negative")
        self._amount = v


def audit(acct: Account):
    return acct.funds
"""


def _query(store: _StatefulIngestor) -> QueryFn:
    def fetch_all(query: str, params: PropertyParams | None) -> list[ResultRow]:
        return store.fetch_all(query, None if params is None else dict(params))

    return fetch_all


def _indexed(
    root: Path, files: dict[str, str]
) -> tuple[_StatefulIngestor, GraphUpdater]:
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    parsers, queries = load_parsers()
    store = _StatefulIngestor()
    updater = GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name=PROJECT,
    )
    updater.run(force=True)
    return store, updater


def _methods(store: _StatefulIngestor) -> set[str]:
    return {str(qn) for label, qn in store.nodes if label == cs.NodeLabel.METHOD.value}


def _load(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"_bank_{uuid.uuid4().hex}", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        # The module object stays usable; the registry keeps nothing.
        sys.modules.pop(spec.name, None)
    return module


@pytest.fixture
def bank(tmp_path: Path) -> tuple[Path, _StatefulIngestor, GraphUpdater]:
    root = tmp_path / PROJECT
    root.mkdir()
    store, updater = _indexed(root, {"bank.py": BANK})
    assert {GETTER, SETTER} <= _methods(store)
    return root, store, updater


@pytest.mark.parametrize("start", [GETTER, SETTER], ids=["from-getter", "from-setter"])
@pytest.mark.parametrize("allow_heuristic", [False, True])
def test_renaming_an_accessor_renames_the_whole_property(
    bank: tuple[Path, _StatefulIngestor, GraphUpdater],
    start: str,
    allow_heuristic: bool,
) -> None:
    root, store, updater = bank

    report = rename(
        root,
        _query(store),
        PROJECT,
        start,
        "funds",
        allow_heuristic=allow_heuristic,
        reingest=updater.reingest,
    )

    assert report.applied, report.message
    assert report.verdict is not None, report.verdict
    assert report.verdict.ok, report.verdict
    assert (root / "bank.py").read_text(encoding="utf-8") == RENAMED
    methods = _methods(store)
    assert {
        f"{PROJECT}.bank.Account.funds",
        f"{PROJECT}.bank.Account.funds@10",
    } <= methods
    assert not {GETTER, SETTER} & methods


def test_the_renamed_property_still_reads_and_writes(
    bank: tuple[Path, _StatefulIngestor, GraphUpdater],
) -> None:
    root, store, updater = bank
    rename(
        root,
        _query(store),
        PROJECT,
        GETTER,
        "funds",
        allow_heuristic=True,
        reingest=updater.reingest,
    )

    module = _load(root / "bank.py")
    account = module.Account(3)
    account.funds = 7
    assert module.audit(account) == 7
    with pytest.raises(ValueError, match="negative"):
        account.funds = -1


WITH_DELETER = """class Account:
    @property
    def balance(self):
        return self._amount

    @balance.setter
    def balance(self, v):
        self._amount = v

    @balance.deleter
    def balance(self):
        del self._amount
"""


# Bot review on PR #2725: a plain `def` of the property's name is not one of
# its accessors, before or after it, and the renamed accessors take the
# names the re-index gives them.
PLAIN_AFTER = """class Account:
    @property
    def balance(self):
        return 1

    @balance.setter
    def balance(self, v):
        pass

    def balance(self):
        return 2
"""


def test_a_plain_def_after_the_accessors_refuses_the_rename(tmp_path: Path) -> None:
    # That `def` replaces the property, and would take its plain name.
    root = tmp_path / PROJECT
    root.mkdir()
    store, _updater = _indexed(root, {"bank.py": PLAIN_AFTER})
    query = _query(store)

    with pytest.raises(RenameRefused, match="redefined by a plain def on line 10"):
        rename(
            root,
            query,
            PROJECT,
            f"{PROJECT}.bank.Account.balance@7",
            "funds",
            allow_heuristic=True,
        )

    assert (root / "bank.py").read_text(encoding="utf-8") == PLAIN_AFTER


def test_a_deleter_is_renamed_with_the_property(tmp_path: Path) -> None:
    root = tmp_path / PROJECT
    root.mkdir()
    store, updater = _indexed(root, {"bank.py": WITH_DELETER})
    deleter = f"{PROJECT}.bank.Account.balance@11"
    assert deleter in _methods(store)

    report = rename(
        root,
        _query(store),
        PROJECT,
        deleter,
        "funds",
        allow_heuristic=True,
        reingest=updater.reingest,
    )

    assert report.applied, report.message
    assert (root / "bank.py").read_text(encoding="utf-8") == WITH_DELETER.replace(
        "balance", "funds"
    )


# Negative: what must not change.


GETTER_ONLY = """class Account:
    def __init__(self, amount):
        self._amount = amount

    @property
    def balance(self):
        return self._amount


def audit(acct: Account):
    return acct.balance
"""


def test_a_read_only_property_is_renamed_as_before(tmp_path: Path) -> None:
    root = tmp_path / PROJECT
    root.mkdir()
    store, updater = _indexed(root, {"bank.py": GETTER_ONLY})

    report = rename(
        root,
        _query(store),
        PROJECT,
        GETTER,
        "funds",
        allow_heuristic=True,
        reingest=updater.reingest,
    )

    assert report.applied, report.message
    assert report.hierarchy == (GETTER,)
    assert "def funds(self):" in (root / "bank.py").read_text(encoding="utf-8")


def test_the_reindexed_names_keep_a_method_signature() -> None:
    # The group's first member takes the plain name; a Java/C# signature is
    # part of that name, not of the marker.
    assert reindexed_names(
        ["p.Bank.balance(Map.Entry)", "p.Bank.balance(Map.Entry)@10"], "funds"
    ) == [
        ("p.Bank.balance(Map.Entry)", "p.Bank.funds(Map.Entry)"),
        ("p.Bank.balance(Map.Entry)@10", "p.Bank.funds(Map.Entry)@10"),
    ]
    assert reindexed_names(["p.Bank.balance(Map.Entry)@10"]) == [
        ("p.Bank.balance(Map.Entry)@10", "p.Bank.balance(Map.Entry)")
    ]


DESCRIPTORS = """class reify:
    def __init__(self, fn):
        self.fn = fn

    def __get__(self, obj, cls=None):
        return self.fn(obj)


class classproperty:
    def __init__(self, fn):
        self.fn = fn

    def __get__(self, obj, cls=None):
        return self.fn(cls)
"""
CART = """import functools
from functools import cached_property as cached
from descr import classproperty, reify


class Cart:
    @property
    def a(self):
        return 1

    @functools.cached_property
    def b(self):
        return 2

    @cached
    def c(self):
        return 3

    @reify
    def d(self):
        return 4

    @classproperty
    def e(cls):
        return 5
"""
SHOP = """from cart import Cart


def total():
    c = Cart()
    return c.a + c.b + c.c + c.d + Cart.e
"""


def test_rename_descriptor_updates_the_read_across_modules(tmp_path: Path) -> None:
    store, updater = _indexed(
        tmp_path, {"cart.py": CART, "descr.py": DESCRIPTORS, "shop.py": SHOP}
    )
    assert {
        target
        for _, caller, edge, _, target, _ in store.keyed_edges
        if caller == f"{PROJECT}.shop.total" and edge == cs.RelationshipType.CALLS
    } == {f"{PROJECT}.cart.Cart.{member}" for member in "abcde"}
    report = rename(
        tmp_path,
        _query(store),
        PROJECT,
        f"{PROJECT}.cart.Cart.d",
        "dd",
        reingest=updater.reingest,
    )
    assert report.applied, report.message
    assert (tmp_path / "shop.py").read_text() == SHOP.replace("c.d", "c.dd")
    assert (tmp_path / "cart.py").read_text() == CART.replace("def d(", "def dd(")
    for name in ("a", "b", "c", "dd", "e"):
        qn = f"{PROJECT}.cart.Cart.{name}"
        assert store.nodes[cs.NodeLabel.METHOD, qn][cs.KEY_IS_PROPERTY]
        assert updater.function_registry.is_property(qn)


def test_decorator_definition_wins_over_spelling(tmp_path: Path) -> None:
    source = """from enum import property as ep
from types import DynamicClassAttribute as dyn
from sqlalchemy.util import memoized_property as memo
from exported import exported_descriptor as alias

class cached_property:
    def __get__(self, instance, owner): pass
    def __call__(self): pass

class A:
    @ep
    def label(self): pass
    @dyn
    def dynamic(self): pass
    @memo
    def sql(self): pass
    @alias
    def custom(self): pass
    @cached_property
    def method(self): pass
"""
    _, updater = _indexed(
        tmp_path,
        {
            "m.py": source,
            "exported.py": "from z import renamed as exported_descriptor\n",
            "z.py": DESCRIPTORS.replace("reify", "renamed"),
        },
    )
    assert {
        name
        for name in ("label", "dynamic", "sql", "custom", "method")
        if updater.function_registry.is_property(f"{PROJECT}.m.A.{name}")
    } == {"label", "dynamic", "sql", "custom"}


def test_descriptor_return_type_selects_the_method_on_its_result(
    tmp_path: Path,
) -> None:
    source = """from functools import cached_property as cached

class Item:
    def cost(self): return 1

class Other:
    def cost(self): return 2

class Cart:
    @cached
    def item(self) -> Item: return Item()

    def total(self): return self.item.cost()
"""
    store, _ = _indexed(tmp_path, {"cart.py": source})
    assert {
        target
        for _, caller, edge, _, target, _ in store.keyed_edges
        if caller == f"{PROJECT}.cart.Cart.total" and edge == cs.RelationshipType.CALLS
    } == {f"{PROJECT}.cart.Cart.item", f"{PROJECT}.cart.Item.cost"}


def test_descriptor_subclassing_external_property_base(tmp_path: Path) -> None:
    # Greptile P1, PR #4087: a project class inheriting from an external
    # descriptor base (e.g., `functools.cached_property` or `property`, even
    # through an alias or re-export) must still mark decorated getters as
    # properties unless it defines `__call__`.
    source = """from functools import cached_property as Base
from compat import CompatBase

class cached_property(Base):
    pass

class CustomProp(property):
    pass

class DeepProp(CustomProp):
    pass

class ReexportedProp(CompatBase):
    pass

class CallableSub(Base):
    def __call__(self):
        pass

class Plain:
    pass

class PlainSub(Plain):
    pass

class Item:
    def cost(self): return 1

class Cart:
    @cached_property
    def a(self) -> Item: return Item()

    @DeepProp
    def b(self) -> Item: return Item()

    @ReexportedProp
    def c(self) -> Item: return Item()

    @CallableSub
    def not_prop_callable(self): return 1

    @PlainSub
    def not_prop_plain(self): return 2

    def total(self): return self.a.cost() + self.b.cost() + self.c.cost()
"""
    store, updater = _indexed(
        tmp_path,
        {
            "compat.py": "from functools import cached_property as CompatBase\n",
            "cart.py": source,
        },
    )
    assert {
        name
        for name in ("a", "b", "c", "not_prop_callable", "not_prop_plain")
        if updater.function_registry.is_property(f"{PROJECT}.cart.Cart.{name}")
    } == {"a", "b", "c"}
    assert {
        target
        for _, caller, edge, _, target, _ in store.keyed_edges
        if caller == f"{PROJECT}.cart.Cart.total" and edge == cs.RelationshipType.CALLS
    } == {
        f"{PROJECT}.cart.Cart.a",
        f"{PROJECT}.cart.Cart.b",
        f"{PROJECT}.cart.Cart.c",
        f"{PROJECT}.cart.Item.cost",
    }
