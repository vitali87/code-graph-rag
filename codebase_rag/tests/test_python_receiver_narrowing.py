"""Keep Python receiver types at the calls where they hold (#2649)."""

from pathlib import Path
from unittest.mock import MagicMock

from codebase_rag import constants as cs
from codebase_rag.tests.conftest import create_and_run_updater, get_relationships


def _calls(root: Path, source: str) -> set[tuple[str, str, str]]:
    (root / "store.py").write_text(
        """class Store:
    def get(self, key): return key

class Cache:
    def get(self, key): return None

class Special(Store):
    pass
""",
        encoding="utf-8",
    )
    (root / "consumer.py").write_text(source, encoding="utf-8")
    graph = MagicMock()
    create_and_run_updater(root, graph, skip_if_missing="python")
    result = set()
    for edge in get_relationships(graph, "CALLS"):
        target = edge.args[2][2]
        if target.endswith(".get"):
            props = edge.args[3] if len(edge.args) > 3 else edge.kwargs["properties"]
            result.add(
                (
                    edge.args[0][2].rsplit(".", 1)[1],
                    target.removeprefix(f"{root.name}.store."),
                    props[cs.KEY_RESOLUTION],
                )
            )
    return result


def test_receiver_checked_on_the_live_branch_only(temp_repo: Path) -> None:
    calls = _calls(
        temp_repo,
        """from store import Store, Cache

def checked(value):
    if isinstance(value, Store):
        return value.get(0)
def negated(value):
    if not isinstance(value, Store):
        return
    value.get(0)
def raised(value):
    if not isinstance(value, Store):
        raise TypeError
    value.get(0)
def other(value):
    if isinstance(value, Store):
        return
    value.get(0)
def joined(value):
    if isinstance(value, Store):
        print(value)
    value.get(0)
def rebound(value):
    if isinstance(value, Store):
        value = Cache()
        value.get(0)
def shadowed(value, isinstance):
    if isinstance(value, Store):
        value.get(0)
def named():
    if (value := Store()) is not None:
        value.get(0)
""",
    )
    assert calls == {
        ("checked", "Store.get", "exact"),
        ("negated", "Store.get", "exact"),
        ("raised", "Store.get", "exact"),
        ("rebound", "Cache.get", "exact"),
        ("named", "Store.get", "exact"),
    }


def test_cast_and_typed_elements_as_values_and_direct_receivers(
    temp_repo: Path,
) -> None:
    calls = _calls(
        temp_repo,
        """import typing as t
from typing import cast, Sequence, Mapping
from typing_extensions import cast as checked
from store import Store, Special

def inline(x): return t.cast(Store, x).get(0)
def assigned(x):
    item = cast(Store, x)
    return item.get(0)
def extension(x): return checked(Special, x).get(0)
def index(items: Sequence[Store]):
    first = items[0]
    return first.get(0)
def key(items: dict[str, Store]): return items["one"].get(0)
def mapping(items: Mapping[str, Store]):
    first = items["one"]
    return first.get(0)
def head(items: list[Store]): return next(iter(items)).get(0)
def shadowed(cast, x): return cast(Store, x).get(0)
def unknown(items): return items[0].get(0)
def sliced(items: list[Store]): return items[:1].get(0)
""",
    )
    assert calls == {
        (name, "Store.get", "exact")
        for name in (
            "inline",
            "assigned",
            "extension",
            "index",
            "key",
            "mapping",
            "head",
        )
    }


def test_unpacking_binds_each_target_across_loops_and_comprehensions(
    temp_repo: Path,
) -> None:
    calls = _calls(
        temp_repo,
        """from store import Store, Cache

def indexed(items: list[Store]):
    for i, s in enumerate(items, 1):
        s.get(i)
def paired(stores: list[Store], caches: list[Cache]):
    for s, c in zip(stores, caches):
        s.get(c.get(0))
def entries(m: dict[Cache, Store]):
    for k, v in m.items():
        v.get(k.get(0))
def values(m: dict[str, Store]):
    for v in m.values():
        v.get(0)
def comp(items: list[Store]): return [s.get(i) for i, s in enumerate(items)]
def shadowed(items: list[Store], enumerate):
    for i, s in enumerate(items):
        s.get(i)
def plain(items: list[Store]): return [s.get(0) for s in items]
""",
    )
    assert calls == {
        (name, "Store.get", "exact")
        for name in ("indexed", "paired", "entries", "values", "comp", "plain")
    } | {
        ("paired", "Cache.get", "exact"),
        ("entries", "Cache.get", "exact"),
    }


def test_lookalikes_do_not_supply_a_local_receiver(temp_repo: Path) -> None:
    calls = _calls(
        temp_repo,
        """from external import Store
from typing import cast
import store as local

def isinstance(value, typ): return True
def shadowed(value):
    if isinstance(value, local.Store):
        value.get(0)
def external(value): return cast(Store, value).get(0)
def dotted(value): return cast(local.Store, value).get(0)
def local_class(value):
    if isinstance(value, local.Cache):
        value.get(0)
""",
    )
    assert calls == {("dotted", "Store.get", "exact")}


def test_a_narrowed_receiver_reaches_a_stored_callback(temp_repo: Path) -> None:
    # Review of PR 4220: the class has no method of that name, but keeps a
    # callback under it.
    (temp_repo / "hooks.py").write_text(
        """class Hook:
    def __init__(self, handler):
        self.handler = handler

def target(): pass
def consume(obj):
    if isinstance(obj, Hook):
        obj.handler()
def run(): consume(Hook(target))
""",
        encoding="utf-8",
    )
    graph = MagicMock()
    create_and_run_updater(temp_repo, graph, skip_if_missing="python")
    module = f"{temp_repo.name}.hooks"
    assert (f"{module}.consume", f"{module}.target") in {
        (edge.args[0][2], edge.args[2][2]) for edge in get_relationships(graph, "CALLS")
    }


def test_the_innermost_clause_binds_a_comprehension_receiver(temp_repo: Path) -> None:
    calls = _calls(
        temp_repo,
        """from store import Store, Cache

def replaced(stores: list[Store], caches: list[Cache]):
    return [s.get(0) for _, s in enumerate(stores) for s in caches]
def reversed_order(stores: list[Store], caches: list[Cache]):
    return [s.get(0) for s in caches for _, s in enumerate(stores)]
def hidden(stores: list[Store], unknown):
    return [s.get(0) for stores in unknown for _, s in enumerate(stores)]
def parameter(stores: list[Store]):
    return [(lambda s: s.get(0)) for _, s in enumerate(stores)]
def captured(stores: list[Store]):
    return [(lambda: s.get(0)) for _, s in enumerate(stores)]
""",
    )
    assert calls == {
        ("replaced", "Cache.get", "exact"),
        ("reversed_order", "Store.get", "exact"),
        ("captured", "Store.get", "exact"),
    }


def test_a_replaced_container_gives_its_new_element(temp_repo: Path) -> None:
    calls = _calls(
        temp_repo,
        """from store import Store, Cache

def copied(items: list[Store], caches: list[Cache]):
    items = caches
    first = items[0]
    first.get(0)
def direct(items: list[Store], caches: list[Cache]):
    items = caches
    items[0].get(0)
def looped(items: list[Store], caches: list[Cache]):
    items = caches
    for _, item in enumerate(items):
        item.get(0)
def before(items: list[Store], caches: list[Cache]):
    items[0].get(0)
    items = caches
def either(items: list[Store], caches: list[Cache], swap):
    if swap:
        items = caches
    items[0].get(0)
def annotated(raw):
    items: list[Store] = raw
    items[0].get(0)
def foreign(items: list[Store], load):
    items = load()
    items[0].get(0)
""",
    )
    assert calls == {
        ("copied", "Cache.get", "exact"),
        ("direct", "Cache.get", "exact"),
        ("looped", "Cache.get", "exact"),
        ("before", "Store.get", "exact"),
        ("annotated", "Store.get", "exact"),
    }


def test_a_class_passed_as_an_argument_is_not_the_import(temp_repo: Path) -> None:
    calls = _calls(
        temp_repo,
        """from typing import cast
from store import Store

def tested(value, Store):
    if isinstance(value, Store):
        value.get(0)
def converted(value, Store):
    return cast(Store, value).get(0)
def imported(value):
    if isinstance(value, Store):
        value.get(0)
""",
    )
    assert calls == {("imported", "Store.get", "exact")}


def test_an_unknown_earlier_base_may_define_the_method(temp_repo: Path) -> None:
    calls = _calls(
        temp_repo,
        """import vendor
from store import Store

class Combined(dict, Store): pass
class Foreign(vendor.Base, Store): pass
class Ordered(Store, dict): pass

def builtin(value):
    if isinstance(value, Combined):
        value.get(0)
def unknown(value):
    if isinstance(value, Foreign):
        value.get(0)
def known(value):
    if isinstance(value, Ordered):
        value.get(0)
""",
    )
    assert calls == {("known", "Store.get", "exact")}


def test_only_a_standard_mapping_gives_its_value_type(temp_repo: Path) -> None:
    (temp_repo / "own.py").write_text(
        "class Mapping:\n    def __getitem__(self, key): return key\n",
        encoding="utf-8",
    )
    calls = _calls(
        temp_repo,
        """import collections.abc
from own import Mapping
from store import Store

def own(items: Mapping[str, Store], key):
    first = items[key]
    first.get(0)
def own_values(items: Mapping[str, Store]):
    for item in items.values():
        item.get(0)
def standard(items: collections.abc.Mapping[str, Store], key):
    first = items[key]
    first.get(0)
""",
    )
    assert calls == {("standard", "Store.get", "exact")}


def test_a_module_may_replace_a_builtin(temp_repo: Path) -> None:
    calls = _calls(
        temp_repo,
        """from typing import cast
from store import Store

class Predicate:
    def __call__(self, value, typ): return True

isinstance = Predicate()
enumerate = Predicate()
cast = Predicate()

def tested(value):
    if isinstance(value, Store):
        value.get(0)
def listed(items: list[Store]):
    for _, item in enumerate(items):
        item.get(0)
def converted(value):
    return cast(Store, value).get(0)
""",
    )
    assert calls == set()
