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
