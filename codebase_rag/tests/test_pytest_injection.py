"""Fixture injection in the Python call graph (#3163)."""

from pathlib import Path
from unittest.mock import MagicMock

from codebase_rag.graph_query import ReachIndex
from codebase_rag.tests.test_rename_op import RecordedGraph, _index, _write


def _graph(tmp_path: Path, tests: str, nested: str = "") -> RecordedGraph:
    root = tmp_path / "project"
    _write(
        root,
        "app.py",
        """class Store:
    def __init__(self): pass
    def get(self): pass
    def put(self): pass
class Cache:
    def get(self): pass
""",
    )
    _write(
        root,
        "tests/conftest.py",
        """import pytest
from app import Store
@pytest.fixture
def store():
    return Store()
@pytest.fixture
def filled(store) -> Store:
    store.put()
    return store
@pytest.fixture(name="named")
def _alias():
    client = Store()
    yield client
@pytest.fixture(autouse=True)
def clean(): pass
""",
    )
    if nested:
        _write(root, "tests/sub/conftest.py", nested)
    _write(root, "tests/sub/test_store.py", tests)
    return _index(root, MagicMock())


def _exact(graph: RecordedGraph) -> set[tuple[str, str]]:
    return {
        (src.removeprefix(graph.project + "."), dst.removeprefix(graph.project + "."))
        for src, rel, dst, props in graph.edges
        if rel == "CALLS" and props.get("resolution") == "exact"
    }


def test_fixture_types_aliases_dependencies_and_autouse(tmp_path: Path) -> None:
    graph = _graph(
        tmp_path,
        """def test_get(store, tmp_path): store.get()
def test_filled(filled): filled.get()
def test_named(named): named.get()
def helper(store): store.get()
def test_default(store=None): pass
""",
    )
    calls = _exact(graph)
    for name, fixture in (
        ("test_get", "store"),
        ("test_filled", "filled"),
        ("test_named", "_alias"),
    ):
        caller = f"tests.sub.test_store.{name}"
        assert (caller, "app.Store.get") in calls, calls
        assert (caller, f"tests.conftest.{fixture}") in calls
        assert (caller, "tests.conftest.clean") in calls
    assert ("tests.conftest.filled", "tests.conftest.store") in calls
    assert ("tests.conftest.filled", "app.Store.put") in calls
    assert not any(
        src.endswith(".helper") and ".conftest." in dst for src, dst in calls
    )
    assert ("tests.sub.test_store.test_default", "tests.conftest.store") not in calls
    assert sum(p.get("via") == "fixture" for _, _, _, p in graph.edges) == 8


def test_reaching_traverses_injection_without_listing_fixtures(tmp_path: Path) -> None:
    graph = _graph(tmp_path, "def test_filled(filled): filled.get()")
    reverse: dict[str, set[str]] = {}
    for src, rel, dst, _ in graph.edges:
        if rel == "CALLS":
            reverse.setdefault(dst, set()).add(src)
    index = ReachIndex({(p["label"], qn): p for qn, p in graph.nodes.items()}, reverse)
    tests = index.tests_reaching(f"{graph.project}.app.Store.put")
    assert [(t["qualified_name"], t["depth"]) for t in tests] == [
        (f"{graph.project}.tests.sub.test_store.test_filled", 2)
    ]


def test_nested_conftest_shadows_outer_and_module_and_class_win(tmp_path: Path) -> None:
    graph = _graph(
        tmp_path,
        """from pytest import fixture
from app import Store
@fixture
def named(): return Store()
class TestCache:
    @fixture
    def store(self): return Store()
    def test_class(self,store): store.get()
def test_nested(store): store.get()
def test_module(named): named.get()
def test_local(store):
    store = Store()
    store.get()
""",
        """import pytest
from app import Cache
@pytest.fixture
def store(): yield Cache()
""",
    )
    calls = _exact(graph)
    prefix = "tests.sub.test_store."
    assert (prefix + "TestCache.test_class", prefix + "TestCache.store") in calls
    assert (prefix + "TestCache.test_class", "app.Store.get") in calls
    assert (prefix + "test_nested", "tests.sub.conftest.store") in calls
    assert (prefix + "test_nested", "app.Cache.get") in calls
    assert (prefix + "test_module", prefix + "named") in calls
    assert (prefix + "test_module", "tests.conftest._alias") not in calls
    assert (prefix + "test_local", "app.Store.get") in calls


def test_parametrization_and_same_name_parent_fixture(tmp_path: Path) -> None:
    graph = _graph(
        tmp_path,
        """import pytest
@pytest.mark.parametrize("store", [0])
def test_value(store): pass
@pytest.mark.parametrize("store", [0], indirect=True)
def test_injected(store): store.get()
""",
        """import pytest
@pytest.fixture
def store(store): return store
""",
    )
    calls = _exact(graph)
    child = "tests.sub.conftest.store"
    assert (child, "tests.conftest.store") in calls
    assert (child, child) not in calls
    assert ("tests.sub.test_store.test_value", child) not in calls
    assert ("tests.sub.test_store.test_injected", child) in calls
    assert ("tests.sub.test_store.test_injected", "app.Store.get") in calls
