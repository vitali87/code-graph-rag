"""Fixture injection in the Python call graph (#3163)."""

from dataclasses import fields, is_dataclass
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from tree_sitter import Node

from codebase_rag.editing.rename import RenameRefused, RenameReport, rename
from codebase_rag.editing.signature import change_signature
from codebase_rag.graph_query import ReachIndex, tests_reaching
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.tests.test_rename_op import RecordedGraph, _index, _write
from evals.cgr_graph import _StatefulIngestor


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


# --- the review of #4129 -------------------------------------------------------

_APP = """class Store:
    def get(self): pass
class Cache:
    def get(self): pass
"""


def _calls(tmp_path: Path, files: dict[str, str]) -> set[tuple[str, str]]:
    root = tmp_path / "project"
    for name, text in {"app.py": _APP, **files}.items():
        _write(root, name, text)
    return _exact(_index(root, MagicMock()))


def test_a_fixture_receives_the_override_nearest_to_the_test(tmp_path: Path) -> None:
    calls = _calls(
        tmp_path,
        {
            "tests/conftest.py": """import pytest
from app import Store
@pytest.fixture
def store(): return Store()
@pytest.fixture
def filled(store): return store
""",
            "tests/test_outer.py": "def test_outer(filled): filled.get()\n",
            "tests/sub/conftest.py": """import pytest
from app import Cache
@pytest.fixture
def store(): return Cache()
""",
            "tests/sub/test_inner.py": "def test_inner(filled): filled.get()\n",
        },
    )
    inner, outer = "tests.sub.test_inner.test_inner", "tests.test_outer.test_outer"
    assert {dst for src, dst in calls if src == outer} == {
        "tests.conftest.filled",
        "app.Store.get",
    }
    assert {dst for src, dst in calls if src == inner} == {
        "tests.conftest.filled",
        "tests.sub.conftest.store",
        "app.Cache.get",
    }


def test_parametrize_reads_every_literal_form(tmp_path: Path) -> None:
    calls = _calls(
        tmp_path,
        {
            "tests/conftest.py": """import pytest
from app import Store
@pytest.fixture
def store(): return Store()
@pytest.fixture
def cache(): return Store()
""",
            "tests/test_forms.py": """import pytest
@pytest.mark.parametrize("store", [0], indirect=["store"])
def test_indirect_list(store): pass
@pytest.mark.parametrize("store, cache", [(0, 1)], indirect=("cache",))
def test_one_indirect(store, cache): pass
@pytest.mark.parametrize("store", [0], True)
def test_indirect_by_position(store): pass
@pytest.mark.parametrize(["store"], [[0]])
def test_list(store): pass
@pytest.mark.parametrize(("store", "cache"), [(0, 1)])
def test_tuple(store, cache): pass
@pytest.mark.parametrize(argnames="store", argvalues=[0])
def test_keyword(store): pass
@pytest.mark.parametrize("store", [0])
class TestMarked:
    def test_class(self, store, cache): pass
""",
            "tests/test_module.py": """import pytest
pytestmark = [pytest.mark.parametrize("store", [0])]
def test_marked(store, cache): pass
""",
        },
    )
    store, cache = "tests.conftest.store", "tests.conftest.cache"
    found: dict[str, set[str]] = {}
    for src, dst in calls:
        found.setdefault(src.rpartition(".")[2], set()).add(dst)
    assert found.get("test_indirect_list") == {store}
    assert found.get("test_one_indirect") == {cache}
    assert found.get("test_indirect_by_position") == {store}
    assert found.get("test_class") == {cache}
    assert found.get("test_marked") == {cache}
    assert not {"test_list", "test_tuple", "test_keyword"} & set(found)


def test_usefixtures_marks_request_fixtures(tmp_path: Path) -> None:
    calls = _calls(
        tmp_path,
        {
            "tests/conftest.py": """import pytest
@pytest.fixture
def one(): pass
@pytest.fixture
def two(): pass
@pytest.fixture
def three(): pass
""",
            "tests/test_marks.py": """import pytest
from pytest import mark
pytestmark = pytest.mark.usefixtures("three")
@mark.usefixtures("one")
class TestMarked:
    pytestmark = [pytest.mark.slow, pytest.mark.usefixtures("two")]
    def test_all(self): pass
@pytest.mark.usefixtures("one", "two")
def test_two(): pass
def test_module(): pass
""",
        },
    )
    fixtures = {
        src.rpartition(".")[2]: {
            dst.rpartition(".")[2] for caller, dst in calls if caller == src
        }
        for src, _ in calls
    }
    assert fixtures == {
        "test_all": {"one", "two", "three"},
        "test_two": {"one", "two", "three"},
        "test_module": {"three"},
    }


def test_fixtures_of_a_base_class_are_inherited(tmp_path: Path) -> None:
    calls = _calls(
        tmp_path,
        {
            "tests/base.py": """import pytest
from app import Store, Cache
class Root:
    @pytest.fixture
    def store(self): return Cache()
class Base(Root):
    @pytest.fixture
    def store(self): return Store()
    @pytest.fixture(autouse=True)
    def clean(self): pass
@pytest.mark.usefixtures("other")
class Marked: pass
""",
            "tests/test_child.py": """import pytest
from tests.base import Base, Marked
from app import Cache
@pytest.fixture
def store(): return Cache()
@pytest.fixture
def other(): pass
class TestChild(Base, Marked):
    def test_get(self, store): store.get()
""",
        },
    )
    assert {dst for src, dst in calls if src.endswith("TestChild.test_get")} == {
        "tests.base.Base.store",
        "tests.base.Base.clean",
        "tests.test_child.other",
        "app.Store.get",
    }


def test_a_fixture_decorator_is_known_by_what_its_name_imports(tmp_path: Path) -> None:
    calls = _calls(
        tmp_path,
        {
            "tests/tools.py": "from pytest import fixture\n",
            "tests/conftest.py": """import pytest as pt
from pytest import fixture as fx
from tests.tools import fixture as ours
from app import Store
@fx
def store(): return Store()
@pt.fixture(autouse=True)
def clean(): pass
@ours
def passed_on(): return Store()
""",
            "tests/other.py": "def fixture(fn): return fn\n",
            "tests/test_names.py": """from tests.other import fixture
@fixture
def lookalike(): pass
def test_store(store): store.get()
def test_passed_on(passed_on): passed_on.get()
def test_lookalike(lookalike): pass
""",
        },
    )

    def reached(test: str) -> set[str]:
        return {dst for src, dst in calls if src == f"tests.test_names.{test}"}

    clean = "tests.conftest.clean"
    assert reached("test_store") == {clean, "tests.conftest.store", "app.Store.get"}
    assert reached("test_passed_on") == {
        clean,
        "tests.conftest.passed_on",
        "app.Store.get",
    }
    assert reached("test_lookalike") == {clean}


def test_imported_fixtures_belong_to_the_importing_module(tmp_path: Path) -> None:
    calls = _calls(
        tmp_path,
        {
            "tests/fixtures.py": """import pytest
from app import Store
@pytest.fixture
def store(): return Store()
@pytest.fixture(name="named")
def _named(): return Store()
@pytest.fixture
def starred(): return Store()
""",
            "tests/again.py": "from tests.fixtures import store\n",
            "tests/plugins.py": """from tests.fixtures import *
""",
            "tests/conftest.py": "from tests.plugins import *\n",
            "tests/test_imports.py": """from tests.again import store
from tests.fixtures import store as renamed, _named
def test_store(store): store.get()
def test_renamed(renamed): renamed.get()
def test_named(named): named.get()
def test_starred(starred): starred.get()
def test_private(_named): pass
""",
        },
    )
    fixtures = {
        src.rpartition(".")[2]: dst
        for src, dst in calls
        if dst.startswith("tests.fixtures.")
    }
    assert fixtures == {
        "test_store": "tests.fixtures.store",
        "test_renamed": "tests.fixtures.store",
        "test_named": "tests.fixtures._named",
        "test_starred": "tests.fixtures.starred",
    }
    assert {src.rpartition(".")[2] for src, dst in calls if dst == "app.Store.get"} == {
        "test_store",
        "test_renamed",
        "test_named",
        "test_starred",
    }


def test_an_override_of_an_autouse_fixture_is_autouse(tmp_path: Path) -> None:
    calls = _calls(
        tmp_path,
        {
            "tests/conftest.py": """import pytest
@pytest.fixture(autouse=True)
def clean(): pass
""",
            "tests/sub/conftest.py": """import pytest
@pytest.fixture
def clean(): pass
""",
            "tests/sub/test_clean.py": "def test_clean(): pass\n",
        },
    )
    assert calls == {("tests.sub.test_clean.test_clean", "tests.sub.conftest.clean")}


def test_a_rebound_parameter_loses_the_fixtures_type(tmp_path: Path) -> None:
    calls = _calls(
        tmp_path,
        {
            "tests/test_rebound.py": """import pytest
from app import Store, Cache
from unknown import opaque
@pytest.fixture
def store(): return Store()
def test_opaque(store):
    store = opaque()
    store.get()
def test_known(store):
    store = Cache()
    store.get()
""",
        },
    )
    assert {(s.rpartition(".")[2], d) for s, d in calls if d.startswith("app.")} == {
        ("test_known", "app.Cache.get")
    }


def test_a_generator_fixture_hands_over_what_it_yields(tmp_path: Path) -> None:
    calls = _calls(
        tmp_path,
        {
            "tests/conftest.py": """import pytest
from collections.abc import AsyncIterator, Generator, Iterator
from app import Store
resources = [Store()]
@pytest.fixture
def one() -> Iterator[Store]:
    yield resources[0]
@pytest.fixture
def two() -> Generator[Store, None, None]:
    yield resources[0]
@pytest.fixture
async def three() -> AsyncIterator[Store]:
    yield resources[0]
@pytest.fixture
def all_of_them() -> Iterator[Store]:
    yield from resources
@pytest.fixture
def unknown():
    yield from Store()
@pytest.fixture
def first():
    yield Store()
    print((yield))
""",
            "tests/test_yield.py": """def test_one(one): one.get()
def test_two(two): two.get()
def test_three(three): three.get()
def test_all(all_of_them): all_of_them.get()
def test_unknown(unknown): unknown.get()
def test_first(first): first.get()
""",
        },
    )
    assert {src.rpartition(".")[2] for src, dst in calls if dst == "app.Store.get"} == {
        "test_one",
        "test_two",
        "test_three",
        "test_all",
        "test_first",
    }


@pytest.mark.index_engine("python=python")
def test_nothing_kept_between_tests_holds_a_syntax_node(tmp_path: Path) -> None:
    root = tmp_path / "project"
    _write(root, "app.py", _APP)
    _write(
        root,
        "tests/test_many.py",
        """import pytest
from app import Store
@pytest.fixture
def store(): return Store()
"""
        + "".join(f"def test_{n}(store): store.get()\n" for n in range(20)),
    )
    parsers, queries = load_parsers()
    updater = GraphUpdater(MagicMock(), root, parsers, queries)
    updater.run()
    engine = updater.factory.type_inference.python_type_inference
    fixtures, answers = engine.fixtures, engine._answers
    assert answers._final
    assert not answers._asked
    assert not answers._open
    assert not answers._waiting
    held: list[object] = [
        fixtures._scopes,
        fixtures._chains,
        fixtures._last,
        answers._final,
    ]
    seen = 0
    while held:
        value = held.pop()
        seen += 1
        assert not isinstance(value, Node)
        if isinstance(value, dict):
            held += [*value.keys(), *value.values()]
        elif isinstance(value, tuple | list | set | frozenset):
            held += list(value)
        elif is_dataclass(value):
            held += [getattr(value, field.name) for field in fields(value)]
    assert seen > 10


def test_a_renamed_fixture_decorator_is_not_a_reached_test(tmp_path: Path) -> None:
    root = tmp_path / "project"
    _write(root, "app.py", _APP)
    _write(
        root,
        "tests/test_all.py",
        """from pytest import fixture as fx
from app import Store
@fx
def store():
    store = Store()
    store.get()
    return store
def test_get(store): pass
""",
    )
    graph = _StatefulIngestor()
    parsers, queries = load_parsers()
    GraphUpdater(graph, root, parsers, queries).run()
    name = "project.app.Store.get"
    prefix = "project.tests.test_all."
    reached = tests_reaching(graph.fetch_all, "project", name)
    assert [row["qualified_name"] for row in reached] == [prefix + "test_get"]
    # The walk stops at the fixture, before what requests it.
    assert tests_reaching(graph.fetch_all, "project", name, 1) == []


_NAMED = """import pytest
@pytest.fixture(name="store", autouse=True)
def _store(): return 1
@pytest.fixture
def cache(store): return store
"""


def _rename(root: Path, old: str, new: str) -> RenameReport:
    graph = _StatefulIngestor()
    parsers, queries = load_parsers()
    GraphUpdater(graph, root, parsers, queries).run()
    return rename(root, graph.fetch_all, "project", f"project.{old}", new)


def test_a_fixture_named_by_its_decorator_is_renamed(tmp_path: Path) -> None:
    root = tmp_path / "project"
    _write(root, "conftest.py", _NAMED)
    _write(root, "test_it.py", "def test_store(store): pass\n")
    report = _rename(root, "conftest._store", "_make_store")
    assert report.applied, report.message
    text = (root / "conftest.py").read_text(encoding="utf-8")
    assert text == _NAMED.replace("def _store", "def _make_store")


def test_a_fixture_its_tests_name_is_not_renamed_under_them(tmp_path: Path) -> None:
    root = tmp_path / "project"
    _write(root, "conftest.py", _NAMED)
    _write(root, "test_it.py", "def test_cache(cache): pass\n")
    with pytest.raises(RenameRefused) as refused:
        _rename(root, "conftest.cache", "cached")
    assert "project.test_it.test_cache" in str(refused.value)
    assert 'name="cache"' in str(refused.value)
    assert (root / "conftest.py").read_text(encoding="utf-8") == _NAMED


@pytest.mark.parametrize(
    ("decorators", "renamed"),
    [
        ('@label(name="x")\n@pytest.fixture', False),
        ('@label(name="x")\n@pytest.fixture(name="shop")', True),
        ('@made(name="shop")', True),
    ],
)
def test_only_the_fixture_decorator_names_a_fixture(
    tmp_path: Path, decorators: str, renamed: bool
) -> None:
    """The `name` of another decorator says nothing about what tests request."""
    root = tmp_path / "project"
    _write(
        root,
        "conftest.py",
        "import pytest\nfrom pytest import fixture as made\n"
        "from labels import label\n"
        f"{decorators}\ndef store(): return 1\n",
    )
    _write(root, "test_it.py", "def test_store(store, shop): pass\n")
    if renamed:
        assert _rename(root, "conftest.store", "make_store").applied
        return
    with pytest.raises(RenameRefused) as refused:
        _rename(root, "conftest.store", "make_store")
    assert "project.test_it.test_store" in str(refused.value)


def test_a_fixtures_parameters_change_without_its_tests(tmp_path: Path) -> None:
    root = tmp_path / "project"
    _write(root, "conftest.py", _NAMED)
    _write(root, "test_it.py", "def test_cache(cache): pass\n")
    graph = _StatefulIngestor()
    parsers, queries = load_parsers()
    GraphUpdater(graph, root, parsers, queries).run()
    report = change_signature(
        root,
        graph.fetch_all,
        "project",
        "project.conftest.cache",
        ["store", "tmp_path"],
    )
    assert report.applied, report
    assert "def cache(store, tmp_path)" in (root / "conftest.py").read_text(
        encoding="utf-8"
    )
