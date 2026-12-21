"""Python instance and class attributes populated outside __init__ (#3164)."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag.tests.test_rename_op import _index, _write

_MODELS = """class Store:
    def get(self): return 1
    def put(self): pass
class Cache:
    def get(self): return 2
"""


def _calls(tmp_path: Path, source: str, base: str = "") -> dict[tuple[str, str], str]:
    root = tmp_path / "project"
    _write(root, "models.py", _MODELS)
    _write(root, "cases.py", "from models import Store, Cache\n" + source)
    if base:
        _write(root, "base.py", base)
    graph = _index(root, MagicMock())
    prefix = f"{graph.project}."
    return {
        (a.removeprefix(prefix), b.removeprefix(prefix)): p["resolution"]
        for a, rel, b, p in graph.edges
        if rel == "CALLS"
    }


@pytest.mark.parametrize(
    "setup",
    [
        "def __init__(self): self.store = Store()",
        "def setUp(self): self.store = Store()",
        "def setup_method(self, method): self.store = Store()",
        "async def asyncSetUp(self): self.store = Store()",
        "@classmethod\n    def setUpClass(cls): cls.store = Store()",
        "@classmethod\n    def setUpTestData(cls): cls.store = Store()",
        "def connect(self): self.store = Store()",
        "def connect(self):\n        if self.store is None: self.store = Store()",
        "def cache(self): self.store: Store | None = None\n    def open(self): self.store = Store()",
        "def connect(self, client: Store): self.store = client",
    ],
)
def test_setup_attributes_are_visible_in_sibling_methods_and_on_typed_receivers(
    tmp_path: Path, setup: str
) -> None:
    calls = _calls(
        tmp_path,
        f"""class Client:
    {setup}
    def test_get(self): return self.store.get()
    def test_put(self): self.store.put()
def fetch(client: Client): return client.store.get()
""",
    )
    for caller, method in [
        ("Client.test_get", "get"),
        ("Client.test_put", "put"),
        ("fetch", "get"),
    ]:
        assert calls.get((f"cases.{caller}", f"models.Store.{method}")) == "exact", (
            calls
        )


def test_inherited_setup_and_local_override(tmp_path: Path) -> None:
    calls = _calls(
        tmp_path,
        """from base import Base
class Child(Base):
    def read(self): return self.store.get()
class Override(Base):
    def local(self):
        self.store = Cache()
        return self.store.get()
def external(child: Child): return child.store.get()
""",
        "from models import Store\nclass Base:\n    def setUp(self): self.store = Store()\n",
    )
    assert calls.get(("cases.Child.read", "models.Store.get")) == "exact", calls
    assert calls.get(("cases.external", "models.Store.get")) == "exact", calls
    assert calls.get(("cases.Override.local", "models.Cache.get")) == "exact", calls


def test_conflicts_and_unrelated_receivers_do_not_decide_an_attribute(
    tmp_path: Path,
) -> None:
    calls = _calls(
        tmp_path,
        """class Test:
    def left(self): self.store=Store()
    def right(self): self.store=Cache()
    def run(self): return self.store.get()
class Other:
    def setup(self):
        def nested(self):
            self.only=Store()
    @staticmethod
    def configure(self): self.only=Store()
    def run(self): return self.only.get()
""",
    )
    assert not [
        (src, dst)
        for (src, dst) in calls
        if src.endswith(".run") and dst.endswith(".get")
    ], calls


def test_last_unconditional_write_wins_only_within_its_method(tmp_path: Path) -> None:
    calls = _calls(
        tmp_path,
        """class Client:
    def connect(self):
        self.store = Store()
        self.store = Cache()
    def read(self): return self.store.get()
class Maybe:
    def setup(self, flag):
        self.store = Store()
        if flag:
            self.store = Cache()
    def read(self): return self.store.get()
def fetch(client: Client): return client.store.get()
""",
    )
    assert {
        (caller, callee): resolution
        for (caller, callee), resolution in calls.items()
        if callee.endswith(".get")
    } == {
        ("cases.Client.read", "models.Cache.get"): "exact",
        ("cases.fetch", "models.Cache.get"): "exact",
    }
