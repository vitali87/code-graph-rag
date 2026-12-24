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


def test_untyped_write_invalidates_sibling_method_type(tmp_path: Path) -> None:
    # Greptile P1, PR #4128: an untyped replacement in another method makes the
    # shared attribute type uncertain rather than leaving Store looking exact.
    calls = _calls(
        tmp_path,
        """class Client:
    def connect(self): self.store = Store()
    def replace(self, value): self.store = value
    def read(self): return self.store.get()
def fetch(client: Client): return client.store.get()
""",
    )
    assert not [
        (src, dst)
        for (src, dst), res in calls.items()
        if dst.endswith(".get") and res == "exact"
    ], calls


def test_child_conflicting_or_untyped_writes_block_base_attribute_type(
    tmp_path: Path,
) -> None:
    # Greptile P1, PR #4128: conflicting or untyped writes on a subclass must
    # not fall back to the base class's setUp() attribute type.
    calls = _calls(
        tmp_path,
        """from base import Base
class ConflictingChild(Base):
    def left(self): self.store = Store()
    def right(self): self.store = Cache()
    def read(self): return self.store.get()
class UntypedChild(Base):
    def replace(self, value): self.store = value
    def read(self): return self.store.get()
def use_conflict(child: ConflictingChild): return child.store.get()
def use_untyped(child: UntypedChild): return child.store.get()
""",
        "from models import Store\nclass Base:\n    def setUp(self): self.store = Store()\n",
    )
    assert not [
        (src, dst)
        for (src, dst), res in calls.items()
        if dst.endswith(".get") and res == "exact"
    ], calls


def test_early_return_or_raise_preserves_prior_branch_attribute_type(
    tmp_path: Path,
) -> None:
    # Greptile P1, PR #4128: a branch that returns or raises leaves its write
    # visible even when a later top-level statement writes a different type.
    calls = _calls(
        tmp_path,
        """class EarlyReturn:
    def setup(self, flag):
        if flag:
            self.store = Store()
            return
        self.store = Cache()
    def read(self): return self.store.get()
class EarlyRaise:
    def setup(self, flag):
        if flag:
            self.store = Store()
            raise RuntimeError()
        self.store = Cache()
    def read(self): return self.store.get()
class GuardBeforeWrites:
    def setup(self, flag):
        if flag:
            return
        self.store = Store()
        self.store = Cache()
    def read(self): return self.store.get()
def use_return(obj: EarlyReturn): return obj.store.get()
def use_raise(obj: EarlyRaise): return obj.store.get()
def use_guard(obj: GuardBeforeWrites): return obj.store.get()
""",
    )
    assert {
        (caller, callee): resolution
        for (caller, callee), resolution in calls.items()
        if callee.endswith(".get") and resolution == "exact"
    } == {
        ("cases.GuardBeforeWrites.read", "models.Cache.get"): "exact",
        ("cases.use_guard", "models.Cache.get"): "exact",
    }


def test_equivalent_type_spellings_do_not_conflict(tmp_path: Path) -> None:
    # Codex P2, PR #4128: `Store()` and `models.Store()` (and `models.Store`
    # annotation) refer to the same class and must not cancel each other out.
    calls = _calls(
        tmp_path,
        """import models
from models import Store as StoreAlias
class Client:
    def __init__(self):
        self.store = Store()
    def reset(self):
        self.store = models.Store()
    def swap_alias(self):
        self.store = StoreAlias()
    def read(self):
        return self.store.get()
def fetch(client: Client):
    return client.store.get()
""",
    )
    assert calls.get(("cases.Client.read", "models.Store.get")) == "exact", calls
    assert calls.get(("cases.fetch", "models.Store.get")) == "exact", calls


def test_rebound_annotated_parameter_does_not_leak_stale_attribute_type(
    tmp_path: Path,
) -> None:
    # Codex P2, PR #4128: reassigning an annotated parameter before assigning
    # `self.store = client` must not propagate the stale parameter type.
    calls = _calls(
        tmp_path,
        """class Rebound:
    def setup(self, client: Store):
        client = Cache()
        self.store = client
    def read(self):
        return self.store.get()
class ReboundInLoop:
    def setup(self, client: Store, items):
        for _ in items:
            self.store = client
            client = Cache()
    def read(self):
        return self.store.get()
class BoundBeforeRebind:
    def setup(self, client: Store):
        self.store = client
        client = Cache()
    def read(self):
        return self.store.get()
def use_rebound(obj: Rebound):
    return obj.store.get()
def use_loop(obj: ReboundInLoop):
    return obj.store.get()
def use_before(obj: BoundBeforeRebind):
    return obj.store.get()
""",
    )
    assert {
        (caller, callee): resolution
        for (caller, callee), resolution in calls.items()
        if callee.endswith(".get") and resolution == "exact"
    } == {
        ("cases.BoundBeforeRebind.read", "models.Store.get"): "exact",
        ("cases.use_before", "models.Store.get"): "exact",
    }


def test_shadowed_import_in_setup_method_does_not_bind_shared_attribute(
    tmp_path: Path,
) -> None:
    # Greptile P1, PR #4128: a parameter or local hiding an imported module or
    # class (`def setup(self, models): self.store = models.Store()`) must not
    # be re-normalized onto the imported class for sibling methods or callers.
    calls = _calls(
        tmp_path,
        """import models
class ParamShadowsModule:
    def setup(self, models):
        self.store = models.Store()
    def read(self):
        return self.store.get()
class LocalShadowsModule:
    def setup(self, factory):
        models = factory
        self.store = models.Store()
    def read(self):
        return self.store.get()
class ParamShadowsClass:
    def setup(self, Store):
        self.store = Store()
    def read(self):
        return self.store.get()
def use_param_mod(obj: ParamShadowsModule):
    return obj.store.get()
def use_local_mod(obj: LocalShadowsModule):
    return obj.store.get()
def use_param_cls(obj: ParamShadowsClass):
    return obj.store.get()
""",
    )
    assert not [
        (src, dst)
        for (src, dst), res in calls.items()
        if dst.endswith(".get") and res == "exact"
    ], calls


def test_annotated_param_not_blocked_by_body_shadow_of_type_name(
    tmp_path: Path,
) -> None:
    # Greptile P1, PR #4128: parameter annotations evaluate outside the method
    # body, so binding `Store = None` or `models = None` in the body must not
    # drop the shared attribute type copied from `client: Store` or
    # `client: models.Store`.
    calls = _calls(
        tmp_path,
        """import models
from models import Store
class BareAnnotatedParam:
    def setup(self, client: Store):
        self.store = client
        Store = None
    def read(self):
        return self.store.get()
class DottedAnnotatedParam:
    def setup(self, client: models.Store):
        self.store = client
        models = None
    def read(self):
        return self.store.get()
def use_bare(obj: BareAnnotatedParam):
    return obj.store.get()
def use_dotted(obj: DottedAnnotatedParam):
    return obj.store.get()
""",
    )
    assert {
        (caller, callee): resolution
        for (caller, callee), resolution in calls.items()
        if callee.endswith(".get") and resolution == "exact"
    } == {
        ("cases.BareAnnotatedParam.read", "models.Store.get"): "exact",
        ("cases.DottedAnnotatedParam.read", "models.Store.get"): "exact",
        ("cases.use_bare", "models.Store.get"): "exact",
        ("cases.use_dotted", "models.Store.get"): "exact",
    }


def test_enclosing_function_shadow_blocks_annotated_param_attribute(
    tmp_path: Path,
) -> None:
    # Greptile P1, PR #4128: a parameter annotation evaluates in enclosing
    # function scopes, so `def build(Store): class Client: def setup(self,
    # client: Store)` must not resolve `Store` to the imported class.
    calls = _calls(
        tmp_path,
        """import models
from models import Store, Cache
def build(Store):
    class Client:
        def setup(self, client: Store):
            self.store = client
        def read(self):
            return self.store.get()
    return Client
def build_mod(models):
    class Client:
        def setup(self, client: models.Store):
            self.store = client
        def read(self):
            return self.store.get()
    return Client
build(Cache)
""",
    )
    assert not [
        (src, dst)
        for (src, dst), res in calls.items()
        if dst.endswith(".get") and res == "exact"
    ], calls


def test_factory_return_type_not_blocked_by_enclosing_function_shadow(
    tmp_path: Path,
) -> None:
    # Greptile P1, PR #4128: a module-level factory's return annotation
    # (`def make_store() -> models.Store`) belongs to the module, so an
    # enclosing `def build(models)` must not drop `self.store`'s type.
    calls = _calls(
        tmp_path,
        """import models
def make_store() -> models.Store:
    return models.Store()
def build(models):
    class Client:
        def setup(self):
            self.store = make_store()
        def read(self):
            return self.store.get()
    return Client
""",
    )
    assert {
        (caller, callee): resolution
        for (caller, callee), resolution in calls.items()
        if caller.endswith(".read")
        and callee.endswith(".get")
        and resolution == "exact"
    } == {
        ("cases.build.Client.read", "models.Store.get"): "exact",
    }


def test_local_shadow_of_same_module_class_is_ignored(tmp_path: Path) -> None:
    # CodeRabbit Major, PR #4128: a parameter or local variable shadowing a
    # same-module (unimported) class (`def setup(self, LocalStore): self.store =
    # LocalStore()`) must not resolve to the module's class, while a parameter
    # annotation still evaluates outside the method body.
    calls = _calls(
        tmp_path,
        """class LocalStore:
    def get(self):
        return 1
class ParamShadow:
    def setup(self, LocalStore):
        self.store = LocalStore()
    def read(self):
        return self.store.get()
class BodyShadow:
    def setup(self):
        LocalStore = Cache
        self.store = LocalStore()
    def read(self):
        return self.store.get()
def build(LocalStore):
    class EnclosingShadow:
        def setup(self, client: LocalStore):
            self.store = client
        def read(self):
            return self.store.get()
    return EnclosingShadow
class AnnotationKept:
    def setup(self, client: LocalStore):
        self.store = client
        LocalStore = None
    def read(self):
        return self.store.get()
""",
    )
    assert {
        (caller, callee): resolution
        for (caller, callee), resolution in calls.items()
        if caller.endswith(".read")
        and callee.endswith(".get")
        and resolution == "exact"
    } == {
        ("cases.AnnotationKept.read", "cases.LocalStore.get"): "exact",
    }


def test_shadowed_factory_callee_is_ignored(tmp_path: Path) -> None:
    # CodeRabbit Major, PR #4128: a parameter or local variable shadowing a
    # module-level factory (`def setup(self, make_store): self.store =
    # make_store()`) or class factory (`LocalStore.create()`) must not infer the
    # module factory's return type, while an unshadowed factory call still does.
    calls = _calls(
        tmp_path,
        """class LocalStore:
    @classmethod
    def create(cls) -> "LocalStore":
        return cls()
    def get(self):
        return 1
def make_store() -> LocalStore:
    return LocalStore()
class ShadowedFactoryParam:
    def setup(self, make_store):
        self.store = make_store()
    def read(self):
        return self.store.get()
class ShadowedClassFactoryParam:
    def setup(self, LocalStore):
        self.store = LocalStore.create()
    def read(self):
        return self.store.get()
class UnshadowedFactory:
    def setup(self):
        self.store = make_store()
    def read(self):
        return self.store.get()
""",
    )
    assert {
        (caller, callee): resolution
        for (caller, callee), resolution in calls.items()
        if caller.endswith(".read")
        and callee.endswith(".get")
        and resolution == "exact"
    } == {
        ("cases.UnshadowedFactory.read", "cases.LocalStore.get"): "exact",
    }


def test_shadowed_conditional_call_branch_stays_ambiguous(tmp_path: Path) -> None:
    # Greptile P1, PR #4128: rejecting a locally shadowed call branch in a
    # conditional expression must keep an unknown branch in the candidate union
    # so the other branch is not promoted to an exact call, while `Cache() if
    # flag else None` still resolves as exact.
    calls = _calls(
        tmp_path,
        """def run(Store, flag):
    value = Store() if flag else Cache()
    return value.get()
def run_unshadowed(flag):
    value = Store() if flag else Cache()
    return value.get()
def run_optional(flag):
    value = Cache() if flag else None
    return value.get()
""",
    )
    assert calls.get(("cases.run", "models.Cache.get")) == "overload", calls
    assert calls.get(("cases.run_unshadowed", "models.Store.get")) == "overload", calls
    assert calls.get(("cases.run_unshadowed", "models.Cache.get")) == "overload", calls
    assert calls.get(("cases.run_optional", "models.Cache.get")) == "exact", calls
