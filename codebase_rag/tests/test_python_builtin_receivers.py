"""Issue #2859: a method call on a Python builtin value binds to no first-party method.

`"-".join(parts)`, `{}.get(k)`, `d = {}; d.get(k)` and `self.cache = {}; self.cache.get(k)`
call `str.join`, `dict.get`, ... but nothing typed a literal receiver, so
the call fell to the bare-name trie and bound to whichever first-party class
defines a method of that name: rich's `Text.join` collected every
`"".join(...)` in the project as a caller.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from codebase_rag.tests.test_rename_op import RecordedGraph, _index, _write

LIB = (
    "class Text:\n    def join(self, parts):\n        return parts\n\n\n"
    "class Bag:\n"
    "    def get(self, k):\n        return k\n\n"
    "    def append(self, x):\n        return x\n\n"
    "    def update(self, x):\n        return x\n\n"
    "    def strip(self):\n        return 1\n\n"
    "    def count(self, x):\n        return x\n\n\n"
    "class Number:\n    def bit_length(self):\n        return 1\n"
)

APP = (
    "from typing import Optional\n\nfrom lib import Bag\n\n\n"
    'def s_join():\n    return "-".join(["a", "b"])\n\n\n'
    'def fs_join(x):\n    return f"{x}".join([])\n\n\n'
    'def d_get():\n    return {}.get("k")\n\n\n'
    "def l_append():\n    return [].append(1)\n\n\n"
    "def dc_get():\n    return {k: 1 for k in 'ab'}.get('a')\n\n\n"
    "def b_strip():\n    return b'x'.strip()\n\n\n"
    "def set_update():\n    return {1, 2}.update([3])\n\n\n"
    "def tuple_count():\n    return (1, 2).count(1)\n\n\n"
    'def local_get():\n    d = {}\n    return d.get("k")\n\n\n'
    "def local_append():\n    items = []\n    items.append(1)\n    return items\n\n\n"
    'def local_strip():\n    s = "x"\n    return s.strip()\n\n\n'
    "def annotated(d: dict):\n    return d.get(1)\n\n\n"
    "class App:\n"
    "    def __init__(self):\n"
    "        self.cache = {}\n        self.log = []\n        self.bag = Bag()\n\n"
    "    def lookup(self, k):\n        return self.cache.get(k)\n\n"
    "    def record(self, x):\n        self.log.append(x)\n\n"
    "    def fetch(self, k):\n        return self.bag.get(k)\n\n\n"
    "def real_bag():\n    b = Bag()\n    return b.get(1)\n\n\n"
    "def untyped(x):\n    return x.get(1)\n\n\n"
    "def loop_keys():\n    d = {}\n    for k in d:\n        k.get(1)\n\n\n"
    "def loop_bags():\n    for b in [Bag(), Bag()]:\n        b.get(1)\n\n\n"
    'def no_counterpart():\n    return "abc".upper()\n\n\n'
    # Bot review on PR #2912.
    "class Store:\n"
    "    def __init__(self):\n        self.cache: dict = {}\n\n"
    "    def lookup(self, k):\n        return self.cache.get(k)\n\n\n"
    "def chars_strip(chars: str):\n    for ch in chars:\n        ch.strip()\n\n\n"
    "def make_bag() -> Bag:\n    return Bag()\n\n\n"
    "def factory_reassigned():\n    x = {}\n    x = make_bag()\n    return x.get(1)\n\n\n"
    "def bag_then_literal():\n"
    "    x = Bag()\n    first = x.get(1)\n    x = {}\n    return first\n\n\n"
    # Bot review on PR #2912: an optional builtin annotation is that builtin.
    "class OptionalStore:\n"
    "    def __init__(self):\n"
    "        self.cache: dict | None = {}\n"
    "        self.legacy: Optional[dict] = None\n"
    "        self.seq: None | list = []\n\n"
    "    def lookup(self, k):\n        return self.cache.get(k)\n\n"
    "    def lookup_legacy(self, k):\n        return self.legacy.get(k)\n\n"
    "    def count_seq(self, x):\n        return self.seq.count(x)\n\n\n"
    # Bot review on PR #2912: an int literal receiver is written in
    # parentheses, often signed.
    "def paren_int():\n    return (1).bit_length()\n\n\n"
    "def neg_int():\n    return (-1).bit_length()\n\n\n"
    "def local_neg():\n    n = -1\n    return n.bit_length()\n\n\n"
    "def local_paren():\n    n = (2)\n    return n.bit_length()\n\n\n"
    "def local_neg_name(x):\n    n = -x\n    return n.bit_length()\n\n\n"
    # A walrus binds as an assignment does (#3340): a literal types its
    # target, and a non-literal one elsewhere keeps the literal from deciding.
    'def walrus_get():\n    if (d := {}) is not None:\n        return d.get("k")\n\n\n'
    # Greptile, PR #2912: a later literal reset of an attribute does not
    # retype the calls made through its earlier instance.
    "class Resets:\n"
    "    def __init__(self):\n"
    "        self.cache = Bag()\n        self.cache.get(1)\n        self.cache = {}\n\n\n"
    "def param_then_literal(x: Bag):\n"
    "    first = x.get(1)\n    x = {}\n    return first\n\n\n"
    "def walrus_then_literal():\n"
    "    if (x := make_bag()) is not None:\n        first = x.get(1)\n"
    "    x = {}\n    return first\n\n\n"
    # Greptile, PR #2912: an unpacking, a `for` or a `with` target binds the
    # name to something other than the literal too.
    "def pair() -> tuple[Bag, int]:\n    return Bag(), 1\n\n\n"
    "def unpacked_then_literal():\n"
    "    x, n = pair()\n    first = x.get(n)\n    x = {}\n    return first\n\n\n"
    "def loop_then_literal():\n"
    "    for x in [Bag()]:\n        first = x.get(1)\n    x = {}\n    return first\n\n\n"
    "def with_then_literal():\n"
    "    with make_bag() as x:\n        first = x.get(1)\n    x = {}\n    return first\n\n\n"
    # Greptile, PR #2912: a builtin left operand hands an operator to the
    # right operand's reflected method.
    "class Product:\n    def run(self):\n        return 1\n\n\n"
    "class Builder:\n"
    "    def __rtruediv__(self, other):\n        return Product()\n\n\n"
    "def reflected():\n"
    '    prefix = "root"\n    builder = Builder()\n'
    "    result = prefix / builder\n    return result.run()\n\n\n"
    # Greptile, PR #2912: `str % x` is string formatting for any `x`, so the
    # result is a `str` even when `x` defines `__rmod__`.
    "class Shaped:\n    def strip(self):\n        return 1\n\n\n"
    "class Formatter:\n"
    "    def __rmod__(self, other):\n        return Shaped()\n\n\n"
    "def formatted():\n"
    '    template = "%s"\n    item = Formatter()\n'
    "    rendered = template % item\n    return rendered.strip()\n\n\n"
    # Greptile, PR #2912: a right operand whose class subclasses `str` and
    # provides `__rmod__` runs first, so the result is what that returns.
    "class Template(str):\n"
    "    def __rmod__(self, other):\n        return Product()\n\n\n"
    "class Inherited(Template):\n    pass\n\n\n"
    "class Plain(str):\n    pass\n\n\n"
    "def subclass_formatted():\n"
    '    template = "%s"\n    rendered = template % Template("x")\n'
    "    return rendered.run()\n\n\n"
    "def inherited_formatted():\n"
    '    template = "%s"\n    rendered = template % Inherited("x")\n'
    "    return rendered.run()\n\n\n"
    "def plain_formatted():\n"
    '    template = "%s"\n    rendered = template % Plain("x")\n'
    "    return rendered.run()\n"
)
OPERATORS = """\
class Product:
    def strip(self):
        return 1

class Template(str):
    def __rmod__(self, other):
        return Product()

class Plain(str):
    pass

def formatted(item: Template | str):
    template = "%s"
    rendered = template % item
    return rendered.strip()

def subclasses(item: Plain | Template):
    template = "%s"
    rendered = template % item
    return rendered.strip()

class First:
    def strip(self):
        return 2

class Left:
    def __add__(self, other):
        return First()

class Right(Left):
    def __radd__(self, other):
        return Product()

class Other(Left):
    def __radd__(self, other):
        return First()

def mixed(left: Left, item: Right | Left):
    result = left + item
    return result.strip()

def overrides(left: Left, item: Other | Right):
    result = left + item
    return result.strip()
"""


# A first-party class imported under a builtin's name is that class.
ALIASED = (
    "from lib import Bag as dict\n\n\n"
    "def fetch(x: dict):\n    return x.get(1)\n\n\n"
    # CodeRabbit, PR #2912: a literal is the builtin whatever the name binds.
    "def literal_get():\n    d = {}\n    return d.get(1)\n\n\n"
    "class Cache:\n"
    "    def __init__(self):\n        self.data = {}\n\n"
    "    def lookup(self, k):\n        return self.data.get(k)\n"
)


@pytest.fixture(scope="module")
def graph(tmp_path_factory: pytest.TempPathFactory) -> RecordedGraph:
    root = tmp_path_factory.mktemp("builtins") / "lit"
    _write(root, "lib.py", LIB)
    _write(root, "app.py", APP)
    _write(root, "aliased.py", ALIASED)
    _write(root, "ops.py", OPERATORS)
    return _index(root, MagicMock())


def _callees(graph: RecordedGraph, caller: str, module: str = "app") -> dict[str, str]:
    prefix = f"{graph.project}."
    return {
        dst.removeprefix(prefix): str(props.get("resolution"))
        for src, rel, dst, props in graph.edges
        if rel == "CALLS" and src == f"{prefix}{module}.{caller}"
    }


def test_calls_on_builtin_values_bind_no_first_party_method(
    graph: RecordedGraph,
) -> None:
    for caller in (
        "s_join",
        "fs_join",
        "d_get",
        "l_append",
        "dc_get",
        "b_strip",
        "set_update",
        "local_get",
        "local_append",
        "local_strip",
        "App.lookup",
        "App.record",
        "Store.lookup",
        "chars_strip",
        "OptionalStore.lookup",
        "OptionalStore.lookup_legacy",
        "OptionalStore.count_seq",
        "paren_int",
        "neg_int",
        "local_neg",
        "local_paren",
        "walrus_get",
    ):
        assert not [c for c in _callees(graph, caller) if c.startswith("lib.")], caller

    for caller in ("no_counterpart", "tuple_count", "annotated"):
        assert _callees(graph, caller) == {}, caller


def test_literals_do_not_retype_instances_or_drop_with_targets(
    graph: RecordedGraph,
) -> None:
    for caller in (
        "factory_reassigned",
        "bag_then_literal",
        "walrus_then_literal",
        "Resets.__init__",
        "param_then_literal",
        "unpacked_then_literal",
        "loop_then_literal",
    ):
        assert _callees(graph, caller).get("lib.Bag.get") == "exact", caller

    # `Bag` has no `__enter__` to type `x` from, so the call keeps the name
    # fallback; the later `x = {}` typed it `dict` and dropped it.
    assert "lib.Bag.get" in _callees(graph, "with_then_literal")


def test_shadowed_builtins_name_binding_and_literals(
    graph: RecordedGraph,
) -> None:
    prefix = f"{graph.project}."
    callees = {
        dst.removeprefix(prefix)
        for src, rel, dst, _props in graph.edges
        if rel == "CALLS" and src == f"{prefix}aliased.fetch"
    }
    assert "lib.Bag.get" in callees

    for caller in ("literal_get", "Cache.lookup"):
        assert _callees(graph, caller, "aliased").get("lib.Bag.get") != "exact", caller


def test_first_party_instances_and_unknown_receivers_unchanged(
    graph: RecordedGraph,
) -> None:
    for caller in ("real_bag", "App.fetch", "loop_bags"):
        assert _callees(graph, caller) == {"lib.Bag.get": "exact"}, caller

    for caller in ("untyped", "loop_keys"):
        assert _callees(graph, caller) == {"lib.Bag.get": "heuristic"}, caller

    # Only a sign on a numeric literal is a literal; `-x` is whatever `x` is.
    assert _callees(graph, "local_neg_name") == {"lib.Number.bit_length": "heuristic"}


def test_builtin_and_subclass_reflected_operators(
    graph: RecordedGraph,
) -> None:
    assert "app.Product.run" in _callees(graph, "reflected")
    assert "app.Shaped.strip" not in _callees(graph, "formatted")
    for caller in ("subclass_formatted", "inherited_formatted"):
        assert _callees(graph, caller).get("app.Product.run") == "exact", caller
    assert "app.Product.run" not in _callees(graph, "plain_formatted")


@pytest.mark.parametrize("caller", ["formatted", "subclasses"])
def test_formatting_union_keeps_the_builtin_result(
    graph: RecordedGraph, caller: str
) -> None:
    assert _callees(graph, caller, "ops")["ops.Product.strip"] == "overload"


@pytest.mark.parametrize("caller", ["mixed", "overrides"])
def test_operator_dispatches_per_right_member(
    graph: RecordedGraph, caller: str
) -> None:
    targets = _callees(graph, caller, "ops")
    assert targets["ops.First.strip"] == "overload"
    assert targets["ops.Product.strip"] == "overload"
