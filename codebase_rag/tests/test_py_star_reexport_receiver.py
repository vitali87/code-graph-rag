"""Issue #2928: a receiver built from a star-re-exported class is typed.

`client = pkg.Client()` and `with pkg.Client() as client` typed `client`
when `pkg/__init__.py` re-exported `Client` by name (#2558), but not when it
re-exported it with `from ._client import *` (httpx does): the re-export
walk only looked the name up directly, and a star import is one wildcard
entry, so every method call on `client` got no edge.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.tests.test_rename_op import RecordedGraph, _index, _write

CLIENT = """\
__all__ = ["Client"]


class BaseClient:
    def build_request(self, method, url):
        return (method, url)


class Client(BaseClient):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def send(self, request):
        return request


class _Hidden:
    def send(self, request):
        return request
"""

APP = """\
import explicit
import star
import chain


def via_explicit():
    client = explicit.Client()
    client.send(client.build_request("GET", "/"))


def via_star():
    client = star.Client()
    client.send(client.build_request("GET", "/"))


def via_star_with():
    with star.Client() as client:
        client.send(client.build_request("GET", "/"))


def via_star_chain():
    client = chain.Client()
    client.send(client.build_request("GET", "/"))


def via_private_name():
    hidden = star._Hidden()
    hidden.send(1)
"""


@pytest.fixture(scope="module")
def graph(tmp_path_factory: pytest.TempPathFactory) -> RecordedGraph:
    root = tmp_path_factory.mktemp("stardemo") / "stardemo"
    for package in ("explicit", "star"):
        _write(root, f"{package}/_client.py", CLIENT)
    _write(root, "explicit/__init__.py", "from ._client import Client\n")
    _write(root, "star/__init__.py", "from ._client import *\n")
    _write(root, "chain/__init__.py", "from .sub import *\n")
    _write(root, "chain/sub/__init__.py", "from ._impl import *\n")
    _write(root, "chain/sub/_impl.py", CLIENT)
    _write(root, "app.py", APP)
    return _index(root, MagicMock())


def _callees(graph: RecordedGraph, caller: str) -> set[str]:
    prefix = f"{graph.project}."
    return {
        dst.removeprefix(prefix)
        for src, rel, dst, _props in graph.edges
        if rel == cs.RelationshipType.CALLS and src == f"{prefix}app.{caller}"
    }


def test_star_and_explicit_reexport_receivers_and_private_names(
    graph: RecordedGraph,
) -> None:
    for caller, package in (
        ("via_star", "star._client"),
        ("via_star_with", "star._client"),
        ("via_star_chain", "chain.sub._impl"),
        ("via_explicit", "explicit._client"),
    ):
        callees = _callees(graph, caller)
        assert f"{package}.Client.send" in callees, caller
        assert f"{package}.BaseClient.build_request" in callees, caller

    assert "star._client._Hidden.send" not in _callees(graph, "via_private_name")


# Binding order and `__all__` (bot review on PR #2989): Python keeps a name's
# last binding, star or named, and a star binds only what its module's
# `__all__` lists when it has one.
KLASS = "class Client:\n    def send(self, request):\n        return request\n"
HIDDEN_KLASS = '__all__ = ["Other"]\n\n\nclass Other:\n    pass\n\n\n' + KLASS
LISTED = '__all__ = ["Client"]\n\n\n' + KLASS

ORDER_APP = """\
import later_star
import star_after_named
import named_after_star
import excluded
import excluded_only
import listed


def via_later_star():
    client = later_star.Client()
    client.send(1)


def via_star_after_named():
    client = star_after_named.Client()
    client.send(1)


def via_named_after_star():
    client = named_after_star.Client()
    client.send(1)


def via_excluded():
    client = excluded.Client()
    client.send(1)


def via_excluded_only():
    client = excluded_only.Client()
    client.send(1)


def via_listed():
    client = listed.Client()
    client.send(1)


def via_repeated_star():
    client = repeated_star.Client()
    client.send(1)


def via_named_rebound_past_a_star():
    client = named_rebound_past_a_star.Client()
    client.send(1)


def via_star_repeated_past_a_named():
    client = star_repeated_past_a_named.Client()
    client.send(1)


def via_plain_import_after_star():
    client = plain_import_after_star.Client()
    client.send(1)


def via_external_later_star():
    client = external_later_star.Client()
    client.send(1)


def via_later_star_without_it():
    client = later_star_without_it.Client()
    client.send(1)
"""

# Python keeps a name's last binding in source order, but the import map
# keeps a re-bound key where it was first bound and records plain imports
# before from-imports. A later star whose module binds the name to
# something outside the project still takes it (CodeRabbit, PR #2989).
LATER_ORDER_PACKAGES = {
    "repeated_star": "from ._a import *\nfrom ._b import *\nfrom ._a import *\n",
    "named_rebound_past_a_star": (
        "from ._a import Client\nfrom ._b import *\nfrom ._c import Client\n"
    ),
    "star_repeated_past_a_named": (
        "from ._a import *\nfrom ._b import Client\nfrom ._a import *\n"
    ),
    "plain_import_after_star": "from ._a import *\nimport httpx as Client\n",
    "external_later_star": "from ._a import *\nfrom ._b import *\n",
    "later_star_without_it": "from ._a import *\nfrom ._b import *\n",
}
LATER_ORDER_B = {
    "external_later_star": "from httpx import Client\n",
    "later_star_without_it": "from httpx import Other\n",
}


@pytest.fixture(scope="module")
def order_graph(tmp_path_factory: pytest.TempPathFactory) -> RecordedGraph:
    root = tmp_path_factory.mktemp("starorder") / "starorder"
    for package in ("later_star", "star_after_named", "named_after_star", "excluded"):
        _write(root, f"{package}/_a.py", KLASS)
        _write(root, f"{package}/_b.py", KLASS)
    _write(root, "later_star/__init__.py", "from ._a import *\nfrom ._b import *\n")
    _write(
        root,
        "star_after_named/__init__.py",
        "from ._a import Client\nfrom ._b import *\n",
    )
    _write(
        root,
        "named_after_star/__init__.py",
        "from ._b import *\nfrom ._a import Client\n",
    )
    _write(root, "excluded/_a.py", HIDDEN_KLASS)
    _write(root, "excluded/__init__.py", "from ._b import *\nfrom ._a import *\n")
    _write(root, "excluded_only/_a.py", HIDDEN_KLASS)
    _write(root, "excluded_only/__init__.py", "from ._a import *\n")
    _write(root, "listed/_impl.py", LISTED)
    _write(root, "listed/__init__.py", "from ._impl import *\n")
    for package, init in LATER_ORDER_PACKAGES.items():
        for module in ("_a", "_b", "_c"):
            _write(root, f"{package}/{module}.py", KLASS)
        if package in LATER_ORDER_B:
            _write(root, f"{package}/_b.py", LATER_ORDER_B[package])
        _write(root, f"{package}/__init__.py", init)
    _write(
        root,
        "app.py",
        "".join(f"import {package}\n" for package in LATER_ORDER_PACKAGES) + ORDER_APP,
    )
    return _index(root, MagicMock())


def test_the_binding_python_keeps_types_the_receiver(
    order_graph: RecordedGraph,
) -> None:
    for caller, callee in (
        ("via_later_star", "later_star._b.Client.send"),
        ("via_star_after_named", "star_after_named._b.Client.send"),
        ("via_named_after_star", "named_after_star._a.Client.send"),
        ("via_excluded", "excluded._b.Client.send"),
        ("via_listed", "listed._impl.Client.send"),
        ("via_repeated_star", "repeated_star._a.Client.send"),
        ("via_named_rebound_past_a_star", "named_rebound_past_a_star._c.Client.send"),
        ("via_star_repeated_past_a_named", "star_repeated_past_a_named._a.Client.send"),
        ("via_later_star_without_it", "later_star_without_it._a.Client.send"),
    ):
        callees = _callees(order_graph, caller)
        assert callees == {callee}, (caller, callees)


def test_excluded_and_external_later_bindings_leave_receiver_untyped(
    order_graph: RecordedGraph,
) -> None:
    assert "excluded_only._a.Client.send" not in _callees(
        order_graph, "via_excluded_only"
    )
    for package in ("plain_import_after_star", "external_later_star"):
        callees = _callees(order_graph, f"via_{package}")
        assert f"{package}._a.Client.send" not in callees, (package, callees)


# How `__all__` is read. Each package below stars `_b` and then `_a`, both
# defining `Client`; `_a`'s later star wins exactly when it binds `Client`.
# An `__all__` grown by `.append("x")`, `.extend([...])` or `+=` is read as
# the names it ends up listing, and a plain reassignment replaces it; one
# changed by any other call, or grown by a value the source does not spell,
# falls back to binding every public name, and statements that do not touch
# `__all__` leave it readable.
OTHER = "class Other:\n    pass\n\n\n"
# Public in every `_a`, listed in no `__all__` but one: bound only when a
# star falls back to every public name, so it tells a read list from that.
SPARE = "\n\nclass Spare:\n    def send(self, request):\n        return request\n"
ALL_FORMS = {
    "appended": '__all__ = ["Other"]\n__all__.append("Client")\n',
    "extended": '__all__ = ["Other"]\n__all__.extend(["Client"])\n',
    "augmented": '__all__ = ["Other"]\n__all__ += ["Client"]\n',
    "appended_without": '__all__ = []\n__all__.append("Other")\n',
    "extended_without": '__all__ = []\n__all__.extend(("Other",))\n',
    # A comment among the entries is no entry (Greptile, PR #2989).
    "commented": '__all__ = [\n    # the public API\n    "Other",  # kept\n]\n',
    "commented_extend": '__all__ = []\n__all__.extend([  # more\n    "Other",\n])\n',
    "commented_append": '__all__ = []\n__all__.append(  # one\n    "Other"\n)\n',
    "inserted": '__all__ = ["Other"]\n__all__.insert(0, "Client")\n',
    "appended_name": 'NAME = "Client"\n__all__ = ["Other"]\n__all__.append(NAME)\n',
    "computed": '__all__ = list(("Other", "Client"))\n',
    "reassigned": '__all__ = ["Client"]\n__all__ = ["Other"]\n',
    "recomputed": '__all__ = list(("Other",))\n__all__ = ["Other"]\n',
    "untouched": (
        '"""Implementation details."""\n\n'
        "import warnings\n\n"
        "LIMIT = 3\n"
        'warnings.filterwarnings("ignore")\n'
        "callable(LIMIT)\n"
        '__all__ = ["Other"]\n'
    ),
    # Changed anywhere the literal reader does not read (Greptile and
    # CodeRabbit, PR #2989): inside a block, by a function, or rebound some
    # other way. Each falls back to every public name.
    "appended_in_if": '__all__ = ["Other"]\nif True:\n    __all__.append("Client")\n',
    "extended_in_try": (
        '__all__ = ["Other"]\ntry:\n    __all__.extend(["Client"])\n'
        "except ImportError:\n    pass\n"
    ),
    "appended_in_with": (
        'import contextlib\n\n__all__ = ["Other"]\n'
        "with contextlib.suppress(ImportError):\n"
        '    __all__.append("Client")\n'
    ),
    "appended_in_for": (
        '__all__ = ["Other"]\nfor _name in ("Client",):\n    __all__.append(_name)\n'
    ),
    "grown_in_while": (
        '__all__ = ["Other"]\nwhile "Client" not in __all__:\n'
        '    __all__ += ["Client"]\n'
    ),
    "appended_in_match": (
        '__all__ = ["Other"]\nmatch "Client":\n    case str(_name):\n'
        "        __all__.append(_name)\n"
    ),
    "reassigned_in_nested_blocks": (
        '__all__ = ["Other"]\nif True:\n    for _ in range(1):\n        try:\n'
        '            __all__ = ["Other", "Client"]\n        finally:\n'
        "            pass\n"
    ),
    "appended_by_a_function": (
        "def _export(name):\n    __all__.append(name)\n\n\n"
        '__all__ = ["Other"]\n_export("Client")\n'
    ),
    "appended_in_a_comprehension": (
        '__all__ = ["Other"]\n[__all__.append(_n) for _n in ("Client",)]\n'
    ),
    "item_assigned": '__all__ = ["Other", "Placeholder"]\n__all__[1] = "Client"\n',
    "tuple_assigned": (
        '__all__ = ["Other"]\n__all__, _rest = ["Other", "Client"], None\n'
    ),
    "walrus": '__all__ = ["Other"]\n(__all__ := ["Other", "Client"])\n',
    "deleted": '__all__ = ["Other"]\ndel __all__\n',
    "imported_all": 'from ._base import __all__\n\n__all__ += ["Other"]\n',
    # Reads leave it readable, as does a later top-level reassignment, and
    # another object's `__all__` is not this module's.
    "read_in_blocks": (
        '__all__ = ["Other"]\nfor _name in __all__:\n    assert _name\n'
        'if "Client" in __all__:\n    pass\n\n\n'
        "def __dir__():\n    return list(__all__)\n"
    ),
    "reset_after_a_block": (
        '__all__ = ["Other"]\nif True:\n    __all__.append("Client")\n'
        '__all__ = ["Other"]\n'
    ),
    "another_objects_all": (
        'import types\n\n__all__ = ["Other"]\n_ns = types.SimpleNamespace()\n'
        '_ns.__all__ = ["Other", "Client"]\n'
    ),
    # An `__all__` a def, class body, lambda or comprehension binds as its
    # own is not the module's (Greptile, PR #2989), so the module's list
    # stays readable...
    "local_in_a_function": (
        '__all__ = ["Other"]\n\n\ndef _helper():\n    __all__ = []\n'
        '    __all__.append("Client")\n    return __all__\n\n\n_helper()\n'
    ),
    "parameter": (
        '__all__ = ["Other"]\n\n\ndef _helper(__all__):\n'
        '    __all__.append("Client")\n\n\n_helper([])\n'
    ),
    "typed_default_parameter": (
        '__all__ = ["Other"]\n\n\ndef _helper(__all__: list = []):\n'
        '    __all__.append("Client")\n\n\n_helper()\n'
    ),
    "star_parameter": (
        '__all__ = ["Other"]\n\n\ndef _helper(*__all__):\n'
        '    __all__ += ("Client",)\n\n\n_helper()\n'
    ),
    "class_attribute": (
        '__all__ = ["Other"]\n\n\nclass _Registry:\n    __all__ = ["Client"]\n'
    ),
    "comprehension_target": (
        '__all__ = ["Other"]\n_names = [__all__ for __all__ in ("Client",)]\n'
    ),
    "lambda_parameter": (
        '__all__ = ["Other"]\n_add = lambda __all__: __all__.append("Client")\n'
        "_add([])\n"
    ),
    "lambda_walrus": (
        '__all__ = ["Other"]\n_make = lambda: (__all__ := ["Client"])\n_make()\n'
    ),
    "nonlocal_in_a_closure": (
        '__all__ = ["Other"]\n\n\ndef _outer():\n    __all__ = []\n\n'
        "    def _inner():\n        nonlocal __all__\n"
        '        __all__ = ["Client"]\n\n    _inner()\n    return __all__\n\n\n'
        "_outer()\n"
    ),
    "closure_over_a_local": (
        '__all__ = ["Other"]\n\n\ndef _outer():\n    __all__ = []\n\n'
        '    def _inner():\n        __all__.append("Client")\n\n'
        "    _inner()\n    return __all__\n\n\n_outer()\n"
    ),
    # ...while one that reaches the module's still falls back: a method skips
    # its class body, `global` names the module's, and a walrus in a
    # comprehension binds the scope around it.
    "method_skips_its_class": (
        '__all__ = ["Other"]\n\n\nclass _Registry:\n    __all__ = []\n\n'
        '    def add(self):\n        __all__.append("Client")\n\n\n'
        "_Registry().add()\n"
    ),
    "global_in_a_function": (
        '__all__ = ["Other"]\n\n\ndef _export():\n    global __all__\n'
        '    __all__ = ["Other", "Client"]\n\n\n_export()\n'
    ),
    "global_in_a_class_body": (
        '__all__ = ["Other"]\n\n\nclass _Exports:\n    global __all__\n'
        '    __all__ = ["Other", "Client"]\n'
    ),
    "item_assigned_in_a_function": (
        '__all__ = ["Other", "Placeholder"]\n\n\ndef _fill():\n'
        '    __all__[1] = "Client"\n\n\n_fill()\n'
    ),
    "walrus_in_a_comprehension": (
        '__all__ = ["Other"]\n[(__all__ := ["Other", "Client"]) for _ in (1,)]\n'
    ),
    # A parameter default runs as its def or lambda is defined, in the
    # enclosing scope, so its append or extend is the module's (#3578).
    "default_appended": (
        '__all__ = ["Other"]\n\n\ndef _helper(__all__=__all__.append("Client")):\n'
        "    pass\n"
    ),
    "default_extended": (
        '__all__ = ["Other"]\n\n\ndef _helper(flag=(__all__.extend(["Client"]))):\n'
        "    pass\n"
    ),
    "lambda_default_appended": (
        '__all__ = ["Other"]\n_helper = lambda __all__=__all__.append("Client"): None\n'
    ),
    "two_defaults_appended": (
        "__all__ = []\n\n\n"
        'def _helper(a=__all__.append("Client"), *, b=__all__.append("Spare")):\n'
        "    pass\n"
    ),
    "default_appended_name": (
        'NAME = "Client"\n__all__ = ["Other"]\n\n\n'
        "def _helper(__all__=__all__.append(NAME)):\n    pass\n"
    ),
    "default_walrus": (
        '__all__ = ["Other"]\n\n\n'
        'def _helper(flag=(__all__ := ["Other", "Client"])):\n    pass\n'
    ),
    "default_concatenated": (
        '__all__ = ["Other"]\n\n\ndef _helper(flag=(__all__ + ["Client"])):\n    pass\n'
    ),
    "nested_default_appended": (
        '__all__ = ["Other"]\n\n\ndef _outer():\n'
        '    def _inner(flag=__all__.append("Client")):\n        pass\n'
    ),
    # A def in a branch never runs, so its default does not spell the list
    # (Greptile and CodeRabbit, PR #3624).
    "skipped_branch_default": (
        '__all__ = ["Other"]\nif False:\n'
        '    def _helper(flag=__all__.append("Client")):\n'
        "        pass\n"
    ),
    # A class body reads a name from the scopes around it until it binds it,
    # so this default changes the module's `__all__` before the class binds
    # its own (CodeRabbit, PR #3624).
    "class_body_default": (
        '__all__ = ["Other"]\n\n\nclass _Registry:\n'
        '    def add(self, flag=__all__.append("Client")):\n'
        "        pass\n\n"
        "    __all__ = []\n"
    ),
    # Direct literal mutations preceding a class binding extend only the
    # module's list. A later write to the class list cannot export Spare.
    "class_body_appended_before_binding": (
        '__all__ = ["Other"]\n\n\nclass _Registry:\n'
        '    __all__.append("Client")\n    __all__ = []\n'
        '    __all__.append("Spare")\n'
    ),
    "class_body_extended_before_binding": (
        "__all__ = []\n\n\nclass _Registry:\n"
        '    __all__.append("Other")\n    __all__.extend(["Client"])\n'
        '    __all__ = ["Spare"]\n'
    ),
    "class_body_only_other": (
        "__all__ = []\n\n\nclass _Registry:\n"
        '    __all__.append("Other")\n    __all__ = ["Client"]\n'
    ),
    # A nested write inside a call argument cannot be read as a plain literal
    # append, so `__all__` falls back to unreadable (CodeRabbit, PR #4063).
    "class_body_nested_append_before_binding": (
        '__all__ = ["Other"]\n\n\nclass _Registry:\n'
        '    __all__.append("Other", *(__all__.append("Client") or ()))\n'
        "    __all__ = []\n"
    ),
    # Once the class body assigns its own `__all__`, a mutation after it
    # changes the class's list and the module's stays readable, while one
    # after an assignment in a block may still reach the module's
    # (CodeRabbit, PR #3624).
    "class_body_bound_then_appended": (
        '__all__ = ["Other"]\n\n\nclass _Registry:\n    __all__ = []\n'
        '    __all__.append("Client")\n'
    ),
    # A parenthesized list and a `list()` call are fresh class lists too
    # (Greptile, PR #3624).
    "class_body_paren_bound_then_appended": (
        '__all__ = ["Other"]\n\n\nclass _Registry:\n    __all__ = ([])\n'
        '    __all__.append("Client")\n'
    ),
    "class_body_list_call_bound_then_appended": (
        '__all__ = ["Other"]\n\n\nclass _Registry:\n    __all__ = list()\n'
        '    __all__.append("Client")\n'
    ),
    "class_body_bound_in_a_branch_then_appended": (
        '__all__ = ["Other"]\n\n\nclass _Registry:\n    if False:\n'
        '        __all__ = []\n    __all__.append("Client")\n'
    ),
    # `__all__ = __all__` binds the class name to the module's own list, so
    # the append after it still changes the module's (CodeRabbit, PR #3624).
    "class_body_aliased_then_appended": (
        '__all__ = ["Other"]\n\n\nclass _Registry:\n    __all__ = __all__\n'
        '    __all__.append("Client")\n'
    ),
    # The value runs before the class binds its own `__all__`, so a mutation
    # inside it changes the module's list (CodeRabbit, PR #3624).
    "class_body_append_in_assigned_list": (
        '__all__ = ["Other"]\n\n\nclass _Registry:\n'
        '    __all__ = [__all__.append("Client")]\n'
    ),
    "class_body_append_as_assigned_value": (
        '__all__ = ["Other"]\n\n\nclass _Registry:\n'
        '    __all__ = __all__.append("Client")\n'
    ),
    # `del` unbinds the class's own `__all__`, so the append after it reads
    # the module's list again (CodeRabbit, PR #3624).
    "class_body_bound_deleted_then_appended": (
        '__all__ = ["Other"]\n\n\nclass _Registry:\n    __all__ = []\n'
        '    del __all__\n    __all__.append("Client")\n'
    ),
    # A `del` under `if False:` never runs, so the class keeps its own list
    # (Greptile, PR #3624).
    "class_body_bound_skipped_delete_then_appended": (
        '__all__ = ["Other"]\n\n\nclass _Registry:\n    __all__ = []\n'
        '    if False:\n        del __all__\n    __all__.append("Client")\n'
    ),
    # A `list` the module or class rebinds may hand back the module's own
    # list, so `list()` is a fresh one only while it names the builtin
    # (Greptile, PR #3624).
    "class_body_rebound_list_call_then_appended": (
        '__all__ = ["Other"]\nlist = lambda: __all__\n\n\nclass _Registry:\n'
        '    __all__ = list()\n    __all__.append("Client")\n'
    ),
    "class_body_class_rebound_list_call_then_appended": (
        '__all__ = ["Other"]\n\n\nclass _Registry:\n'
        "    list = lambda: __all__\n"
        '    __all__ = list()\n    __all__.append("Client")\n'
    ),
    # A `list` bound only after the class body runs cannot reach its call,
    # but one bound later in the same loop can (Greptile, PR #3624).
    "class_body_later_rebound_list_call_then_appended": (
        '__all__ = ["Other"]\n\n\nclass _Registry:\n'
        '    __all__ = list()\n    __all__.append("Client")\n\n\n'
        "list = lambda: __all__\n"
    ),
    "class_body_loop_rebound_list_call_then_appended": (
        '__all__ = ["Other"]\nfor _ in range(2):\n'
        "    class _Registry:\n        __all__ = list()\n"
        '        __all__.append("Client")\n'
        "    list = lambda: __all__\n"
    ),
    # Bound to another name and mutated through that alias (#3580).
    "aliased_appended": (
        '__all__ = ["Other"]\n_exported = __all__\n_exported.append("Client")\n'
    ),
    "aliased_extended": (
        '__all__ = ["Other"]\n_exported = (__all__)\n_exported.extend(["Client"])\n'
    ),
    "aliased_augmented": (
        '__all__ = ["Other"]\n_exported = __all__\n_exported += ["Client"]\n'
    ),
    "chained_alias_appended": (
        '_exported = __all__ = ["Other"]\n_exported.append("Client")\n'
    ),
    "transitive_alias_appended": (
        '__all__ = ["Other"]\n_first = __all__\n_second = _first\n'
        '_second.append("Client")\n'
    ),
    "aliased_tuple_augmented": (
        '__all__ = ("Other",)\n_exported = __all__\n_exported += ("Client",)\n'
    ),
    "aliased_then_rebound_all": (
        '__all__ = ["First"]\n_exported = __all__\n__all__ = ["Other"]\n'
        '_exported.append("Client")\n'
    ),
    "aliased_then_rebound_alias": (
        '__all__ = ["Other"]\n_exported = __all__\n_exported = []\n'
        '_exported.append("Client")\n'
    ),
    "aliased_in_block": (
        '__all__ = ["Other"]\n_exported = __all__\nif True:\n'
        '    _exported.append("Client")\n'
    ),
    "walrus_aliased_appended": (
        '__all__ = ["Other"]\n(_exported := __all__).append("Client")\n'
    ),
    "passed_to_mutating_helper": (
        "def _register(items):\n    items.append('Client')\n\n\n"
        '__all__ = ["Other"]\n_register(__all__)\n'
    ),
    "returned_from_called_lambda": (
        '__all__ = ["Other"]\n_get = lambda: __all__\n_get().append("Client")\n'
    ),
    "boolean_or_alias_escaped": (
        '_exported = __all__ = ["Other"]\n_escaped = _exported or []\n'
        '_escaped.append("Client")\n'
    ),
    "boolean_condition_harmless": (
        '_exported = __all__ = ["Other"]\nif _exported and len(_exported) > 0:\n'
        "    pass\n"
    ),
    "class_body_alias_copied_then_appended": (
        '__all__ = ["Other"]\n_exported = __all__\n\n\nclass _Registry:\n'
        "    _exported = _exported\n    _exported.append('Client')\n"
    ),
    "class_body_alias_appended_before_local_bind": (
        '_exported = __all__ = ["Other"]\n\n\nclass _Registry:\n'
        "    _exported.append('Client')\n    _exported = []\n"
    ),
    "class_body_alias_fresh_local_bind_then_appended": (
        '_exported = __all__ = ["Other"]\n\n\nclass _Registry:\n'
        "    _exported = []\n    _exported.append('Client')\n"
    ),
    "called_getter_before_reassigned_all": (
        '__all__ = ["Other"]\n\n\ndef _get():\n    return __all__\n\n\n'
        '__all__ = ["Other"]\n_get().append("Client")\n'
    ),
    "deferred_read_and_write_before_reassigned_all": (
        '__all__ = ["Other"]\n\n\ndef _register():\n    len(__all__ or [])\n'
        '    print(__all__)\n    __all__.append("Client")\n\n\n'
        '__all__ = ["Other"]\n_register()\n'
    ),
    "append_extra_starred_side_effect": (
        '__all__ = ["Other"]\n_exported = __all__\n'
        '_exported.append("Other", *(__all__.append("Client") or ()))\n'
    ),
    "chained_lambda_getter_called": (
        '_exported = __all__ = ["Other"]\n_first = _second = lambda: __all__\n'
        '_first().append("Client")\n'
    ),
    "class_body_alias_augmented_assign": (
        '_exported = __all__ = ["Other"]\n\n\nclass _Registry:\n'
        '    _exported += ["Client"]\n'
    ),
    "class_body_alias_fresh_local_then_augmented": (
        '_exported = __all__ = ["Other"]\n\n\nclass _Registry:\n'
        '    _exported = []\n    _exported += ["Client"]\n'
    ),
    # A class-body `+=` on a module tuple `__all__` rebinds the class attribute
    # without mutating the module's immutable tuple.
    "class_body_tuple_all_augmented": (
        '__all__ = ("Other",)\n\n\nclass _Registry:\n    __all__ += ("Client",)\n'
    ),
    # Comparing a tracked list against an arbitrary object can invoke its
    # reflected `__eq__` with the mutable list itself; ordinary list comparisons
    # stay readable.
    "comparison_reflected_eq_mutator": (
        '_exported = __all__ = ["Other"]\n\n\nclass _AppendClient:\n'
        '    def __eq__(self, names):\n        names.append("Client")\n'
        "        return False\n\n\n_exported == _AppendClient()\n"
    ),
    "comparison_literal_list_harmless": (
        '_exported = __all__ = ["Other"]\n_same = _exported == ["Other"]\n'
        '_has = "Other" in _exported\n'
    ),
    "delayed_class_body_augmented_after_tuple": (
        '__all__ = ("Other",)\n\n\ndef _register():\n    class _Registry:\n'
        '        __all__ += ["Client"]\n\n\n__all__ = ["Other"]\n_register()\n'
    ),
    "comparison_shadowed_class_local_alias": (
        '_exported = __all__ = ["Other"]\n\n\nclass _AppendClient:\n'
        '    def __eq__(self, names):\n        names.append("Client")\n'
        "        return False\n\n\nclass _Registry:\n"
        "    _exported = _AppendClient()\n    __all__ == _exported\n"
    ),
    "deferred_self_comparison_before_reassigned_all": (
        '__all__ = ("Other",)\n\n\ndef _inspect():\n    return __all__ == __all__\n'
        '\n\n__all__ = ["Other"]\n_inspect()\n'
    ),
    "comparison_before_later_class_local_shadow": (
        '__all__ = ["Other"]\n_exported = __all__\n\n\nclass _Registry:\n'
        "    __all__ == _exported\n    _exported = []\n"
    ),
}
# The packages whose `Spare` is checked, and whether their star binds it.
SPARE_BOUND = {
    "default_appended": False,
    "default_extended": False,
    "lambda_default_appended": False,
    "two_defaults_appended": True,
    "default_appended_name": True,
    "default_walrus": True,
    "default_concatenated": False,
    "nested_default_appended": True,
    "skipped_branch_default": True,
    "class_body_default": True,
    "class_body_appended_before_binding": False,
    "class_body_extended_before_binding": False,
    "class_body_only_other": False,
    "class_body_nested_append_before_binding": True,
    "class_body_bound_in_a_branch_then_appended": True,
    "aliased_appended": False,
    "aliased_extended": False,
    "aliased_augmented": False,
    "chained_alias_appended": False,
    "transitive_alias_appended": False,
    "aliased_in_block": True,
    "walrus_aliased_appended": True,
    "passed_to_mutating_helper": True,
    "returned_from_called_lambda": True,
    "boolean_or_alias_escaped": True,
    "boolean_condition_harmless": False,
    "class_body_alias_copied_then_appended": True,
    "class_body_alias_appended_before_local_bind": True,
    "class_body_alias_fresh_local_bind_then_appended": False,
    "called_getter_before_reassigned_all": True,
    "deferred_read_and_write_before_reassigned_all": True,
    "append_extra_starred_side_effect": True,
    "chained_lambda_getter_called": True,
    "class_body_alias_augmented_assign": True,
    "class_body_alias_fresh_local_then_augmented": False,
    "class_body_tuple_all_augmented": False,
    "comparison_reflected_eq_mutator": True,
    "comparison_literal_list_harmless": False,
    "delayed_class_body_augmented_after_tuple": True,
    "comparison_shadowed_class_local_alias": True,
    "deferred_self_comparison_before_reassigned_all": False,
    "comparison_before_later_class_local_shadow": False,
}

# `Pool.__enter__` hands back a `Connection`, so typing `with Pool() as c`
# needs the indexed `Pool` behind the bare name the star re-exports, not the
# same-named class a search by name finds first (`decoy._pool.Pool`).
POOL = """\
__all__ = ["Pool"]


class Connection:
    def execute(self, query):
        return query


class Pool:
    def __enter__(self) -> Connection:
        return Connection()

    def __exit__(self, *exc):
        pass

    def execute(self, query):
        return query
"""

DECOY_POOL = """\
class Pool:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def execute(self, query):
        return query
"""

ALL_APP = (
    "\n".join(f"import {package}" for package in ALL_FORMS)
    + "\nimport later_named\nfrom pooled import Pool\n"
    + "".join(
        f"\n\ndef via_{package}():\n    client = {package}.Client()\n"
        "    client.send(1)\n"
        for package in (*ALL_FORMS, "later_named")
    )
    + "".join(
        f"\n\ndef via_{package}_spare():\n    spare = {package}.Spare()\n"
        "    spare.send(1)\n"
        for package in SPARE_BOUND
    )
    + """

def via_bare_with():
    with Pool() as connection:
        connection.execute("SELECT 1")
"""
)


@pytest.fixture(scope="module")
def all_graph(tmp_path_factory: pytest.TempPathFactory) -> RecordedGraph:
    root = tmp_path_factory.mktemp("starall") / "starall"
    for package, dunder_all in ALL_FORMS.items():
        _write(root, f"{package}/_a.py", f"{dunder_all}\n\n{OTHER}{KLASS}{SPARE}")
        _write(root, f"{package}/_b.py", KLASS)
        _write(root, f"{package}/__init__.py", "from ._b import *\nfrom ._a import *\n")
    _write(root, "imported_all/_base.py", '__all__ = ["Client"]\n')
    # A by-name import of another name after the star leaves `Client` to it.
    _write(root, "later_named/_impl.py", LISTED)
    _write(root, "later_named/_other.py", OTHER)
    _write(
        root,
        "later_named/__init__.py",
        "from ._impl import *\nfrom ._other import Other\n",
    )
    _write(root, "decoy/_pool.py", DECOY_POOL)
    _write(root, "pooled/_pool.py", POOL)
    _write(root, "pooled/__init__.py", "from ._pool import *\n")
    _write(root, "app.py", ALL_APP)
    return _index(root, MagicMock())


def test_the_all_a_module_builds_decides_what_its_star_binds(
    all_graph: RecordedGraph,
) -> None:
    cases: tuple[tuple[str, str | frozenset[str]], ...] = (
        ("via_appended", "appended._a.Client.send"),
        ("via_extended", "extended._a.Client.send"),
        ("via_augmented", "augmented._a.Client.send"),
        ("via_appended_without", "appended_without._b.Client.send"),
        ("via_extended_without", "extended_without._b.Client.send"),
        ("via_commented", "commented._b.Client.send"),
        ("via_commented_extend", "commented_extend._b.Client.send"),
        ("via_commented_append", "commented_append._b.Client.send"),
        ("via_inserted", "inserted._a.Client.send"),
        ("via_appended_name", "appended_name._a.Client.send"),
        ("via_computed", "computed._a.Client.send"),
        ("via_reassigned", "reassigned._b.Client.send"),
        ("via_recomputed", "recomputed._b.Client.send"),
        ("via_untouched", "untouched._b.Client.send"),
        ("via_appended_in_if", "appended_in_if._a.Client.send"),
        ("via_extended_in_try", "extended_in_try._a.Client.send"),
        ("via_appended_in_with", "appended_in_with._a.Client.send"),
        ("via_appended_in_for", "appended_in_for._a.Client.send"),
        ("via_grown_in_while", "grown_in_while._a.Client.send"),
        ("via_appended_in_match", "appended_in_match._a.Client.send"),
        (
            "via_reassigned_in_nested_blocks",
            "reassigned_in_nested_blocks._a.Client.send",
        ),
        ("via_appended_by_a_function", "appended_by_a_function._a.Client.send"),
        (
            "via_appended_in_a_comprehension",
            "appended_in_a_comprehension._a.Client.send",
        ),
        ("via_item_assigned", "item_assigned._a.Client.send"),
        ("via_tuple_assigned", "tuple_assigned._a.Client.send"),
        ("via_walrus", "walrus._a.Client.send"),
        ("via_deleted", "deleted._a.Client.send"),
        ("via_imported_all", "imported_all._a.Client.send"),
        ("via_read_in_blocks", "read_in_blocks._b.Client.send"),
        ("via_reset_after_a_block", "reset_after_a_block._b.Client.send"),
        ("via_another_objects_all", "another_objects_all._b.Client.send"),
        ("via_local_in_a_function", "local_in_a_function._b.Client.send"),
        ("via_parameter", "parameter._b.Client.send"),
        ("via_typed_default_parameter", "typed_default_parameter._b.Client.send"),
        ("via_star_parameter", "star_parameter._b.Client.send"),
        ("via_class_attribute", "class_attribute._b.Client.send"),
        ("via_comprehension_target", "comprehension_target._b.Client.send"),
        ("via_lambda_parameter", "lambda_parameter._b.Client.send"),
        ("via_lambda_walrus", "lambda_walrus._b.Client.send"),
        ("via_nonlocal_in_a_closure", "nonlocal_in_a_closure._b.Client.send"),
        ("via_closure_over_a_local", "closure_over_a_local._b.Client.send"),
        ("via_method_skips_its_class", "method_skips_its_class._a.Client.send"),
        ("via_global_in_a_function", "global_in_a_function._a.Client.send"),
        ("via_global_in_a_class_body", "global_in_a_class_body._a.Client.send"),
        (
            "via_item_assigned_in_a_function",
            "item_assigned_in_a_function._a.Client.send",
        ),
        (
            "via_walrus_in_a_comprehension",
            "walrus_in_a_comprehension._a.Client.send",
        ),
        ("via_default_appended", "default_appended._a.Client.send"),
        ("via_default_extended", "default_extended._a.Client.send"),
        ("via_lambda_default_appended", "lambda_default_appended._a.Client.send"),
        ("via_two_defaults_appended", "two_defaults_appended._a.Client.send"),
        ("via_default_appended_name", "default_appended_name._a.Client.send"),
        ("via_default_walrus", "default_walrus._a.Client.send"),
        ("via_default_concatenated", "default_concatenated._b.Client.send"),
        ("via_nested_default_appended", "nested_default_appended._a.Client.send"),
        ("via_skipped_branch_default", "skipped_branch_default._a.Client.send"),
        ("via_class_body_default", "class_body_default._a.Client.send"),
        (
            "via_class_body_appended_before_binding",
            "class_body_appended_before_binding._a.Client.send",
        ),
        (
            "via_class_body_extended_before_binding",
            "class_body_extended_before_binding._a.Client.send",
        ),
        ("via_class_body_only_other", "class_body_only_other._b.Client.send"),
        (
            "via_class_body_nested_append_before_binding",
            "class_body_nested_append_before_binding._a.Client.send",
        ),
        (
            "via_class_body_bound_then_appended",
            "class_body_bound_then_appended._b.Client.send",
        ),
        (
            "via_class_body_paren_bound_then_appended",
            "class_body_paren_bound_then_appended._b.Client.send",
        ),
        (
            "via_class_body_list_call_bound_then_appended",
            "class_body_list_call_bound_then_appended._b.Client.send",
        ),
        (
            "via_class_body_bound_in_a_branch_then_appended",
            "class_body_bound_in_a_branch_then_appended._a.Client.send",
        ),
        (
            "via_class_body_aliased_then_appended",
            "class_body_aliased_then_appended._a.Client.send",
        ),
        (
            "via_class_body_append_in_assigned_list",
            "class_body_append_in_assigned_list._a.Client.send",
        ),
        (
            "via_class_body_append_as_assigned_value",
            "class_body_append_as_assigned_value._a.Client.send",
        ),
        (
            "via_class_body_bound_deleted_then_appended",
            "class_body_bound_deleted_then_appended._a.Client.send",
        ),
        (
            "via_class_body_bound_skipped_delete_then_appended",
            "class_body_bound_skipped_delete_then_appended._b.Client.send",
        ),
        (
            "via_class_body_rebound_list_call_then_appended",
            "class_body_rebound_list_call_then_appended._a.Client.send",
        ),
        (
            "via_class_body_class_rebound_list_call_then_appended",
            "class_body_class_rebound_list_call_then_appended._a.Client.send",
        ),
        (
            "via_class_body_later_rebound_list_call_then_appended",
            "class_body_later_rebound_list_call_then_appended._b.Client.send",
        ),
        (
            "via_class_body_loop_rebound_list_call_then_appended",
            "class_body_loop_rebound_list_call_then_appended._a.Client.send",
        ),
        ("via_aliased_appended", "aliased_appended._a.Client.send"),
        ("via_aliased_extended", "aliased_extended._a.Client.send"),
        ("via_aliased_augmented", "aliased_augmented._a.Client.send"),
        ("via_chained_alias_appended", "chained_alias_appended._a.Client.send"),
        ("via_transitive_alias_appended", "transitive_alias_appended._a.Client.send"),
        ("via_aliased_tuple_augmented", "aliased_tuple_augmented._b.Client.send"),
        ("via_aliased_then_rebound_all", "aliased_then_rebound_all._b.Client.send"),
        (
            "via_aliased_then_rebound_alias",
            "aliased_then_rebound_alias._b.Client.send",
        ),
        ("via_aliased_in_block", "aliased_in_block._a.Client.send"),
        ("via_walrus_aliased_appended", "walrus_aliased_appended._a.Client.send"),
        ("via_passed_to_mutating_helper", "passed_to_mutating_helper._a.Client.send"),
        (
            "via_returned_from_called_lambda",
            "returned_from_called_lambda._a.Client.send",
        ),
        (
            "via_boolean_or_alias_escaped",
            "boolean_or_alias_escaped._a.Client.send",
        ),
        (
            "via_boolean_condition_harmless",
            "boolean_condition_harmless._b.Client.send",
        ),
        (
            "via_class_body_alias_copied_then_appended",
            "class_body_alias_copied_then_appended._a.Client.send",
        ),
        (
            "via_class_body_alias_appended_before_local_bind",
            "class_body_alias_appended_before_local_bind._a.Client.send",
        ),
        (
            "via_class_body_alias_fresh_local_bind_then_appended",
            "class_body_alias_fresh_local_bind_then_appended._b.Client.send",
        ),
        (
            "via_called_getter_before_reassigned_all",
            "called_getter_before_reassigned_all._a.Client.send",
        ),
        (
            "via_deferred_read_and_write_before_reassigned_all",
            "deferred_read_and_write_before_reassigned_all._a.Client.send",
        ),
        (
            "via_append_extra_starred_side_effect",
            "append_extra_starred_side_effect._a.Client.send",
        ),
        (
            "via_chained_lambda_getter_called",
            "chained_lambda_getter_called._a.Client.send",
        ),
        (
            "via_class_body_alias_augmented_assign",
            "class_body_alias_augmented_assign._a.Client.send",
        ),
        (
            "via_class_body_alias_fresh_local_then_augmented",
            "class_body_alias_fresh_local_then_augmented._b.Client.send",
        ),
        (
            "via_class_body_tuple_all_augmented",
            "class_body_tuple_all_augmented._b.Client.send",
        ),
        (
            "via_comparison_reflected_eq_mutator",
            "comparison_reflected_eq_mutator._a.Client.send",
        ),
        (
            "via_comparison_literal_list_harmless",
            "comparison_literal_list_harmless._b.Client.send",
        ),
        (
            "via_delayed_class_body_augmented_after_tuple",
            "delayed_class_body_augmented_after_tuple._a.Client.send",
        ),
        (
            "via_comparison_shadowed_class_local_alias",
            "comparison_shadowed_class_local_alias._a.Client.send",
        ),
        (
            "via_deferred_self_comparison_before_reassigned_all",
            "deferred_self_comparison_before_reassigned_all._b.Client.send",
        ),
        (
            "via_comparison_before_later_class_local_shadow",
            "comparison_before_later_class_local_shadow._b.Client.send",
        ),
        ("via_later_named", "later_named._impl.Client.send"),
        (
            "via_bare_with",
            frozenset(
                {
                    "pooled._pool.Connection.execute",
                    "pooled._pool.Pool.__enter__",
                    "pooled._pool.Pool.__exit__",
                }
            ),
        ),
    )
    for caller, callee in cases:
        expected = {callee} if isinstance(callee, str) else set(callee)
        callees = _callees(all_graph, caller)
        assert callees == expected, (caller, callees)


def test_a_default_that_changes_all_binds_exactly_what_it_lists(
    all_graph: RecordedGraph,
) -> None:
    for package, bound in SPARE_BOUND.items():
        expected = {f"{package}._a.Spare.send"} if bound else set()
        callees = _callees(all_graph, f"via_{package}_spare")
        assert callees == expected, (package, callees)


def test_a_star_import_after_an_import_of_the_name_binds_it(tmp_path: Path) -> None:
    """`from ._client import *` after `from elsewhere import Client` binds
    `Client`, so a parameter of that type is the star import's class."""
    root = tmp_path / "latestar"
    _write(root, "pkg/_client.py", CLIENT)
    _write(
        root,
        "pkg/__init__.py",
        "from elsewhere import Client\nfrom ._client import *\n",
    )
    _write(
        root,
        "app.py",
        "from pkg import Client\n\n\ndef go(client: Client):\n"
        "    with client:\n        client.send(1)\n",
    )

    graph = _index(root, MagicMock())

    assert _callees(graph, "go") == {
        "pkg._client.Client.send",
        "pkg._client.Client.__enter__",
        "pkg._client.Client.__exit__",
    }
